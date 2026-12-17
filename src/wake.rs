//! On-device wake-word & sleep-word detection ("hey <name>" / "sleep <name>").
//!
//! Uses Apple's on-device `SFSpeechRecognizer` (`crate::voice::system`) while
//! the main microphone is off, so zero audio leaves the machine and zero cloud
//! tokens are spent waiting for a wake phrase. Any custom name works without
//! training a dedicated keyword model.

use crate::config::VoiceConfig;
use crate::shared::Shared;
use crate::voice::system;
use anyhow::{Result, anyhow, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use parking_lot::Mutex;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

const TICK: Duration = Duration::from_millis(60);
const SILENCE_RESET: Duration = Duration::from_millis(1600);
const MAX_STREAM_SECS: f32 = 6.0;
/// Cap standby mic buffer (~2 s at 48 kHz) so samples never accumulate
/// unbounded while waiting on authorization or after worker exit.
const MAX_BUF_SAMPLES: usize = 96_000;

const WAKE_PREFIXES: &[&[&str]] = &[
    &["hey"],
    &["hi"],
    &["hello"],
    &["ok"],
    &["okay"],
    &["wake", "up"],
    &["yo"],
];

const SLEEP_PREFIXES: &[&[&str]] = &[
    &["sleep"],
    &["go", "to", "sleep"],
    &["stop"],
    &["bye"],
    &["goodbye"],
    &["goodnight"],
    &["good", "night"],
    &["dismiss"],
];

const SLEEP_SUFFIXES: &[&[&str]] = &[
    &["sleep"],
    &["go", "to", "sleep"],
    &["stop"],
    &["bye"],
    &["goodbye"],
    &["goodnight"],
    &["good", "night"],
];

/// Primary display name (first comma-separated alias with at least one token,
/// e.g. `"skydive"`).
pub fn primary_name(wake_name: &str) -> String {
    wake_name
        .split(',')
        .map(str::trim)
        .find(|s| !tokenize(s).is_empty())
        .unwrap_or("skydive")
        .to_string()
}

fn tokenize(text: &str) -> Vec<(String, usize)> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for (idx, ch) in text.char_indices() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            out.push((std::mem::take(&mut cur), idx));
        }
    }
    if !cur.is_empty() {
        out.push((cur, text.len()));
    }
    out
}

pub fn parse_aliases(wake_name: &str) -> Vec<Vec<String>> {
    let mut aliases: Vec<Vec<String>> = wake_name
        .split(',')
        .map(|part| tokenize(part).into_iter().map(|(w, _)| w).collect::<Vec<_>>())
        .filter(|words| !words.is_empty())
        .collect();
    if aliases.is_empty() {
        aliases.push(vec!["sky".into(), "dive".into()]);
        aliases.push(vec!["skydive".into()]);
    }
    // Longest-first so overlapping aliases like "sky, sky dive" always match
    // the fuller phrase before a shorter prefix.
    aliases.sort_by(|a, b| {
        b.len()
            .cmp(&a.len())
            .then_with(|| b.concat().len().cmp(&a.concat().len()))
    });
    aliases
}

fn slice_matches(words: &[(String, usize)], start: usize, pattern: &[&str]) -> bool {
    if start + pattern.len() > words.len() {
        return false;
    }
    words[start..start + pattern.len()]
        .iter()
        .zip(pattern.iter())
        .all(|((w, _), p)| w == p)
}

fn alias_matches(words: &[(String, usize)], start: usize, alias: &[String]) -> bool {
    if start + alias.len() > words.len() {
        return false;
    }
    words[start..start + alias.len()]
        .iter()
        .zip(alias.iter())
        .all(|((w, _), a)| w == a)
}

fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

/// Fuzzy match after an explicit wake prefix ("hey", "hello", "ok") so minor
/// on-device ASR slips (e.g. "sky life" / "jarv is") still wake. Scans all
/// candidate spans and returns the closest match (longest span on ties).
fn fuzzy_alias_end(words: &[(String, usize)], start: usize, alias: &[String]) -> Option<usize> {
    let target: String = alias.concat();
    let tlen = target.chars().count();
    let max_dist = match tlen {
        0..=3 => 0,
        4..=5 => 1,
        _ => 2,
    };
    let first = target.chars().next()?;
    let max_span = (alias.len() + 1).min(words.len().saturating_sub(start));
    let mut best: Option<(usize, usize)> = None;
    for span in 1..=max_span {
        let cand: String = words[start..start + span]
            .iter()
            .map(|(w, _)| w.as_str())
            .collect();
        if cand.chars().next() != Some(first) {
            continue;
        }
        let dist = edit_distance(&cand, &target);
        if dist <= max_dist {
            let end = start + span - 1;
            let better = match best {
                None => true,
                Some((best_dist, best_end)) => dist < best_dist || (dist == best_dist && end > best_end),
            };
            if better {
                best = Some((dist, end));
            }
        }
    }
    best.map(|(_, end)| end)
}

/// If `transcript` contains a wake phrase for `wake_name` (e.g. `"hey skydive"`,
/// `"hey jarvis open safari"`, or a standalone distinctive name `"skydive"` at
/// the start of an utterance), returns `Some(trailing_command)`.
pub fn match_wake(transcript: &str, wake_name: &str) -> Option<String> {
    if match_sleep(transcript, wake_name) {
        return None;
    }
    let words = tokenize(transcript);
    if words.is_empty() {
        return None;
    }
    let aliases = parse_aliases(wake_name);
    for i in 0..words.len() {
        for prefix in WAKE_PREFIXES {
            if !slice_matches(&words, i, prefix) {
                continue;
            }
            let after_prefix = i + prefix.len();
            for alias in &aliases {
                let end_word = if alias_matches(&words, after_prefix, alias) {
                    Some(after_prefix + alias.len() - 1)
                } else {
                    fuzzy_alias_end(&words, after_prefix, alias)
                };
                if let Some(end_word) = end_word {
                    let byte_end = words[end_word].1;
                    let tail = transcript[byte_end..]
                        .trim_start_matches(|c: char| c.is_whitespace() || ",.:;!?-".contains(c))
                        .trim()
                        .to_string();
                    return Some(tail);
                }
            }
        }
    }
    // Also accept a distinctive name right at the start of an utterance (helps
    // when on-device ASR clips or drops a soft "hey").
    for alias in &aliases {
        let distinctive = alias.len() >= 2 || alias[0].chars().count() >= 5;
        if distinctive && alias_matches(&words, 0, alias) {
            let end_word = alias.len() - 1;
            let byte_end = words[end_word].1;
            let tail = transcript[byte_end..]
                .trim_start_matches(|c: char| c.is_whitespace() || ",.:;!?-".contains(c))
                .trim()
                .to_string();
            return Some(tail);
        }
    }
    None
}

const SLEEP_FILLER: &[&str] = &["ok", "okay", "hey", "please", "now", "we"];

/// Returns `true` if `transcript` is a sleep/stop command addressed to
/// `wake_name` (e.g. `"sleep skydive"`, `"Stop Skydive. Stop Skydive."`,
/// `"Jarvis, go to sleep"`). Requires the whole utterance (ignoring optional
/// polite filler) to be sleep command(s) so ordinary sentences like
/// `"Search for good night skydive"` do not hang up.
pub fn match_sleep(transcript: &str, wake_name: &str) -> bool {
    let words = tokenize(transcript);
    if words.len() < 2 {
        return false;
    }
    let aliases = parse_aliases(wake_name);
    let mut i = 0;
    let mut matched = false;
    while i < words.len() {
        let mut step = 0usize;
        for prefix in SLEEP_PREFIXES {
            if slice_matches(&words, i, prefix) {
                let after = i + prefix.len();
                if let Some(a) = aliases.iter().find(|a| alias_matches(&words, after, a)) {
                    step = prefix.len() + a.len();
                    break;
                }
            }
        }
        if step == 0 {
            for alias in &aliases {
                if alias_matches(&words, i, alias) {
                    let after = i + alias.len();
                    if let Some(s) = SLEEP_SUFFIXES.iter().find(|s| slice_matches(&words, after, s)) {
                        step = alias.len() + s.len();
                        break;
                    }
                }
            }
        }
        if step > 0 {
            matched = true;
            i += step;
            continue;
        }
        if SLEEP_FILLER.contains(&words[i].0.as_str()) {
            i += 1;
            continue;
        }
        return false;
    }
    matched
}

type ConfigKey = (String, Option<String>, u32);

struct Buf {
    samples: Mutex<Vec<f32>>,
    rate: AtomicU32,
}

/// Background standby listener that runs only while the main microphone is off.
pub struct WakeWatcher {
    stream: Option<cpal::Stream>,
    active: Arc<AtomicBool>,
    generation: Arc<AtomicU64>,
    triggered: Arc<Mutex<Option<(u64, String)>>>,
    failed_key: Arc<Mutex<Option<ConfigKey>>>,
    config_key: Option<ConfigKey>,
}

impl WakeWatcher {
    pub fn new() -> Self {
        Self {
            stream: None,
            active: Arc::new(AtomicBool::new(false)),
            generation: Arc::new(AtomicU64::new(0)),
            triggered: Arc::new(Mutex::new(None)),
            failed_key: Arc::new(Mutex::new(None)),
            config_key: None,
        }
    }

    pub fn is_active(&self) -> bool {
        self.stream.is_some() && self.active.load(Ordering::SeqCst)
    }

    pub fn take_trigger(&self) -> Option<String> {
        let cur = self.generation.load(Ordering::SeqCst);
        let mut slot = self.triggered.lock();
        match slot.take() {
            Some((g, tail)) if g == cur => Some(tail),
            _ => None,
        }
    }

    pub fn stop(&mut self) {
        self.generation.fetch_add(1, Ordering::SeqCst);
        self.active.store(false, Ordering::SeqCst);
        self.triggered.lock().take();
        if let Some(s) = self.stream.take() {
            let _ = s.pause();
            drop(s);
        }
        self.config_key = None;
    }

    pub fn sync(&mut self, shared: &Arc<Shared>, main_listening: bool) {
        let cfg = shared.config.read().voice.clone();
        let want = cfg!(target_os = "macos")
            && cfg.enabled
            && cfg.wake_word_enabled
            && !main_listening
            && !shared.demo.load(Ordering::SeqCst);
        if !want {
            if self.stream.is_some() {
                self.stop();
            }
            if !cfg.wake_word_enabled || !cfg!(target_os = "macos") {
                shared.wake_available.store(false, Ordering::SeqCst);
                *self.failed_key.lock() = None;
            }
            return;
        }
        let key: ConfigKey = (
            cfg.wake_name.clone(),
            cfg.language.clone(),
            cfg.silence_threshold.to_bits(),
        );
        if self.is_active() && self.config_key.as_ref() == Some(&key) {
            return;
        }
        // Preserve an unconsumed trigger published for the current generation
        // until the UI consumes it on the next frame.
        if self.config_key.as_ref() == Some(&key) && self.triggered.lock().is_some() {
            return;
        }
        // If a previous worker exited on failure for this exact config, stop
        // the mic stream and do not retry until the user changes config.
        if self.failed_key.lock().as_ref() == Some(&key) {
            if self.stream.is_some() {
                self.stop();
            }
            return;
        }
        self.stop();
        // Clear any prior failure *before* spawning the new worker so an
        // immediate failure recorded by the worker is never erased.
        *self.failed_key.lock() = None;
        match self.start(shared, cfg, key.clone()) {
            Ok(()) => {
                self.config_key = Some(key);
            }
            Err(e) => {
                log::warn!("wake word standby unavailable: {e:#}");
                shared.wake_available.store(false, Ordering::SeqCst);
                *self.failed_key.lock() = Some(key);
            }
        }
    }

    fn start(&mut self, shared: &Arc<Shared>, cfg: VoiceConfig, key: ConfigKey) -> Result<()> {
        let host = cpal::default_host();
        let device = host
            .default_input_device()
            .ok_or_else(|| anyhow!("no microphone found"))?;
        let supported = device.default_input_config()?;
        let channels = supported.channels() as usize;
        let rate = supported.sample_rate();
        let buf = Arc::new(Buf {
            samples: Mutex::new(Vec::new()),
            rate: AtomicU32::new(rate),
        });
        let b = buf.clone();
        let config = supported.config();

        let stream = match supported.sample_format() {
            cpal::SampleFormat::F32 => device.build_input_stream(
                config,
                move |data: &[f32], _| push_mono(&b, data.iter().copied(), channels),
                |e| log::debug!("wake mic: {e}"),
                None,
            )?,
            cpal::SampleFormat::I16 => device.build_input_stream(
                config,
                move |data: &[i16], _| {
                    push_mono(&b, data.iter().map(|s| *s as f32 / 32768.0), channels)
                },
                |e| log::debug!("wake mic: {e}"),
                None,
            )?,
            cpal::SampleFormat::U16 => device.build_input_stream(
                config,
                move |data: &[u16], _| {
                    push_mono(
                        &b,
                        data.iter().map(|s| (*s as f32 - 32768.0) / 32768.0),
                        channels,
                    )
                },
                |e| log::debug!("wake mic: {e}"),
                None,
            )?,
            other => bail!("unsupported microphone format {other:?}"),
        };
        stream.play()?;

        let my_gen = self.generation.fetch_add(1, Ordering::SeqCst) + 1;
        let active = Arc::new(AtomicBool::new(true));
        self.active = active.clone();
        self.stream = Some(stream);
        self.triggered.lock().take();

        let name = primary_name(&cfg.wake_name);
        let shared = shared.clone();
        let generation = self.generation.clone();
        let triggered = self.triggered.clone();
        let failed_key = self.failed_key.clone();
        std::thread::Builder::new()
            .name("wake-word".into())
            .spawn(move || watcher_loop(shared, cfg, key, buf, active, generation, my_gen, triggered, failed_key))?;

        log::info!("wake word standby on (say \"hey {name}\" to wake)");
        Ok(())
    }
}

fn push_mono(buf: &Buf, data: impl Iterator<Item = f32>, channels: usize) {
    let mut s = buf.samples.lock();
    let mut acc = 0.0;
    let ch = channels.max(1);
    for (i, v) in data.enumerate() {
        acc += v;
        if (i + 1) % ch == 0 {
            s.push(acc / ch as f32);
            acc = 0.0;
        }
    }
    if s.len() > MAX_BUF_SAMPLES {
        let drop_n = s.len() - MAX_BUF_SAMPLES;
        s.drain(..drop_n);
    }
}

fn rms(s: &[f32]) -> f32 {
    if s.is_empty() {
        return 0.0;
    }
    (s.iter().map(|v| v * v).sum::<f32>() / s.len() as f32).sqrt()
}

fn boost_for_asr(samples: &[f32]) -> Vec<f32> {
    let level = rms(samples);
    let gain = if level > 0.0005 && level < 0.04 {
        (0.05 / level).min(12.0)
    } else {
        1.0
    };
    samples.iter().map(|&s| (s * gain).clamp(-1.0, 1.0)).collect()
}

fn watcher_loop(
    shared: Arc<Shared>,
    cfg: VoiceConfig,
    key: ConfigKey,
    buf: Arc<Buf>,
    active: Arc<AtomicBool>,
    generation: Arc<AtomicU64>,
    my_gen: u64,
    triggered: Arc<Mutex<Option<(u64, String)>>>,
    failed_key: Arc<Mutex<Option<ConfigKey>>>,
) {
    let fail = |msg: String| {
        let mut fk = failed_key.lock();
        if generation.load(Ordering::SeqCst) == my_gen {
            shared.wake_available.store(false, Ordering::SeqCst);
            shared.push_feed(crate::shared::FeedKind::Error, msg);
            *fk = Some(key.clone());
            active.store(false, Ordering::SeqCst);
            shared.repaint();
        }
    };
    if let Err(e) = system::authorize() {
        log::warn!("wake word speech authorization failed: {e:#}");
        fail(format!("Wake word: {e:#}"));
        return;
    }
    let recognizer = match system::Recognizer::new(cfg.language.as_deref()) {
        Ok(r) => r,
        Err(e) => {
            log::warn!("wake word recognizer init failed: {e:#}");
            fail(format!("Wake word: {e:#}"));
            return;
        }
    };
    // Enforce on-device-only recognition for always-on standby so idle room
    // audio is never streamed to Apple's servers.
    if !recognizer.supports_on_device() {
        log::warn!("wake word disabled: on-device speech recognition is not available for this locale");
        fail("Wake word requires on-device Speech Recognition for your locale (download offline dictation in macOS Keyboard settings).".into());
        return;
    }
    if generation.load(Ordering::SeqCst) == my_gen {
        shared.wake_available.store(true, Ordering::SeqCst);
    }
    let rate = buf.rate.load(Ordering::SeqCst).max(8000);
    // Keep 0.25 s of rolling preroll so the first syllable ("hey") is not clipped.
    // Feed in 2048-frame chunks so AVAudioPCMBuffer stays well under CoreAudio limits.
    let preroll_cap = (rate as usize) / 4;
    let trigger_threshold = (cfg.silence_threshold * 0.15).clamp(0.0005, 0.003);
    let mut preroll: std::collections::VecDeque<f32> = std::collections::VecDeque::with_capacity(preroll_cap);
    let mut rec_stream: Option<(system::Stream, Instant, Instant)> = None;
    let mut last_partial = String::new();
    let mut diag_since = Instant::now();
    let mut diag_samples = 0usize;
    let mut diag_peak = 0.0f32;
    let mut diag_logged = false;
    log::info!(
        "wake-word: speech authorized, listening at {} Hz (threshold={:.4})",
        rate,
        trigger_threshold
    );

    while active.load(Ordering::SeqCst) {
        std::thread::sleep(TICK);
        let chunk = {
            let mut s = buf.samples.lock();
            if s.is_empty() {
                Vec::new()
            } else {
                std::mem::take(&mut *s)
            }
        };
        if chunk.is_empty() {
            continue;
        }

        // Ignore wake audio while the agent itself is speaking.
        if crate::speech::is_speaking() || crate::speech::live_audible() {
            rec_stream = None;
            last_partial.clear();
            preroll.clear();
            continue;
        }

        let level = rms(&chunk);
        diag_samples += chunk.len();
        if level > diag_peak {
            diag_peak = level;
        }
        if !diag_logged && diag_since.elapsed() >= Duration::from_secs(2) {
            log::debug!(
                "wake-word: mic health check ({} samples in 2s, peak_rms={:.5})",
                diag_samples,
                diag_peak
            );
            diag_logged = true;
            diag_since = Instant::now();
        }
        let now = Instant::now();
        if level > trigger_threshold {
            if rec_stream.is_none() {
                if !recognizer.supports_on_device() {
                    fail("Wake word stopped: on-device Speech Recognition is no longer available.".into());
                    return;
                }
                match system::Stream::start_on_device(&recognizer, rate) {
                    Ok(st) => {
                        log::debug!("wake-word: voice detected (rms={level:.4})");
                        if !preroll.is_empty() {
                            let pre: Vec<f32> = preroll.drain(..).collect();
                            let pre = boost_for_asr(&pre);
                            for slice in pre.chunks(2048) {
                                st.append(slice);
                            }
                        }
                        rec_stream = Some((st, now, now));
                    }
                    Err(e) => {
                        log::warn!("wake speech start failed: {e:#}");
                        continue;
                    }
                }
            }
            if let Some((_, _, last_voiced)) = rec_stream.as_mut() {
                *last_voiced = now;
            }
        } else if rec_stream.is_none() {
            preroll.extend(&chunk);
            let extra = preroll.len().saturating_sub(preroll_cap);
            preroll.drain(..extra);
        }

        if let Some((st, started, last_voiced)) = rec_stream.as_mut() {
            let boosted = boost_for_asr(&chunk);
            for slice in boosted.chunks(2048) {
                st.append(slice);
            }
            let partial = st.partial();
            if partial != last_partial {
                last_partial = partial.clone();
                if let Some(tail) = match_wake(&partial, &cfg.wake_name) {
                    if generation.load(Ordering::SeqCst) == my_gen {
                        log::info!("wake word detected");
                        *triggered.lock() = Some((my_gen, tail));
                        active.store(false, Ordering::SeqCst);
                        shared.repaint();
                    }
                    return;
                }
            }
            if last_voiced.elapsed() > SILENCE_RESET || started.elapsed().as_secs_f32() > MAX_STREAM_SECS {
                rec_stream = None;
                last_partial.clear();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_default_and_custom_wake_words() {
        assert_eq!(match_wake("Hey Skydive", "skydive, sky dive"), Some(String::new()));
        assert_eq!(
            match_wake("hey sky dive, open Safari", "skydive, sky dive"),
            Some("open Safari".into())
        );
        assert_eq!(
            match_wake("Okay Jarvis! Check my email", "jarvis"),
            Some("Check my email".into())
        );
        assert_eq!(match_wake("wake up huggy", "huggy"), Some(String::new()));
        assert_eq!(match_wake("Skydive", "skydive, sky dive"), Some(String::new()));
        assert_eq!(match_wake("Skydive, open notes", "skydive"), Some("open notes".into()));
        assert_eq!(match_wake("Skydive sleep", "skydive"), None);
        assert_eq!(match_wake("Hey sky life", "skydive, sky dive"), Some(String::new()));
        assert_eq!(match_wake("Hello, sky life", "skydive, sky dive"), Some(String::new()));
        assert_eq!(match_wake("hey jarv is open Safari", "jarvis"), Some("open Safari".into()));
        assert_eq!(match_wake("hey sky dive, open Safari", "sky, sky dive"), Some("open Safari".into()));
        assert_eq!(match_wake("I like skydiving", "skydive"), None);
        assert_eq!(match_wake("hey siri", "skydive"), None);
    }

    #[test]
    fn matches_sleep_words_with_custom_names() {
        assert!(match_sleep("sleep skydive", "skydive, sky dive"));
        assert!(match_sleep("Stop Sky Dive", "skydive, sky dive"));
        assert!(match_sleep("Jarvis, go to sleep", "jarvis"));
        assert!(match_sleep("good night jarvis", "jarvis"));
        assert!(match_sleep("bye huggy!", "huggy"));
        assert!(match_sleep("Stop Skydive. Stop Skydive.", "skydive"));
        assert!(match_sleep("Now we go to sleep, skydive.", "skydive"));
        assert!(match_sleep("stop sky dive", "sky, sky dive"));
        assert!(match_sleep("hey stop", "hey"));
        assert!(!match_sleep("Search the web for good night skydive", "skydive"));
        assert!(!match_sleep("I need more sleep tonight", "skydive"));
        assert!(!match_sleep("stop the music", "skydive"));
    }

    #[test]
    fn primary_name_falls_back_cleanly() {
        assert_eq!(primary_name("jarvis, jar vis"), "jarvis");
        assert_eq!(primary_name("!!!, jarvis"), "jarvis");
        assert_eq!(primary_name("  "), "skydive");
    }
}
