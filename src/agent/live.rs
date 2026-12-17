//! Live sessions with a realtime model: the screen streams to the model as
//! video and the microphone as audio, continuously, while the model talks
//! and acts. Tool calls run through the same executor (and the same review
//! and safety checks) as the turn-based agent. Audio and frames stay in
//! memory and are never stored.

use super::{After, Agent};
use crate::config::{CoordinateSpace, RealtimeProvider};
use crate::control::Controller;
use crate::realtime::player::Player;
use crate::realtime::{self, Input, Output};
use crate::shared::{Caption, FeedKind, Status};
use crossbeam_channel::{select, tick};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

/// How a live call ended.
enum CallEnd {
    /// The user hung up (turned the microphone off) or the app is closing.
    HungUp,
    /// It could not start, or it dropped: the reason, for the user.
    Failed(String),
}

impl Agent {
    pub(super) fn live(&mut self) {
        self.hangup = false;
        let end = self.call();
        self.hangup = false;
        self.shared.stop.store(false, Ordering::SeqCst);
        if let CallEnd::Failed(why) = end {
            // Don't leave the microphone on with the call gone: phrases would
            // quietly go to the turn-based agent and its other voice.
            log::info!("live: call ended on its own: {why}");
            let mut ui = self.shared.ui.lock();
            ui.notices.retain(|n| !n.starts_with("The live call"));
            ui.notices.push(format!("The live call ended: {why}. The microphone is off; click it to call again."));
            ui.mic_off = true;
            drop(ui);
            self.shared.repaint();
        }
    }

    /// Stop (the chat's stop button, Escape, the hotkey) during a call:
    /// silence the model now and drop the rest of its turn, words and
    /// actions. The call stays open.
    fn halt(&self, player: Option<&Player>, turn_open: bool, halted: &mut bool) {
        self.shared.stop.store(false, Ordering::SeqCst);
        if let Some(p) = player {
            p.flush();
        }
        crate::speech::set_live_playing(false);
        if turn_open && !*halted {
            *halted = true;
            log::info!("live: stopped by the user");
            self.shared.push_feed(FeedKind::System, "Stopped.");
        }
        if !matches!(self.shared.status(), Status::Review(_) | Status::Paused) {
            self.shared.set_status(Status::Listening);
        }
    }

    fn call(&mut self) -> CallEnd {
        let cfg = self.cfg();
        let mut rt = cfg.realtime.clone();
        if rt.language.as_deref().is_none_or(|l| l.trim().is_empty()) {
            rt.language = Some(cfg.voice.language.clone().filter(|l| !l.trim().is_empty()).unwrap_or_else(|| "en-US".into()));
        }
        if !crate::capture::LiveFeed::screen_access(true) {
            self.shared.push_feed(
                FeedKind::Error,
                "Open Skydive can't see your screen yet. Turn it on in System Settings → Privacy & \
                 Security → Screen Recording, then reopen Open Skydive.",
            );
            return CallEnd::Failed("Screen Recording is off for Open Skydive".into());
        }
        if self.ctl.is_none() {
            match Controller::new(self.shared.clone()) {
                Ok(c) => self.ctl = Some(c),
                Err(e) => {
                    self.shared
                        .push_feed(FeedKind::Error, format!("{e:#}. Grant Accessibility permission and try again."));
                    return CallEnd::Failed("Accessibility is off for Open Skydive".into());
                }
            }
        }

        // The model sees the frames we send: point in their space.
        self.feed.set_active(true);
        let first = self.feed.wait_newer_than(Instant::now() - Duration::from_secs(1), Duration::from_secs(3));
        let Some(first) = first else {
            self.shared.push_feed(FeedKind::Error, "No screen frames for the live session.");
            self.feed.set_active(false);
            return CallEnd::Failed("no screen frames arrived".into());
        };
        self.frame_size = (first.width, first.height);
        self.coord_space = match rt.provider {
            RealtimeProvider::Gemini | RealtimeProvider::VertexGemini => CoordinateSpace::Normalized1000,
            RealtimeProvider::OpenAi => CoordinateSpace::Image,
        };
        self.sync_extensions(&cfg);
        let mut system = self.system_prompt(&cfg, &cfg.model, false, true);
        system.push_str(LIVE_PROMPT);
        let active_skills = crate::skills::active(&cfg.skills);
        system.push_str(&super::extensions_prompt(&active_skills, false));
        let mut specs = crate::tools::specs();
        // In a live voice call the model speaks directly via native audio;
        // exposing `say` causes Gemini Live to emit silent text captions instead.
        specs.retain(|s| s.name != "say");
        specs.extend(super::extension_specs(&active_skills));

        self.shared.set_status(Status::Thinking);
        let (tx, rx) = match realtime::connect(&rt, &system, &specs) {
            Ok(c) => c,
            Err(e) => {
                log::warn!("live: could not connect: {e:#}");
                self.shared.push_feed(FeedKind::Error, format!("Live session: {e:#}"));
                self.feed.set_active(false);
                self.shared.set_status(Status::Idle);
                return CallEnd::Failed(drop_reason(&format!("{e:#}")));
            }
        };
        let player = match Player::new() {
            Ok(p) => Some(p),
            Err(e) => {
                self.shared.push_feed(FeedKind::Error, format!("Speaker: {e:#}"));
                None
            }
        };
        let (mic_tx, mic_rx) = crossbeam_channel::bounded::<(Vec<f32>, u32)>(256);
        *self.shared.mic_tap.lock() = Some(mic_tx);
        self.shared.live.store(true, Ordering::SeqCst);
        self.shared.running.store(true, Ordering::SeqCst);
        self.shared.agent_acted.store(false, Ordering::SeqCst);
        self.shared.stop.store(false, Ordering::SeqCst);
        self.usage.begin();
        log::info!("live: session started ({:?}, {})", rt.provider, rt.model.as_deref().unwrap_or(realtime::default_model(rt.provider)));
        self.shared.push_feed(FeedKind::System, "Live: I can see your screen and hear you.");
        self.shared.set_status(Status::Listening);

        let fps = if rt.frames_per_second > 0.0 { rt.frames_per_second } else { 1.0 };
        let frame_every = Duration::from_secs_f32(1.0 / fps.clamp(0.2, 4.0));
        let mut last_frame_at = Instant::now() - Duration::from_secs(10);
        let mut last_frame_sent = Instant::now() - Duration::from_secs(10);
        let mut user_text = String::new();
        let mut model_text = String::new();
        let ticker = tick(Duration::from_millis(50));
        // The model is in the middle of a turn (speaking or acting).
        let mut turn_open = false;
        // The user cut the model off: drop the rest of that turn's audio
        // until the server confirms (interrupted / turn complete).
        let mut muted_since: Option<Instant> = None;
        // The agent's on-screen cursor shows while it uses the mouse, then
        // fades so it doesn't sit over the user's own pointer.
        let mut cursor_used_at: Option<Instant> = None;
        // Stop was pressed mid-turn: drop the rest of that turn.
        let mut halted = false;
        let mut hung_up = false;
        let mut last_error: Option<String> = None;
        let mut stuck = StuckClicks::default();
        // An action in the model's current batch opened a new window or
        // page: the rest of that batch was planned blind, so it waits.
        let mut batch_jumped = false;
        // The last `done` hasn't been followed by any action: another one
        // would only repeat the summary out loud.
        let mut done_reported = false;
        let _ = crate::speech::take_live_barge();

        'session: loop {
            select! {
                recv(mic_rx) -> m => {
                    if let Ok((samples, rate)) = m {
                        let _ = tx.send(Input::Audio(samples, rate));
                    }
                }
                recv(rx) -> out => match out {
                    Ok(Output::Ready) => {}
                    Ok(Output::Audio(pcm, rate)) => {
                        turn_open = true;
                        if self.shared.stop_requested() {
                            self.halt(player.as_ref(), true, &mut halted);
                        }
                        if halted {
                            continue 'session;
                        }
                        if muted_since.is_some_and(|t| t.elapsed() < Duration::from_secs(4)) {
                            continue 'session;
                        }
                        muted_since = None;
                        if let Some(p) = &player {
                            p.play(&pcm, rate);
                            crate::speech::set_live_playing(true);
                        }
                    }
                    Ok(Output::Interrupted) => {
                        log::info!("live: model interrupted");
                        turn_open = false;
                        batch_jumped = false;
                        halted = false;
                        muted_since = None;
                        if let Some(p) = &player {
                            p.flush();
                        }
                        self.shared.set_status(Status::Listening);
                    }
                    Ok(Output::UserTranscript { text, done }) => {
                        if done {
                            user_text = text;
                        } else {
                            user_text.push_str(&text);
                        }
                        self.shared.ui.lock().live_partial = user_text.clone();
                        if done && !user_text.trim().is_empty() {
                            let t = std::mem::take(&mut user_text);
                            self.shared.ui.lock().live_partial.clear();
                            self.shared.push_feed(FeedKind::User, t.trim().to_string());
                            self.log("user", t.trim());
                            let (wake_enabled, wake_name) = {
                                let v = &self.shared.config.read().voice;
                                (v.wake_word_enabled, v.wake_name.clone())
                            };
                            if wake_enabled && crate::wake::match_sleep(t.trim(), &wake_name) {
                                log::info!("live: sleep word heard ({:?})", t.trim());
                                let can_wake = cfg!(target_os = "macos")
                                    && wake_enabled
                                    && self.shared.wake_available.load(Ordering::SeqCst);
                                let msg = if can_wake {
                                    let name = crate::wake::primary_name(&wake_name);
                                    format!("Sleeping — say \"hey {name}\" to wake.")
                                } else {
                                    "Microphone off.".into()
                                };
                                self.shared.sleep_epoch.fetch_add(1, Ordering::SeqCst);
                                self.shared.push_feed(FeedKind::System, msg);
                                self.shared.ui.lock().mic_off = true;
                                hung_up = true;
                                break;
                            }
                        }
                        self.shared.repaint();
                    }
                    Ok(Output::ModelTranscript { text, done }) => {
                        if !done {
                            turn_open = true;
                            crate::speech::note_live_said(&text);
                        }
                        if done {
                            model_text = text;
                        } else {
                            model_text.push_str(&text);
                        }
                        if done && !model_text.trim().is_empty() {
                            let t = std::mem::take(&mut model_text);
                            let t = t.trim().to_string();
                            self.shared.push_feed(FeedKind::Assistant, t.clone());
                            self.log("assistant", &t);
                            let secs = (3.0 + t.chars().count() as f32 / 14.0).min(12.0);
                            self.shared.ui.lock().captions.push(Caption {
                                text: t,
                                created: Instant::now(),
                                ttl: Duration::from_secs_f32(secs),
                            });
                            self.shared.repaint();
                        }
                    }
                    Ok(Output::ToolCall(call)) => {
                        turn_open = true;
                        log::info!("live: tool call {} {}", call.name, call.args);
                        // Stop may be waiting in the other channel: honour it first.
                        if self.shared.stop_requested() {
                            self.halt(player.as_ref(), true, &mut halted);
                        }
                        if halted {
                            let output = "cancelled: the user pressed Stop. Don't continue; wait for their next request.";
                            let _ = tx.send(Input::ToolResult { call_id: call.id.clone(), name: call.name.clone(), output: output.into() });
                            continue 'session;
                        }
                        self.shared.stop.store(false, Ordering::SeqCst);
                        // Each action is a fresh request from the call; the
                        // user using their own mouse earlier doesn't block it.
                        self.shared.takeover.store(false, Ordering::SeqCst);
                        self.shared.voice_paused.store(false, Ordering::SeqCst);
                        if self.shared.status() == Status::Paused {
                            self.shared.set_status(Status::Listening);
                        }
                        if matches!(call.name.as_str(), "click" | "move_mouse" | "drag" | "scroll") {
                            if cursor_used_at.is_none()
                                && let Some(c) = &self.ctl
                            {
                                // Glide from where the user's pointer is.
                                let (x, y) = c.cursor();
                                self.shared.set_agent_pos(x, y);
                            }
                            self.shared.agent_cursor_visible.store(true, Ordering::SeqCst);
                            cursor_used_at = Some(Instant::now());
                        }
                        let planned = crate::tools::parse(&call).ok();
                        let acts = planned.as_ref().is_some_and(|p| p.action.is_input());
                        let is_done = call.name == "done";
                        if let Some(output) = batch_gate(acts, is_done, batch_jumped, done_reported) {
                            log::info!("live: held back {} ({})", call.name, if is_done { "done already" } else { "planned blind" });
                            let _ = tx.send(Input::ToolResult { call_id: call.id.clone(), name: call.name.clone(), output: output.into() });
                            continue 'session;
                        }
                        let click_at = match planned.as_ref().map(|p| &p.action) {
                            Some(crate::tools::Action::Click { x, y, .. }) => Some((*x, *y)),
                            _ => None,
                        };
                        // Clicking again where clicks just did nothing: refuse.
                        if let Some(p) = click_at
                            && stuck.refuses(p)
                        {
                            log::info!("live: refused a third click on a spot that did nothing ({:.0}, {:.0})", p.0, p.1);
                            let output = "refused: the last two clicks here didn't change the screen, so this spot is \
                                          wrong. Look at the newest frame, find the exact element, and click a \
                                          different spot (or use a keyboard shortcut).";
                            let _ = tx.send(Input::ToolResult { call_id: call.id.clone(), name: call.name.clone(), output: output.into() });
                            continue 'session;
                        }
                        let before = self.feed.latest();
                        let acted_at = Instant::now();
                        let (result, after) = self.execute(&call);
                        log::info!("live: {} -> {}", call.name, clip(&result, 200));
                        if self.hangup {
                            hung_up = true;
                            break 'session;
                        }
                        let mut output = match after {
                            After::Finish => format!("{result} (task complete; keep listening)"),
                            _ => result,
                        };
                        // Let the model see what the action did before it
                        // acts again: wait for the screen to settle and send
                        // that frame ahead of the result.
                        if acts && output.starts_with("ok") {
                            // A click is judged by whether the screen reacts
                            // within a few seconds (pages can be slow); other
                            // input (typing, tab) barely changes the screen,
                            // so it only waits for it to settle.
                            let seen = match (&before, click_at) {
                                (Some(b), Some(_)) => {
                                    let (f, changed) = self.feed.wait_reaction(
                                        b,
                                        acted_at,
                                        CHANGE_MIN,
                                        Duration::from_millis(2500),
                                        Duration::from_millis(1200),
                                    );
                                    f.map(|f| (f, changed))
                                }
                                _ => self.feed.wait_settled(acted_at, Duration::from_millis(1500)).map(|f| {
                                    let changed = before.as_ref().is_none_or(|b| f.difference(b) >= CHANGE_MIN);
                                    (f, changed)
                                }),
                            };
                            if let Some((f, changed)) = seen {
                                if before.as_ref().is_some_and(|b| f.difference(b) >= BIG_CHANGE) {
                                    batch_jumped = true;
                                }
                                self.frame_size = (f.width, f.height);
                                last_frame_at = f.at;
                                last_frame_sent = Instant::now();
                                let _ = tx.send(Input::Frame(f.jpeg.to_vec()));
                                if let Some(p) = click_at {
                                    stuck.record(p, changed);
                                    if !changed {
                                        log::info!("live: click at ({:.0}, {:.0}) changed nothing", p.0, p.1);
                                        output.push_str(
                                            "; but nothing visibly changed for 2.5 seconds. Fine if you clicked \
                                             into a text box (type next); otherwise the click probably missed, \
                                             so check the newest frame before trying again.",
                                        );
                                    }
                                } else if changed {
                                    stuck.reset();
                                }
                            }
                        } else {
                            // Show the new screen right after acting.
                            last_frame_sent = Instant::now() - frame_every;
                        }
                        if acts {
                            done_reported = false;
                        }
                        if is_done {
                            done_reported = true;
                        }
                        let _ = tx.send(Input::ToolResult { call_id: call.id.clone(), name: call.name.clone(), output });
                        if !matches!(self.shared.status(), Status::Review(_) | Status::Paused) {
                            self.shared.set_status(Status::Listening);
                        }
                    }
                    Ok(Output::Restarted) => {
                        log::info!("live: reconnected on a fresh session");
                        turn_open = false;
                        batch_jumped = false;
                        halted = false;
                        muted_since = None;
                        self.shared.push_feed(FeedKind::System, "Live call reconnected. Say again what you need.");
                    }
                    Ok(Output::TurnComplete) => {
                        log::info!("live: turn complete");
                        turn_open = false;
                        batch_jumped = false;
                        halted = false;
                        muted_since = None;
                        if !matches!(self.shared.status(), Status::Review(_) | Status::Paused) {
                            self.shared.set_status(Status::Listening);
                        }
                    }
                    Ok(Output::Error(e)) => {
                        log::warn!("live: error {e}");
                        last_error = Some(e.clone());
                        self.shared.push_feed(FeedKind::Error, format!("Live session: {e}"));
                    }
                    Ok(Output::Closed) | Err(_) => break 'session,
                },
                recv(self.rx) -> cmd => match cmd {
                    Ok(super::AgentCmd::Live(false)) | Ok(super::AgentCmd::NewSession) | Err(_) => {
                        hung_up = true;
                        break 'session;
                    }
                    Ok(super::AgentCmd::Message(t)) | Ok(super::AgentCmd::Chat(t)) => {
                        self.shared.push_feed(FeedKind::User, t.clone());
                        self.log("user", &t);
                        let _ = tx.send(Input::Text(t));
                    }
                    Ok(super::AgentCmd::Stop) => self.halt(player.as_ref(), turn_open, &mut halted),
                    Ok(super::AgentCmd::Resume) => self.shared.takeover.store(false, Ordering::SeqCst),
                    Ok(_) => {}
                },
                recv(ticker) -> _ => {
                    // The user talked over the model (heard on this Mac).
                    if crate::speech::take_live_barge() {
                        log::info!("live: user barged in, cutting the model's voice");
                        if let Some(p) = &player {
                            p.flush();
                        }
                        if turn_open {
                            muted_since = Some(Instant::now());
                        }
                        self.shared.set_status(Status::Listening);
                    }
                    crate::speech::set_live_playing(player.as_ref().is_some_and(|p| p.is_playing()));
                    if cursor_used_at.is_some_and(|t| t.elapsed() > Duration::from_secs(3)) {
                        cursor_used_at = None;
                        self.shared.agent_cursor_visible.store(false, Ordering::SeqCst);
                        self.shared.repaint();
                    }
                    // Live video: the newest frame, at the session's rate,
                    // only when the screen changed.
                    if last_frame_sent.elapsed() >= frame_every
                        && let Some(f) = self.feed.wait_newer_than(last_frame_at, Duration::ZERO)
                        && f.at > last_frame_at
                    {
                        self.frame_size = (f.width, f.height);
                        last_frame_at = f.at;
                        last_frame_sent = Instant::now();
                        let _ = tx.send(Input::Frame(f.jpeg.to_vec()));
                    }
                    if self.shared.stop_requested() {
                        self.halt(player.as_ref(), turn_open, &mut halted);
                    }
                }
            }
        }

        let _ = tx.send(Input::Close);
        if let Some(p) = &player {
            p.flush();
        }
        crate::speech::set_live_playing(false);
        *self.shared.mic_tap.lock() = None;
        self.shared.live.store(false, Ordering::SeqCst);
        self.shared.running.store(false, Ordering::SeqCst);
        self.shared.agent_cursor_visible.store(false, Ordering::SeqCst);
        self.shared.ui.lock().live_partial.clear();
        *self.shared.last_task_end.lock() = Some(Instant::now());
        self.feed.set_active(false);
        self.usage.end();
        self.shared.ui.lock().usage_hours_this_week = self.usage.hours_this_week();
        log::info!("live: session ended");
        self.shared.push_feed(FeedKind::System, "Live session ended.");
        self.shared.set_status(Status::Idle);
        if hung_up {
            CallEnd::HungUp
        } else {
            CallEnd::Failed(last_error.map_or_else(|| "the connection closed".into(), |e| drop_reason(&e)))
        }
    }
}

/// A short reason for a call that dropped, for the notice.
fn drop_reason(e: &str) -> String {
    if e.contains("high demand") || e.contains("overloaded") || e.contains("UNAVAILABLE") {
        "the model is busy right now".into()
    } else {
        clip(e, 140)
    }
}

/// How much the screen fingerprint must move to count as a reaction (a
/// blinking caret or a hover tint stays below this).
const CHANGE_MIN: f32 = 0.3;
/// A change this big is a new window, dialog or page, not a focus ring or
/// a few typed letters.
const BIG_CHANGE: f32 = 1.5;

/// Whether to hold back a tool call (and what to tell the model):
/// actions planned before a new window/page appeared, and a second `done`
/// with nothing done since the first.
fn batch_gate(acts: bool, is_done: bool, batch_jumped: bool, done_reported: bool) -> Option<&'static str> {
    if is_done && done_reported {
        return Some("already reported as done; nothing more to do. Don't repeat the summary, just listen.");
    }
    if batch_jumped && (acts || is_done) {
        return Some(
            "not run: the previous action opened a new window or page, and this step was planned before \
             you could see it. Look at the newest frame, then do the next step if it still fits.",
        );
    }
    None
}

/// Clicks that left the screen unchanged, at about the same spot. Two such
/// misses and the next click there is refused, so the model looks again
/// instead of clicking the same wrong place over and over.
#[derive(Default)]
struct StuckClicks {
    spot: Option<(f64, f64)>,
    misses: u32,
}

impl StuckClicks {
    /// Model coordinates this close count as the same spot.
    const NEAR: f64 = 30.0;

    fn near(a: (f64, f64), b: (f64, f64)) -> bool {
        (a.0 - b.0).hypot(a.1 - b.1) <= Self::NEAR
    }

    fn refuses(&self, p: (f64, f64)) -> bool {
        self.misses >= 2 && self.spot.is_some_and(|s| Self::near(s, p))
    }

    fn record(&mut self, p: (f64, f64), changed: bool) {
        if changed {
            self.reset();
        } else if self.spot.is_some_and(|s| Self::near(s, p)) {
            self.misses += 1;
        } else {
            self.spot = Some(p);
            self.misses = 1;
        }
    }

    fn reset(&mut self) {
        self.spot = None;
        self.misses = 0;
    }
}

fn clip(s: &str, max: usize) -> String {
    match s.char_indices().nth(max) {
        Some((i, _)) => format!("{}…", &s[..i]),
        None => s.to_string(),
    }
}

const LIVE_PROMPT: &str = "\n\nLIVE SESSION: You are in a live voice call. You see a continuous \
video of the screen (the newest frame is the current state) and hear the user directly. Talk \
out loud directly in audio like a person on a call: short, natural sentences. Act with the tools while you talk; you don't \
need to wait for permission for ordinary steps. If the user interrupts, stop and listen. Work one \
step at a time: after each action you get the new screen, so check it worked before the next step \
(open the compose window, see it open, then type). If a result says the screen didn't change, the \
click missed: look again and pick a different spot, don't repeat it. Only call done once you have \
seen the finished result on screen. To write an email use compose_email, which fills in the \
fields for you. After a task, say briefly what you did and keep listening; the \
call stays open. Speak English unless \
the user clearly speaks to you in another language.";

#[cfg(test)]
mod tests {
    use super::StuckClicks;

    #[test]
    fn blind_steps_and_repeated_done_are_held() {
        use super::batch_gate;
        // Compose opened a new window: the typing planned with it waits.
        assert!(batch_gate(true, false, true, false).is_some());
        assert!(batch_gate(false, true, true, false).is_some());
        // Talking or reading a skill isn't an action.
        assert!(batch_gate(false, false, true, false).is_none());
        // A normal step goes ahead.
        assert!(batch_gate(true, false, false, false).is_none());
        // done twice in a row: the second is dropped.
        assert!(batch_gate(false, true, false, true).is_some());
        assert!(batch_gate(true, false, false, true).is_none());
    }

    #[test]
    fn two_dead_clicks_then_refused() {
        let mut s = StuckClicks::default();
        assert!(!s.refuses((98.0, 268.0)));
        s.record((98.0, 268.0), false);
        assert!(!s.refuses((100.0, 268.0)));
        s.record((100.0, 268.0), false);
        // The loop from the log: the same sidebar item again.
        assert!(s.refuses((114.0, 271.0)));
        // Somewhere else is fine.
        assert!(!s.refuses((60.0, 193.0)));
    }

    #[test]
    fn a_click_that_works_clears_it() {
        let mut s = StuckClicks::default();
        s.record((98.0, 268.0), false);
        s.record((98.0, 268.0), true);
        assert!(!s.refuses((98.0, 268.0)));
        s.record((98.0, 268.0), false);
        s.record((300.0, 500.0), false);
        assert!(!s.refuses((98.0, 268.0)), "a miss elsewhere starts a new count");
        s.reset();
        assert!(!s.refuses((300.0, 500.0)));
    }
}
