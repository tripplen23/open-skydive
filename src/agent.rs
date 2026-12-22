//! The agent loop.
//!
//! One turn = newest frames from the live feed (+ anything the user said)
//! → streamed model response → each tool call executed the moment it is
//! complete, while the model keeps streaming the rest. The model request runs
//! on a worker thread so a stop, a takeover or new direction from the user is
//! handled instantly, even mid-response.

use crate::capture::{Frame, LiveFeed};
use crate::config::{Config, CoordinateSpace, ModelConfig, ToolProtocol};
use crate::control::{button_from, Controller, Interrupted};
use crate::guard::{self, Verdict};
use crate::llm::{self, ChatModel, Flow, Message, Part, Request, StreamEvent, ToolCall, ToolSpec, Turn};
use crate::{mcp, skills};
use crate::shared::{Annotation, Caption, FeedKind, Mark, Review, Ripple, Shared, Status};
use crate::tools::{self, Action, AnnotateKind};
use crate::transcript::Transcript;
use crate::usage::Usage;
use anyhow::Result;
use crossbeam_channel::{select, Receiver, Sender};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

mod live;

#[derive(Debug, Clone)]
pub enum AgentCmd {
    /// Text from the user (typed, or a transcribed voice phrase).
    Message(String),
    Stop,
    /// Continue after a takeover.
    Resume,
    ApproveReview,
    CancelReview,
    /// Forget the conversation.
    NewSession,
    /// A chat message: answer in text only, no screen and no computer use.
    Chat(String),
    /// Reopen a past conversation (a transcript file) to continue it.
    OpenSession(std::path::PathBuf),
    /// Start (true) or end (false) a live session with a realtime model:
    /// screen video and microphone audio stream straight to the model.
    Live(bool),
}

/// Messages kept in context (older ones are dropped, the task is kept).
const HISTORY_TAIL: usize = 30;
/// Most model calls for one chat reply when it uses skills/MCP tools.
const CHAT_TOOL_ROUNDS: usize = 8;

enum Ev {
    Text(String),
    Thinking(String),
    Call(ToolCall),
    Done(Result<Turn>, Box<dyn ChatModel>),
}

/// What an executed action means for the rest of the turn.
#[derive(PartialEq)]
enum After {
    Continue,
    /// Task finished.
    Finish,
    /// Waiting for the user's answer.
    WaitUser,
    /// The user stopped or took over.
    Interrupt,
}

enum ReviewOutcome {
    Approved,
    Cancelled,
    Stopped,
}

pub struct Agent {
    shared: Arc<Shared>,
    feed: Arc<LiveFeed>,
    usage: Arc<Usage>,
    rx: Receiver<AgentCmd>,
    history: Vec<Message>,
    pending: Vec<String>,
    transcript: Transcript,
    ctl: Option<Controller>,
    brain: Option<(String, Box<dyn ChatModel>)>,
    eyes: Option<(String, Box<dyn ChatModel>)>,
    /// Coordinate convention + frame size for the turn being executed.
    coord_space: CoordinateSpace,
    frame_size: (u32, u32),
    last_turn_at: Instant,
    last_input_at: Option<Instant>,
    /// Native tool calling failed on this server: use Hermes tags instead.
    force_hermes: bool,
    /// Re-sending a turn after a protocol switch: don't echo the user's
    /// text into the feed/transcript a second time.
    replaying: bool,
    /// A reply was already shown/spoken in this task, so `done` needn't
    /// repeat it.
    replied: bool,
    /// The user hung up the live call while an action was waiting (the
    /// review loop read the `Live(false)`): the call ends after it.
    hangup: bool,
    /// The browser the agent last opened, for web pages opened after it.
    browser: Option<String>,
    /// Recent open/quit actions, to stop the model repeating one in a loop.
    repeats: Repeats,
}

/// Opening or quitting the same thing again and again is a loop: the model
/// didn't see the effect yet. The third identical one within the window is
/// refused with a note to look at the screen instead.
#[derive(Default)]
struct Repeats {
    seen: std::collections::VecDeque<(String, Instant)>,
}

impl Repeats {
    const WINDOW: Duration = Duration::from_secs(30);
    const ALLOWED: usize = 2;

    /// Record `key` at `now`; false if it already ran `ALLOWED` times
    /// within the window (and so shouldn't run again).
    fn allow(&mut self, key: &str, now: Instant) -> bool {
        self.seen.retain(|(_, t)| now.duration_since(*t) < Self::WINDOW);
        let times = self.seen.iter().filter(|(k, _)| k == key).count();
        if times >= Self::ALLOWED {
            return false;
        }
        self.seen.push_back((key.to_string(), now));
        true
    }
}

pub fn spawn(shared: Arc<Shared>, feed: Arc<LiveFeed>, usage: Arc<Usage>) -> Sender<AgentCmd> {
    let (tx, rx) = crossbeam_channel::unbounded();
    std::thread::Builder::new()
        .name("agent".into())
        .spawn(move || {
            let save = shared.config.read().privacy.save_transcripts;
            let mut agent = Agent {
                shared,
                feed,
                usage,
                rx,
                history: Vec::new(),
                pending: Vec::new(),
                transcript: Transcript::new(save),
                ctl: None,
                brain: None,
                eyes: None,
                coord_space: CoordinateSpace::Image,
                frame_size: (1, 1),
                last_turn_at: Instant::now(),
                last_input_at: None,
                force_hermes: false,
                replaying: false,
                replied: false,
                hangup: false,
                browser: None,
                repeats: Repeats::default(),
            };
            agent.main_loop();
        })
        .expect("spawn agent thread");
    tx
}

fn model_key(m: &ModelConfig, hermes: bool) -> String {
    // Key fields are included (the inline key only as a hash) so editing a
    // key, key file or URL in Settings rebuilds the client.
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    m.api_key.hash(&mut h);
    format!(
        "{:?}|{}|{}|{:?}|{}|{}|{}|{:?}|{:x}|{}|{}|{}|{:?}",
        m.provider,
        m.base_url,
        m.name,
        m.tool_protocol,
        m.max_tokens,
        hermes,
        m.api_key_env,
        m.api_key_file,
        h.finish(),
        m.temperature,
        m.timeout_secs,
        m.vision,
        m.coordinate_space
    )
}

impl Agent {
    fn main_loop(&mut self) {
        while let Ok(cmd) = self.rx.recv() {
            match cmd {
                AgentCmd::Message(t) => {
                    self.pending.push(t);
                    // Let quick follow-up phrases arrive in the same turn.
                    while let Ok(AgentCmd::Message(more)) = self.rx.try_recv() {
                        self.pending.push(more);
                    }
                    self.run();
                }
                AgentCmd::Chat(t) => self.chat(t),
                AgentCmd::Live(true) => self.live(),
                AgentCmd::NewSession => self.reset(),
                AgentCmd::OpenSession(path) => self.open_session(&path),
                AgentCmd::Stop => self.shared.stop.store(false, Ordering::SeqCst),
                _ => {}
            }
        }
    }

    fn reset(&mut self) {
        self.history.clear();
        self.pending.clear();
        self.force_hermes = false;
        let save = self.shared.config.read().privacy.save_transcripts;
        self.transcript = Transcript::new(save);
        let mut ui = self.shared.ui.lock();
        ui.feed.clear();
        ui.annotations.clear();
        ui.captions.clear();
        ui.live_transcript.clear();
        ui.session_path = None;
        drop(ui);
        self.shared.set_status(Status::Idle);
    }

    /// Chat mode: answer in text, without the screen or computer use. Shares
    /// the conversation with the agent, so "now do it" works after a chat.
    fn chat(&mut self, first: String) {
        self.pending.push(first);
        while let Ok(AgentCmd::Chat(more)) = self.rx.try_recv() {
            self.pending.push(more);
        }
        let cfg = self.cfg();
        self.shared.stop.store(false, Ordering::SeqCst);
        self.shared.chatting.store(true, Ordering::SeqCst);
        self.sync_extensions(&cfg);
        while !self.pending.is_empty() && !self.shared.stop_requested() {
            let said: Vec<String> = std::mem::take(&mut self.pending);
            for p in &said {
                self.shared.push_feed(FeedKind::User, p.clone());
                self.log("user", p);
            }
            self.history.push(Message::User(said.into_iter().map(Part::Text).collect()));
            let mcfg = cfg.active_model().clone();
            let active_skills = skills::active(&cfg.skills);
            let system = chat_system_prompt(&active_skills);
            let mut specs = extension_specs(&active_skills);
            self.shared.set_status(Status::Thinking);
            // Earlier history as plain text; this reply's tool rounds are
            // native calls + results, and only its final text is kept.
            let mut messages = plain_history(&self.history);
            let mut failed = false;
            for round in 0..CHAT_TOOL_ROUNDS {
                // Last round: no tools (and the tool rounds folded into
                // text, which every API accepts), so the model has to answer.
                let last = round + 1 == CHAT_TOOL_ROUNDS;
                let offered: &[ToolSpec] = if last { &[] } else { &specs };
                let sent = if last { plain_history(&messages) } else { messages.clone() };
                match self.stream_turn(&mcfg, &system, offered, Some(sent)) {
                    Ok((turn, executed, after)) => {
                        if executed.is_empty() || after != After::Continue || self.shared.stop_requested() {
                            let text = turn.text.trim().to_string();
                            if !text.is_empty() {
                                self.log("assistant", &text);
                                self.history.push(Message::Assistant { text, calls: vec![] });
                            }
                            break;
                        }
                        let calls: Vec<ToolCall> = executed.iter().map(|(c, _)| c.clone()).collect();
                        messages.push(Message::Assistant { text: turn.text.clone(), calls });
                        for (c, result) in executed {
                            messages.push(Message::ToolResult { call_id: c.id, name: c.name, text: result });
                        }
                        self.shared.set_status(Status::Thinking);
                    }
                    Err(e) => {
                        let msg = format!("{e:#}");
                        // A server without function calling: answer without tools.
                        if !specs.is_empty() && round == 0 && (msg.contains("tool") || msg.contains("function")) {
                            log::warn!("chat with tools failed, retrying without: {msg}");
                            specs.clear();
                            continue;
                        }
                        self.shared.push_feed(FeedKind::Error, msg.clone());
                        self.log("error", &msg);
                        failed = true;
                        break;
                    }
                }
            }
            self.trim_history();
            if failed {
                break;
            }
        }
        if self.shared.stop_requested() {
            self.shared.push_feed(FeedKind::System, "Stopped.");
            crate::speech::stop();
        }
        self.pending.clear();
        self.shared.stop.store(false, Ordering::SeqCst);
        self.shared.chatting.store(false, Ordering::SeqCst);
        self.shared.set_status(Status::Idle);
    }

    /// Load a past conversation into the feed and the model's context, and
    /// keep appending to its transcript.
    fn open_session(&mut self, path: &std::path::Path) {
        self.reset();
        let save = self.shared.config.read().privacy.save_transcripts;
        self.transcript = Transcript::resume(save, path);
        let lines = crate::transcript::read(path);
        let mut ui = self.shared.ui.lock();
        ui.session_path = Some(path.to_path_buf());
        for l in &lines {
            let kind = match l.role.as_str() {
                "user" => FeedKind::User,
                "assistant" => FeedKind::Assistant,
                "action" => FeedKind::Action,
                "error" => FeedKind::Error,
                "system" | "blocked" | "review" => FeedKind::System,
                _ => continue, // "done" repeats the assistant line; "screen" is model-only
            };
            ui.feed.push_back(crate::shared::FeedItem {
                kind,
                text: l.text.clone(),
                at: Instant::now() - Duration::from_secs(60),
            });
        }
        drop(ui);
        for l in lines {
            match l.role.as_str() {
                "user" => self.history.push(Message::User(vec![Part::Text(l.text)])),
                "assistant" => self.history.push(Message::Assistant { text: l.text, calls: vec![] }),
                "action" => self.history.push(Message::Assistant {
                    text: format!("[Did on the computer: {}]", l.text),
                    calls: vec![],
                }),
                _ => {}
            }
        }
        self.trim_history();
        self.shared.repaint();
    }

    /// Write to the transcript, and tell the UI which file holds this
    /// conversation once it exists.
    fn log(&mut self, role: &str, text: &str) {
        self.transcript.log(role, text);
        let path = self.transcript.path().map(|p| p.to_path_buf());
        let mut ui = self.shared.ui.lock();
        if ui.session_path != path {
            ui.session_path = path;
        }
    }

    fn cfg(&self) -> Config {
        self.shared.config.read().clone()
    }

    // ------------------------------------------------------------------
    // Session run
    // ------------------------------------------------------------------

    fn run(&mut self) {
        let cfg = self.cfg();
        if !crate::capture::LiveFeed::screen_access(true) {
            self.shared.push_feed(
                FeedKind::Error,
                "Open Skydive can't see your screen yet. Turn it on in System Settings → \
                 Privacy & Security → Screen Recording, then quit and reopen Open Skydive.",
            );
            self.pending.clear();
            return;
        }
        if self.usage.over_limit(cfg.usage.weekly_limit_hours) {
            self.shared.push_feed(
                FeedKind::Error,
                format!(
                    "Weekly limit of {:.1} h reached. Change [usage] in the config to continue.",
                    cfg.usage.weekly_limit_hours
                ),
            );
            self.pending.clear();
            return;
        }
        if self.ctl.is_none() {
            match Controller::new(self.shared.clone()) {
                Ok(c) => self.ctl = Some(c),
                Err(e) => {
                    self.shared.push_feed(
                        FeedKind::Error,
                        format!("{e:#}. Grant Accessibility permission and try again."),
                    );
                    self.pending.clear();
                    return;
                }
            }
        }

        self.sync_extensions(&cfg);
        let started = Instant::now();
        self.shared.stop.store(false, Ordering::SeqCst);
        self.shared.takeover.store(false, Ordering::SeqCst);
        self.shared.agent_acted.store(false, Ordering::SeqCst);
        self.shared.running.store(true, Ordering::SeqCst);
        if let Some(c) = &self.ctl {
            let (x, y) = c.cursor();
            self.shared.set_agent_pos(x, y);
        }
        self.shared.agent_cursor_visible.store(true, Ordering::SeqCst);
        self.feed.set_active(true);
        self.usage.begin();
        self.last_turn_at = started - Duration::from_secs(2);
        self.last_input_at = None;
        self.replied = false;

        let outcome = self.turns(&cfg, started);
        if let Err(e) = outcome {
            self.shared.push_feed(FeedKind::Error, format!("{e:#}"));
            self.log("error", &format!("{e:#}"));
        }

        if self.shared.stop_requested() {
            self.shared.push_feed(FeedKind::System, "Stopped.");
            self.log("system", "stopped by user");
            crate::speech::stop();
        }
        *self.shared.last_task_end.lock() = Some(Instant::now());
        self.shared.running.store(false, Ordering::SeqCst);
        self.shared.stop.store(false, Ordering::SeqCst);
        self.shared.takeover.store(false, Ordering::SeqCst);
        self.shared.voice_paused.store(false, Ordering::SeqCst);
        self.shared.agent_cursor_visible.store(false, Ordering::SeqCst);
        self.feed.set_active(false);
        self.usage.end();
        self.shared.ui.lock().usage_hours_this_week = self.usage.hours_this_week();
        self.shared.set_status(Status::Idle);
    }

    fn turns(&mut self, cfg: &Config, started: Instant) -> Result<()> {
        // First frame: the feed may still be spinning up.
        self.feed.wait_newer_than(started - Duration::from_millis(300), Duration::from_secs(3));
        let mut retried_protocol = false;

        for _ in 0..cfg.behavior.max_turns.max(1) {
            self.drain_commands();
            if self.shared.stop_requested() {
                return Ok(());
            }
            if self.shared.takeover.load(Ordering::SeqCst) && !self.wait_resume() {
                return Ok(());
            }

            // Fresh frames: after input, wait until the screen has reacted
            // and settled (returns as soon as it has).
            let fastest = cfg.behavior.speed == crate::config::SpeedTier::Fastest;
            if let Some(t) = self.last_input_at {
                let max = if fastest { 700 } else { 1500 };
                self.feed.wait_settled(t, Duration::from_millis(max));
            }
            let n = if fastest { 1 } else { cfg.capture.frames_per_turn.max(1) };
            let frames = self.feed.frames_since(self.last_turn_at, n);
            if frames.is_empty() {
                anyhow::bail!(
                    "No screen frames. Grant Screen Recording permission to Open Skydive (or your terminal) and restart it."
                );
            }
            self.last_turn_at = Instant::now();

            let brain_cfg = cfg.active_model().clone();
            let use_eyes = !brain_cfg.vision;
            self.coord_space = if use_eyes {
                cfg.eyes.as_ref().map(|e| e.coordinate_space).unwrap_or(CoordinateSpace::Image)
            } else {
                brain_cfg.coordinate_space
            };
            let last = frames.last().cloned().expect("non-empty");
            self.frame_size = (last.width, last.height);

            // Compose the turn's user message.
            let mut parts = Vec::new();
            let said: Vec<String> = std::mem::take(&mut self.pending);
            let first = !self.history.iter().any(|m| matches!(m, Message::User(_)));
            for p in said.iter() {
                if !self.replaying {
                    self.shared.push_feed(FeedKind::User, p.clone());
                    self.log("user", p);
                }
                parts.push(Part::Text(if first {
                    format!("Task from the user: {p}")
                } else {
                    format!("The user says (newest instruction, it takes priority): {p}")
                }));
            }
            if use_eyes {
                let desc = self.describe_screen(cfg, &frames)?;
                self.log("screen", &desc);
                parts.push(Part::Text(format!("Screen description (from the live feed):\n{desc}")));
            } else {
                parts.push(Part::Text(format!(
                    "Live screen feed, {} frame(s), oldest first:",
                    frames.len()
                )));
                let now = Instant::now();
                for f in &frames {
                    let age = now.duration_since(f.at).as_secs_f32();
                    parts.push(Part::Text(if age < 0.15 {
                        "now:".to_string()
                    } else {
                        format!("{age:.1}s ago:")
                    }));
                    parts.push(Part::Image(f.base64()));
                }
            }
            self.replaying = false;
            self.history.push(Message::User(parts));

            let active_skills = skills::active(&cfg.skills);
            let mut system = self.system_prompt(cfg, &brain_cfg, use_eyes, false);
            system.push_str(&extensions_prompt(&active_skills, false));
            let mut specs = tools::specs();
            specs.extend(extension_specs(&active_skills));
            self.shared.set_status(Status::Thinking);

            let (turn, executed, after) = match self.stream_turn(&brain_cfg, &system, &specs, None) {
                Ok(r) => r,
                Err(e) => {
                    let msg = format!("{e:#}");
                    // Servers/models without function calling: retry the
                    // same turn with Hermes tags in plain text.
                    let tool_problem = msg.contains("tool") || msg.contains("function");
                    if tool_problem
                        && !retried_protocol
                        && brain_cfg.tool_protocol == ToolProtocol::Native
                        && !self.force_hermes
                    {
                        retried_protocol = true;
                        self.force_hermes = true;
                        self.shared.push_feed(
                            FeedKind::System,
                            "This model has no native tool calling; switching to Hermes-style tool tags.",
                        );
                        self.history.pop();
                        let mut again = said;
                        again.append(&mut self.pending);
                        self.pending = again;
                        self.replaying = true;
                        continue;
                    }
                    return Err(e);
                }
            };

            // Record the turn. Only calls that actually ran are kept, each
            // with its result, so the history is always well-formed.
            let narration = turn.text.trim().to_string();
            if !narration.is_empty() {
                self.log("assistant", &narration);
            }
            let calls: Vec<ToolCall> = executed.iter().map(|(c, _)| c.clone()).collect();
            self.history.push(Message::Assistant { text: turn.text.clone(), calls });
            for (c, result) in executed.iter() {
                self.history.push(Message::ToolResult {
                    call_id: c.id.clone(),
                    name: c.name.clone(),
                    text: result.clone(),
                });
            }
            self.trim_history();

            self.drain_commands();
            let mut more_from_user = !self.pending.is_empty();
            let ending = matches!(after, After::Finish | After::WaitUser)
                || (after == After::Continue && executed.is_empty() && !turn.aborted);
            if ending && !more_from_user {
                // Like a call: don't hang up while the user is mid-sentence.
                more_from_user = self.await_user_tail();
            }
            match after {
                After::Finish | After::WaitUser if !more_from_user => return Ok(()),
                After::Finish | After::WaitUser => continue,
                After::Interrupt => {
                    if self.shared.stop_requested() {
                        return Ok(());
                    }
                    continue; // takeover: loop waits for resume
                }
                After::Continue => {}
            }
            if executed.is_empty() && !turn.aborted {
                // A plain reply with no action: show it and wait for the
                // user, unless they already said more while it was replying.
                if !narration.is_empty() {
                    // Already written to the transcript with the turn above.
                    self.show_reply(&narration, false);
                }
                if !more_from_user {
                    return Ok(());
                }
            }
        }
        self.shared.push_feed(FeedKind::System, "Reached the turn limit for this task.");
        Ok(())
    }

    fn trim_history(&mut self) {
        if self.history.len() <= HISTORY_TAIL + 1 {
            return;
        }
        // Keep the first user message (the task) and a tail starting at a
        // user message so tool calls and results stay paired.
        let mut start = self.history.len() - HISTORY_TAIL;
        while start < self.history.len() && !matches!(self.history[start], Message::User(_)) {
            start += 1;
        }
        if start >= self.history.len() || start <= 1 {
            return;
        }
        let first = self.history[0].without_images();
        let mut tail = self.history.split_off(start);
        self.history.clear();
        self.history.push(first);
        self.history.push(Message::Assistant {
            text: "(earlier steps omitted)".into(),
            calls: vec![],
        });
        self.history.append(&mut tail);
    }

    // ------------------------------------------------------------------
    // Model streaming
    // ------------------------------------------------------------------

    fn brain_model(&mut self, mcfg: &ModelConfig) -> Result<Box<dyn ChatModel>> {
        let mut m = mcfg.clone();
        if self.force_hermes {
            m.tool_protocol = ToolProtocol::Hermes;
        }
        let key = model_key(&m, self.force_hermes);
        if let Some((k, model)) = self.brain.take()
            && k == key {
                return Ok(model);
            }
        llm::build(&m)
    }

    #[allow(clippy::type_complexity)]
    fn stream_turn(
        &mut self,
        mcfg: &ModelConfig,
        system: &str,
        specs: &[ToolSpec],
        chat: Option<Vec<Message>>,
    ) -> Result<(Turn, Vec<(ToolCall, String)>, After)> {
        let chat_mode = chat.is_some();
        let model = self.brain_model(mcfg)?;
        let key = model_key(
            &ModelConfig {
                tool_protocol: if self.force_hermes { ToolProtocol::Hermes } else { mcfg.tool_protocol },
                ..mcfg.clone()
            },
            self.force_hermes,
        );

        // Only the newest user message keeps its images.
        let n = self.history.len();
        let messages: Vec<Message> = chat.unwrap_or_else(|| {
            self.history
                .iter()
                .enumerate()
                .map(|(i, m)| if i + 1 < n && m.has_images() { m.without_images() } else { m.clone() })
                .collect()
        });
        let system = system.to_string();
        let specs = specs.to_vec();
        let (tx, rx) = crossbeam_channel::unbounded::<Ev>();
        std::thread::Builder::new().name("model-stream".into()).spawn(move || {
            let req = Request { system: &system, messages: &messages, tools: &specs };
            let tx2 = tx.clone();
            let result = model.stream(&req, &mut |e| {
                let ev = match e {
                    StreamEvent::Text(t) => Ev::Text(t.to_string()),
                    StreamEvent::Thinking(t) => Ev::Thinking(t.to_string()),
                    StreamEvent::Call(c) => Ev::Call(c),
                };
                if tx2.send(ev).is_err() { Flow::Abort } else { Flow::Continue }
            });
            let _ = tx.send(Ev::Done(result, model));
        })?;

        let mut text = String::new();
        let mut executed: Vec<(ToolCall, String)> = Vec::new();
        let mut after = After::Continue;
        let mut narrating = false;
        let mut thinking_shown = 0usize;
        // Chat replies are read aloud sentence by sentence as they stream.
        let (speak, voice) = {
            let c = self.shared.config.read();
            (chat_mode && c.voice.speak_replies, crate::speech::Settings::from(&c.voice))
        };
        let mut spoken = 0usize;
        if speak {
            crate::speech::stop();
        }

        loop {
            select! {
                recv(rx) -> ev => match ev {
                    Ok(Ev::Text(t)) => {
                        text.push_str(&t);
                        if chat_mode {
                            self.shared.stream_feed(FeedKind::Assistant, &t);
                            if speak {
                                let sp = crate::speech::speakable(&text);
                                while let Some(e) = crate::speech::sentence_end(&sp, spoken) {
                                    crate::speech::queue(&sp[spoken..e], &voice);
                                    spoken = e;
                                }
                            }
                        } else if after == After::Continue {
                            self.shared.stream_feed(FeedKind::Thought, &t);
                            narrating = true;
                        }
                    }
                    Ok(Ev::Thinking(t)) => {
                        // Show a little of the reasoning so the bar feels
                        // alive on slow reasoning models.
                        if thinking_shown < 160 {
                            thinking_shown += t.len();
                            log::debug!("thinking: {t}");
                        }
                    }
                    Ok(Ev::Call(c)) => {
                        if after != After::Continue {
                            continue; // ignore calls after done/interrupt
                        }
                        if narrating {
                            narrating = false;
                        }
                        // Chat mode has only skills and MCP tools.
                        let (result, a) = if chat_mode {
                            self.execute_extension(&c).unwrap_or_else(|| {
                                (format!("error: {} is not available in chat mode", c.name), After::Continue)
                            })
                        } else {
                            self.execute(&c)
                        };
                        executed.push((c, result));
                        after = a;
                        if after != After::Continue {
                            // Returning drops the receiver, which aborts the
                            // stream; the worker is not waited for.
                            let turn = Turn { text, calls: vec![], aborted: true };
                            return Ok((turn, executed, after));
                        }
                    }
                    Ok(Ev::Done(result, model)) => {
                        self.brain = Some((key, model));
                        let mut turn = result?;
                        if speak {
                            let sp = crate::speech::speakable(&text);
                            if let Some(rest) = sp.get(spoken..) {
                                crate::speech::queue(rest, &voice);
                            }
                        }
                        turn.text = text;
                        return Ok((turn, executed, after));
                    }
                    Err(_) => anyhow::bail!("model stream ended unexpectedly"),
                },
                recv(self.rx) -> cmd => match cmd {
                    Ok(AgentCmd::Message(t)) | Ok(AgentCmd::Chat(t)) => self.pending.push(t),
                    Ok(AgentCmd::Stop) => self.shared.request_stop(),
                    Ok(AgentCmd::NewSession) | Ok(AgentCmd::OpenSession(_)) => self.shared.request_stop(),
                    Ok(_) => {}
                    Err(_) => anyhow::bail!("agent channel closed"),
                },
                default(Duration::from_millis(40)) => {}
            }
            if self.shared.stop_requested() || self.shared.takeover.load(Ordering::SeqCst) {
                let turn = Turn { text, calls: vec![], aborted: true };
                return Ok((turn, executed, After::Interrupt));
            }
        }
    }

    /// Eyes + brain: a vision model turns frames into text for a text-only
    /// model such as Hermes.
    fn describe_screen(&mut self, cfg: &Config, frames: &[Frame]) -> Result<String> {
        let eyes_cfg = cfg.eyes.clone().ok_or_else(|| {
            anyhow::anyhow!(
                "[model] has vision = false but no [eyes] model is configured to describe the screen"
            )
        })?;
        let key = model_key(&eyes_cfg, false);
        let model = match self.eyes.take() {
            Some((k, m)) if k == key => m,
            _ => llm::build(&eyes_cfg)?,
        };
        let (w, h) = self.frame_size;
        let coords = coordinate_rules(eyes_cfg.coordinate_space, w, h);
        let task: String = self
            .history
            .iter()
            .find_map(|m| match m {
                Message::User(p) => p.iter().find_map(|x| match x {
                    Part::Text(t) => Some(t.clone()),
                    _ => None,
                }),
                _ => None,
            })
            .or_else(|| self.pending.first().cloned())
            .unwrap_or_default();
        let system = format!(
            "You are the eyes of a computer-use agent that cannot see. Describe the screen \
             precisely so it can act. {coords}\n\nOutput, concisely:\n1. Active app and window title.\n\
             2. Every visible interactive element (buttons, fields, links, tabs, menu items, \
             icons) as `label — type — (x, y)` using the element's centre.\n3. Important visible \
             text, selected/focused element, dialogs, errors, loading state.\n4. What changed \
             across the frames, if anything."
        );
        let mut parts = vec![Part::Text(format!("Context, the user's task: {task}"))];
        for f in frames {
            parts.push(Part::Image(f.base64()));
        }
        let messages = vec![Message::User(parts)];
        let text = model.complete_text(&Request { system: &system, messages: &messages, tools: &[] });
        self.eyes = Some((key, model));
        text
    }

    fn system_prompt(&self, cfg: &Config, m: &ModelConfig, text_only: bool, live: bool) -> String {
        let (sw, sh) = self.ctl.as_ref().map(|c| c.screen_size()).unwrap_or((1440, 900));
        let (w, h) = self.frame_size;
        let os = std::env::consts::OS;
        let os_name = match os {
            "macos" => "macOS (use cmd for shortcuts)",
            "windows" => "Windows (use ctrl / win for shortcuts)",
            _ => "Linux (use ctrl for shortcuts)",
        };
        let see = if text_only {
            "You cannot see images: each turn includes a precise text description of the live \
             screen with element coordinates. Use those coordinates as given."
                .to_string()
        } else {
            format!(
                "Each turn you receive the newest frames of a live video feed of the screen \
                 ({w}x{h} pixels), oldest first. The last frame is the screen right now; \
                 earlier frames show how it changed (loading, animations, your last actions)."
            )
        };
        let coords = coordinate_rules(self.coord_space, w, h);
        let _ = m;
        format!(
            "You are Open Skydive, an assistant that operates this computer for the user in real \
             time. You see the screen and act with the mouse and keyboard while the user watches, \
             and the user can talk to you, correct you or redirect you at any moment.\n\n\
             Computer: {os_name}, main display {sw}x{sh} points.\n{see}\n{coords}\n\n\
             How to work:\n\
             - Be fast. When confident, do several actions in one turn (e.g. click a field, \
               type, press enter) instead of one per turn. Prefer keyboard shortcuts, open_app \
               and open_url over hunting with the mouse.\n\
             - Begin each turn with one short sentence (under 15 words) saying what you see or \
               are doing; it is shown live to the user. Then call tools.\n\
             - Verify results in the next frames before building on them. If something didn't \
               work, try another way.\n\
             - The user's newest message always takes priority over earlier instructions.\n\
             - The user often speaks, and speech arrives in pieces as they pause: a message \
               like \"and then open LinkedIn\" continues the earlier request, so do the whole \
               thing. Only call done when every part of what they asked is finished.\n\
             - Keep spoken replies short and natural, one or two sentences, like a person on \
               a call.\n\
             - When the user wants to learn how to do something or asks where something is, \
               show them: use annotate (circle, arrow, box, spotlight or text, with a short \
               label) to point on screen instead of clicking, and {explain_guidance}.\n\
             - Before anything that sends a message/email/post, submits a form or payment, \
               makes a purchase, shares, or permanently deletes, set \"sensitive\": true and a \
               short \"reason\"; the user gets a few seconds to review.\n\
             - {reply_guidance}\n\
             - Call done with a one-sentence summary when the task is complete. {question_guidance}\n\
             - Open Skydive's own control bar and overlay are not visible in the frames.\n\
             - Overlay colours can be changed with set_overlay_style when the user asks.\n\
             - For fast, repetitive visual reactions (games, \"click X whenever it appears\", \
               waiting for a button to appear and then clicking it) use reflex: it watches the \
               screen locally and reacts in milliseconds, far faster than turns. Give the \
               target's hex colour from the frames and a tight region.\n\
             Mouse speed setting: {:?}. Today is {}.",
            cfg.behavior.mouse_speed,
            chrono::Local::now().format("%A %Y-%m-%d"),
            explain_guidance = if live { "explain aloud" } else { "explain with say" },
            reply_guidance = if live {
                "Speak answers directly in audio; keep them short. Use ask_user only if you truly cannot continue without an answer."
            } else {
                "Use say for answers and things the user should read; keep it short. Use ask_user only if you truly cannot continue without an answer."
            },
            question_guidance = if live {
                "If the request was a question, answer aloud and then call done."
            } else {
                "If the request was a question, answer with say and then call done."
            },
        )
    }

    // ------------------------------------------------------------------
    // Actions
    // ------------------------------------------------------------------

    /// Our chat window is left out of the model's screen capture, so the
    /// model can aim at what's behind it: move it out of the way first, or
    /// the click lands on our own window.
    fn clear_way(&self, x: i32, y: i32) {
        let p = egui::pos2(x as f32, y as f32);
        // The floating bar/orb: let this click pass through it.
        if self.shared.ui.lock().bar_rect.is_some_and(|r| r.expand(4.0).contains(p)) {
            log::info!("letting the click at ({x}, {y}) through the bar");
            self.shared.ui.lock().bar_click_through_until = Some(Instant::now() + Duration::from_millis(1500));
            self.shared.repaint();
            let until = Instant::now() + Duration::from_millis(500);
            while !self.shared.ui.lock().bar_click_through && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(10));
            }
            // The window server applies the change after the frame.
            std::thread::sleep(Duration::from_millis(60));
        }
        let covers = self.shared.ui.lock().chat_rect.is_some_and(|r| r.contains(p));
        if !covers {
            return;
        }
        log::info!("moving the chat window behind: the click at ({x}, {y}) is under it");
        self.shared.ui.lock().lower_chat = true;
        self.shared.repaint();
        let until = Instant::now() + Duration::from_millis(400);
        while self.shared.ui.lock().lower_chat && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(10));
        }
        // The window server applies the reorder on the next frame.
        std::thread::sleep(Duration::from_millis(40));
    }

    fn to_screen(&self, x: f64, y: f64) -> (i32, i32) {
        let (sw, sh) = self.ctl.as_ref().map(|c| c.screen_size()).unwrap_or((1440, 900));
        let (fx, fy) = match self.coord_space {
            CoordinateSpace::Normalized1000 => (x / 1000.0, y / 1000.0),
            CoordinateSpace::Image => (
                x / self.frame_size.0.max(1) as f64,
                y / self.frame_size.1.max(1) as f64,
            ),
        };
        (
            (fx.clamp(0.0, 1.0) * sw as f64).round() as i32,
            (fy.clamp(0.0, 1.0) * sh as f64).round() as i32,
        )
    }

    /// Connect configured MCP servers (cheap when unchanged) and give ones
    /// that are just starting a moment, so their tools are offered.
    fn sync_extensions(&self, cfg: &Config) {
        let hub = mcp::Hub::global();
        hub.sync(&cfg.mcp.servers);
        hub.wait_ready(Duration::from_millis(1500));
    }

    /// Run a skill or MCP tool call. `None` when the call is neither.
    fn execute_extension(&mut self, call: &ToolCall) -> Option<(String, After)> {
        if call.name == skills::TOOL {
            let cfg = self.shared.config.read().skills.clone();
            let name = call.args.get("name").and_then(|v| v.as_str()).unwrap_or("?");
            let desc = match call.args.get("file").and_then(|v| v.as_str()).filter(|f| !f.trim().is_empty()) {
                Some(f) => format!("Reading skill {name}: {f}"),
                None => format!("Using skill: {name}"),
            };
            self.shared.push_feed(FeedKind::Action, desc.clone());
            self.log("action", &format!("{desc} {}", call.args));
            return Some(match skills::use_skill(&cfg, &call.args) {
                Ok(text) => (text, After::Continue),
                Err(e) => (format!("error: {e:#}"), After::Continue),
            });
        }
        let tool = mcp::Hub::global().find(&call.name)?;
        let desc = format!("Using {}: {}", tool.server, tool.name.replace('_', " "));
        if mcp_needs_review(&tool, &call.args) {
            let reason = call
                .args
                .get("reason")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .unwrap_or_else(|| format!("{} can change or delete data", tool.name));
            match self.review(&desc, &reason, true) {
                ReviewOutcome::Approved => {}
                ReviewOutcome::Cancelled => {
                    self.shared.push_feed(FeedKind::System, format!("Cancelled: {reason}"));
                    self.log("review", &format!("cancelled: {reason}"));
                    return Some((
                        "The user cancelled this action during review. Do not retry it unless they ask.".into(),
                        After::Continue,
                    ));
                }
                ReviewOutcome::Stopped => return Some(("stopped by the user".into(), After::Interrupt)),
            }
        }
        self.shared.set_status(Status::Acting(desc.clone()));
        self.shared.push_feed(FeedKind::Action, desc.clone());
        self.log("action", &format!("{desc} {}", call.args));

        // The call can take a while (a page load, a download): run it aside
        // so Stop still works.
        let (tx, rx) = crossbeam_channel::bounded(1);
        let (name, args) = (call.name.clone(), mcp_args(&tool, &call.args));
        let spawned = std::thread::Builder::new().name("mcp-call".into()).spawn(move || {
            let _ = tx.send(mcp::Hub::global().call(&name, &args));
        });
        if let Err(e) = spawned {
            return Some((format!("error: {e}"), After::Continue));
        }
        let result = loop {
            if self.shared.stop_requested() {
                return Some(("stopped by the user".into(), After::Interrupt));
            }
            match rx.recv_timeout(Duration::from_millis(50)) {
                Ok(r) => break r,
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                    self.drain_commands();
                }
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                    break Err(anyhow::anyhow!("the tool call ended unexpectedly"));
                }
            }
        };
        // Browser tools change the screen: let the next turn wait for it.
        self.last_input_at = Some(Instant::now());
        if self.shared.status() != Status::Thinking {
            self.shared.set_status(Status::Thinking);
        }
        Some(match result {
            Ok(text) => (text, After::Continue),
            Err(e) => {
                self.shared.push_feed(FeedKind::Error, format!("{desc} failed: {e:#}"));
                (format!("error: {e:#}"), After::Continue)
            }
        })
    }

    fn execute(&mut self, call: &ToolCall) -> (String, After) {
        if let Some(r) = self.execute_extension(call) {
            return r;
        }
        let planned = match tools::parse(call) {
            Ok(p) => p,
            Err(e) => {
                log::warn!("bad tool call {}: {e:#}", call.name);
                return (format!("error: {e:#}"), After::Continue);
            }
        };
        let desc = planned.action.describe();

        let review_req = match guard::check(&planned) {
            Verdict::Allow => None,
            Verdict::Block(why) => {
                self.shared.push_feed(FeedKind::Error, why.clone());
                self.log("blocked", &format!("{desc}: {why}"));
                return (why, After::Continue);
            }
            Verdict::Review(reason) => Some((reason, false)),
            Verdict::Confirm(reason) => Some((reason, true)),
        };
        if let Some((reason, wait)) = review_req {
            match self.review(&desc, &reason, wait) {
                ReviewOutcome::Approved => {}
                ReviewOutcome::Cancelled => {
                    self.shared.push_feed(FeedKind::System, format!("Cancelled: {reason}"));
                    self.log("review", &format!("cancelled: {reason}"));
                    return (
                        "The user cancelled this action during review. Do not retry it unless they ask.".into(),
                        After::Continue,
                    );
                }
                ReviewOutcome::Stopped => return ("stopped by the user".into(), After::Interrupt),
            }
        }

        if matches!(
            planned.action,
            Action::OpenApp { .. } | Action::OpenUrl { .. } | Action::QuitApp { .. } | Action::ComposeEmail { .. }
        )
            && !self.repeats.allow(&desc, Instant::now())
        {
            log::info!("skipped a repeated action: {desc}");
            return (
                format!(
                    "skipped: \"{desc}\" already ran twice just now and it worked. Don't repeat it. Look at the \
                     newest screen; if it still isn't right, tell the user what you see and ask."
                ),
                After::Continue,
            );
        }

        if planned.action.is_input() {
            self.shared.set_status(Status::Acting(desc.clone()));
            self.shared.push_feed(FeedKind::Action, desc.clone());
            self.log("action", &format!("{desc} {}", call.args));
        }

        let result = self.perform(&planned.action);
        if planned.action.is_input() {
            self.last_input_at = Some(Instant::now());
        }
        match result {
            Ok((text, after)) => {
                if after == After::Continue && self.shared.status() != Status::Thinking {
                    self.shared.set_status(Status::Thinking);
                }
                (text, after)
            }
            Err(e) if e.downcast_ref::<Interrupted>().is_some() => {
                let took_over = self.shared.takeover.load(Ordering::SeqCst);
                (
                    if took_over {
                        "interrupted: the user took control of the mouse".into()
                    } else {
                        "stopped by the user".into()
                    },
                    After::Interrupt,
                )
            }
            Err(e) => {
                self.shared.push_feed(FeedKind::Error, format!("{desc} failed: {e:#}"));
                (format!("error: {e:#}"), After::Continue)
            }
        }
    }

    fn perform(&mut self, action: &Action) -> Result<(String, After)> {
        let ok = |s: &str| Ok((s.to_string(), After::Continue));
        match action {
            Action::Click { x, y, button, clicks } => {
                let (sx, sy) = self.to_screen(*x, *y);
                self.clear_way(sx, sy);
                self.ripple(sx, sy);
                self.ctl_mut()?.click(sx, sy, button_from(button), *clicks)?;
                ok("ok")
            }
            Action::Move { x, y } => {
                let (sx, sy) = self.to_screen(*x, *y);
                self.ctl_mut()?.move_to(sx, sy)?;
                ok("ok")
            }
            Action::Drag { x1, y1, x2, y2 } => {
                let a = self.to_screen(*x1, *y1);
                let b = self.to_screen(*x2, *y2);
                self.clear_way(a.0, a.1);
                self.ctl_mut()?.drag(a, b)?;
                ok("ok")
            }
            Action::Scroll { x, y, dx, dy } => {
                let (sx, sy) = self.to_screen(*x, *y);
                self.clear_way(sx, sy);
                // Model: dy > 0 = up. enigo: positive = down.
                self.ctl_mut()?.scroll(sx, sy, *dx, -*dy)?;
                ok("ok")
            }
            Action::Type { text } => {
                self.ctl_mut()?.type_text(text)?;
                ok("ok")
            }
            Action::Key { combo } => {
                // cmd+q quits whatever is in front: say which, so the model
                // knows (it often means another app).
                let quits = guard::normalise_combo(combo) == guard::normalise_combo("cmd+q");
                let front = if quits { crate::apps::front() } else { None };
                self.ctl_mut()?.key_combo(combo)?;
                match front {
                    Some(app) => ok(&format!("ok; that quit {app}, the app in front. To quit a named app use quit_app.")),
                    None => ok("ok"),
                }
            }
            Action::Wait { seconds } => {
                self.shared.set_status(Status::Acting(format!("Waiting {seconds:.1}s")));
                let until = Instant::now() + Duration::from_secs_f64(*seconds);
                while Instant::now() < until {
                    if self.shared.stop_requested() || self.shared.takeover.load(Ordering::SeqCst) {
                        return Err(Interrupted.into());
                    }
                    std::thread::sleep(Duration::from_millis(30));
                }
                self.last_input_at = Some(Instant::now());
                ok("ok")
            }
            Action::OpenApp { name } => {
                open_app(name)?;
                if crate::apps::is_browser(name) {
                    self.browser = Some(name.clone());
                }
                ok(&match crate::apps::wait_front(name, Duration::from_millis(1500)) {
                    Some(f) if crate::apps::same_app(&f, name) => format!("ok; {f} is in front"),
                    Some(f) => format!("ok; {name} is starting ({f} is still in front). Don't open it again; wait for it."),
                    None => "ok".to_string(),
                })
            }
            Action::OpenUrl { url, app } if url.trim().to_lowercase().starts_with("mailto:") => {
                // The user's mail handler, not a browser tab.
                let _ = app;
                open_target(url.trim())?;
                ok("ok; opened in the default mail app")
            }
            Action::OpenUrl { url, app } => {
                let url = if url.contains("://") { url.clone() } else { format!("https://{url}") };
                let front = crate::apps::front().filter(|f| crate::apps::is_browser(f));
                let browser = app.clone().or(front).or_else(|| self.browser.clone());
                match &browser {
                    Some(b) => {
                        open_url_in(&url, b)?;
                        self.browser = Some(b.clone());
                        ok(&format!("ok; opened in {b}"))
                    }
                    None => {
                        open_target(&url)?;
                        ok("ok; opened in the default browser")
                    }
                }
            }
            Action::ComposeEmail { to, subject, body, client } => {
                if client.as_deref().is_some_and(|c| c.trim().eq_ignore_ascii_case("mail")) {
                    open_url_in(&mailto_url(to, subject, body), "Mail")?;
                    return ok("ok; a new Apple Mail message is open with To, Subject and body filled in. \
                               Check it on screen; it is not sent.");
                }
                let url = gmail_compose_url(to, subject, body);
                let front = crate::apps::front().filter(|f| crate::apps::is_browser(f));
                match front.or_else(|| self.browser.clone()) {
                    Some(b) => {
                        open_url_in(&url, &b)?;
                        self.browser = Some(b);
                    }
                    None => open_target(&url)?,
                }
                ok("ok; a Gmail compose window is opening with To, Subject and body filled in. Check it on \
                    screen; it is not sent. If Gmail shows a sign-in page, ask the user to sign in.")
            }
            Action::QuitApp { name } => {
                let said = crate::apps::quit(name);
                if self.browser.as_deref().is_some_and(|b| crate::apps::same_app(b, name)) {
                    self.browser = None;
                }
                ok(&said)
            }
            Action::Annotate { kind, points, radius, label, seconds } => {
                self.annotate(kind, points, *radius, label.clone(), *seconds);
                self.shared.push_feed(
                    FeedKind::Action,
                    format!("{}{}", action.describe(), label.as_ref().map(|l| format!(" \u{201c}{l}\u{201d}")).unwrap_or_default()),
                );
                ok("drawn on the overlay")
            }
            Action::ClearOverlay => {
                self.shared.ui.lock().annotations.clear();
                self.shared.repaint();
                ok("ok")
            }
            Action::SetOverlayStyle { background, text, accent } => {
                let mut changed = Vec::new();
                {
                    let mut guard = self.shared.config.write();
                    let c: &mut Config = &mut guard;
                    let o = &mut c.overlay;
                    for (field, value) in [
                        (&mut o.background, background),
                        (&mut o.text, text),
                        (&mut o.accent, accent),
                    ] {
                        if let Some(v) = value
                            && crate::config::parse_hex_color(v).is_some() {
                                *field = v.clone();
                                changed.push(v.clone());
                            }
                    }
                    if let Err(e) = c.save() {
                        log::warn!("saving config: {e:#}");
                    }
                }
                self.shared.repaint();
                if changed.is_empty() {
                    ok("no valid colours given; use hex like #1E293B")
                } else {
                    ok("overlay style updated")
                }
            }
            Action::Say { text } => {
                self.reply(text);
                ok("shown to the user")
            }
            Action::AskUser { question } => {
                self.reply(question);
                Ok(("asked; waiting for the user's answer".into(), After::WaitUser))
            }
            Action::Reflex(spec) => {
                // Model-space region -> screen points, then a local loop.
                let region = spec.region.map(|(x, y, w, h)| {
                    let (x0, y0) = self.to_screen(x, y);
                    let (x1, y1) = self.to_screen(x + w, y + h);
                    (x0.min(x1), y0.min(y1), (x1 - x0).abs().max(1), (y1 - y0).abs().max(1))
                });
                self.shared.set_status(Status::Acting(spec.describe()));
                let shared = self.shared.clone();
                let report = crate::reflex::run(self.ctl_mut()?, &shared, spec, region)?;
                self.last_input_at = Some(Instant::now());
                let summary = report.summary();
                self.shared.push_feed(FeedKind::System, summary.clone());
                self.log("reflex", &summary);
                if matches!(report.stop, crate::reflex::StopReason::Stopped | crate::reflex::StopReason::TakenOver) {
                    return Err(Interrupted.into());
                }
                ok(&summary)
            }
            Action::Done { summary } => {
                // In a live call the model says its own summary out loud.
                let live = self.shared.live.load(Ordering::SeqCst);
                if !summary.trim().is_empty() && !self.replied && !live {
                    self.reply(summary);
                }
                self.log("done", summary);
                Ok(("done".into(), After::Finish))
            }
        }
    }

    fn ctl_mut(&mut self) -> Result<&mut Controller> {
        self.ctl
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("input control unavailable"))
    }

    fn ripple(&self, x: i32, y: i32) {
        self.shared.ui.lock().ripples.push(Ripple { x: x as f32, y: y as f32, created: Instant::now() });
    }

    fn annotate(
        &self,
        kind: &AnnotateKind,
        points: &[(f64, f64)],
        radius: Option<f64>,
        label: Option<String>,
        seconds: Option<f64>,
    ) {
        let pts: Vec<(f32, f32)> = points
            .iter()
            .map(|(x, y)| {
                let (sx, sy) = self.to_screen(*x, *y);
                (sx as f32, sy as f32)
            })
            .collect();
        let Some(&(x, y)) = pts.first() else { return };
        let second = pts.get(1).copied();
        let rect = |(x1, y1): (f32, f32), (x2, y2): (f32, f32)| {
            (x1.min(x2), y1.min(y2), (x2 - x1).abs().max(4.0), (y2 - y1).abs().max(4.0))
        };
        let scale = {
            let (sw, _) = self.ctl.as_ref().map(|c| c.screen_size()).unwrap_or((1440, 900));
            match self.coord_space {
                CoordinateSpace::Normalized1000 => sw as f64 / 1000.0,
                CoordinateSpace::Image => sw as f64 / self.frame_size.0.max(1) as f64,
            }
        };
        let mark = match kind {
            AnnotateKind::Circle => Mark::Circle {
                x,
                y,
                r: radius.map(|r| (r * scale) as f32).unwrap_or(36.0).clamp(10.0, 600.0),
            },
            AnnotateKind::Box => {
                let (bx, by, bw, bh) = second.map(|s| rect((x, y), s)).unwrap_or((x - 40.0, y - 20.0, 80.0, 40.0));
                Mark::Box { x: bx, y: by, w: bw, h: bh }
            }
            AnnotateKind::Spotlight => {
                let (bx, by, bw, bh) = second.map(|s| rect((x, y), s)).unwrap_or((x - 80.0, y - 40.0, 160.0, 80.0));
                Mark::Spotlight { x: bx, y: by, w: bw, h: bh }
            }
            AnnotateKind::Arrow => {
                let (x2, y2) = second.unwrap_or((x + 80.0, y + 80.0));
                Mark::Arrow { x1: x, y1: y, x2, y2 }
            }
            AnnotateKind::Draw => Mark::Path { points: pts.clone() },
            AnnotateKind::Text => Mark::Text { x, y },
        };
        let default_secs = self.shared.config.read().overlay.annotation_seconds as f64;
        self.shared.ui.lock().annotations.push(Annotation {
            mark,
            label,
            created: Instant::now(),
            ttl: Duration::from_secs_f64(seconds.unwrap_or(default_secs).clamp(1.0, 600.0)),
        });
        self.shared.repaint();
    }

    /// Show a reply on screen (caption + feed) and optionally speak it.
    fn reply(&mut self, text: &str) {
        self.show_reply(text, true);
    }

    /// `reply`, but `log` false when the line is already in the transcript.
    fn show_reply(&mut self, text: &str, log: bool) {
        let text = text.trim();
        if text.is_empty() {
            return;
        }
        self.replied = true;
        self.shared.push_feed(FeedKind::Assistant, text);
        if log {
            self.log("assistant", text);
        }
        let secs = (3.0 + text.chars().count() as f32 / 14.0).min(20.0);
        self.shared.ui.lock().captions.push(Caption {
            text: text.to_string(),
            created: Instant::now(),
            ttl: Duration::from_secs_f32(secs),
        });
        let (speak, voice) = {
            let c = self.shared.config.read();
            (c.voice.speak_replies, crate::speech::Settings::from(&c.voice))
        };
        if speaks_aloud(speak, self.shared.live.load(Ordering::SeqCst)) {
            crate::speech::speak(text, &voice);
        }
        self.shared.repaint();
    }

    // ------------------------------------------------------------------
    // Waiting on the user
    // ------------------------------------------------------------------

    /// The user is still talking (or a phrase is being transcribed): wait
    /// briefly for it so "open Chrome … and then LinkedIn" is one task.
    /// Returns whether more direction arrived.
    fn await_user_tail(&mut self) -> bool {
        let deadline = Instant::now() + Duration::from_secs(8);
        let mut quiet_since: Option<Instant> = None;
        while Instant::now() < deadline && !self.shared.stop_requested() {
            self.drain_commands();
            if !self.pending.is_empty() {
                return true;
            }
            let talking = self.shared.user_speaking.load(Ordering::SeqCst)
                || self.shared.phrases_in_flight.load(Ordering::SeqCst) > 0;
            if talking {
                quiet_since = None;
            } else {
                // A short grace after the last sound for the phrase to land.
                let q = *quiet_since.get_or_insert_with(Instant::now);
                if q.elapsed() > Duration::from_millis(120) {
                    return false;
                }
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        self.drain_commands();
        !self.pending.is_empty()
    }

    fn drain_commands(&mut self) {
        while let Ok(cmd) = self.rx.try_recv() {
            match cmd {
                AgentCmd::Message(t) | AgentCmd::Chat(t) => self.pending.push(t),
                AgentCmd::Stop | AgentCmd::NewSession | AgentCmd::OpenSession(_) => {
                    self.shared.request_stop()
                }
                AgentCmd::Resume => self.shared.takeover.store(false, Ordering::SeqCst),
                AgentCmd::ApproveReview | AgentCmd::CancelReview | AgentCmd::Live(_) => {}
            }
        }
    }

    /// The user took the mouse. Wait for Resume, a new message, or Stop.
    fn wait_resume(&mut self) -> bool {
        self.shared.set_status(Status::Paused);
        // Kept set for the whole pause: the paused card says why it paused.
        let by_voice = self.shared.voice_paused.load(Ordering::SeqCst);
        self.shared.push_feed(
            FeedKind::System,
            if by_voice {
                "Paused. Say \u{201c}continue\u{201d} or press Resume when you're ready."
            } else {
                "You took control. Open Skydive paused."
            },
        );
        self.shared.agent_cursor_visible.store(false, Ordering::SeqCst);
        loop {
            if self.shared.stop_requested() {
                return false;
            }
            match self.rx.recv_timeout(Duration::from_millis(50)) {
                Ok(AgentCmd::Resume) => break,
                Ok(AgentCmd::Message(t)) | Ok(AgentCmd::Chat(t)) => {
                    self.pending.push(t);
                    break;
                }
                Ok(AgentCmd::Stop) | Ok(AgentCmd::NewSession) => {
                    self.shared.request_stop();
                    return false;
                }
                _ => {}
            }
        }
        if let Some(c) = &self.ctl {
            let (x, y) = c.cursor();
            self.shared.set_agent_pos(x, y);
        }
        self.shared.takeover.store(false, Ordering::SeqCst);
        self.shared.voice_paused.store(false, Ordering::SeqCst);
        self.shared.agent_cursor_visible.store(true, Ordering::SeqCst);
        self.shared.push_feed(FeedKind::System, "Resumed.");
        self.last_input_at = Some(Instant::now());
        true
    }

    fn review(&mut self, desc: &str, reason: &str, confirm: bool) -> ReviewOutcome {
        let (secs, confirm_sends) = {
            let b = &self.shared.config.read().behavior;
            (b.review_seconds.max(0.0), b.confirm_sends)
        };
        let waits = confirm && confirm_sends;
        let mut review = Review {
            description: desc.to_string(),
            reason: reason.to_string(),
            started: Instant::now(),
            duration: Duration::from_secs_f32(secs),
            waits,
        };
        self.shared.set_status(Status::Review(review.clone()));
        self.log("review", reason);
        loop {
            if self.shared.stop_requested() {
                return ReviewOutcome::Stopped;
            }
            if !review.waits
                && review.remaining().is_zero()
                && !self.shared.takeover.load(Ordering::SeqCst)
            {
                return ReviewOutcome::Approved;
            }
            match self.rx.recv_timeout(Duration::from_millis(30)) {
                Ok(AgentCmd::ApproveReview) => return ReviewOutcome::Approved,
                Ok(AgentCmd::CancelReview) => {
                    if matches!(self.shared.status(), Status::Review(_)) {
                        self.shared.set_status(Status::Thinking);
                    }
                    return ReviewOutcome::Cancelled;
                }
                Ok(AgentCmd::Resume) => {
                    // If the user paused ("wait") while confirmation was pending,
                    // Resume restores the review card and restarts timed countdowns.
                    self.shared.takeover.store(false, Ordering::SeqCst);
                    self.shared.voice_paused.store(false, Ordering::SeqCst);
                    review.started = Instant::now();
                    self.shared.set_status(Status::Review(review.clone()));
                }
                Ok(AgentCmd::Message(t)) | Ok(AgentCmd::Chat(t)) => {
                    // New direction during review cancels the action and clears
                    // any active pause so the turn-based loop processes it immediately.
                    self.shared.takeover.store(false, Ordering::SeqCst);
                    self.shared.voice_paused.store(false, Ordering::SeqCst);
                    if matches!(self.shared.status(), Status::Review(_) | Status::Paused) {
                        self.shared.set_status(Status::Thinking);
                    }
                    if !self.shared.live.load(Ordering::SeqCst) {
                        self.pending.push(t);
                    }
                    return ReviewOutcome::Cancelled;
                }
                Ok(AgentCmd::Stop) | Ok(AgentCmd::NewSession) => {
                    self.shared.request_stop();
                    return ReviewOutcome::Stopped;
                }
                Ok(AgentCmd::Live(false)) => {
                    self.hangup = true;
                    self.shared.request_stop();
                    return ReviewOutcome::Stopped;
                }
                _ => {}
            }
        }
    }
}

fn coordinate_rules(space: CoordinateSpace, w: u32, h: u32) -> String {
    match space {
        CoordinateSpace::Image => format!(
            "Coordinates: pixels in the frame image, x from 0 (left) to {w} (right), y from 0 \
             (top) to {h} (bottom)."
        ),
        CoordinateSpace::Normalized1000 => "Coordinates: normalized 0-1000 on both axes, (0,0) \
             is the top-left corner and (1000,1000) the bottom-right, whatever the image size."
            .to_string(),
    }
}

#[cfg(target_os = "macos")]
fn open_app(name: &str) -> Result<()> {
    let st = std::process::Command::new("open").args(["-a", name]).status()?;
    if !st.success() {
        anyhow::bail!("no application named {name:?}");
    }
    Ok(())
}

#[cfg(target_os = "windows")]
fn open_app(name: &str) -> Result<()> {
    std::process::Command::new("cmd").args(["/C", "start", "", name]).spawn()?;
    Ok(())
}

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
fn open_app(name: &str) -> Result<()> {
    let bin = name.to_lowercase().replace(' ', "-");
    std::process::Command::new("gtk-launch")
        .arg(&bin)
        .spawn()
        .or_else(|_| std::process::Command::new(&bin).spawn())?;
    Ok(())
}

/// Characters left as they are in an email link; everything else is
/// percent-encoded (spaces as %20, new lines as %0A).
const MAIL_KEEP: &percent_encoding::AsciiSet = &percent_encoding::NON_ALPHANUMERIC
    .remove(b'-')
    .remove(b'.')
    .remove(b'_')
    .remove(b'~')
    .remove(b'@');

fn mail_enc(s: &str) -> String {
    percent_encoding::utf8_percent_encode(s, MAIL_KEEP).to_string()
}

/// Gmail's full-page compose view with the fields filled in.
fn gmail_compose_url(to: &str, subject: &str, body: &str) -> String {
    format!(
        "https://mail.google.com/mail/?view=cm&fs=1&to={}&su={}&body={}",
        mail_enc(to.trim()),
        mail_enc(subject),
        mail_enc(body)
    )
}

fn mailto_url(to: &str, subject: &str, body: &str) -> String {
    let to: Vec<String> = to.split(',').map(|a| mail_enc(a.trim())).filter(|a| !a.is_empty()).collect();
    format!("mailto:{}?subject={}&body={}", to.join(","), mail_enc(subject), mail_enc(body))
}

/// Open a web page in a named browser.
fn open_url_in(url: &str, browser: &str) -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let st = std::process::Command::new("open").args(["-a", browser, url]).status()?;
        if !st.success() {
            anyhow::bail!("no browser named {browser:?}");
        }
        Ok(())
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = browser;
        open_target(url)
    }
}

fn open_target(target: &str) -> Result<()> {
    #[cfg(target_os = "macos")]
    let st = std::process::Command::new("open").arg(target).status()?;
    #[cfg(target_os = "windows")]
    let st = std::process::Command::new("cmd").args(["/C", "start", "", target]).status()?;
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    let st = std::process::Command::new("xdg-open").arg(target).status()?;
    if !st.success() {
        anyhow::bail!("could not open {target}");
    }
    Ok(())
}

/// The conversation as plain text messages, for chat mode: no images, and
/// tool calls/results folded into text so any server accepts it without a
/// tool list.
fn plain_history(history: &[Message]) -> Vec<Message> {
    let mut out = Vec::new();
    for m in history {
        match m {
            Message::User(parts) => {
                let texts: Vec<Part> = parts
                    .iter()
                    .filter_map(|p| match p {
                        Part::Text(t) if !t.trim().is_empty() => Some(Part::Text(t.clone())),
                        _ => None,
                    })
                    .collect();
                if !texts.is_empty() {
                    out.push(Message::User(texts));
                }
            }
            Message::Assistant { text, calls } => {
                let mut t = text.trim().to_string();
                if !calls.is_empty() {
                    let did: Vec<String> = calls.iter().map(|c| format!("{} {}", c.name, c.args)).collect();
                    if !t.is_empty() {
                        t.push('\n');
                    }
                    t.push_str(&format!("[Did on the computer: {}]", did.join("; ")));
                }
                if !t.is_empty() {
                    out.push(Message::Assistant { text: t, calls: vec![] });
                }
            }
            Message::ToolResult { name, text, .. } => {
                out.push(Message::User(vec![Part::Text(format!("[{name} result: {text}]"))]));
            }
        }
    }
    out
}

fn chat_system_prompt(active_skills: &[skills::Skill]) -> String {
    let os = match std::env::consts::OS {
        "macos" => "a Mac",
        "windows" => "a Windows PC",
        _ => "a Linux computer",
    };
    let mut s = format!(
        "You are Open Skydive, a helpful assistant on the user's {os}. Right now you are in chat \
         mode: you cannot see the screen or use the mouse and keyboard. Answer directly, accurately and \
         concisely. Use Markdown (short headings, lists, tables, fenced code blocks with a \
         language) when it makes the answer clearer. If the user asks you to do something on \
         their computer that your tools can't do, say you can do it once they turn on \"Use computer\" \
         below the message box (or use the Open Skydive bar). Today is {}.",
        chrono::Local::now().format("%A %Y-%m-%d"),
    );
    s.push_str(&extensions_prompt(active_skills, true));
    s
}

/// Tool specs for skills and connected MCP servers (not the computer tools).
fn extension_specs(active_skills: &[skills::Skill]) -> Vec<ToolSpec> {
    let mut specs = Vec::new();
    if !active_skills.is_empty() {
        specs.push(skills::tool_spec());
    }
    // MCP tools get the same optional review flag as the computer tools.
    specs.extend(mcp::Hub::global().specs().into_iter().map(|mut s| {
        if let Some(props) = s.parameters.get_mut("properties").and_then(|p| p.as_object_mut())
            && !props.contains_key("sensitive")
        {
            props.insert(
                "sensitive".into(),
                serde_json::json!({"type": "boolean", "description": "true if this sends, posts, submits, pays, buys, shares or permanently deletes something; the user reviews it first"}),
            );
            props.insert("reason".into(), serde_json::json!({"type": "string", "description": "If sensitive: what this does"}));
        }
        s
    }));
    specs
}

/// Whether an MCP call pauses for the user's review: when the model marks
/// it sensitive, or when a tool the server calls destructive has a name
/// that says so. (Some servers, Playwright's for one, flag every non-read
/// tool as destructive, including navigating and clicking.)
fn mcp_needs_review(tool: &mcp::McpTool, args: &serde_json::Value) -> bool {
    const RISKY: &[&str] = &[
        "delete", "remove", "trash", "erase", "drop", "destroy", "purge", "wipe", "overwrite", "write", "send",
        "post", "publish", "pay", "purchase", "buy", "order", "transfer", "share", "merge", "push", "deploy",
    ];
    let flagged = match args.get("sensitive") {
        Some(serde_json::Value::Bool(b)) => *b,
        Some(serde_json::Value::String(s)) => s.eq_ignore_ascii_case("true"),
        _ => false,
    };
    let name = tool.name.to_ascii_lowercase();
    let risky_name = name
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|w| RISKY.iter().any(|r| w == *r || (w.starts_with(r) && w.len() <= r.len() + 2)));
    flagged || (tool.destructive && risky_name)
}

/// The call's arguments without the review fields we added to the schema.
fn mcp_args(tool: &mcp::McpTool, args: &serde_json::Value) -> serde_json::Value {
    let mut a = args.clone();
    if let Some(obj) = a.as_object_mut() {
        let declared = |k: &str| tool.schema.get("properties").and_then(|p| p.get(k)).is_some();
        for k in ["sensitive", "reason"] {
            if !declared(k) {
                obj.remove(k);
            }
        }
    }
    a
}

/// System-prompt lines about skills and connected tools (empty when there
/// are none).
fn extensions_prompt(active_skills: &[skills::Skill], chat: bool) -> String {
    let mut s = String::new();
    let list = skills::prompt_section(active_skills);
    if !list.is_empty() {
        s.push_str("\n\n");
        s.push_str(list.trim_end());
    }
    let servers: Vec<String> = {
        let mut v: Vec<String> = mcp::Hub::global().tools().into_iter().map(|t| t.server).collect();
        v.dedup();
        v
    };
    if !servers.is_empty() {
        s.push_str(&format!(
            "\n\nConnected tools (MCP servers: {}) are also available, named server__tool. ",
            servers.join(", ")
        ));
        s.push_str(if chat {
            "Use them when they help answer or do what the user asks."
        } else {
            "Use them when they do the job more directly than the screen (for example the browser__ \
             tools act on web pages by their structure, which is faster and more reliable than \
             clicking pixels); keep using the screen for everything else."
        });
    }
    s
}

/// Whether a reply is read out with the Mac's voice. Never during a live
/// call: the model is already speaking, a second voice would say the same
/// thing over it, and the microphone isn't muted for that voice.
fn speaks_aloud(speak_replies: bool, live: bool) -> bool {
    speak_replies && !live
}

#[cfg(test)]
mod mail_tests {
    use super::{gmail_compose_url, mailto_url};

    #[test]
    fn email_links_are_encoded() {
        assert_eq!(
            gmail_compose_url(" a@b.com ", "Hi & bye", "Line one\nLine two?"),
            "https://mail.google.com/mail/?view=cm&fs=1&to=a@b.com&su=Hi%20%26%20bye&body=Line%20one%0ALine%20two%3F"
        );
        assert_eq!(mailto_url("a@b.com, c@d.org", "Hi", "x=1"), "mailto:a@b.com,c@d.org?subject=Hi&body=x%3D1");
    }
}

#[cfg(test)]
mod repeat_tests {
    use super::Repeats;
    use std::time::{Duration, Instant};

    #[test]
    fn a_third_identical_open_is_refused() {
        let mut r = Repeats::default();
        let t = Instant::now();
        assert!(r.allow("Opening Brave Browser", t));
        assert!(r.allow("Opening Brave Browser", t + Duration::from_secs(2)));
        assert!(!r.allow("Opening Brave Browser", t + Duration::from_secs(4)));
        // Something else is fine.
        assert!(r.allow("Quitting Safari", t + Duration::from_secs(5)));
        // Once the window has passed, it may run again.
        assert!(r.allow("Opening Brave Browser", t + Duration::from_secs(40)));
    }
}

#[cfg(test)]
mod reply_tests {
    use super::speaks_aloud;

    #[test]
    fn live_calls_have_one_voice() {
        assert!(speaks_aloud(true, false));
        assert!(!speaks_aloud(true, true));
        assert!(!speaks_aloud(false, false));
    }
}

#[cfg(test)]
mod extension_tests {
    use super::*;
    use serde_json::json;

    fn tool(name: &str, destructive: bool) -> mcp::McpTool {
        mcp::McpTool {
            server: "s".into(),
            name: name.into(),
            exposed: "s__t",
            description: String::new(),
            schema: json!({"type": "object", "properties": {"url": {"type": "string"}}}),
            destructive,
        }
    }

    #[test]
    fn mcp_review_policy() {
        // Playwright-style: every action is "destructive"; clicks aren't reviewed.
        assert!(!mcp_needs_review(&tool("browser_click", true), &json!({})));
        assert!(!mcp_needs_review(&tool("browser_navigate", true), &json!({"url": "x"})));
        assert!(!mcp_needs_review(&tool("delete_file", false), &json!({})));
        assert!(mcp_needs_review(&tool("delete_file", true), &json!({})));
        assert!(mcp_needs_review(&tool("send_message", true), &json!({})));
        assert!(mcp_needs_review(&tool("browser_click", true), &json!({"sensitive": true})));
        assert!(mcp_needs_review(&tool("anything", false), &json!({"sensitive": "true"})));
        assert!(!mcp_needs_review(&tool("browser_select_dropdown", true), &json!({})));
    }

    #[test]
    fn mcp_args_drop_review_fields() {
        let a = mcp_args(&tool("x", false), &json!({"url": "u", "sensitive": true, "reason": "r"}));
        assert_eq!(a, json!({"url": "u"}));
        let mut t = tool("x", false);
        t.schema = json!({"properties": {"reason": {"type": "string"}}});
        assert_eq!(mcp_args(&t, &json!({"reason": "keep"})), json!({"reason": "keep"}));
    }
}
