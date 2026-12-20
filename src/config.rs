//! User configuration, loaded from `<config dir>/open-skydive/config.toml`.
//! Every field has a default, so a partial file is fine. The file is created
//! with defaults on first run.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Provider {
    /// Any server that speaks the OpenAI Chat Completions API:
    /// OpenAI, Ollama, vLLM, llama.cpp, LM Studio, OpenRouter, Groq,
    /// Together, Nous Portal (Hermes), Gemini's OpenAI endpoint, ...
    Openai,
    /// Anthropic Messages API.
    Anthropic,
    /// Google Cloud Vertex AI (`streamGenerateContent?alt=sse`, ADC auth).
    GoogleVertex,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolProtocol {
    /// The server's native function calling (`tools` parameter).
    /// Hermes-style `<tool_call>` tags in plain text are still accepted.
    Native,
    /// Tools are described in the system prompt and called with
    /// `<tool_call>{"name": .., "arguments": {..}}</tool_call>` tags.
    /// This is the format Hermes (NousResearch) models are trained on, and
    /// it works with any model, even on servers without function calling.
    Hermes,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoordinateSpace {
    /// Pixel coordinates in the image the model was sent.
    Image,
    /// 0..1000 on each axis (Qwen-VL, UI-TARS and similar models).
    Normalized1000,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelConfig {
    pub provider: Provider,
    pub base_url: String,
    /// Name of the environment variable that holds the API key.
    pub api_key_env: String,
    /// The key itself. Prefer `api_key_env` or `api_key_file`.
    pub api_key: Option<String>,
    /// A file that holds the key (for example `~/.config/open-skydive/nebius.key`).
    /// Works however the app is started, unlike environment variables, which
    /// apps opened from Finder or the Dock don't get.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_key_file: Option<String>,
    /// GCP project for `google_vertex` (falls back to `GOOGLE_CLOUD_PROJECT`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vertex_project: Option<String>,
    /// GCP location for `google_vertex` (falls back to `GOOGLE_CLOUD_LOCATION` or `"global"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vertex_location: Option<String>,
    pub name: String,
    /// Whether the model can see images. Text-only models (for example
    /// Hermes) need an `[eyes]` model to describe the screen for them.
    pub vision: bool,
    pub tool_protocol: ToolProtocol,
    pub coordinate_space: CoordinateSpace,
    pub max_tokens: u32,
    pub temperature: f32,
    /// Optional thinking token budget for Vertex Gemini (`0` disables thinking for lower latency).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking_budget: Option<u32>,
    pub timeout_secs: u64,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            provider: Provider::Openai,
            base_url: "http://localhost:11434/v1".into(),
            api_key_env: "OPENAI_API_KEY".into(),
            api_key: None,
            api_key_file: None,
            vertex_project: None,
            vertex_location: None,
            name: "qwen3-vl:8b".into(),
            vision: true,
            tool_protocol: ToolProtocol::Native,
            coordinate_space: CoordinateSpace::Normalized1000,
            max_tokens: 1024,
            temperature: 0.2,
            thinking_budget: None,
            timeout_secs: 120,
        }
    }
}

/// The API key: given directly, else from the environment variable, else
/// from the key file.
fn key_from(explicit: &Option<String>, env: &str, file: &Option<String>) -> Option<String> {
    if let Some(k) = explicit
        && !k.is_empty() {
            return Some(k.clone());
        }
    if let Some(k) = std::env::var(env).ok().filter(|k| !k.trim().is_empty()) {
        return Some(k.trim().to_string());
    }
    let path = expand_home(file.as_deref()?);
    match std::fs::read_to_string(&path) {
        Ok(k) if !k.trim().is_empty() => Some(k.trim().to_string()),
        Ok(_) => None,
        Err(e) => {
            log::warn!("api_key_file {}: {e}", path.display());
            None
        }
    }
}

/// `~/x` → `$HOME/x`.
pub fn expand_home(p: &str) -> std::path::PathBuf {
    match p.strip_prefix("~/") {
        Some(rest) => dirs::home_dir().unwrap_or_default().join(rest),
        None => std::path::PathBuf::from(p),
    }
}

impl ModelConfig {
    pub fn api_key(&self) -> Option<String> {
        key_from(&self.api_key, &self.api_key_env, &self.api_key_file)
    }
}

/// Who turns speech into text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeechEngine {
    /// The operating system's own recognizer, on the device (macOS Speech).
    /// No key, no download, audio never leaves the computer.
    System,
    /// An OpenAI-compatible `/audio/transcriptions` server (below).
    Api,
}

impl Default for SpeechEngine {
    fn default() -> Self {
        if cfg!(target_os = "macos") { SpeechEngine::System } else { SpeechEngine::Api }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct VoiceConfig {
    pub enabled: bool,
    pub engine: SpeechEngine,
    /// OpenAI-compatible `/audio/transcriptions` server
    /// (OpenAI, Groq, speaches / faster-whisper-server, LocalAI, ...).
    pub base_url: String,
    pub api_key_env: String,
    pub api_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_key_file: Option<String>,
    pub model: String,
    pub language: Option<String>,
    /// Listen on-device for a wake phrase ("hey <wake_name>") while the main
    /// microphone is off, and honour sleep phrases ("sleep <wake_name>").
    pub wake_word_enabled: bool,
    /// Assistant name for wake/sleep words; comma-separated aliases are
    /// accepted (e.g. `"skydive, sky dive"` or `"jarvis"`).
    pub wake_name: String,
    /// Start working on the first phrase while you are still talking.
    pub early_start: bool,
    /// A pause this long (seconds) ends a phrase and sends it.
    pub pause_seconds: f32,
    /// Microphone level (RMS, 0..1) below which audio counts as silence.
    pub silence_threshold: f32,
    /// Read replies out loud.
    pub speak_replies: bool,
    /// Voice name. With the system engine, empty picks the best installed
    /// voice (macOS Premium/Enhanced voices sound natural; add them in
    /// System Settings → Accessibility → Spoken Content → System voice →
    /// Manage Voices). With the API engine, e.g. "alloy" or "nova".
    pub tts_voice: Option<String>,
    /// Who speaks: `system` (macOS `say`, Linux `espeak`, Windows SAPI) or
    /// `api`, an OpenAI-compatible `/audio/speech` server (OpenAI,
    /// Kokoro-FastAPI, LocalAI, ...).
    #[serde(default = "system_engine")]
    pub tts_engine: SpeechEngine,
    /// Server for the API engine; defaults to `base_url`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tts_base_url: Option<String>,
    pub tts_model: String,
    /// Key for the API engine; defaults to the transcription key.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tts_api_key_env: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tts_api_key_file: Option<String>,
}

fn system_engine() -> SpeechEngine {
    SpeechEngine::System
}

impl Default for VoiceConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            engine: SpeechEngine::default(),
            base_url: "https://api.openai.com/v1".into(),
            api_key_env: "OPENAI_API_KEY".into(),
            api_key: None,
            api_key_file: None,
            model: "whisper-1".into(),
            language: None,
            wake_word_enabled: false,
            wake_name: "skydive, sky dive".into(),
            early_start: true,
            pause_seconds: 0.7,
            silence_threshold: 0.012,
            speak_replies: true,
            tts_voice: None,
            tts_engine: SpeechEngine::System,
            tts_base_url: None,
            tts_model: "gpt-4o-mini-tts".into(),
            tts_api_key_env: None,
            tts_api_key_file: None,
        }
    }
}

impl VoiceConfig {
    pub fn api_key(&self) -> Option<String> {
        key_from(&self.api_key, &self.api_key_env, &self.api_key_file)
    }

    /// Key for the text-to-speech server.
    pub fn tts_api_key(&self) -> Option<String> {
        if self.tts_api_key_env.is_some() || self.tts_api_key_file.is_some() {
            let env = self.tts_api_key_env.clone().unwrap_or_default();
            return key_from(&None, &env, &self.tts_api_key_file);
        }
        self.api_key()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CaptureConfig {
    /// Live feed frame rate.
    pub fps: u32,
    /// How many frames from the live feed go to the model per turn,
    /// spread over the time since its last turn so it sees motion.
    pub frames_per_turn: usize,
    /// Width the frames are scaled to before encoding.
    pub image_width: u32,
    pub jpeg_quality: u8,
}

impl Default for CaptureConfig {
    fn default() -> Self {
        Self {
            fps: 10,
            frames_per_turn: 2,
            image_width: 1280,
            jpeg_quality: 70,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeedTier {
    Default,
    Fastest,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MouseSpeed {
    /// Slow enough to follow with your eyes.
    Slow,
    Normal,
    Fast,
    Instant,
}

impl MouseSpeed {
    pub fn move_millis(self) -> u64 {
        match self {
            MouseSpeed::Slow => 650,
            MouseSpeed::Normal => 260,
            MouseSpeed::Fast => 90,
            MouseSpeed::Instant => 0,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            MouseSpeed::Slow => "Slow",
            MouseSpeed::Normal => "Normal",
            MouseSpeed::Fast => "Fast",
            MouseSpeed::Instant => "Instant",
        }
    }
    pub const ALL: [MouseSpeed; 4] = [
        MouseSpeed::Slow,
        MouseSpeed::Normal,
        MouseSpeed::Fast,
        MouseSpeed::Instant,
    ];
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BehaviorConfig {
    pub speed: SpeedTier,
    pub mouse_speed: MouseSpeed,
    /// How long Open Skydive waits for your review before a sensitive action
    /// (sending a message, deleting files permanently, purchases).
    pub review_seconds: f32,
    /// Sending, posting, paying and permanent deletes wait for an explicit
    /// OK instead of counting down automatically.
    pub confirm_sends: bool,
    pub max_turns: u32,
    /// Opens the bar, or stops a running session.
    pub hotkey: String,
    /// Open the chat window when the app starts (the bar is always there).
    pub open_chat_on_launch: bool,
    /// Show a small floating orb with a status pill instead of the full bar;
    /// clicking the orb (or the hotkey) opens the bar for typing.
    pub compact: bool,
}

impl Default for BehaviorConfig {
    fn default() -> Self {
        Self {
            speed: SpeedTier::Default,
            mouse_speed: MouseSpeed::Normal,
            review_seconds: 3.0,
            confirm_sends: true,
            max_turns: 200,
            hotkey: "cmd+shift+space".into(),
            open_chat_on_launch: true,
            compact: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct OverlayConfig {
    /// `#RRGGBB` or `#RRGGBBAA`.
    pub background: String,
    pub text: String,
    pub accent: String,
    pub font_size: f32,
    /// Seconds an annotation stays on screen unless the model says otherwise.
    pub annotation_seconds: f32,
}

impl Default for OverlayConfig {
    fn default() -> Self {
        Self {
            background: "#0B1220E6".into(),
            text: "#FFFFFF".into(),
            accent: "#3B82F6".into(),
            font_size: 18.0,
            annotation_seconds: 8.0,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct UsageConfig {
    /// Weekly cap on active time (acting or listening), in hours. 0 = none.
    pub weekly_limit_hours: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PrivacyConfig {
    /// Keep a text transcript of what was asked, said and done, plus a
    /// text summary of the screen. Images, video and audio are never saved.
    pub save_transcripts: bool,
}

impl Default for PrivacyConfig {
    fn default() -> Self {
        Self {
            save_transcripts: true,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// The model that decides what to do.
    pub model: ModelConfig,
    /// Optional model used on the "Fastest" speed tier.
    pub fastest_model: Option<ModelConfig>,
    /// Optional vision model that describes the screen for a text-only
    /// `model` (for example a Hermes model). Used when `model.vision = false`.
    pub eyes: Option<ModelConfig>,
    pub voice: VoiceConfig,
    pub capture: CaptureConfig,
    pub behavior: BehaviorConfig,
    pub overlay: OverlayConfig,
    pub usage: UsageConfig,
    pub privacy: PrivacyConfig,
    pub skills: SkillsConfig,
    pub mcp: McpConfig,
    /// Live streaming session (microphone audio and screen frames go straight
    /// into the model; it answers with speech).
    pub realtime: RealtimeConfig,
}

/// Which realtime (speech-to-speech) API to stream to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RealtimeProvider {
    /// Google Gemini Live API (`BidiGenerateContent` WebSocket).
    #[default]
    Gemini,
    /// Google Cloud Vertex AI Gemini Live (`LlmBidiService/BidiGenerateContent`, ADC auth).
    VertexGemini,
    /// OpenAI Realtime API.
    OpenAi,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RealtimeConfig {
    pub enabled: bool,
    pub provider: RealtimeProvider,
    /// Model id; defaults per provider (see `crate::realtime`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Environment variable with the key; defaults to `GEMINI_API_KEY` or
    /// `OPENAI_API_KEY` by provider.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_key_file: Option<String>,
    /// GCP project for `vertexgemini` (falls back to `GOOGLE_CLOUD_PROJECT`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vertex_project: Option<String>,
    /// GCP regional location for `vertexgemini` (defaults to `"us-central1"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vertex_location: Option<String>,
    /// Voice name (Gemini e.g. "Kore", OpenAI e.g. "marin").
    #[serde(skip_serializing_if = "Option::is_none")]
    pub voice: Option<String>,
    /// Language the model hears and speaks, as a BCP-47 code ("en-US").
    /// Unset: the voice language, else English. Without one the model
    /// guesses from each phrase, and an accent can make it switch language.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Screen frames per second sent to the model (providers cap this).
    pub frames_per_second: f32,
}

impl Default for RealtimeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            provider: RealtimeProvider::Gemini,
            model: None,
            api_key_env: None,
            api_key_file: None,
            vertex_project: None,
            vertex_location: None,
            voice: None,
            language: None,
            frames_per_second: 1.0,
        }
    }
}

impl RealtimeConfig {
    pub fn api_key(&self) -> Option<String> {
        if self.provider == RealtimeProvider::VertexGemini {
            return crate::vertex_auth::access_token(false).ok();
        }
        let env = self.api_key_env.clone().unwrap_or_else(|| {
            match self.provider {
                RealtimeProvider::Gemini => "GEMINI_API_KEY",
                RealtimeProvider::VertexGemini => "GOOGLE_ACCESS_TOKEN",
                RealtimeProvider::OpenAi => "OPENAI_API_KEY",
            }
            .to_string()
        });
        key_from(&None, &env, &self.api_key_file)
    }
}

/// Skills: folders with a SKILL.md in `<config dir>/skills`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SkillsConfig {
    pub enabled: bool,
    /// Skill names turned off.
    pub disabled: Vec<String>,
}

impl Default for SkillsConfig {
    fn default() -> Self {
        Self { enabled: true, disabled: Vec::new() }
    }
}

/// Model Context Protocol servers whose tools the agent can use.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct McpConfig {
    pub servers: Vec<McpServerConfig>,
}

/// One MCP server: a local command (stdio) or a URL (streamable HTTP).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct McpServerConfig {
    pub name: String,
    pub enabled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub env: std::collections::BTreeMap<String, String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub headers: std::collections::BTreeMap<String, String>,
}

impl Default for McpServerConfig {
    fn default() -> Self {
        Self {
            name: String::new(),
            enabled: true,
            command: None,
            args: Vec::new(),
            env: Default::default(),
            url: None,
            headers: Default::default(),
        }
    }
}

impl Config {
    pub fn dir() -> PathBuf {
        if let Ok(p) = std::env::var("OPEN_SKYDIVE_CONFIG_DIR") {
            return PathBuf::from(p);
        }
        dirs::config_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("open-skydive")
    }

    pub fn data_dir() -> PathBuf {
        if let Ok(p) = std::env::var("OPEN_SKYDIVE_DATA_DIR") {
            return PathBuf::from(p);
        }
        dirs::data_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("open-skydive")
    }

    pub fn path() -> PathBuf {
        Self::dir().join("config.toml")
    }

    /// Load from disk (creating the file with defaults if missing), then
    /// apply `OPEN_SKYDIVE_*` environment overrides.
    pub fn load() -> Result<Self> {
        let path = Self::path();
        let mut cfg = if path.exists() {
            let text = std::fs::read_to_string(&path)
                .with_context(|| format!("reading {}", path.display()))?;
            toml::from_str::<Config>(&text)
                .with_context(|| format!("parsing {}", path.display()))?
        } else {
            let cfg = Config::default();
            if let Err(e) = cfg.save() {
                log::warn!("could not write default config: {e:#}");
            }
            cfg
        };
        cfg.apply_env();
        Ok(cfg)
    }

    pub fn save(&self) -> Result<()> {
        let path = Self::path();
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let text = toml::to_string_pretty(self)?;
        std::fs::write(&path, text).with_context(|| format!("writing {}", path.display()))?;
        Ok(())
    }

    fn apply_env(&mut self) {
        if let Ok(v) = std::env::var("OPEN_SKYDIVE_BASE_URL") {
            self.model.base_url = v;
        }
        if let Ok(v) = std::env::var("OPEN_SKYDIVE_MODEL") {
            self.model.name = v;
        }
        if let Ok(v) = std::env::var("OPEN_SKYDIVE_API_KEY") {
            self.model.api_key = Some(v);
        }
        if let Ok(v) = std::env::var("OPEN_SKYDIVE_PROVIDER") {
            match v.as_str() {
                "anthropic" => self.model.provider = Provider::Anthropic,
                "openai" => self.model.provider = Provider::Openai,
                "google_vertex" | "vertex" => self.model.provider = Provider::GoogleVertex,
                _ => log::warn!("unknown OPEN_SKYDIVE_PROVIDER {v}"),
            }
        }
    }

    /// The model for the current speed tier.
    pub fn active_model(&self) -> &ModelConfig {
        match (self.behavior.speed, &self.fastest_model) {
            (SpeedTier::Fastest, Some(m)) => m,
            _ => &self.model,
        }
    }
}

/// Parse `#RGB`, `#RRGGBB` or `#RRGGBBAA` into RGBA bytes.
pub fn parse_hex_color(s: &str) -> Option<[u8; 4]> {
    let h = s.trim().trim_start_matches('#');
    if !h.is_ascii() {
        return None;
    }
    let byte = |i: usize| u8::from_str_radix(h.get(i..i + 2)?, 16).ok();
    match h.len() {
        3 => {
            let n = |i: usize| {
                u8::from_str_radix(h.get(i..i + 1)?, 16)
                    .ok()
                    .map(|v| v * 17)
            };
            Some([n(0)?, n(1)?, n(2)?, 255])
        }
        6 => Some([byte(0)?, byte(2)?, byte(4)?, 255]),
        8 => Some([byte(0)?, byte(2)?, byte(4)?, byte(6)?]),
        _ => None,
    }
}

pub fn to_hex_color(c: [u8; 4]) -> String {
    if c[3] == 255 {
        format!("#{:02X}{:02X}{:02X}", c[0], c[1], c[2])
    } else {
        format!("#{:02X}{:02X}{:02X}{:02X}", c[0], c[1], c[2], c[3])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_colors_round_trip() {
        assert_eq!(parse_hex_color("#3B82F6"), Some([0x3B, 0x82, 0xF6, 255]));
        assert_eq!(parse_hex_color("0B1220E6"), Some([0x0B, 0x12, 0x20, 0xE6]));
        assert_eq!(parse_hex_color("#fff"), Some([255, 255, 255, 255]));
        assert_eq!(parse_hex_color("#12"), None);
        assert_eq!(to_hex_color([0x3B, 0x82, 0xF6, 255]), "#3B82F6");
    }

    #[test]
    fn default_config_serializes_and_parses() {
        let text = toml::to_string_pretty(&Config::default()).unwrap();
        let back: Config = toml::from_str(&text).unwrap();
        assert_eq!(back.model.name, Config::default().model.name);
    }

    #[test]
    fn partial_config_uses_defaults() {
        let cfg: Config =
            toml::from_str("[model]\nname = \"hermes4\"\nvision = false\n").unwrap();
        assert_eq!(cfg.model.name, "hermes4");
        assert!(!cfg.model.vision);
        assert_eq!(cfg.capture.fps, 10);
    }

    #[test]
    fn example_configs_parse() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
        let mut n = 0;
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|e| e == "toml") {
                let text = std::fs::read_to_string(&path).unwrap();
                let cfg: Config = toml::from_str(&text)
                    .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                assert!(!cfg.model.name.is_empty(), "{}", path.display());
                n += 1;
            }
        }
        assert!(n >= 5);
    }

    #[test]
    fn api_key_from_file() {
        let dir = std::env::temp_dir().join(format!("osk-key-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("k.key");
        std::fs::write(&path, "  secret-123\n").unwrap();
        let m = ModelConfig {
            api_key_env: "OPEN_SKYDIVE_TEST_UNSET_VAR".into(),
            api_key_file: Some(path.display().to_string()),
            ..ModelConfig::default()
        };
        assert_eq!(m.api_key().as_deref(), Some("secret-123"));
        let none = ModelConfig { api_key_env: "OPEN_SKYDIVE_TEST_UNSET_VAR".into(), ..ModelConfig::default() };
        assert_eq!(none.api_key(), None);
        std::fs::remove_dir_all(dir).ok();
    }
}
