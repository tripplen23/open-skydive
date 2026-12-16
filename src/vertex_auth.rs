//! Google Cloud Vertex AI authentication & endpoint helpers.
//!
//! Reuses existing Application Default Credentials via `gcloud auth
//! application-default print-access-token` (cached in memory for 45 minutes),
//! so there is no extra OAuth setup or separate key file.

use anyhow::{Context, Result, anyhow, bail};
use parking_lot::Mutex;
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;
use std::time::{Duration, SystemTime};

const TOKEN_TTL: Duration = Duration::from_secs(45 * 60);

struct CachedToken {
    value: String,
    // Wall clock, not `Instant`: macOS `Instant` pauses during laptop sleep.
    fetched_at: SystemTime,
}

fn is_fresh(fetched_at: SystemTime) -> bool {
    fetched_at.elapsed().is_ok_and(|d| d < TOKEN_TTL)
}

static TOKEN_CACHE: OnceLock<Mutex<Option<CachedToken>>> = OnceLock::new();
static DEFAULT_PROJECT: OnceLock<Option<String>> = OnceLock::new();

fn token_cache() -> &'static Mutex<Option<CachedToken>> {
    TOKEN_CACHE.get_or_init(|| Mutex::new(None))
}

/// Locate `gcloud` even when the app is launched from Finder/Dock without the
/// interactive shell PATH.
fn find_gcloud() -> PathBuf {
    let candidates = [
        "/opt/homebrew/share/google-cloud-sdk/bin/gcloud",
        "/opt/homebrew/bin/gcloud",
        "/usr/local/bin/gcloud",
        "/usr/bin/gcloud",
    ];
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let p = dir.join("gcloud");
            if p.is_file() {
                return p;
            }
        }
    }
    for c in candidates {
        let p = PathBuf::from(c);
        if p.is_file() {
            return p;
        }
    }
    if let Some(home) = dirs::home_dir() {
        let p = home.join("google-cloud-sdk/bin/gcloud");
        if p.is_file() {
            return p;
        }
    }
    PathBuf::from("gcloud")
}

/// Locate a permanent Service Account JSON key (bypasses Google Workspace RAPT
/// browser re-login prompts).
fn find_service_account_key() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("GOOGLE_APPLICATION_CREDENTIALS") {
        let pb = PathBuf::from(p.trim());
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Some(home) = dirs::home_dir() {
        let pi_sa = home.join(".config/gcloud/pi-vertex-sa.json");
        if pi_sa.is_file() {
            return Some(pi_sa);
        }
    }
    None
}

/// Return a valid OAuth2 access token for Vertex AI.
pub fn access_token(force_refresh: bool) -> Result<String> {
    if let Ok(tok) = std::env::var("GOOGLE_ACCESS_TOKEN") {
        let trimmed = tok.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_string());
        }
    }

    if !force_refresh {
        let guard = token_cache().lock();
        if let Some(cached) = guard.as_ref()
            && is_fresh(cached.fetched_at)
        {
            return Ok(cached.value.clone());
        }
    }

    let gcloud = find_gcloud();
    let sa_key = find_service_account_key();
    let mut last_err = String::new();
    let mut token = String::new();
    for args in [
        &["auth", "application-default", "print-access-token"][..],
        &["auth", "print-access-token"][..],
    ] {
        let mut cmd = Command::new(&gcloud);
        cmd.args(args);
        if args[1] == "application-default"
            && let Some(ref key_path) = sa_key
        {
            cmd.env("GOOGLE_APPLICATION_CREDENTIALS", key_path);
        }
        match cmd.output() {
            Ok(out) if out.status.success() => {
                let t = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !t.is_empty() {
                    token = t;
                    break;
                }
            }
            Ok(out) => {
                last_err = format!(
                    "gcloud {} failed ({}): {}",
                    args.join(" "),
                    out.status,
                    String::from_utf8_lossy(&out.stderr).trim()
                );
            }
            Err(e) => {
                return Err(e).with_context(|| {
                    format!(
                        "running `{}` to obtain a Vertex AI token (set GOOGLE_ACCESS_TOKEN or run `gcloud auth login`)",
                        gcloud.display()
                    )
                });
            }
        }
    }
    if token.is_empty() {
        bail!(
            "{}",
            if last_err.is_empty() {
                "gcloud returned an empty Vertex AI access token".to_string()
            } else {
                last_err
            }
        );
    }

    *token_cache().lock() = Some(CachedToken {
        value: token.clone(),
        fetched_at: SystemTime::now(),
    });
    Ok(token)
}

/// Resolve the GCP project id from explicit config, env vars, or `gcloud`.
pub fn resolve_project(explicit: Option<&str>) -> Result<String> {
    if let Some(p) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return Ok(p.to_string());
    }
    for var in ["GOOGLE_CLOUD_PROJECT", "GCLOUD_PROJECT"] {
        if let Ok(v) = std::env::var(var) {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                return Ok(trimmed.to_string());
            }
        }
    }
    let from_gcloud = DEFAULT_PROJECT.get_or_init(|| {
        let out = Command::new(find_gcloud())
            .args(["config", "get-value", "project"])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if s.is_empty() || s == "(unset)" {
            None
        } else {
            Some(s)
        }
    });
    from_gcloud.clone().ok_or_else(|| {
        anyhow!("no Vertex AI project configured (set vertex_project or GOOGLE_CLOUD_PROJECT)")
    })
}

/// Resolve the GCP location from explicit config, env vars, or fallback.
pub fn resolve_location(explicit: Option<&str>, fallback: &str) -> String {
    if let Some(l) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return l.to_string();
    }
    for var in ["GOOGLE_CLOUD_LOCATION", "VERTEX_LOCATION"] {
        if let Ok(v) = std::env::var(var) {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
    }
    fallback.to_string()
}

pub fn rest_stream_url(project: &str, location: &str, model: &str) -> String {
    let host = if location == "global" {
        "aiplatform.googleapis.com".to_string()
    } else {
        format!("{location}-aiplatform.googleapis.com")
    };
    let model_id = model.strip_prefix("models/").unwrap_or(model);
    format!(
        "https://{host}/v1/projects/{project}/locations/{location}/publishers/google/models/{model_id}:streamGenerateContent?alt=sse"
    )
}

pub fn live_ws_url(location: &str) -> String {
    let host = if location == "global" {
        "aiplatform.googleapis.com".to_string()
    } else {
        format!("{location}-aiplatform.googleapis.com")
    };
    format!(
        "wss://{host}/ws/google.cloud.aiplatform.v1beta1.LlmBidiService/BidiGenerateContent"
    )
}

pub fn model_resource(project: &str, location: &str, model: &str) -> String {
    if model.starts_with("projects/") {
        return model.to_string();
    }
    let model_id = model.strip_prefix("models/").unwrap_or(model);
    format!("projects/{project}/locations/{location}/publishers/google/models/{model_id}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rest_url_handles_global_and_regional() {
        assert_eq!(
            rest_stream_url("my-gcp-project", "global", "gemini-3.8-flash"),
            "https://aiplatform.googleapis.com/v1/projects/my-gcp-project/locations/global/publishers/google/models/gemini-3.8-flash:streamGenerateContent?alt=sse"
        );
        assert_eq!(
            rest_stream_url("my-gcp-project", "us-central1", "models/gemini-4-carbon"),
            "https://us-central1-aiplatform.googleapis.com/v1/projects/my-gcp-project/locations/us-central1/publishers/google/models/gemini-4-carbon:streamGenerateContent?alt=sse"
        );
    }

    #[test]
    fn live_url_and_resource_paths() {
        assert_eq!(
            live_ws_url("us-central1"),
            "wss://us-central1-aiplatform.googleapis.com/ws/google.cloud.aiplatform.v1beta1.LlmBidiService/BidiGenerateContent"
        );
        assert_eq!(
            model_resource("my-gcp-project", "us-central1", "gemini-live-2.5-flash"),
            "projects/my-gcp-project/locations/us-central1/publishers/google/models/gemini-live-2.5-flash"
        );
        assert_eq!(
            model_resource(
                "my-gcp-project",
                "us-central1",
                "projects/p/locations/l/publishers/google/models/m"
            ),
            "projects/p/locations/l/publishers/google/models/m"
        );
    }

    #[test]
    fn token_freshness_respects_wall_clock_ttl() {
        assert!(is_fresh(SystemTime::now()));
        assert!(!is_fresh(SystemTime::now() - Duration::from_secs(46 * 60)));
    }
}
