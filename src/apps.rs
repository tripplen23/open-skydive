//! Running applications: which one is in front, which ones are browsers,
//! and quitting one by name (instead of cmd+q, which quits whatever is in
//! front).

use std::time::{Duration, Instant};

/// Words that mark an app as a web browser ("Brave Browser", "Google Chrome").
const BROWSER_WORDS: &[&str] = &[
    "browser", "safari", "chrome", "chromium", "brave", "firefox", "arc", "edge", "opera", "vivaldi", "orion",
    "comet", "dia", "zen", "duckduckgo", "floorp", "librewolf", "waterfox", "sigmaos", "whale",
    "epiphany", "konqueror", "msedge",
];

/// Browser names that share a brand word with non-browser apps (e.g.
/// "Yandex Disk", "Thorium Reader"), so match only the exact app name.
const EXACT_BROWSERS: &[&str] = &["yandex", "thorium"];

/// Whether an app name is a web browser.
pub fn is_browser(name: &str) -> bool {
    let lower = name.trim().to_lowercase();
    if EXACT_BROWSERS.contains(&lower.as_str()) {
        return true;
    }
    lower
        .split(|c: char| !c.is_alphanumeric())
        .any(|w| BROWSER_WORDS.contains(&w))
}

/// Whether the app called `front` is the one asked for as `wanted`
/// ("Brave" matches "Brave Browser"; "Safari.app" matches "Safari").
pub fn same_app(front: &str, wanted: &str) -> bool {
    let norm = |s: &str| s.trim().trim_end_matches(".app").to_lowercase();
    let (f, w) = (norm(front), norm(wanted));
    !f.is_empty() && !w.is_empty() && (f == w || f.starts_with(&format!("{w} ")) || w.starts_with(&format!("{f} ")))
}

/// The name of the app in front, if it can be told.
#[cfg(target_os = "macos")]
pub fn front() -> Option<String> {
    use objc2_app_kit::NSWorkspace;
    let ws = NSWorkspace::sharedWorkspace();
    ws.frontmostApplication()?.localizedName().map(|n| n.to_string())
}

#[cfg(not(target_os = "macos"))]
pub fn front() -> Option<String> {
    None
}

/// Wait up to `max` for `name` to come to the front; the app in front then.
pub fn wait_front(name: &str, max: Duration) -> Option<String> {
    let until = Instant::now() + max;
    loop {
        let f = front();
        if f.as_deref().is_some_and(|f| same_app(f, name)) || Instant::now() >= until {
            return f;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Quit a running app by name, the way its Quit menu does (it may still
/// ask to save). Returns a sentence for the model.
#[cfg(target_os = "macos")]
pub fn quit(name: &str) -> String {
    use objc2_app_kit::NSWorkspace;
    let ws = NSWorkspace::sharedWorkspace();
    let apps = ws.runningApplications();
    let mut targets = Vec::new();
    for i in 0..apps.count() {
        let app = apps.objectAtIndex(i);
        let Some(n) = app.localizedName().map(|n| n.to_string()) else { continue };
        // Never quit ourselves.
        if n.eq_ignore_ascii_case("Open Skydive") {
            continue;
        }
        if same_app(&n, name) {
            targets.push((n, app));
        }
    }
    let Some(shown) = targets.first().map(|(n, _)| n.clone()) else {
        return format!("{name} isn't running; nothing to quit.");
    };
    for (_, app) in &targets {
        app.terminate();
    }
    let until = Instant::now() + Duration::from_secs(3);
    while Instant::now() < until {
        if targets.iter().all(|(_, a)| a.isTerminated()) {
            return format!("{shown} quit.");
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    format!("Asked {shown} to quit; it is still open (it may be asking to save). Look at the screen.")
}

#[cfg(not(target_os = "macos"))]
pub fn quit(name: &str) -> String {
    format!("Quitting {name} by name isn't supported here; use the app's own menu.")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn browsers_by_name() {
        assert!(is_browser("Brave Browser"));
        assert!(is_browser("Google Chrome"));
        assert!(is_browser("Safari"));
        assert!(is_browser("Arc"));
        for b in [
            "DuckDuckGo", "Floorp", "LibreWolf", "Waterfox", "Thorium",
            "SigmaOS", "Whale", "Yandex", "Yandex Browser", "Tor Browser", "Mullvad Browser",
        ] {
            assert!(is_browser(b), "{b}");
        }
        assert!(!is_browser("Yandex Disk"));
        assert!(!is_browser("Thorium Reader"));
        assert!(!is_browser("Archive Utility"));
        assert!(!is_browser("Finder"));
        assert!(!is_browser("Code"));
    }

    #[test]
    fn app_names_match_loosely() {
        assert!(same_app("Brave Browser", "Brave"));
        assert!(same_app("Brave Browser", "brave browser"));
        assert!(same_app("Safari", "Safari.app"));
        assert!(same_app("Google Chrome", "google chrome"));
        assert!(!same_app("Safari", "Brave Browser"));
        assert!(!same_app("Brave Browser", "Bra"));
        assert!(!same_app("", "Safari"));
    }
}
