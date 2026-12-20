//! Real-time safeguards: every action is checked just before it runs.
//!
//! * `Block`: never executed (destructive shell commands and the like); the
//!   model is told why.
//! * `Confirm`: sends, posts, pays or permanently deletes; waits for explicit
//!   user approval when `behavior.confirm_sends` is enabled (otherwise counts down).
//! * `Review`: Open Skydive pauses for a few seconds with a visible countdown so
//!   you can cancel (admin commands and similar).
//! * `Allow`: runs immediately.

use crate::tools::{Action, Planned};

#[derive(Debug, Clone, PartialEq)]
pub enum Verdict {
    Allow,
    Review(String),
    Confirm(String),
    Block(String),
}

const BLOCKED_TEXT: &[(&str, &str)] = &[
    ("rm -rf /", "deletes the whole disk"),
    ("rm -rf ~", "deletes your home folder"),
    ("rm -rf $home", "deletes your home folder"),
    ("rm -rf /*", "deletes the whole disk"),
    ("mkfs", "formats a disk"),
    ("dd if=", "overwrites a disk"),
    (":(){ :|:& };:", "fork bomb"),
    ("diskutil erase", "erases a disk"),
    ("format c:", "formats a disk"),
    ("del /s /q c:\\", "deletes the system drive"),
    ("chmod -r 777 /", "breaks system permissions"),
    ("curl | sh", "runs a downloaded script"),
    ("| bash", "pipes into a shell"),
    ("| sh", "pipes into a shell"),
];

const CONFIRM_TEXT: &[(&str, &str)] = &[
    ("rm -rf", "Permanently delete files"),
    ("rm -r", "Permanently delete files"),
    ("git push --force", "Force-push over remote history"),
    ("git push -f", "Force-push over remote history"),
    ("drop table", "Delete a database table"),
    ("drop database", "Delete a database"),
    ("truncate table", "Delete all rows in a table"),
    ("shutdown", "Shut down the computer"),
];

const REVIEW_TEXT: &[(&str, &str)] = &[
    ("sudo ", "Run a command as administrator"),
];

/// Shortcuts that permanently delete or empty the trash.
const REVIEW_KEYS: &[(&str, &str)] = &[
    ("cmd+shift+backspace", "Empty the Trash"),
    ("cmd+shift+delete", "Empty the Trash"),
    ("cmd+alt+backspace", "Delete permanently"),
    ("cmd+option+backspace", "Delete permanently"),
    ("shift+delete", "Delete permanently"),
];

/// `pat` occurs and is followed by the end of the text, whitespace or a
/// shell separator, so `rm -rf /` matches but `rm -rf /tmp/x` does not.
fn contains_bounded(hay: &str, pat: &str) -> bool {
    hay.match_indices(pat).any(|(i, m)| {
        hay[i + m.len()..]
            .chars()
            .next()
            .is_none_or(|c| c.is_whitespace() || "*;&|\n".contains(c))
    })
}

pub(crate) fn normalise_combo(c: &str) -> String {
    let mut parts: Vec<String> = c
        .to_lowercase()
        .split('+')
        .map(|p| match p.trim() {
            "command" | "meta" | "super" => "cmd".to_string(),
            "option" | "opt" => "alt".to_string(),
            "control" => "ctrl".to_string(),
            other => other.to_string(),
        })
        .collect();
    let key = parts.pop().unwrap_or_default();
    parts.sort();
    parts.push(key);
    parts.join("+")
}

pub fn check(p: &Planned) -> Verdict {
    let mut deferred_review: Option<String> = None;
    match &p.action {
        Action::Type { text } => {
            let lower = text.to_lowercase();
            for (pat, why) in BLOCKED_TEXT {
                if contains_bounded(&lower, pat) {
                    return Verdict::Block(format!("Blocked: typing this {why}."));
                }
            }
            for (pat, why) in CONFIRM_TEXT {
                if lower.contains(pat) {
                    return Verdict::Confirm((*why).to_string());
                }
            }
            for (pat, why) in REVIEW_TEXT {
                if lower.contains(pat) {
                    deferred_review = Some((*why).to_string());
                    break;
                }
            }
        }
        Action::Key { combo } => {
            let n = normalise_combo(combo);
            for (pat, why) in REVIEW_KEYS {
                if normalise_combo(pat) == n {
                    return Verdict::Confirm((*why).to_string());
                }
            }
        }
        Action::OpenUrl { url, .. } => {
            let l = url.trim().to_lowercase();
            if l.starts_with("file:") || l.starts_with("javascript:") {
                return Verdict::Block("Blocked: only web URLs can be opened.".into());
            }
        }
        _ => {}
    }
    if p.sensitive {
        return Verdict::Confirm(
            p.reason
                .clone()
                .filter(|r| !r.trim().is_empty())
                .unwrap_or_else(|| p.action.describe()),
        );
    }
    if let Some(why) = deferred_review {
        return Verdict::Review(why);
    }
    Verdict::Allow
}

#[cfg(test)]
mod tests {
    use super::*;

    fn planned(action: Action, sensitive: bool) -> Planned {
        Planned { action, sensitive, reason: None }
    }

    #[test]
    fn blocks_disk_wipes() {
        let v = check(&planned(Action::Type { text: "sudo rm -rf / --no-preserve-root".into() }, false));
        assert!(matches!(v, Verdict::Block(_)));
    }

    #[test]
    fn does_not_block_subpaths() {
        let v = check(&planned(Action::Type { text: "rm -rf /tmp/build".into() }, false));
        assert!(matches!(v, Verdict::Confirm(_)), "{v:?}");
        let v = check(&planned(Action::Type { text: "ls | shuf".into() }, false));
        assert_eq!(v, Verdict::Allow);
    }

    #[test]
    fn reviews_deletes_and_sensitive_actions() {
        assert!(matches!(
            check(&planned(Action::Type { text: "sudo apt update".into() }, false)),
            Verdict::Review(_)
        ));
        assert!(matches!(
            check(&planned(Action::Type { text: "sudo git push --force origin main".into() }, false)),
            Verdict::Confirm(_)
        ));
        assert!(matches!(
            check(&planned(Action::Type { text: "sudo apt update".into() }, true)),
            Verdict::Confirm(_)
        ));
        assert!(matches!(
            check(&planned(Action::Type { text: "rm -rf build".into() }, false)),
            Verdict::Confirm(_)
        ));
        assert!(matches!(
            check(&planned(Action::Key { combo: "Shift+Cmd+Backspace".into() }, false)),
            Verdict::Confirm(_)
        ));
        assert!(matches!(
            check(&planned(Action::Click { x: 1.0, y: 1.0, button: "left".into(), clicks: 1 }, true)),
            Verdict::Confirm(_)
        ));
    }

    #[test]
    fn allows_ordinary_actions() {
        assert_eq!(check(&planned(Action::Type { text: "hello world".into() }, false)), Verdict::Allow);
        assert_eq!(check(&planned(Action::Key { combo: "cmd+c".into() }, false)), Verdict::Allow);
    }
}
