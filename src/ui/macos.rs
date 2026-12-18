//! macOS window tweaks winit doesn't expose: the overlay must cover the
//! whole display (including the menu bar and Dock areas) at a level above
//! menus, and both windows should follow the user across Spaces and into
//! full-screen apps.

use block2::RcBlock;
use objc2::MainThreadMarker;
use objc2_app_kit::{
    NSApplication, NSEvent, NSEventMask, NSEventModifierFlags, NSScreen, NSStatusWindowLevel,
    NSWindowCollectionBehavior,
};
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::ptr::NonNull;
use std::sync::Once;
use std::time::{Duration, Instant};

/// Above menus and the Dock, like a screen-saver-level layer. The overlay
/// ignores the mouse, so this never blocks input.
const OVERLAY_LEVEL: isize = 1000;

/// FIFO queue of non-alphabetic delimiter keys pressed via macOS `KeyDown`
/// (e.g. Space, digits, or punctuation) while a Vietnamese input source is
/// active. Used to recover delimiters swallowed by `winit 0.30`'s
/// `insertText:` handler when macOS Vietnamese Simple Telex / Telex / VNI
/// commits marked text — even when multiple keystrokes batch into one frame.
static PENDING_IME_DELIMITERS: Mutex<VecDeque<(char, Instant)>> = Mutex::new(VecDeque::new());
static IME_MONITOR_ONCE: Once = Once::new();
const MAX_PENDING_DELIMITERS: usize = 8;
const DELIMITER_TTL: Duration = Duration::from_millis(500);

fn is_ime_delimiter(ch: char) -> bool {
    // Exclude macOS AppKit function/arrow key scalars (NSUpArrowFunctionKey etc.).
    let is_macos_fn_key = ('\u{F700}'..='\u{F8FF}').contains(&ch);
    !ch.is_alphabetic() && !ch.is_control() && !is_macos_fn_key
}

fn record_keydown(
    queue: &mut VecDeque<(char, Instant)>,
    chars: Option<&str>,
    is_vietnamese: bool,
    has_cmd_or_ctrl: bool,
    now: Instant,
) {
    while queue
        .front()
        .is_some_and(|(_, at)| now.saturating_duration_since(*at) > DELIMITER_TTL)
    {
        queue.pop_front();
    }
    if has_cmd_or_ctrl || !is_vietnamese {
        return;
    }
    let Some(s) = chars else {
        return;
    };
    let mut it = s.chars();
    if let (Some(ch), None) = (it.next(), it.next())
        && is_ime_delimiter(ch)
    {
        if queue.len() >= MAX_PENDING_DELIMITERS {
            queue.pop_front();
        }
        queue.push_back((ch, now));
    }
}

/// True when the active macOS keyboard input source is Vietnamese Telex /
/// Simple Telex (excludes Vietnamese VNI where digits 0-9 are tone keys, and
/// CJK IMEs where Space confirms candidates without inserting a literal space).
fn is_vietnamese_telex_input_source() -> bool {
    use objc2_foundation::NSString;
    use std::ffi::c_void;

    #[link(name = "Carbon", kind = "framework")]
    unsafe extern "C" {
        static kTISPropertyInputSourceID: *const c_void;
        fn TISCopyCurrentKeyboardInputSource() -> *const c_void;
        fn TISGetInputSourceProperty(
            source: *const c_void,
            property_key: *const c_void,
        ) -> *const c_void;
    }
    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFRelease(cf: *const c_void);
    }

    // SAFETY: Standard Carbon Text Input Services C API; `source` is owned
    // (Create/Copy rule) and released with `CFRelease`. `prop` is a borrowed
    // `CFStringRef`, toll-free bridged to `NSString` for the lifetime of `source`.
    unsafe {
        let source = TISCopyCurrentKeyboardInputSource();
        if source.is_null() {
            return false;
        }
        let prop = TISGetInputSourceProperty(source, kTISPropertyInputSourceID);
        let is_telex = if prop.is_null() {
            false
        } else {
            let id = (&*(prop as *const NSString)).to_string();
            id.contains("Vietnamese") && id.contains("Telex")
        };
        CFRelease(source);
        is_telex
    }
}

fn install_ime_monitor() {
    IME_MONITOR_ONCE.call_once(|| {
        let handler = RcBlock::new(|event_ptr: NonNull<NSEvent>| -> *mut NSEvent {
            // SAFETY: AppKit guarantees `event_ptr` is a valid `NSEvent` for the callback.
            unsafe {
                let event = event_ptr.as_ref();
                let mods = event.modifierFlags();
                let has_cmd_or_ctrl = mods.intersects(
                    NSEventModifierFlags::Command
                        | NSEventModifierFlags::Control
                        | NSEventModifierFlags::Option,
                );
                let chars = event.characters().map(|s| s.to_string());
                let is_telex = !has_cmd_or_ctrl && is_vietnamese_telex_input_source();
                record_keydown(
                    &mut PENDING_IME_DELIMITERS.lock(),
                    chars.as_deref(),
                    is_telex,
                    has_cmd_or_ctrl,
                    Instant::now(),
                );
            }
            event_ptr.as_ptr()
        });
        // SAFETY: local monitor stays installed for the app lifetime.
        unsafe {
            if let Some(monitor) =
                NSEvent::addLocalMonitorForEventsMatchingMask_handler(NSEventMask::KeyDown, &handler)
            {
                std::mem::forget(monitor);
            }
        }
    });
}

fn restore_events(events: &mut Vec<egui::Event>, pending: &mut VecDeque<(char, Instant)>) {
    let now = Instant::now();
    while pending
        .front()
        .is_some_and(|(_, at)| now.saturating_duration_since(*at) > DELIMITER_TTL)
    {
        pending.pop_front();
    }
    if pending.is_empty() {
        return;
    }

    let mut i = 0;
    while i < events.len() {
        if let egui::Event::Ime(egui::ImeEvent::Commit(s)) = &events[i]
            && !s.is_empty()
        {
            let Some((ch, _)) = pending.pop_front() else {
                break;
            };
            let already_in_commit = s.ends_with(ch);
            let already_next = matches!(
                events.get(i + 1),
                Some(egui::Event::Text(t)) if t.starts_with(ch)
            );
            if !already_in_commit && !already_next {
                events.insert(i + 1, egui::Event::Text(ch.to_string()));
                i += 1; // skip the synthetic Text event we just inserted
            }
        } else if let egui::Event::Text(t) = &events[i] {
            for c in t.chars() {
                if pending.front().is_some_and(|(ch, _)| *ch == c) {
                    pending.pop_front();
                }
            }
        }
        i += 1;
    }
}

/// Work around `winit 0.30` swallowing the Space/punctuation keypress that
/// commits marked text under macOS Vietnamese Simple Telex.
pub fn restore_ime_delimiter(ctx: &egui::Context) {
    install_ime_monitor();
    let mut pending = PENDING_IME_DELIMITERS.lock();
    ctx.input_mut(|i| restore_events(&mut i.events, &mut pending));
}

/// Apply the tweaks. Cheap; call periodically from the UI thread so it
/// also covers display changes. Returns true once the overlay was found.
/// Send the window with this title behind every other app's windows.
pub fn send_to_back(title: &str) {
    let Some(mtm) = MainThreadMarker::new() else {
        return;
    };
    for w in NSApplication::sharedApplication(mtm).windows().iter() {
        if w.title().to_string() == title && w.isVisible() {
            w.orderBack(None);
        }
    }
}

pub fn pin_windows(bar_title: &str, overlay_title: &str) -> bool {
    let Some(mtm) = MainThreadMarker::new() else {
        return false;
    };
    let app = NSApplication::sharedApplication(mtm);
    // The primary display (menu bar), where the agent's clicks and the
    // screen capture are. `mainScreen` follows the focused window and put
    // the overlay on a second monitor.
    let screen = NSScreen::screens(mtm).firstObject().or_else(|| NSScreen::mainScreen(mtm));
    let behavior = NSWindowCollectionBehavior::CanJoinAllSpaces
        | NSWindowCollectionBehavior::FullScreenAuxiliary
        | NSWindowCollectionBehavior::Stationary
        | NSWindowCollectionBehavior::IgnoresCycle;
    let mut found = false;
    for w in app.windows().iter() {
        let title = w.title().to_string();
        if title == overlay_title {
            found = true;
            w.setLevel(OVERLAY_LEVEL);
            w.setCollectionBehavior(behavior);
            w.setIgnoresMouseEvents(true);
            if let Some(s) = &screen {
                let target = s.frame();
                let current = w.frame();
                if current != target {
                    w.setFrame_display(target, true);
                }
            }
        } else if title == bar_title {
            w.setLevel(NSStatusWindowLevel);
            w.setCollectionBehavior(
                NSWindowCollectionBehavior::CanJoinAllSpaces
                    | NSWindowCollectionBehavior::FullScreenAuxiliary,
            );
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restores_swallowed_space_after_ime_commit() {
        let mut events = vec![
            egui::Event::Ime(egui::ImeEvent::Preedit {
                text: String::new(),
                active_range_chars: None,
            }),
            egui::Event::Ime(egui::ImeEvent::Commit("xin".into())),
        ];
        let mut pending = VecDeque::from([(' ', Instant::now())]);
        restore_events(&mut events, &mut pending);
        assert!(pending.is_empty());
        assert_eq!(events.len(), 3);
        assert_eq!(events[2], egui::Event::Text(" ".into()));
    }

    #[test]
    fn skips_restore_when_commit_already_ends_with_delimiter_or_text_present() {
        let mut events = vec![egui::Event::Ime(egui::ImeEvent::Commit("xin ".into()))];
        let mut pending = VecDeque::from([(' ', Instant::now())]);
        restore_events(&mut events, &mut pending);
        assert_eq!(events.len(), 1);

        let mut events = vec![egui::Event::Text(" ".into())];
        let mut pending = VecDeque::from([(' ', Instant::now())]);
        restore_events(&mut events, &mut pending);
        assert!(pending.is_empty());
        assert_eq!(events.len(), 1);
    }

    #[test]
    fn restores_space_even_when_following_letter_keydown_batches_in_same_frame() {
        let now = Instant::now();
        let mut pending = VecDeque::new();
        // Simulate monitor seeing Space followed immediately by 'c' before the
        // next egui frame runs.
        record_keydown(&mut pending, Some(" "), true, false, now);
        record_keydown(&mut pending, Some("c"), true, false, now);

        let mut events = vec![
            egui::Event::Ime(egui::ImeEvent::Commit("xin".into())),
            egui::Event::Text("c".into()),
        ];
        restore_events(&mut events, &mut pending);
        assert!(pending.is_empty());
        assert_eq!(events.len(), 3);
        assert_eq!(events[1], egui::Event::Text(" ".into()));
        assert_eq!(events[2], egui::Event::Text("c".into()));
    }

    #[test]
    fn treats_digits_and_symbols_as_ime_delimiters_and_excludes_macos_fn_keys() {
        assert!(is_ime_delimiter(' '));
        assert!(is_ime_delimiter('1'));
        assert!(is_ime_delimiter('@'));
        assert!(!is_ime_delimiter('a'));
        assert!(!is_ime_delimiter('\n'));
        // macOS arrow / function keys (U+F700..=U+F8FF) must never be injected.
        assert!(!is_ime_delimiter('\u{F700}'));
        assert!(!is_ime_delimiter('\u{F702}'));
        assert!(!is_ime_delimiter('\u{F728}'));
    }

    #[test]
    fn consumes_normally_delivered_delimiter_in_mixed_commit_frame() {
        let now = Instant::now();
        let mut pending = VecDeque::new();
        record_keydown(&mut pending, Some(" "), true, false, now);
        record_keydown(&mut pending, Some(","), true, false, now);

        let mut events = vec![
            egui::Event::Ime(egui::ImeEvent::Commit("xin".into())),
            egui::Event::Text(",".into()),
        ];
        restore_events(&mut events, &mut pending);
        assert!(pending.is_empty(), "delivered comma must not stay queued");
        assert_eq!(
            events,
            vec![
                egui::Event::Ime(egui::ImeEvent::Commit("xin".into())),
                egui::Event::Text(" ".into()),
                egui::Event::Text(",".into()),
            ]
        );
    }
}
