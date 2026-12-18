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
use std::ptr::NonNull;
use std::sync::Once;
use std::time::{Duration, Instant};

/// Above menus and the Dock, like a screen-saver-level layer. The overlay
/// ignores the mouse, so this never blocks input.
const OVERLAY_LEVEL: isize = 1000;

/// Last non-alphabetic delimiter key pressed via macOS `KeyDown` (e.g. Space,
/// digits, or punctuation) while a Vietnamese input source is active. Used to
/// recover delimiters swallowed by `winit 0.30`'s `insertText:` handler when
/// macOS Vietnamese Simple Telex / Telex / VNI commits marked text.
static LAST_IME_DELIMITER: Mutex<Option<(char, Instant)>> = Mutex::new(None);
static IME_MONITOR_ONCE: Once = Once::new();

fn is_ime_delimiter(ch: char) -> bool {
    !ch.is_alphabetic() && !ch.is_control()
}

/// True when the active macOS keyboard input source is a Vietnamese IME
/// (e.g. `com.apple.inputmethod.VietnameseIM.VietnameseSimpleTelex`), so CJK
/// IMEs that intentionally use Space to confirm candidates without inserting
/// a literal space are never affected.
fn is_vietnamese_input_source() -> bool {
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
        let is_vi = if prop.is_null() {
            false
        } else {
            let id = (&*(prop as *const NSString)).to_string();
            id.contains("Vietnamese")
        };
        CFRelease(source);
        is_vi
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
                let mut recorded = None;
                if !has_cmd_or_ctrl
                    && is_vietnamese_input_source()
                    && let Some(chars) = event.characters()
                {
                    let s = chars.to_string();
                    let mut it = s.chars();
                    if let (Some(ch), None) = (it.next(), it.next())
                        && is_ime_delimiter(ch)
                    {
                        recorded = Some((ch, Instant::now()));
                    }
                }
                // Always overwrite on every KeyDown so a previous delimiter
                // never leaks onto a later unrelated key (e.g. Return).
                *LAST_IME_DELIMITER.lock() = recorded;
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

fn restore_events(events: &mut Vec<egui::Event>, pending: &mut Option<(char, Instant)>) {
    let Some((ch, at)) = *pending else {
        return;
    };
    if at.elapsed() > Duration::from_millis(150) {
        *pending = None;
        return;
    }
    let commit_idx = events.iter().rposition(|e| {
        matches!(e, egui::Event::Ime(egui::ImeEvent::Commit(s)) if !s.is_empty())
    });
    let Some(idx) = commit_idx else {
        // No IME commit in this frame: if the delimiter arrived normally as
        // `Event::Text`, clear it so it is never replayed later.
        if events
            .iter()
            .any(|e| matches!(e, egui::Event::Text(t) if t.contains(ch)))
        {
            *pending = None;
        }
        return;
    };
    *pending = None;
    let already_in_commit = matches!(
        &events[idx],
        egui::Event::Ime(egui::ImeEvent::Commit(s)) if s.ends_with(ch)
    );
    let already_after_commit = events[idx + 1..]
        .iter()
        .any(|e| matches!(e, egui::Event::Text(t) if t.starts_with(ch)));
    if !already_in_commit && !already_after_commit {
        events.insert(idx + 1, egui::Event::Text(ch.to_string()));
    }
}

/// Work around `winit 0.30` swallowing the Space/punctuation keypress that
/// commits marked text under macOS Vietnamese Simple Telex.
pub fn restore_ime_delimiter(ctx: &egui::Context) {
    install_ime_monitor();
    let mut pending = LAST_IME_DELIMITER.lock();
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
        let mut pending = Some((' ', Instant::now()));
        restore_events(&mut events, &mut pending);
        assert!(pending.is_none());
        assert_eq!(events.len(), 3);
        assert_eq!(events[2], egui::Event::Text(" ".into()));
    }

    #[test]
    fn skips_restore_when_commit_already_ends_with_delimiter_or_text_present() {
        let mut events = vec![egui::Event::Ime(egui::ImeEvent::Commit("xin ".into()))];
        let mut pending = Some((' ', Instant::now()));
        restore_events(&mut events, &mut pending);
        assert_eq!(events.len(), 1);

        let mut events = vec![egui::Event::Text(" ".into())];
        let mut pending = Some((' ', Instant::now()));
        restore_events(&mut events, &mut pending);
        assert!(pending.is_none());
        assert_eq!(events.len(), 1);
    }

    #[test]
    fn restores_space_even_when_unrelated_text_lands_in_same_frame() {
        let mut events = vec![
            egui::Event::Ime(egui::ImeEvent::Commit("xin".into())),
            egui::Event::Text("c".into()),
        ];
        let mut pending = Some((' ', Instant::now()));
        restore_events(&mut events, &mut pending);
        assert!(pending.is_none());
        assert_eq!(events.len(), 3);
        assert_eq!(events[1], egui::Event::Text(" ".into()));
        assert_eq!(events[2], egui::Event::Text("c".into()));
    }

    #[test]
    fn treats_digits_and_symbols_as_ime_delimiters() {
        assert!(is_ime_delimiter(' '));
        assert!(is_ime_delimiter('1'));
        assert!(is_ime_delimiter('@'));
        assert!(!is_ime_delimiter('a'));
        assert!(!is_ime_delimiter('\n'));
    }
}
