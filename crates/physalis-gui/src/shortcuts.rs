use iced::keyboard::{Key, Modifiers, key::Named};
use iced::{Event, Subscription, Task, event, window};

use crate::state::{Message, ViewportMode};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Shortcut {
    Pause,
    ResetCamera,
    ToggleComparison,
    Capture,
    Viewport(ViewportMode),
    Split,
    ClearPixel,
}

impl Shortcut {
    fn message(self) -> Message {
        match self {
            Self::Pause => Message::TogglePause,
            Self::ResetCamera => Message::ResetCamera,
            Self::ToggleComparison => Message::ToggleComparison,
            Self::Capture => Message::CaptureSnapshot,
            Self::Viewport(mode) => Message::ViewportSelected(mode),
            Self::Split => Message::SplitViewToggled(true),
            Self::ClearPixel => Message::ClearPixel,
        }
    }
}

fn map(key: Key<&str>, modifiers: Modifiers, repeat: bool) -> Option<Shortcut> {
    if repeat || !modifiers.is_empty() {
        return None;
    }
    Some(match key {
        Key::Named(Named::Space) => Shortcut::Pause,
        Key::Named(Named::Escape) => Shortcut::ClearPixel,
        Key::Character("r" | "R") => Shortcut::ResetCamera,
        Key::Character("a" | "A") => Shortcut::ToggleComparison,
        Key::Character("c" | "C") => Shortcut::Capture,
        Key::Character("1") => Shortcut::Viewport(ViewportMode::Render),
        Key::Character("2") => Shortcut::Viewport(ViewportMode::GlassBox3D),
        Key::Character("3") => Shortcut::Viewport(ViewportMode::Overlay),
        Key::Character("4") => Shortcut::Split,
        _ => return None,
    })
}

fn on_event(event: Event, status: event::Status, _: window::Id) -> Option<Message> {
    if status == event::Status::Ignored
        && let Event::Keyboard(iced::keyboard::Event::KeyPressed {
            key,
            modifiers,
            repeat,
            ..
        }) = event
    {
        return map(key.as_ref(), modifiers, repeat).map(Message::Shortcut);
    }
    None
}

pub(crate) fn subscription() -> Subscription<Message> {
    event::listen_with(on_event)
}

fn resolve(shortcut: Shortcut, focused: bool) -> Option<Message> {
    (!focused).then(|| shortcut.message())
}

pub(crate) fn dispatch(shortcut: Shortcut) -> Task<Message> {
    // Some keys, such as a press with no printable text, can reach the
    // subscription even while a text input is focused.
    use iced::advanced::widget::{operate, operation::focusable};

    operate(focusable::count()).then(move |count| {
        resolve(shortcut, count.focused.is_some()).map_or_else(Task::none, Task::done)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shortcut_keys_respect_focus_modifiers_and_key_repeat() {
        let bindings = [
            (Key::Named(Named::Space), Shortcut::Pause),
            (Key::Named(Named::Escape), Shortcut::ClearPixel),
            (Key::Character("r"), Shortcut::ResetCamera),
            (Key::Character("A"), Shortcut::ToggleComparison),
            (Key::Character("c"), Shortcut::Capture),
            (
                Key::Character("1"),
                Shortcut::Viewport(ViewportMode::Render),
            ),
            (
                Key::Character("2"),
                Shortcut::Viewport(ViewportMode::GlassBox3D),
            ),
            (
                Key::Character("3"),
                Shortcut::Viewport(ViewportMode::Overlay),
            ),
            (Key::Character("4"), Shortcut::Split),
        ];
        for (key, shortcut) in bindings {
            assert_eq!(map(key.clone(), Modifiers::empty(), false), Some(shortcut));
            assert_eq!(map(key.clone(), Modifiers::empty(), true), None);
            for modifier in [
                Modifiers::CTRL,
                Modifiers::SHIFT,
                Modifiers::ALT,
                Modifiers::LOGO,
            ] {
                assert_eq!(map(key.clone(), modifier, false), None);
            }
            assert!(resolve(shortcut, true).is_none());
            assert!(resolve(shortcut, false).is_some());
        }
        assert_eq!(map(Key::Character("9"), Modifiers::empty(), false), None);
        assert!(matches!(
            resolve(Shortcut::ClearPixel, false),
            Some(Message::ClearPixel)
        ));
        assert!(matches!(
            resolve(Shortcut::Split, false),
            Some(Message::SplitViewToggled(true))
        ));
    }
}
