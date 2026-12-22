//! Converts window system input into the types Servo expects.

use egui::CursorIcon;
use servo::{
    Code, Cursor, Key, KeyState, KeyboardEvent, Location, Modifiers,
    MouseButton as PageMouseButton, NamedKey,
};
use winit::event::{ElementState, KeyEvent, MouseButton};
use winit::keyboard::{self, KeyCode, KeyLocation, ModifiersState, PhysicalKey};

pub fn keyboard_event(event: &KeyEvent, modifiers: ModifiersState) -> KeyboardEvent {
    KeyboardEvent::new_without_event(
        match event.state {
            ElementState::Pressed => KeyState::Down,
            ElementState::Released => KeyState::Up,
        },
        page_key(&event.logical_key, event.physical_key, modifiers),
        match event.physical_key {
            PhysicalKey::Code(physical) => code(physical),
            PhysicalKey::Unidentified(_) => Code::Unidentified,
        },
        match event.location {
            KeyLocation::Standard => Location::Standard,
            KeyLocation::Left => Location::Left,
            KeyLocation::Right => Location::Right,
            KeyLocation::Numpad => Location::Numpad,
        },
        self::modifiers(modifiers),
        event.repeat,
        false,
    )
}

/// With Ctrl, Servo looks for Latin letters, such as the C of Ctrl+C. A Russian keyboard has none,
/// so the place of the key counts there.
fn page_key(logical: &keyboard::Key, physical: PhysicalKey, modifiers: ModifiersState) -> Key {
    if modifiers.control_key()
        && !modifiers.alt_key()
        && let keyboard::Key::Character(text) = logical
        && !text.is_ascii()
        && let Some(letter) = latin_letter(physical)
    {
        return Key::Character(letter.to_string());
    }
    key(logical)
}

/// Whether a key press pastes into the page.
pub fn is_paste(logical: &keyboard::Key, physical: PhysicalKey, modifiers: ModifiersState) -> bool {
    match page_key(logical, physical, modifiers) {
        Key::Character(text) => modifiers.control_key() && text.eq_ignore_ascii_case("v"),
        Key::Named(NamedKey::Insert) => modifiers.shift_key(),
        key => key == Key::Named(NamedKey::Paste),
    }
}

/// The letter that a US keyboard has in this place, in lower case.
pub fn latin_letter(physical: PhysicalKey) -> Option<char> {
    let PhysicalKey::Code(code) = physical else {
        return None;
    };
    let name = format!("{code:?}");
    let letter = name.strip_prefix("Key")?.chars().next()?;
    Some(letter.to_ascii_lowercase())
}

fn key(key: &keyboard::Key) -> Key {
    match key {
        keyboard::Key::Character(text) => Key::Character(text.to_string()),
        keyboard::Key::Named(keyboard::NamedKey::Space) => Key::Character(" ".into()),
        // On Windows this is the Windows key, which the web calls Meta.
        keyboard::Key::Named(keyboard::NamedKey::Super) => Key::Named(NamedKey::Meta),
        // Both libraries name their keys after the W3C UI Events specification.
        keyboard::Key::Named(named) => format!("{named:?}")
            .parse()
            .map_or(Key::Named(NamedKey::Unidentified), Key::Named),
        keyboard::Key::Dead(_) => Key::Named(NamedKey::Dead),
        keyboard::Key::Unidentified(_) => Key::Named(NamedKey::Unidentified),
    }
}

fn code(code: KeyCode) -> Code {
    match code {
        KeyCode::SuperLeft => Code::MetaLeft,
        KeyCode::SuperRight => Code::MetaRight,
        _ => format!("{code:?}").parse().unwrap_or(Code::Unidentified),
    }
}

pub fn modifiers(state: ModifiersState) -> Modifiers {
    let mut modifiers = Modifiers::empty();
    modifiers.set(Modifiers::CONTROL, state.control_key());
    modifiers.set(Modifiers::SHIFT, state.shift_key());
    modifiers.set(Modifiers::ALT, state.alt_key());
    modifiers.set(Modifiers::META, state.super_key());
    modifiers
}

pub fn mouse_button(button: MouseButton) -> PageMouseButton {
    match button {
        MouseButton::Left => PageMouseButton::Primary,
        MouseButton::Right => PageMouseButton::Secondary,
        MouseButton::Middle => PageMouseButton::Auxiliary,
        MouseButton::Back => PageMouseButton::Back,
        MouseButton::Forward => PageMouseButton::Forward,
        MouseButton::Other(number) => PageMouseButton::Other(number),
    }
}

pub fn cursor_icon(cursor: Cursor) -> CursorIcon {
    match cursor {
        Cursor::None => CursorIcon::None,
        Cursor::Default => CursorIcon::Default,
        Cursor::Pointer => CursorIcon::PointingHand,
        Cursor::ContextMenu => CursorIcon::ContextMenu,
        Cursor::Help => CursorIcon::Help,
        Cursor::Progress => CursorIcon::Progress,
        Cursor::Wait => CursorIcon::Wait,
        Cursor::Cell => CursorIcon::Cell,
        Cursor::Crosshair => CursorIcon::Crosshair,
        Cursor::Text => CursorIcon::Text,
        Cursor::VerticalText => CursorIcon::VerticalText,
        Cursor::Alias => CursorIcon::Alias,
        Cursor::Copy => CursorIcon::Copy,
        Cursor::Move => CursorIcon::Move,
        Cursor::NoDrop => CursorIcon::NoDrop,
        Cursor::NotAllowed => CursorIcon::NotAllowed,
        Cursor::Grab => CursorIcon::Grab,
        Cursor::Grabbing => CursorIcon::Grabbing,
        Cursor::EResize => CursorIcon::ResizeEast,
        Cursor::NResize => CursorIcon::ResizeNorth,
        Cursor::NeResize => CursorIcon::ResizeNorthEast,
        Cursor::NwResize => CursorIcon::ResizeNorthWest,
        Cursor::SResize => CursorIcon::ResizeSouth,
        Cursor::SeResize => CursorIcon::ResizeSouthEast,
        Cursor::SwResize => CursorIcon::ResizeSouthWest,
        Cursor::WResize => CursorIcon::ResizeWest,
        Cursor::EwResize => CursorIcon::ResizeHorizontal,
        Cursor::NsResize => CursorIcon::ResizeVertical,
        Cursor::NeswResize => CursorIcon::ResizeNeSw,
        Cursor::NwseResize => CursorIcon::ResizeNwSe,
        Cursor::ColResize => CursorIcon::ResizeColumn,
        Cursor::RowResize => CursorIcon::ResizeRow,
        Cursor::AllScroll => CursorIcon::AllScroll,
        Cursor::ZoomIn => CursorIcon::ZoomIn,
        Cursor::ZoomOut => CursorIcon::ZoomOut,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_used_for_editing_and_scrolling_convert() {
        use keyboard::NamedKey as Winit;
        for (from, to) in [
            (Winit::Enter, NamedKey::Enter),
            (Winit::Backspace, NamedKey::Backspace),
            (Winit::Delete, NamedKey::Delete),
            (Winit::Tab, NamedKey::Tab),
            (Winit::Escape, NamedKey::Escape),
            (Winit::ArrowLeft, NamedKey::ArrowLeft),
            (Winit::ArrowRight, NamedKey::ArrowRight),
            (Winit::ArrowUp, NamedKey::ArrowUp),
            (Winit::ArrowDown, NamedKey::ArrowDown),
            (Winit::PageUp, NamedKey::PageUp),
            (Winit::PageDown, NamedKey::PageDown),
            (Winit::Home, NamedKey::Home),
            (Winit::End, NamedKey::End),
            (Winit::Control, NamedKey::Control),
            (Winit::Shift, NamedKey::Shift),
            (Winit::Super, NamedKey::Meta),
            (Winit::F5, NamedKey::F5),
        ] {
            assert_eq!(key(&keyboard::Key::Named(from)), Key::Named(to));
        }
        assert_eq!(
            key(&keyboard::Key::Named(Winit::Space)),
            Key::Character(" ".into())
        );
    }

    #[test]
    fn shortcuts_of_pages_work_without_latin_letters() {
        let press = |text: &str, code, modifiers| {
            page_key(
                &keyboard::Key::Character(text.into()),
                PhysicalKey::Code(code),
                modifiers,
            )
        };
        let is = |text: &str| Key::Character(text.into());
        const CTRL: ModifiersState = ModifiersState::CONTROL;
        assert_eq!(press("с", KeyCode::KeyC, CTRL), is("c"));
        assert_eq!(press("с", KeyCode::KeyC, ModifiersState::empty()), is("с"));
        // On a French keyboard, the key in the place of Q is A.
        assert_eq!(press("a", KeyCode::KeyQ, CTRL), is("a"));
        assert_eq!(press("é", KeyCode::Digit2, CTRL), is("é"));
    }

    #[test]
    fn only_some_keys_paste() {
        let is_paste = |text: &str, code, modifiers| {
            let key = keyboard::Key::Character(text.into());
            is_paste(&key, PhysicalKey::Code(code), modifiers)
        };
        const CTRL: ModifiersState = ModifiersState::CONTROL;
        assert!(is_paste("v", KeyCode::KeyV, CTRL));
        assert!(is_paste("V", KeyCode::KeyV, CTRL | ModifiersState::SHIFT));
        assert!(is_paste("м", KeyCode::KeyV, CTRL));
        assert!(!is_paste("v", KeyCode::KeyV, ModifiersState::empty()));
        assert!(!is_paste("c", KeyCode::KeyC, CTRL));
    }

    #[test]
    fn physical_keys_convert() {
        for (from, to) in [
            (KeyCode::KeyA, Code::KeyA),
            (KeyCode::Digit1, Code::Digit1),
            (KeyCode::Space, Code::Space),
            (KeyCode::Numpad0, Code::Numpad0),
            (KeyCode::BracketLeft, Code::BracketLeft),
            (KeyCode::SuperLeft, Code::MetaLeft),
        ] {
            assert_eq!(code(from), to);
        }
    }
}
