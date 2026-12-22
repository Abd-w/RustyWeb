//! What the user can ask the browser to do, and the keys that ask for it.

use std::path::PathBuf;

use url::Url;
use winit::keyboard::{Key, KeyCode, ModifiersState, NamedKey, PhysicalKey};

use crate::input::latin_letter;
use crate::screenshot::Shot;
use crate::settings::Settings;
use crate::store::ClearRange;
use crate::tabs::TabId;
use crate::vault_panel::VaultCommand;

pub enum Command {
    Back,
    Forward,
    Reload,
    /// Loads an address in the current tab.
    Go(Url),

    NewTab,
    Open {
        url: Url,
        background: bool,
    },
    SelectTab(TabId),
    /// Selects a tab by its place. The last place means the last tab, however many there are.
    SelectPlace(usize),
    NextTab,
    PreviousTab,
    MoveTab(TabId, usize),
    CloseTab(TabId),
    CloseCurrentTab,
    ReopenTab,

    FocusAddress,
    FocusPage,
    ToggleBookmark,
    ToggleBookmarksBar,
    EditBookmark(i64),
    RenameBookmark(i64, String),
    RemoveBookmark(i64),

    ToggleHistory,
    CloseHistory,
    /// The search text of the history panel changed.
    SearchHistory,
    RemoveFromHistory(String),
    AskToClear,
    Clear {
        range: ClearRange,
        site_data: bool,
    },

    ToggleDownloads,
    CloseDownloads,
    /// Asks where to put the file.
    SaveAs(Url),
    CancelDownload(u64),
    RetryDownload(u64),
    OpenDownload(u64),
    ShowDownload(u64),
    /// Opens a file even if it is a program.
    OpenFile(PathBuf),
    /// Removes what is finished from the list.
    ClearDownloads,
    /// Whether the page may start the downloads that wait for this answer.
    AnswerDownloads(bool),
    /// Cancels all downloads, and then closes this tab or the whole window.
    StopAndClose(Option<TabId>),

    Vault(VaultCommand),

    Screenshot(Shot),
    ShowFile(PathBuf),
    Zoom(Zoom),

    Find,
    /// Goes to the next match, or to the previous one.
    FindNext(bool),
    CloseFind,
    ToggleFullscreen,
    Home,
    ToggleSettings,
    CloseSettings,
    ChangeSettings(Box<Settings>),
    ImportBookmarks,
    ExportBookmarks,
    /// Whether to leave a page that could lose something.
    AnswerLeave(bool),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Zoom {
    In,
    Out,
    Reset,
}

/// The same steps that other browsers use.
const ZOOM_LEVELS: [f32; 15] = [
    0.3, 0.5, 0.67, 0.75, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0,
];

impl Command {
    /// Whether holding the key down does this again and again. For most commands that would undo or
    /// repeat something by accident, such as closing one tab after the other.
    pub fn repeats(&self) -> bool {
        matches!(
            self,
            Self::NextTab | Self::PreviousTab | Self::Zoom(_) | Self::FindNext(_)
        )
    }
}

impl Zoom {
    pub fn apply(self, current: f32) -> f32 {
        // The margin is for levels that lost some precision inside Servo.
        let next = match self {
            Zoom::In => ZOOM_LEVELS.iter().find(|level| **level > current + 0.01),
            Zoom::Out => ZOOM_LEVELS.iter().rfind(|level| **level < current - 0.01),
            Zoom::Reset => Some(&1.0),
        };
        next.copied().unwrap_or(current)
    }
}

/// Returns the command for a key press, or `None` if the key is not one of the browser's own.
pub fn from_key(key: &Key, physical: PhysicalKey, modifiers: ModifiersState) -> Option<Command> {
    let shift = modifiers.shift_key();
    // Windows reports the AltGr key as Ctrl and Alt together, and AltGr is for typing.
    let ctrl = modifiers.control_key() && !modifiers.alt_key();
    let alt = modifiers.alt_key() && !modifiers.control_key();

    if let Key::Named(named) = key {
        return Some(match named {
            NamedKey::ArrowLeft if alt => Command::Back,
            NamedKey::ArrowRight if alt => Command::Forward,
            NamedKey::BrowserBack => Command::Back,
            NamedKey::BrowserForward => Command::Forward,
            NamedKey::F5 | NamedKey::BrowserRefresh => Command::Reload,
            NamedKey::F3 => Command::FindNext(!shift),
            NamedKey::F11 => Command::ToggleFullscreen,
            NamedKey::Home if alt => Command::Home,
            NamedKey::F6 => Command::FocusAddress,
            NamedKey::Tab if ctrl && shift => Command::PreviousTab,
            NamedKey::Tab if ctrl => Command::NextTab,
            NamedKey::PageUp if ctrl => Command::PreviousTab,
            NamedKey::PageDown if ctrl => Command::NextTab,
            NamedKey::F4 if ctrl => Command::CloseCurrentTab,
            NamedKey::Delete if ctrl && shift => Command::AskToClear,
            _ => return None,
        });
    }
    if alt {
        return (letter(key, physical)? == 'd').then_some(Command::FocusAddress);
    }
    if !ctrl {
        return None;
    }
    if let Some(digit) = digit(key, physical)
        && !shift
    {
        return Some(match digit {
            0 => Command::Zoom(Zoom::Reset),
            9 => Command::SelectPlace(usize::MAX),
            _ => Command::SelectPlace(digit - 1),
        });
    }
    Some(match (letter(key, physical)?, shift) {
        ('+' | '=', _) => Command::Zoom(Zoom::In),
        ('-' | '_', _) => Command::Zoom(Zoom::Out),
        ('r', _) => Command::Reload,
        ('l', false) => Command::FocusAddress,
        ('l', true) => Command::Vault(VaultCommand::Toggle),
        ('t', false) => Command::NewTab,
        ('t', true) => Command::ReopenTab,
        ('w', false) => Command::CloseCurrentTab,
        ('d', false) => Command::ToggleBookmark,
        ('b', true) => Command::ToggleBookmarksBar,
        ('h', false) => Command::ToggleHistory,
        ('j', false) => Command::ToggleDownloads,
        ('s', true) => Command::Screenshot(Shot::SaveVisible),
        ('f', false) => Command::Find,
        ('g', _) => Command::FindNext(!shift),
        (',', false) => Command::ToggleSettings,
        _ => return None,
    })
}

/// The character of a key, in lower case. On a keyboard without Latin letters, such as a Russian
/// one, this is the letter that a US keyboard has in the same place.
fn letter(key: &Key, physical: PhysicalKey) -> Option<char> {
    if let Key::Character(text) = key
        && let Some(character) = text.chars().next()
        && character.is_ascii()
    {
        return Some(character.to_ascii_lowercase());
    }
    latin_letter(physical)
}

/// Digits go by the place of the key too: on a French keyboard they need Shift.
fn digit(key: &Key, physical: PhysicalKey) -> Option<usize> {
    if let Key::Character(text) = key
        && let Ok(digit) = text.parse::<u8>()
    {
        return Some(digit.into());
    }
    let PhysicalKey::Code(code) = physical else {
        return None;
    };
    const DIGITS: [KeyCode; 10] = [
        KeyCode::Digit0,
        KeyCode::Digit1,
        KeyCode::Digit2,
        KeyCode::Digit3,
        KeyCode::Digit4,
        KeyCode::Digit5,
        KeyCode::Digit6,
        KeyCode::Digit7,
        KeyCode::Digit8,
        KeyCode::Digit9,
    ];
    // Some layouts have `-` or `+` on this row, and those zoom.
    if matches!(key, Key::Character(text) if matches!(text.as_str(), "-" | "_" | "+" | "=")) {
        return None;
    }
    DIGITS.iter().position(|digit| *digit == code)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CTRL: ModifiersState = ModifiersState::CONTROL;
    const SHIFT: ModifiersState = ModifiersState::SHIFT;
    const ALT: ModifiersState = ModifiersState::ALT;

    fn press(text: &str, code: KeyCode, modifiers: ModifiersState) -> Option<Command> {
        from_key(
            &Key::Character(text.into()),
            PhysicalKey::Code(code),
            modifiers,
        )
    }

    #[test]
    fn letters_work_with_and_without_shift() {
        assert!(matches!(
            press("t", KeyCode::KeyT, CTRL),
            Some(Command::NewTab)
        ));
        assert!(matches!(
            press("T", KeyCode::KeyT, CTRL | SHIFT),
            Some(Command::ReopenTab)
        ));
        assert!(press("t", KeyCode::KeyT, SHIFT).is_none());
        assert!(press("s", KeyCode::KeyS, CTRL).is_none());
    }

    #[test]
    fn keys_find_text_and_open_the_settings() {
        let named =
            |key, modifiers| from_key(&Key::Named(key), PhysicalKey::Code(KeyCode::F3), modifiers);
        assert!(matches!(
            named(NamedKey::F3, ModifiersState::empty()),
            Some(Command::FindNext(true))
        ));
        assert!(matches!(
            named(NamedKey::F3, SHIFT),
            Some(Command::FindNext(false))
        ));
        assert!(named(NamedKey::Home, ModifiersState::empty()).is_none());
        assert!(matches!(
            press("f", KeyCode::KeyF, CTRL),
            Some(Command::Find)
        ));
        assert!(matches!(
            press(",", KeyCode::Comma, CTRL),
            Some(Command::ToggleSettings)
        ));
    }

    #[test]
    fn altgr_types_characters() {
        assert!(press("@", KeyCode::KeyL, CTRL | ALT).is_none());
        assert!(press("{", KeyCode::Digit7, CTRL | ALT).is_none());
    }

    #[test]
    fn other_keyboard_layouts_work() {
        assert!(matches!(
            press("е", KeyCode::KeyT, CTRL),
            Some(Command::NewTab)
        ));
        assert!(matches!(
            press("é", KeyCode::Digit2, CTRL),
            Some(Command::SelectPlace(1))
        ));
        // On a French keyboard this key is A, and Q is elsewhere.
        assert!(press("a", KeyCode::KeyQ, CTRL).is_none());
    }

    #[test]
    fn digits_select_tabs_and_zero_resets_the_zoom() {
        assert!(matches!(
            press("1", KeyCode::Digit1, CTRL),
            Some(Command::SelectPlace(0))
        ));
        assert!(matches!(
            press("9", KeyCode::Digit9, CTRL),
            Some(Command::SelectPlace(usize::MAX))
        ));
        assert!(matches!(
            press("0", KeyCode::Numpad0, CTRL),
            Some(Command::Zoom(Zoom::Reset))
        ));
        assert!(matches!(
            press("-", KeyCode::Digit6, CTRL),
            Some(Command::Zoom(Zoom::Out))
        ));
    }

    #[test]
    fn zoom_moves_between_fixed_levels() {
        assert_eq!(Zoom::In.apply(1.0), 1.1);
        assert_eq!(Zoom::In.apply(1.1000001), 1.25);
        assert_eq!(Zoom::Out.apply(1.0), 0.9);
        assert_eq!(Zoom::Out.apply(0.3), 0.3);
        assert_eq!(Zoom::In.apply(4.0), 4.0);
        assert_eq!(Zoom::Reset.apply(2.5), 1.0);
    }
}
