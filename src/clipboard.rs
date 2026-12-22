//! The clipboard, as pages may use it. Servo gives it to every page at any time, but it can hold
//! something private, such as a password.

use std::cell::{Cell, RefCell};
use std::time::{Duration, Instant};

use arboard::Clipboard;
use servo::{ClipboardDelegate, StringRequest, WebView, WebViewId};

/// How long the user's last action counts. A busy page can take a while to react.
const PATIENCE: Duration = Duration::from_secs(5);

#[derive(Default)]
pub struct PageClipboard {
    system: RefCell<Option<Clipboard>>,
    /// The page that the user last did something on. Only that one can change the clipboard.
    acted: Cell<Option<(WebViewId, Instant)>>,
    /// The page that the user pastes into. Only that one can read the clipboard, and only once.
    pasting: Cell<Option<(WebViewId, Instant)>>,
}

impl PageClipboard {
    pub fn user_acted(&self, page: WebViewId) {
        self.acted.set(Some((page, Instant::now())));
    }

    pub fn user_pastes(&self, page: WebViewId) {
        self.pasting.set(Some((page, Instant::now())));
    }

    /// The clipboard now holds something that is not meant for a page. One that did not read what the
    /// user pasted just before could otherwise still do so.
    pub fn forget_paste(&self) {
        self.pasting.set(None);
    }

    /// Runs `work` with the clipboard, which opens when it is first used.
    fn with<T>(&self, work: impl FnOnce(&mut Clipboard) -> Result<T, arboard::Error>) -> Option<T> {
        let mut system = self.system.borrow_mut();
        if system.is_none() {
            *system = Clipboard::new()
                .inspect_err(|error| eprintln!("could not open the clipboard: {error}"))
                .ok();
        }
        work(system.as_mut()?).ok()
    }
}

fn is_recent<Page: PartialEq>(action: Option<(Page, Instant)>, page: &Page, now: Instant) -> bool {
    action.is_some_and(|(on, time)| on == *page && now < time + PATIENCE)
}

impl ClipboardDelegate for PageClipboard {
    fn clear(&self, page: WebView) {
        if is_recent(self.acted.get(), &page.id(), Instant::now()) {
            self.with(Clipboard::clear);
        }
    }

    fn get_text(&self, page: WebView, request: StringRequest) {
        if !is_recent(self.pasting.get(), &page.id(), Instant::now()) {
            request.failure("The user did not paste.".to_owned());
            return;
        }
        self.pasting.set(None);
        // There is no text if it holds a picture.
        request.success(self.with(Clipboard::get_text).unwrap_or_default());
    }

    fn set_text(&self, page: WebView, text: String) {
        if is_recent(self.acted.get(), &page.id(), Instant::now()) {
            self.with(|clipboard| clipboard.set_text(text));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn actions_count_for_one_page_and_a_short_time() {
        let now = Instant::now();
        assert!(!is_recent(None, &1, now));
        assert!(is_recent(Some((1, now)), &1, now));
        assert!(!is_recent(Some((2, now)), &1, now));
        assert!(!is_recent(Some((1, now)), &1, now + PATIENCE));
    }
}
