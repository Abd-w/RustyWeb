//! Applies the settings, and does what else the settings panel offers.

use egui::ThemePreference;
use rfd::FileDialog;
use servo::Theme;
use url::Url;
use winit::window::Fullscreen;

use super::{Browser, HOME_PAGE, system_theme};
use crate::bookmarks_file::{self, Contents};
use crate::panels::Notice;
use crate::reports::Report;
use crate::settings::{Look, Settings, SettingsPanel};
use crate::tabs::Tab;

/// Where the start page has the address of the web search.
const SEARCH_PLACE: &str = "{search address}";

impl Browser {
    pub(super) fn toggle_settings(&mut self) {
        if self.settings_panel.take().is_some() {
            self.focus_page();
            return;
        }
        self.history = None;
        self.downloads_open = false;
        self.passwords.close_panel();
        self.settings_panel = Some(SettingsPanel::new(&self.settings));
        self.page_focused = false;
    }

    pub(super) fn change_settings(&mut self, settings: Settings) {
        self.settings = settings;
        if let Err(error) = self.settings.save(&self.profile) {
            let text = format!("Could not save the settings: {error}");
            self.notice = Some(Notice::new(text));
        }
        self.apply_settings();
    }

    pub(super) fn apply_settings(&mut self) {
        self.tabs.sleep_after = self.settings.sleep_after();
        let preference = match self.settings.look {
            Look::System => ThemePreference::System,
            Look::Light => ThemePreference::Light,
            Look::Dark => ThemePreference::Dark,
        };
        self.egui.egui_ctx.set_theme(preference);
        self.show_theme();

        let home = home_url(self.settings.search());
        if home != self.home_url {
            // Start pages that are open must not search with the engine from before.
            let search = super::find::quoted(self.settings.search());
            let script = format!("document.querySelector('form').dataset.search = {search}");
            let start_pages = self.tabs.iter().filter(|tab| tab.address().is_none());
            for page in start_pages.filter_map(|tab| tab.page.as_ref()) {
                page.evaluate_javascript(&script, |_| {});
            }
            let old = std::mem::replace(&mut self.home_url, home);
            self.old_home_urls.push(old);
        }
    }

    /// The theme for pages, which is also that of the browser.
    pub(super) fn theme(&self) -> Theme {
        match self.settings.look {
            Look::System => system_theme(&self.window),
            Look::Light => Theme::Light,
            Look::Dark => Theme::Dark,
        }
    }

    pub(super) fn show_theme(&self) {
        for page in self.tabs.iter().filter_map(|tab| tab.page.as_ref()) {
            page.notify_theme_change(self.theme());
        }
    }

    /// Whether this is the browser's own start page, also one from before the settings changed.
    pub(super) fn is_home(&self, url: &Url) -> bool {
        *url == self.home_url || self.old_home_urls.contains(url)
    }

    /// A new tab as the user wants it.
    pub(super) fn new_tab(&self) -> Tab {
        match &self.settings.home {
            Some(url) => Tab::going_to(url.clone()),
            None => Tab::new(None),
        }
    }

    pub(super) fn go_home(&mut self) {
        let url = self.settings.home.as_ref().unwrap_or(&self.home_url);
        self.page().load(url.clone());
    }

    /// Fills the whole screen with the window, or stops that.
    pub(super) fn toggle_fullscreen(&mut self) {
        if self.fullscreen {
            // Only the page did this, and then the key means that the user wants out.
            self.leave_fullscreen();
            return;
        }
        self.window_fullscreen = !self.window_fullscreen;
        self.update_fullscreen();
        self.notice = self
            .window_fullscreen
            .then(|| Notice::new("Press F11 to leave full screen"));
    }

    pub(super) fn update_fullscreen(&self) {
        let fullscreen = self.fullscreen || self.window_fullscreen;
        self.window
            .set_fullscreen(fullscreen.then_some(Fullscreen::Borderless(None)));
    }

    /// Whether the tabs and the toolbar are on screen. In full screen they come when the mouse goes
    /// to the top, and stay while the user does something there.
    pub(super) fn shows_bars(&self) -> bool {
        if self.fullscreen {
            return false;
        }
        let ctx = &self.egui.egui_ctx;
        !self.window_fullscreen
            // They show that this is no page.
            || self.passwords.is_asking()
            || self.mouse.y < f64::from(self.bars)
            || self.toolbar.wants_keys(ctx)
            || (self.bars_shown && egui::Popup::is_any_open(ctx))
    }

    fn bookmarks_dialog(&self) -> FileDialog {
        let dialog = FileDialog::new().set_parent(&self.window);
        match dirs::document_dir().or_else(dirs::home_dir) {
            Some(folder) => dialog.set_directory(folder),
            None => dialog,
        }
    }

    pub(super) fn import_bookmarks(&self) {
        let dialog = self.bookmarks_dialog();
        self.reports.run(self.waker.clone(), move || {
            Report::BookmarksRead(bookmarks_file::ask_and_read(dialog))
        });
    }

    pub(super) fn export_bookmarks(&self) {
        let dialog = self.bookmarks_dialog();
        let bookmarks = self.bookmarks.clone();
        self.reports.run(self.waker.clone(), move || {
            Report::BookmarksWritten(bookmarks_file::ask_and_write(dialog, &bookmarks))
        });
    }

    pub(super) fn bookmarks_read(&mut self, contents: Result<Contents, String>) {
        let result = contents.and_then(|contents| {
            let added = self
                .store
                .import_bookmarks(&contents.bookmarks)
                .map_err(|error| error.to_string())?;
            Ok(import_text(&contents, added))
        });
        self.bookmarks = self.store.bookmarks();
        self.notice = Some(match result {
            Ok(text) => Notice::new(text),
            Err(error) => Notice::new(format!("Could not import bookmarks: {error}")),
        });
    }
}

fn import_text(contents: &Contents, added: usize) -> String {
    let mut text = match added {
        0 => "All of these bookmarks are here already.".to_owned(),
        1 => "1 bookmark imported.".to_owned(),
        _ => format!("{added} bookmarks imported."),
    };
    let known = contents.bookmarks.len() - added;
    if added > 0 && known > 0 {
        text += &format!(" {known} more were here already.");
    }
    if added > 0 && contents.has_folders {
        text += "\nRustyWeb has no folders, so they are in one list.";
    }
    text
}

/// The start page, with the web search that the user has chosen.
pub(super) fn home_url(search: &str) -> Url {
    let search = search.replace('&', "&amp;").replace('"', "&quot;");
    let encoded: String = HOME_PAGE
        .replace(SEARCH_PLACE, &search)
        .bytes()
        .map(|byte| format!("%{byte:02X}"))
        .collect();
    Url::parse(&format!("data:text/html;charset=utf-8,{encoded}")).expect("the home URL is valid")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_start_page_has_a_place_for_the_search() {
        assert_eq!(HOME_PAGE.matches(SEARCH_PLACE).count(), 1);
        assert_ne!(
            home_url("https://a.example/%s"),
            home_url("https://b.example/%s")
        );
    }

    #[test]
    fn the_notice_says_what_was_imported() {
        let bookmark = (String::new(), String::new());
        let mut contents = Contents {
            bookmarks: vec![bookmark; 3],
            has_folders: false,
        };
        assert_eq!(import_text(&contents, 3), "3 bookmarks imported.");
        assert!(import_text(&contents, 0).starts_with("All"));
        contents.has_folders = true;
        assert_eq!(
            import_text(&contents, 1),
            "1 bookmark imported. 2 more were here already.\nRustyWeb has no folders, so they are \
             in one list."
        );
    }
}
