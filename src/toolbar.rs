//! The toolbar: navigation buttons, the address field with its suggestions, and the menu.

use egui::text::{CCursor, CCursorRange};
use egui::{
    Area, Button, Frame, Id, Key, Margin, Modifiers, Order, Panel, Popup, PopupCloseBehavior, Pos2,
    Rect, Response, RichText, Sense, Stroke, StrokeKind, TextEdit, Ui, Vec2,
};
use rustyweb_media::live::InUse;
use url::Url;

use crate::address;
use crate::command::{Command, Zoom};
use crate::downloads::Summary;
use crate::icons::{self, Icon};
use crate::screenshot::Shot;
use crate::store::{Store, Suggestion};
use crate::tab_strip::one_line;
use crate::tabs::TabId;
use crate::theme;
use crate::vault_panel::{KeyButton, VaultCommand, show_key_button};

const BUTTON: f32 = 32.0;
const SUGGESTIONS: usize = 7;

/// What the toolbar shows about the page.
pub struct PageState<'a> {
    /// `None` for the start page.
    pub address: Option<&'a Url>,
    pub can_go_back: bool,
    pub can_go_forward: bool,
    /// `None` for the start page, which cannot be a bookmark.
    pub bookmarked: Option<bool>,
    pub zoom: f32,
    pub can_reopen_tab: bool,
    pub bookmarks_bar: bool,
    /// `None` as long as nothing was downloaded.
    pub downloads: Option<Summary>,
    /// `None` if there is nothing to fill in.
    pub key: Option<KeyButton>,
    /// The devices that pages use now, and the tab of the page.
    pub in_use: InUse,
    pub capturing_tab: Option<TabId>,
    pub can_lock: bool,
    /// The address of the web search, see [`address::to_url`].
    pub search: &'a str,
}

#[derive(Default)]
pub struct Toolbar {
    address: String,
    /// Whether `address` holds the user's text rather than the address of the page.
    edited: bool,
    focus_requested: bool,
    /// The user's own text, while `address` shows a suggestion.
    typed: String,
    /// Suggestions for `typed`. The list is on screen whenever this is not empty.
    suggestions: Vec<Suggestion>,
    chosen: Option<usize>,
}

impl Toolbar {
    pub fn request_focus(&mut self) {
        self.focus_requested = true;
    }

    /// The keyboard goes to the page now.
    pub fn leave(&mut self) {
        self.focus_requested = false;
        self.close_suggestions();
    }

    /// Whether the keyboard belongs to the address field, or is about to.
    pub fn wants_keys(&self, ctx: &egui::Context) -> bool {
        self.focus_requested || ctx.memory(|memory| memory.has_focus(address_id()))
    }

    fn set_address(&mut self, page: &PageState, longest_host: usize) {
        self.address = page
            .address
            .map_or_else(String::new, |url| address::shown(url, longest_host));
    }

    /// Goes back to showing the address of the page.
    pub fn stop_editing(&mut self) {
        self.edited = false;
        self.close_suggestions();
    }

    fn close_suggestions(&mut self) {
        self.suggestions.clear();
        self.chosen = None;
    }

    pub fn show(
        &mut self,
        ui: &mut Ui,
        page: &PageState,
        store: &Store,
        commands: &mut Vec<Command>,
    ) {
        let palette = theme::palette(ui.ctx());
        Panel::top("toolbar")
            .frame(
                Frame::new()
                    .fill(palette.toolbar)
                    .inner_margin(Margin::symmetric(6, 5)),
            )
            .show_separator_line(false)
            .show_inside(ui, |ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                ui.horizontal(|ui| {
                    let mut button = |icon, enabled, tooltip: &str, command| {
                        if icons::button(ui, icon, BUTTON, enabled, tooltip).clicked() {
                            commands.push(command);
                        }
                    };
                    button(
                        Icon::Back,
                        page.can_go_back,
                        "Back (Alt+Left)",
                        Command::Back,
                    );
                    button(
                        Icon::Forward,
                        page.can_go_forward,
                        "Forward (Alt+Right)",
                        Command::Forward,
                    );
                    button(Icon::Reload, true, "Reload (F5)", Command::Reload);
                    ui.add_space(4.0);

                    let extra = [
                        page.downloads.is_some(),
                        page.key.is_some(),
                        page.in_use.camera,
                        page.in_use.microphone,
                    ];
                    let buttons = 2.0 + extra.into_iter().filter(|shown| *shown).count() as f32;
                    let width = ui.available_width() - buttons * (BUTTON + 2.0) - 4.0;
                    let (field, _) =
                        ui.allocate_exact_size(Vec2::new(width, BUTTON), Sense::hover());
                    self.show_address(ui, field, page, store, commands);
                    ui.add_space(4.0);

                    let devices = [
                        (page.in_use.camera, Icon::Webcam, "A page uses your camera"),
                        (
                            page.in_use.microphone,
                            Icon::Microphone,
                            "A page uses your microphone",
                        ),
                    ];
                    for (is_used, icon, tooltip) in devices {
                        if !is_used {
                            ui.skip_ahead_auto_ids(1);
                        } else if icons::button(ui, icon, BUTTON, true, tooltip).clicked()
                            && let Some(tab) = page.capturing_tab
                        {
                            commands.push(Command::SelectTab(tab));
                        }
                    }
                    if let Some(key) = &page.key {
                        show_key_button(ui, BUTTON, key, commands);
                    } else {
                        // The buttons after it keep their names, and so an open menu stays open.
                        ui.skip_ahead_auto_ids(1);
                    }
                    if let Some(downloads) = &page.downloads
                        && show_downloads(ui, downloads).clicked()
                    {
                        commands.push(Command::ToggleDownloads);
                    }
                    let camera = icons::button(ui, Icon::Camera, BUTTON, true, "Screenshot");
                    Popup::menu(&camera).show(|ui| {
                        theme::roomy_menu(ui, 240.0);
                        screenshot_items(ui, commands);
                    });
                    let menu = icons::button(ui, Icon::Menu, BUTTON, true, "Menu");
                    // The zoom buttons keep the menu open, since zooming often takes several clicks.
                    Popup::menu(&menu)
                        .close_behavior(PopupCloseBehavior::CloseOnClickOutside)
                        .show(|ui| main_menu(ui, page, commands));
                });
            });
    }

    fn show_address(
        &mut self,
        ui: &mut Ui,
        rect: Rect,
        page: &PageState,
        store: &Store,
        commands: &mut Vec<Command>,
    ) {
        let palette = theme::palette(ui.ctx());
        let focused = ui.memory(|memory| memory.has_focus(address_id()));
        ui.painter().rect_filled(rect, 8.0, palette.field);
        if focused {
            let outline = Stroke::new(1.5_f32, palette.accent);
            ui.painter()
                .rect_stroke(rect, 8.0, outline, StrokeKind::Inside);
        }

        if !self.edited {
            // The whole address is there to copy or change, but at rest its host must be in view.
            let fits = (rect.width() / 9.0) as usize;
            let longest_host = fits.saturating_sub(12).max(16);
            self.set_address(page, if focused { usize::MAX } else { longest_host });
        }

        // These keys belong to the list while it is open, so the text field must not see them.
        if focused && !self.suggestions.is_empty() {
            let pressed =
                |key| ui.input_mut(|input| input.count_and_consume_key(Modifiers::NONE, key) > 0);
            if pressed(Key::ArrowDown) {
                self.choose(next_choice(self.chosen, self.suggestions.len(), true));
                move_cursor_to_end(ui, &self.address);
            }
            if pressed(Key::ArrowUp) {
                self.choose(next_choice(self.chosen, self.suggestions.len(), false));
                move_cursor_to_end(ui, &self.address);
            }
        }

        let star_width = if page.bookmarked.is_some() { 30.0 } else { 6.0 };
        let text_rect = rect.with_max_x(rect.right() - star_width);
        let mut output = TextEdit::singleline(&mut self.address)
            .id(address_id())
            .hint_text("Search or enter address")
            .font(egui::FontId::proportional(14.5))
            .frame(Frame::new().inner_margin(Margin::symmetric(12, 0)))
            .min_size(Vec2::new(0.0, rect.height()))
            .vertical_align(egui::Align::Center)
            .desired_width(f32::INFINITY)
            .show(&mut ui.new_child(egui::UiBuilder::new().max_rect(text_rect)));
        let field = output.response.response;

        if let Some(bookmarked) = page.bookmarked {
            let (icon, tooltip) = if bookmarked {
                (Icon::StarFilled, "Remove bookmark (Ctrl+D)")
            } else {
                (Icon::Star, "Bookmark this page (Ctrl+D)")
            };
            let place = Rect::from_center_size(
                Pos2::new(rect.right() - 17.0, rect.center().y),
                Vec2::splat(26.0),
            );
            let star = ui.interact(place, Id::new("bookmark star"), Sense::click());
            icons::paint_button(ui, icon, place, &star, true);
            if star.on_hover_text(tooltip).clicked() {
                commands.push(Command::ToggleBookmark);
            }
        }

        if field.changed() {
            self.edited = true;
            self.typed.clone_from(&self.address);
            self.chosen = None;
            self.suggestions = if self.typed.trim().is_empty() {
                Vec::new()
            } else {
                store.suggestions(&self.typed, SUGGESTIONS)
            };
        }
        let focus_requested = std::mem::take(&mut self.focus_requested);
        if focus_requested {
            field.request_focus();
        }
        if focus_requested || field.gained_focus() {
            if !self.edited {
                self.set_address(page, usize::MAX);
            }
            let everything =
                CCursorRange::two(CCursor::new(0), CCursor::new(self.address.chars().count()));
            output.state.cursor.set_char_range(Some(everything));
            output.state.store(ui.ctx(), field.id);
        }
        if field.lost_focus() {
            if ui.input(|input| input.key_pressed(Key::Enter)) {
                self.close_suggestions();
                if !self.edited && page.address.is_some_and(address::is_cut) {
                    commands.push(Command::Reload);
                } else {
                    commands.extend(address::to_url(&self.address, page.search).map(Command::Go));
                }
                return;
            }
            if ui.input(|input| input.key_pressed(Key::Escape)) {
                self.stop_editing();
                commands.push(Command::FocusPage);
                return;
            }
        }
        if !self.suggestions.is_empty() {
            self.show_suggestions(ui, rect, &field, commands);
        }
    }

    /// Shows a suggestion in the field, or the user's own text for `None`.
    fn choose(&mut self, chosen: Option<usize>) {
        self.chosen = chosen;
        self.address = match chosen {
            Some(index) => self.suggestions[index].url.clone(),
            None => self.typed.clone(),
        };
    }

    fn show_suggestions(
        &mut self,
        ui: &Ui,
        field: Rect,
        response: &Response,
        commands: &mut Vec<Command>,
    ) {
        let palette = theme::palette(ui.ctx());
        let mut clicked = None;
        let list = Area::new(Id::new("suggestions"))
            .order(Order::Foreground)
            .fixed_pos(field.left_bottom() + Vec2::new(0.0, 4.0))
            .show(ui.ctx(), |ui| {
                Frame::popup(ui.style())
                    .inner_margin(Margin::same(4))
                    .show(ui, |ui| {
                        ui.set_width(field.width() - 10.0);
                        ui.spacing_mut().item_spacing.y = 0.0;
                        for (index, suggestion) in self.suggestions.iter().enumerate() {
                            let size = Vec2::new(ui.available_width(), 30.0);
                            let (row, response) = ui.allocate_exact_size(size, Sense::click());
                            if self.chosen == Some(index) || response.hovered() {
                                ui.painter().rect_filled(row, 6.0, palette.hover);
                            }
                            show_suggestion(ui, row, suggestion);
                            if response.clicked() {
                                clicked = Some(index);
                            }
                        }
                    });
            });

        if let Some(index) = clicked {
            let url = std::mem::take(&mut self.suggestions[index].url);
            self.close_suggestions();
            commands.extend(address::without_search(&url).map(Command::Go));
        } else if ui.input(|input| input.pointer.any_pressed())
            && !list.response.contains_pointer()
            && !response.contains_pointer()
        {
            self.close_suggestions();
        }
    }
}

fn show_suggestion(ui: &Ui, row: Rect, suggestion: &Suggestion) {
    let palette = theme::palette(ui.ctx());
    let icon = Rect::from_center_size(
        Pos2::new(row.left() + 17.0, row.center().y),
        Vec2::splat(13.0),
    );
    if suggestion.bookmarked {
        icons::paint(ui.painter(), Icon::StarFilled, icon, palette.accent);
    } else {
        icons::paint(ui.painter(), Icon::Page, icon, palette.weak_text);
    }

    let url = display_url(&suggestion.url);
    let title = one_line(&suggestion.title);
    let mut left = row.left() + 34.0;
    let mut text = |text: String, color, share: f32| {
        let width = (row.right() - 8.0 - left) * share;
        let galley = egui::WidgetText::from(RichText::new(text)).into_galley(
            ui,
            Some(egui::TextWrapMode::Truncate),
            width.max(0.0),
            egui::TextStyle::Body,
        );
        let position = Pos2::new(left, row.center().y - galley.size().y / 2.0);
        left += galley.size().x + 10.0;
        ui.painter().galley(position, galley, color);
    };
    if title.is_empty() {
        text(url, palette.text, 1.0);
    } else {
        text(title, palette.text, 0.6);
        text(url, palette.weak_text, 1.0);
    }
}

/// Leaves out the parts of an address that say little.
pub fn display_url(url: &str) -> String {
    let url = url.strip_prefix("https://").unwrap_or(url);
    let url = url.strip_prefix("http://").unwrap_or(url);
    one_line(url.strip_suffix('/').unwrap_or(url))
}

/// Moves through the list and then back to the user's own text, which is `None`.
fn next_choice(chosen: Option<usize>, count: usize, down: bool) -> Option<usize> {
    match (chosen, down) {
        (None, true) => Some(0),
        (None, false) => count.checked_sub(1),
        (Some(index), true) => (index + 1 < count).then_some(index + 1),
        (Some(index), false) => index.checked_sub(1),
    }
}

fn move_cursor_to_end(ui: &Ui, text: &str) {
    if let Some(mut state) = TextEdit::load_state(ui.ctx(), address_id()) {
        let end = CCursor::new(text.chars().count());
        state.cursor.set_char_range(Some(CCursorRange::one(end)));
        state.store(ui.ctx(), address_id());
    }
}

pub fn address_id() -> Id {
    Id::new("address")
}

/// The button for the list of downloads, with a bar that shows how far they are.
fn show_downloads(ui: &mut Ui, downloads: &Summary) -> Response {
    let palette = theme::palette(ui.ctx());
    let tooltip = match (downloads.active, downloads.progress) {
        (0, _) => "Downloads (Ctrl+J)".to_owned(),
        (_, Some(progress)) => format!("Downloading: {:.0}% (Ctrl+J)", progress * 100.0),
        (_, None) => "Downloading (Ctrl+J)".to_owned(),
    };
    let button = icons::button(ui, Icon::Download, BUTTON, true, &tooltip);
    let rect = button.rect;
    if downloads.active > 0 {
        let bar = Rect::from_min_max(
            Pos2::new(rect.left() + 5.0, rect.bottom() - 4.0),
            Pos2::new(rect.right() - 5.0, rect.bottom() - 1.0),
        );
        icons::paint_progress(ui, bar, downloads.progress);
    } else if downloads.news {
        let place = rect.right_top() + Vec2::new(-7.0, 7.0);
        ui.painter().circle_filled(place, 3.5, palette.accent);
    }
    button
}

fn screenshot_items(ui: &mut Ui, commands: &mut Vec<Command>) {
    let mut item = |text: &str, shortcut: &str, shot| {
        if ui.add(Button::new(text).shortcut_text(shortcut)).clicked() {
            commands.push(Command::Screenshot(shot));
            ui.close();
        }
    };
    item("Save visible page", "Ctrl+Shift+S", Shot::SaveVisible);
    item("Save full page", "", Shot::SaveFull);
    item("Copy visible page", "", Shot::CopyVisible);
}

fn main_menu(ui: &mut Ui, page: &PageState, commands: &mut Vec<Command>) {
    theme::roomy_menu(ui, 280.0);
    let item = |ui: &mut Ui, enabled, text: &str, shortcut: &str| {
        let button = Button::new(text).shortcut_text(shortcut);
        let clicked = ui.add_enabled(enabled, button).clicked();
        if clicked {
            ui.close();
        }
        clicked
    };

    if item(ui, true, "New tab", "Ctrl+T") {
        commands.push(Command::NewTab);
    }
    if item(ui, page.can_reopen_tab, "Reopen closed tab", "Ctrl+Shift+T") {
        commands.push(Command::ReopenTab);
    }
    ui.separator();

    ui.horizontal(|ui| {
        ui.add_space(ui.spacing().button_padding.x);
        ui.label("Zoom");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            let mut step = |ui: &mut Ui, text: &str, width: f32, tooltip: &str, zoom| {
                let size = Vec2::new(width, 26.0);
                let (rect, response) = ui.allocate_exact_size(size, Sense::click());
                let visuals = ui.style().interact(&response);
                ui.painter().rect_filled(rect, 6.0, visuals.bg_fill);
                ui.painter().text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    text,
                    egui::FontId::proportional(13.5),
                    visuals.text_color(),
                );
                if response.on_hover_text(tooltip).clicked() {
                    commands.push(Command::Zoom(zoom));
                }
            };
            let percent = format!("{:.0}%", page.zoom * 100.0);
            step(ui, "+", 30.0, "Zoom in (Ctrl+Plus)", Zoom::In);
            step(ui, &percent, 52.0, "Reset zoom (Ctrl+0)", Zoom::Reset);
            step(ui, "−", 30.0, "Zoom out (Ctrl+Minus)", Zoom::Out);
        });
    });
    ui.separator();

    let bookmark = if page.bookmarked == Some(true) {
        "Remove bookmark"
    } else {
        "Bookmark this page"
    };
    if item(ui, page.bookmarked.is_some(), bookmark, "Ctrl+D") {
        commands.push(Command::ToggleBookmark);
    }
    let bar = if page.bookmarks_bar {
        "Hide bookmarks bar"
    } else {
        "Show bookmarks bar"
    };
    if item(ui, true, bar, "Ctrl+Shift+B") {
        commands.push(Command::ToggleBookmarksBar);
    }
    if item(ui, true, "History", "Ctrl+H") {
        commands.push(Command::ToggleHistory);
    }
    if item(ui, true, "Downloads", "Ctrl+J") {
        commands.push(Command::ToggleDownloads);
    }
    if item(ui, true, "Passwords", "Ctrl+Shift+L") {
        commands.push(VaultCommand::Toggle.into());
    }
    if page.can_lock && item(ui, true, "Lock passwords", "") {
        commands.push(VaultCommand::Lock.into());
    }
    ui.separator();

    if item(ui, true, "Find in page", "Ctrl+F") {
        commands.push(Command::Find);
    }
    screenshot_items(ui, commands);
    if item(ui, true, "Full screen", "F11") {
        commands.push(Command::ToggleFullscreen);
    }
    ui.separator();

    if item(ui, true, "Clear browsing data…", "Ctrl+Shift+Del") {
        commands.push(Command::AskToClear);
    }
    if item(ui, true, "Settings", "Ctrl+,") {
        commands.push(Command::ToggleSettings);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arrows_go_through_the_suggestions_and_the_typed_text() {
        assert_eq!(next_choice(None, 2, true), Some(0));
        assert_eq!(next_choice(Some(0), 2, true), Some(1));
        assert_eq!(next_choice(Some(1), 2, true), None);
        assert_eq!(next_choice(None, 2, false), Some(1));
        assert_eq!(next_choice(Some(0), 2, false), None);
    }

    #[test]
    fn addresses_are_shown_without_scheme() {
        assert_eq!(display_url("https://servo.org/"), "servo.org");
        assert_eq!(display_url("http://localhost:80/a"), "localhost:80/a");
        assert_eq!(display_url("file:///tmp/a"), "file:///tmp/a");
    }
}
