//! What appears over the page: the history, the browser's own dialogs, and brief notices.

use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime};

use chrono::{DateTime, Local, NaiveDate};
use egui::{
    Align, Align2, Area, Button, Context, Event, Frame, Id, Key, Layout, Margin, Modal,
    ModalResponse, Order, Rect, RichText, ScrollArea, Sense, Sides, TextEdit, TextWrapMode, Ui,
    Vec2, WidgetText,
};
use url::Url;

use crate::command::Command;
use crate::icons::{self, Icon};
use crate::store::{Bookmark, ClearRange, Visit};
use crate::tab_strip::one_line;
use crate::tabs::TabId;
use crate::toolbar::display_url;
use crate::{address, downloads, theme};

/// How many visits the history panel shows. The search covers all of them.
pub const HISTORY_LIMIT: usize = 1000;
const PANEL_WIDTH: f32 = 380.0;
const HISTORY_ROW: f32 = 42.0;

/// Shows a panel along the right side of `page`. Escape closes it with the command `close`.
pub fn side_panel(
    ctx: &Context,
    id: &str,
    page: Rect,
    close: Command,
    commands: &mut Vec<Command>,
    contents: impl FnOnce(&mut Ui, &mut Vec<Command>),
) {
    let width = PANEL_WIDTH.min(page.width());
    let rect = page.with_min_x(page.right() - width);
    Area::new(Id::new(id))
        .order(Order::Middle)
        .fixed_pos(rect.min)
        .constrain(false)
        .show(ctx, |ui| {
            Frame::new()
                .fill(theme::palette(ctx).toolbar)
                .stroke(ui.visuals().window_stroke)
                .inner_margin(Margin::same(12))
                .show(ui, |ui| {
                    ui.set_width(rect.width() - 26.0);
                    ui.set_height(rect.height() - 26.0);
                    contents(ui, commands);
                });
        });
    // The address field may have used the key already.
    let is_used = commands
        .iter()
        .any(|command| matches!(command, Command::FocusPage));
    let escape = !is_used && ctx.input(|input| input.key_pressed(Key::Escape));
    if escape && !egui::Popup::is_any_open(ctx) && ctx.memory(|m| m.top_modal_layer().is_none()) {
        commands.push(close);
    }
}

/// Shows a box that darkens the whole window and lies across the toolbar. A page can draw neither, so
/// it cannot imitate this. Escape closes it with the command `close`.
pub fn window_panel(
    ctx: &Context,
    id: &str,
    close: Command,
    commands: &mut Vec<Command>,
    contents: impl FnOnce(&mut Ui, &mut Vec<Command>),
) {
    let id = Id::new(id);
    let area = Modal::default_area(id).anchor(Align2::CENTER_TOP, Vec2::new(0.0, 22.0));
    let modal = Modal::new(id)
        .area(area)
        .backdrop_color(egui::Color32::from_black_alpha(150))
        .frame(Frame::window(&ctx.global_style()).inner_margin(Margin::same(18)))
        .show(ctx, |ui| {
            ui.set_width((ctx.content_rect().width() - 70.0).min(PANEL_WIDTH));
            contents(ui, commands);
        });
    if modal.is_top_modal && ctx.input(|input| input.key_pressed(Key::Escape)) {
        commands.push(close);
    }
}

pub struct HistoryPanel {
    pub search: String,
    visits: Vec<Visit>,
    rows: Vec<Row>,
    focus_requested: bool,
}

#[derive(Debug, PartialEq)]
enum Row {
    Day(String),
    /// A place in `visits`.
    Visit(usize),
}

impl HistoryPanel {
    pub fn new(visits: Vec<Visit>) -> Self {
        let mut panel = Self {
            search: String::new(),
            visits: Vec::new(),
            rows: Vec::new(),
            focus_requested: true,
        };
        panel.set_visits(visits);
        panel
    }

    pub fn set_visits(&mut self, visits: Vec<Visit>) {
        let times = visits.iter().map(|visit| local(visit.time));
        self.rows = rows_by_day(times, Local::now().date_naive());
        self.visits = visits;
    }

    /// Shows the panel along the right side of `page`.
    pub fn show(&mut self, ctx: &Context, page: Rect, commands: &mut Vec<Command>) {
        side_panel(
            ctx,
            "history",
            page,
            Command::CloseHistory,
            commands,
            |ui, commands| {
                self.show_contents(ui, commands);
            },
        );
    }

    fn show_contents(&mut self, ui: &mut Ui, commands: &mut Vec<Command>) {
        let palette = theme::palette(ui.ctx());
        ui.horizontal(|ui| {
            ui.label(RichText::new("History").size(18.0));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if icons::button(ui, Icon::Close, 28.0, true, "Close (Ctrl+H)").clicked() {
                    commands.push(Command::CloseHistory);
                }
                if ui.button("Clear…").clicked() {
                    commands.push(Command::AskToClear);
                }
            });
        });
        ui.add_space(6.0);

        let search = ui.add(
            TextEdit::singleline(&mut self.search)
                .hint_text("Search history")
                .margin(Margin::symmetric(10, 7))
                .desired_width(f32::INFINITY),
        );
        if std::mem::take(&mut self.focus_requested) {
            search.request_focus();
        }
        if search.changed() {
            commands.push(Command::SearchHistory);
        }
        ui.add_space(6.0);

        if self.rows.is_empty() {
            ui.add_space(24.0);
            ui.vertical_centered(|ui| {
                ui.weak(if self.search.trim().is_empty() {
                    "Pages you visit appear here."
                } else {
                    "Nothing found."
                });
            });
            return;
        }
        ui.spacing_mut().item_spacing.y = 0.0;
        ScrollArea::vertical().auto_shrink(false).show_rows(
            ui,
            HISTORY_ROW,
            self.rows.len(),
            |ui, range| {
                for row in &self.rows[range] {
                    let size = Vec2::new(ui.available_width(), HISTORY_ROW);
                    match row {
                        Row::Day(day) => {
                            let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
                            ui.painter().text(
                                rect.left_bottom() + Vec2::new(8.0, -8.0),
                                Align2::LEFT_BOTTOM,
                                day,
                                egui::FontId::proportional(13.0),
                                palette.accent,
                            );
                        }
                        Row::Visit(place) => {
                            show_visit(ui, size, &self.visits[*place], commands);
                        }
                    }
                }
            },
        );
    }
}

fn show_visit(ui: &mut Ui, size: Vec2, visit: &Visit, commands: &mut Vec<Command>) {
    let palette = theme::palette(ui.ctx());
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let hovered = response.contains_pointer();
    if hovered {
        ui.painter().rect_filled(rect, 6.0, palette.hover);
    }
    let line = |text: String, size: f32, width: f32| {
        WidgetText::from(RichText::new(text).size(size)).into_galley(
            ui,
            Some(TextWrapMode::Truncate),
            width,
            egui::TextStyle::Body,
        )
    };

    let time = local(visit.time).format("%H:%M").to_string();
    let time = line(time, 12.0, 60.0);
    let time_left = rect.left() + 8.0;
    let time_top = rect.center().y - time.size().y / 2.0;
    ui.painter()
        .galley(egui::pos2(time_left, time_top), time, palette.weak_text);

    let left = rect.left() + 52.0;
    let width = rect.right() - left - if hovered { 36.0 } else { 8.0 };
    let url = display_url(&visit.url);
    let title = if visit.title.trim().is_empty() {
        url.clone()
    } else {
        one_line(&visit.title)
    };
    ui.painter().galley(
        egui::pos2(left, rect.top() + 4.0),
        line(title, 13.5, width),
        palette.text,
    );
    ui.painter().galley(
        egui::pos2(left, rect.top() + 22.0),
        line(url, 11.5, width),
        palette.weak_text,
    );

    if hovered {
        let place = Rect::from_center_size(
            egui::pos2(rect.right() - 18.0, rect.center().y),
            Vec2::splat(24.0),
        );
        let remove = ui.interact(place, Id::new(("remove visit", visit.id)), Sense::click());
        if remove.contains_pointer() {
            ui.painter().rect_filled(place, 6.0, palette.line);
        }
        icons::paint(
            ui.painter(),
            Icon::Close,
            place.shrink(7.0),
            palette.weak_text,
        );
        if remove
            .on_hover_text("Remove this page from history")
            .clicked()
        {
            commands.push(Command::RemoveFromHistory(visit.url.clone()));
            return;
        }
    }

    let Ok(url) = Url::parse(&visit.url) else {
        return;
    };
    if response.middle_clicked()
        || (response.clicked() && ui.input(|input| input.modifiers.command))
    {
        commands.push(Command::Open {
            url,
            background: true,
        });
    } else if response.clicked() {
        commands.push(Command::Go(url));
    }
}

fn local(time: SystemTime) -> DateTime<Local> {
    time.into()
}

/// Puts a heading before the first visit of each day. The newest visit comes first.
fn rows_by_day(times: impl Iterator<Item = DateTime<Local>>, today: NaiveDate) -> Vec<Row> {
    let mut rows = Vec::new();
    let mut last_day = None;
    for (place, time) in times.enumerate() {
        let day = time.date_naive();
        if last_day != Some(day) {
            rows.push(Row::Day(day_name(day, today)));
            last_day = Some(day);
        }
        rows.push(Row::Visit(place));
    }
    rows
}

fn day_name(day: NaiveDate, today: NaiveDate) -> String {
    let date = day.format("%A, %-d %B %Y");
    match (today - day).num_days() {
        0 => format!("Today · {date}"),
        1 => format!("Yesterday · {date}"),
        _ => date.to_string(),
    }
}

/// A dialog of the browser itself. Dialogs of pages are in `popup.rs`.
pub enum Dialog {
    Clear {
        range: ClearRange,
        site_data: bool,
    },
    Edit {
        id: i64,
        title: String,
        focus_requested: bool,
    },
    /// Asks before a downloaded program starts.
    OpenProgram(PathBuf),
    /// Asks before closing a tab or the window cancels this many downloads.
    StopDownloads {
        active: usize,
        tab: Option<TabId>,
    },
    /// The page says that it loses something if the user leaves it.
    Leave {
        site: String,
        closes_window: bool,
    },
}

impl Dialog {
    pub fn clear() -> Self {
        Self::Clear {
            range: ClearRange::LastHour,
            site_data: false,
        }
    }

    pub fn edit(bookmark: &Bookmark) -> Self {
        Self::Edit {
            id: bookmark.id,
            title: bookmark.title.clone(),
            focus_requested: true,
        }
    }

    /// Returns whether the dialog stays open.
    pub fn show(&mut self, ctx: &Context, commands: &mut Vec<Command>) -> bool {
        let mut leave = None;
        let modal = dialog(ctx, "browser dialog", |ui| match self {
            Self::Clear { range, site_data } => show_clear(ui, range, site_data, commands),
            Self::Edit {
                id,
                title,
                focus_requested,
            } => show_edit(ui, *id, title, focus_requested, commands),
            Self::OpenProgram(path) => {
                let name = downloads::file_name(path);
                let text = format!(
                    "“{name}” can change your computer. Open it only if you trust where it \
                     comes from."
                );
                show_question(ui, "Open this file?", &text, ("Open", "Cancel"), || {
                    commands.push(Command::OpenFile(path.clone()));
                })
            }
            Self::StopDownloads { active, tab } => {
                let text = if *active == 1 {
                    "A download is not finished. If you close RustyWeb now, it is cancelled."
                } else {
                    "Some downloads are not finished. If you close RustyWeb now, they are cancelled."
                };
                show_question(ui, "Close RustyWeb?", text, ("Close", "Keep open"), || {
                    commands.push(Command::StopAndClose(*tab));
                })
            }
            Self::Leave {
                site,
                closes_window,
            } => {
                let title = if *closes_window {
                    "Close RustyWeb?"
                } else {
                    "Leave this page?"
                };
                let text = format!("{site}: Changes you made may not be saved.");
                // The key that sent the address to go to may still be down.
                let is_enter = |event: &Event| {
                    matches!(
                        event,
                        Event::Key {
                            key: Key::Enter,
                            pressed: true,
                            repeat: false,
                            ..
                        }
                    )
                };
                // With the keyboard on a button, the key belongs to that.
                let enter = ui.memory(|memory| memory.focused().is_none())
                    && ui.input(|input| input.events.iter().any(is_enter));
                leave = Some(enter);
                show_question(ui, title, &text, ("Leave", "Stay"), || leave = Some(true)) || enter
            }
        });
        let is_done = modal.inner || modal.should_close();
        if let Some(leave) = leave
            && is_done
        {
            commands.push(Command::AnswerLeave(leave));
        }
        !is_done
    }
}

/// Shows a box in the middle of the window that must be answered first.
pub fn dialog<R>(
    ctx: &Context,
    id: &'static str,
    contents: impl FnOnce(&mut Ui) -> R,
) -> ModalResponse<R> {
    let frame = Frame::window(&ctx.global_style()).inner_margin(Margin::same(18));
    Modal::new(Id::new(id)).frame(frame).show(ctx, |ui| {
        ui.set_width((ctx.content_rect().width() - 70.0).min(360.0));
        contents(ui)
    })
}

/// Returns whether the dialog is done.
fn show_question(
    ui: &mut Ui,
    title: &str,
    text: &str,
    (action, cancel): (&str, &str),
    accept: impl FnOnce(),
) -> bool {
    ui.label(RichText::new(title).size(17.0));
    ui.add_space(6.0);
    ui.label(text);
    ui.add_space(8.0);
    let ((), (accepted, cancelled)) = answers(ui, action, cancel, true, |_| {});
    if accepted {
        accept();
    }
    accepted || cancelled
}

/// Returns whether the dialog is done.
fn show_clear(
    ui: &mut Ui,
    range: &mut ClearRange,
    site_data: &mut bool,
    commands: &mut Vec<Command>,
) -> bool {
    ui.label(RichText::new("Clear browsing data").size(17.0));
    ui.add_space(6.0);
    ui.label("Remove history from:");
    // Without an outline, an empty box is hard to see.
    ui.visuals_mut().widgets.inactive.bg_stroke = ui.visuals().window_stroke;
    for (value, name) in [
        (ClearRange::LastHour, "The last hour"),
        (ClearRange::LastDay, "The last day"),
        (ClearRange::Everything, "All time"),
    ] {
        ui.radio_value(range, value, name);
    }
    ui.add_space(4.0);
    ui.separator();
    ui.scope(|ui| {
        // Small corners, or the box looks like the round ones above.
        let widgets = &mut ui.visuals_mut().widgets;
        for state in [
            &mut widgets.inactive,
            &mut widgets.hovered,
            &mut widgets.active,
        ] {
            state.corner_radius = egui::CornerRadius::same(3);
        }
        ui.checkbox(site_data, "Also clear cookies and site data");
    });
    ui.label(
        RichText::new("Signs you out of all websites. This always covers all time.")
            .size(12.0)
            .weak(),
    );
    ui.add_space(8.0);
    let ((), (clear, cancel)) = answers(ui, "Clear", "Cancel", true, |_| {});
    if clear {
        commands.push(Command::Clear {
            range: *range,
            site_data: *site_data,
        });
    }
    clear || cancel
}

fn show_edit(
    ui: &mut Ui,
    id: i64,
    title: &mut String,
    focus_requested: &mut bool,
    commands: &mut Vec<Command>,
) -> bool {
    ui.label(RichText::new("Edit bookmark").size(17.0));
    ui.add_space(6.0);
    let field = ui.add(
        TextEdit::singleline(title)
            .margin(Margin::symmetric(10, 7))
            .desired_width(f32::INFINITY),
    );
    if std::mem::take(focus_requested) {
        field.request_focus();
        select_all(ui.ctx(), field.id, title);
    }
    ui.add_space(8.0);
    let valid = !title.trim().is_empty();
    let (delete, (save, cancel)) = answers(ui, "Save", "Cancel", valid, |ui| {
        ui.button("Delete").clicked()
    });
    let save = save || (valid && ui.input(|input| input.key_pressed(Key::Enter)));
    if delete {
        commands.push(Command::RemoveBookmark(id));
    } else if save && !cancel {
        commands.push(Command::RenameBookmark(id, title.trim().to_owned()));
    }
    delete || save || cancel
}

/// Selects what is in a text field, so that typing replaces it.
pub fn select_all(ctx: &Context, field: Id, text: &str) {
    use egui::text::{CCursor, CCursorRange};

    let mut state = TextEdit::load_state(ctx, field).unwrap_or_default();
    let end = CCursor::new(text.chars().count());
    let everything = CCursorRange::two(CCursor::new(0), end);
    state.cursor.set_char_range(Some(everything));
    state.store(ctx, field);
}

/// Shows two buttons on the right and returns which was clicked.
pub fn answers<R>(
    ui: &mut Ui,
    action: &str,
    cancel: &str,
    enabled: bool,
    left: impl FnOnce(&mut Ui) -> R,
) -> (R, (bool, bool)) {
    let accent = theme::palette(ui.ctx()).accent;
    Sides::new().show(ui, left, |ui| {
        let text = RichText::new(action).color(egui::Color32::WHITE);
        let action = ui.add_enabled(enabled, Button::new(text).fill(accent));
        let cancel = ui.button(cancel);
        (action.clicked(), cancel.clicked())
    })
}

/// A page can choose when a question appears, and the user can be just clicking there. So answers do
/// not count before the user could see the question.
pub const UNSEEN: Duration = Duration::from_millis(500);

const NOTICE_TIME: Duration = Duration::from_secs(6);

/// A short message in the corner that goes away by itself.
pub struct Notice {
    text: String,
    action: Option<(&'static str, Command)>,
    /// `None` for a notice that stays until the user has read it.
    until: Option<Instant>,
}

impl Notice {
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            action: None,
            until: Some(Instant::now() + NOTICE_TIME),
        }
    }

    pub fn lasting(text: impl Into<String>) -> Self {
        Self {
            until: None,
            ..Self::new(text)
        }
    }

    pub fn brief(text: impl Into<String>) -> Self {
        Self {
            until: Some(Instant::now() + Duration::from_millis(1500)),
            ..Self::new(text)
        }
    }

    pub fn with_action(mut self, name: &'static str, command: Command) -> Self {
        self.action = Some((name, command));
        self
    }

    /// Returns whether the notice stays.
    pub fn show(&mut self, ctx: &Context, page: Rect, commands: &mut Vec<Command>) -> bool {
        if let Some(until) = self.until {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return false;
            }
            ctx.request_repaint_after(left);
        }

        let area = Area::new(Id::new(("notice", &self.text)))
            .order(Order::Foreground)
            .pivot(Align2::RIGHT_BOTTOM)
            .fixed_pos(page.right_bottom() - Vec2::splat(14.0))
            .show(ctx, |ui| {
                Frame::popup(ui.style())
                    .inner_margin(Margin::symmetric(14, 9))
                    .show(ui, |ui| {
                        if self.until.is_none() {
                            ui.set_max_width((page.width() - 60.0).min(360.0));
                            ui.label(&self.text);
                            ui.add_space(4.0);
                            return ui.button("OK").clicked();
                        }
                        ui.horizontal(|ui| {
                            ui.set_max_width(page.width() - 60.0);
                            ui.label(&self.text);
                            if let Some((name, _)) = &self.action {
                                ui.add_space(6.0);
                                return ui.button(*name).clicked();
                            }
                            false
                        })
                        .inner
                    })
                    .inner
            });
        if area.inner {
            commands.extend(self.action.take().map(|(_, command)| command));
        }
        !area.inner
    }
}

/// Shows the address of the link under the mouse.
pub fn show_link(ctx: &Context, page: Rect, address: &str) {
    Area::new(Id::new("status"))
        .order(Order::Middle)
        .interactable(false)
        .pivot(Align2::LEFT_BOTTOM)
        .fixed_pos(page.left_bottom())
        .show(ctx, |ui| {
            Frame::popup(ui.style())
                .shadow(egui::Shadow::NONE)
                .inner_margin(Margin::symmetric(8, 4))
                .show(ui, |ui| {
                    ui.set_max_width(page.width() * 0.6);
                    let longest_host = (page.width() * 0.6 / 7.0) as usize;
                    let address = match Url::parse(address) {
                        Ok(url) if url.has_host() => {
                            address::shown(&url, longest_host.saturating_sub(12).max(16))
                        }
                        _ => address.to_owned(),
                    };
                    let text = RichText::new(one_line(&address)).size(12.0);
                    ui.add(egui::Label::new(text).truncate());
                });
        });
}

#[cfg(test)]
mod tests {
    use chrono::TimeZone;

    use super::*;

    #[test]
    fn visits_are_grouped_by_local_day() {
        let at = |day, hour| Local.with_ymd_and_hms(2026, 3, day, hour, 30, 0).unwrap();
        let today = at(10, 0).date_naive();
        let times = [at(10, 9), at(10, 0), at(9, 23), at(1, 12)];
        assert_eq!(
            rows_by_day(times.into_iter(), today),
            [
                Row::Day("Today · Tuesday, 10 March 2026".into()),
                Row::Visit(0),
                Row::Visit(1),
                Row::Day("Yesterday · Monday, 9 March 2026".into()),
                Row::Visit(2),
                Row::Day("Sunday, 1 March 2026".into()),
                Row::Visit(3),
            ]
        );
    }
}
