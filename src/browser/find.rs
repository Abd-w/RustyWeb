//! Finding text in the page: the bar at the top right, and the script that does the work.

use std::time::{Duration, Instant};

use egui::{
    Align, Align2, Area, Context, Frame, Id, Key, Layout, Margin, Modifiers, Order, Rect, RichText,
    TextEdit, Vec2,
};
use servo::{JSValue, WebView, WebViewId};

use super::Browser;
use crate::command::Command;
use crate::events::PageEvent;
use crate::icons::{self, Icon};
use crate::panels::select_all;
use crate::theme;

const SCRIPT: &str = include_str!("find.js");
const NAME: &str = "window[Symbol.for('rustyweb find')]";
/// How long to wait for more letters. One letter alone is mostly the start of a word.
const TYPING_DELAY: Duration = Duration::from_millis(120);
const LETTER_DELAY: Duration = Duration::from_millis(350);
/// A page that has just opened gets some time to show its text.
const PAGE_DELAY: Duration = Duration::from_millis(400);
const BAR_WIDTH: f32 = 340.0;
/// How much of the page the bar takes at the top, with some space.
const BAR_HEIGHT: f32 = 48.0;
/// A page that says it has more matches than this is not telling the truth.
const MOST: f64 = 9999.0;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Found {
    /// Counts from one, and is zero if there is no match.
    current: u32,
    total: u32,
    /// There are more matches than the script counts.
    more: bool,
}

#[derive(Default)]
pub struct Finder {
    is_open: bool,
    query: String,
    focus_requested: bool,
    /// When to look for what the user typed.
    search_at: Option<Instant>,
    /// The page that is looking now. A page that is busy gets one question at a time.
    asked: Option<WebViewId>,
    /// The step to take after that answer.
    next_step: Option<i32>,
    /// The page that has the script.
    page: Option<WebViewId>,
    /// `None` until the page has answered.
    found: Option<Found>,
}

impl Finder {
    pub fn next_due(&self) -> Option<Instant> {
        self.search_at
    }

    /// The space that the bar needs. It is zero while the bar is closed.
    pub fn height(&self) -> f32 {
        if self.is_open { BAR_HEIGHT } else { 0.0 }
    }

    pub fn show(&mut self, ctx: &Context, page: Rect, commands: &mut Vec<Command>) {
        if !self.is_open {
            return;
        }
        let palette = theme::palette(ctx);
        let field_id = Id::new("find");
        if ctx.memory(|memory| memory.has_focus(field_id)) {
            // The field would give up the keyboard for these.
            let pressed = |modifiers, key| ctx.input_mut(|input| input.consume_key(modifiers, key));
            if pressed(Modifiers::SHIFT, Key::Enter) {
                commands.push(Command::FindNext(false));
            } else if pressed(Modifiers::NONE, Key::Enter) {
                commands.push(Command::FindNext(true));
            }
        }
        let width = BAR_WIDTH.min(page.width() - 16.0);
        Area::new(Id::new("find bar"))
            .order(Order::Middle)
            .pivot(Align2::RIGHT_TOP)
            .fixed_pos(page.right_top() + Vec2::new(-8.0, 8.0))
            .show(ctx, |ui| {
                Frame::popup(ui.style())
                    .fill(palette.toolbar)
                    .inner_margin(Margin::same(5))
                    .show(ui, |ui| {
                        ui.set_width(width - 12.0);
                        ui.spacing_mut().item_spacing.x = 2.0;
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let mut button = |icon, tooltip: &str, enabled, command| {
                                if icons::button(ui, icon, 28.0, enabled, tooltip).clicked() {
                                    commands.push(command);
                                }
                            };
                            let any = self.found.is_some_and(|found| found.total > 0);
                            button(Icon::Close, "Close (Esc)", true, Command::CloseFind);
                            let next = Command::FindNext(true);
                            button(Icon::Down, "Next (F3)", any, next);
                            let previous = Command::FindNext(false);
                            button(Icon::Up, "Previous (Shift+F3)", any, previous);
                            ui.add_space(4.0);
                            if let Some(found) = self.found.filter(|_| !self.query.is_empty()) {
                                let color = if found.total == 0 {
                                    palette.accent
                                } else {
                                    palette.weak_text
                                };
                                ui.label(RichText::new(text(found)).size(12.0).color(color));
                                ui.add_space(4.0);
                            }
                            let field = ui.add(
                                TextEdit::singleline(&mut self.query)
                                    .id(field_id)
                                    .hint_text("Find in page")
                                    .margin(Margin::symmetric(9, 5))
                                    .desired_width(f32::INFINITY),
                            );
                            if std::mem::take(&mut self.focus_requested) {
                                field.request_focus();
                                select_all(ctx, field_id, &self.query);
                            }
                            if field.lost_focus()
                                && ui.input(|input| input.key_pressed(Key::Escape))
                            {
                                commands.push(Command::CloseFind);
                            }
                            if field.changed() {
                                let delay = match self.query.trim().chars().count() {
                                    0 => {
                                        self.found = None;
                                        self.search_at = None;
                                        return;
                                    }
                                    1 => LETTER_DELAY,
                                    _ => TYPING_DELAY,
                                };
                                self.search_at = Some(Instant::now() + delay);
                            }
                        });
                    });
            });
    }

    /// The page of the active tab is another one now, or shows something else.
    fn page_changed(&mut self) {
        self.found = None;
        self.next_step = None;
        if self.is_open && !self.query.trim().is_empty() {
            self.search_at = Some(Instant::now() + PAGE_DELAY);
        }
    }
}

impl Browser {
    pub(super) fn open_find(&mut self) {
        if !self.finder.is_open {
            // They would cover the bar.
            self.close_panels();
        }
        self.finder.is_open = true;
        self.finder.focus_requested = true;
        self.page_focused = false;
        if self.finder.found.is_none() && !self.finder.query.trim().is_empty() {
            self.find(0);
        }
    }

    pub(super) fn find_next(&mut self, forward: bool) {
        if self.finder.query.trim().is_empty() {
            self.open_find();
            return;
        }
        if !self.finder.is_open {
            self.close_panels();
            self.finder.is_open = true;
        }
        self.finder.search_at = None;
        self.find(if forward { 1 } else { -1 });
    }

    pub(super) fn close_find(&mut self) {
        self.forget_find();
        self.focus_page();
    }

    /// Closes the bar, and lets the page forget its text. The match stays selected, so that the user
    /// can copy it, and finds the place again.
    pub(super) fn forget_find(&mut self) {
        self.finder.is_open = false;
        self.finder.search_at = None;
        self.finder.next_step = None;
        self.finder.found = None;
        self.finder.asked = None;
        if let Some(page) = self.finder.page.take()
            && let Some(tab) = self.tabs.with_page(page)
            && let Some(page) = &tab.page
        {
            page.evaluate_javascript(format!("{NAME}?.close()"), |_| {});
        }
    }

    /// Looks for the text in the field, if the user has stopped typing.
    pub(super) fn find_if_due(&mut self, now: Instant) {
        if self.finder.search_at.take_if(|time| *time <= now).is_some() {
            self.find(0);
        }
    }

    /// The script went away with the page that it was in.
    pub(super) fn find_again(&mut self, page: &WebView) {
        if page == self.page() {
            self.finder.asked = None;
            self.finder.page_changed();
        }
    }

    fn find(&mut self, step: i32) {
        if self.finder.asked.is_some() {
            self.finder.next_step = Some(step);
            return;
        }
        let page = self.page().clone();
        self.finder.asked = Some(page.id());
        self.finder.page = Some(page.id());
        let query = quoted(self.finder.query.trim());
        let script = format!("{SCRIPT}\n{NAME}.find({query}, {step})");
        let events = self.events.clone();
        page.clone().evaluate_javascript(script, move |result| {
            events.push(page, PageEvent::Found(result.ok()));
        });
    }

    pub(super) fn found(&mut self, page: &WebView, answer: Option<JSValue>) {
        if self.finder.asked != Some(page.id()) {
            return;
        }
        self.finder.asked = None;
        self.finder.found = Some(answer.as_ref().and_then(read).unwrap_or(Found {
            current: 0,
            total: 0,
            more: false,
        }));
        if let Some(step) = self.finder.next_step.take() {
            self.find(step);
        }
    }
}

/// Reads what the script says. The page can change the script, so this could be anything.
fn read(answer: &JSValue) -> Option<Found> {
    let JSValue::Array(parts) = answer else {
        return None;
    };
    let [
        JSValue::Number(current),
        JSValue::Number(total),
        JSValue::Boolean(more),
    ] = parts.as_slice()
    else {
        return None;
    };
    let total = total.clamp(0.0, MOST) as u32;
    Some(Found {
        current: (current.max(0.0) as u32).min(total),
        total,
        more: *more,
    })
}

fn text(found: Found) -> String {
    let more = if found.more { "+" } else { "" };
    match found.total {
        0 => "Not found".to_owned(),
        total => format!("{} of {total}{more}", found.current),
    }
}

/// Writes text as a string for a script.
pub(super) fn quoted(text: &str) -> String {
    let mut quoted = String::from("\"");
    for letter in text.chars() {
        if letter.is_ascii_alphanumeric() || letter == ' ' {
            quoted.push(letter);
        } else {
            quoted += &format!("\\u{{{:x}}}", u32::from(letter));
        }
    }
    quoted.push('"');
    quoted
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_query_cannot_leave_its_string() {
        assert_eq!(quoted("two words 1"), "\"two words 1\"");
        assert_eq!(quoted("\"+x"), "\"\\u{22}\\u{2b}x\"");
        assert_eq!(quoted("\\é\n"), "\"\\u{5c}\\u{e9}\\u{a}\"");
        assert_eq!(quoted("\u{2028}"), "\"\\u{2028}\"");
    }

    #[test]
    fn answers_of_pages_are_checked() {
        let number = JSValue::Number;
        let answer = |current, total, more| {
            let parts = vec![number(current), number(total), JSValue::Boolean(more)];
            read(&JSValue::Array(parts)).map(text)
        };
        assert_eq!(answer(3.0, 17.0, false).unwrap(), "3 of 17");
        assert_eq!(answer(0.0, 0.0, false).unwrap(), "Not found");
        assert_eq!(answer(1.0, 9999.0, true).unwrap(), "1 of 9999+");
        assert_eq!(answer(f64::NAN, f64::INFINITY, true).unwrap(), "0 of 9999+");
        assert_eq!(answer(9.0, -4.0, false).unwrap(), "Not found");
        assert_eq!(read(&JSValue::Null), None);
        assert_eq!(read(&JSValue::Array(vec![number(1.0)])), None);
    }
}
