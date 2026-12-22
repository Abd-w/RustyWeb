//! The row of bookmarks under the toolbar.

use egui::{Button, Frame, Margin, Panel, Popup, Response, RichText, TextWrapMode, Ui, WidgetText};
use url::Url;

use crate::command::Command;
use crate::icons::{self, Icon};
use crate::store::Bookmark;
use crate::tab_strip::one_line;
use crate::theme;
use crate::toolbar::display_url;

const MAX_WIDTH: f32 = 160.0;
const HEIGHT: f32 = 26.0;
const MORE_BUTTON: f32 = 28.0;

pub fn show(ui: &mut Ui, bookmarks: &[Bookmark], commands: &mut Vec<Command>) {
    let frame = Frame::new()
        .fill(theme::palette(ui.ctx()).toolbar)
        .inner_margin(Margin {
            left: 6,
            right: 6,
            top: 0,
            bottom: 5,
        });
    Panel::top("bookmarks")
        .frame(frame)
        .show_separator_line(false)
        .show_inside(ui, |ui| {
            ui.spacing_mut().item_spacing.x = 2.0;
            ui.spacing_mut().button_padding.x = 8.0;
            ui.horizontal(|ui| {
                if bookmarks.is_empty() {
                    ui.add_space(8.0);
                    ui.weak("Bookmark a page with the star in the address field");
                    return;
                }
                let widths: Vec<f32> = bookmarks
                    .iter()
                    .map(|bookmark| width(ui, bookmark))
                    .collect();
                let shown = how_many_fit(&widths, 2.0, ui.available_width(), MORE_BUTTON);
                for (bookmark, width) in bookmarks.iter().zip(&widths).take(shown) {
                    let button = Button::new(label(bookmark))
                        .frame_when_inactive(false)
                        .truncate();
                    let response = ui.add_sized([*width, HEIGHT], button);
                    react(&response, bookmark, commands);
                    show_menu(&response, bookmark, commands);
                    describe(response, bookmark);
                }
                if shown < bookmarks.len() {
                    let more = icons::button(ui, Icon::More, MORE_BUTTON, true, "More bookmarks");
                    Popup::menu(&more).show(|ui| {
                        theme::roomy_menu(ui, 280.0);
                        egui::ScrollArea::vertical()
                            .max_height(420.0)
                            .show(ui, |ui| {
                                for bookmark in &bookmarks[shown..] {
                                    let response = ui.add(Button::new(label(bookmark)).truncate());
                                    // Only one menu can be open, so this one opens the dialog.
                                    if response.secondary_clicked() {
                                        commands.push(Command::EditBookmark(bookmark.id));
                                    }
                                    react(&response, bookmark, commands);
                                    describe(response, bookmark);
                                }
                            });
                    });
                }
            });
        });
}

fn label(bookmark: &Bookmark) -> String {
    if bookmark.title.trim().is_empty() {
        display_url(&bookmark.url)
    } else {
        one_line(&bookmark.title)
    }
}

fn width(ui: &Ui, bookmark: &Bookmark) -> f32 {
    let text = WidgetText::from(RichText::new(label(bookmark))).into_galley(
        ui,
        Some(TextWrapMode::Extend),
        f32::INFINITY,
        egui::TextStyle::Button,
    );
    (text.size().x + 2.0 * ui.spacing().button_padding.x + 1.0)
        .ceil()
        .min(MAX_WIDTH)
}

/// Counts the items that fit in a row. If not all do, this leaves room for a button for the rest.
fn how_many_fit(widths: &[f32], gap: f32, space: f32, more_button: f32) -> usize {
    let total: f32 = widths.iter().map(|width| width + gap).sum();
    if total - gap <= space {
        return widths.len();
    }
    let mut left = space - more_button;
    widths
        .iter()
        .take_while(|width| {
            left -= *width + gap;
            left >= 0.0
        })
        .count()
}

fn react(response: &Response, bookmark: &Bookmark, commands: &mut Vec<Command>) {
    let url = || Url::parse(&bookmark.url).ok();
    let new_tab = response.ctx.input(|input| input.modifiers.command);
    if response.middle_clicked() || (response.clicked() && new_tab) {
        commands.extend(url().map(|url| Command::Open {
            url,
            background: true,
        }));
    } else if response.clicked() {
        commands.extend(url().map(Command::Go));
    }
}

fn show_menu(response: &Response, bookmark: &Bookmark, commands: &mut Vec<Command>) {
    response.context_menu(|ui| {
        theme::roomy_menu(ui, 170.0);
        if ui.button("Open in new tab").clicked() {
            let url = Url::parse(&bookmark.url).ok();
            commands.extend(url.map(|url| Command::Open {
                url,
                background: true,
            }));
        }
        ui.separator();
        if ui.button("Edit…").clicked() {
            commands.push(Command::EditBookmark(bookmark.id));
        }
        if ui.button("Delete").clicked() {
            commands.push(Command::RemoveBookmark(bookmark.id));
        }
    });
}

fn describe(response: Response, bookmark: &Bookmark) {
    response.on_hover_ui(|ui| {
        ui.set_max_width(320.0);
        ui.label(label(bookmark));
        ui.weak(display_url(&bookmark.url));
    });
}

#[cfg(test)]
mod tests {
    use super::how_many_fit;

    #[test]
    fn bookmarks_that_do_not_fit_go_into_the_menu() {
        let widths = [50.0, 50.0, 50.0];
        assert_eq!(how_many_fit(&widths, 2.0, 154.0, 20.0), 3);
        assert_eq!(how_many_fit(&widths, 2.0, 153.0, 20.0), 2);
        assert_eq!(how_many_fit(&widths, 2.0, 60.0, 20.0), 0);
        assert_eq!(how_many_fit(&[], 2.0, 60.0, 20.0), 0);
    }
}
