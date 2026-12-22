//! The row of tabs at the top of the window.

use egui::containers::scroll_area::{ScrollBarVisibility, ScrollSource};
use egui::{
    CornerRadius, Frame, Id, Margin, Panel, Rect, Response, RichText, ScrollArea, Sense,
    TextWrapMode, Ui, Vec2, WidgetText,
};

use crate::command::Command;
use crate::icons::{self, Icon};
use crate::tabs::{Tab, Tabs};
use crate::theme;

const TAB_HEIGHT: f32 = 32.0;
const MAX_WIDTH: f32 = 220.0;
/// Below this width, the row scrolls instead of shrinking further.
const MIN_WIDTH: f32 = 42.0;
/// Below this width, there is no room for a title next to the icon and the close button.
const MIN_WIDTH_WITH_TITLE: f32 = 76.0;
const NEW_TAB_BUTTON: f32 = 28.0;

/// `reveal` scrolls the row so that the active tab is in view.
pub fn show(ui: &mut Ui, tabs: &Tabs, reveal: bool, commands: &mut Vec<Command>) {
    let palette = theme::palette(ui.ctx());
    let frame = Frame::new().fill(palette.strip).inner_margin(Margin {
        left: 6,
        right: 6,
        top: 5,
        bottom: 0,
    });
    Panel::top("tabs")
        .frame(frame)
        .show_separator_line(false)
        .show_inside(ui, |ui| {
            ui.spacing_mut().item_spacing = Vec2::ZERO;
            ui.horizontal(|ui| {
                let space = ui.available_width() - NEW_TAB_BUTTON - 6.0;
                let width = tab_width(space, tabs.len());
                ScrollArea::horizontal()
                    .max_width(space)
                    .scroll_bar_visibility(ScrollBarVisibility::AlwaysHidden)
                    .scroll_source(ScrollSource {
                        drag: false,
                        ..ScrollSource::ALL
                    })
                    .show(ui, |ui| show_row(ui, tabs, width, reveal, commands));
                ui.add_space(4.0);
                if icons::button(ui, Icon::Plus, NEW_TAB_BUTTON, true, "New tab (Ctrl+T)").clicked()
                {
                    commands.push(Command::NewTab);
                }
            });
        });
}

fn tab_width(space: f32, tabs: usize) -> f32 {
    (space / tabs as f32).clamp(MIN_WIDTH, MAX_WIDTH).floor()
}

fn show_row(ui: &mut Ui, tabs: &Tabs, width: f32, reveal: bool, commands: &mut Vec<Command>) {
    let size = Vec2::new(width * tabs.len() as f32, TAB_HEIGHT);
    let (row, _) = ui.allocate_exact_size(size, Sense::hover());
    let mut hovered_place = None;

    for (place, tab) in tabs.iter().enumerate() {
        let left = row.left() + width * place as f32;
        let rect = Rect::from_min_size(egui::pos2(left, row.top()), Vec2::new(width, TAB_HEIGHT));
        let active = place == tabs.active_place();
        if active && reveal {
            ui.scroll_to_rect(rect, None);
        }
        if !ui.is_rect_visible(rect) {
            continue;
        }
        let response = show_tab(ui, tab, rect, active, commands);
        if response.contains_pointer() {
            hovered_place = Some(place);
        }
        if response.dragged_by(egui::PointerButton::Primary)
            && let Some(pointer) = response.interact_pointer_pos()
        {
            let target = ((pointer.x - row.left()) / width).max(0.0) as usize;
            let target = target.min(tabs.len() - 1);
            if target != place {
                commands.push(Command::MoveTab(tab.id, target));
            }
        }
    }

    // Thin lines between tabs that have no background of their own.
    let plain = |place: usize| place != tabs.active_place() && Some(place) != hovered_place;
    for place in 1..tabs.len() {
        if plain(place - 1) && plain(place) {
            ui.painter().vline(
                row.left() + width * place as f32,
                egui::Rangef::new(row.top() + 9.0, row.bottom() - 9.0),
                ui.visuals().window_stroke,
            );
        }
    }
}

fn tab_id(tab: &Tab) -> Id {
    Id::new(("tab", tab.id))
}

fn show_tab(
    ui: &mut Ui,
    tab: &Tab,
    rect: Rect,
    active: bool,
    commands: &mut Vec<Command>,
) -> Response {
    let palette = theme::palette(ui.ctx());
    let response = ui.interact(rect, tab_id(tab), Sense::click_and_drag());
    let hovered = response.contains_pointer();

    if active {
        ui.painter().rect_filled(
            rect,
            CornerRadius {
                nw: 8,
                ne: 8,
                sw: 0,
                se: 0,
            },
            palette.toolbar,
        );
    } else if hovered {
        ui.painter().rect_filled(
            rect.shrink2(Vec2::new(1.0, 0.0))
                .with_max_y(rect.bottom() - 3.0),
            7.0,
            palette.toolbar.gamma_multiply(0.55),
        );
    }

    let with_title = rect.width() >= MIN_WIDTH_WITH_TITLE;
    let with_close = if with_title {
        active || hovered || rect.width() > 110.0
    } else {
        active
    };
    let icon = if with_title {
        Rect::from_center_size(
            egui::pos2(rect.left() + 19.0, rect.center().y),
            Vec2::splat(16.0),
        )
    } else {
        Rect::from_center_size(rect.center(), Vec2::splat(16.0))
    };
    if with_title || !with_close {
        if tab.is_busy() {
            icons::paint_spinner(ui, icon, palette.accent);
        } else if let Some(favicon) = &tab.favicon {
            egui::Image::new(favicon).paint_at(ui, icon);
        } else {
            icons::paint(
                ui.painter(),
                Icon::Page,
                icon.shrink(1.0),
                palette.weak_text,
            );
        }
    }

    let close = Rect::from_center_size(
        if with_title {
            egui::pos2(rect.right() - 17.0, rect.center().y)
        } else {
            rect.center()
        },
        Vec2::splat(22.0),
    );
    if with_title {
        let text_left = icon.right() + 8.0;
        let text_right = if with_close {
            close.left() - 2.0
        } else {
            rect.right() - 8.0
        };
        let text = WidgetText::from(RichText::new(one_line(tab.name())).size(13.0)).into_galley(
            ui,
            Some(TextWrapMode::Truncate),
            text_right - text_left,
            egui::TextStyle::Body,
        );
        let color = if active || hovered {
            palette.text
        } else {
            palette.weak_text
        };
        let position = egui::pos2(text_left, rect.center().y - text.size().y / 2.0);
        ui.painter()
            .galley_with_override_text_color(position, text, color);
    }

    // The close button comes after the tab, so it gets the clicks where they overlap.
    let mut on_close = false;
    if with_close {
        let button = ui.interact(close, tab_id(tab).with("close"), Sense::click());
        on_close = button.contains_pointer();
        icons::paint_button(ui, Icon::Close, close, &button, true);
        if button.clicked() {
            commands.push(Command::CloseTab(tab.id));
        }
    }

    // A tab opens as soon as the button goes down, like in other browsers.
    if hovered && !on_close && !active && ui.input(|input| input.pointer.primary_pressed()) {
        commands.push(Command::SelectTab(tab.id));
    }
    if response.middle_clicked() {
        commands.push(Command::CloseTab(tab.id));
    }
    if response.dragged() {
        return response;
    }
    response.on_hover_ui(|ui| {
        ui.set_max_width(320.0);
        ui.label(one_line(tab.name()));
        if let Some(host) = tab.address().and_then(|url| url.host_str()) {
            ui.weak(host);
        }
    })
}

/// Titles can contain line breaks and are sometimes extremely long.
pub fn one_line(text: &str) -> String {
    text.chars()
        .take(200)
        .map(|character| {
            if character.is_control() {
                ' '
            } else {
                character
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tabs_shrink_and_then_scroll() {
        assert_eq!(tab_width(1000.0, 2), MAX_WIDTH);
        assert_eq!(tab_width(1000.0, 10), 100.0);
        assert_eq!(tab_width(400.0, 20), MIN_WIDTH);
    }

    #[test]
    fn titles_become_one_line() {
        assert_eq!(one_line("a\nb\tc"), "a b c");
        assert_eq!(one_line(&"é".repeat(500)).chars().count(), 200);
    }
}
