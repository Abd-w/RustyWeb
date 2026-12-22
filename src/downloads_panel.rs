//! The list of downloads next to the page, and the question about pages that start many.

use egui::{
    Align, Context, Id, Layout, Pos2, Rect, RichText, ScrollArea, Sense, TextStyle, TextWrapMode,
    Ui, Vec2, WidgetText,
};

use crate::command::Command;
use crate::downloads::{Download, Downloads, Question, State};
use crate::icons::{self, Icon};
use crate::panels::{answers, dialog, side_panel};
use crate::tab_strip::one_line;
use crate::theme;

const ROW: f32 = 58.0;

/// Shows the panel along the right side of `page`.
pub fn show(ctx: &Context, page: Rect, downloads: &Downloads, commands: &mut Vec<Command>) {
    let close = Command::CloseDownloads;
    side_panel(ctx, "downloads", page, close, commands, |ui, commands| {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Downloads").size(18.0));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if icons::button(ui, Icon::Close, 28.0, true, "Close (Ctrl+J)").clicked() {
                    commands.push(Command::CloseDownloads);
                }
                if downloads.visible().any(|item| !item.is_active())
                    && ui
                        .button("Clear list")
                        .on_hover_text("The files stay where they are")
                        .clicked()
                {
                    commands.push(Command::ClearDownloads);
                }
            });
        });
        ui.add_space(6.0);

        let items: Vec<&Download> = downloads.visible().collect();
        if items.is_empty() {
            ui.add_space(24.0);
            ui.vertical_centered(|ui| {
                ui.weak("Files you download appear here.");
            });
            return;
        }
        ui.spacing_mut().item_spacing.y = 0.0;
        ScrollArea::vertical()
            .auto_shrink(false)
            .show_rows(ui, ROW, items.len(), |ui, range| {
                for item in &items[range] {
                    show_item(ui, item, commands);
                }
            });
    });
}

fn show_item(ui: &mut Ui, item: &Download, commands: &mut Vec<Command>) {
    let palette = theme::palette(ui.ctx());
    let size = Vec2::new(ui.available_width(), ROW);
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());

    // The buttons come first, since the text gets what is left.
    let buttons = Rect::from_min_max(rect.min + Vec2::new(rect.width() / 2.0, 0.0), rect.max);
    let builder = egui::UiBuilder::new()
        .id_salt(("download", item.id))
        .max_rect(buttons.shrink2(Vec2::new(4.0, 0.0)))
        .layout(Layout::right_to_left(Align::Center));
    let mut side = ui.new_child(builder);
    side.spacing_mut().item_spacing.x = 4.0;
    let mut button = |icon, tooltip, command| {
        if icons::button(&mut side, icon, 28.0, true, tooltip).clicked() {
            commands.push(command);
        }
    };
    match &item.state {
        State::Connecting | State::Running => {
            button(Icon::Close, "Cancel", Command::CancelDownload(item.id));
        }
        State::Done { .. } => {
            button(Icon::Folder, "Open folder", Command::ShowDownload(item.id));
            if side.button("Open").clicked() {
                commands.push(Command::OpenDownload(item.id));
            }
        }
        State::Failed(_) | State::Cancelled => {
            if side.button("Retry").clicked() {
                commands.push(Command::RetryDownload(item.id));
            }
        }
    }
    let width = side.min_rect().left() - rect.left() - 16.0;

    let line = |text: String, size: f32| {
        WidgetText::from(RichText::new(text).size(size)).into_galley(
            ui,
            Some(TextWrapMode::Truncate),
            width,
            TextStyle::Body,
        )
    };
    let left = rect.left() + 8.0;
    let running = item.is_active();
    let top = rect.top() + if running { 6.0 } else { 11.0 };
    let name = line(one_line(&item.name), 13.5);
    ui.painter()
        .galley(Pos2::new(left, top), name, palette.text);
    let status = line(status(item), 11.5);
    ui.painter()
        .galley(Pos2::new(left, top + 19.0), status, palette.weak_text);
    if running {
        let bar = Rect::from_min_size(Pos2::new(left, top + 39.0), Vec2::new(width, 4.0));
        icons::paint_progress(ui, bar, item.progress());
    }
    // The whole name and the whole reason, if they did not fit.
    let text = Rect::from_min_size(rect.left_top(), Vec2::new(width + 8.0, ROW));
    ui.interact(text, Id::new(("download text", item.id)), Sense::hover())
        .on_hover_ui(|ui| {
            ui.label(one_line(&item.name));
            if let State::Failed(reason) = &item.state {
                ui.weak(reason);
            }
            ui.weak(one_line(&shown_address(item)));
        });

    ui.painter().hline(
        rect.x_range(),
        rect.bottom(),
        (1.0_f32, palette.line.gamma_multiply(0.6)),
    );
}

/// Where a file comes from, without the contents of one that a page made itself.
fn shown_address(item: &Download) -> String {
    match item.source.url.scheme() {
        "data" => "Made by the page itself".to_owned(),
        _ => item.source.url.as_str().chars().take(200).collect(),
    }
}

fn status(item: &Download) -> String {
    match &item.state {
        State::Connecting => "Connecting…".to_owned(),
        State::Running => running_text(item.received(), item.total, item.speed()),
        State::Done { size } => size_text(*size),
        State::Failed(reason) => format!("Failed: {reason}"),
        State::Cancelled => "Cancelled".to_owned(),
    }
}

fn running_text(received: u64, total: Option<u64>, speed: f64) -> String {
    let mut text = size_text(received);
    if let Some(total) = total {
        text += &format!(" of {}", size_text(total));
    }
    if speed >= 1.0 {
        text += &format!(" · {}/s", size_text(speed as u64));
        if let Some(left) = total.and_then(|total| total.checked_sub(received)) {
            text += &format!(" · {}", time_text(left as f64 / speed));
        }
    }
    text
}

/// A size as Windows writes it, with three digits.
fn size_text(bytes: u64) -> String {
    if bytes < 1000 {
        return format!("{bytes} bytes");
    }
    let mut size = bytes as f64;
    let mut unit = "";
    for next in ["KB", "MB", "GB", "TB"] {
        size /= 1024.0;
        unit = next;
        if size < 999.5 {
            break;
        }
    }
    let digits = match size {
        ..9.995 => 2,
        ..99.95 => 1,
        _ => 0,
    };
    format!("{size:.digits$} {unit}")
}

fn time_text(seconds: f64) -> String {
    match seconds {
        ..60.0 => format!("{:.0} s left", seconds.ceil()),
        ..3600.0 => format!("{:.0} min left", (seconds / 60.0).ceil()),
        ..86400.0 => format!("{:.0} h left", (seconds / 3600.0).ceil()),
        _ => "more than a day left".to_owned(),
    }
}

/// Asks if a page may start several downloads.
pub fn show_question(ctx: &Context, question: &Question, commands: &mut Vec<Command>) {
    let modal = dialog(ctx, "downloads question", |ui| {
        ui.label(RichText::new("Allow more downloads?").size(17.0));
        ui.add_space(6.0);
        let site = one_line(&question.site);
        ui.label(match question.waiting.as_slice() {
            [(source, _)] => {
                let name = crate::file_names::choose(source.name.as_deref(), &[&source.url], "");
                format!("{site} wants to download another file: {name}")
            }
            waiting => format!("{site} wants to download {} more files.", waiting.len()),
        });
        ui.add_space(8.0);
        answers(ui, "Allow", "Block", true, |_| {}).1
    });
    let (allow, block) = modal.inner;
    if allow || block || modal.should_close() {
        commands.push(Command::AnswerDownloads(allow));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_have_three_digits() {
        for (bytes, text) in [
            (0, "0 bytes"),
            (999, "999 bytes"),
            (1000, "0.98 KB"),
            (1024, "1.00 KB"),
            (10_240, "10.0 KB"),
            (1_048_000, "1.00 MB"),
            (157_286_400, "150 MB"),
            (5_368_709_120, "5.00 GB"),
        ] {
            assert_eq!(size_text(bytes), text);
        }
    }

    #[test]
    fn the_status_says_what_is_known() {
        let mb = 1024 * 1024;
        assert_eq!(running_text(mb, None, 0.0), "1.00 MB");
        assert_eq!(running_text(mb, None, mb as f64), "1.00 MB · 1.00 MB/s");
        assert_eq!(
            running_text(mb, Some(4 * mb), mb as f64),
            "1.00 MB of 4.00 MB · 1.00 MB/s · 3 s left"
        );
        assert_eq!(time_text(61.0), "2 min left");
        assert_eq!(time_text(7000.0), "2 h left");
    }
}
