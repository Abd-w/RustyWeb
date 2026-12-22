//! Boxes that a page asks the browser to show: script dialogs, `<select>` lists, colour pickers and
//! context menus.

use egui::color_picker::{Alpha, color_picker_color32};
use egui::{Align2, Area, Color32, Context, Frame, Id, Key, Order, Pos2, ScrollArea, Sides, Ui};
use servo::{
    AllowOrDenyRequest, ColorPicker, ContextMenu, ContextMenuAction, ContextMenuElementInformation,
    ContextMenuItem, DeviceIntRect, EmbedderControl, EmbedderControlId, RgbColor, SelectElement,
    SelectElementOption, SelectElementOptionOrOptgroup, SimpleDialog, WebViewId,
};

use url::Url;

use crate::command::Command;
use crate::panels::dialog;

const MAX_LIST_HEIGHT: f32 = 320.0;

pub struct Popup {
    pub page: WebViewId,
    /// `None` for a box that the page cannot take back.
    id: Option<EmbedderControlId>,
    kind: Kind,
    /// Whether the box was on screen before.
    shown: bool,
}

enum Kind {
    Dialog(SimpleDialog),
    Select(SelectElement),
    Color(ColorPicker, Color32),
    Menu(ContextMenu),
    /// The page wants to warn that leaving it loses something.
    Leave(AllowOrDenyRequest),
}

enum Answer {
    Accept,
    Dismiss,
    Choose(usize),
    Menu(ContextMenuAction),
    /// Save what the menu is about.
    Save(Url),
}

impl Popup {
    /// Returns `None` for controls this browser has no interface for. Dropping those tells Servo
    /// that the user made no choice.
    pub fn new(page: WebViewId, control: EmbedderControl) -> Option<Self> {
        let id = control.id();
        let kind = match control {
            EmbedderControl::SimpleDialog(dialog) => Kind::Dialog(dialog),
            EmbedderControl::SelectElement(select) => Kind::Select(select),
            EmbedderControl::ColorPicker(picker) => {
                let color = picker.current_color().map_or(Color32::BLACK, |color| {
                    Color32::from_rgb(color.red, color.green, color.blue)
                });
                Kind::Color(picker, color)
            }
            EmbedderControl::ContextMenu(menu) => Kind::Menu(menu),
            _ => return None,
        };
        Some(Self {
            page,
            id: Some(id),
            kind,
            shown: false,
        })
    }

    pub fn leave(page: WebViewId, request: AllowOrDenyRequest) -> Self {
        Self {
            page,
            id: None,
            kind: Kind::Leave(request),
            shown: false,
        }
    }

    pub fn has_id(&self, id: EmbedderControlId) -> bool {
        self.id == Some(id)
    }

    pub fn is_select(&self) -> bool {
        matches!(self.kind, Kind::Select(_))
    }

    pub fn is_menu(&self) -> bool {
        matches!(self.kind, Kind::Menu(_))
    }

    /// Draws the popup and gives the user's answer to the page. Returns `None` once it is closed.
    pub fn show(
        mut self,
        ctx: &Context,
        page_origin: Pos2,
        commands: &mut Vec<Command>,
    ) -> Option<Self> {
        let answer = match &mut self.kind {
            Kind::Dialog(question) => show_dialog(ctx, question),
            Kind::Select(select) => show_select(ctx, page_origin, select, !self.shown),
            Kind::Color(picker, color) => show_color(ctx, page_origin, picker.position(), color),
            Kind::Menu(menu) => show_menu(ctx, page_origin, menu),
            Kind::Leave(_) => show_leave(ctx),
        };
        self.shown = true;
        let Some(answer) = answer else {
            return Some(self);
        };

        match (self.kind, answer) {
            (Kind::Dialog(dialog), Answer::Accept) => dialog.confirm(),
            (Kind::Dialog(dialog), _) => dialog.dismiss(),
            (Kind::Select(mut select), Answer::Choose(option)) => {
                let mut selected = select.selected_options();
                if !select.allow_select_multiple() {
                    selected = vec![option];
                } else if let Some(index) = selected.iter().position(|id| *id == option) {
                    selected.remove(index);
                } else {
                    selected.push(option);
                }
                select.select(selected);
                if select.allow_select_multiple() {
                    return Some(Self {
                        kind: Kind::Select(select),
                        ..self
                    });
                }
                select.submit();
            }
            (Kind::Select(select), _) => select.submit(),
            (Kind::Color(mut picker, color), Answer::Accept) => {
                picker.select(Some(RgbColor {
                    red: color.r(),
                    green: color.g(),
                    blue: color.b(),
                }));
                picker.submit();
            }
            (Kind::Color(picker, _), _) => picker.submit(),
            (Kind::Menu(menu), Answer::Menu(action)) => menu.select(action),
            (Kind::Menu(menu), Answer::Save(url)) => {
                menu.dismiss();
                commands.push(Command::SaveAs(url));
            }
            (Kind::Menu(menu), _) => menu.dismiss(),
            (Kind::Leave(request), Answer::Accept) => request.allow(),
            (Kind::Leave(request), _) => request.deny(),
        }
        None
    }
}

fn show_dialog(ctx: &Context, question: &mut SimpleDialog) -> Option<Answer> {
    let mut answer = None;
    dialog(ctx, "page dialog", |ui| {
        ui.strong("This page says");
        ui.add_space(4.0);
        ScrollArea::vertical()
            .max_height(MAX_LIST_HEIGHT)
            .show(ui, |ui| {
                ui.label(match question {
                    SimpleDialog::Alert(alert) => alert.message(),
                    SimpleDialog::Confirm(confirm) => confirm.message(),
                    SimpleDialog::Prompt(prompt) => prompt.message(),
                });
            });
        if let SimpleDialog::Prompt(prompt) = question {
            let mut value = prompt.current_value().to_owned();
            let field = ui.add(
                egui::TextEdit::singleline(&mut value)
                    .margin(egui::Margin::symmetric(10, 7))
                    .desired_width(f32::INFINITY),
            );
            if field.changed() {
                prompt.set_current_value(&value);
            }
            if ui.memory(|memory| memory.focused().is_none()) {
                field.request_focus();
            }
        }
        ui.add_space(8.0);
        Sides::new().show(
            ui,
            |_| {},
            |ui| {
                if ui.button("OK").clicked() || ui.input(|input| input.key_pressed(Key::Enter)) {
                    answer = Some(Answer::Accept);
                }
                if !matches!(question, SimpleDialog::Alert(_)) && ui.button("Cancel").clicked() {
                    answer = Some(Answer::Dismiss);
                }
            },
        );
    });
    if ctx.input(|input| input.key_pressed(Key::Escape)) {
        answer = Some(Answer::Dismiss);
    }
    answer
}

fn show_leave(ctx: &Context) -> Option<Answer> {
    let mut answer = None;
    dialog(ctx, "page dialog", |ui| {
        ui.strong("Leave this page?");
        ui.add_space(4.0);
        ui.label("Changes you made may not be saved.");
        ui.add_space(8.0);
        Sides::new().show(
            ui,
            |_| {},
            |ui| {
                if ui.button("Leave").clicked() {
                    answer = Some(Answer::Accept);
                }
                if ui.button("Stay").clicked() {
                    answer = Some(Answer::Dismiss);
                }
            },
        );
    });
    let escape = ctx.input(|input| input.key_pressed(Key::Escape));
    answer.or(escape.then_some(Answer::Dismiss))
}

fn show_color(
    ctx: &Context,
    page_origin: Pos2,
    anchor: DeviceIntRect,
    color: &mut Color32,
) -> Option<Answer> {
    show_list(ctx, page_origin, anchor, f32::INFINITY, |ui| {
        ui.spacing_mut().slider_width = 220.0;
        color_picker_color32(ui, color, Alpha::Opaque);
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            let ok = ui.button("OK").clicked().then_some(Answer::Accept);
            let cancel = ui.button("Cancel").clicked().then_some(Answer::Dismiss);
            ok.or(cancel)
        })
        .inner
    })
}

/// `opening` moves the keyboard to the selected option, so the arrow keys start there.
fn show_select(
    ctx: &Context,
    page_origin: Pos2,
    select: &SelectElement,
    opening: bool,
) -> Option<Answer> {
    let selected = select.selected_options();
    let option = |ui: &mut Ui, option: &SelectElementOption| {
        ui.add_enabled_ui(!option.is_disabled, |ui| {
            let response = ui.selectable_label(selected.contains(&option.id), &option.label);
            if opening && selected.first() == Some(&option.id) {
                response.request_focus();
                response.scroll_to_me(Some(egui::Align::Center));
            }
            response.clicked()
        })
        .inner
        .then_some(Answer::Choose(option.id))
    };

    show_list(ctx, page_origin, select.position(), MAX_LIST_HEIGHT, |ui| {
        let mut answer = None;
        for entry in select.options() {
            match entry {
                SelectElementOptionOrOptgroup::Option(entry) => {
                    answer = answer.or(option(ui, entry))
                }
                SelectElementOptionOrOptgroup::Optgroup { label, options } => {
                    let margin = egui::Margin::symmetric(ui.spacing().button_padding.x as i8, 4);
                    Frame::new()
                        .inner_margin(margin)
                        .show(ui, |ui| ui.weak(label));
                    for entry in options {
                        answer = answer.or(option(ui, entry));
                    }
                }
            }
        }
        answer
    })
}

fn show_menu(ctx: &Context, page_origin: Pos2, menu: &ContextMenu) -> Option<Answer> {
    show_list(ctx, page_origin, menu.position(), f32::INFINITY, |ui| {
        ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
        let mut answer = None;
        for item in menu.items() {
            match item {
                ContextMenuItem::Item {
                    action, enabled, ..
                } => {
                    let button = egui::Button::selectable(false, action_name(*action));
                    if ui.add_enabled(*enabled, button).clicked() {
                        answer = Some(Answer::Menu(*action));
                    }
                    if let Some((name, url)) = save_item(*action, menu.element_info())
                        && ui.add(egui::Button::selectable(false, name)).clicked()
                    {
                        answer = Some(Answer::Save(url.clone()));
                    }
                }
                ContextMenuItem::Separator => {
                    ui.separator();
                }
            }
        }
        answer
    })
}

/// Servo's menu cannot save anything. These items follow those that copy the same address.
fn save_item(
    action: ContextMenuAction,
    element: &ContextMenuElementInformation,
) -> Option<(&'static str, &Url)> {
    let (name, url) = match action {
        ContextMenuAction::CopyLink => ("Save link as…", &element.link_url),
        ContextMenuAction::CopyImageLink => ("Save image as…", &element.image_url),
        _ => return None,
    };
    let url = url.as_ref()?;
    matches!(url.scheme(), "http" | "https" | "data" | "blob").then_some((name, url))
}

/// Servo has its own names for these, but they are not like those in the rest of this browser.
fn action_name(action: ContextMenuAction) -> &'static str {
    match action {
        ContextMenuAction::GoBack => "Back",
        ContextMenuAction::GoForward => "Forward",
        ContextMenuAction::Reload => "Reload",
        ContextMenuAction::CopyLink => "Copy link address",
        ContextMenuAction::OpenLinkInNewWebView => "Open link in new tab",
        ContextMenuAction::CopyImageLink => "Copy image address",
        ContextMenuAction::OpenImageInNewView => "Open image in new tab",
        ContextMenuAction::Cut => "Cut",
        ContextMenuAction::Copy => "Copy",
        ContextMenuAction::Paste => "Paste",
        ContextMenuAction::SelectAll => "Select all",
    }
}

/// Shows a list just below `anchor`, which is in device pixels relative to the page.
fn show_list(
    ctx: &Context,
    page_origin: Pos2,
    anchor: DeviceIntRect,
    max_height: f32,
    contents: impl FnOnce(&mut Ui) -> Option<Answer>,
) -> Option<Answer> {
    let scale = ctx.pixels_per_point();
    let below_anchor = egui::vec2(anchor.min.x as f32, anchor.max.y as f32) / scale;
    // Each place has its own name, since egui would otherwise start with the size of the last list,
    // and one near the edge of the window would stick out.
    let area = Area::new(Id::new(("page list", anchor.min.x, anchor.min.y)))
        .order(Order::Foreground)
        .pivot(Align2::LEFT_TOP)
        .fixed_pos(page_origin + below_anchor)
        .constrain(true)
        .show(ctx, |ui| {
            Frame::popup(ui.style())
                .show(ui, |ui| {
                    ui.set_min_width((anchor.width() as f32 / scale).max(140.0));
                    ScrollArea::vertical()
                        .max_height(max_height)
                        .show(ui, |ui| {
                            ui.with_layout(
                                egui::Layout::top_down_justified(egui::Align::LEFT),
                                contents,
                            )
                            .inner
                        })
                        .inner
                })
                .inner
        });

    // This looks for a press and not for a click. A page opens a list when the button goes down, so
    // the end of that same click still follows.
    let pressed_elsewhere =
        ctx.input(|input| input.pointer.any_pressed()) && !area.response.contains_pointer();
    let dismissed = pressed_elsewhere || ctx.input(|input| input.key_pressed(Key::Escape));
    area.inner.or(dismissed.then_some(Answer::Dismiss))
}
