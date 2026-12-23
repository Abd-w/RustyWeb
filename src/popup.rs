//! Boxes that a page asks the browser to show: script dialogs, `<select>` lists, colour pickers and
//! context menus.

use std::time::{Duration, Instant};

use egui::color_picker::{Alpha, color_picker_color32};
use egui::{
    Align2, Area, Color32, Context, Event, Frame, Id, Key, Margin, Modifiers, Order, Pos2, Rect,
    ScrollArea, Sense, Sides, Ui,
};
use servo::{
    AllowOrDenyRequest, AuthenticationRequest, ColorPicker, ContextMenu, ContextMenuAction,
    ContextMenuElementInformation, ContextMenuItem, DeviceIntRect, EmbedderControl,
    EmbedderControlId, PermissionFeature, PermissionRequest, RgbColor, SelectElement,
    SelectElementOption, SelectElementOptionOrOptgroup, SimpleDialog, WebViewId,
};

use rustyweb_media::live::questions::Asker;
use url::Url;

use crate::browser::Answers;
use crate::command::Command;
use crate::panels::{UNSEEN, answers, select_all};
use crate::theme;
use crate::vault::Secret;
use crate::vault_panel::forget_edits;

const MAX_LIST_HEIGHT: f32 = 320.0;
/// After this time without typing, the next letter starts a new word.
const TYPING_TIME: Duration = Duration::from_secs(1);

/// How long a click counts as the reason for a new tab. A website can need a while to answer first.
const CLICK_TIME: Duration = Duration::from_secs(5);
/// Clicks on several links can come faster than the page reacts to them.
const MAX_CLICKS: u8 = 3;

/// Lets a page open one tab for each click or key press, and none without.
pub struct TabGate<Page = WebViewId>(Option<Clicks<Page>>);

struct Clicks<Page> {
    page: Page,
    unused: u8,
    last: Instant,
}

impl<Page> Default for TabGate<Page> {
    fn default() -> Self {
        Self(None)
    }
}

impl<Page: Copy + PartialEq> TabGate<Page> {
    pub fn user_acted(&mut self, page: Page, now: Instant) {
        let unused = self.unused(page, now);
        self.0 = Some(Clicks {
            page,
            unused: (unused + 1).min(MAX_CLICKS),
            last: now,
        });
    }

    /// Returns whether the page may open a tab now, and uses up a click.
    pub fn opens(&mut self, page: Page, now: Instant) -> bool {
        let is_allowed = self.unused(page, now) > 0;
        if is_allowed && let Some(clicks) = &mut self.0 {
            clicks.unused -= 1;
        }
        is_allowed
    }

    /// The page went elsewhere, and the new one was not clicked yet.
    pub fn page_changed(&mut self, page: Page) {
        self.0.take_if(|clicks| clicks.page == page);
    }

    /// Whether the user has just acted on this page, without using that up.
    pub fn is_open(&self, page: Page, now: Instant) -> bool {
        self.unused(page, now) > 0
    }

    fn unused(&self, page: Page, now: Instant) -> u8 {
        self.0
            .as_ref()
            .filter(|clicks| clicks.page == page && now < clicks.last + CLICK_TIME)
            .map_or(0, |clicks| clicks.unused)
    }
}

pub struct Popup {
    pub page: WebViewId,
    /// The website, as the user knows it.
    site: String,
    /// `None` for a box that the page cannot take back.
    id: Option<EmbedderControlId>,
    kind: Kind,
    /// Whether the box was on screen before.
    shown: bool,
    /// Since when the user can see it without a break.
    visible_since: Option<Instant>,
}

enum Kind {
    Dialog(SimpleDialog),
    Select(SelectElement, TypeAhead),
    Color(ColorPicker, Color32),
    Menu(ContextMenu),
    /// The page wants to warn that leaving it loses something.
    Leave(AllowOrDenyRequest),
    SignIn(AuthenticationRequest, SignIn),
    /// The page wants to show notifications, or to use the camera or the microphone.
    Permission(PermissionRequest, Asker),
}

/// What the user has typed for a website that asks for a name and a password.
struct SignIn {
    name: Secret,
    password: Secret,
    /// What asks for them.
    url: Url,
    /// Whether the website refused the ones before.
    again: bool,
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
    pub fn new(page: WebViewId, site: String, control: EmbedderControl) -> Option<Self> {
        let id = control.id();
        let kind = match control {
            EmbedderControl::SimpleDialog(dialog) => Kind::Dialog(dialog),
            EmbedderControl::SelectElement(select) => Kind::Select(select, TypeAhead::default()),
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
            id: Some(id),
            ..Self::question(page, site, kind)
        })
    }

    pub fn leave(page: WebViewId, request: AllowOrDenyRequest) -> Self {
        Self::question(page, String::new(), Kind::Leave(request))
    }

    /// `again` is whether the website has just refused a name and a password.
    pub fn sign_in(
        page: WebViewId,
        site: String,
        url: Url,
        request: AuthenticationRequest,
        again: bool,
    ) -> Self {
        let typed = SignIn {
            name: Secret::new(),
            password: Secret::new(),
            url,
            again,
        };
        Self::question(page, site, Kind::SignIn(request, typed))
    }

    pub fn permission(
        page: WebViewId,
        site: String,
        request: PermissionRequest,
        asker: Asker,
    ) -> Self {
        Self::question(page, site, Kind::Permission(request, asker))
    }

    /// Whether the user has left the page that asked.
    pub fn is_over(&self) -> bool {
        matches!(&self.kind, Kind::Permission(_, asker) if asker.visit.is_over())
    }

    /// Whether another website asked than the one at this address.
    pub fn is_from_elsewhere(&self, place: &Url) -> bool {
        matches!(&self.kind, Kind::Permission(_, asker) if !is_same_site(&asker.address, place))
    }

    pub fn set_visible(&mut self, is_visible: bool, now: Instant) {
        self.visible_since = is_visible.then(|| self.visible_since.unwrap_or(now));
    }

    fn question(page: WebViewId, site: String, kind: Kind) -> Self {
        Self {
            page,
            site,
            id: None,
            kind,
            shown: false,
            visible_since: None,
        }
    }

    /// Whether this is about an address that the page is still on its way to.
    pub fn is_sign_in(&self) -> bool {
        matches!(self.kind, Kind::SignIn(..))
    }

    pub fn has_id(&self, id: EmbedderControlId) -> bool {
        self.id == Some(id)
    }

    pub fn is_select(&self) -> bool {
        matches!(self.kind, Kind::Select(..))
    }

    pub fn is_menu(&self) -> bool {
        matches!(self.kind, Kind::Menu(_))
    }

    /// Draws the popup and gives the user's answer to the page. Returns `None` once it is closed.
    /// `free` is the part of the page that the toolbar does not cover. `has_keys` is whether the
    /// keyboard belongs to the page, and not to the toolbar.
    pub fn show(
        mut self,
        ctx: &Context,
        page_origin: Pos2,
        page: Rect,
        has_keys: bool,
        answers: &mut Answers,
        commands: &mut Vec<Command>,
    ) -> Option<Self> {
        let answer = match &mut self.kind {
            Kind::Dialog(question) => {
                show_dialog(ctx, page, &self.site, question, has_keys, !self.shown)
            }
            Kind::Select(select, typed) => {
                show_select(ctx, page_origin, select, typed, !self.shown)
            }
            Kind::Color(picker, color) => show_color(ctx, page_origin, picker.position(), color),
            Kind::Menu(menu) => show_menu(ctx, page_origin, menu),
            Kind::Leave(_) => show_leave(ctx, page, has_keys),
            Kind::SignIn(_, typed) => show_sign_in(ctx, page, &self.site, typed, has_keys),
            Kind::Permission(request, _) => {
                show_permission(ctx, page, &self.site, request.feature(), has_keys)
                    .filter(|_| is_seen(self.visible_since, Instant::now()))
            }
        };
        self.shown = true;
        let Some(answer) = answer else {
            return Some(self);
        };

        match (self.kind, answer) {
            (Kind::Dialog(dialog), Answer::Accept) => dialog.confirm(),
            (Kind::Dialog(dialog), _) => dialog.dismiss(),
            (Kind::Select(mut select, typed), Answer::Choose(option)) => {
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
                        kind: Kind::Select(select, typed),
                        ..self
                    });
                }
                select.submit();
            }
            (Kind::Select(select, _), _) => select.submit(),
            (Kind::Color(mut picker, color), Answer::Accept) => {
                picker.select(Some(RgbColor {
                    red: color.r(),
                    green: color.g(),
                    blue: color.b(),
                }));
                picker.submit();
            }
            (Kind::Color(picker, _), _) => picker.submit(),
            (Kind::Menu(menu), Answer::Menu(action)) => {
                answers.pastes = matches!(action, ContextMenuAction::Paste);
                menu.select(action);
            }
            (Kind::Menu(menu), Answer::Save(url)) => {
                menu.dismiss();
                commands.push(Command::SaveAs(url));
            }
            (Kind::Menu(menu), _) => menu.dismiss(),
            (Kind::Leave(request), answer) => {
                let leave = matches!(answer, Answer::Accept);
                answers.left(self.page, leave);
                if leave {
                    request.allow();
                } else {
                    request.deny();
                }
            }
            (Kind::SignIn(request, typed), Answer::Accept) => {
                authenticate(request, &typed.name, &typed.password);
                answers.signed_in(self.page, typed.url, typed.name, typed.password);
            }
            // Without an answer, the website shows what it has for strangers.
            (Kind::SignIn(..), _) => {}
            (Kind::Permission(request, asker), Answer::Accept) => {
                if is_device(&request) {
                    answers.allowed_device(self.page, asker.visit);
                }
                request.allow();
            }
            (Kind::Permission(request, _), _) => {
                // For a device the answer counts until the page loads again, and Servo knows it.
                // Someone who blocked the camera by mistake could not take part in a call otherwise.
                if !is_device(&request) {
                    answers.blocked(self.site);
                }
                request.deny();
            }
        }
        None
    }
}

/// Shows a box in the middle of the page. The toolbar and the tabs stay free, since a page can show
/// one box after the other, and the user must always be able to close the tab.
fn dialog(ctx: &Context, page: Rect, contents: impl FnOnce(&mut Ui)) {
    Area::new(Id::new("page dialog"))
        .order(Order::Middle)
        .fixed_pos(page.min)
        .constrain(false)
        .show(ctx, |ui| {
            ui.allocate_rect(page, Sense::click());
            ui.painter()
                .rect_filled(page, 0.0, Color32::from_black_alpha(100));
        });
    Area::new(Id::new("page dialog box"))
        .order(Order::Foreground)
        .pivot(Align2::CENTER_CENTER)
        .fixed_pos(page.center())
        .constrain_to(page)
        .show(ctx, |ui| {
            Frame::window(ui.style())
                .inner_margin(Margin::same(18))
                .show(ui, |ui| {
                    ui.set_width((page.width() - 70.0).min(360.0));
                    contents(ui);
                });
        });
}

fn show_dialog(
    ctx: &Context,
    page: Rect,
    site: &str,
    question: &mut SimpleDialog,
    has_keys: bool,
    opening: bool,
) -> Option<Answer> {
    let mut answer = None;
    dialog(ctx, page, |ui| {
        ui.strong(format!("{site} says"));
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
            if opening {
                select_all(ui.ctx(), field.id, &value);
            }
            if has_keys && ui.memory(|memory| memory.focused().is_none()) {
                field.request_focus();
            }
        }
        ui.add_space(8.0);
        Sides::new().show(
            ui,
            |_| {},
            |ui| {
                let enter = has_keys && ui.input(|input| input.key_pressed(Key::Enter));
                if ui.button("OK").clicked() || enter {
                    answer = Some(Answer::Accept);
                }
                if !matches!(question, SimpleDialog::Alert(_)) && ui.button("Cancel").clicked() {
                    answer = Some(Answer::Dismiss);
                }
            },
        );
    });
    if has_keys && ctx.input(|input| input.key_pressed(Key::Escape)) {
        answer = Some(Answer::Dismiss);
    }
    answer
}

fn show_leave(ctx: &Context, page: Rect, has_keys: bool) -> Option<Answer> {
    let mut answer = None;
    dialog(ctx, page, |ui| {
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
    let escape = has_keys && ctx.input(|input| input.key_pressed(Key::Escape));
    answer.or(escape.then_some(Answer::Dismiss))
}

fn show_sign_in(
    ctx: &Context,
    page: Rect,
    site: &str,
    typed: &mut SignIn,
    has_keys: bool,
) -> Option<Answer> {
    let mut answer = None;
    dialog(ctx, page, |ui| {
        ui.strong(format!("Sign in to {site}"));
        ui.add_space(4.0);
        ui.label("This website asks for a name and a password.");
        if typed.again {
            let accent = theme::palette(ui.ctx()).accent;
            ui.colored_label(accent, "These were not right. Try again.");
        }
        if typed.url.scheme() != "https" {
            ui.weak("The connection is not encrypted, so others in the network can read them.");
        }
        ui.add_space(6.0);
        let mut field = |text: &mut Secret, hint: &str, is_password| {
            let field = egui::TextEdit::singleline(text.as_mut())
                .hint_text(hint)
                .password(is_password)
                .margin(Margin::symmetric(10, 7))
                .desired_width(f32::INFINITY);
            forget_edits(ui, field)
        };
        let name = field(&mut typed.name, "User name", false);
        let password = field(&mut typed.password, "Password", true);
        let is_done = |key| {
            (name.lost_focus() || password.lost_focus()) && ui.input(|input| input.key_pressed(key))
        };
        let (enter, escape) = (is_done(Key::Enter), is_done(Key::Escape));
        if enter && typed.password.is_empty() {
            password.request_focus();
        } else if enter {
            answer = Some(Answer::Accept);
        }
        if escape {
            answer = Some(Answer::Dismiss);
        }
        // Only now, since a field that gets the keyboard back does not count as done.
        if has_keys && ui.memory(|memory| memory.focused().is_none()) {
            name.request_focus();
        }
        ui.add_space(8.0);
        let ready = !typed.name.is_empty() || !typed.password.is_empty();
        let ((), (accept, cancel)) = answers(ui, "Sign in", "Cancel", ready, |_| {});
        if accept {
            answer = Some(Answer::Accept);
        } else if cancel {
            answer = Some(Answer::Dismiss);
        }
    });
    answer
}

/// Servo takes plain text, and keeps copies of its own that nobody wipes.
pub fn authenticate(request: AuthenticationRequest, name: &Secret, password: &Secret) {
    request.authenticate(name.as_str().to_owned(), password.as_str().to_owned());
}

fn is_seen(visible_since: Option<Instant>, now: Instant) -> bool {
    visible_since.is_some_and(|since| now.duration_since(since) >= UNSEEN)
}

fn is_same_site(address: &str, place: &Url) -> bool {
    Url::parse(address).is_ok_and(|address| {
        address.origin() == place.origin()
            || (address.scheme() == "file" && place.scheme() == "file")
    })
}

/// Whether this is about the camera or the microphone.
pub fn is_device(request: &PermissionRequest) -> bool {
    matches!(
        request.feature(),
        PermissionFeature::Camera | PermissionFeature::Microphone
    )
}

fn show_permission(
    ctx: &Context,
    page: Rect,
    site: &str,
    feature: PermissionFeature,
    has_keys: bool,
) -> Option<Answer> {
    let (wish, explanation) = match feature {
        PermissionFeature::Camera => (
            "use your camera",
            "It can see you until you leave the page. The toolbar shows a red camera meanwhile.",
        ),
        PermissionFeature::Microphone => (
            "use your microphone",
            "It can hear you until you leave the page. The toolbar shows a red microphone meanwhile.",
        ),
        _ => (
            "show notifications",
            "They appear in this window, as long as the page is open.",
        ),
    };
    let mut answer = None;
    dialog(ctx, page, |ui| {
        ui.strong(format!("{site} wants to {wish}"));
        ui.add_space(4.0);
        ui.label(explanation);
        ui.add_space(8.0);
        let ((), (allow, block)) = answers(ui, "Allow once", "Block", true, |_| {});
        if allow {
            answer = Some(Answer::Accept);
        } else if block {
            answer = Some(Answer::Dismiss);
        }
    });
    let escape = has_keys && ctx.input(|input| input.key_pressed(Key::Escape));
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

/// What the user has typed to find an option, as in the lists of other browsers.
#[derive(Default)]
struct TypeAhead {
    text: String,
    typed_at: Option<Instant>,
    /// The option that has the keyboard.
    at: Option<usize>,
}

impl TypeAhead {
    fn is_typing(&self, now: Instant) -> bool {
        !self.text.is_empty() && self.typed_at.is_some_and(|time| now < time + TYPING_TIME)
    }

    /// Returns the option to go to. `options` are those that the user can choose, in their order.
    fn typed(&mut self, new: &str, options: &[(usize, &str)], now: Instant) -> Option<usize> {
        if !self.is_typing(now) {
            self.text.clear();
        }
        self.typed_at = Some(now);
        self.text += &new.to_lowercase();
        let mut letters = self.text.chars();
        let first = letters.next()?;
        // The same letter again and again goes through all options that start with it.
        let is_repeated = letters.all(|letter| letter == first);
        let text = if is_repeated {
            first.to_string()
        } else {
            self.text.clone()
        };
        let here = (options.iter()).position(|(id, _)| Some(*id) == self.at);
        // More letters can still mean the option from before.
        let start = here.map_or(0, |here| here + usize::from(is_repeated));
        let (before, after) = options.split_at(start);
        after
            .iter()
            .chain(before)
            .find(|(_, label)| label.trim_start().to_lowercase().starts_with(&text))
            .map(|(id, _)| *id)
    }
}

/// `opening` moves the keyboard to the selected option, so the arrow keys start there.
fn show_select(
    ctx: &Context,
    page_origin: Pos2,
    select: &SelectElement,
    typed: &mut TypeAhead,
    opening: bool,
) -> Option<Answer> {
    let selected = select.selected_options();
    let wanted = if opening {
        selected.first().copied()
    } else {
        find_option(ctx, select, typed)
    };
    let mut focused = None;
    let mut option = |ui: &mut Ui, option: &SelectElementOption| {
        ui.add_enabled_ui(!option.is_disabled, |ui| {
            let response = ui.selectable_label(selected.contains(&option.id), &option.label);
            if wanted == Some(option.id) {
                response.request_focus();
                response.scroll_to_me(Some(egui::Align::Center));
            }
            if response.has_focus() {
                focused = Some(option.id);
            }
            response.clicked()
        })
        .inner
        .then_some(Answer::Choose(option.id))
    };

    let answer = show_list(ctx, page_origin, select.position(), MAX_LIST_HEIGHT, |ui| {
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
    });
    typed.at = focused.or(typed.at);
    answer
}

/// The option that starts with what the user types, if they do.
fn find_option(ctx: &Context, select: &SelectElement, typed: &mut TypeAhead) -> Option<usize> {
    let now = Instant::now();
    if typed.is_typing(now) {
        // The option would take the space for a click.
        ctx.input_mut(|input| input.consume_key(Modifiers::NONE, Key::Space));
    }
    let new: String = ctx.input(|input| {
        let texts = input.events.iter().map(|event| match event {
            Event::Text(text) => text.as_str(),
            _ => "",
        });
        texts.collect()
    });
    if new.is_empty() || (new.trim().is_empty() && !typed.is_typing(now)) {
        return None;
    }
    let mut options = Vec::new();
    for entry in select.options() {
        let entries = match entry {
            SelectElementOptionOrOptgroup::Option(entry) => std::slice::from_ref(entry),
            SelectElementOptionOrOptgroup::Optgroup { options, .. } => options,
        };
        let enabled = entries.iter().filter(|entry| !entry.is_disabled);
        options.extend(enabled.map(|entry| (entry.id, entry.label.as_str())));
    }
    typed.typed(&new, &options, now)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typing_finds_an_option() {
        let options = [
            (0, "Austria"),
            (1, "Belgium"),
            (2, "Bosnia"),
            (4, " New York"),
            (5, "Norway"),
        ];
        let mut typed = TypeAhead::default();
        let now = Instant::now();
        assert_eq!(typed.typed("n", &options, now), Some(4));
        typed.at = Some(4);
        assert_eq!(typed.typed("o", &options, now), Some(5));
        let later = now + TYPING_TIME;
        typed.at = Some(5);
        assert_eq!(typed.typed("b", &options, later), Some(1));
        typed.at = Some(1);
        assert_eq!(typed.typed("b", &options, later), Some(2));
        typed.at = Some(2);
        assert_eq!(typed.typed("B", &options, later), Some(1));
        let later = later + TYPING_TIME;
        assert_eq!(typed.typed("new", &options, later), Some(4));
        assert_eq!(typed.typed(" y", &options, later), Some(4));
        assert_eq!(typed.typed("x", &options, later), None);
    }

    #[test]
    fn a_question_must_be_seen_before_it_is_answered() {
        let now = Instant::now();
        assert!(!is_seen(None, now));
        assert!(!is_seen(Some(now), now + UNSEEN / 2));
        assert!(is_seen(Some(now), now + UNSEEN));
    }

    #[test]
    fn a_question_is_from_the_site_of_the_page() {
        let is_same = |address, place| is_same_site(address, &Url::parse(place).unwrap());
        assert!(is_same(
            "https://a.example/call",
            "https://a.example/call/2"
        ));
        assert!(is_same("https://a.example", "https://a.example/"));
        assert!(!is_same("https://a.example/", "https://b.example/"));
        assert!(!is_same("null", "https://b.example/"));
        assert!(is_same("file:///a.html", "file:///a.html#top"));
    }

    #[test]
    fn a_page_opens_one_tab_per_click() {
        let mut gate = TabGate::default();
        let (page, other) = (1, 2);
        let now = Instant::now();
        assert!(!gate.opens(page, now));
        gate.user_acted(page, now);
        assert!(!gate.opens(other, now));
        assert!(gate.opens(page, now));
        assert!(!gate.opens(page, now));

        for _ in 0..10 {
            gate.user_acted(page, now);
        }
        for _ in 0..MAX_CLICKS {
            assert!(gate.opens(page, now));
        }
        assert!(!gate.opens(page, now));

        gate.user_acted(page, now);
        assert!(!gate.opens(page, now + CLICK_TIME));
        gate.user_acted(page, now);
        gate.page_changed(page);
        assert!(!gate.opens(page, now));
    }
}
