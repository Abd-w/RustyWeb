//! The passwords next to the page, and the question whether to save one.

use std::path::PathBuf;
use std::rc::Rc;
use std::time::{Duration, Instant};

use egui::{
    Align, Area, Button, Context, Frame, Id, Key, Layout, Margin, Order, OutputCommand, Popup,
    Rect, Response, RichText, ScrollArea, Sense, Slider, TextEdit, TextStyle, TextWrapMode, Ui,
    Vec2, WidgetText,
};
use servo::WebViewId;

use crate::autofill::{Fit, Sent, shown_site};
use crate::command::Command;
use crate::icons::{self, Icon};
use crate::panels::{answers, side_panel, window_panel};
use crate::tab_strip::one_line;
use crate::theme;
use crate::vault::{Login, PASSWORD_LENGTHS, SHORTEST_MASTER, Secret, Vault, host};

const ROW: f32 = 46.0;
/// A page can choose when the question whether to save a login appears, but not that the user is just
/// clicking there.
const UNSEEN: Duration = Duration::from_millis(500);

/// What the user can ask of the passwords.
pub enum VaultCommand {
    Toggle,
    /// Leaves a form for the list, and the list for the page.
    Back,
    Lock,
    Create(Secret),
    Unlock(Secret),
    /// Puts the vault aside and begins an empty one.
    StartOver,
    ChangeMaster {
        old: Secret,
        new: Secret,
    },
    /// Opens a login, or an empty form for a new one.
    Edit(Option<i64>),
    Save(Option<i64>, Login),
    Remove(i64),
    CopyPassword(i64),
    Copy(&'static str, Secret),
    Import,
    /// Asks where to put all passwords, if this is the master password.
    Export(Secret),
    /// The button in the toolbar, when there is nothing to choose from yet.
    Key,
    Fill(i64),
    SaveSent,
    DropSent,
    NeverSave,
}

impl From<VaultCommand> for Command {
    fn from(command: VaultCommand) -> Self {
        Self::Vault(command)
    }
}

/// A login that the page could want.
pub struct Match {
    pub id: i64,
    pub site: Secret,
    pub username: Secret,
    pub fit: Fit,
}

/// What the button in the toolbar offers for the page.
#[derive(Clone)]
pub struct KeyButton {
    /// Empty if the vault is locked.
    pub matches: Rc<[Match]>,
    /// Whether others can read what this page sends.
    pub is_public: bool,
    /// Whether the website has been on screen long enough for a click to be meant for it.
    pub is_settled: bool,
    /// Whether to open the list without a click.
    pub open: bool,
}

pub fn show_key_button(ui: &mut Ui, size: f32, key: &KeyButton, commands: &mut Vec<Command>) {
    let tooltip = match &*key.matches {
        [] => "Unlock passwords to fill in a login".to_owned(),
        [only] if is_direct(only, key) => {
            format!("Fill in the login {}", name(&only.username))
        }
        _ => "Choose a login to fill in".to_owned(),
    };
    let button = icons::button(ui, Icon::Key, size, true, &tooltip);
    if !key.is_settled && !key.open {
        // The list was for the website before, and could change under the mouse.
        Popup::close_id(ui.ctx(), Popup::default_response_id(&button));
        return;
    }
    match &*key.matches {
        [] => {
            if button.clicked() {
                commands.push(VaultCommand::Key.into());
            }
        }
        [only] if is_direct(only, key) => {
            if button.clicked() {
                commands.push(VaultCommand::Fill(only.id).into());
            }
        }
        matches => {
            if key.open {
                Popup::open_id(ui.ctx(), Popup::default_response_id(&button));
            }
            Popup::menu(&button).show(|ui| show_matches(ui, matches, key.is_public, commands));
        }
    }
}

/// Whether one click is enough.
fn is_direct(login: &Match, key: &KeyButton) -> bool {
    login.fit == Fit::Exact && !key.is_public
}

fn show_matches(ui: &mut Ui, matches: &[Match], is_public: bool, commands: &mut Vec<Command>) {
    theme::roomy_menu(ui, 300.0);
    let palette = theme::palette(ui.ctx());
    if is_public {
        ui.colored_label(palette.accent, "Others can read what this page sends.");
        ui.separator();
    }
    let mut last = Fit::Exact;
    let list = ScrollArea::vertical().max_height(320.0);
    let layout = Layout::top_down_justified(Align::LEFT);
    list.show(ui, |ui| {
        ui.with_layout(layout, |ui| {
            for login in matches {
                if login.fit == Fit::Related && last == Fit::Exact {
                    ui.weak("Saved for another address of this website:");
                }
                last = login.fit;
                let mut button = Button::new(name(&login.username)).truncate();
                if login.fit == Fit::Related {
                    button = button.shortcut_text(shorten(shown_site(login.site.as_str()), 28));
                }
                if ui.add(button).clicked() {
                    commands.push(VaultCommand::Fill(login.id).into());
                    ui.close();
                }
            }
        })
    });
    ui.separator();
    if ui.button("All passwords…").clicked() {
        commands.push(VaultCommand::Toggle.into());
        ui.close();
    }
}

fn name(username: &Secret) -> String {
    if username.is_empty() {
        "(no username)".to_owned()
    } else {
        one_line(username.as_str())
    }
}

/// Keeps the end, which says whose website it is.
fn shorten(site: &str, longest: usize) -> String {
    let count = site.chars().count();
    if count <= longest {
        return site.to_owned();
    }
    let end: String = site.chars().skip(count - longest).collect();
    format!("…{end}")
}

/// A login that the user has just used, and that the vault does not have like this.
pub struct Offer {
    pub page: WebViewId,
    pub sent: Sent,
    /// The login whose password changes, if there is one.
    pub changes: Option<i64>,
    /// When it appeared.
    pub since: Instant,
}

impl Offer {
    /// Shows the question at the top of the page.
    pub fn show(&mut self, ctx: &Context, page: Rect, commands: &mut Vec<Command>) {
        let width = (page.width() - 24.0).min(440.0);
        let place = page.right_top() + Vec2::new(-12.0, 10.0);
        Area::new(Id::new("save login"))
            .order(Order::Foreground)
            .pivot(egui::Align2::RIGHT_TOP)
            .fixed_pos(place)
            .show(ctx, |ui| {
                Frame::popup(ui.style())
                    .inner_margin(Margin::same(14))
                    .show(ui, |ui| {
                        ui.set_width(width - 30.0);
                        let site = one_line(&shorten(shown_site(&self.sent.site), 60));
                        let question = if self.changes.is_some() {
                            format!("Update the saved password for {site}?")
                        } else {
                            format!("Save this login for {site}?")
                        };
                        ui.label(RichText::new(question).size(15.0));
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.label("Username");
                            let field = Field::new("offered username", &mut self.sent.username);
                            field.enabled(self.changes.is_none()).show(ui);
                        });
                        ui.add_space(6.0);
                        let action = if self.changes.is_some() {
                            "Update"
                        } else {
                            "Save"
                        };
                        let (never, (save, not_now)) = answers(ui, action, "Not now", true, |ui| {
                            ui.button("Never for this site").clicked()
                        });
                        let command = match (save, never, not_now) {
                            (true, ..) => VaultCommand::SaveSent,
                            (_, true, _) => VaultCommand::NeverSave,
                            (.., true) => VaultCommand::DropSent,
                            _ => return,
                        };
                        if self.since.elapsed() >= UNSEEN {
                            commands.push(command.into());
                        }
                    });
            });
        let left = self.sent.until.saturating_duration_since(Instant::now());
        ctx.request_repaint_after(left);
    }
}

/// A line for text that must not stay in memory.
struct Field<'a> {
    id: Id,
    text: &'a mut Secret,
    is_hidden: bool,
    is_enabled: bool,
    width: f32,
}

impl<'a> Field<'a> {
    fn new(id: &str, text: &'a mut Secret) -> Self {
        Self {
            id: Id::new(("vault", id)),
            text,
            is_hidden: false,
            is_enabled: true,
            width: f32::INFINITY,
        }
    }

    fn hidden(mut self, is_hidden: bool) -> Self {
        self.is_hidden = is_hidden;
        self
    }

    fn enabled(mut self, is_enabled: bool) -> Self {
        self.is_enabled = is_enabled;
        self
    }

    fn width(mut self, width: f32) -> Self {
        self.width = width;
        self
    }

    fn show(self, ui: &mut Ui) -> Response {
        let edit = TextEdit::singleline(self.text.as_mut())
            .id(self.id)
            .password(self.is_hidden)
            .interactive(self.is_enabled)
            .margin(Margin::symmetric(10, 7))
            .desired_width(self.width);
        forget_edits(ui, edit)
    }
}

/// What the user copies here with the keyboard leaves the clipboard after a while too, like what the
/// buttons copy.
fn guard_copies(ctx: &Context, commands: &mut Vec<Command>) {
    let mut copied = None;
    ctx.output_mut(|output| {
        output.commands.retain_mut(|command| match command {
            OutputCommand::CopyText(text) => {
                copied = Some(Secret::from(std::mem::take(text)));
                false
            }
            _ => true,
        });
    });
    if let Some(text) = copied {
        commands.push(VaultCommand::Copy("Text", text).into());
    }
}

/// egui would keep earlier versions of the text to undo changes.
fn forget_edits(ui: &mut Ui, edit: TextEdit) -> Response {
    let mut output = edit.show(ui);
    let response = output.response.response;
    output.state.clear_undoer();
    output.state.store(ui.ctx(), response.id);
    response
}

enum Screen {
    Setup {
        password: Secret,
        again: Secret,
    },
    Unlock {
        password: Secret,
        /// Whether the user said that they do not know the password.
        forgotten: bool,
    },
    List,
    Edit {
        id: Option<i64>,
        login: Login,
        is_shown: bool,
        length: usize,
        symbols: bool,
        removing: bool,
    },
    Master {
        old: Secret,
        new: Secret,
        again: Secret,
    },
    Export {
        password: Secret,
    },
    /// The file cannot be used.
    Broken,
}

pub struct Panel {
    screen: Screen,
    search: Secret,
    /// The places of the entries that fit the search, and what they were made for.
    found: Vec<usize>,
    found_for: Option<(u64, Secret)>,
    focus_requested: bool,
    pub error: Option<String>,
    /// Whether the panel waits for the answer of another thread.
    pub is_busy: bool,
    /// When the user may try the next master password.
    pub wait_until: Option<Instant>,
    /// What was read from a file, which the user should now delete.
    pub imported: Option<(String, PathBuf)>,
}

impl Panel {
    fn new(screen: Screen) -> Self {
        Self {
            screen,
            search: Secret::new(),
            found: Vec::new(),
            found_for: None,
            focus_requested: true,
            error: None,
            is_busy: false,
            wait_until: None,
            imported: None,
        }
    }

    pub fn setup() -> Self {
        Self::new(Screen::Setup {
            password: Secret::new(),
            again: Secret::new(),
        })
    }

    pub fn unlock() -> Self {
        Self::new(Screen::Unlock {
            password: Secret::new(),
            forgotten: false,
        })
    }

    pub fn list() -> Self {
        Self::new(Screen::List)
    }

    pub fn broken(error: String) -> Self {
        Self {
            error: Some(error),
            ..Self::new(Screen::Broken)
        }
    }

    /// Whether the user types the master password here, or will do so.
    pub fn asks_for_master(&self) -> bool {
        matches!(
            self.screen,
            Screen::Setup { .. }
                | Screen::Unlock { .. }
                | Screen::Master { .. }
                | Screen::Export { .. }
        )
    }

    /// The login that the user is editing, if there is something in it.
    pub fn edited(&self) -> Option<(Option<i64>, &Login)> {
        match &self.screen {
            Screen::Edit { id, login, .. }
                if id.is_some() || !login.password.is_empty() || !login.notes.is_empty() =>
            {
                Some((*id, login))
            }
            _ => None,
        }
    }

    pub fn edit(&mut self, id: Option<i64>, login: Login) {
        self.go(Screen::Edit {
            id,
            login,
            is_shown: false,
            length: 20,
            symbols: true,
            removing: false,
        });
    }

    fn go(&mut self, screen: Screen) {
        self.screen = screen;
        self.error = None;
        self.focus_requested = true;
    }

    /// Goes from a form back to the list. Returns whether there was a form.
    pub fn back(&mut self) -> bool {
        let is_form = matches!(
            self.screen,
            Screen::Edit { .. } | Screen::Master { .. } | Screen::Export { .. }
        );
        if is_form {
            self.go(Screen::List);
        }
        is_form
    }

    /// A wrong password is not worth keeping, and the next one is typed from the start.
    pub fn refuse(&mut self, error: String) {
        match &mut self.screen {
            Screen::Unlock { password, .. } | Screen::Export { password } => {
                *password = Secret::new();
            }
            Screen::Master { old, .. } => *old = Secret::new(),
            _ => {}
        }
        self.is_busy = false;
        self.focus_requested = true;
        self.error = Some(error);
    }

    pub fn show(
        &mut self,
        ctx: &Context,
        page: Rect,
        vault: Option<&Vault>,
        commands: &mut Vec<Command>,
    ) {
        let close = VaultCommand::Back.into();
        let is_modal = self.asks_for_master();
        let contents = |ui: &mut Ui, commands: &mut Vec<Command>| {
            let mut screen = std::mem::replace(&mut self.screen, Screen::List);
            let mut next = None;
            self.show_title(ui, &screen, commands, &mut next);
            ui.add_space(6.0);
            match &mut screen {
                Screen::Setup { password, again } => self.show_setup(ui, password, again, commands),
                Screen::Unlock {
                    password,
                    forgotten,
                } => self.show_unlock(ui, password, forgotten, commands),
                Screen::List => {
                    if let Some(vault) = vault {
                        self.show_list(ui, vault, commands);
                    }
                }
                Screen::Edit { .. } => self.show_edit(ui, &mut screen, commands),
                Screen::Master { old, new, again } => {
                    self.show_master(ui, old, new, again, commands);
                }
                Screen::Export { password } => self.show_export(ui, password, commands),
                Screen::Broken => {
                    self.show_error(ui);
                    ui.add_space(6.0);
                    show_start_over(ui, commands);
                }
            }
            self.screen = screen;
            if let Some(next) = next {
                self.go(next);
            }
        };
        if is_modal {
            window_panel(ctx, "master password", close, commands, contents);
        } else {
            side_panel(ctx, "passwords", page, close, commands, contents);
        }
        guard_copies(ctx, commands);
    }

    fn show_title(
        &self,
        ui: &mut Ui,
        screen: &Screen,
        commands: &mut Vec<Command>,
        next: &mut Option<Screen>,
    ) {
        let title = match screen {
            Screen::Setup { .. } => "Set up passwords",
            Screen::Edit { id: None, .. } => "Add login",
            Screen::Edit { .. } => "Login",
            Screen::Master { .. } => "Change master password",
            Screen::Export { .. } => "Export passwords",
            Screen::Unlock { .. } => "Unlock passwords",
            _ => "Passwords",
        };
        ui.horizontal(|ui| {
            ui.label(RichText::new(title).size(18.0));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let tooltip = "Close (Ctrl+Shift+L)";
                if icons::button(ui, Icon::Close, 28.0, true, tooltip).clicked() {
                    commands.push(VaultCommand::Toggle.into());
                }
                if !matches!(screen, Screen::List) {
                    return;
                }
                let more = icons::button(ui, Icon::Menu, 28.0, true, "More");
                Popup::menu(&more).show(|ui| {
                    theme::roomy_menu(ui, 220.0);
                    if ui.button("Import from a CSV file…").clicked() {
                        commands.push(VaultCommand::Import.into());
                    }
                    if ui.button("Export to a CSV file…").clicked() {
                        *next = Some(Screen::Export {
                            password: Secret::new(),
                        });
                    }
                    if ui.button("Change master password…").clicked() {
                        *next = Some(Screen::Master {
                            old: Secret::new(),
                            new: Secret::new(),
                            again: Secret::new(),
                        });
                    }
                    ui.separator();
                    if ui.button("Lock").clicked() {
                        commands.push(VaultCommand::Lock.into());
                    }
                });
                if ui.button("Add…").clicked() {
                    commands.push(VaultCommand::Edit(None).into());
                }
            });
        });
    }

    fn show_error(&self, ui: &mut Ui) {
        if let Some(error) = &self.error {
            ui.colored_label(theme::palette(ui.ctx()).accent, error);
        }
    }

    /// Gives the first field of a form the keyboard.
    fn focus(&mut self, field: &Response) {
        if std::mem::take(&mut self.focus_requested) {
            field.request_focus();
        }
    }

    fn show_setup(
        &mut self,
        ui: &mut Ui,
        password: &mut Secret,
        again: &mut Secret,
        commands: &mut Vec<Command>,
    ) {
        ui.label(
            "RustyWeb can keep your passwords on this computer, encrypted with one master \
             password.",
        );
        ui.add_space(6.0);
        ui.colored_label(
            accent(ui),
            "Nobody can recover a forgotten master password.",
        );
        ui.label("Without it, all saved passwords are lost. Write it down and keep it safe.");
        ui.add_space(10.0);
        let is_ready = self.choose_master(ui, password, again);
        ui.add_space(8.0);
        if self.submit(ui, "Create", is_ready) {
            commands.push(VaultCommand::Create(password.clone()).into());
        }
    }

    /// Shows the two fields for a new master password. Returns whether both agree.
    fn choose_master(&mut self, ui: &mut Ui, password: &mut Secret, again: &mut Secret) -> bool {
        ui.label("Master password");
        let field = Field::new("new master", password).hidden(true).show(ui);
        self.focus(&field);
        ui.label(RichText::new(advice(password.as_str())).size(12.0).weak());
        ui.add_space(4.0);
        ui.label("Repeat it");
        Field::new("repeated master", again).hidden(true).show(ui);
        let agrees = password == again;
        if !agrees && !again.is_empty() {
            ui.label(
                RichText::new("The two are not the same yet.")
                    .size(12.0)
                    .weak(),
            );
        }
        agrees && password.as_str().chars().count() >= SHORTEST_MASTER
    }

    /// Shows the button of a form, or that it is at work. Returns whether to go ahead.
    fn submit(&self, ui: &mut Ui, action: &str, is_ready: bool) -> bool {
        self.show_error(ui);
        let mut left = Duration::ZERO;
        if let Some(until) = self.wait_until {
            left = until.saturating_duration_since(Instant::now());
        }
        let is_waiting = !left.is_zero();
        if is_waiting {
            let seconds = left.as_secs() + 1;
            ui.weak(format!("Try again in {seconds} s."));
            ui.ctx()
                .request_repaint_after(left.min(Duration::from_secs(1)));
        }
        let is_ready = is_ready && !self.is_busy && !is_waiting;
        ui.horizontal(|ui| {
            let accent = theme::palette(ui.ctx()).accent;
            let text = RichText::new(action).color(egui::Color32::WHITE);
            let button = ui.add_enabled(is_ready, Button::new(text).fill(accent));
            if self.is_busy {
                ui.weak("One moment…");
            }
            let enter = ui.input(|input| input.key_pressed(Key::Enter))
                && ui.memory(|memory| memory.focused()).is_none_or(|focused| {
                    // Enter on another button is not meant for this one.
                    TextEdit::load_state(ui.ctx(), focused).is_some()
                });
            button.clicked() || (is_ready && enter)
        })
        .inner
    }

    fn show_unlock(
        &mut self,
        ui: &mut Ui,
        password: &mut Secret,
        forgotten: &mut bool,
        commands: &mut Vec<Command>,
    ) {
        ui.label("Enter your master password to unlock.");
        let text = "If the tabs and the toolbar behind this box are not darkened, a page is only \
                    imitating it.";
        ui.label(RichText::new(text).size(12.0).weak());
        ui.add_space(4.0);
        let field = Field::new("master", password).hidden(true).show(ui);
        self.focus(&field);
        ui.add_space(4.0);
        if self.submit(ui, "Unlock", !password.is_empty()) {
            commands.push(VaultCommand::Unlock(password.clone()).into());
        }
        ui.add_space(16.0);
        if ui.link("I forgot the master password").clicked() {
            *forgotten = !*forgotten;
        }
        if *forgotten {
            ui.add_space(4.0);
            ui.label("Nobody can open these passwords without it.");
            show_start_over(ui, commands);
        }
    }

    fn show_list(&mut self, ui: &mut Ui, vault: &Vault, commands: &mut Vec<Command>) {
        if let Some((text, path)) = &self.imported {
            let mut is_read = false;
            Frame::group(ui.style()).show(ui, |ui| {
                ui.label(text);
                ui.strong("Now delete the file. Everyone who can open it can read your passwords.");
                ui.horizontal(|ui| {
                    if ui.button("Show file").clicked() {
                        commands.push(Command::ShowFile(path.clone()));
                    }
                    is_read = ui.button("Done").clicked();
                });
            });
            ui.add_space(6.0);
            if is_read {
                self.imported = None;
            }
        }
        if vault.damaged() > 0 {
            let text = match vault.damaged() {
                1 => "One saved login is damaged and cannot be read.".to_owned(),
                count => format!("{count} saved logins are damaged and cannot be read."),
            };
            ui.colored_label(theme::palette(ui.ctx()).accent, text);
        }
        self.show_error(ui);

        let search = TextEdit::singleline(self.search.as_mut())
            .hint_text("Search passwords")
            .margin(Margin::symmetric(10, 7))
            .desired_width(f32::INFINITY);
        let search = forget_edits(ui, search);
        self.focus(&search);
        ui.add_space(6.0);

        self.find(vault);
        if self.found.is_empty() {
            ui.add_space(24.0);
            ui.vertical_centered(|ui| {
                ui.weak(if self.search.is_empty() {
                    "Logins you save appear here."
                } else {
                    "Nothing found."
                });
            });
        }
        let never = vault.never();
        let is_never_shown = self.search.is_empty() && !never.is_empty();
        let rows = self.found.len() + if is_never_shown { 1 + never.len() } else { 0 };
        ui.spacing_mut().item_spacing.y = 0.0;
        ScrollArea::vertical()
            .auto_shrink(false)
            .show_rows(ui, ROW, rows, |ui, range| {
                for row in range {
                    if let Some(place) = self.found.get(row) {
                        let entry = &vault.entries()[*place];
                        show_entry(ui, entry.id, &entry.site, &entry.username, commands);
                    } else if row == self.found.len() {
                        let size = Vec2::new(ui.available_width(), ROW);
                        let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
                        ui.painter().text(
                            rect.left_bottom() + Vec2::new(8.0, -8.0),
                            egui::Align2::LEFT_BOTTOM,
                            "Never saved for",
                            egui::FontId::proportional(13.0),
                            theme::palette(ui.ctx()).accent,
                        );
                    } else {
                        let (id, site) = &never[row - self.found.len() - 1];
                        show_never(ui, *id, site, commands);
                    }
                }
            });
    }

    /// Looks for the search text again, if that or the logins have changed.
    fn find(&mut self, vault: &Vault) {
        let is_current = self.found_for.as_ref().is_some_and(|(revision, search)| {
            *revision == vault.revision() && *search == self.search
        });
        if is_current {
            return;
        }
        let words = self.search.as_str().to_lowercase();
        let words: Vec<&str> = words.split_whitespace().collect();
        let entries = vault.entries().iter().enumerate();
        self.found = entries
            .filter(|(_, entry)| {
                let site = entry.site.as_str().to_lowercase();
                let username = entry.username.as_str().to_lowercase();
                let fits = |word: &&str| site.contains(*word) || username.contains(*word);
                words.iter().all(fits)
            })
            .map(|(place, _)| place)
            .collect();
        self.found_for = Some((vault.revision(), self.search.clone()));
    }

    fn show_edit(&mut self, ui: &mut Ui, screen: &mut Screen, commands: &mut Vec<Command>) {
        let Screen::Edit {
            id,
            login,
            is_shown,
            length,
            symbols,
            removing,
        } = screen
        else {
            return;
        };
        let side = 62.0;
        let short = ui.available_width() - side - 28.0;

        ui.label("Website");
        let field = Field::new("site", &mut login.site).show(ui);
        if id.is_none() {
            self.focus(&field);
        }
        ui.label("Username");
        ui.horizontal(|ui| {
            Field::new("username", &mut login.username)
                .width(short)
                .show(ui);
            let copy = Button::new("Copy").min_size(Vec2::new(side, 0.0));
            if ui.add_enabled(!login.username.is_empty(), copy).clicked() {
                commands.push(VaultCommand::Copy("Username", login.username.clone()).into());
            }
        });
        ui.label("Password");
        ui.horizontal(|ui| {
            Field::new("password", &mut login.password)
                .hidden(!*is_shown)
                .width(short)
                .show(ui);
            let copy = Button::new("Copy").min_size(Vec2::new(side, 0.0));
            if ui.add_enabled(!login.password.is_empty(), copy).clicked() {
                commands.push(VaultCommand::Copy("Password", login.password.clone()).into());
            }
        });
        show_checkbox(ui, is_shown, "Show password");
        ui.horizontal(|ui| {
            if ui.button("Generate").clicked() {
                match crate::vault::generate(*length, *symbols) {
                    Ok(password) => {
                        login.password = password;
                        *is_shown = true;
                    }
                    Err(error) => self.error = Some(error.to_string()),
                }
            }
            ui.spacing_mut().slider_width = 90.0;
            ui.add(Slider::new(length, PASSWORD_LENGTHS));
            show_checkbox(ui, symbols, "Symbols");
        });
        ui.add_space(4.0);
        ui.label("Notes");
        let notes = TextEdit::multiline(login.notes.as_mut())
            .id(Id::new("vault notes"))
            .margin(Margin::symmetric(10, 7))
            .desired_rows(4)
            .desired_width(f32::INFINITY);
        ScrollArea::vertical()
            .max_height(160.0)
            .show(ui, |ui| forget_edits(ui, notes));
        ui.add_space(8.0);
        self.show_error(ui);

        let is_ready = !login.site.as_str().trim().is_empty() && !login.password.is_empty();
        let (remove, (save, cancel)) = answers(ui, "Save", "Cancel", is_ready, |ui| {
            let name = if *removing {
                "Really delete?"
            } else {
                "Delete"
            };
            id.is_some() && ui.button(name).clicked()
        });
        if save {
            commands.push(VaultCommand::Save(*id, login.clone()).into());
        } else if cancel {
            commands.push(VaultCommand::Back.into());
        } else if remove && let Some(id) = *id {
            if *removing {
                commands.push(VaultCommand::Remove(id).into());
            }
            *removing = true;
        }
    }

    fn show_master(
        &mut self,
        ui: &mut Ui,
        old: &mut Secret,
        new: &mut Secret,
        again: &mut Secret,
        commands: &mut Vec<Command>,
    ) {
        ui.label("Current master password");
        let field = Field::new("old master", old).hidden(true).show(ui);
        self.focus(&field);
        ui.add_space(8.0);
        ui.colored_label(
            accent(ui),
            "Nobody can recover a forgotten master password.",
        );
        ui.add_space(4.0);
        let is_ready = self.choose_master(ui, new, again) && !old.is_empty();
        ui.add_space(8.0);
        if self.submit(ui, "Change", is_ready) {
            let (old, new) = (old.clone(), new.clone());
            commands.push(VaultCommand::ChangeMaster { old, new }.into());
        }
    }

    fn show_export(&mut self, ui: &mut Ui, password: &mut Secret, commands: &mut Vec<Command>) {
        ui.colored_label(accent(ui), "The file will not be encrypted.");
        ui.label(
            "Everyone who can open it can read all your passwords, and so can every program on \
             this computer. Delete it as soon as you have used it.",
        );
        ui.add_space(8.0);
        ui.label("Master password");
        let field = Field::new("export master", password).hidden(true).show(ui);
        self.focus(&field);
        ui.add_space(4.0);
        if self.submit(ui, "Export…", !password.is_empty()) {
            commands.push(VaultCommand::Export(password.clone()).into());
        }
    }
}

/// Without an outline, an empty box is hard to see, and with round corners it looks like a choice
/// between several.
fn show_checkbox(ui: &mut Ui, checked: &mut bool, text: &str) {
    ui.scope(|ui| {
        let outline = ui.visuals().window_stroke;
        let widgets = &mut ui.visuals_mut().widgets;
        widgets.inactive.bg_stroke = outline;
        for state in [
            &mut widgets.inactive,
            &mut widgets.hovered,
            &mut widgets.active,
        ] {
            state.corner_radius = egui::CornerRadius::same(3);
        }
        ui.checkbox(checked, text);
    });
}

fn accent(ui: &Ui) -> egui::Color32 {
    theme::palette(ui.ctx()).accent
}

fn show_start_over(ui: &mut Ui, commands: &mut Vec<Command>) {
    ui.label("You can begin again with an empty list. The old file stays in the profile folder.");
    ui.add_space(4.0);
    if ui.button("Begin with an empty list").clicked() {
        commands.push(VaultCommand::StartOver.into());
    }
}

fn show_entry(ui: &mut Ui, id: i64, site: &Secret, username: &Secret, commands: &mut Vec<Command>) {
    let palette = theme::palette(ui.ctx());
    let size = Vec2::new(ui.available_width(), ROW);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let is_hovered = response.contains_pointer();
    if is_hovered {
        ui.painter().rect_filled(rect, 6.0, palette.hover);
    }
    let width = rect.width() - if is_hovered { 52.0 } else { 16.0 };
    let line = |text: String, size: f32| {
        WidgetText::from(RichText::new(text).size(size)).into_galley(
            ui,
            Some(TextWrapMode::Truncate),
            width,
            TextStyle::Body,
        )
    };
    let left = rect.left() + 8.0;
    let title = line(one_line(host(site.as_str())), 13.5);
    ui.painter()
        .galley(egui::pos2(left, rect.top() + 6.0), title, palette.text);
    let subtitle = line(name(username), 11.5);
    ui.painter().galley(
        egui::pos2(left, rect.top() + 25.0),
        subtitle,
        palette.weak_text,
    );

    if is_hovered {
        let place = Rect::from_center_size(
            egui::pos2(rect.right() - 22.0, rect.center().y),
            Vec2::splat(30.0),
        );
        let copy = ui.interact(place, Id::new(("copy password", id)), Sense::click());
        icons::paint_button(ui, Icon::Copy, place, &copy, true);
        if copy.on_hover_text("Copy password").clicked() {
            commands.push(VaultCommand::CopyPassword(id).into());
            return;
        }
    }
    if response.clicked() {
        commands.push(VaultCommand::Edit(Some(id)).into());
    }
}

fn show_never(ui: &mut Ui, id: i64, site: &Secret, commands: &mut Vec<Command>) {
    let size = Vec2::new(ui.available_width(), ROW);
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    let builder = egui::UiBuilder::new()
        .max_rect(rect.shrink2(Vec2::new(8.0, 0.0)))
        .layout(Layout::right_to_left(Align::Center));
    let mut row = ui.new_child(builder);
    if row.button("Remove").clicked() {
        commands.push(VaultCommand::Remove(id).into());
    }
    row.with_layout(Layout::left_to_right(Align::Center), |ui| {
        ui.add(egui::Label::new(one_line(shown_site(site.as_str()))).truncate());
    });
}

/// What to say about a master password while the user types it.
fn advice(password: &str) -> &'static str {
    let lower = password.to_lowercase();
    let length = password.chars().count();
    let mut different: Vec<char> = lower.chars().collect();
    different.sort_unstable();
    different.dedup();
    const COMMON: [&str; 8] = [
        "password", "passwort", "qwert", "12345", "letmein", "welcome", "iloveyou", "abcdef",
    ];
    if length < SHORTEST_MASTER {
        "At least 10 characters. Four or more random words are strong and easy to remember."
    } else if different.len() < 6 || COMMON.iter().any(|common| lower.contains(common)) {
        "Easy to guess. Four or more random words are strong and easy to remember."
    } else if length < 16 {
        "Acceptable if nobody can guess it. Longer is much stronger."
    } else {
        "Good length. Do not use this password anywhere else."
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weak_master_passwords_get_advice() {
        assert!(advice("short").starts_with("At least"));
        assert!(advice("aaaaaaaaaaaaaaaaaaaaaaa").starts_with("Easy"));
        assert!(advice("MyPassword2026").starts_with("Easy"));
        assert!(advice("plum7-orbit").starts_with("Acceptable"));
        assert!(advice("plum orbit candle seven").starts_with("Good"));
    }

    #[test]
    fn long_sites_keep_their_end() {
        assert_eq!(shorten("example.com", 11), "example.com");
        assert_eq!(shorten("bank.com.evil.example", 12), "…evil.example");
    }
}
