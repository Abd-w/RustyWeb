//! What the browser does with the password vault: it runs the commands of the panel, fills in logins
//! and notices new ones.

use std::collections::HashSet;
use std::hash::{BuildHasher, RandomState};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use servo::{InputMethodType, WebView, WebViewId};
use url::Url;
use zeroize::Zeroizing;

use super::Browser;
use crate::autofill::{self, Filled, Fit, Look, Sent, Typed, Watch};
use crate::command::Command;
use crate::downloads;
use crate::events::PageEvent;
use crate::panels::Notice;
use crate::reports::Report;
use crate::vault::{DataKey, Draft, Error, FILE_NAME, Header, Login, Secret, Vault};
use crate::vault_csv::{self, Import};
use crate::vault_panel::{KeyButton, Match, Offer, Panel, VaultCommand};

/// The vault locks itself after this long without use.
const LOCK_AFTER: Duration = Duration::from_secs(10 * 60);
const CLEAR_CLIPBOARD_AFTER: Duration = Duration::from_secs(30);
/// This many wrong master passwords cost no time. Then each one doubles the delay.
const FREE_TRIES: u32 = 3;
const LONGEST_DELAY: Duration = Duration::from_secs(60);
/// Holds how many wrong master passwords came one after the other, so that a new start of the browser
/// does not help to guess faster.
const TRIES_FILE: &str = "vault.tries";
const LARGEST_IMPORT: u64 = 20 * 1024 * 1024;
/// A click on the button this soon after the website changed was meant for the one before.
const SETTLE_TIME: Duration = Duration::from_millis(500);

/// What a page says about its login form.
pub enum FormAnswer {
    Typed {
        site: String,
        typed: Typed,
        /// Whether the page has already dealt with the click or key.
        again: bool,
    },
    Look(Look),
    Filled(Filled),
}

/// The results of slow work on the vault.
pub enum VaultReport {
    Created(Result<(Header, DataKey), Error>),
    Unlocked(Result<DataKey, Error>),
    MasterChanged(Result<(Header, DataKey), Error>),
    MayExport(Result<(), Error>),
    ExportTo(Option<PathBuf>),
    Imported(Result<Option<(Import, PathBuf)>, String>),
}

impl VaultReport {
    /// Whether a master password was right, if this is about one.
    fn tried(&self) -> Option<Tried> {
        let error = match self {
            Self::Unlocked(result) => result.as_ref().err(),
            Self::MasterChanged(result) => result.as_ref().err(),
            Self::MayExport(result) => result.as_ref().err(),
            _ => return None,
        };
        Some(match error {
            None => Tried::Right,
            Some(Error::WrongPassword) => Tried::Wrong,
            Some(_) => Tried::Unknown,
        })
    }
}

/// How it went with a master password.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Tried {
    Right,
    Wrong,
    /// Something else went wrong, such as too little memory to try it.
    Unknown,
}

/// What the user wanted when the vault was still locked.
enum Next {
    Fill { page: WebViewId, site: String },
    SaveSent,
}

struct Copied {
    text: Secret,
    until: Instant,
}

pub struct Passwords {
    path: PathBuf,
    /// Whether there is a vault. Without one, the browser does not look at login forms.
    exists: bool,
    vault: Option<Vault>,
    panel: Option<Panel>,
    /// The number of the latest work on another thread. Answers of earlier work are too late.
    job: u64,
    /// Counts a master password from when it is tried until it turns out to be right, so that closing
    /// the panel meanwhile does not help to guess faster.
    wrong_tries: u32,
    /// When the user may try the next master password.
    try_at: Option<Instant>,
    next: Option<Next>,
    /// What the user was still editing when the vault was locked, and the login it is about.
    draft: Option<(Option<i64>, Draft)>,
    /// The clock of the system goes on while the computer sleeps, and the other one may not.
    used: (Instant, SystemTime),

    /// The pages that have asked for a password since they loaded.
    asking: HashSet<WebViewId>,
    watch: Watch<WebViewId>,
    offer: Option<Offer>,
    /// The websites whose logins are never saved, as numbers that mean nothing after the browser
    /// ends. They stay while the vault is locked.
    never: HashSet<u64>,
    hasher: RandomState,
    /// Those that the user chose while the vault was locked, until they can go there.
    new_never: Vec<String>,

    copied: Option<Copied>,
    /// The logins for the page on screen, and what they were found for.
    matches: Rc<[Match]>,
    matches_for: Option<(Url, u64)>,
    /// The website on screen, and since when.
    site: Option<(String, Instant)>,
    open_matches: bool,
}

impl Passwords {
    pub fn new(profile: &Path) -> Self {
        let path = Vault::path(profile);
        let tries = std::fs::read_to_string(profile.join(TRIES_FILE)).ok();
        let mut passwords = Self {
            exists: path.exists(),
            path,
            vault: None,
            panel: None,
            job: 0,
            wrong_tries: tries.and_then(|tries| tries.parse().ok()).unwrap_or(0),
            try_at: None,
            next: None,
            draft: None,
            used: (Instant::now(), SystemTime::now()),
            asking: HashSet::new(),
            watch: Watch::default(),
            offer: None,
            never: HashSet::new(),
            hasher: RandomState::new(),
            new_never: Vec::new(),
            copied: None,
            matches: Rc::new([]),
            matches_for: None,
            site: None,
            open_matches: false,
        };
        passwords.wait();
        passwords
    }

    pub fn is_unlocked(&self) -> bool {
        self.vault.as_ref().is_some_and(Vault::is_unlocked)
    }

    fn unlocked(&mut self) -> Option<&mut Vault> {
        self.vault.as_mut().filter(|vault| vault.is_unlocked())
    }

    /// Whether the master password is being asked for, and nothing else gets any input.
    pub fn is_asking(&self) -> bool {
        self.panel.as_ref().is_some_and(Panel::asks_for_master)
    }

    pub fn is_open(&self) -> bool {
        self.panel.is_some()
    }

    pub fn close_panel(&mut self) {
        self.panel = None;
        self.next = None;
        // Whatever still runs for it is not wanted any more.
        self.job += 1;
    }

    /// The page loads something new.
    pub fn page_changed(&mut self, page: WebViewId) {
        self.asking.remove(&page);
    }

    pub fn forget_page(&mut self, page: WebViewId) {
        self.asking.remove(&page);
        self.watch.forget(page);
        self.offer.take_if(|offer| offer.page == page);
    }

    pub fn field_focused(&mut self, page: WebViewId, kind: InputMethodType) {
        if self.exists && matches!(kind, InputMethodType::Password) {
            self.asking.insert(page);
        }
    }

    fn lock(&mut self) {
        if let Some(vault) = &mut self.vault {
            if let Some((id, login)) = self.panel.as_ref().and_then(Panel::edited) {
                let is_changed = id.is_none_or(|id| vault.login(id).as_ref() != Ok(login));
                if is_changed && let Ok(draft) = vault.seal_draft(login) {
                    self.draft = Some((id, draft));
                }
            }
            vault.lock();
        }
        self.next = None;
        self.open_matches = false;
        self.matches = Rc::new([]);
        self.matches_for = None;
        // Not the question for the master password instead, which would get in the way of whatever
        // the user does by now.
        self.panel = None;
        self.job += 1;
    }

    /// Whether this website has been on screen long enough for a click to be meant for it.
    fn has_settled(&mut self, site: Option<String>) -> bool {
        if self.site.as_ref().map(|(site, _)| site) != site.as_ref() {
            self.site = site.map(|site| (site, Instant::now()));
        }
        let since = self.site.as_ref().map(|(_, since)| since.elapsed());
        since.is_some_and(|time| time >= SETTLE_TIME)
    }

    /// Whether the button in the toolbar was last drawn for this website.
    fn is_on_screen(&self, site: &str) -> bool {
        self.site.as_ref().is_some_and(|(shown, _)| shown == site)
    }

    /// The button for the toolbar, if this page is one for it.
    pub fn key_button(&mut self, page: WebViewId, url: Option<&Url>) -> Option<KeyButton> {
        if !self.exists {
            return None;
        }
        let is_settled = self.has_settled(url.and_then(autofill::origin));
        let url = url.filter(|url| matches!(url.scheme(), "http" | "https"))?;
        let is_asking = self.asking.contains(&page);
        let is_locked = !self.is_unlocked();
        if let Some(vault) = &self.vault
            && !is_locked
            && self
                .matches_for
                .as_ref()
                .is_none_or(|(at, revision)| *revision != vault.revision() || at != url)
        {
            let mut matches: Vec<Match> = vault
                .entries()
                .iter()
                .filter_map(|entry| {
                    Some(Match {
                        id: entry.id,
                        fit: autofill::fit(entry.site.as_str(), url)?,
                        site: entry.site.clone(),
                        username: entry.username.clone(),
                    })
                })
                .collect();
            matches.sort_by_key(|login| login.fit);
            self.matches = matches.into();
            self.matches_for = Some((url.clone(), vault.revision()));
        }
        ((is_asking && is_locked) || !self.matches.is_empty()).then(|| KeyButton {
            matches: self.matches.clone(),
            is_public: !autofill::is_private(url),
            is_settled,
            open: std::mem::take(&mut self.open_matches),
        })
    }

    pub fn show(
        &mut self,
        ctx: &egui::Context,
        page: WebViewId,
        rect: egui::Rect,
        commands: &mut Vec<Command>,
    ) {
        if let Some(panel) = &mut self.panel {
            panel.show(ctx, rect, self.vault.as_ref(), commands);
            // Typing in the panel is use too.
            if ctx.input(is_used) {
                self.used = (Instant::now(), SystemTime::now());
            }
        }
        // Both have their place on the right.
        if self.panel.is_none()
            && let Some(offer) = &mut self.offer
            && offer.page == page
        {
            offer.show(ctx, rect, commands);
        }
    }

    fn hash(&self, site: &str) -> u64 {
        self.hasher.hash_one(site)
    }

    /// The website of a page whose logins may be saved.
    fn site_to_watch(&self, url: Option<Url>) -> Option<String> {
        let url = url.filter(|url| self.exists && autofill::is_private(url))?;
        let site = autofill::origin(&url)?;
        (!self.never.contains(&self.hash(&site))).then_some(site)
    }

    pub fn next_due(&self) -> Option<Instant> {
        let lock = self.is_unlocked().then(|| self.used.0 + LOCK_AFTER);
        let clipboard = self.copied.as_ref().map(|copied| copied.until);
        let offer = self.offer.as_ref().map(|offer| offer.sent.until);
        [lock, clipboard, offer, self.watch.next()]
            .into_iter()
            .flatten()
            .min()
    }

    fn is_due_to_lock(&self) -> bool {
        let (at, on) = self.used;
        self.is_unlocked()
            && (at.elapsed() >= LOCK_AFTER || on.elapsed().is_ok_and(|time| time >= LOCK_AFTER))
    }

    /// The master password goes to another thread, which takes a while to try it.
    fn count_try(&mut self) {
        self.wrong_tries = self.wrong_tries.saturating_add(1);
        self.save_tries();
        self.wait();
    }

    fn try_is_over(&mut self, tried: Tried) {
        let wrong_tries = match tried {
            Tried::Right => 0,
            Tried::Wrong => self.wrong_tries,
            // As before this try, which `count_try` has counted already.
            Tried::Unknown => self.wrong_tries.saturating_sub(1),
        };
        if wrong_tries != self.wrong_tries {
            self.wrong_tries = wrong_tries;
            self.save_tries();
        }
        self.wait();
    }

    fn wait(&mut self) {
        self.try_at = self.delay().map(|delay| Instant::now() + delay);
    }

    fn save_tries(&self) {
        let file = self.path.with_file_name(TRIES_FILE);
        // Without the file, only the next start does not know.
        let _ = if self.wrong_tries == 0 {
            std::fs::remove_file(file)
        } else {
            std::fs::write(file, self.wrong_tries.to_string())
        };
    }

    fn delay(&self) -> Option<Duration> {
        let doubled = self.wrong_tries.checked_sub(FREE_TRIES)?;
        let seconds = 1_u64.checked_shl(doubled + 1).unwrap_or(u64::MAX);
        Some(Duration::from_secs(seconds).min(LONGEST_DELAY))
    }

    /// How the vault stands to a login that was just used.
    fn compare(&self, sent: &Sent) -> Known {
        let Some(vault) = &self.vault else {
            return Known::New;
        };
        let Ok(url) = Url::parse(&sent.site) else {
            return Known::New;
        };
        let mut others = Vec::new();
        // The one whose old password was in the same form.
        let mut replaced = None;
        let mut is_saved = false;
        for entry in vault.entries() {
            let Some(fit) = autofill::fit(entry.site.as_str(), &url) else {
                continue;
            };
            if !sent.username.is_empty() && sent.username != entry.username {
                continue;
            }
            // One that is damaged is as good as none.
            let saved = vault.login(entry.id).ok().map(|login| login.password);
            if saved.as_ref() == Some(&sent.password) {
                is_saved = true;
            } else if fit == Fit::Exact {
                others.push(entry.id);
                if saved.is_some_and(|saved| sent.others.contains(&saved)) {
                    replaced = Some(entry.id);
                }
            }
        }
        if let Some(id) = replaced
            && (sent.username.is_empty() || !is_saved)
        {
            return Known::Changed(id);
        }
        if is_saved {
            return Known::Same;
        }
        match others.as_slice() {
            [only] => Known::Changed(*only),
            [first, ..] if !sent.username.is_empty() => Known::Changed(*first),
            _ => Known::New,
        }
    }

    /// A form for a new password often does not say whose it is.
    fn show_known_name(&self, sent: &mut Sent, changes: Option<i64>) {
        let mut entries = self.vault.iter().flat_map(Vault::entries);
        if sent.username.is_empty()
            && let Some(entry) = entries.find(|entry| Some(entry.id) == changes)
        {
            sent.username = entry.username.clone();
        }
    }
}

enum Known {
    New,
    Same,
    /// The vault has another password for this login.
    Changed(i64),
}

impl Browser {
    pub(super) fn vault_command(&mut self, command: VaultCommand) {
        // The first click after the computer slept comes before anything else could notice that.
        self.lock_if_due();
        self.passwords.used = (Instant::now(), SystemTime::now());
        self.window.request_redraw();
        match command {
            VaultCommand::Toggle => {
                if self.passwords.panel.is_some() {
                    self.close_passwords();
                } else {
                    self.open_passwords();
                }
            }
            VaultCommand::Back => {
                if !self.passwords.panel.as_mut().is_some_and(Panel::back) {
                    self.close_passwords();
                }
            }
            VaultCommand::Lock => {
                self.lock_passwords();
                self.notice = Some(Notice::brief("Passwords locked"));
            }

            VaultCommand::Create(password) => {
                self.vault_work(move || VaultReport::Created(Header::create(&password)));
            }
            VaultCommand::Unlock(password) => {
                if let Some(vault) = &mut self.passwords.vault {
                    if let Err(error) = vault.reload() {
                        self.vault_failed(&error);
                        return;
                    }
                    let header = vault.header().clone();
                    self.passwords.count_try();
                    self.vault_work(move || VaultReport::Unlocked(header.unlock(&password)));
                }
            }
            VaultCommand::ChangeMaster { old, new } => {
                if let Some(vault) = &self.passwords.vault {
                    let header = vault.header().clone();
                    self.passwords.count_try();
                    self.vault_work(move || {
                        VaultReport::MasterChanged(header.change_password(&old, &new))
                    });
                }
            }
            VaultCommand::Export(password) => {
                if let Some(vault) = &self.passwords.vault {
                    let header = vault.header().clone();
                    self.passwords.count_try();
                    self.vault_work(move || {
                        VaultReport::MayExport(header.unlock(&password).map(drop))
                    });
                }
            }
            VaultCommand::StartOver => self.start_over(),
            VaultCommand::Import => {
                let dialog = rfd::FileDialog::new()
                    .set_parent(&self.window)
                    .add_filter("CSV files", &["csv"])
                    .add_filter("All files", &["*"]);
                self.vault_work(move || VaultReport::Imported(read_import(dialog)));
            }

            VaultCommand::Edit(id) => {
                let login = match id {
                    Some(id) => self.passwords.unlocked().map(|vault| vault.login(id)),
                    None => Some(Ok(self.login_for_page())),
                };
                match login {
                    Some(Ok(login)) => {
                        if let Some(panel) = &mut self.passwords.panel {
                            panel.edit(id, login);
                        }
                    }
                    Some(Err(error)) => self.vault_failed(&error),
                    None => {}
                }
            }
            VaultCommand::Save(id, mut login) => {
                login.site = autofill::tidy_site(login.site.as_str()).into();
                self.change_vault(|vault| match id {
                    Some(id) => vault.update(id, &login),
                    None => vault.add(std::slice::from_ref(&login)),
                });
            }
            VaultCommand::Remove(id) => {
                self.change_vault(|vault| vault.remove(id));
                self.remember_never();
            }
            VaultCommand::CopyPassword(id) => {
                match self.passwords.unlocked().map(|vault| vault.login(id)) {
                    Some(Ok(login)) => self.copy_secret("Password", login.password),
                    Some(Err(error)) => self.vault_failed(&error),
                    None => {}
                }
            }
            VaultCommand::Copy(what, text) => self.copy_secret(what, text),

            VaultCommand::Fill(id) if self.passwords.is_unlocked() => self.fill(id),
            // It has just locked itself, if there was a login to choose.
            VaultCommand::Key | VaultCommand::Fill(_) => {
                let site = self.page().url().as_ref().and_then(autofill::origin);
                let is_unlocked = self.passwords.is_unlocked();
                self.open_passwords();
                if !is_unlocked && let Some(site) = site {
                    let page = self.page().id();
                    self.passwords.next = Some(Next::Fill { page, site });
                }
            }
            VaultCommand::SaveSent => {
                if self.passwords.is_unlocked() {
                    self.save_sent();
                } else {
                    self.open_passwords();
                    self.passwords.next = Some(Next::SaveSent);
                }
            }
            VaultCommand::DropSent => {
                self.passwords.offer = None;
                self.focus_page();
            }
            VaultCommand::NeverSave => {
                if let Some(offer) = self.passwords.offer.take() {
                    let site = offer.sent.site;
                    self.passwords.never.insert(self.passwords.hash(&site));
                    self.passwords.new_never.push(site);
                    self.store_new_never();
                    self.focus_page();
                }
            }
        }
    }

    fn vault_work(&mut self, work: impl FnOnce() -> VaultReport + Send + 'static) {
        self.passwords.job += 1;
        let job = self.passwords.job;
        if let Some(panel) = &mut self.passwords.panel {
            panel.is_busy = true;
            panel.error = None;
        }
        self.reports
            .run(self.waker.clone(), move || Report::Vault(job, work()));
    }

    fn vault_failed(&mut self, error: &Error) {
        if let Some(panel) = &mut self.passwords.panel {
            panel.is_busy = false;
            panel.error = Some(error.to_string());
        } else {
            self.notice = Some(Notice::new(error.to_string()));
        }
    }

    /// Changes the unlocked vault, and then shows the list.
    fn change_vault(&mut self, change: impl FnOnce(&mut Vault) -> Result<(), Error>) -> bool {
        let Some(result) = self.passwords.unlocked().map(change) else {
            return false;
        };
        match result {
            Ok(()) => {
                if let Some(panel) = &mut self.passwords.panel {
                    panel.back();
                }
                true
            }
            Err(error) => {
                self.vault_failed(&error);
                false
            }
        }
    }

    fn open_passwords(&mut self) {
        self.history = None;
        self.settings_panel = None;
        self.downloads_open = false;
        self.page_focused = false;
        // A page can draw anything there, also a toolbar.
        self.leave_fullscreen();
        let passwords = &mut self.passwords;
        if passwords.vault.is_none() {
            passwords.panel = Some(match Vault::open(&passwords.path) {
                Ok(Some(vault)) => {
                    passwords.vault = Some(vault);
                    passwords.exists = true;
                    Panel::unlock()
                }
                Ok(None) => Panel::setup(),
                Err(error) => Panel::broken(error.to_string()),
            });
        } else if passwords.is_unlocked() {
            passwords.panel = Some(Panel::list());
        } else {
            passwords.panel = Some(Panel::unlock());
        }
        self.make_wait();
        self.window.request_redraw();
    }

    fn close_passwords(&mut self) {
        self.passwords.close_panel();
        self.focus_page();
    }

    /// Closes the panel too. The page gets the keyboard back, if the panel had it.
    fn lock_passwords(&mut self) {
        let had_keys = self.passwords.is_open()
            && !self.page_focused
            && !self.toolbar.wants_keys(&self.egui.egui_ctx);
        self.passwords.lock();
        if had_keys {
            self.focus_page();
        }
    }

    fn lock_if_due(&mut self) {
        if !self.passwords.is_due_to_lock() {
            return;
        }
        self.lock_passwords();
        if self.passwords.draft.is_some() {
            let text = "The passwords are locked. Unlock them to go on with what you did not save.";
            self.notice = Some(Notice::lasting(text));
        }
        self.window.request_redraw();
    }

    fn make_wait(&mut self) {
        if let Some(panel) = &mut self.passwords.panel {
            panel.wait_until = self.passwords.try_at;
        }
    }

    pub(super) fn vault_report(&mut self, job: u64, report: VaultReport) {
        if let Some(tried) = report.tried() {
            self.passwords.try_is_over(tried);
        }
        if job != self.passwords.job {
            // A panel that was opened since may still say that the user has to wait.
            self.make_wait();
            return;
        }
        if let Some(panel) = &mut self.passwords.panel {
            panel.is_busy = false;
        }
        let refused = match report {
            VaultReport::Created(result) => {
                let path = self.passwords.path.clone();
                result
                    .and_then(|(header, key)| Vault::create(&path, header, key))
                    .map(|vault| {
                        self.passwords.vault = Some(vault);
                        self.passwords.exists = true;
                        self.after_unlock();
                    })
            }
            VaultReport::Unlocked(result) => result
                .and_then(|key| match &mut self.passwords.vault {
                    Some(vault) => vault.unlock(key),
                    None => Ok(()),
                })
                .map(|()| self.after_unlock()),
            VaultReport::MasterChanged(result) => result.map(|(header, key)| {
                if self.change_vault(|vault| vault.change_key(header, key)) {
                    self.notice = Some(Notice::new("Master password changed"));
                }
            }),
            VaultReport::MayExport(result) => result.map(|()| {
                let mut dialog = rfd::FileDialog::new()
                    .set_parent(&self.window)
                    .set_file_name("RustyWeb passwords.csv");
                // Some dialogs do not open at all in a folder that does not exist yet.
                let folder = downloads::folder();
                if folder.is_dir() {
                    dialog = dialog.set_directory(folder);
                }
                self.vault_work(move || VaultReport::ExportTo(dialog.save_file()));
            }),
            VaultReport::ExportTo(path) => {
                if let Some(path) = path {
                    self.export(&path);
                } else if let Some(panel) = &mut self.passwords.panel {
                    panel.back();
                }
                Ok(())
            }
            VaultReport::Imported(result) => {
                match result {
                    Ok(Some((import, path))) => self.import(import, path),
                    Ok(None) => {}
                    Err(error) => {
                        if let Some(panel) = &mut self.passwords.panel {
                            panel.error = Some(error);
                        }
                    }
                }
                Ok(())
            }
        };
        self.passwords.used = (Instant::now(), SystemTime::now());
        if let Err(error) = refused {
            if let Some(panel) = &mut self.passwords.panel {
                panel.refuse(error.to_string());
            }
            self.make_wait();
        }
    }

    /// The user has just unlocked the vault, and now gets what that was for.
    fn after_unlock(&mut self) {
        self.store_new_never();
        self.remember_never();
        match self.passwords.next.take() {
            None => {
                if self.passwords.panel.is_some() {
                    self.passwords.panel = Some(Panel::list());
                    self.take_up_draft();
                }
            }
            Some(Next::SaveSent) => {
                self.close_passwords();
                self.save_sent();
            }
            Some(Next::Fill { page, site }) => {
                let url = self.page().url();
                let is_there = self.page().id() == page
                    && url.as_ref().and_then(autofill::origin) == Some(site);
                self.close_passwords();
                if !is_there {
                    return;
                }
                let button = self.passwords.key_button(page, url.as_ref());
                match button
                    .as_ref()
                    .map(|button| (&*button.matches, button.is_public))
                {
                    Some(([only], false)) if only.fit == Fit::Exact => self.fill(only.id),
                    None | Some(([], _)) => {
                        self.notice = Some(Notice::new("No saved login for this page"));
                    }
                    _ => {
                        self.passwords.open_matches = true;
                        self.page_focused = false;
                    }
                }
            }
        }
    }

    /// Goes on with what the user was editing when the vault was locked.
    fn take_up_draft(&mut self) {
        if let Some((id, draft)) = self.passwords.draft.take()
            && let Some(vault) = &self.passwords.vault
            && let Some(login) = vault.open_draft(&draft)
            && let Some(panel) = &mut self.passwords.panel
        {
            panel.edit(id, login);
            panel.error = Some("This was not saved when the passwords were locked.".to_owned());
        }
    }

    fn start_over(&mut self) {
        let passwords = &mut self.passwords;
        passwords.vault = None;
        let time = SystemTime::now().duration_since(UNIX_EPOCH);
        let seconds = time.unwrap_or_default().as_secs();
        let old = passwords
            .path
            .with_file_name(format!("{FILE_NAME}.old-{seconds}"));
        // After a sudden end, this has what the old file needs to be whole again.
        let journal = |path: &Path| {
            let mut name = path.as_os_str().to_owned();
            name.push("-journal");
            PathBuf::from(name)
        };
        match std::fs::rename(&passwords.path, &old) {
            Ok(()) => {
                let _ = std::fs::rename(journal(&passwords.path), journal(&old));
                passwords.draft = None;
                passwords.exists = false;
                passwords.try_is_over(Tried::Right);
                passwords.never.clear();
                passwords.asking.clear();
                self.open_passwords();
            }
            Err(error) => self.vault_failed(&error.into()),
        }
    }

    fn import(&mut self, import: Import, path: PathBuf) {
        let Some(vault) = self.passwords.vault.as_mut().filter(|v| v.is_unlocked()) else {
            let text = "The passwords were locked in the meantime. Import the file again.";
            self.notice = Some(Notice::new(text));
            return;
        };
        let found = import.logins.len();
        let mut new: Vec<Login> = Vec::with_capacity(found);
        for login in import.logins {
            let is_known = new.contains(&login)
                || vault.entries().iter().any(|entry| {
                    entry.site == login.site
                        && entry.username == login.username
                        && vault
                            .login(entry.id)
                            .is_ok_and(|saved| saved.password == login.password)
                });
            if !is_known {
                new.push(login);
            }
        }
        let mut text = format!("New logins: {}.", new.len());
        if new.len() < found {
            text += &format!(" Already there: {}.", found - new.len());
        }
        if import.skipped > 0 {
            text += &format!(" Lines without a readable login: {}.", import.skipped);
        }
        if self.change_vault(|vault| vault.add(&new))
            && let Some(panel) = &mut self.passwords.panel
        {
            panel.imported = Some((text, path));
        }
    }

    fn export(&mut self, path: &Path) {
        let Some(vault) = self.passwords.unlocked() else {
            return;
        };
        let mut damaged = 0;
        let logins: Vec<Login> = vault
            .entries()
            .iter()
            .filter_map(|entry| {
                let login = vault.login(entry.id).ok();
                damaged += usize::from(login.is_none());
                login
            })
            .collect();
        let text = vault_csv::write(logins.iter());
        match write_private(path, text.as_bytes()) {
            Ok(()) => {
                if let Some(panel) = &mut self.passwords.panel {
                    panel.back();
                }
                let mut text = format!(
                    "Your {} logins are now in {}, not encrypted. Delete the file as soon as you \
                     have used it.",
                    logins.len(),
                    path.display()
                );
                if damaged > 0 {
                    text += &format!(" {damaged} damaged ones are missing.");
                }
                self.notice = Some(Notice::lasting(text));
            }
            Err(error) => self.vault_failed(&error.into()),
        }
    }

    /// A new login that the user adds by hand is most likely for the page on screen.
    fn login_for_page(&self) -> Login {
        Login {
            site: self
                .page()
                .url()
                .as_ref()
                .and_then(autofill::origin)
                .unwrap_or_default()
                .into(),
            ..Login::default()
        }
    }

    fn copy_secret(&mut self, what: &str, text: Secret) {
        self.passwords.copied = None;
        self.clipboard.forget_paste();
        let is_private = clipboard::set(&mut self.egui.egui_winit, &text);
        self.passwords.copied = Some(Copied {
            text,
            until: Instant::now() + CLEAR_CLIPBOARD_AFTER,
        });
        let mut text = format!("{what} copied. The clipboard is cleared in 30 seconds.");
        if !is_private {
            text += " A program that lists what you copied can still keep it.";
        }
        self.notice = Some(Notice::new(text));
    }

    /// Takes a copied password out of the clipboard, unless something else is there by now.
    fn clear_clipboard(&mut self) {
        if let Some(copied) = self.passwords.copied.take()
            && clipboard::holds(&mut self.egui.egui_winit, &copied.text)
        {
            clipboard::set(&mut self.egui.egui_winit, &Secret::new());
        }
    }

    fn store_new_never(&mut self) {
        if !self.passwords.is_unlocked() {
            return;
        }
        for site in std::mem::take(&mut self.passwords.new_never) {
            self.change_vault(|vault| vault.add_never(&site));
        }
    }

    /// Keeps what is needed to leave these websites alone while the vault is locked.
    fn remember_never(&mut self) {
        if let Some(vault) = self.passwords.vault.as_ref().filter(|v| v.is_unlocked()) {
            let sites = vault.never().iter();
            self.passwords.never = sites
                .map(|(_, site)| self.passwords.hash(site.as_str()))
                .collect();
        }
    }

    /// Puts a login into the form of the page on screen. Only a click of the user leads here.
    fn fill(&mut self, id: i64) {
        let page = self.page().clone();
        let Some(url) = page.url() else {
            return;
        };
        let Some(site) = autofill::origin(&url) else {
            return;
        };
        // The user chose a login for the website that was on screen, and this may be the next one.
        if !self.passwords.is_on_screen(&site) {
            return;
        }
        let Some(vault) = self.passwords.unlocked() else {
            return;
        };
        let entry = vault.entries().iter().find(|entry| entry.id == id);
        // The page can be another one than when the list opened.
        if entry.is_none_or(|entry| autofill::fit(entry.site.as_str(), &url).is_none()) {
            return;
        }
        match vault.login(id) {
            Ok(login) => {
                let script = autofill::fill_script(&site, &login.username, &login.password);
                let events = self.events.clone();
                page.clone()
                    .evaluate_javascript(script.as_str(), move |answer| {
                        let filled = answer.map_or(Filled::Nothing, |a| Filled::read(&a));
                        events.push(page, PageEvent::Form(FormAnswer::Filled(filled)));
                    });
                self.focus_page();
            }
            Err(error) => self.vault_failed(&error),
        }
    }

    /// Reads the login form before a click at `place` or the Enter key can send it. The page gets
    /// this first, since the browser sends it first. Returns whether to read it again afterwards.
    pub(super) fn before_form_is_sent(
        &self,
        place: Option<winit::dpi::PhysicalPosition<f64>>,
    ) -> bool {
        let page = self.page();
        let is_login = self.passwords.asking.contains(&page.id())
            // The first step of a login can ask only for the name.
            || (self.passwords.exists && self.ime_field.is_some());
        if !is_login {
            return false;
        }
        let Some(site) = self.passwords.site_to_watch(page.url()) else {
            return false;
        };
        let place = place.map(|place| {
            let scale = self.window.scale_factor() as f32 * page.page_zoom();
            let point = self.to_page(place);
            (point.x / scale, point.y / scale)
        });
        self.read_form(page, site, place, false);
        true
    }

    fn read_form(&self, page: &WebView, site: String, place: Option<(f32, f32)>, again: bool) {
        let script = autofill::read_script(&site, place);
        let events = self.events.clone();
        let page = page.clone();
        page.clone()
            .evaluate_javascript(script.as_str(), move |answer| {
                if let Some(typed) = answer.ok().and_then(Typed::read) {
                    let answer = FormAnswer::Typed { site, typed, again };
                    events.push(page, PageEvent::Form(answer));
                }
            });
    }

    /// The page has dealt with the click or key. If the user typed very fast, only now all letters
    /// are in the form.
    pub(super) fn after_form_is_sent(&self, page: &WebView) {
        if let Some(site) = self.passwords.site_to_watch(page.url()) {
            self.read_form(page, site, None, true);
        }
    }

    pub(super) fn form_answered(&mut self, page: &WebView, answer: FormAnswer) {
        match answer {
            FormAnswer::Typed { site, typed, again } => {
                // Anything else is a page that got here in the meantime.
                if page.url().as_ref().and_then(autofill::origin).as_ref() == Some(&site) {
                    self.passwords
                        .watch
                        .typed(page.id(), site, typed, again, Instant::now());
                }
            }
            FormAnswer::Look(look) => {
                if let Some(sent) = self.passwords.watch.looked(page.id(), look) {
                    self.offer_to_save(page.id(), sent);
                }
            }
            FormAnswer::Filled(filled) => {
                let text = match filled {
                    Filled::Everything | Filled::Name => return,
                    Filled::Nothing => "There is no login form on this page",
                    Filled::Frame => {
                        "There is no login form here. RustyWeb does not fill in embedded pages."
                    }
                    Filled::NewPassword => "This page asks for a new password",
                    Filled::Refused => "The page did not accept the saved login",
                };
                self.notice = Some(Notice::new(text));
            }
        }
    }

    /// Looks if a page still shows the form that the user sent.
    pub(super) fn look_at_form(&self, page: &WebView) {
        let Some(password) = self.passwords.watch.waits_for(page.id()) else {
            return;
        };
        // JavaScript counts like this.
        let length = password.as_str().encode_utf16().count();
        let Some(site) = page.url().as_ref().and_then(autofill::origin) else {
            return;
        };
        // Another website must not learn even this much about the password.
        let length = self.passwords.watch.is_for(&site).then_some(length);
        let events = self.events.clone();
        let page = page.clone();
        page.clone().evaluate_javascript(
            autofill::look_script(&site, length).as_str(),
            move |answer| {
                if let Some(look) = answer.ok().as_ref().and_then(Look::read) {
                    events.push(page, PageEvent::Form(FormAnswer::Look(look)));
                }
            },
        );
    }

    fn offer_to_save(&mut self, page: WebViewId, mut sent: Sent) {
        let changes = match self.passwords.compare(&sent) {
            Known::Same => return,
            Known::Changed(id) => Some(id),
            Known::New => None,
        };
        self.passwords.show_known_name(&mut sent, changes);
        self.passwords.offer = Some(Offer {
            page,
            sent,
            changes,
            since: Instant::now(),
        });
        self.window.request_redraw();
    }

    fn save_sent(&mut self) {
        let Some(mut offer) = self.passwords.offer.take() else {
            let text = "The login is not in memory any more. Sign in again to save it.";
            self.notice = Some(Notice::new(text));
            return;
        };
        let sent = &offer.sent;
        let is_never = self
            .passwords
            .vault
            .as_ref()
            .is_some_and(|vault| vault.is_never(&sent.site));
        let known = self.passwords.compare(sent);
        let text = match known {
            _ if is_never => "You chose never to save logins for this website",
            Known::Same => "This login is already saved",
            Known::Changed(id) if offer.changes == Some(id) => {
                let (username, password) = (sent.username.clone(), sent.password.clone());
                let is_changed = self.change_vault(|vault| {
                    let mut login = vault.login(id)?;
                    login.password = password;
                    if login.username.is_empty() {
                        login.username = username;
                    }
                    vault.update(id, &login)
                });
                if !is_changed {
                    // The user can try again, for example once there is space on the disk.
                    self.passwords.offer = Some(offer);
                    return;
                }
                "Password updated"
            }
            Known::Changed(id) => {
                // The question was another one, since the vault was locked.
                offer.changes = Some(id);
                self.passwords
                    .show_known_name(&mut offer.sent, offer.changes);
                self.passwords.offer = Some(offer);
                self.page_focused = false;
                return;
            }
            Known::New => {
                let login = Login {
                    site: sent.site.as_str().into(),
                    username: sent.username.clone(),
                    password: sent.password.clone(),
                    notes: Secret::new(),
                };
                if !self.change_vault(|vault| vault.add(&[login])) {
                    self.passwords.offer = Some(offer);
                    return;
                }
                "Login saved"
            }
        };
        self.notice = Some(Notice::new(text));
        self.focus_page();
    }

    /// Does what is due by now.
    pub(super) fn passwords_due(&mut self, now: Instant) {
        self.lock_if_due();
        if self
            .passwords
            .copied
            .as_ref()
            .is_some_and(|copied| copied.until <= now)
        {
            self.clear_clipboard();
        }
        if self
            .passwords
            .offer
            .take_if(|offer| offer.sent.until <= now)
            .is_some()
        {
            self.window.request_redraw();
        }
        if let Some(id) = self.passwords.watch.due(now)
            && let Some(tab) = self.tabs.with_page(id)
            // The end of loading is a better time.
            && !tab.loading
            && let Some(page) = tab.page.clone()
        {
            self.look_at_form(&page);
        }
    }

    /// Leaves no password behind when the browser ends.
    pub(super) fn end_passwords(&mut self) {
        self.passwords.lock();
        self.clear_clipboard();
    }
}

/// Whether the user did something since the last frame. Not from the keys that are down: a `:` whose
/// Shift key comes up first ends as a `;`, and egui would take the `:` to be down forever.
fn is_used(input: &egui::InputState) -> bool {
    use egui::Event;
    let mut events = input.events.iter();
    events.any(|event| {
        matches!(
            event,
            Event::Key { pressed: true, .. }
                | Event::Text(_)
                | Event::Paste(_)
                | Event::Copy
                | Event::Cut
                | Event::Ime(_)
                | Event::PointerButton { .. }
                | Event::MouseWheel { .. }
        )
    })
}

/// Asks for a file and reads the logins in it.
fn read_import(dialog: rfd::FileDialog) -> Result<Option<(Import, PathBuf)>, String> {
    let Some(path) = dialog.pick_file() else {
        return Ok(None);
    };
    let failed = |error: std::io::Error| format!("Could not read the file: {error}");
    let file = std::fs::File::open(&path).map_err(failed)?;
    let size = file.metadata().map_err(failed)?.len();
    if size > LARGEST_IMPORT {
        return Err("The file is too large to be a list of passwords.".to_owned());
    }
    // With one byte to spare, or reading to the end would make it grow and leave a copy behind.
    let mut bytes = Zeroizing::new(Vec::with_capacity(size as usize + 1));
    file.take(LARGEST_IMPORT)
        .read_to_end(&mut bytes)
        .map_err(failed)?;
    Ok(Some((vault_csv::read(&bytes)?, path)))
}

/// Writes a file that only the user can read. Not over an old one, which another program could have
/// open, and which should stay as it is if this fails.
fn write_private(path: &Path, contents: &[u8]) -> std::io::Result<()> {
    let mut number = [0; 8];
    getrandom::fill(&mut number).map_err(std::io::Error::other)?;
    let mut new = path.as_os_str().to_owned();
    new.push(format!(".{:016x}.part", u64::from_le_bytes(number)));
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let mut file = options.open(&new)?;
    let result = file
        .write_all(contents)
        .and_then(|()| file.sync_all())
        .and_then(|()| std::fs::rename(&new, path));
    if result.is_err() {
        let _ = std::fs::remove_file(&new);
    }
    result
}

/// Passwords in the clipboard. They carry a mark that keeps them out of the lists that some systems
/// and programs keep of everything that was copied, and that Windows even sends to other computers.
mod clipboard {
    use egui_winit::State;

    use crate::vault::Secret;

    fn is_wayland() -> bool {
        cfg!(target_os = "linux") && std::env::var_os("WAYLAND_DISPLAY").is_some()
    }

    /// Some Wayland desktops let programs mark what they copy. On the others, only the clipboard of
    /// egui works, and it has no such mark.
    #[cfg(target_os = "linux")]
    pub(super) mod wayland {
        use std::io::Read;

        use wl_clipboard_rs::{copy, paste};

        use crate::vault::Secret;

        pub fn set(text: &Secret) -> bool {
            let mut options = copy::Options::new();
            options.sensitive(true);
            let bytes = text.as_str().as_bytes().into();
            let copied = options.copy(copy::Source::Bytes(bytes), copy::MimeType::Text);
            copied.is_ok()
        }

        /// Returns `None` where this does not work.
        pub fn text() -> Option<Secret> {
            let (clipboard, seat) = (paste::ClipboardType::Regular, paste::Seat::Unspecified);
            match paste::get_contents(clipboard, seat, paste::MimeType::Text) {
                Ok((mut pipe, _)) => {
                    let mut text = Secret::new();
                    pipe.read_to_string(text.as_mut()).ok()?;
                    Some(text)
                }
                Err(
                    paste::Error::ClipboardEmpty | paste::Error::NoMimeType | paste::Error::NoSeats,
                ) => Some(Secret::new()),
                Err(_) => None,
            }
        }
    }

    fn marked() -> Option<arboard::Clipboard> {
        if is_wayland() {
            return None;
        }
        arboard::Clipboard::new().ok()
    }

    /// Returns whether the mark is there.
    pub fn set(egui: &mut State, text: &Secret) -> bool {
        #[cfg(target_os = "linux")]
        if is_wayland() && wayland::set(text) {
            return true;
        }
        if let Some(mut clipboard) = marked() {
            #[cfg(target_os = "linux")]
            let set = arboard::SetExtLinux::exclude_from_history(clipboard.set());
            #[cfg(windows)]
            let set = {
                use arboard::SetExtWindows;
                clipboard
                    .set()
                    .exclude_from_monitoring()
                    .exclude_from_cloud()
                    .exclude_from_history()
            };
            #[cfg(not(any(target_os = "linux", windows)))]
            let set = clipboard.set();
            if set.text(text.as_str()).is_ok() {
                return true;
            }
        }
        egui.set_clipboard_text(text.as_str().to_owned());
        false
    }

    pub fn holds(egui: &mut State, text: &Secret) -> bool {
        // The one of egui only knows what was copied while the window was in front.
        #[cfg(target_os = "linux")]
        if is_wayland()
            && let Some(held) = wayland::text()
        {
            return held == *text;
        }
        egui.clipboard_text()
            .map(Secret::from)
            .is_some_and(|held| held == *text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn passwords(name: &str, logins: &[[&str; 3]]) -> (Passwords, PathBuf) {
        let folder = std::env::temp_dir().join(format!("passwords-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        let mut passwords = Passwords::new(&folder);
        let (header, key) = Header::create(&"master password".into()).unwrap();
        let mut vault = Vault::create(&passwords.path, header, key).unwrap();
        for [site, username, password] in logins {
            let login = Login {
                site: (*site).into(),
                username: (*username).into(),
                password: (*password).into(),
                notes: Secret::new(),
            };
            vault.add(&[login]).unwrap();
        }
        passwords.vault = Some(vault);
        (passwords, folder)
    }

    /// The username of the login that would change, or what else would happen.
    fn known(passwords: &Passwords, username: &str, password: &str, others: &[&str]) -> String {
        let sent = Sent {
            site: "https://example.com".to_owned(),
            username: username.into(),
            password: password.into(),
            others: others.iter().map(|text| (*text).into()).collect(),
            until: Instant::now(),
        };
        let vault = passwords.vault.as_ref().unwrap();
        match passwords.compare(&sent) {
            Known::New => "new".to_owned(),
            Known::Same => "same".to_owned(),
            Known::Changed(id) => {
                let entry = vault.entries().iter().find(|entry| entry.id == id);
                entry.unwrap().username.as_str().to_owned()
            }
        }
    }

    #[test]
    fn used_logins_are_compared_with_the_vault() {
        let (mut passwords, folder) = passwords(
            "compare",
            &[
                ["https://example.com", "ann", "1"],
                ["https://example.com", "bob", "2"],
                ["https://www.example.com", "cleo", "3"],
                ["https://other.example", "dora", "4"],
            ],
        );
        assert_eq!(known(&passwords, "ann", "1", &[]), "same");
        assert_eq!(known(&passwords, "ann", "9", &[]), "ann");
        // Another address of the same website has it already, or must keep its own password.
        assert_eq!(known(&passwords, "cleo", "3", &[]), "same");
        assert_eq!(known(&passwords, "cleo", "9", &[]), "new");
        assert_eq!(known(&passwords, "dora", "4", &[]), "new");
        // Without a name, the old password tells whose it is.
        assert_eq!(known(&passwords, "", "9", &["2", "9", "9"]), "bob");
        assert_eq!(known(&passwords, "", "1", &["2", "1", "1"]), "bob");
        assert_eq!(known(&passwords, "", "9", &["8", "9", "9"]), "new");
        assert_eq!(known(&passwords, "", "2", &[]), "same");

        passwords.lock();
        assert!(!passwords.is_unlocked());
        assert_eq!(known(&passwords, "ann", "1", &[]), "new");
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn wrong_passwords_take_longer_and_longer() {
        let mut passwords = Passwords::new(Path::new("nowhere"));
        let delays = (0..70).map(|tries| {
            passwords.wrong_tries = tries;
            passwords.delay().map_or(0, |delay| delay.as_secs())
        });
        let delays: Vec<u64> = delays.collect();
        assert_eq!(delays[..10], [0, 0, 0, 2, 4, 8, 16, 32, 60, 60]);
        assert_eq!(delays[69], 60);
    }

    /// Needs a Wayland desktop that lets programs mark what they copy, such as Sway.
    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "needs a certain desktop, and changes its clipboard"]
    fn a_copied_password_is_marked_on_wayland() {
        use wl_clipboard_rs::paste;

        let text = Secret::from("correct horse");
        assert!(clipboard::wayland::set(&text));
        assert!(clipboard::wayland::text() == Some(text));
        let (clipboard, seat) = (paste::ClipboardType::Regular, paste::Seat::Unspecified);
        let types = paste::get_mime_types(clipboard, seat).unwrap();
        assert!(types.contains("x-kde-passwordManagerHint"), "{types:?}");
        assert!(clipboard::wayland::set(&Secret::new()));
        assert!(clipboard::wayland::text() == Some(Secret::new()));
    }

    #[test]
    fn a_try_counts_before_its_answer() {
        let mut passwords = Passwords::new(Path::new("nowhere"));
        for _ in 0..FREE_TRIES {
            assert!(passwords.try_at.is_none());
            passwords.count_try();
        }
        // The user closes the panel before the answer, and has to wait all the same.
        passwords.close_panel();
        assert!(passwords.try_at.is_some_and(|time| time > Instant::now()));
        passwords.try_is_over(Tried::Wrong);
        assert_eq!(passwords.wrong_tries, FREE_TRIES);
        assert!(passwords.try_at.is_some());
        passwords.count_try();
        let report = VaultReport::Unlocked(Err(Error::NoMemory));
        passwords.try_is_over(report.tried().unwrap());
        assert_eq!(passwords.wrong_tries, FREE_TRIES);
        assert!(passwords.try_at.is_some());
        passwords.try_is_over(Tried::Right);
        assert_eq!((passwords.wrong_tries, passwords.try_at), (0, None));
    }

    #[test]
    fn wrong_tries_count_after_a_new_start() {
        let folder = std::env::temp_dir().join(format!("rustyweb-tries-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let mut passwords = Passwords::new(&folder);
        for _ in 0..FREE_TRIES {
            passwords.count_try();
        }
        let mut passwords = Passwords::new(&folder);
        assert_eq!(passwords.wrong_tries, FREE_TRIES);
        assert!(passwords.try_at.is_some_and(|time| time > Instant::now()));
        passwords.try_is_over(Tried::Right);
        assert!(Passwords::new(&folder).try_at.is_none());
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn locking_keeps_what_was_not_saved() {
        let (mut passwords, folder) =
            passwords("draft", &[["https://example.com", "ann", "secret 1"]]);
        let vault = passwords.vault.as_ref().unwrap();
        let id = vault.entries()[0].id;
        let mut login = vault.login(id).unwrap();

        let edit = |passwords: &mut Passwords, id, login: &Login| {
            let mut panel = Panel::list();
            panel.edit(id, login.clone());
            passwords.panel = Some(panel);
            passwords.lock();
            assert!(passwords.panel.is_none());
            let vault = passwords.vault.as_mut().unwrap();
            let key = vault.header().unlock(&"master password".into()).unwrap();
            vault.unlock(key).unwrap();
            let (id, draft) = passwords.draft.take()?;
            Some((id, vault.open_draft(&draft).unwrap()))
        };
        assert_eq!(edit(&mut passwords, Some(id), &login), None);
        login.password = "generated".into();
        let draft = edit(&mut passwords, Some(id), &login);
        assert_eq!(draft, Some((Some(id), login.clone())));
        assert_eq!(edit(&mut passwords, None, &login), Some((None, login)));
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn the_button_waits_after_the_website_changed() {
        let mut passwords = Passwords::new(Path::new("nowhere"));
        let mut is_settled = |url: &str| passwords.has_settled(autofill::site_of(url));
        assert!(!is_settled("https://example.com/a"));
        std::thread::sleep(SETTLE_TIME);
        // Another page of the same website is no reason to wait.
        assert!(is_settled("https://example.com/b"));
        assert!(!is_settled("https://evil.example.com/"));
        assert!(!is_settled("https://example.com/b"));
        assert!(!is_settled("about:blank"));
        assert!(!passwords.is_on_screen("https://example.com"));
        assert!(!passwords.has_settled(autofill::site_of("https://example.com/c")));
        assert!(passwords.is_on_screen("https://example.com"));
        assert!(!passwords.is_on_screen("https://evil.example.com"));
    }

    #[cfg(unix)]
    #[test]
    fn an_export_is_a_new_file_that_only_the_user_can_read() {
        use std::os::unix::fs::PermissionsExt;
        let folder = std::env::temp_dir().join(format!("export-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        let (path, other) = (folder.join("a.csv"), folder.join("other"));
        std::fs::write(&other, "old").unwrap();
        std::os::unix::fs::symlink(&other, &path).unwrap();
        // Somebody waits for the passwords with the old file open.
        let mut waiting = std::fs::File::open(&path).unwrap();
        write_private(&path, b"secret").unwrap();
        let mut text = String::new();
        waiting.read_to_string(&mut text).unwrap();
        assert_eq!(text, "old");
        assert_eq!(std::fs::read_to_string(&other).unwrap(), "old");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "secret");
        let mode = std::fs::symlink_metadata(&path)
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o7777, 0o600);
        // Nothing is left behind if it fails.
        let taken = folder.join("folder");
        std::fs::create_dir(&taken).unwrap();
        std::fs::write(taken.join("x"), "").unwrap();
        assert!(write_private(&taken, b"secret").is_err());
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 3);
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn only_new_input_keeps_the_vault_open() {
        use egui::{Event, Key, Modifiers};
        let ctx = egui::Context::default();
        let after = |events: Vec<Event>| {
            let input = egui::RawInput {
                events,
                ..egui::RawInput::default()
            };
            ctx.begin_pass(input);
            let is_used = ctx.input(is_used);
            let _ = ctx.end_pass();
            is_used
        };
        let key = |key, pressed| Event::Key {
            key,
            physical_key: None,
            pressed,
            repeat: false,
            modifiers: Modifiers::NONE,
        };
        assert!(after(vec![key(Key::Colon, true)]));
        assert!(!after(vec![key(Key::Semicolon, false)]));
        assert!(ctx.input(|input| input.key_down(Key::Colon)));
        assert!(!after(vec![]));
        assert!(after(vec![Event::Text("a".to_owned())]));
    }

    #[test]
    fn the_vault_is_due_to_lock_after_a_while() {
        let (mut passwords, folder) = passwords("lock", &[]);
        assert!(!passwords.is_due_to_lock());
        assert!(passwords.next_due().is_some());
        // Only the clock of the system went on, since the computer was asleep.
        passwords.used.1 = SystemTime::now() - LOCK_AFTER;
        assert!(passwords.is_due_to_lock());
        passwords.lock();
        assert!(!passwords.is_due_to_lock());
        assert!(passwords.next_due().is_none());
        std::fs::remove_dir_all(folder).unwrap();
    }
}
