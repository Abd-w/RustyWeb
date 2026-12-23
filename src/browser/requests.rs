//! What pages and websites ask the user for: names and passwords, permissions, and whether to leave.

use std::time::{Duration, Instant};

use rustyweb_media::live::InUse;
use servo::{AllowOrDenyRequest, AuthenticationRequest, PermissionRequest, WebView, WebViewId};
use url::Url;
use winit::window::UserAttentionType;

use super::Browser;
use super::leave::site_name;
use crate::address::without_password;
use crate::command::Command;
use crate::panels::Notice;
use crate::popup::{self, Popup};
use crate::tab_strip::one_line;
use crate::tabs::{Tab, TabId};

/// A page with frames makes Servo ask several times in a row whether to leave it.
const SAME_QUESTION: Duration = Duration::from_secs(1);
const LONGEST_NOTICE: usize = 120;

/// What the browser knows about earlier questions.
#[derive(Default)]
pub struct Answers {
    /// What the user gave to websites, until the next start. Servo asks for every single page.
    sign_ins: Vec<SignIn>,
    /// The addresses that got a name and a password while the page loads. If one asks again, they
    /// were wrong.
    tried: Vec<(WebViewId, Url)>,
    /// The websites that may not ask for a permission again until the next start.
    blocked: Vec<String>,
    /// Whether the user has just chosen to paste in the menu of a page.
    pub pastes: bool,
    /// The pages that may use the camera or the microphone.
    captures: Vec<WebViewId>,
    /// Whether the user wanted to leave this page, and when they said so.
    left: Option<(WebViewId, bool, Instant)>,
}

struct SignIn {
    origin: String,
    name: String,
    password: String,
}

impl Answers {
    pub fn signed_in(&mut self, page: WebViewId, url: Url, name: String, password: String) {
        let origin = url.origin().ascii_serialization();
        self.sign_ins.retain(|known| known.origin != origin);
        self.sign_ins.push(SignIn {
            origin,
            name,
            password,
        });
        self.tried.push((page, url));
    }

    /// What to answer without asking the user, or else whether the website has just refused what it
    /// got.
    fn sign_in(&mut self, page: WebViewId, url: &Url) -> Result<(String, String), bool> {
        let origin = url.origin().ascii_serialization();
        let was_tried = |(asked, tried): &(WebViewId, Url)| *asked == page && tried == url;
        if self.tried.iter().any(was_tried) {
            self.sign_ins.retain(|known| known.origin != origin);
            return Err(true);
        }
        let known = (self.sign_ins.iter()).find(|known| known.origin == origin);
        let known = known.map(|known| (known.name.clone(), known.password.clone()));
        if known.is_some() {
            self.tried.push((page, url.clone()));
        }
        known.ok_or(false)
    }

    pub fn forget_sign_ins(&mut self) {
        self.sign_ins.clear();
    }

    pub fn blocked(&mut self, site: String) {
        self.blocked.push(site);
    }

    pub fn allowed_device(&mut self, page: WebViewId) {
        self.captures.retain(|allowed| *allowed != page);
        self.captures.push(page);
    }

    pub fn left(&mut self, page: WebViewId, leave: bool) {
        self.left = Some((page, leave, Instant::now()));
    }

    pub fn page_loaded(&mut self, page: WebViewId) {
        self.tried.retain(|(asked, _)| *asked != page);
    }
}

impl Browser {
    /// The tabs that may use the camera or the microphone, while something uses one. The one that was
    /// allowed last comes first. Servo does not say which one it is.
    pub(super) fn capturing_tabs(&self) -> impl Iterator<Item = TabId> {
        let pages = if self.in_use == InUse::default() {
            &[]
        } else {
            &*self.answers.captures
        };
        let tab_of = |page: &WebViewId| {
            let is_page = |tab: &&Tab| tab.page.as_ref().is_some_and(|open| open.id() == *page);
            Some(self.tabs.iter().find(is_page)?.id)
        };
        pages.iter().rev().filter_map(tab_of)
    }

    /// Servo cannot sign in to a proxy: it would send the password to the website instead. A website
    /// can also claim to be one.
    pub(super) fn ask_to_sign_in(&mut self, page: &WebView, request: AuthenticationRequest) {
        let site = site_name(Some(request.url()));
        if request.for_proxy() {
            let text = format!(
                "The way to {site} leads over a proxy that needs a password, which RustyWeb cannot send"
            );
            self.notice = Some(Notice::new(text));
            return;
        }
        let url = without_password(request.url().clone());
        match self.answers.sign_in(page.id(), &url) {
            Ok((name, password)) => request.authenticate(name, password),
            Err(again) => {
                let popup = Popup::sign_in(page.id(), site, url, request, again);
                self.popups.push(popup);
            }
        }
    }

    /// Asks for notifications only right after the user did something on the page. Many pages would
    /// otherwise ask as soon as they open. Pages for calls may ask at once for the camera, as in
    /// other browsers.
    pub(super) fn ask_for_permission(&mut self, page: &WebView, request: PermissionRequest) {
        let site = site_name(page.url().as_ref());
        let is_device = popup::is_device(&request);
        let is_unwanted = || {
            self.answers.blocked.contains(&site)
                || !self.tab_gate.is_open(page.id(), Instant::now())
        };
        if !is_device && is_unwanted() {
            request.deny();
            return;
        }
        self.popups
            .push(Popup::permission(page.id(), site, request));
    }

    pub(super) fn ask_before_leaving(&mut self, page: &WebView, request: AllowOrDenyRequest) {
        match self.answers.left {
            Some((asked, leave, time)) if asked == page.id() && time.elapsed() < SAME_QUESTION => {
                self.answers.left(asked, leave);
                if leave {
                    request.allow();
                } else {
                    request.deny();
                }
            }
            _ => self.popups.push(Popup::leave(page.id(), request)),
        }
    }

    pub(super) fn notify(&mut self, page: &WebView, title: &str, body: &str) {
        let Some(tab) = self.tabs.with_page(page.id()) else {
            return;
        };
        let site = site_name(tab.url.as_ref());
        let mut text = one_line(&format!("{site}: {title}"));
        if !body.trim().is_empty() {
            text += &format!(" · {}", one_line(body));
        }
        if let Some((end, _)) = text.char_indices().nth(LONGEST_NOTICE) {
            text.truncate(end);
            text.push('…');
        }
        self.notice = Some(Notice::new(text).with_action("Show tab", Command::SelectTab(tab.id)));
        if !self.window.has_focus() {
            self.window
                .request_user_attention(Some(UserAttentionType::Informational));
        }
    }
}
