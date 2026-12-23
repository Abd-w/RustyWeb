//! What pages report to the browser.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};

use hyper::{Method, StatusCode};
use rustyweb_media::live::questions::{self, Asker};
use servo::{
    AllowOrDenyRequest, AuthenticationRequest, ConsoleLogLevel, CreateNewWebViewRequest, Cursor,
    EmbedderControl, EmbedderControlId, InputEventId, InputEventResult, JSValue, LoadStatus,
    MediaSessionEvent, MediaSessionPlaybackState, NavigationRequest, Notification,
    PermissionFeature, PermissionRequest, WebResourceLoad, WebResourceResponse, WebView,
    WebViewDelegate, WebViewId,
};
use url::Url;

use crate::browser::FormAnswer;
use crate::cookies::Visited;
use crate::{file_names, screenshot};

/// How the lines begin that `downloads.js` writes. A name and an address follow.
const SAVE_LINE: &str = "rustyweb-save\n";

pub enum PageEvent {
    /// The title changed.
    Changed,
    /// The address of the link under the mouse changed.
    Status,
    Loading(bool),
    Navigated,
    Favicon,
    FrameReady,
    Cursor,
    Fullscreen(bool),
    Playing(bool),
    ShowControl(Box<EmbedderControl>),
    HideControl(EmbedderControlId),
    OpenPage(CreateNewWebViewRequest),
    AskToLeave(AllowOrDenyRequest),
    Closed,
    Crashed,
    /// The answer to whether a tab can sleep without losing anything.
    CanSleep(bool),
    /// A step of the screenshot with this serial number is done.
    Capture(u64, screenshot::Answer),
    /// The page was about to go to an address that is probably a file.
    File {
        url: Url,
        referrer: Option<Url>,
    },
    /// The user or a script followed a link with the `download` attribute.
    Save {
        url: Url,
        name: String,
    },
    /// The page has no title, so it could be one that says that Servo cannot show a file.
    Untitled,
    /// Servo cannot show what is at this address, which the page has.
    CannotShow(Url),
    Form(FormAnswer),
    /// The page asks for another address, which can be the next step of a redirect.
    Asked {
        url: Url,
        redirected: bool,
    },
    /// The page leads to something that is not on the web, such as an email address.
    NotOnWeb(Url),
    /// A new page has begun to arrive.
    Started,
    /// There is a new page after the one that was open, so what came after that one is gone.
    WentOn,
    /// The page has dealt with the input that [`PageEvents::await_input`] named.
    InputHandled,
    /// What the search in the page says. `None` if the page could not run it.
    Found(Option<JSValue>),
    /// Whether the page loses nothing if the user leaves it.
    MayLeave(bool),
    SignIn(AuthenticationRequest),
    AskPermission(PermissionRequest, Asker),
    Notification {
        title: String,
        body: String,
    },
}

/// Collects what the pages report. Servo calls this in the middle of its own work, so the browser
/// reacts afterwards, in `Browser::update`.
#[derive(Default)]
pub struct PageEvents {
    queue: RefCell<Vec<(WebView, PageEvent)>>,
    /// Addresses that look like files, but the website said that they are pages.
    pages: RefCell<HashSet<Url>>,
    /// The pages that are answers to a form. Asking for one again would not send the form.
    posted: RefCell<HashSet<WebViewId>>,
    /// The pages that are files on this computer. Only these can lead to other such files, or show
    /// them: Servo itself lets every website do that.
    local: RefCell<HashSet<WebViewId>>,
    histories: RefCell<HashMap<WebViewId, History>>,
    awaited: Cell<Option<InputEventId>>,
    /// The websites that pages have loaded something from since the cookies were last saved.
    pub visited: RefCell<Visited>,
}

impl PageEvents {
    pub fn push(&self, page: WebView, event: PageEvent) {
        self.queue.borrow_mut().push((page, event));
    }

    pub fn take(&self) -> Vec<(WebView, PageEvent)> {
        self.queue.take()
    }

    /// Reports when the page has dealt with this input. Only the last one counts.
    pub fn await_input(&self, input: InputEventId) {
        self.awaited.set(Some(input));
    }

    /// From now on, loads this address like any other page.
    pub fn is_page(&self, url: Url) {
        self.pages.borrow_mut().insert(url);
    }

    pub fn was_posted(&self, page: WebViewId) -> bool {
        self.posted.borrow().contains(&page)
    }

    pub fn is_local(&self, page: WebViewId) -> bool {
        self.local.borrow().contains(&page)
    }

    pub fn set_local(&self, page: WebViewId, is_local: bool) {
        if is_local {
            self.local.borrow_mut().insert(page);
        } else {
            self.local.borrow_mut().remove(&page);
        }
    }

    /// Remembers whether a page is a file. An empty page has the rights of the one that opened it.
    fn arrives_at(&self, page: WebViewId, url: &Url) {
        if url.scheme() != "about" {
            self.set_local(page, url.scheme() == "file");
        }
    }

    pub fn forget(&self, page: WebViewId) {
        self.posted.borrow_mut().remove(&page);
        self.local.borrow_mut().remove(&page);
        self.histories.borrow_mut().remove(&page);
    }

    /// Forgets and returns where this page has been.
    pub fn take_history(&self, page: WebViewId) -> History {
        self.histories
            .borrow_mut()
            .remove(&page)
            .unwrap_or_default()
    }
}

/// Where a page has been, and where it can go forward to.
#[derive(Debug, Default)]
pub struct History {
    pub pages: Vec<Url>,
    /// The one that is open.
    pub current: usize,
}

impl History {
    /// Whether a new page came after the one that was open, and not one from before.
    fn has_grown_from(&self, old: &Self) -> bool {
        // Servo starts with an empty page, which is no place to go on from.
        let is_first = (old.pages.iter()).all(|url| url.scheme() == "about");
        !is_first
            && self.current == old.current + 1
            && self.pages.len() == self.current + 1
            && self.pages.last() != old.pages.get(self.current)
    }
}

/// Whether Servo knows what to do with this kind of address.
fn can_open(url: &Url) -> bool {
    const SCHEMES: [&str; 7] = [
        "http",
        "https",
        "file",
        "data",
        "blob",
        "about",
        "javascript",
    ];
    SCHEMES.contains(&url.scheme())
}

impl WebViewDelegate for PageEvents {
    fn notify_new_frame_ready(&self, page: WebView) {
        self.push(page, PageEvent::FrameReady);
    }

    fn notify_url_changed(&self, page: WebView, url: Url) {
        self.arrives_at(page.id(), &url);
        self.push(page, PageEvent::Navigated);
    }

    fn notify_history_changed(&self, page: WebView, pages: Vec<Url>, current: usize) {
        let new = History { pages, current };
        let mut histories = self.histories.borrow_mut();
        let has_grown = histories
            .get(&page.id())
            .is_some_and(|old| new.has_grown_from(old));
        histories.insert(page.id(), new);
        if has_grown {
            drop(histories);
            self.push(page, PageEvent::WentOn);
        }
    }

    /// Servo asks this for links and scripts, but not for addresses from the user.
    fn request_navigation(&self, page: WebView, request: NavigationRequest) {
        if !can_open(&request.url) {
            // Servo would replace the page with one about an error.
            self.push(page, PageEvent::NotOnWeb(request.url.clone()));
            request.deny();
        } else if request.url.scheme() == "file" && !self.is_local(page.id()) {
            request.deny();
        } else {
            request.allow();
        }
    }

    fn notify_load_status_changed(&self, page: WebView, status: LoadStatus) {
        let loading = matches!(status, LoadStatus::Started | LoadStatus::HeadParsed);
        // Servo leaves out the first of the three steps when a page loads again.
        if status != LoadStatus::Complete {
            self.push(page.clone(), PageEvent::Started);
        }
        if status != LoadStatus::Started && page.page_title().is_none_or(|title| title.is_empty()) {
            self.push(page.clone(), PageEvent::Untitled);
        }
        self.push(page, PageEvent::Loading(loading));
    }

    /// Servo calls this before every request, and the answer decides what the page gets.
    fn load_web_resource(&self, page: WebView, load: WebResourceLoad) {
        let request = load.request();
        let url = request.url.as_url().clone();
        self.visited.borrow_mut().add(&url);
        if !request.is_for_main_frame {
            if url.scheme() == "file" && !self.is_local(page.id()) {
                // Not `cancel`, after which a page with such a frame would load forever.
                let refusal = WebResourceResponse::new(url).status_code(StatusCode::FORBIDDEN);
                load.intercept(refusal).finish();
            }
            return;
        }
        let redirected = request.is_redirect;
        if request.method != Method::GET {
            self.posted.borrow_mut().insert(page.id());
            self.arrives_at(page.id(), &url);
            self.push(page, PageEvent::Asked { url, redirected });
            return;
        }
        self.posted.borrow_mut().remove(&page.id());
        let is_file = file_names::is_file(&url) || file_names::may_be_file(&url);
        if !is_file || self.pages.borrow().contains(&url) {
            // The parts of the new page load before Servo reports its address.
            self.arrives_at(page.id(), &url);
            self.push(page, PageEvent::Asked { url, redirected });
            return;
        }
        let referrer = request.referrer_url.clone().map(|url| url.into_url());
        // After an empty answer with this status, the page stays where it is.
        let nothing = WebResourceResponse::new(url.clone()).status_code(StatusCode::NO_CONTENT);
        load.intercept(nothing).finish();
        self.push(page, PageEvent::File { url, referrer });
    }

    fn show_console_message(&self, page: WebView, _: ConsoleLogLevel, message: String) {
        if let Some(line) = message.strip_prefix(SAVE_LINE)
            && let Some((name, url)) = line.split_once('\n')
            && let Ok(url) = Url::parse(url)
        {
            let name = name.to_owned();
            self.push(page, PageEvent::Save { url, name });
        }
    }

    fn notify_input_event_handled(&self, page: WebView, input: InputEventId, _: InputEventResult) {
        if self.awaited.get() == Some(input) {
            self.awaited.set(None);
            self.push(page, PageEvent::InputHandled);
        }
    }

    fn notify_page_title_changed(&self, page: WebView, _: Option<String>) {
        self.push(page, PageEvent::Changed);
    }

    fn notify_status_text_changed(&self, page: WebView, _: Option<String>) {
        self.push(page, PageEvent::Status);
    }

    fn notify_favicon_changed(&self, page: WebView) {
        self.push(page, PageEvent::Favicon);
    }

    fn notify_cursor_changed(&self, page: WebView, _: Cursor) {
        self.push(page, PageEvent::Cursor);
    }

    fn notify_fullscreen_state_changed(&self, page: WebView, fullscreen: bool) {
        self.push(page, PageEvent::Fullscreen(fullscreen));
    }

    fn notify_media_session_event(&self, page: WebView, event: MediaSessionEvent) {
        if let MediaSessionEvent::PlaybackStateChange(state) = event {
            let playing = matches!(state, MediaSessionPlaybackState::Playing);
            self.push(page, PageEvent::Playing(playing));
        }
    }

    fn show_embedder_control(&self, page: WebView, control: EmbedderControl) {
        self.push(page, PageEvent::ShowControl(Box::new(control)));
    }

    fn hide_embedder_control(&self, page: WebView, id: EmbedderControlId) {
        self.push(page, PageEvent::HideControl(id));
    }

    fn request_create_new(&self, page: WebView, request: CreateNewWebViewRequest) {
        self.push(page, PageEvent::OpenPage(request));
    }

    fn request_unload(&self, page: WebView, request: AllowOrDenyRequest) {
        self.push(page, PageEvent::AskToLeave(request));
    }

    fn request_authentication(&self, page: WebView, request: AuthenticationRequest) {
        self.push(page, PageEvent::SignIn(request));
    }

    /// Servo has a switch for the others, and they are off: this build has nothing that could tell
    /// where the user is, or keep the screen on.
    fn request_permission(&self, page: WebView, request: PermissionRequest) {
        let feature = request.feature();
        let asker = questions::asker(page.id().to_string(), format!("{feature:?}"));
        match (feature, asker) {
            (
                PermissionFeature::Notifications
                | PermissionFeature::Camera
                | PermissionFeature::Microphone,
                Some(asker),
            ) => self.push(page, PageEvent::AskPermission(request, asker)),
            _ => request.deny(),
        }
    }

    fn show_notification(&self, page: WebView, notification: Notification) {
        let Notification { title, body, .. } = notification;
        self.push(page, PageEvent::Notification { title, body });
    }

    fn notify_closed(&self, page: WebView) {
        self.push(page, PageEvent::Closed);
    }

    fn notify_crashed(&self, page: WebView, _: String, _: Option<String>) {
        self.push(page, PageEvent::Crashed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_page_is_told_from_a_step() {
        let history = |names: &str, current| History {
            pages: (names.chars())
                .map(|name| Url::parse(&format!("https://{name}.example/")).unwrap())
                .collect(),
            current,
        };
        let grown = |new: History, old: History| new.has_grown_from(&old);
        assert!(grown(history("ab", 1), history("a", 0)));
        assert!(grown(history("ac", 1), history("abd", 0)));
        assert!(!grown(history("ab", 0), history("ab", 1)));
        assert!(!grown(history("ab", 1), history("ab", 0)));
        assert!(!grown(history("b", 0), history("a", 0)));
        let blank = History {
            pages: vec![Url::parse("about:blank").unwrap()],
            current: 0,
        };
        assert!(!grown(history("ab", 1), blank));
    }
}
