//! The browser window: tabs and a toolbar drawn with egui, above a page drawn by Servo.

mod find;
mod leave;
mod options;
mod passwords;
mod requests;

use std::collections::HashSet;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use dpi::{LogicalSize, PhysicalPosition, PhysicalSize};
use egui::{ColorImage, Order, PaintCallback, Popup as EguiPopup, Pos2, Ui};
use egui_glow::{CallbackFn, EguiGlow};
use euclid::{Point2D, Rect, Scale, Size2D};
use rustyweb_media::live::{self, InUse};
use servo::user_contents::{UserScript, UserStyleSheet};
use servo::{
    CompositionEvent, CompositionState, CookieSource, DeviceIntRect, DevicePoint, EmbedderControl,
    EmbedderControlId, EventLoopWaker, Image, ImeEvent, InputEvent, InputEventId, JSValue,
    KeyboardEvent, MouseButton as PageMouseButton, MouseButtonAction, MouseButtonEvent,
    MouseLeftViewportEvent, MouseMoveEvent, OffscreenRenderingContext, Opts, PixelFormat,
    Preferences, RenderingContext, RgbaImage, Servo, ServoBuilder, StorageType, Theme, TouchEvent,
    TouchEventType, TouchId, TouchPointerType, UserContentManager, WebView, WebViewBuilder,
    WebViewId, WheelDelta, WheelEvent, WheelMode, WindowRenderingContext,
};
use url::Url;
use winit::event::{
    ElementState, Ime, KeyEvent, MouseButton, MouseScrollDelta, Touch, TouchPhase, WindowEvent,
};
use winit::event_loop::{ActiveEventLoop, ControlFlow};
use winit::keyboard::{Key as WinitKey, ModifiersState, NamedKey, PhysicalKey};
use winit::raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use winit::window::{Icon, Window, WindowAttributes};

use self::passwords::Passwords;
pub use self::passwords::{FormAnswer, VaultReport};
use crate::clipboard::PageClipboard;
use crate::command::{self, Command, Zoom};
use crate::cookies::CookieKeeper;
use crate::downloads::{Downloads, Source, State, Traveller, Verdict};
use crate::events::{History, PageEvent, PageEvents};
use crate::fetch::{Network, Place, Update};
use crate::files::FileDialogs;
use crate::memory::Tidy;
use crate::panels::{self, Dialog, HISTORY_LIMIT, HistoryPanel, Notice};
use crate::popup::{Popup, TabGate};
use crate::reports::{Report, Reports};
use crate::screenshot::{self, Capture, Progress, Shot};
use crate::settings::{Settings, SettingsPanel};
use crate::store::{self, Bookmark, ClearRange, Store};
use crate::tabs::{Tab, TabId, Tabs};
use crate::toolbar::{PageState, Toolbar};
use crate::vault_panel::VaultCommand;
use crate::{
    address, autofill, bookmarks_bar, databases, downloads, downloads_panel, file_names, input,
    tab_strip, theme,
};

use self::find::Finder;
use self::leave::{Leave, Leaving, site_name};
use self::options::home_url;
pub use self::requests::Answers;

const APP_NAME: &str = "RustyWeb";
const ICON: &[u8] = include_bytes!("../assets/icon.png");
/// Tells the browser about links to downloads.
const PAGE_SCRIPT: &str = include_str!("downloads.js");
/// Shows on the page which file the user has chosen.
const FILE_SCRIPT: &str = include_str!("uploads.js");
/// Makes a page of its own for a video or sound that is opened by its address.
const MEDIA_SCRIPT: &str = include_str!("media_page.js");
const HOME_PAGE: &str = include_str!("home.html");
/// Explains the errors that Servo shows instead of a page. These are the titles that it uses.
const ERROR_PAGE: &str = include_str!("error_page.js");
const ERROR_TITLES: [&str; 2] = ["Error loading page", "Certificate error"];
/// How the start page is written in the saved session.
const HOME_IN_SESSION: &str = "about:newtab";
/// How far one notch of a mouse wheel scrolls, in pixels. Servo's own shell uses the same value.
const WHEEL_LINE: f64 = 76.0;
/// Most pages are made for light colours and do not say so. Servo gives such a page light text when
/// the system is dark, but still a white background, so the text would be invisible. This rule is
/// weaker than those of the page, so pages that do support dark colours keep them.
///
/// The selection also shows what was found in the page, so it must stand out on every background.
/// Servo keeps the color of the text, which stays readable if the background shines through.
const PAGE_STYLE: &str = ":root { color-scheme: light; }
    ::selection { background: rgba(255, 140, 0, 0.5); }";
/// How long changes to the tabs wait before they are saved, so that several are saved together.
const SESSION_DELAY: Duration = Duration::from_secs(2);
/// When a page opens, its address, title and loading state change one by one in no fixed order.
/// After this time without changes, they belong together and the history can have the title.
const TITLE_DELAY: Duration = Duration::from_millis(500);
/// How long the text cursor blinks after the last input, like in Windows.
const BLINK_TIME: Duration = Duration::from_secs(5);
/// How often the progress of downloads is drawn.
const PROGRESS_STEP: Duration = Duration::from_millis(400);
/// If this file exists in the profile, the user has hidden the bookmarks bar.
const BAR_HIDDEN_FILE: &str = "bookmarks-bar-hidden";
/// This file is in the profile while it is not certain that the restored page works.
const RESTORING_FILE: &str = "restoring";
/// If the browser runs for this long, the restored page did not crash it.
const RESTORED_AFTER: Duration = Duration::from_secs(10);
/// A second click on the same bookmark within this time is the end of a double click.
const DOUBLE_CLICK: Duration = Duration::from_secs(1);

/// Finds out if a page would lose something by going to sleep: a playing video or sound, or text
/// that the user typed.
const CAN_SLEEP: &str = r"(() => {
    for (const media of document.querySelectorAll('audio, video'))
        if (!media.paused && !media.ended) return false;
    if (document.activeElement?.isContentEditable) return false;
    for (const field of document.querySelectorAll('input, textarea')) {
        if (field.type === 'hidden') continue;
        if (field.type === 'checkbox' || field.type === 'radio') {
            if (field.checked !== field.defaultChecked) return false;
        } else if (field.value !== field.defaultValue) return false;
    }
    return true;
})()";

/// Gives the type and the address of a page that may be a file which the browser cannot show. Servo
/// then shows its own text instead, tables as text without lines, and a player for all video.
const CANNOT_SHOW: &str = r"
    /^(audio|video)\/|^text\/csv$/.test(document.contentType)
        || /^Unknown content type \(\S*\)\.$/.test(document.body?.textContent)
        ? `${document.contentType} ${location.href}` : null
";

// The fields are dropped in this order: pages must go before Servo, and the window must outlive the
// rendering contexts that draw to it.
pub struct Browser {
    popups: Vec<Popup>,
    tab_gate: TabGate,
    files: FileDialogs,
    capture: Option<Capture>,
    tabs: Tabs,
    events: Rc<PageEvents>,
    reports: Reports,
    downloads: Downloads,
    downloads_open: bool,
    passwords: Passwords,
    store: Store,
    /// A copy of what is in the store, so that drawing does not need to ask for it.
    bookmarks: Vec<Bookmark>,
    bookmarks_bar: bool,
    egui: EguiGlow,
    toolbar: Toolbar,
    history: Option<HistoryPanel>,
    dialog: Option<Dialog>,
    notice: Option<Notice>,
    settings: Settings,
    settings_panel: Option<SettingsPanel>,
    finder: Finder,
    /// What the user wants to do as soon as the pages agree to be left.
    leaving: Option<Leaving>,
    answers: Answers,
    clipboard: Rc<PageClipboard>,
    cookies: CookieKeeper,
    tidy: Tidy,
    /// The address of the link under the mouse.
    link: Option<String>,
    /// Where the page is drawn, in egui points.
    page_rect: egui::Rect,
    /// Whether the page changed since it was last painted.
    page_changed: bool,
    /// Whether to scroll the row of tabs to the active one.
    reveal_tab: bool,
    /// Whether the keyboard belongs to the page rather than to the toolbar.
    page_focused: bool,
    /// The mouse buttons that went down on the page and have not come up yet.
    page_buttons: HashSet<MouseButton>,
    page_touches: HashSet<u64>,
    /// The keys that went down on the page and have not come up yet.
    page_keys: HashSet<PhysicalKey>,
    /// The modifier keys that went down while the user typed a password into the browser itself.
    secret_keys: HashSet<PhysicalKey>,
    /// Whether the last click asked for a link to open in the background.
    background_click: bool,
    /// The last click, until it is repeated to open a list, see [`Browser::reopen_select`].
    repeatable_click: Option<PhysicalPosition<f64>>,
    /// The text field on the page that takes input method (IME) text, and where it is. The page
    /// keeps it while the user is in the toolbar.
    ime_field: Option<(EmbedderControlId, DeviceIntRect)>,
    /// Whether the input method is on for the page. egui turns it on and off for the toolbar.
    page_ime: bool,
    /// Whether the page fills the screen because it asked for that.
    fullscreen: bool,
    /// Whether the user made the window fill the screen.
    window_fullscreen: bool,
    /// How far the tabs and the toolbar reach down over the page in full screen, in pixels. If they
    /// are away, this is the strip that brings them back.
    bars: f32,
    bars_shown: bool,
    minimized: bool,
    /// Whether other windows cover this one.
    covered: bool,
    mouse: PhysicalPosition<f64>,
    /// The last mouse movement, if it was over the page and egui does not know about it yet.
    unseen_move: Option<WindowEvent>,
    /// Scrolling with Ctrl that did not add up to a zoom step yet.
    zoom_scroll: f64,
    modifiers: ModifiersState,
    captures: u64,
    save_session_at: Option<Instant>,
    save_titles_at: Option<Instant>,
    restored_at: Option<Instant>,
    /// When the text cursor of the toolbar stops blinking, which would otherwise redraw the window
    /// twice a second for as long as nothing happens.
    blink_until: Instant,
    blinking: bool,
    repaint_at: Arc<Mutex<Option<Instant>>>,
    home_url: Url,
    /// Those from before the user chose another web search.
    old_home_urls: Vec<Url>,
    profile: PathBuf,
    waker: Box<dyn EventLoopWaker>,
    /// The cameras and microphones that the toolbar shows.
    in_use: InUse,
    user_content: Rc<UserContentManager>,
    servo: Servo,
    /// Goes after Servo, which writes the file when it exits.
    _sign_in_file: SignInFile,
    page_context: Rc<OffscreenRenderingContext>,
    window_context: Rc<WindowRenderingContext>,
    window: Window,
}

impl Browser {
    pub fn new(
        event_loop: &ActiveEventLoop,
        waker: Box<dyn EventLoopWaker>,
        start_address: &str,
    ) -> Self {
        let attributes = Window::default_attributes()
            .with_title(APP_NAME)
            .with_inner_size(LogicalSize::new(1200, 800))
            .with_min_inner_size(LogicalSize::new(400, 300));
        let window = event_loop
            .create_window(with_icon(attributes))
            .expect("could not create the window");

        let window_context = Rc::new(
            WindowRenderingContext::new(
                event_loop.display_handle().expect("no display handle"),
                window.window_handle().expect("no window handle"),
                window.inner_size(),
            )
            .expect("could not start graphics for the window"),
        );
        let page_context = Rc::new(window_context.offscreen_context(window.inner_size()));
        make_current(&page_context);

        let egui = EguiGlow::new(event_loop, page_context.glow_gl_api(), None, None, false);
        theme::apply(&egui.egui_ctx);
        if system_theme(&window) == Theme::Dark {
            egui.egui_ctx
                .options_mut(|options| options.fallback_theme = egui::Theme::Dark);
        }
        // egui asks for this when it wants to draw again later, for example to blink a cursor.
        let repaint_at = Arc::new(Mutex::new(None));
        let earliest = repaint_at.clone();
        egui.egui_ctx.set_request_repaint_callback(move |info| {
            if let Some(time) = Instant::now().checked_add(info.delay) {
                let mut earliest = earliest.lock().expect("nothing panics with this lock");
                *earliest = Some(earliest.map_or(time, |other: Instant| other.min(time)));
            }
        });

        let profile = store::profile_dir();
        // Servo keeps cookies and the storage of websites here.
        let engine_dir = profile.join("engine");
        if let Err(error) = std::fs::create_dir_all(&engine_dir) {
            eprintln!("could not create {}: {error}", engine_dir.display());
        }
        let mut notice = None;
        let store = Store::open(&profile).unwrap_or_else(|error| {
            notice = Some(Notice::lasting(format!(
                "Bookmarks, history and open tabs are not being saved: {error}"
            )));
            Store::in_memory()
        });
        let sign_in_file = SignInFile::new(engine_dir.join("auth_cache.json"));
        let settings = Settings::load(&profile);
        let preferences = preferences();
        let network = Network::new(&preferences);

        let servo = ServoBuilder::default()
            .opts(Opts {
                config_dir: Some(engine_dir),
                // A page whose thread fails is only that page's problem.
                hard_fail: false,
                ..Opts::default()
            })
            .preferences(preferences)
            .event_loop_waker(waker.clone())
            .build();
        servo.setup_logging();
        report_panics();
        let own_waker = waker.clone();
        live::on_use_change(move || own_waker.wake());
        let cookies = CookieKeeper::start(&profile, servo.site_data_manager());
        let user_content = Rc::new(UserContentManager::new(&servo));
        let style_url = Url::parse("about:blank").expect("the URL is valid");
        let style = UserStyleSheet::new(PAGE_STYLE.to_owned(), style_url);
        user_content.add_stylesheet(Rc::new(style));
        for script in [
            autofill::MARK_SCRIPT,
            PAGE_SCRIPT,
            FILE_SCRIPT,
            MEDIA_SCRIPT,
        ] {
            user_content.add_script(Rc::new(UserScript::new(script.to_owned(), None)));
        }

        let mut browser = Self {
            popups: Vec::new(),
            tab_gate: TabGate::default(),
            files: FileDialogs::default(),
            capture: None,
            tabs: Tabs::default(),
            events: Rc::default(),
            reports: Reports::default(),
            downloads: Downloads::new(network),
            downloads_open: false,
            passwords: Passwords::new(&profile),
            bookmarks: store.bookmarks(),
            bookmarks_bar: !profile.join(BAR_HIDDEN_FILE).exists(),
            store,
            egui,
            toolbar: Toolbar::default(),
            history: None,
            dialog: None,
            notice,
            home_url: home_url(settings.search()),
            old_home_urls: Vec::new(),
            settings,
            settings_panel: None,
            finder: Finder::default(),
            leaving: None,
            answers: Answers::default(),
            clipboard: Rc::default(),
            cookies,
            tidy: Tidy::default(),
            link: None,
            page_rect: egui::Rect::ZERO,
            page_changed: true,
            reveal_tab: true,
            page_focused: true,
            page_buttons: HashSet::new(),
            page_touches: HashSet::new(),
            page_keys: HashSet::new(),
            secret_keys: HashSet::new(),
            background_click: false,
            repeatable_click: None,
            ime_field: None,
            page_ime: false,
            fullscreen: false,
            window_fullscreen: false,
            bars: 0.0,
            bars_shown: true,
            minimized: false,
            covered: false,
            mouse: PhysicalPosition::default(),
            unseen_move: None,
            zoom_scroll: 0.0,
            modifiers: ModifiersState::empty(),
            captures: 0,
            save_session_at: None,
            save_titles_at: None,
            restored_at: None,
            blink_until: Instant::now(),
            blinking: true,
            repaint_at,
            profile,
            in_use: InUse::default(),
            waker,
            user_content,
            servo,
            _sign_in_file: sign_in_file,
            page_context,
            window_context,
            window,
        };
        browser.apply_settings();
        if browser.settings.restore_tabs {
            browser.restore_session();
        }
        if let Some(url) = address::to_url(start_address, browser.settings.search()) {
            let id = browser.tabs.add(Tab::going_to(url));
            browser.tabs.select(id);
        } else if browser.tabs.is_empty() {
            let tab = browser.new_tab();
            browser.tabs.add(tab);
        }
        browser.show_active_tab();
        browser
    }

    pub fn is_closing(&self, event_loop: &ActiveEventLoop) -> bool {
        self.tabs.is_empty() || event_loop.exiting()
    }

    /// Opens an address from the command line of a second browser, and shows this window.
    pub fn open_from_outside(&mut self, address: &str) {
        if let Some(url) = address::to_url(address, self.settings.search()) {
            self.leave_fullscreen();
            self.downloads.gate.user_acted();
            let id = self.tabs.add(Tab::going_to(url));
            self.select_tab(id);
        }
        self.show_window();
    }

    fn show_window(&self) {
        self.window.set_minimized(false);
        self.window.focus_window();
        self.window.request_redraw();
    }

    /// Brings back the tabs of the last session. Only the active one loads now.
    fn restore_session(&mut self) {
        let (urls, active) = self.store.session();
        for url in urls {
            let mut tab = Tab::new(Url::parse(&url).ok().filter(|_| url != HOME_IN_SESSION));
            // The session has no titles, but the history does.
            let visits = self.store.history(&url, 10);
            if let Some(visit) = visits.into_iter().find(|visit| visit.url == url) {
                tab.title = visit.title;
            }
            self.tabs.add(tab);
        }
        if self.tabs.is_empty() {
            return;
        }
        self.tabs.select(self.tabs.at(active));

        let marker = self.profile.join(RESTORING_FILE);
        if marker.exists() {
            // The last start ended right here. Opening the same page could go on like that forever.
            let id = self.tabs.add(Tab::new(None));
            self.tabs.select(id);
            self.notice = Some(Notice::lasting(
                "RustyWeb stopped right after its last start. Your tabs are here, but they load \
                 only when you select them.",
            ));
        }
        if let Err(error) = std::fs::write(marker, "") {
            eprintln!("could not note that the tabs are being restored: {error}");
        }
        self.restored_at = Some(Instant::now() + RESTORED_AFTER);
    }

    fn restored(&mut self) {
        if self.restored_at.take().is_some() {
            let _ = std::fs::remove_file(self.profile.join(RESTORING_FILE));
        }
    }

    fn save_session(&mut self) {
        self.save_session_at = None;
        self.save_titles();
        let urls: Vec<String> = self
            .tabs
            .iter()
            .map(|tab| match tab.address() {
                Some(url) => url.to_string(),
                None => HOME_IN_SESSION.to_owned(),
            })
            .collect();
        let place = self.tabs.active_place();
        // A window with nothing in it is not worth restoring.
        if urls.iter().all(|url| url == HOME_IN_SESSION) {
            self.store.save_session(&[], 0);
        } else {
            self.store.save_session(&urls, place);
        }
    }

    fn save_titles(&mut self) {
        self.save_titles_at = None;
        for tab in self.tabs.iter_mut().filter(|tab| tab.title_unsaved) {
            tab.title_unsaved = false;
            let title = tab.page.as_ref().and_then(WebView::page_title);
            if let Some(url) = &tab.url
                && let Some(title) = title.filter(|title| !title.is_empty())
            {
                self.store.set_title(url.as_str(), &title);
            }
        }
        self.refresh_history();
    }

    fn save_session_soon(&mut self) {
        self.save_session_at
            .get_or_insert_with(|| Instant::now() + SESSION_DELAY);
    }

    /// The page on screen.
    fn page(&self) -> &WebView {
        self.tabs
            .active()
            .page
            .as_ref()
            .expect("the active tab always has a page")
    }

    fn build_page(&self, builder: WebViewBuilder) -> WebView {
        let page = builder
            .hidpi_scale_factor(Scale::new(self.window.scale_factor() as f32))
            .delegate(self.events.clone())
            .clipboard_delegate(self.clipboard.clone())
            .user_content_manager(self.user_content.clone())
            .build();
        page.notify_theme_change(self.theme());
        page
    }

    /// Shows the page of the active tab and hides all others, which makes Servo slow them down.
    fn show_active_tab(&mut self) {
        if self.tabs.active().page.is_none() {
            let url = self.tabs.active().address().cloned();
            let builder = WebViewBuilder::new(&self.servo, self.page_context.clone())
                .url(url.unwrap_or_else(|| self.home_url.clone()));
            let page = self.build_page(builder);
            let tab = self.tabs.active_mut();
            page.set_page_zoom(tab.zoom);
            tab.loading = true;
            tab.page = Some(page);
        }
        for (place, tab) in self.tabs.iter().enumerate() {
            if let Some(page) = &tab.page
                && place != self.tabs.active_place()
            {
                page.set_focused(false);
                page.hide();
            }
        }
        self.page().show();
        self.page().set_focused(self.window.has_focus());

        // These belonged to the page that was on screen before.
        self.capture = None;
        self.page_buttons.clear();
        self.page_touches.clear();
        self.page_keys.clear();
        self.ime_field = None;
        self.link = None;
        self.forget_find();

        self.toolbar.stop_editing();
        if self.is_typing_secret() {
            // A page chooses when its tab closes, and the next one would get the rest.
        } else if self.tabs.active().address().is_none() {
            self.focus_address();
        } else {
            self.focus_page();
        }
        self.page_changed = true;
        self.reveal_tab = true;
        self.save_session_soon();
        self.update_title();
        self.window.request_redraw();
    }

    fn select_tab(&mut self, id: TabId) {
        if !self.tabs.is_active(id) {
            self.leave_fullscreen();
            self.tabs.select(id);
            self.show_active_tab();
        }
    }

    fn open_tab(&mut self, tab: Tab, background: bool) {
        let opener = self.tabs.active().id;
        let id = self.tabs.add_from(opener, tab);
        if background {
            self.load_in_background(id);
            self.save_session_soon();
            self.window.request_redraw();
        } else {
            self.select_tab(id);
        }
    }

    fn load_in_background(&mut self, id: TabId) {
        if let Some(tab) = self.tabs.get_mut(id)
            && tab.page.is_none()
        {
            let url = tab.address().unwrap_or(&self.home_url).clone();
            let builder = WebViewBuilder::new(&self.servo, self.page_context.clone()).url(url);
            let page = self.build_page(builder);
            page.set_focused(false);
            page.hide();
            if let Some(tab) = self.tabs.get_mut(id) {
                tab.loading = true;
                tab.page = Some(page);
            }
        }
    }

    /// Gives a tab a new page. One that never got anything to show, or that waits for a website,
    /// ignores further addresses.
    fn restart_tab(&mut self, id: TabId, url: Option<Url>) {
        let Some(tab) = self.tabs.get_mut(id) else {
            return;
        };
        let page = tab.page.take();
        if let Some(page) = &page {
            let next = url.as_ref().unwrap_or(&self.home_url);
            tab.keep_history(self.events.take_history(page.id()), Some(next));
        }
        tab.url = None;
        tab.title.clear();
        tab.favicon = None;
        tab.loading = false;
        tab.playing = false;
        tab.touched = false;
        tab.awaited = None;
        tab.unwanted = None;
        tab.leaving = None;
        tab.requested = url;
        if let Some(page) = &page {
            self.forget_page(page.id());
        }
        if self.tabs.is_active(id) {
            self.show_active_tab();
        } else {
            self.load_in_background(id);
        }
    }

    fn close_tab(&mut self, id: TabId, event_loop: &ActiveEventLoop) {
        if self.tabs.len() == 1 && self.tabs.is_active(id) && self.ask_to_stop(Some(id)) {
            return;
        }
        self.save_titles();
        let was_active = self.tabs.is_active(id);
        if was_active {
            self.leave_fullscreen();
            self.capture = None;
        }
        let Some(tab) = self.tabs.close(id) else {
            return;
        };
        if let Some(page) = &tab.page {
            self.forget_page(page.id());
        }
        drop(tab);
        self.tidy.soon();
        if self.tabs.is_empty() {
            self.save_session();
            event_loop.exit();
        } else if was_active {
            self.show_active_tab();
        } else {
            self.save_session_soon();
            self.window.request_redraw();
        }
    }

    /// The page may now do what it can only do for the user, such as open a tab.
    fn user_acted_on(&mut self, page: WebViewId) {
        self.tab_gate.user_acted(page, Instant::now());
        self.clipboard.user_acted(page);
    }

    /// This page goes away, and so does what it asked for.
    fn forget_page(&mut self, page: WebViewId) {
        self.popups.retain(|popup| popup.page != page);
        self.events.forget(page);
        self.passwords.forget_page(page);
    }

    /// Asks before downloads are lost, and returns whether there are any. `tab` is the one that
    /// closes, or `None` for the window.
    fn ask_to_stop(&mut self, tab: Option<TabId>) -> bool {
        let active = self.downloads.active();
        if active > 0 {
            self.leave_fullscreen();
            self.dialog = Some(Dialog::StopDownloads { active, tab });
            self.page_focused = false;
            self.show_window();
        }
        active > 0
    }

    fn close_window(&mut self, event_loop: &ActiveEventLoop) {
        if !self.ask_to_stop(None) {
            self.save_session();
            event_loop.exit();
        }
    }

    /// Saves the tabs and exits without a question, since the system does not wait for an answer.
    pub fn quit(&mut self, event_loop: &ActiveEventLoop) {
        if !self.is_closing(event_loop) {
            self.save_session();
        }
    }

    fn leave_fullscreen(&mut self) {
        if self.fullscreen {
            self.page().exit_fullscreen();
            self.fullscreen = false;
            self.update_fullscreen();
            // It says how to leave.
            self.notice = None;
        }
    }

    fn run(&mut self, command: Command, event_loop: &ActiveEventLoop) {
        if self.tabs.is_empty() {
            return;
        }
        if matches!(
            command,
            Command::Back
                | Command::Forward
                | Command::Reload
                | Command::Go(_)
                | Command::Open { .. }
        ) {
            self.downloads.gate.user_acted();
        }
        if matches!(
            command,
            Command::Back | Command::Forward | Command::Reload | Command::Go(_)
        ) {
            let page = self.page().id();
            self.downloads.forget_traveller(page);
        }
        match command {
            Command::Back => {
                if self.page().can_go_back() {
                    self.stop_waiting();
                    self.page().go_back(1);
                } else {
                    self.go_to_forgotten(Tab::step_back);
                }
            }
            Command::Forward => {
                if self.page().can_go_forward() {
                    self.stop_waiting();
                    self.page().go_forward(1);
                } else {
                    self.go_to_forgotten(Tab::step_forward);
                }
            }
            Command::Reload => {
                let tab = self.tabs.active_mut();
                tab.crashed = false;
                // Servo would do nothing until the website answers. A form must not be sent twice.
                let waits_for = tab.awaited.clone().or_else(|| tab.requested.clone());
                if let Some(url) = waits_for
                    && !self.events.was_posted(self.page().id())
                {
                    self.restart_tab(self.tabs.active().id, Some(url));
                } else {
                    self.page().reload();
                }
            }
            Command::Go(url) => self.ask_to_leave(Leave::Go(url), event_loop),
            Command::Home => {
                let url = self.settings.home.as_ref().unwrap_or(&self.home_url);
                self.ask_to_leave(Leave::Go(url.clone()), event_loop);
            }

            Command::NewTab => {
                let id = self.tabs.add(self.new_tab());
                self.select_tab(id);
                self.focus_address();
            }
            Command::Open { url, background } => {
                self.open_tab(Tab::going_to(url), background);
            }
            Command::SelectTab(id) => self.select_tab(id),
            Command::SelectPlace(place) => {
                if place == usize::MAX || place < self.tabs.len() {
                    self.select_tab(self.tabs.at(place));
                }
            }
            Command::NextTab => self.select_tab(self.tabs.neighbor(true)),
            Command::PreviousTab => self.select_tab(self.tabs.neighbor(false)),
            Command::MoveTab(id, place) => {
                self.tabs.move_to(id, place);
                self.save_session_soon();
            }
            Command::CloseTab(id) => self.ask_to_leave(Leave::Tab(id), event_loop),
            Command::CloseCurrentTab => {
                self.ask_to_leave(Leave::Tab(self.tabs.active().id), event_loop);
            }
            Command::AnswerLeave(leave) => self.answer_leave(leave, event_loop),
            Command::ReopenTab => {
                if let Some(id) = self.tabs.reopen() {
                    self.select_tab(id);
                }
            }

            Command::FocusAddress => self.focus_address(),
            Command::FocusPage => self.focus_page(),
            Command::ToggleBookmark => self.toggle_bookmark(),
            Command::ToggleBookmarksBar => self.toggle_bookmarks_bar(),
            Command::EditBookmark(id) => {
                let bookmark = self.bookmarks.iter().find(|bookmark| bookmark.id == id);
                self.dialog = bookmark.map(Dialog::edit);
                self.page_focused = false;
            }
            Command::RenameBookmark(id, title) => {
                self.store.rename_bookmark(id, &title);
                self.bookmarks = self.store.bookmarks();
            }
            Command::RemoveBookmark(id) => {
                self.store.remove_bookmark(id);
                self.bookmarks = self.store.bookmarks();
            }

            Command::ToggleHistory => {
                if self.history.is_none() {
                    self.close_panels();
                    let visits = self.store.history("", HISTORY_LIMIT);
                    self.history = Some(HistoryPanel::new(visits));
                    self.page_focused = false;
                } else {
                    self.history = None;
                    self.focus_page();
                }
            }
            Command::CloseHistory => {
                self.history = None;
                self.focus_page();
            }
            Command::SearchHistory => self.refresh_history(),
            Command::RemoveFromHistory(url) => {
                self.store.remove_history_url(&url);
                self.refresh_history();
            }
            Command::AskToClear => {
                self.dialog = Some(Dialog::clear());
                self.page_focused = false;
            }
            Command::Clear { range, site_data } => self.clear(range, site_data),

            Command::ToggleDownloads => {
                let was_open = self.downloads_open;
                self.close_panels();
                self.downloads_open = !was_open;
                self.downloads.news = false;
                if self.downloads_open {
                    // It would cover the list, which says the same.
                    self.notice = None;
                    self.page_focused = false;
                } else {
                    self.focus_page();
                }
            }
            Command::CloseDownloads => {
                self.downloads_open = false;
                self.focus_page();
            }
            Command::SaveAs(url) => self.save_as(url),
            Command::CancelDownload(id) => self.downloads.cancel(id),
            Command::RetryDownload(id) => {
                if let Some(old) = self.downloads.take(id) {
                    self.start_download(old.source, None);
                }
            }
            Command::OpenDownload(id) => {
                if let Some(path) = self.downloaded_file(id) {
                    if file_names::is_program(&downloads::file_name(&path)) {
                        self.dialog = Some(Dialog::OpenProgram(path));
                    } else {
                        self.run(Command::OpenFile(path), event_loop);
                    }
                }
            }
            Command::OpenFile(path) => {
                if let Err(error) = downloads::open(&path) {
                    self.notice = Some(Notice::new(format!("Could not open the file: {error}")));
                }
            }
            Command::ShowDownload(id) => {
                if let Some(path) = self.downloaded_file(id) {
                    self.run(Command::ShowFile(path), event_loop);
                }
            }
            Command::ClearDownloads => self.downloads.clear_finished(),
            Command::AnswerDownloads(allowed) => self.answer_downloads(allowed, event_loop),
            Command::StopAndClose(tab) => {
                self.downloads.stop();
                match tab {
                    Some(id) => self.close_tab(id, event_loop),
                    None => self.close_window(event_loop),
                }
            }

            Command::Vault(command) => {
                // Its panel comes where the search is.
                if matches!(
                    command,
                    VaultCommand::Toggle | VaultCommand::Key | VaultCommand::SaveSent
                ) {
                    self.forget_find();
                }
                self.vault_command(command);
            }

            Command::Screenshot(shot) => self.start_capture(shot),
            Command::ShowFile(path) => {
                if let Err(error) = screenshot::show_in_folder(&path) {
                    self.notice = Some(Notice::new(format!("Could not open the folder: {error}")));
                }
            }
            Command::Zoom(zoom) => self.zoom(zoom),

            Command::Find => self.open_find(),
            Command::FindNext(forward) => self.find_next(forward),
            Command::CloseFind => self.close_find(),
            Command::ToggleFullscreen => self.toggle_fullscreen(),
            Command::ToggleSettings => self.toggle_settings(),
            Command::CloseSettings => {
                self.settings_panel = None;
                self.focus_page();
            }
            Command::ChangeSettings(settings) => self.change_settings(*settings),
            Command::ImportBookmarks => self.import_bookmarks(),
            Command::ExportBookmarks => self.export_bookmarks(),
        }
        self.window.request_redraw();
    }

    /// Closes what is open at the right side of the page, where there is room for one thing.
    fn close_panels(&mut self) {
        self.history = None;
        self.downloads_open = false;
        self.settings_panel = None;
        self.passwords.close_panel();
        self.forget_find();
    }

    /// The user goes back or forward, and not where the page is on its way to. Servo cannot stop
    /// that, so [`Browser::navigated`] has to go back again when it arrives.
    fn stop_waiting(&mut self) {
        let tab = self.tabs.active_mut();
        tab.requested = None;
        if let Some(url) = tab.awaited.take() {
            tab.unwanted = Some(url);
        }
    }

    /// Goes to a page that Servo has forgotten, see [`Tab::earlier`]. `step` says which one.
    fn go_to_forgotten(&mut self, step: fn(&mut Tab, History) -> Option<Url>) {
        let history = self.events.take_history(self.page().id());
        let tab = self.tabs.active_mut();
        let Some(url) = step(tab, history) else {
            return;
        };
        let id = tab.id;
        let earlier = std::mem::take(&mut tab.earlier);
        self.restart_tab(id, Some(url).filter(|url| !self.is_home(url)));
        self.tabs.active_mut().earlier = earlier;
    }

    /// Loads an address in the current tab.
    fn go(&mut self, url: Url) {
        let tab = self.tabs.active();
        let is_again = tab.requested.as_ref() == Some(&url)
            && tab
                .went_at
                .is_some_and(|time| time.elapsed() < DOUBLE_CLICK);
        if is_again {
            return;
        }
        self.history = None;
        self.link = None;
        self.toolbar.stop_editing();
        self.focus_page();
        // The start page has no address to show.
        let requested = Some(url.clone()).filter(|url| !self.is_home(url));
        let tab = self.tabs.active_mut();
        tab.crashed = false;
        tab.went_at = Some(Instant::now());
        if tab.is_under_way() {
            let id = tab.id;
            self.restart_tab(id, requested);
            self.tabs.active_mut().later.clear();
            return;
        }
        tab.requested = requested;
        self.page().load(url);
    }

    fn zoom(&mut self, zoom: Zoom) {
        let level = zoom.apply(self.page().page_zoom());
        self.page().set_page_zoom(level);
        self.tabs.active_mut().zoom = level;
        self.notice = Some(Notice::brief(format!("Zoom {:.0}%", level * 100.0)));
    }

    fn toggle_bookmark(&mut self) {
        let tab = self.tabs.active();
        let Some(url) = tab.url.as_ref().map(Url::as_str) else {
            return;
        };
        if self.store.is_bookmarked(url) {
            self.store.remove_bookmark_url(url);
        } else {
            self.store.add_bookmark(tab.name(), url);
        }
        self.bookmarks = self.store.bookmarks();
    }

    fn toggle_bookmarks_bar(&mut self) {
        self.bookmarks_bar = !self.bookmarks_bar;
        let marker = self.profile.join(BAR_HIDDEN_FILE);
        let saved = if self.bookmarks_bar {
            std::fs::remove_file(marker)
        } else {
            std::fs::write(marker, "")
        };
        if let Err(error) = saved {
            eprintln!("could not save the choice for the bookmarks bar: {error}");
        }
    }

    fn refresh_history(&mut self) {
        if let Some(panel) = &mut self.history {
            panel.set_visits(self.store.history(&panel.search, HISTORY_LIMIT));
        }
    }

    fn clear(&mut self, range: ClearRange, site_data: bool) {
        self.store.clear_history(range);
        if range == ClearRange::Everything {
            self.tabs.forget_closed();
            self.downloads.clear_finished();
        }
        self.refresh_history();
        if site_data {
            let manager = self.servo.site_data_manager();
            manager.clear_cookies(None);
            let storage = StorageType::Local | StorageType::Session;
            let sites = manager.site_data(storage);
            let sites: Vec<String> = sites.iter().map(|site| site.name()).collect();
            let sites: Vec<&str> = sites.iter().map(String::as_str).collect();
            manager.clear_site_data(&sites, storage);
            self.servo.network_manager().clear_cache();
            // Servo rewrites this file only when it exits, so until then it has the old cookies.
            let _ = std::fs::remove_file(self.profile.join("engine/cookie_jar.json"));
            self.cookies.clear();
            self.answers.forget_sign_ins();
            if !databases::clear(&self.profile.join("engine/clientstorage")) {
                let text =
                    "Some data of websites could not be cleared. Close the tabs and try again.";
                self.notice = Some(Notice::new(text));
                return;
            }
        }
        self.notice = Some(Notice::new("Browsing data cleared"));
    }

    fn start_download(&mut self, source: Source, traveller: Option<Traveller>) {
        let place = Place::Folder(downloads::folder());
        let reporter = self.reports.reporter(self.waker.clone());
        self.downloads.start(source, traveller, place, reporter);
        self.window.request_redraw();
    }

    /// Saves a link or an image from the menu of the page on screen.
    fn save_as(&mut self, url: Url) {
        if url.scheme() == "blob" {
            // Only the page itself can read this. It then reports the contents.
            let script = format!("window[Symbol.for('rustyweb save')]('{url}', '')");
            self.page().evaluate_javascript(script, |_| {});
            return;
        }
        let dialog = rfd::FileDialog::new()
            .set_parent(&self.window)
            .set_directory(downloads::folder())
            .set_file_name(file_names::choose(None, &[&url], ""));
        let source = Source::new(url, self.page().url());
        let reporter = self.reports.reporter(self.waker.clone());
        self.downloads
            .start(source, None, Place::Ask(dialog), reporter);
    }

    /// Starts a download that a page or an address leads to, unless the page has to ask first.
    fn request_download(
        &mut self,
        page: &WebView,
        source: Source,
        maybe_page: bool,
        event_loop: &ActiveEventLoop,
    ) {
        let traveller = maybe_page.then(|| Traveller {
            page: page.id(),
            from: page.url(),
        });
        let site = source.page.as_ref().unwrap_or(&source.url);
        let site = site.host_str().unwrap_or("This page").to_owned();
        match self.downloads.gate.check(&site) {
            Verdict::Start => {
                if traveller.is_some()
                    && let Some(tab) = self.tabs.with_page(page.id())
                {
                    tab.loading = true;
                }
                self.start_download(source, traveller);
            }
            Verdict::Ask => {
                if self.downloads.ask(site, source, traveller.clone()) {
                    self.page_focused = false;
                } else {
                    self.stay(traveller, event_loop);
                }
            }
            Verdict::Refuse => self.stay(traveller, event_loop),
        }
    }

    fn answer_downloads(&mut self, allowed: bool, event_loop: &ActiveEventLoop) {
        let Some(question) = self.downloads.question.take() else {
            return;
        };
        self.downloads.gate.answer(question.site, allowed);
        for (source, traveller) in question.waiting {
            if allowed {
                self.start_download(source, traveller);
            } else {
                self.stay(traveller, event_loop);
            }
        }
        self.focus_page();
    }

    /// A tab was on its way to a file, so it stays where it is.
    fn stay(&mut self, traveller: Option<Traveller>, event_loop: &ActiveEventLoop) {
        let Some(traveller) = traveller else {
            return;
        };
        let Some(tab) = self.tabs.with_page(traveller.page) else {
            return;
        };
        let place = tab.page.as_ref().and_then(WebView::url);
        if place != traveller.from {
            return;
        }
        tab.loading = false;
        tab.requested = None;
        let is_blank = match place {
            None => true,
            Some(url) => tab.url.is_none() && url.as_str() == "about:blank",
        };
        if is_blank {
            let id = tab.id;
            self.discard_tab(id, event_loop);
        }
        self.window.request_redraw();
    }

    /// Closes a tab that was opened only for a file. The last tab becomes a start page instead.
    fn discard_tab(&mut self, id: TabId, event_loop: &ActiveEventLoop) {
        if self.tabs.len() > 1 {
            self.close_tab(id, event_loop);
            self.tabs.forget_last_closed();
        } else {
            self.restart_tab(id, None);
        }
    }

    fn update_download(&mut self, id: u64, update: Update, event_loop: &ActiveEventLoop) {
        match update {
            Update::Cookies { url, set, answer } => {
                let manager = self.servo.site_data_manager();
                for (url, cookie) in set {
                    if let Ok(cookie) = cookie::Cookie::parse(cookie) {
                        manager.set_cookie_for_url(url, cookie, None);
                    }
                }
                let cookies = manager.cookies_for_url(url.clone(), CookieSource::HTTP);
                let item = self.downloads.get_mut(id);
                let header = item.and_then(|item| item.cookie_header(&url, &cookies));
                // This fails only if the download was cancelled in the meantime.
                let _ = answer.send(header);
            }
            Update::Started { path, total } => {
                let Some(item) = self.downloads.get_mut(id) else {
                    return;
                };
                item.name = downloads::file_name(&path);
                item.path = path;
                item.total = total;
                if item.is_active() {
                    item.state = State::Running;
                }
                if !self.downloads_open {
                    let text = format!("Downloading {}", tab_strip::one_line(&item.name));
                    self.notice = Some(Notice::brief(text));
                }
                let traveller = item.traveller.take();
                self.stay(traveller, event_loop);
            }
            Update::Page(url) => {
                let item = self.downloads.take(id);
                self.events.is_page(url.clone());
                if let Some(traveller) = item.and_then(|item| item.traveller)
                    && let Some(tab) = self.tabs.with_page(traveller.page)
                    && let Some(page) = tab.page.clone()
                    // Otherwise the user has gone elsewhere since.
                    && page.url() == traveller.from
                {
                    if traveller.from.is_none() {
                        let id = tab.id;
                        self.restart_tab(id, Some(url));
                    } else {
                        // Without its address in the toolbar, since the old page is still there.
                        page.load(url);
                    }
                }
            }
            Update::Finished(result) => {
                let traveller = self
                    .downloads
                    .get_mut(id)
                    .and_then(|item| item.traveller.take());
                let finished = self.downloads.finished(id, result);
                // The list says the same, if it is open.
                if let Some(item) = finished
                    && !self.downloads_open
                {
                    let name = tab_strip::one_line(&item.name);
                    self.notice = Some(match &item.state {
                        State::Failed(error) => {
                            Notice::new(format!("Could not download {name}: {error}"))
                        }
                        _ => Notice::new(format!("Downloaded {name}"))
                            .with_action("Open folder", Command::ShowDownload(id)),
                    });
                }
                if self.downloads_open {
                    self.downloads.news = false;
                }
                self.stay(traveller, event_loop);
            }
        }
    }

    /// The path of a finished download, if the file is still there.
    fn downloaded_file(&mut self, id: u64) -> Option<PathBuf> {
        let path = self.downloads.get(id)?.path.clone();
        if path.exists() {
            return Some(path);
        }
        self.notice = Some(Notice::new("The file was moved or deleted"));
        None
    }

    fn start_capture(&mut self, shot: Shot) {
        self.captures += 1;
        // An earlier capture must first put the page back as it was.
        self.capture = None;
        self.capture = Some(Capture::start(
            self.page().clone(),
            shot,
            self.captures,
            self.events.clone(),
        ));
    }

    /// The picture that the page last drew.
    fn picture_on_screen(&self) -> Option<RgbaImage> {
        make_current(&self.page_context);
        let size = self.page_context.size();
        let size = Size2D::new(size.width as i32, size.height as i32);
        self.page_context.read_to_image(size.into())
    }

    fn capture_progress(&mut self, progress: Progress) {
        let image = match progress {
            Progress::Waiting => return,
            Progress::Done(image) => image,
            Progress::Failed => {
                self.capture = None;
                self.notice = Some(Notice::new("Could not take a screenshot of this page"));
                self.window.request_redraw();
                return;
            }
        };
        let Some(capture) = self.capture.take() else {
            return;
        };
        if capture.shot == Shot::CopyVisible {
            let size = [image.width() as usize, image.height() as usize];
            let image = ColorImage::from_rgba_unmultiplied(size, image.as_raw());
            self.egui.egui_ctx.copy_image(image);
            self.notice = Some(Notice::new("Screenshot copied to the clipboard"));
        } else {
            self.reports.run(self.waker.clone(), move || {
                Report::ScreenshotSaved(screenshot::save(&image))
            });
        }
        self.window.request_redraw();
    }

    /// Lets Servo do its pending work, then reacts to what the pages reported.
    pub fn update(&mut self, event_loop: &ActiveEventLoop) {
        self.servo.spin_event_loop();
        for (page, event) in self.events.take() {
            if !self.tabs.is_empty() {
                self.page_event(page, event, event_loop);
            }
        }
        self.end_visits();
        let in_use = live::in_use();
        if in_use != self.in_use {
            self.in_use = in_use;
            self.window.request_redraw();
        }
        while let Some(report) = self.reports.next() {
            match report {
                Report::Files(id, files) => self.files.choose(id, files),
                Report::Download(id, update) => {
                    if !self.tabs.is_empty() {
                        self.update_download(id, update, event_loop);
                    }
                }
                Report::Vault(job, report) => {
                    if !self.tabs.is_empty() {
                        self.vault_report(job, report);
                    }
                }
                Report::BookmarksRead(None) | Report::BookmarksWritten(None) => {}
                Report::BookmarksRead(Some(contents)) => self.bookmarks_read(contents),
                Report::BookmarksWritten(Some(Ok(path))) => {
                    let notice = Notice::new("Bookmarks exported");
                    self.notice = Some(notice.with_action("Open folder", Command::ShowFile(path)));
                }
                Report::BookmarksWritten(Some(Err(error))) => {
                    let text = format!("Could not export the bookmarks: {error}");
                    self.notice = Some(Notice::new(text));
                }
                Report::ScreenshotSaved(Ok(path)) => {
                    let notice = Notice::new("Screenshot saved");
                    self.notice = Some(notice.with_action("Open folder", Command::ShowFile(path)));
                }
                Report::ScreenshotSaved(Err(error)) => {
                    self.notice = Some(Notice::new(format!(
                        "Could not save the screenshot: {error}"
                    )));
                }
            }
            self.window.request_redraw();
        }
    }

    /// Does what is due, and tells the event loop when to come back.
    pub fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.tabs.is_empty() {
            return;
        }
        let now = Instant::now();
        if self.save_session_at.is_some_and(|time| time <= now) {
            self.save_session();
        }
        if self.save_titles_at.is_some_and(|time| time <= now) {
            self.save_titles();
        }
        if self.restored_at.is_some_and(|time| time <= now) {
            self.restored();
        }
        if let Some(mut capture) = self.capture.take_if(|capture| capture.deadline <= now) {
            let progress = capture.time_is_up(|| self.picture_on_screen());
            self.capture = Some(capture);
            self.capture_progress(progress);
        }
        self.passwords_due(now);
        for id in self.tabs.due_to_sleep(now) {
            self.ask_to_sleep(id);
        }
        self.find_if_due(now);
        self.leave_if_due(now, event_loop);
        self.tidy.tidy_if_due(now);
        if self.tabs.is_empty() {
            return;
        }
        if !self.events.visited.borrow().is_empty() {
            self.cookies.save_soon();
        }
        if self.cookies.is_due(now) {
            let visited = self.events.visited.take();
            self.cookies.save(visited, self.servo.site_data_manager());
        }

        let mut repaint_at = self.repaint_at.lock().expect("nothing panics here");
        if repaint_at.take_if(|time| *time <= now).is_some() {
            self.window.request_redraw();
        }
        let times = [
            *repaint_at,
            self.save_session_at,
            self.save_titles_at,
            self.restored_at,
            self.capture.as_ref().map(|capture| capture.deadline),
            self.tabs.next_sleep(),
            self.passwords.next_due(),
            self.finder.next_due(),
            self.leaving.as_ref().and_then(Leaving::next_due),
            self.cookies.next_due(),
            self.tidy.next_due(),
        ];
        event_loop.set_control_flow(match times.into_iter().flatten().min() {
            Some(time) => ControlFlow::WaitUntil(time),
            None => ControlFlow::Wait,
        });
    }

    /// Asks the page of a background tab if it can go. The answer is [`PageEvent::CanSleep`].
    fn ask_to_sleep(&mut self, id: TabId) {
        let is_capturing = self.capturing_tabs().any(|tab| tab == id);
        let Some(tab) = self.tabs.get_mut(id) else {
            return;
        };
        tab.put_off_sleep();
        let Some(page) = tab.page.clone() else {
            return;
        };
        if tab.playing || is_capturing || self.popups.iter().any(|popup| popup.page == page.id()) {
            return;
        }
        if tab.crashed {
            tab.page = None;
            return;
        }
        let events = self.events.clone();
        page.clone().evaluate_javascript(CAN_SLEEP, move |result| {
            let can_sleep = matches!(result, Ok(JSValue::Boolean(true)));
            events.push(page, PageEvent::CanSleep(can_sleep));
        });
    }

    fn page_event(&mut self, page: WebView, event: PageEvent, event_loop: &ActiveEventLoop) {
        let active = self.tabs.active().id;
        let Some(tab) = self.tabs.with_page(page.id()) else {
            return;
        };
        let id = tab.id;
        let is_active = id == active;
        match event {
            PageEvent::FrameReady => {
                // Servo reports this for hidden pages too.
                if !is_active {
                    return;
                }
                self.page_changed = true;
            }
            PageEvent::Changed => self.title_changed(&page),
            PageEvent::Status => {
                if is_active {
                    let text = page.status_text().filter(|text| !text.is_empty());
                    self.link = text.map(|text| match Url::parse(&text) {
                        Ok(url) if !url.username().is_empty() => {
                            address::without_password(url).into()
                        }
                        _ => text,
                    });
                }
            }
            PageEvent::Loading(loading) => {
                if loading && !tab.loading {
                    tab.touched = false;
                }
                tab.loading = loading;
                if loading {
                    self.passwords.page_changed(page.id());
                } else {
                    tab.requested = None;
                    self.answers.page_loaded(page.id());
                    self.tidy.soon();
                    self.title_changed(&page);
                    if page.page_title().is_some_and(|title| is_error(&title)) {
                        // Without a new title if the page before was one too.
                        page.evaluate_javascript(ERROR_PAGE, |_| {});
                    }
                    self.look_at_form(&page);
                    self.find_again(&page);
                }
            }
            PageEvent::Asked { url, redirected } => {
                if redirected && tab.unwanted.is_some() {
                    tab.unwanted = Some(url);
                } else {
                    tab.unwanted = None;
                    tab.awaited = Some(url);
                    tab.awaited_since = Instant::now();
                }
            }
            PageEvent::NotOnWeb(url) => {
                if is_active {
                    let link: String = url.as_str().chars().take(80).collect();
                    let text = format!("This link is for another program: {link}");
                    self.notice = Some(Notice::new(text));
                }
            }
            PageEvent::Started => {
                tab.awaited = None;
                tab.playing = false;
            }
            PageEvent::WentOn => tab.later.clear(),
            PageEvent::Navigated => self.navigated(&page),
            PageEvent::Favicon => {
                tab.favicon = page.favicon().map(|icon| {
                    self.egui.egui_ctx.load_texture(
                        "favicon",
                        favicon_image(&icon),
                        egui::TextureOptions::LINEAR,
                    )
                });
            }
            PageEvent::Playing(playing) => tab.playing = playing,
            PageEvent::Crashed => {
                tab.crashed = true;
                tab.loading = false;
                // Nobody waits for the answers any more.
                self.popups.retain(|popup| popup.page != page.id());
                if is_active {
                    self.leave_fullscreen();
                }
            }
            PageEvent::CanSleep(can_sleep) => {
                if can_sleep && !is_active && !tab.playing {
                    let history = self.events.take_history(page.id());
                    let next = history.pages.get(history.current).cloned();
                    tab.keep_history(history, next.as_ref());
                    tab.page = None;
                    tab.loading = false;
                    self.tidy.soon();
                }
            }
            PageEvent::Cursor => {}
            // The question for the master password shows that it is real by darkening the toolbar.
            PageEvent::Fullscreen(true) if self.passwords.is_asking() => page.exit_fullscreen(),
            PageEvent::Fullscreen(fullscreen) => {
                if is_active {
                    self.fullscreen = fullscreen;
                    self.update_fullscreen();
                    if fullscreen {
                        // A page could otherwise draw a toolbar of its own that looks real.
                        self.notice = Some(Notice::new("Press Esc to leave full screen"));
                    }
                }
            }
            PageEvent::ShowControl(control) => match *control {
                EmbedderControl::InputMethod(field) => {
                    self.passwords
                        .field_focused(page.id(), field.input_method_type());
                    if is_active {
                        self.ime_field = Some((field.id(), field.position()));
                        // The next frame turns it on again, at the new place.
                        self.page_ime = false;
                    }
                }
                // A dialog of the system would get the rest of what the user is typing.
                EmbedderControl::FilePicker(_) if self.is_typing_secret() => {}
                EmbedderControl::FilePicker(picker) => {
                    self.files
                        .open(picker, &self.window, &self.reports, self.waker.clone());
                }
                control => {
                    let site = site_name(page.url().as_ref());
                    self.popups.extend(Popup::new(page.id(), site, control));
                }
            },
            PageEvent::HideControl(control) => {
                self.files.forget(control);
                self.ime_field.take_if(|(field, _)| *field == control);
                if let Some(place) = self.popups.iter().position(|popup| popup.has_id(control)) {
                    let popup = self.popups.remove(place);
                    if is_active && popup.is_select() {
                        self.reopen_select();
                    }
                }
            }
            PageEvent::OpenPage(request) => {
                if !self.tab_gate.opens(page.id(), Instant::now()) {
                    if is_active {
                        let text = "This page tried to open another tab";
                        self.notice = Some(Notice::new(text));
                        self.window.request_redraw();
                    }
                    return;
                }
                let builder = request.builder(self.page_context.clone());
                let mut opened = Tab::new(None);
                let opened_page = self.build_page(builder);
                opened_page.set_focused(false);
                opened_page.hide();
                let is_local = self.events.is_local(page.id());
                self.events.set_local(opened_page.id(), is_local);
                opened.page = Some(opened_page);
                opened.loading = true;
                if is_active {
                    let background = std::mem::take(&mut self.background_click);
                    self.open_tab(opened, background);
                    if !background && !self.is_typing_secret() {
                        // Its address is not known yet, but it is not a start page.
                        self.focus_page();
                    }
                } else {
                    self.tabs.add_from(id, opened);
                }
            }
            PageEvent::AskToLeave(request) => self.ask_before_leaving(&page, request),
            PageEvent::MayLeave(may_leave) => {
                self.answered_leaving(&page, may_leave, event_loop);
            }
            PageEvent::SignIn(request) => self.ask_to_sign_in(&page, request),
            PageEvent::AskPermission(request, asker) => {
                self.ask_for_permission(&page, request, asker);
            }
            PageEvent::Notification { title, body } => self.notify(&page, &title, &body),
            PageEvent::Found(answer) => self.found(&page, answer),
            PageEvent::Closed => {
                let was_signing_in = is_active && self.is_signing_in(page.id());
                self.close_tab(id, event_loop);
                if was_signing_in {
                    self.page_focused = false;
                }
            }
            PageEvent::File { url, referrer } => {
                let mut source = Source::new(url, web_address(&page).or(referrer.clone()));
                source.referrer = referrer;
                self.request_download(&page, source, true, event_loop);
            }
            PageEvent::Save { url, name } => match url.scheme() {
                "http" | "https" | "data" => {
                    let mut source = Source::new(url, web_address(&page));
                    source.name = Some(name).filter(|name| !name.is_empty());
                    self.request_download(&page, source, false, event_loop);
                }
                "too-large" => {
                    let text = "This page made a file that is too large to save here";
                    self.notice = Some(Notice::new(text));
                }
                _ => self.notice = Some(Notice::new("Could not save the file that this page made")),
            },
            PageEvent::Untitled => {
                let events = self.events.clone();
                let page = page.clone();
                page.clone()
                    .evaluate_javascript(CANNOT_SHOW, move |result| {
                        if let Ok(JSValue::String(file)) = result
                            && let Some((content_type, url)) = file.split_once(' ')
                            && !file_names::is_playable(content_type)
                            && let Ok(url) = Url::parse(url)
                        {
                            events.push(page, PageEvent::CannotShow(url));
                        }
                    });
                return;
            }
            PageEvent::CannotShow(url) => self.save_instead(&page, url, event_loop),
            PageEvent::Form(answer) => self.form_answered(&page, answer),
            PageEvent::InputHandled => {
                self.after_form_is_sent(&page);
                return;
            }
            PageEvent::Capture(serial, answer) => {
                if let Some(mut capture) = self.capture.take_if(|capture| capture.serial == serial)
                {
                    let progress = capture.answer(answer);
                    self.capture = Some(capture);
                    self.capture_progress(progress);
                }
            }
        }
        self.window.request_redraw();
    }

    /// The page is a file that Servo cannot show. This saves it, and goes back to the page before.
    fn save_instead(&mut self, page: &WebView, url: Url, event_loop: &ActiveEventLoop) {
        let Some(tab) = self.tabs.with_page(page.id()) else {
            return;
        };
        // This event comes twice for one page, and the second time the tab may be elsewhere.
        if tab.leaving.as_ref() == Some(&url) || page.url().as_ref() != Some(&url) {
            return;
        }
        tab.leaving = Some(url.clone());
        let id = tab.id;
        match url.scheme() {
            "http" | "https" | "data" if !self.events.was_posted(page.id()) => {}
            "http" | "https" => {
                let text = "This website sends the file in a way that RustyWeb cannot save";
                self.notice = Some(Notice::new(text));
                return;
            }
            _ => return,
        }
        self.store.remove_history_url(url.as_str());
        self.request_download(page, Source::new(url, None), false, event_loop);
        if page.can_go_back() {
            page.go_back(1);
        } else {
            self.discard_tab(id, event_loop);
        }
    }

    fn title_changed(&mut self, page: &WebView) {
        let Some(tab) = self.tabs.with_page(page.id()) else {
            return;
        };
        let title = page.page_title().unwrap_or_default();
        // A page starts without a title. Until it gets one, the tab keeps the title that it had.
        if tab.title == title || tab.url.is_none() || (tab.loading && title.is_empty()) {
            return;
        }
        tab.title = title;
        if is_error(&tab.title) {
            // The history keeps the title from when the page still worked.
            tab.title_unsaved = false;
            page.evaluate_javascript(ERROR_PAGE, |_| {});
        } else {
            tab.title_unsaved = true;
            self.save_titles_at = Some(Instant::now() + TITLE_DELAY);
        }
        if page == self.page() {
            self.update_title();
        }
    }

    fn navigated(&mut self, page: &WebView) {
        let active = self.tabs.active().id;
        let place = page.url();
        let url = (place.clone().filter(|url| !self.is_home(url))).map(address::without_password);
        let Some(tab) = self.tabs.with_page(page.id()) else {
            return;
        };
        if tab.unwanted.is_some() && tab.unwanted == place {
            tab.unwanted = None;
            page.go_back(1);
            return;
        }
        tab.requested = None;
        if tab.leaving.is_some() && tab.leaving != place {
            tab.leaving = None;
        }
        if tab.url == url {
            return;
        }
        tab.awaited = None;
        // Servo does not say that the page before has stopped, and the tab would never sleep again.
        tab.playing = false;
        self.tab_gate.page_changed(page.id());
        self.answers.page_loaded(page.id());
        // A page that waits for an answer without doing anything else does not say that it was left.
        if let Some(place) = &place {
            self.popups
                .retain(|popup| popup.page != page.id() || !popup.is_from_elsewhere(place));
        }
        if (self.popups.iter()).any(|popup| popup.page == page.id() && popup.is_sign_in()) {
            self.popups
                .retain(|popup| popup.page != page.id() || !popup.is_sign_in());
            // The user may still be typing the password, which the new page must not get.
            self.page_focused &= tab.id != active;
        }
        tab.url = url;
        tab.crashed = false;
        tab.title_unsaved = true;
        self.save_titles_at = Some(Instant::now() + TITLE_DELAY);
        if tab.url.is_none() {
            tab.title.clear();
        }
        if let Some(url) = &tab.url
            && matches!(url.scheme(), "http" | "https" | "file")
        {
            self.store.record_visit(url.as_str(), "");
        }
        self.title_changed(page);
        if page == self.page() {
            let typing = self
                .egui
                .egui_ctx
                .memory(|memory| memory.has_focus(crate::toolbar::address_id()));
            if !typing {
                self.toolbar.stop_editing();
            }
            self.update_title();
            self.link = None;
        }
        self.find_again(page);
        self.save_session_soon();
        self.refresh_history();
    }

    fn update_title(&self) {
        let title = tab_strip::one_line(self.tabs.active().name());
        self.window.set_title(&format!("{title} - {APP_NAME}"));
    }

    /// Turns the input method on for a text field of the page, or off. This comes after egui has
    /// done the same for the toolbar.
    fn update_ime(&mut self, field: Option<DeviceIntRect>) {
        if self.page_ime == field.is_some() {
            return;
        }
        self.page_ime = field.is_some();
        if let Some(field) = field {
            let offset = self.page_offset();
            self.window.set_ime_allowed(true);
            self.window.set_ime_cursor_area(
                PhysicalPosition::new(field.min.x + offset.x as i32, field.min.y + offset.y as i32),
                PhysicalSize::new(field.width(), field.height()),
            );
        } else if !self.egui.egui_winit.allow_ime() {
            self.window.set_ime_allowed(false);
        }
    }

    /// Opens a `<select>` list again that the page closed right after opening it.
    ///
    /// Servo opens the list when the mouse button goes down, and only then moves the focus to the
    /// element. Any change of focus closes the list, so the first click on a `<select>` would show
    /// nothing. Once the element has the focus, the same click works.
    fn reopen_select(&mut self) {
        let Some(place) = self.repeatable_click.take() else {
            return;
        };
        let mut actions = [MouseButtonAction::Down, MouseButtonAction::Up];
        if !self.page_buttons.is_empty() {
            // The button is still down, and coming up is what the user does next.
            actions.reverse();
        }
        for action in actions {
            self.send_mouse_button(action, PageMouseButton::Primary, place);
        }
    }

    fn send_mouse_button(
        &self,
        action: MouseButtonAction,
        button: PageMouseButton,
        place: PhysicalPosition<f64>,
    ) -> InputEventId {
        let point = self.to_page(place).into();
        let event = MouseButtonEvent::new(action, button, point);
        self.page()
            .notify_input_event(InputEvent::MouseButton(event))
    }

    pub fn window_event(&mut self, event_loop: &ActiveEventLoop, event: WindowEvent) {
        // A few more events can arrive after the last tab closed and the app began to exit.
        if self.tabs.is_empty() {
            return;
        }
        match &event {
            WindowEvent::CloseRequested => {
                self.ask_to_leave(Leave::Window, event_loop);
                return;
            }
            WindowEvent::RedrawRequested => {
                self.redraw(event_loop);
                return;
            }
            WindowEvent::Resized(size) => {
                // Windows reports a size of zero for a minimized window.
                let minimized = size.width == 0 || size.height == 0;
                if !minimized {
                    self.window_context.resize(*size);
                }
                self.hide_page(minimized, self.covered);
            }
            WindowEvent::Occluded(covered) => self.hide_page(self.minimized, *covered),
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                for page in self.tabs.iter().filter_map(|tab| tab.page.as_ref()) {
                    page.set_hidpi_scale_factor(Scale::new(*scale_factor as f32));
                }
            }
            WindowEvent::ThemeChanged(_) => self.show_theme(),
            WindowEvent::Focused(focused) => {
                self.page().set_focused(*focused);
                // Questions take answers only while the window is in front.
                self.window.request_redraw();
            }
            WindowEvent::ModifiersChanged(modifiers) => self.modifiers = modifiers.state(),
            // When the window gets the focus, winit reports the keys that are already down. They were
            // meant for another window, such as the Enter that started the browser.
            WindowEvent::KeyboardInput {
                event,
                is_synthetic: true,
                ..
            } if event.state == ElementState::Pressed && !is_modifier(event) => return,
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state == ElementState::Pressed && self.shortcut(event, event_loop) {
                    return;
                }
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: button @ (MouseButton::Back | MouseButton::Forward),
                ..
            } => {
                let back = *button == MouseButton::Back;
                self.run(
                    if back {
                        Command::Back
                    } else {
                        Command::Forward
                    },
                    event_loop,
                );
                return;
            }
            WindowEvent::DroppedFile(path) => {
                if let Ok(url) = Url::from_file_path(path) {
                    self.run(Command::Go(url), event_loop);
                }
                return;
            }
            _ => {}
        }

        if !self.send_to_page(&event) {
            self.send_to_egui(&event);
        }
        self.update(event_loop);
    }

    /// Lets the page rest while nobody can see it.
    fn hide_page(&mut self, minimized: bool, covered: bool) {
        let was_hidden = self.minimized || self.covered;
        (self.minimized, self.covered) = (minimized, covered);
        match (was_hidden, minimized || covered) {
            (false, true) => self.page().hide(),
            (true, false) => {
                self.page().show();
                self.window.request_redraw();
            }
            _ => {}
        }
    }

    fn send_to_egui(&mut self, event: &WindowEvent) {
        self.show_unseen_move();
        self.blink_until = Instant::now() + BLINK_TIME;
        let response = self.egui.on_window_event(&self.window, event);
        if response.repaint {
            self.window.request_redraw();
        }
    }

    fn show_unseen_move(&mut self) {
        if let Some(moved) = self.unseen_move.take() {
            let _ = self.egui.on_window_event(&self.window, &moved);
        }
    }

    /// Handles the browser's own keys. Returns whether the key was one of them.
    fn shortcut(&mut self, event: &KeyEvent, event_loop: &ActiveEventLoop) -> bool {
        if self.fullscreen && event.logical_key == WinitKey::Named(NamedKey::Escape) {
            // Without waiting for the page, which may be busy forever.
            self.leave_fullscreen();
            return true;
        }
        let command = command::from_key(&event.logical_key, event.physical_key, self.modifiers);
        let Some(command) = command else {
            return false;
        };
        if !event.repeat || command.repeats() {
            self.run(command, event_loop);
        }
        true
    }

    /// Whether the user is typing into the panel for the passwords. Pages can close and open tabs at
    /// any time, and must not get the keyboard that way.
    fn is_typing_secret(&self) -> bool {
        let has_keys = || {
            let focused = self.egui.egui_ctx.memory(|memory| memory.focused());
            !self.page_focused && focused.is_some()
        };
        self.passwords.is_asking() || (self.passwords.is_open() && has_keys())
    }

    fn is_signing_in(&self, page: WebViewId) -> bool {
        (self.popups.iter()).any(|popup| popup.page == page && popup.is_sign_in())
    }

    fn focus_address(&mut self) {
        if self.passwords.is_asking() {
            return;
        }
        self.page_focused = false;
        self.toolbar.request_focus();
        self.window.request_redraw();
    }

    fn focus_page(&mut self) {
        if self.passwords.is_asking() {
            return;
        }
        self.page_focused = true;
        self.toolbar.leave();
        self.egui
            .egui_ctx
            .memory_mut(|memory| memory.stop_text_input());
        self.window.request_redraw();
    }

    /// The top left corner of the page, in physical pixels.
    fn page_offset(&self) -> Pos2 {
        self.page_rect.min * self.egui.egui_ctx.pixels_per_point()
    }

    /// Converts a position in the window to one on the page.
    fn to_page(&self, position: PhysicalPosition<f64>) -> DevicePoint {
        let offset = self.page_offset();
        DevicePoint::new(position.x as f32 - offset.x, position.y as f32 - offset.y)
    }

    /// Whether a position is on the page and nothing of the browser covers the page there.
    fn on_page(&self, position: PhysicalPosition<f64>) -> bool {
        let ctx = &self.egui.egui_ctx;
        let scale = f64::from(ctx.pixels_per_point());
        let point = Pos2::new((position.x / scale) as f32, (position.y / scale) as f32);
        self.page_rect.contains(point)
            && (!self.window_fullscreen || position.y >= f64::from(self.bars))
            && ctx
                .layer_id_at(point)
                .is_none_or(|layer| layer.order == Order::Background)
    }

    fn mouse_on_page(&self) -> bool {
        self.on_page(self.mouse)
    }

    /// Whether something is open that gets all input, wherever the mouse is.
    fn page_is_blocked(&self) -> bool {
        let page = self.page().id();
        self.popups.iter().any(|popup| popup.page == page)
            || self.dialog.is_some()
            || self.downloads.question.is_some()
            || self.passwords.is_asking()
            || EguiPopup::is_any_open(&self.egui.egui_ctx)
    }

    /// Gives the page an event that is meant for it. Returns whether the toolbar should not see it.
    fn send_to_page(&mut self, event: &WindowEvent) -> bool {
        let page = self.page().clone();

        // Servo remembers which modifier keys are down, so it must see all changes, even while the
        // user types in the toolbar. Otherwise it would take a later click for a Ctrl+click.
        if let WindowEvent::KeyboardInput { event, .. } = event
            && is_modifier(event)
        {
            // But not which letters of a password are capitals.
            let is_secret = if event.state == ElementState::Pressed {
                let is_secret = self.is_typing_secret() || self.is_signing_in(page.id());
                // The page knows of one that repeats, and must hear of its end.
                if is_secret && !event.repeat {
                    self.secret_keys.insert(event.physical_key);
                }
                is_secret
            } else {
                self.secret_keys.remove(&event.physical_key)
            };
            if is_secret {
                return false;
            }
            page.notify_input_event(InputEvent::Keyboard(self.keyboard_event(event)));
            return self.page_focused;
        }

        // A key belongs to whatever it went down on, even if the keyboard then goes elsewhere. The
        // page that opens after Enter in the address field must not see that key.
        if let WindowEvent::KeyboardInput { event, .. } = event
            && event.state == ElementState::Released
        {
            let is_for_page = self.page_keys.remove(&event.physical_key);
            if is_for_page {
                page.notify_input_event(InputEvent::Keyboard(self.keyboard_event(event)));
            }
            return is_for_page;
        }

        if self.capture.as_ref().is_some_and(Capture::is_scrolling)
            && matches!(
                event,
                WindowEvent::MouseWheel { .. }
                    | WindowEvent::MouseInput { .. }
                    | WindowEvent::KeyboardInput { .. }
            )
        {
            return true;
        }

        if self.page_is_blocked() {
            match event {
                WindowEvent::CursorMoved { position, .. } => self.mouse = *position,
                // The page must still learn that the button came up which opened the popup.
                WindowEvent::MouseInput {
                    state: ElementState::Released,
                    button,
                    ..
                } if self.page_buttons.remove(button) => {
                    let button = input::mouse_button(*button);
                    self.send_mouse_button(MouseButtonAction::Up, button, self.mouse);
                    return true;
                }
                _ => {}
            }
            return false;
        }

        match event {
            WindowEvent::CursorMoved { position, .. } => {
                // While something in the toolbar is dragged, the page is not involved.
                let dragging = self.egui.egui_ctx.egui_is_using_pointer();
                let was_on_page = !dragging && self.mouse_on_page();
                self.mouse = *position;
                let on_page = !dragging && self.mouse_on_page();
                if on_page || !self.page_buttons.is_empty() {
                    let point = self.to_page(*position).into();
                    page.notify_input_event(InputEvent::MouseMove(MouseMoveEvent::new(point)));
                } else if was_on_page {
                    page.notify_input_event(InputEvent::MouseLeftViewport(
                        MouseLeftViewportEvent::default(),
                    ));
                }
                // The toolbar must see when the mouse leaves it, but redrawing the window for every
                // movement over the page would be a waste.
                if (was_on_page && on_page) || !self.page_buttons.is_empty() {
                    self.unseen_move = Some(event.clone());
                    return true;
                }
                false
            }
            WindowEvent::CursorLeft { .. } => {
                page.notify_input_event(InputEvent::MouseLeftViewport(
                    MouseLeftViewportEvent::default(),
                ));
                false
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = *state == ElementState::Pressed;
                if pressed && !self.mouse_on_page() {
                    self.page_focused = false;
                    return false;
                }
                if !pressed && !self.page_buttons.remove(button) {
                    return false;
                }
                if pressed {
                    self.page_buttons.insert(*button);
                    self.tabs.active_mut().touched = true;
                    self.downloads.gate.user_acted();
                    self.user_acted_on(page.id());
                    self.background_click = false;
                    self.repeatable_click = (*button == MouseButton::Left).then_some(self.mouse);
                    self.focus_page();
                } else {
                    self.background_click =
                        *button == MouseButton::Middle || self.modifiers.control_key();
                }
                let action = if pressed {
                    MouseButtonAction::Down
                } else {
                    MouseButtonAction::Up
                };
                let sends_form = !pressed
                    && *button == MouseButton::Left
                    && self.before_form_is_sent(Some(self.mouse));
                let id = self.send_mouse_button(action, input::mouse_button(*button), self.mouse);
                if sends_form {
                    self.events.await_input(id);
                }
                true
            }
            WindowEvent::MouseWheel { delta, .. } if self.mouse_on_page() => {
                let (x, y) = match delta {
                    MouseScrollDelta::LineDelta(x, y) => {
                        (f64::from(*x) * WHEEL_LINE, f64::from(*y) * WHEEL_LINE)
                    }
                    MouseScrollDelta::PixelDelta(delta) => (delta.x, delta.y),
                };
                if self.modifiers.control_key() {
                    self.zoom_by_scrolling(y);
                    return true;
                }
                page.notify_input_event(InputEvent::Wheel(WheelEvent::new(
                    WheelDelta {
                        x,
                        y,
                        z: 0.0,
                        mode: WheelMode::DeltaPixel,
                    },
                    self.to_page(self.mouse).into(),
                    input::modifiers(self.modifiers),
                )));
                true
            }
            WindowEvent::PinchGesture { delta, .. } if self.mouse_on_page() => {
                page.adjust_pinch_zoom(*delta as f32 + 1.0, self.to_page(self.mouse));
                true
            }
            WindowEvent::Touch(touch) => self.touch_page(&page, touch),
            WindowEvent::KeyboardInput { event, .. } if self.page_focused => {
                if !event.repeat {
                    self.downloads.gate.user_acted();
                    self.user_acted_on(page.id());
                    self.page_keys.insert(event.physical_key);
                    self.tabs.active_mut().touched = true;
                }
                if self.page_keys.contains(&event.physical_key) {
                    if input::is_paste(&event.logical_key, event.physical_key, self.modifiers) {
                        self.clipboard.user_pastes(page.id());
                    }
                    let sends_form = !event.repeat
                        && event.logical_key == WinitKey::Named(NamedKey::Enter)
                        && self.before_form_is_sent(None);
                    let key = InputEvent::Keyboard(self.keyboard_event(event));
                    let id = page.notify_input_event(key);
                    if sends_form {
                        self.events.await_input(id);
                    }
                }
                true
            }
            WindowEvent::Ime(ime) if self.page_focused => {
                self.ime_page(&page, ime);
                true
            }
            _ => false,
        }
    }

    fn keyboard_event(&self, event: &KeyEvent) -> KeyboardEvent {
        input::keyboard_event(event, self.modifiers)
    }

    /// A mouse wheel reports whole notches, but a touchpad reports many small movements.
    fn zoom_by_scrolling(&mut self, distance: f64) {
        self.zoom_scroll += distance;
        if self.zoom_scroll.abs() >= WHEEL_LINE / 2.0 {
            self.zoom(if self.zoom_scroll > 0.0 {
                Zoom::In
            } else {
                Zoom::Out
            });
            self.zoom_scroll = 0.0;
            self.window.request_redraw();
        }
    }

    /// A touch belongs to whatever it started on, even if the finger then slides elsewhere.
    fn touch_page(&mut self, page: &WebView, touch: &Touch) -> bool {
        if touch.phase == TouchPhase::Started && self.on_page(touch.location) {
            self.page_touches.insert(touch.id);
            self.tabs.active_mut().touched = true;
            self.downloads.gate.user_acted();
            self.user_acted_on(page.id());
            self.focus_page();
        }
        if !self.page_touches.contains(&touch.id) {
            return false;
        }
        let phase = match touch.phase {
            TouchPhase::Started => TouchEventType::Down,
            TouchPhase::Moved => TouchEventType::Move,
            TouchPhase::Ended => TouchEventType::Up,
            TouchPhase::Cancelled => TouchEventType::Cancel,
        };
        if matches!(touch.phase, TouchPhase::Ended | TouchPhase::Cancelled) {
            self.page_touches.remove(&touch.id);
            if touch.phase == TouchPhase::Ended {
                self.before_form_is_sent(Some(touch.location));
            }
        }
        page.notify_input_event(InputEvent::Touch(TouchEvent::new(
            phase,
            TouchId(touch.id as i32),
            self.to_page(touch.location).into(),
            TouchPointerType::Touch,
        )));
        true
    }

    fn ime_page(&mut self, page: &WebView, ime: &Ime) {
        let compose = |state, data: &str| {
            page.notify_input_event(InputEvent::Ime(ImeEvent::Composition(CompositionEvent {
                state,
                data: data.to_owned(),
            })));
        };
        match ime {
            Ime::Enabled => compose(CompositionState::Start, ""),
            Ime::Preedit(text, _) => compose(CompositionState::Update, text),
            Ime::Commit(text) => {
                compose(CompositionState::Update, text);
                compose(CompositionState::End, text);
            }
            // Servo would take the focus from the text field. But this mostly comes late, from when the
            // address field turned the input method off, or because the user went to another window.
            Ime::Disabled => {}
        }
    }

    fn redraw(&mut self, event_loop: &ActiveEventLoop) {
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }
        // X11 sends no event for this. A window with the focus is not minimized, and asking costs a
        // little time.
        let minimized = !self.window.has_focus() && self.window.is_minimized() == Some(true);
        self.hide_page(minimized, self.covered);
        if minimized {
            return;
        }
        self.show_unseen_move();
        *self.repaint_at.lock().expect("nothing panics here") = None;
        let blinking = Instant::now() < self.blink_until;
        if blinking != self.blinking {
            self.blinking = blinking;
            self.egui
                .egui_ctx
                .all_styles_mut(|style| style.visuals.text_cursor.blink = blinking);
        }

        let tab = self.tabs.active();
        let page = self.page().clone();
        let state = PageState {
            address: tab.address(),
            can_go_back: page.can_go_back() || !tab.earlier.is_empty(),
            can_go_forward: page.can_go_forward() || !tab.later.is_empty(),
            bookmarked: tab.url.as_ref().map(|url| {
                self.bookmarks
                    .iter()
                    .any(|bookmark| bookmark.url == url.as_str())
            }),
            zoom: page.page_zoom(),
            can_reopen_tab: self.tabs.can_reopen(),
            bookmarks_bar: self.bookmarks_bar,
            downloads: self.downloads.summary(),
            key: self.passwords.key_button(page.id(), tab.url.as_ref()),
            in_use: self.in_use,
            capturing_tab: self.capturing_tabs().next(),
            can_lock: self.passwords.is_unlocked(),
            search: self.settings.search(),
        };
        self.downloads.measure();
        if matches!(self.dialog, Some(Dialog::StopDownloads { .. })) && self.downloads.active() == 0
        {
            // They finished while the question was open.
            self.dialog = None;
        }
        let crashed = tab.crashed;
        let page_cursor = (self.mouse_on_page() && !self.page_is_blocked()).then(|| page.cursor());

        let ime_field = self.ime_field.filter(|_| self.page_focused);
        if ime_field.is_some() {
            // Otherwise egui would turn it off when the user leaves the toolbar for the page.
            self.egui.egui_winit.set_allow_ime(false);
        }
        // A key that is meant for the toolbar must not answer a question of the page.
        let popup_has_keys =
            self.page_focused && self.dialog.is_none() && self.downloads.question.is_none();

        self.bars_shown = self.shows_bars();
        // The page keeps its size when the bars come and go, since it would jump otherwise.
        let over_page = self.window_fullscreen && !self.fullscreen;

        make_current(&self.page_context);
        let mut commands = Vec::new();
        let has_focus = self.window.has_focus();
        self.egui.run(&self.window, |ui| {
            let mut draw_page = |ui: &Ui| {
                let rect = ui.available_rect_before_wrap();
                if show_page(ui, rect, &page, &self.page_context, self.page_changed) {
                    self.page_changed = false;
                }
                rect
            };
            if over_page {
                self.page_rect = draw_page(ui);
            }
            if self.bars_shown {
                tab_strip::show(ui, &self.tabs, self.reveal_tab, &mut commands);
                self.toolbar.show(ui, &state, &self.store, &mut commands);
                if self.bookmarks_bar && !self.bookmarks.is_empty() {
                    bookmarks_bar::show(ui, &self.bookmarks, &mut commands);
                }
            }
            if !over_page {
                self.page_rect = draw_page(ui);
            }

            let below_bars = ui.available_rect_before_wrap().top();
            if self.bars_shown {
                let line = ui.visuals().window_stroke;
                ui.painter()
                    .hline(self.page_rect.x_range(), below_bars, line);
            }
            self.bars = (below_bars * ui.ctx().pixels_per_point()).max(2.0);

            let ctx = ui.ctx();
            if crashed {
                egui::Window::new("This page stopped working")
                    .collapsible(false)
                    .resizable(false)
                    .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
                    .show(ctx, |ui| {
                        if ui.button("Reload").clicked() {
                            commands.push(Command::Reload);
                        }
                    });
            }
            if let Some(address) = &self.link {
                panels::show_link(ctx, self.page_rect, address);
            }
            // In full screen, the page lies under the toolbar.
            let free = if self.bars_shown {
                self.page_rect.with_min_y(below_bars)
            } else {
                self.page_rect
            };
            self.finder.show(ctx, free, &mut commands);
            if let Some(history) = &mut self.history {
                history.show(ctx, free, &mut commands);
            }
            if self.downloads_open {
                downloads_panel::show(ctx, free, &self.downloads, &mut commands);
            }
            let below_find = free.with_min_y(free.top() + self.finder.height());
            self.passwords
                .show(ctx, page.id(), below_find, &mut commands);
            if let Some(panel) = &mut self.settings_panel {
                panel.show(ctx, free, &self.settings, &mut commands);
            }
            if self.downloads.active() > 0 {
                ctx.request_repaint_after(PROGRESS_STEP);
            }
            if let Some(notice) = &mut self.notice
                && !notice.show(ctx, self.page_rect, &mut commands)
            {
                self.notice = None;
            }

            // One popup at a time: a page can ask for several. None of them may cover the question for
            // the master password, or take the keyboard from it.
            let is_asking = self.passwords.is_asking();
            let index = (self.popups.iter())
                .position(|popup| popup.page == page.id())
                .filter(|_| !is_asking);
            for (place, popup) in self.popups.iter_mut().enumerate() {
                // The click that brings the window to the front is not an answer either.
                popup.set_visible(Some(place) == index && has_focus, Instant::now());
            }
            if let Some(index) = index {
                let popup = self.popups.remove(index);
                let (is_menu, is_select) = (popup.is_menu(), popup.is_select());
                if let Some(open) = popup.show(
                    ctx,
                    self.page_rect.min,
                    free,
                    popup_has_keys,
                    &mut self.answers,
                    &mut commands,
                ) {
                    self.popups.insert(index, open);
                } else {
                    // A link opened from the menu of a page goes to the background.
                    self.background_click = is_menu;
                    if std::mem::take(&mut self.answers.pastes) {
                        self.clipboard.user_pastes(page.id());
                    }
                    if is_menu || is_select {
                        self.downloads.gate.user_acted();
                        self.tab_gate.user_acted(page.id(), Instant::now());
                        self.clipboard.user_acted(page.id());
                    }
                }
            }
            if let Some(dialog) = &mut self.dialog {
                if !dialog.show(ctx, &mut commands) {
                    self.dialog = None;
                }
            } else if let Some(question) = &self.downloads.question
                && !is_asking
            {
                downloads_panel::show_question(ctx, question, &mut commands);
            }
            if let Some(cursor) = page_cursor {
                ctx.set_cursor_icon(input::cursor_icon(cursor));
            }
        });
        self.reveal_tab = false;
        self.update_ime(ime_field.map(|(_, place)| place));

        make_current(&self.page_context);
        self.window_context.prepare_for_rendering();
        self.egui.paint(&self.window);
        self.window_context.present();

        for command in commands {
            self.run(command, event_loop);
        }
        self.update(event_loop);
    }
}

impl Drop for Browser {
    fn drop(&mut self) {
        // After a panic, the restored page may be the reason.
        if !std::thread::panicking() {
            self.restored();
        }
        self.downloads.stop();
        self.end_passwords();
        make_current(&self.page_context);
        self.egui.destroy();
    }
}

/// Servo keeps the names and passwords that the user gave to websites, and writes them to this file
/// when it exits, readable for everybody. Other browsers forget them, and so does this one.
struct SignInFile(PathBuf);

impl SignInFile {
    /// Removes what an exit that was cut short has left, before Servo reads it.
    fn new(file: PathBuf) -> Self {
        let _ = std::fs::remove_file(&file);
        Self(file)
    }
}

impl Drop for SignInFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Draws the page into `rect`. Returns whether the page painted its newest contents.
fn show_page(
    ui: &Ui,
    rect: egui::Rect,
    page: &WebView,
    context: &OffscreenRenderingContext,
    changed: bool,
) -> bool {
    let size = rect.size() * ui.ctx().pixels_per_point();
    let size = Size2D::new(
        (size.x.round() as u32).max(1),
        (size.y.round() as u32).max(1),
    );
    let resized = size != page.size().to_u32();
    if resized {
        page.resize(PhysicalSize::new(size.width, size.height));
    }
    // Otherwise the context still has the picture from last time, so moving the mouse over the
    // toolbar costs little.
    if changed || resized {
        make_current(context);
        page.paint();
        context.present();
    }
    if let Some(draw_page) = context.render_to_parent_callback() {
        ui.painter().add(PaintCallback {
            rect,
            callback: Arc::new(CallbackFn::new(move |info, painter| {
                let area = info.viewport_in_pixels();
                draw_page(
                    painter.gl(),
                    Rect::new(
                        Point2D::new(area.left_px, area.from_bottom_px),
                        Size2D::new(area.width_px, area.height_px),
                    ),
                );
            })),
        });
    }
    changed || resized
}

/// Whether this is the title of one of Servo's own pages for errors.
fn is_error(title: &str) -> bool {
    ERROR_TITLES.contains(&title)
}

/// Whether an event is about a key that changes what other keys do.
fn is_modifier(event: &KeyEvent) -> bool {
    matches!(
        event.logical_key,
        WinitKey::Named(NamedKey::Control | NamedKey::Shift | NamedKey::Alt | NamedKey::Super)
    )
}

fn make_current(context: &OffscreenRenderingContext) {
    context
        .make_current()
        .expect("the graphics context stopped working");
}

fn system_theme(window: &Window) -> Theme {
    // Linux does not report its theme, and the dark one needs testing there too.
    #[cfg(debug_assertions)]
    if std::env::var_os("RUSTYWEB_DARK").is_some() {
        return Theme::Dark;
    }
    match window.theme() {
        Some(winit::window::Theme::Dark) => Theme::Dark,
        _ => Theme::Light,
    }
}

#[cfg(not(windows))]
fn with_icon(attributes: WindowAttributes) -> WindowAttributes {
    attributes.with_window_icon(window_icon())
}

/// Windows wants a small icon for the window and a large one for the taskbar.
#[cfg(windows)]
fn with_icon(attributes: WindowAttributes) -> WindowAttributes {
    use winit::platform::windows::{IconExtWindows, WindowAttributesExtWindows};

    // `build.rs` puts the icon into the program, with a picture for each size.
    const NUMBER: u16 = 1;
    let of_size = |side| Icon::from_resource(NUMBER, Some(PhysicalSize::new(side, side))).ok();
    attributes
        .with_window_icon(of_size(24).or_else(window_icon))
        .with_taskbar_icon(of_size(48).or_else(window_icon))
}

fn window_icon() -> Option<Icon> {
    let image = image::load_from_memory(ICON).ok()?.into_rgba8();
    let image = image::imageops::thumbnail(&image, 64, 64);
    Icon::from_rgba(image.into_raw(), 64, 64).ok()
}

/// The address of a page, if it is one on the web.
fn web_address(page: &WebView) -> Option<Url> {
    page.url()
        .filter(|url| matches!(url.scheme(), "http" | "https"))
}

/// Tells Servo about panics. It learns of them only from the log, and then closes the pages of the
/// thread that failed and calls `notify_crashed` for their tabs.
fn report_panics() {
    let print = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |panic| {
        print(panic);
        log::error!("{panic}");
    }));
}

fn preferences() -> Preferences {
    let mut preferences = Preferences {
        dom_notification_enabled: true,
        // Pages that the user left stay in memory for a quick way back. Older ones load again.
        session_history_max_length: 6,
        // Servo has these switched off because they are not complete, but many websites do not work
        // at all without them. A script that misses one of the first stops with an error.
        // Web animations, columns and container queries stay off: Servo would tell pages that it has
        // them, but does nothing, so that a page never uses what it has for older browsers.
        dom_intersection_observer_enabled: true,
        dom_indexeddb_enabled: true,
        dom_adoptedstylesheet_enabled: true,
        dom_fontface_enabled: true,
        dom_visual_viewport_enabled: true,
        dom_offscreen_canvas_enabled: true,
        // See `clipboard.rs` for what pages may do with it.
        dom_async_clipboard_enabled: true,
        // Also lets the user type in text that a page makes editable.
        dom_exec_command_enabled: true,
        dom_webgl2_enabled: true,
        // Calls. See `media/src/call`.
        dom_webrtc_enabled: true,
        layout_css_aspect_ratio_enabled: true,
        layout_css_backdrop_filter_enabled: true,
        layout_css_font_variations_enabled: true,
        // Servo does not count what a page needs outside of JavaScript, so by default pages that are
        // gone stay in memory for long.
        js_mem_gc_malloc_threshold_base_mb: 8,
        ..Preferences::default()
    };
    if let Ok(proxy) = std::env::var("HTTPS_PROXY") {
        preferences.network_https_proxy_uri = proxy;
    }
    if let Ok(proxy) = std::env::var("HTTP_PROXY") {
        preferences.network_http_proxy_uri = proxy;
    }
    if let Ok(hosts) = std::env::var("NO_PROXY") {
        preferences.network_http_no_proxy = hosts;
    }
    preferences
}

/// Converts the icon of a website, and makes a large one smaller to save memory.
fn favicon_image(icon: &Image) -> ColorImage {
    const LARGEST: u32 = 64;
    let data = icon.data();
    let pixels: Vec<u8> = match icon.format {
        PixelFormat::K8 => data.iter().flat_map(|&k| [k, k, k, 255]).collect(),
        PixelFormat::KA8 => data
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[0], p[0], p[1]])
            .collect(),
        PixelFormat::RGB8 => data
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2], 255])
            .collect(),
        PixelFormat::RGBA8 => data.to_vec(),
        PixelFormat::BGRA8 => data
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[2], p[1], p[0], p[3]])
            .collect(),
    };
    let Some(mut image) = RgbaImage::from_raw(icon.width, icon.height, pixels) else {
        return ColorImage::filled([1, 1], egui::Color32::TRANSPARENT);
    };
    if icon.width > LARGEST || icon.height > LARGEST {
        image = image::imageops::thumbnail(&image, LARGEST, LARGEST);
    }
    ColorImage::from_rgba_unmultiplied(
        [image.width() as usize, image.height() as usize],
        image.as_raw(),
    )
}
