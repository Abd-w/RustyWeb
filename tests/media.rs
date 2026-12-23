//! Opens pages without a window, and plays real files in them with the player of the browser.
//!
//! The pages are in `media/tests/pages`. Each logs a line for every check, and "DONE" at the end.

use std::cell::{Cell, RefCell};
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Component, Path};
use std::rc::Rc;
use std::thread;
use std::time::{Duration, Instant};

use dpi::PhysicalSize;
use rustyweb_media::live::questions::{self, Asker};
use rustyweb_media::live::{self, InUse};
use servo::{
    ConsoleLogLevel, PermissionFeature, PermissionRequest, Preferences, RenderingContext,
    ServoBuilder, SoftwareRenderingContext, WebView, WebViewBuilder, WebViewDelegate,
};

#[path = "../src/media/mod.rs"]
mod media;

const ALL: &str = "files.html web-audio.html mse-dom.html mse.html?muted camera.html camera.html?deny camera.html?leave camera.html?keep camera.html?back camera.html?late call.html";

const TIME: Duration = Duration::from_secs(60);

/// Servo can only be started once in a program, so all pages are in one test.
#[test]
fn pages_play_files() {
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    media::install();
    live::use_fake_devices(true);
    let port = serve();
    let context = Rc::new(SoftwareRenderingContext::new(PhysicalSize::new(640, 480)).unwrap());
    context.make_current().unwrap();
    // The features that the browser switches on, see `preferences` in `src/browser.rs`.
    let preferences = Preferences {
        network_http_proxy_uri: String::new(),
        dom_webrtc_enabled: true,
        dom_intersection_observer_enabled: true,
        dom_indexeddb_enabled: true,
        dom_adoptedstylesheet_enabled: true,
        dom_fontface_enabled: true,
        dom_visual_viewport_enabled: true,
        dom_offscreen_canvas_enabled: true,
        dom_async_clipboard_enabled: true,
        dom_exec_command_enabled: true,
        dom_webgl2_enabled: true,
        ..Preferences::default()
    };
    let servo = ServoBuilder::default().preferences(preferences).build();

    let pages = std::env::var("PAGES").unwrap_or_else(|_| ALL.into());
    let mut failures = Vec::new();
    for page in pages.split_whitespace() {
        let log = Rc::new(Log::default());
        let address = if page.contains("://") {
            page.into()
        } else {
            format!("http://127.0.0.1:{port}/pages/{page}")
        };
        let webview = WebViewBuilder::new(&servo, context.clone())
            .delegate(log.clone())
            .url(url::Url::parse(&address).unwrap())
            .build();
        let start = Instant::now();
        while !log.is_done.get() && start.elapsed() < TIME {
            servo.spin_event_loop();
            log.answer_late(&webview);
            thread::sleep(Duration::from_millis(1));
        }
        println!("{page}: {:.1?}", start.elapsed());
        if page.ends_with("?back") && log.questions.get() != 4 {
            failures.push(format!(
                "{page}: the page asked {} times for a device",
                log.questions.get()
            ));
        }
        if !log.is_done.get() {
            failures.push(format!("{page}: not done after {TIME:?}"));
        }
        failures.extend(
            log.failures
                .take()
                .into_iter()
                .map(|text| format!("{page}: {text}")),
        );
        let is_unused = || {
            let start = Instant::now();
            while live::in_use() != InUse::default() && start.elapsed() < Duration::from_secs(5) {
                servo.spin_event_loop();
                thread::sleep(Duration::from_millis(1));
            }
            live::in_use() == InUse::default()
        };
        if page.ends_with("?leave") && !is_unused() {
            failures.push(format!(
                "{page}: a device goes on after the user left the page"
            ));
        }
        if page.ends_with("?keep") && live::in_use() == InUse::default() {
            failures.push(format!("{page}: no device is in use"));
        }
        drop(webview);
        if !is_unused() {
            failures.push(format!(
                "{page}: a device goes on after the page was closed"
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[derive(Default)]
struct Log {
    is_done: Cell<bool>,
    failures: RefCell<Vec<String>>,
    questions: Cell<usize>,
    unanswered: RefCell<Option<(PermissionRequest, Asker)>>,
}

impl Log {
    /// Allows what a page asked for before the user left it, once they are back.
    fn answer_late(&self, webview: &WebView) {
        let is_back = webview.url().is_some_and(|url| url.query() == Some("late"));
        let is_over = |(_, asker): &mut (_, Asker)| asker.visit.is_over();
        if is_back && let Some((request, _)) = self.unanswered.borrow_mut().take_if(is_over) {
            request.allow();
        }
    }
}

impl WebViewDelegate for Log {
    fn notify_new_frame_ready(&self, webview: WebView) {
        webview.paint();
    }

    /// As the user would answer.
    fn request_permission(&self, webview: WebView, request: PermissionRequest) {
        let is_known = matches!(
            request.feature(),
            PermissionFeature::Camera | PermissionFeature::Microphone
        );
        self.questions.set(self.questions.get() + 1);
        let feature = format!("{:?}", request.feature());
        let asker = questions::asker(webview.id().to_string(), feature);
        let asker = asker.expect("the question comes with the page that asks");
        let address = url::Url::parse(&asker.address).unwrap();
        if address.query() == Some("late") {
            *self.unanswered.borrow_mut() = Some((request, asker));
            return;
        }
        let is_denied = address.query() == Some("deny");
        if is_known && !is_denied {
            request.allow();
        } else {
            request.deny();
        }
    }

    fn show_console_message(&self, _: WebView, level: ConsoleLogLevel, message: String) {
        println!("  {message}");
        if message.contains("FAIL") || matches!(level, ConsoleLogLevel::Error) {
            self.failures.borrow_mut().push(message.clone());
        }
        if message.starts_with("DONE") {
            self.is_done.set(true);
        }
    }

    fn notify_crashed(&self, _: WebView, reason: String, _: Option<String>) {
        self.failures.borrow_mut().push(format!("crash: {reason}"));
        self.is_done.set(true);
    }
}

/// Serves `media/tests`. Paths below `/whole/` ignore range requests, as simple servers do.
fn serve() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            thread::spawn(move || {
                // The browser closes the connection when it has enough.
                let _ = answer(stream);
            });
        }
    });
    port
}

fn answer(mut stream: TcpStream) -> std::io::Result<()> {
    let mut path = String::new();
    let mut range = None;
    for line in BufReader::new(stream.try_clone()?).lines() {
        let line = line?;
        if line.is_empty() {
            break;
        }
        if let Some(rest) = line.strip_prefix("GET ") {
            path = rest.split([' ', '?']).next().unwrap_or_default().into();
        }
        if let Some((name, value)) = line.split_once(':')
            && name.eq_ignore_ascii_case("range")
        {
            range = value
                .trim()
                .strip_prefix("bytes=")
                .and_then(|range| range.split('-').next()?.parse::<usize>().ok());
        }
    }
    let path = path.trim_start_matches('/');
    let (path, range) = match path.strip_prefix("whole/") {
        Some(path) => (path, None),
        None => (path, range),
    };
    let is_inside = Path::new(path)
        .components()
        .all(|part| matches!(part, Component::Normal(_)));
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("media/tests");
    let body = is_inside
        .then(|| std::fs::read(root.join(path)).ok())
        .flatten();
    let Some(body) = body else {
        return stream.write_all(
            b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        );
    };
    let kind = match path.rsplit('.').next().unwrap_or_default() {
        "html" => "text/html",
        "js" => "text/javascript",
        "mp4" => "video/mp4",
        "webm" => "video/webm",
        "mp3" => "audio/mpeg",
        "wav" => "audio/wav",
        _ => "application/octet-stream",
    };
    let len = body.len();
    let start = range.unwrap_or(0).min(len);
    let status = match range {
        Some(_) => format!(
            "206 Partial Content\r\nContent-Range: bytes {start}-{}/{len}",
            len.saturating_sub(1)
        ),
        None => "200 OK".into(),
    };
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        len - start
    )?;
    stream.write_all(&body[start..])
}
