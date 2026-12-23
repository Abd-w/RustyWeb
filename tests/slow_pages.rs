//! Opens pages without a window that arrive slowly, and pages with scripts that never finish.
//!
//! What has come of a page must be shown, but not without its style. The scripts must end when
//! their tab is closed, and other pages that share their thread must go on.

use std::cell::RefCell;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use dpi::PhysicalSize;
use servo::{
    CreateNewWebViewRequest, DeviceIntRect, JSValue, LoadStatus, Preferences, RenderingContext,
    Servo, ServoBuilder, SoftwareRenderingContext, WebView, WebViewBuilder, WebViewDelegate,
};
use url::Url;

const TIME: Duration = Duration::from_secs(60);
const RED: [u8; 3] = [255, 0, 0];
const WHITE: [u8; 3] = [255, 255, 255];

/// The server holds back the slow parts until this is set.
static GO_ON: AtomicBool = AtomicBool::new(false);

const RED_BLOCK: &str = r#"<div style="background: red; height: 300px"></div>"#;
const BLOCK: &str = r#"<div id="block" style="height: 300px">Without style</div>"#;

/// Each script never finishes. They are different because each is ended in another place of Servo.
const LOOPS: [&str; 8] = [
    "<script>while (true) {}</script>",
    "<script type=module>while (true) {}</script>",
    "<script>setInterval(() => { while (true) {} })</script>",
    "<script>requestAnimationFrame(() => { while (true) {} })</script>",
    "<script>(async () => { while (true) await null })()</script>",
    "<script>import('data:text/javascript,while (true) {}')</script>",
    "<script>customElements.define('x-y', class extends HTMLElement { constructor() { super(); \
     while (true) {} } }); document.createElement('x-y')</script>",
    "<script>new ReadableStream({ start(it) { it.enqueue(1) } }, { size() { while (true) {} } })\
     </script>",
];

/// Servo can only be started once in a program, so all pages are in one test.
#[test]
fn slow_pages_are_shown_and_left() {
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    let port = serve();
    let context = Rc::new(SoftwareRenderingContext::new(PhysicalSize::new(640, 480)).unwrap());
    context.make_current().unwrap();
    let preferences = Preferences {
        network_http_proxy_uri: String::new(),
        ..Preferences::default()
    };
    let servo = ServoBuilder::default().preferences(preferences).build();
    let tabs = Rc::new(Tabs {
        context: context.clone(),
        opened: RefCell::default(),
    });
    let open = |page: &str| {
        let view = WebViewBuilder::new(&servo, context.clone())
            .delegate(tabs.clone())
            .url(Url::parse(&format!("http://127.0.0.1:{port}/{page}")).unwrap())
            .build();
        view.show();
        view
    };

    for page in ["rest", "rest-of-long", "script"] {
        GO_ON.store(false, Ordering::SeqCst);
        let view = open(page);
        wait(&servo, page, || color(&context, &view) == RED);
        assert_ne!(view.load_status(), LoadStatus::Complete, "{page}");
        GO_ON.store(true, Ordering::SeqCst);
        wait(&servo, page, || view.load_status() == LoadStatus::Complete);
    }

    for page in ["style", "import"] {
        GO_ON.store(false, Ordering::SeqCst);
        let view = open(page);
        let start = Instant::now();
        wait(&servo, page, || {
            assert_eq!(color(&context, &view), WHITE, "{page}");
            start.elapsed() > Duration::from_secs(1)
        });
        GO_ON.store(true, Ordering::SeqCst);
        wait(&servo, page, || color(&context, &view) == RED);
    }

    // Pages that a page opened share its thread.
    let opener = open("opener");
    wait(&servo, "opener", || {
        opener.load_status() == LoadStatus::Complete
    });
    for (index, script) in LOOPS.iter().enumerate() {
        run(&servo, &opener, &format!("open('/loop/{index}'); 1"));
        wait(&servo, script, || tabs.opened.borrow().is_some());
        spin(&servo, Duration::from_secs(1));
        // An answer comes only when the thread is free.
        let answer = ask(&opener, "2");
        spin(&servo, Duration::from_millis(500));
        assert!(answer.borrow().is_none(), "this does not loop: {script}");
        drop(tabs.opened.take());
        wait(&servo, script, || answer.borrow().is_some());
        run(&servo, &opener, "3");
    }

    // Another page of the website in the same tab.
    let view = open("loop/0");
    spin(&servo, Duration::from_secs(1));
    view.load(Url::parse(&format!("http://127.0.0.1:{port}/rest")).unwrap());
    wait(&servo, "another page", || color(&context, &view) == RED);
}

/// Keeps the page that was opened last by another page.
struct Tabs {
    context: Rc<SoftwareRenderingContext>,
    opened: RefCell<Option<WebView>>,
}

impl WebViewDelegate for Tabs {
    fn request_create_new(&self, _: WebView, request: CreateNewWebViewRequest) {
        let view = request.builder(self.context.clone()).build();
        view.show();
        *self.opened.borrow_mut() = Some(view);
    }
}

/// The color of the page at a place inside of the block.
fn color(context: &SoftwareRenderingContext, view: &WebView) -> [u8; 3] {
    view.paint();
    let size = context.size2d().to_i32();
    let image = context
        .read_to_image(DeviceIntRect::from_size(size))
        .unwrap();
    let [red, green, blue, _] = image.get_pixel(320, 200).0;
    [red, green, blue]
}

type Answer = Rc<RefCell<Option<Result<JSValue, servo::JavaScriptEvaluationError>>>>;

fn ask(view: &WebView, script: &str) -> Answer {
    let answer = Rc::new(RefCell::new(None));
    let place = answer.clone();
    view.evaluate_javascript(script, move |result| *place.borrow_mut() = Some(result));
    answer
}

fn run(servo: &Servo, view: &WebView, script: &str) {
    let answer = ask(view, script);
    wait(servo, script, || answer.borrow().is_some());
    let answer = answer.take();
    assert!(matches!(answer, Some(Ok(_))), "{script}: {answer:?}");
}

fn spin(servo: &Servo, time: Duration) {
    let start = Instant::now();
    wait(servo, "time", || start.elapsed() > time);
}

fn wait(servo: &Servo, what: &str, is_done: impl Fn() -> bool) {
    let start = Instant::now();
    while !is_done() {
        assert!(start.elapsed() < TIME, "nothing happened: {what}");
        servo.spin_event_loop();
        thread::sleep(Duration::from_millis(1));
    }
}

fn serve() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            thread::spawn(|| answer(stream));
        }
    });
    port
}

fn answer(mut stream: TcpStream) -> std::io::Result<()> {
    let mut lines = BufReader::new(stream.try_clone()?).lines();
    let request = lines.next().transpose()?.unwrap_or_default();
    while lines
        .next()
        .transpose()?
        .is_some_and(|line| !line.is_empty())
    {}
    let path = request.split(' ').nth(1).unwrap_or_default();
    let long = "x".repeat(4000);
    // The second part is held back.
    let (kind, first, second) = match path {
        "/rest" => ("html", format!("<!DOCTYPE html>{RED_BLOCK}"), "End"),
        "/rest-of-long" => (
            "html",
            format!("<!DOCTYPE html><!--{long}-->{RED_BLOCK}"),
            "End",
        ),
        "/script" => (
            "html",
            format!("<!DOCTYPE html>{RED_BLOCK}<script src=held.js></script>End"),
            "",
        ),
        "/style" => (
            "html",
            format!("<!DOCTYPE html><link rel=stylesheet href=held.css><body>{BLOCK}"),
            "",
        ),
        "/import" => (
            "html",
            format!("<!DOCTYPE html><link rel=stylesheet href=import.css><body>{BLOCK}"),
            "",
        ),
        "/import.css" => ("css", "@import 'held.css';".to_owned(), ""),
        "/held.css" => ("css", String::new(), "#block { background: red }"),
        "/held.js" => ("javascript", String::new(), "1"),
        _ => {
            let index = path
                .strip_prefix("/loop/")
                .and_then(|index| index.parse().ok());
            let script = index.map_or("", |index: usize| LOOPS[index]);
            ("html", format!("<!DOCTYPE html>{script}"), "")
        }
    };
    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: text/{kind}; charset=utf-8\r\nCache-Control: no-store\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{first}",
        first.len() + second.len()
    )?;
    if !second.is_empty() {
        while !GO_ON.load(Ordering::SeqCst) {
            thread::sleep(Duration::from_millis(1));
        }
    }
    write!(stream, "{second}")
}
