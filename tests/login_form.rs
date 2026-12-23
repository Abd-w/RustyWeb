//! Opens login pages in Servo, without a window, and fills them in with the script of the browser.
//! It must not give a login to a page that its website has shut out, however the page is written.

use std::cell::RefCell;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::rc::Rc;
use std::thread;
use std::time::{Duration, Instant};

use dpi::PhysicalSize;
use servo::{
    JSValue, LoadStatus, Preferences, RenderingContext, Servo, ServoBuilder,
    SoftwareRenderingContext, UserContentManager, UserScript, WebView, WebViewBuilder,
};
use url::Url;

const MARK_SCRIPT: &str = include_str!("../src/shut_out.js");
const FORM_SCRIPT: &str = include_str!("../src/login_form.js");
const TIME: Duration = Duration::from_secs(60);

const FORM: &str = r#"<form><input name="username"/><input type="password"/></form>"#;

/// Servo can only be started once in a program, so all pages are in one test.
#[test]
fn only_pages_of_the_website_get_a_login() {
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    let port = serve();
    let context = Rc::new(SoftwareRenderingContext::new(PhysicalSize::new(640, 480)).unwrap());
    context.make_current().unwrap();
    let preferences = Preferences {
        network_http_proxy_uri: String::new(),
        ..Preferences::default()
    };
    let servo = ServoBuilder::default().preferences(preferences).build();
    let scripts = Rc::new(UserContentManager::new(&servo));
    scripts.add_script(Rc::new(UserScript::new(MARK_SCRIPT.to_owned(), None)));

    for (page, expected) in [
        ("html", "filled"),
        ("xhtml", "filled"),
        ("html/sandbox", "elsewhere"),
        ("xhtml/sandbox", "elsewhere"),
    ] {
        let site = format!("http://127.0.0.1:{port}");
        let view = WebViewBuilder::new(&servo, context.clone())
            .user_content_manager(scripts.clone())
            .url(Url::parse(&format!("{site}/{page}")).unwrap())
            .build();
        wait(&servo, || view.load_status() == LoadStatus::Complete);
        let fill = format!("({FORM_SCRIPT})('fill', '{site}', 'ann', 'secret')");
        assert_eq!(run(&servo, &view, &fill), expected, "{page}");
    }

    // A text field must not get a password that has a better place, whatever it is called.
    for (page, expected) in [("html/note", "|secret"), ("html/shown", "secret")] {
        let site = format!("http://127.0.0.1:{port}");
        let view = WebViewBuilder::new(&servo, context.clone())
            .user_content_manager(scripts.clone())
            .url(Url::parse(&format!("{site}/{page}")).unwrap())
            .build();
        wait(&servo, || view.load_status() == LoadStatus::Complete);
        let fill = format!("({FORM_SCRIPT})('fill', '{site}', 'ann', 'secret')");
        assert_eq!(run(&servo, &view, &fill), "filled", "{page}");
        let read = "[...document.querySelectorAll('[name^=pwd]')].map((f) => f.value).join('|')";
        assert_eq!(run(&servo, &view, read), expected, "{page}");
    }
}

fn run(servo: &Servo, view: &WebView, script: &str) -> String {
    let answer = Rc::new(RefCell::new(None));
    let place = answer.clone();
    view.evaluate_javascript(script, move |result| *place.borrow_mut() = Some(result));
    wait(servo, || answer.borrow().is_some());
    match answer.take() {
        Some(Ok(JSValue::String(text))) => text,
        other => panic!("unexpected answer: {other:?}"),
    }
}

fn wait(servo: &Servo, is_done: impl Fn() -> bool) {
    let start = Instant::now();
    while !is_done() {
        assert!(start.elapsed() < TIME, "nothing happened");
        servo.spin_event_loop();
        thread::sleep(Duration::from_millis(1));
    }
}

fn serve() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let _ = answer(stream);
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
    let (kind, body) = if request.contains("/xhtml") {
        // It has no head, and tries to look like a page of the website.
        let body = format!(
            r#"<html xmlns="http://www.w3.org/1999/xhtml"><body><script>origin = location.origin</script>{FORM}</body></html>"#
        );
        ("application/xhtml+xml", body)
    } else {
        let script = "<script>origin = location.origin</script>";
        let form = if request.contains("/note") {
            r#"<form><input name="username"/><input name="pwd_note"/><input type="password" name="pwd"/></form>"#
        } else if request.contains("/shown") {
            r#"<form><input name="username"/><input type="text" name="pwd"/></form>"#
        } else {
            FORM
        };
        ("text/html", format!("<!DOCTYPE html>{script}{form}"))
    };
    let sandbox = if request.contains("sandbox") {
        "Content-Security-Policy: sandbox allow-scripts\r\n"
    } else {
        ""
    };
    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: {kind}\r\n{sandbox}Content-Length: {}\r\n\
         Connection: close\r\n\r\n{body}",
        body.len()
    )
}
