//! Opens a page with CSS masks in Servo, without a window. Every masked box on it has another one
//! next to it that must look the same, but is made without a mask.

use std::cell::RefCell;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::rc::Rc;
use std::thread;
use std::time::{Duration, Instant};

use dpi::PhysicalSize;
use euclid::Scale;
use image::RgbaImage;
use servo::{
    JSValue, LoadStatus, Preferences, RenderingContext, Servo, ServoBuilder,
    SoftwareRenderingContext, WebView, WebViewBuilder,
};
use url::Url;

const TIME: Duration = Duration::from_secs(60);

/// The name of every line, and where its two boxes are.
const PLACES: &str = r#"JSON.stringify([...document.querySelectorAll("div")].map((line) => {
    const [masked, expected] = [...line.children].map((box) => {
        const { left, top } = box.getBoundingClientRect();
        return [left, top];
    });
    return [line.innerText.trim(), masked, expected];
}))"#;

const WIDTH: u32 = 60;
const HEIGHT: u32 = 40;

/// Servo can only be started once in a program, so both sizes are in one test.
#[test]
fn masked_boxes_look_as_expected() {
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    let port = serve();
    let preferences = Preferences {
        network_http_proxy_uri: String::new(),
        ..Preferences::default()
    };
    let servo = ServoBuilder::default().preferences(preferences).build();

    let mut wrong = Vec::new();
    for scale in [1, 2] {
        let size = PhysicalSize::new(1240 * scale, 500 * scale);
        let context = Rc::new(SoftwareRenderingContext::new(size).unwrap());
        context.make_current().unwrap();
        let view = WebViewBuilder::new(&servo, context)
            .hidpi_scale_factor(Scale::new(scale as f32))
            .url(Url::parse(&format!("http://127.0.0.1:{port}/")).unwrap())
            .build();
        wait(&servo, || view.load_status() == LoadStatus::Complete);
        let places = run(&servo, &view, PLACES);
        let lines: Vec<(String, [f32; 2], [f32; 2])> = serde_json::from_str(&places).unwrap();
        assert!(lines.len() > 30);

        // This waits for all images that are on the page.
        let picture = capture(&servo, &view);
        for (name, masked, expected) in lines {
            let cut = |[x, y]: [f32; 2]| {
                let place = |position: f32| (position * scale as f32).round() as u32;
                let (width, height) = (WIDTH * scale, HEIGHT * scale);
                image::imageops::crop_imm(&picture, place(x), place(y), width, height).to_image()
            };
            let difference = compare(&cut(masked), &cut(expected));
            println!("{scale}x {name}: {difference:?}");
            // The edges may be smoothed a little differently.
            if difference.mean > 2.0 || difference.very_different > 40 * scale {
                wrong.push(format!("{scale}x {name}: {difference:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[derive(Debug)]
struct Difference {
    /// How far the colors are apart, out of 255.
    mean: f32,
    /// The number of pixels that are far apart.
    very_different: u32,
}

fn compare(one: &RgbaImage, other: &RgbaImage) -> Difference {
    let mut sum = 0;
    let mut very_different = 0;
    for (one, other) in one.pixels().zip(other.pixels()) {
        // The boxes are red, so that green tells how much of them can be seen.
        let difference = one[1].abs_diff(other[1]);
        sum += u32::from(difference);
        very_different += u32::from(difference > 60);
    }
    Difference {
        mean: sum as f32 / (one.width() * one.height()) as f32,
        very_different,
    }
}

fn capture(servo: &Servo, view: &WebView) -> RgbaImage {
    let answer = Rc::new(RefCell::new(None));
    let place = answer.clone();
    view.take_screenshot(None, move |result| *place.borrow_mut() = Some(result));
    wait(servo, || {
        view.paint();
        answer.borrow().is_some()
    });
    answer.take().unwrap().unwrap()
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
    let (status, kind, body): (_, _, &[u8]) = match request.split(' ').nth(1).unwrap_or_default() {
        "/" => (
            "200 OK",
            "text/html",
            include_bytes!("pages/masks/index.html"),
        ),
        "/icon.svg" => (
            "200 OK",
            "image/svg+xml",
            include_bytes!("pages/masks/icon.svg"),
        ),
        "/red.svg" => (
            "200 OK",
            "image/svg+xml",
            include_bytes!("pages/masks/red.svg"),
        ),
        "/icon.png" => (
            "200 OK",
            "image/png",
            include_bytes!("pages/masks/icon.png"),
        ),
        "/red.png" => ("200 OK", "image/png", include_bytes!("pages/masks/red.png")),
        "/broken.svg" => ("200 OK", "image/svg+xml", b"<svg"),
        _ => ("404 Not Found", "text/plain", b"nothing here"),
    };
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    )?;
    stream.write_all(body)
}
