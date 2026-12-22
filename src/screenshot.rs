//! Pictures of a page: what is on screen, or all of it from top to bottom.

use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::rc::Rc;
use std::time::{Duration, Instant};

use image::{RgbaImage, imageops};
use servo::{JSValue, WebView};

use crate::events::{PageEvent, PageEvents};

/// Servo first waits for the page to load completely, which can take forever. After this time the
/// picture shows whatever is on screen.
const IMAGE_TIMEOUT: Duration = Duration::from_millis(1500);
const SCRIPT_TIMEOUT: Duration = Duration::from_secs(4);

/// A picture of a page that never ends stops here, in pixels.
const MAX_HEIGHT: u32 = 20_000;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shot {
    SaveVisible,
    SaveFull,
    CopyVisible,
}

/// A screenshot that is being taken. A full one scrolls through the page and joins the pictures.
/// Making the page as tall as its contents would be simpler, but pages lay themselves out by the
/// height of the window, so that would show a page that looks different.
pub struct Capture {
    pub shot: Shot,
    /// Tells answers to this capture from late ones to an earlier capture.
    pub serial: u64,
    pub deadline: Instant,
    page: WebView,
    events: Rc<PageEvents>,
    waiting_for: Wait,
    full: Option<FullPage>,
}

#[derive(Clone, Copy, PartialEq)]
enum Wait {
    Script,
    Image,
}

pub enum Answer {
    Script(Option<JSValue>),
    Image(Option<RgbaImage>),
}

pub enum Progress {
    Waiting,
    Done(RgbaImage),
    Failed,
}

/// Sizes are in CSS pixels.
struct FullPage {
    height: f64,
    window_height: f64,
    scroll: f64,
    /// The lower end of what is in the picture.
    covered: f64,
    picture: Option<RgbaImage>,
}

impl Capture {
    pub fn start(page: WebView, shot: Shot, serial: u64, events: Rc<PageEvents>) -> Self {
        let mut capture = Self {
            shot,
            serial,
            deadline: Instant::now(),
            page,
            events,
            waiting_for: Wait::Image,
            full: None,
        };
        if shot == Shot::SaveFull {
            capture.run(MEASURE);
        } else {
            capture.request_image();
        }
        capture
    }

    /// While this is true, input would disturb the picture.
    pub fn is_scrolling(&self) -> bool {
        self.shot == Shot::SaveFull
    }

    fn run(&mut self, script: &str) {
        self.waiting_for = Wait::Script;
        self.deadline = Instant::now() + SCRIPT_TIMEOUT;
        let (events, page, serial) = (self.events.clone(), self.page.clone(), self.serial);
        self.page.evaluate_javascript(script, move |result| {
            events.push(
                page,
                PageEvent::Capture(serial, Answer::Script(result.ok())),
            );
        });
    }

    fn request_image(&mut self) {
        self.waiting_for = Wait::Image;
        self.deadline = Instant::now() + IMAGE_TIMEOUT;
        let (events, page, serial) = (self.events.clone(), self.page.clone(), self.serial);
        self.page.take_screenshot(None, move |result| {
            events.push(page, PageEvent::Capture(serial, Answer::Image(result.ok())));
        });
    }

    pub fn answer(&mut self, answer: Answer) -> Progress {
        match (answer, self.waiting_for) {
            (Answer::Script(Some(value)), Wait::Script) => self.scripted(&value),
            (Answer::Script(None), Wait::Script) => Progress::Failed,
            (Answer::Image(Some(image)), Wait::Image) => self.pictured(image),
            (Answer::Image(None), Wait::Image) => Progress::Failed,
            // An answer that came after the time was up.
            _ => Progress::Waiting,
        }
    }

    /// `on_screen` reads the picture that the page last drew.
    pub fn time_is_up(&mut self, on_screen: impl FnOnce() -> Option<RgbaImage>) -> Progress {
        match self.waiting_for {
            Wait::Script => Progress::Failed,
            Wait::Image => on_screen().map_or(Progress::Failed, |image| self.pictured(image)),
        }
    }

    fn scripted(&mut self, value: &JSValue) -> Progress {
        match (&mut self.full, value) {
            (None, JSValue::Array(sizes)) => {
                let [JSValue::Number(height), JSValue::Number(window_height)] = sizes[..] else {
                    return Progress::Failed;
                };
                if window_height < 1.0 {
                    return Progress::Failed;
                }
                self.full = Some(FullPage {
                    height: height.max(window_height),
                    window_height,
                    scroll: 0.0,
                    covered: 0.0,
                    picture: None,
                });
                self.scroll_to(0.0);
                Progress::Waiting
            }
            // The page can stop before the requested place, at its end.
            (Some(full), JSValue::Number(scroll)) => {
                full.scroll = *scroll;
                self.request_image();
                Progress::Waiting
            }
            _ => Progress::Failed,
        }
    }

    fn scroll_to(&mut self, place: f64) {
        self.run(&SCROLL.replace("PLACE", &place.to_string()));
    }

    fn pictured(&mut self, image: RgbaImage) -> Progress {
        let Some(full) = &mut self.full else {
            return Progress::Done(image);
        };
        let next = full.add(&image);
        match next {
            Some(place) => {
                self.scroll_to(place);
                Progress::Waiting
            }
            None => Progress::Done(full.picture.take().expect("a picture was just added")),
        }
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        if self.shot == Shot::SaveFull {
            self.page.evaluate_javascript(RESTORE, |_| {});
        }
    }
}

impl FullPage {
    /// Adds a picture of the window and returns where to scroll next, or `None` at the end.
    fn add(&mut self, image: &RgbaImage) -> Option<f64> {
        let scale = f64::from(image.height()) / self.window_height;
        let picture = self.picture.get_or_insert_with(|| {
            let height = (self.height * scale).round() as u32;
            RgbaImage::new(image.width(), height.clamp(image.height(), MAX_HEIGHT))
        });
        let top = (self.scroll * scale).round() as i64;
        imageops::replace(picture, image, 0, top);

        let covered = self.scroll + self.window_height;
        // A page can refuse to scroll further, or lie about where it is.
        let stuck = covered.is_nan() || covered < self.covered + 1.0;
        self.covered = covered;
        let complete = stuck
            || covered >= self.height - 1.0
            || top + i64::from(image.height()) >= i64::from(picture.height());
        (!complete).then_some(covered)
    }
}

/// Returns the height of the page and of the window. Sticky parts go to their normal place, so
/// they appear only once.
const MEASURE: &str = r"(() => {
    const saved = { x: scrollX, y: scrollY, styles: [], fixed: [] };
    document[Symbol.for('browser screenshot')] = saved;
    for (const element of document.querySelectorAll('body *')) {
        const position = getComputedStyle(element).position;
        if (position === 'fixed') saved.fixed.push(element);
        if (position === 'sticky') {
            saved.styles.push([element, element.getAttribute('style')]);
            element.style.setProperty('position', 'relative', 'important');
            element.style.setProperty('inset', 'auto', 'important');
        }
    }
    const root = document.scrollingElement || document.documentElement;
    return [root.scrollHeight, innerHeight];
})()";

/// Returns where the page scrolled to. Fixed parts stay in the first picture only.
const SCROLL: &str = r"(() => {
    const saved = document[Symbol.for('browser screenshot')];
    if (PLACE > 0) {
        for (const element of saved.fixed.splice(0)) {
            saved.styles.push([element, element.getAttribute('style')]);
            element.style.setProperty('visibility', 'hidden', 'important');
        }
    }
    scrollTo({ left: saved.x, top: PLACE, behavior: 'instant' });
    return scrollY;
})()";

const RESTORE: &str = r"(() => {
    const key = Symbol.for('browser screenshot');
    const saved = document[key];
    if (!saved) return;
    for (const [element, style] of saved.styles.reverse()) {
        if (style === null) element.removeAttribute('style');
        else element.setAttribute('style', style);
    }
    scrollTo({ left: saved.x, top: saved.y, behavior: 'instant' });
    delete document[key];
})()";

/// Saves a picture in the user's folder for screenshots. This takes a while for a large one.
pub fn save(image: &RgbaImage) -> Result<PathBuf, String> {
    let folder = folder().ok_or("there is no folder for pictures")?;
    std::fs::create_dir_all(&folder).map_err(|error| error.to_string())?;
    let name = chrono::Local::now()
        .format("Screenshot %Y-%m-%d %H%M%S")
        .to_string();
    let path = free_path(&folder, &name);
    image.save(&path).map_err(|error| error.to_string())?;
    Ok(path)
}

/// `Pictures\Screenshots`, where Windows puts its own screenshots.
fn folder() -> Option<PathBuf> {
    let pictures = dirs::picture_dir().or_else(|| Some(dirs::home_dir()?.join("Pictures")))?;
    Some(pictures.join("Screenshots"))
}

fn free_path(folder: &Path, name: &str) -> PathBuf {
    let mut path = folder.join(format!("{name}.png"));
    let mut number = 2;
    while path.exists() {
        path = folder.join(format!("{name} ({number}).png"));
        number += 1;
    }
    path
}

/// Opens the file manager with the file selected.
#[cfg(windows)]
pub fn show_in_folder(path: &Path) -> io::Result<()> {
    use std::os::windows::process::CommandExt;

    // Explorer reads its arguments in its own way, so the usual quoting does not work.
    Command::new("explorer.exe")
        .raw_arg(format!("/select,\"{}\"", path.display()))
        .spawn()?;
    Ok(())
}

#[cfg(not(windows))]
pub fn show_in_folder(path: &Path) -> io::Result<()> {
    let folder = path.parent().unwrap_or(path);
    let mut child = Command::new("xdg-open").arg(folder).spawn()?;
    std::thread::spawn(move || child.wait());
    Ok(())
}

#[cfg(test)]
mod tests {
    use image::Rgba;

    use super::*;

    fn window(color: u8) -> RgbaImage {
        RgbaImage::from_pixel(2, 100, Rgba([color, 0, 0, 255]))
    }

    fn page(height: f64) -> FullPage {
        FullPage {
            height,
            window_height: 50.0,
            scroll: 0.0,
            covered: 0.0,
            picture: None,
        }
    }

    #[test]
    fn a_full_page_is_joined_from_overlapping_parts() {
        let mut full = page(120.0);
        assert_eq!(full.add(&window(1)), Some(50.0));
        full.scroll = 50.0;
        assert_eq!(full.add(&window(2)), Some(100.0));
        // The page ends before 100, so the last part overlaps the one before.
        full.scroll = 70.0;
        assert_eq!(full.add(&window(3)), None);

        let picture = full.picture.unwrap();
        assert_eq!(picture.height(), 240);
        for (row, color) in [(0, 1), (99, 1), (100, 2), (139, 2), (140, 3), (239, 3)] {
            assert_eq!(picture.get_pixel(0, row).0[0], color, "row {row}");
        }
    }

    #[test]
    fn a_short_page_needs_one_part() {
        assert_eq!(page(50.0).add(&window(1)), None);
    }

    #[test]
    fn a_page_that_does_not_scroll_stops() {
        let mut full = page(1000.0);
        assert_eq!(full.add(&window(1)), Some(50.0));
        // It stays at the top.
        assert_eq!(full.add(&window(1)), None);
    }

    #[test]
    fn an_endless_page_stops() {
        let mut full = page(1e9);
        let mut parts = 1;
        while let Some(place) = full.add(&window(1)) {
            full.scroll = place;
            parts += 1;
        }
        assert_eq!(parts, MAX_HEIGHT / 100);
        assert_eq!(full.picture.unwrap().height(), MAX_HEIGHT);
    }

    #[test]
    fn a_name_in_use_gets_a_number() {
        let folder = std::env::temp_dir().join(format!("shots-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("a.png"), "").unwrap();
        assert_eq!(free_path(&folder, "a"), folder.join("a (2).png"));
        assert_eq!(free_path(&folder, "b"), folder.join("b.png"));
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
