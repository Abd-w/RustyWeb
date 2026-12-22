//! The downloads of this session, and what pages may do with them. `fetch.rs` does the transfer,
//! and `downloads_panel.rs` draws the list.

use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use cookie::{Cookie, SameSite};
use servo::{WebViewId, is_reg_domain};
use url::{Host, Url};

use crate::fetch::{self, Control, Failure, Job, Network, Place, Saved};
use crate::file_names;
use crate::reports::Reporter;

/// What to download, and for whom.
#[derive(Clone)]
pub struct Source {
    pub url: Url,
    /// The page that asked for it. `None` if the user typed the address.
    pub page: Option<Url>,
    /// The page to name to the website. It is empty if `page` does not want that.
    pub referrer: Option<Url>,
    /// The name that the page gives the file.
    pub name: Option<String>,
}

impl Source {
    pub fn new(url: Url, page: Option<Url>) -> Self {
        Self {
            url,
            referrer: page.clone(),
            page,
            name: None,
        }
    }
}

/// A tab that was on its way to an address which looks like a file.
#[derive(Clone)]
pub struct Traveller {
    pub page: WebViewId,
    /// Where it was when it left. If it is elsewhere later, the user went on.
    pub from: Option<Url>,
}

pub enum State {
    Connecting,
    Running,
    Done { size: u64 },
    Failed(String),
    Cancelled,
}

pub struct Download {
    pub id: u64,
    pub source: Source,
    /// The tab that gets the answer if it is a page. While that is open, the list does not show
    /// this download.
    pub traveller: Option<Traveller>,
    pub name: String,
    pub path: PathBuf,
    pub total: Option<u64>,
    pub state: State,
    /// Whether the way to the file already led through another website than that of the page.
    cross_site: bool,
    control: Arc<Control>,
    pace: Pace,
    thread: Option<JoinHandle<()>>,
}

impl Download {
    pub fn is_active(&self) -> bool {
        matches!(self.state, State::Connecting | State::Running)
    }

    pub fn is_visible(&self) -> bool {
        self.traveller.is_none()
    }

    pub fn received(&self) -> u64 {
        self.control.received.load(Ordering::Relaxed)
    }

    /// From 0 to 1, or `None` if the website did not say how large the file is.
    pub fn progress(&self) -> Option<f32> {
        let total = self.total.filter(|total| *total > 0)?;
        Some((self.received() as f64 / total as f64).min(1.0) as f32)
    }

    /// Bytes per second.
    pub fn speed(&self) -> f64 {
        self.pace.speed
    }

    /// The `Cookie` header for the next request. `cookies` are those that belong to `url`.
    pub fn cookie_header(&mut self, url: &Url, cookies: &[Cookie]) -> Option<String> {
        if let Some(page) = &self.source.page {
            self.cross_site |= site(page) != site(url);
        }
        cookie_header(cookies, self.cross_site)
    }
}

/// What the toolbar shows about all downloads together.
pub struct Summary {
    pub active: usize,
    /// `None` if the size of one of the files is not known.
    pub progress: Option<f32>,
    /// Whether something finished since the user last looked at the list.
    pub news: bool,
}

/// A page wants to download more files than the user asked for.
pub struct Question {
    pub site: String,
    pub waiting: Vec<(Source, Option<Traveller>)>,
}

/// The most downloads to keep for the user's answer.
const MAX_WAITING: usize = 100;

pub struct Downloads {
    /// The newest is last.
    list: Vec<Download>,
    last_id: u64,
    pub gate: Gate,
    pub question: Option<Question>,
    pub news: bool,
    network: Network,
}

impl Downloads {
    pub fn new(network: Network) -> Self {
        Self {
            list: Vec::new(),
            last_id: 0,
            gate: Gate::default(),
            question: None,
            news: false,
            network,
        }
    }

    /// Newest first.
    pub fn visible(&self) -> impl Iterator<Item = &Download> {
        self.list.iter().rev().filter(|item| item.is_visible())
    }

    pub fn get_mut(&mut self, id: u64) -> Option<&mut Download> {
        self.list.iter_mut().find(|item| item.id == id)
    }

    pub fn get(&self, id: u64) -> Option<&Download> {
        self.list.iter().find(|item| item.id == id)
    }

    pub fn start(
        &mut self,
        source: Source,
        traveller: Option<Traveller>,
        place: Place,
        reporter: Reporter,
    ) {
        self.last_id += 1;
        let control = Arc::new(Control::default());
        let job = Job {
            id: self.last_id,
            url: source.url.clone(),
            referrer: source.referrer.clone(),
            name: source.name.clone(),
            maybe_page: traveller.is_some(),
            place,
            network: self.network.clone(),
            control: control.clone(),
            reporter,
        };
        self.list.push(Download {
            id: self.last_id,
            name: file_names::choose(source.name.as_deref(), &[&source.url], ""),
            source,
            traveller,
            path: PathBuf::new(),
            total: None,
            state: State::Connecting,
            cross_site: false,
            control,
            pace: Pace::default(),
            thread: Some(std::thread::spawn(move || fetch::run(job))),
        });
    }

    /// The tab goes elsewhere, so an answer that is a page is no longer for it.
    pub fn forget_traveller(&mut self, page: WebViewId) {
        for item in &mut self.list {
            item.traveller.take_if(|traveller| traveller.page == page);
        }
    }

    /// Takes a download out of the list.
    pub fn take(&mut self, id: u64) -> Option<Download> {
        let place = self.list.iter().position(|item| item.id == id)?;
        Some(self.list.remove(place))
    }

    /// The thread says that a download is over. Returns it, unless the user stopped it.
    pub fn finished(&mut self, id: u64, result: Result<Saved, Failure>) -> Option<&Download> {
        let place = self.list.iter().position(|item| item.id == id)?;
        let item = &mut self.list[place];
        match result {
            Ok(saved) => {
                item.name = file_name(&saved.path);
                item.path = saved.path;
                item.state = State::Done { size: saved.size };
                if item.source.url.scheme() == "data" {
                    // This address is the whole file, and nothing needs it any more.
                    item.source.url.set_path("");
                }
            }
            Err(Failure::Error(error)) => item.state = State::Failed(error),
            Err(Failure::Cancelled) => {
                // Unless `cancel` was called, this was the answer to where to put the file.
                if item.is_active() {
                    self.list.remove(place);
                }
                return None;
            }
        }
        self.news = true;
        self.list.get(place)
    }

    pub fn cancel(&mut self, id: u64) {
        if let Some(item) = self.get_mut(id)
            && item.is_active()
        {
            item.state = State::Cancelled;
            item.control.cancel.notify_one();
        }
    }

    /// Cancels everything and gives the threads a moment to delete the unfinished files.
    pub fn stop(&mut self) {
        let ids: Vec<u64> = self.list.iter().map(|item| item.id).collect();
        for id in ids {
            self.cancel(id);
        }
        let deadline = Instant::now() + Duration::from_secs(2);
        for thread in self.list.iter_mut().filter_map(|item| item.thread.take()) {
            // A thread that waits for the user to choose a folder does not end.
            while !thread.is_finished() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }

    pub fn clear_finished(&mut self) {
        self.list.retain(Download::is_active);
    }

    /// How many downloads would be lost now.
    pub fn active(&self) -> usize {
        self.visible().filter(|item| item.is_active()).count()
    }

    pub fn summary(&self) -> Option<Summary> {
        self.visible().next()?;
        let active = || self.visible().filter(|item| item.is_active());
        let (mut received, mut total) = (0, Some(0));
        for item in active() {
            received += item.received();
            total = total.zip(item.total).map(|(sum, size)| sum + size);
        }
        Some(Summary {
            active: active().count(),
            progress: total
                .filter(|total| *total > 0)
                .map(|total| (received as f64 / total as f64).min(1.0) as f32),
            news: self.news,
        })
    }

    pub fn measure(&mut self) {
        let now = Instant::now();
        for item in self.list.iter_mut().filter(|item| item.is_active()) {
            item.pace
                .measure(now, item.control.received.load(Ordering::Relaxed));
        }
    }

    /// Asks the user about a download, or adds it to the question that is open.
    pub fn ask(&mut self, site: String, source: Source, traveller: Option<Traveller>) -> bool {
        let question = self.question.get_or_insert_with(|| Question {
            site: site.clone(),
            waiting: Vec::new(),
        });
        let fits = question.site == site && question.waiting.len() < MAX_WAITING;
        if fits {
            question.waiting.push((source, traveller));
        }
        fits
    }
}

/// Keeps pages from filling the disk. After each click or key press of the user, one download
/// starts without a question.
#[derive(Default)]
pub struct Gate {
    used: bool,
    answers: HashMap<String, bool>,
}

#[derive(Debug, PartialEq)]
pub enum Verdict {
    Start,
    Ask,
    Refuse,
}

impl Gate {
    pub fn user_acted(&mut self) {
        self.used = false;
        // The user may have changed their mind, and gets the question again.
        self.answers.retain(|_, allowed| *allowed);
    }

    pub fn check(&mut self, site: &str) -> Verdict {
        if !std::mem::replace(&mut self.used, true) {
            return Verdict::Start;
        }
        match self.answers.get(site) {
            Some(true) => Verdict::Start,
            Some(false) => Verdict::Refuse,
            None => Verdict::Ask,
        }
    }

    pub fn answer(&mut self, site: String, allowed: bool) {
        self.answers.insert(site, allowed);
    }
}

/// Measures how fast a file arrives.
struct Pace {
    since: Instant,
    received: u64,
    speed: f64,
}

impl Default for Pace {
    fn default() -> Self {
        Self {
            since: Instant::now(),
            received: 0,
            speed: 0.0,
        }
    }
}

impl Pace {
    fn measure(&mut self, now: Instant, received: u64) {
        let time = now.saturating_duration_since(self.since);
        if time < Duration::from_millis(900) {
            return;
        }
        let speed = received.saturating_sub(self.received) as f64 / time.as_secs_f64();
        // The average moves slowly enough to be readable.
        self.speed = if self.speed == 0.0 {
            speed
        } else {
            0.6 * self.speed + 0.4 * speed
        };
        self.since = now;
        self.received = received;
    }
}

fn cookie_header(cookies: &[Cookie], cross_site: bool) -> Option<String> {
    let pairs: Vec<String> = cookies
        .iter()
        // Servo sends these on every link, but a download can leave out what the website does not
        // want to get by way of others.
        .filter(|cookie| !cross_site || cookie.same_site() != Some(SameSite::Strict))
        .map(|cookie| format!("{}={}", cookie.name(), cookie.value()))
        .collect();
    (!pairs.is_empty()).then(|| pairs.join("; "))
}

/// The scheme and the part of the host that one owner has, such as `example.co.uk`.
fn site(url: &Url) -> (String, String) {
    let host = match url.host() {
        Some(Host::Domain(host)) => {
            let mut name = host;
            while !is_reg_domain(name) {
                match name.split_once('.') {
                    Some((_, rest)) => name = rest,
                    None => {
                        name = host;
                        break;
                    }
                }
            }
            name.to_owned()
        }
        Some(address) => address.to_string(),
        None => String::new(),
    };
    (url.scheme().to_owned(), host)
}

/// Where downloads go.
pub fn folder() -> PathBuf {
    dirs::download_dir()
        .or_else(|| Some(dirs::home_dir()?.join("Downloads")))
        .unwrap_or_else(std::env::temp_dir)
}

pub fn file_name(path: &Path) -> String {
    let name = path.file_name().unwrap_or_default();
    name.to_string_lossy().into_owned()
}

/// Opens a file with the program that the user chose for its type.
#[cfg(windows)]
pub fn open(path: &Path) -> io::Result<()> {
    use std::os::windows::process::CommandExt;

    // Explorer opens it like a double click, with the same checks. It reads its arguments in its
    // own way, so the usual quoting does not work.
    Command::new("explorer.exe")
        .raw_arg(format!("\"{}\"", path.display()))
        .spawn()?;
    Ok(())
}

#[cfg(not(windows))]
pub fn open(path: &Path) -> io::Result<()> {
    let mut child = Command::new("xdg-open").arg(path).spawn()?;
    std::thread::spawn(move || child.wait());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn url(text: &str) -> Url {
        Url::parse(text).unwrap()
    }

    #[test]
    fn one_download_per_click_needs_no_question() {
        let mut gate = Gate::default();
        assert_eq!(gate.check("a.com"), Verdict::Start);
        assert_eq!(gate.check("a.com"), Verdict::Ask);
        gate.answer("a.com".into(), false);
        assert_eq!(gate.check("a.com"), Verdict::Refuse);
        assert_eq!(gate.check("b.com"), Verdict::Ask);

        gate.user_acted();
        assert_eq!(gate.check("a.com"), Verdict::Start);
        assert_eq!(gate.check("a.com"), Verdict::Ask);
        gate.answer("a.com".into(), true);
        gate.user_acted();
        assert_eq!(gate.check("a.com"), Verdict::Start);
        assert_eq!(gate.check("a.com"), Verdict::Start);
        assert_eq!(gate.check("b.com"), Verdict::Ask);
    }

    #[test]
    fn strict_cookies_stay_on_their_website() {
        let cookies = [
            Cookie::parse("a=1").unwrap(),
            Cookie::parse("b=2; SameSite=Lax").unwrap(),
            Cookie::parse("c=3; SameSite=Strict; HttpOnly").unwrap(),
        ];
        assert_eq!(cookie_header(&cookies, false).unwrap(), "a=1; b=2; c=3");
        assert_eq!(cookie_header(&cookies, true).unwrap(), "a=1; b=2");
        assert_eq!(cookie_header(&cookies[2..], true), None);
    }

    #[test]
    fn websites_are_compared_by_their_owner() {
        let same = |a, b| site(&url(a)) == site(&url(b));
        assert!(same(
            "https://www.example.com/a",
            "https://files.example.com/b"
        ));
        assert!(same("https://a.example.co.uk/", "https://example.co.uk/"));
        assert!(!same("https://a.co.uk/", "https://b.co.uk/"));
        assert!(!same("https://example.com/", "http://example.com/"));
        assert!(!same("http://127.0.0.1/", "http://10.0.0.1/"));
        assert!(same("http://localhost:1/", "http://localhost:2/"));
    }

    #[test]
    fn the_pace_is_an_average() {
        let mut pace = Pace::default();
        let start = pace.since;
        let second = Duration::from_secs(1);
        pace.measure(start + second / 2, 500);
        assert_eq!(pace.speed, 0.0);
        pace.measure(start + second, 1000);
        assert_eq!(pace.speed, 1000.0);
        pace.measure(start + 2 * second, 3000);
        assert_eq!(pace.speed, 1400.0);
    }
}
