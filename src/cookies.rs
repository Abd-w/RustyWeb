//! Keeps the user signed in after a crash. Servo writes its cookies to a file only when it exits
//! properly. This asks Servo every now and then for the cookies of the websites in use, and writes
//! them to another file. If the last run ended without Servo's file, they go back to Servo at the
//! next start, before the first page loads. Servo's own file is never touched.
//!
//! Servo gives out cookies only by address. A cookie for a folder of a website that no page has
//! loaded anything from is missed, and then stays as it was after the last proper exit.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::{Duration, Instant};

use cookie::{Cookie, Expiration, time};
use serde_json::{Value, json};
use servo::{CookieSource, SiteData, SiteDataManager, StorageType};
use url::Url;

const FILE_NAME: &str = "cookies-of-this-run.json";
const SERVO_FILE: &str = "engine/cookie_jar.json";
/// How long after a request to write the file, so that a page that loads causes one write.
const DELAY: Duration = Duration::from_secs(10);
/// Few websites have cookies for a folder, and none for many.
const MOST_FOLDERS: usize = 16;

/// The websites that something was loaded from, and the folders on them.
#[derive(Default)]
pub struct Visited(BTreeMap<String, BTreeSet<String>>);

impl Visited {
    pub fn add(&mut self, url: &Url) {
        let Some(host) = url.host_str() else {
            return;
        };
        if !matches!(url.scheme(), "http" | "https") {
            return;
        }
        let folders = match self.0.get_mut(host) {
            Some(folders) => folders,
            None => self.0.entry(host.to_owned()).or_default(),
        };
        let folder = url.path().rfind('/').map_or("/", |end| &url.path()[..=end]);
        if folders.len() < MOST_FOLDERS && !folders.contains(folder) {
            folders.insert(folder.to_owned());
        }
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// The cookies of one host.
#[derive(Clone, Default)]
struct Host {
    folders: BTreeSet<String>,
    /// As a website would write them.
    cookies: Vec<Cookie<'static>>,
}

struct Kept {
    path: PathBuf,
    hosts: BTreeMap<String, Host>,
    /// The websites that had cookies at the start, such as `example.com` for all names below it.
    old_sites: Vec<String>,
    /// What the file has now.
    written: String,
    /// Goes up when the user clears cookies, since answers from before no longer count.
    round: u64,
}

pub struct CookieKeeper {
    kept: Rc<RefCell<Kept>>,
    save_at: Option<Instant>,
}

impl CookieKeeper {
    /// Gives Servo the cookies that it lost in a crash.
    pub fn start(profile: &Path, manager: &SiteDataManager) -> Self {
        let path = profile.join(FILE_NAME);
        let mut hosts = BTreeMap::new();
        if is_newer(&path, &profile.join(SERVO_FILE)) {
            hosts = fs::read(&path).map_or_else(|_| BTreeMap::new(), |text| read(&text));
            for (name, host) in &hosts {
                restore(name, host, manager);
            }
        } else {
            let _ = fs::remove_file(&path);
        }
        let old_sites = manager.site_data(StorageType::Cookies);
        let kept = Kept {
            path,
            hosts,
            old_sites: old_sites.iter().map(SiteData::name).collect(),
            written: String::new(),
            round: 0,
        };
        Self {
            kept: Rc::new(RefCell::new(kept)),
            save_at: None,
        }
    }

    /// Something was loaded, which could have changed the cookies.
    pub fn save_soon(&mut self) {
        self.save_at.get_or_insert_with(|| Instant::now() + DELAY);
    }

    pub fn next_due(&self) -> Option<Instant> {
        self.save_at
    }

    pub fn is_due(&mut self, now: Instant) -> bool {
        self.save_at.take_if(|time| *time <= now).is_some()
    }

    /// Asks for the cookies of these websites. Once all answers are there, this writes the file.
    pub fn save(&self, visited: Visited, manager: &SiteDataManager) {
        let round = self.kept.borrow().round;
        let answers: Rc<RefCell<BTreeMap<String, Answer>>> = Rc::default();
        let mut questions = Vec::new();
        for (name, mut folders) in visited.0 {
            if let Some(known) = self.kept.borrow().hosts.get(&name) {
                folders.extend(known.folders.iter().take(MOST_FOLDERS).cloned());
            }
            for folder in &folders {
                for is_probe in [false, true] {
                    if let Some(url) = address(&name, folder, is_probe) {
                        questions.push((name.clone(), is_probe, url));
                    }
                }
            }
            let answer = Answer {
                folders,
                ..Answer::default()
            };
            answers.borrow_mut().insert(name, answer);
        }
        let waiting = Rc::new(RefCell::new(questions.len()));
        for (name, is_probe, url) in questions {
            let (kept, answers, waiting) = (self.kept.clone(), answers.clone(), waiting.clone());
            manager.cookies_for_url_async(url, CookieSource::HTTP, move |cookies| {
                if let Some(answer) = answers.borrow_mut().get_mut(&name) {
                    let list = if is_probe {
                        &mut answer.shared
                    } else {
                        &mut answer.all
                    };
                    list.extend(cookies);
                }
                *waiting.borrow_mut() -= 1;
                if *waiting.borrow() == 0 && kept.borrow().round == round {
                    kept.borrow_mut().update(answers.take());
                }
            });
        }
    }

    /// Forgets everything, when the user clears the cookies.
    pub fn clear(&mut self) {
        let mut kept = self.kept.borrow_mut();
        kept.round += 1;
        kept.hosts.clear();
        kept.old_sites.clear();
        kept.written.clear();
        self.save_at = None;
        let _ = fs::remove_file(&kept.path);
    }
}

/// What Servo says about one host.
#[derive(Default)]
struct Answer {
    folders: BTreeSet<String>,
    all: Vec<Cookie<'static>>,
    /// The cookies that a name below this host gets too.
    shared: Vec<Cookie<'static>>,
}

impl Kept {
    fn update(&mut self, answers: BTreeMap<String, Answer>) {
        for (name, answer) in answers {
            let host = tidy(&name, answer);
            // That a website has none matters only if it had some, which must not come back.
            if !host.cookies.is_empty()
                || self.hosts.contains_key(&name)
                || self.old_sites.iter().any(|site| is_part_of(&name, site))
            {
                self.hosts.insert(name, host);
            }
        }
        let text = write(&self.hosts);
        if text != self.written {
            match write_file(&self.path, &text) {
                Ok(()) => self.written = text,
                Err(error) => eprintln!("could not save the cookies: {error}"),
            }
        }
    }
}

/// The address to ask for the cookies of a folder. A probe asks for a name below the host, which
/// gets only the cookies that are for more than the host itself.
fn address(host: &str, folder: &str, is_probe: bool) -> Option<Url> {
    // Secure cookies need `https`, and it gets all others too.
    let start = if is_probe {
        "https://rustyweb-probe."
    } else {
        "https://"
    };
    Url::parse(&format!("{start}{host}{folder}")).ok()
}

fn is_same(cookie: &Cookie, other: &Cookie) -> bool {
    cookie.name() == other.name()
        && cookie.path() == other.path()
        && cookie.domain() == other.domain()
}

/// Turns the cookies into what the website once sent. Servo writes the host into every cookie, and
/// without a probe, one for the host alone would come back as one for all names below it.
fn tidy(name: &str, answer: Answer) -> Host {
    let mut cookies: Vec<Cookie<'static>> = Vec::new();
    for mut cookie in answer.all {
        let is_shared = answer.shared.iter().any(|other| is_same(other, &cookie));
        if !is_shared && cookie.domain() == Some(name) {
            cookie.unset_domain();
        }
        // This counts from the time when the cookie came, which nobody knows later.
        cookie.set_max_age(None);
        if !cookies.iter().any(|other| is_same(other, &cookie)) {
            cookies.push(cookie);
        }
    }
    cookies.sort_by(|a, b| (a.name(), a.path()).cmp(&(b.name(), b.path())));
    Host {
        folders: answer.folders,
        cookies,
    }
}

fn restore(name: &str, host: &Host, manager: &SiteDataManager) {
    // Servo has the cookies from its last proper exit. Some of them can be gone since, for example
    // because the user signed out.
    for folder in &host.folders {
        let Some(url) = address(name, folder, false) else {
            continue;
        };
        for mut old in manager.cookies_for_url(url.clone(), CookieSource::HTTP) {
            let is_kept = host.cookies.iter().any(|kept| {
                let domain = kept.domain().or(Some(name));
                kept.name() == old.name() && kept.path() == old.path() && domain == old.domain()
            });
            if !is_kept {
                old.set_max_age(time::Duration::ZERO);
                manager.set_cookie_for_url(url.clone(), old, None);
            }
        }
    }
    let Some(url) = address(name, "/", false) else {
        return;
    };
    for cookie in &host.cookies {
        manager.set_cookie_for_url(url.clone(), cookie.clone(), None);
    }
}

fn write(hosts: &BTreeMap<String, Host>) -> String {
    let mut values = serde_json::Map::new();
    for (name, host) in hosts {
        let cookies: Vec<String> = host.cookies.iter().map(Cookie::to_string).collect();
        let value = json!({ "folders": host.folders, "cookies": cookies });
        values.insert(name.clone(), value);
    }
    Value::Object(values).to_string()
}

fn read(text: &[u8]) -> BTreeMap<String, Host> {
    let Ok(Value::Object(values)) = serde_json::from_slice(text) else {
        return BTreeMap::new();
    };
    let strings = |value: &Value| -> Vec<String> {
        let list = value.as_array().into_iter().flatten();
        list.filter_map(|text| text.as_str().map(str::to_owned))
            .collect()
    };
    values
        .into_iter()
        .map(|(name, host)| {
            let cookies = strings(&host["cookies"]).into_iter();
            let host = Host {
                folders: strings(&host["folders"]).into_iter().collect(),
                cookies: cookies
                    .filter_map(|text| Cookie::parse(text).ok())
                    .filter(|cookie| !is_over(cookie))
                    .collect(),
            };
            (name, host)
        })
        .collect()
}

fn is_over(cookie: &Cookie) -> bool {
    matches!(cookie.expires(), Some(Expiration::DateTime(end)) if end <= time::OffsetDateTime::now_utc())
}

fn is_part_of(host: &str, site: &str) -> bool {
    host.strip_suffix(site)
        .is_some_and(|start| start.is_empty() || start.ends_with('.'))
}

fn is_newer(file: &Path, other: &Path) -> bool {
    let time = |path: &Path| fs::metadata(path).and_then(|data| data.modified()).ok();
    match (time(file), time(other)) {
        (Some(file), Some(other)) => file > other,
        (file, _) => file.is_some(),
    }
}

/// Only the user may read this file, since it signs them in everywhere.
fn write_file(path: &Path, text: &str) -> io::Result<()> {
    let new = path.with_extension("json.new");
    let mut options = fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options.open(&new)?.write_all(text.as_bytes())?;
    // If the computer stops now, one of the two files is whole.
    fs::rename(new, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cookie as Servo gives it out.
    fn cookie(text: &str) -> Cookie<'static> {
        Cookie::parse(text.to_owned()).unwrap()
    }

    #[test]
    fn a_visit_counts_by_host_and_folder() {
        let mut visited = Visited::default();
        for url in [
            "https://a.example/app/x?y=/z/",
            "https://a.example/app/other",
            "http://a.example",
            "data:text/html,x",
            "file:///tmp/x",
        ] {
            visited.add(&Url::parse(url).unwrap());
        }
        assert_eq!(visited.0.len(), 1);
        let folders: Vec<&str> = visited.0["a.example"].iter().map(String::as_str).collect();
        assert_eq!(folders, ["/", "/app/"]);
        for i in 0..100 {
            visited.add(&Url::parse(&format!("https://b.example/{i}/")).unwrap());
        }
        assert_eq!(visited.0["b.example"].len(), MOST_FOLDERS);
    }

    #[test]
    fn a_cookie_for_one_host_stays_with_it() {
        let shared = cookie("all=1; Domain=a.example; Path=/");
        let answer = Answer {
            all: vec![
                shared.clone(),
                cookie("one=2; Domain=a.example; Path=/; Max-Age=60; Secure; HttpOnly"),
                cookie("above=3; Domain=example; Path=/"),
                cookie("one=2; Domain=a.example; Path=/; Max-Age=60; Secure; HttpOnly"),
            ],
            shared: vec![shared],
            ..Answer::default()
        };
        let host = tidy("a.example", answer);
        let texts: Vec<String> = host.cookies.iter().map(Cookie::to_string).collect();
        assert_eq!(
            texts,
            [
                "above=3; Path=/; Domain=example",
                "all=1; Path=/; Domain=a.example",
                "one=2; HttpOnly; Secure; Path=/",
            ]
        );
    }

    #[test]
    fn the_file_keeps_cookies_until_they_are_over() {
        let host = Host {
            folders: ["/".to_owned(), "/app/".to_owned()].into(),
            cookies: vec![
                cookie("a=x=y z; HttpOnly; SameSite=Lax; Secure; Path=/app"),
                cookie("b=1; Path=/; Expires=Fri, 31 Dec 2100 23:59:59 GMT"),
                cookie("c=1; Path=/; Expires=Fri, 31 Dec 1999 23:59:59 GMT"),
            ],
        };
        let hosts = [("a.example".to_owned(), host.clone())].into();
        let read = read(write(&hosts).as_bytes());
        assert_eq!(read["a.example"].folders, host.folders);
        assert_eq!(read["a.example"].cookies, host.cookies[..2]);
    }

    #[test]
    fn only_websites_that_had_cookies_are_noted_without_any() {
        let mut kept = Kept {
            path: std::env::temp_dir()
                .join(format!("rustyweb-cookies-{}.json", std::process::id())),
            hosts: BTreeMap::new(),
            old_sites: vec!["a.example".to_owned()],
            written: String::new(),
            round: 0,
        };
        let names = ["www.a.example", "ba.example", "b.example"];
        kept.update(
            names
                .map(|name| (name.to_owned(), Answer::default()))
                .into(),
        );
        assert_eq!(fs::read_to_string(&kept.path).unwrap(), kept.written);
        assert!(kept.hosts.keys().eq(["www.a.example"]));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&kept.path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        fs::remove_file(&kept.path).unwrap();
    }

    #[test]
    fn broken_files_have_no_cookies() {
        for text in ["", "{", "[]", "null"] {
            assert!(read(text.as_bytes()).is_empty());
        }
        let odd = r#"{"a": 1, "b": {"cookies": [1, "", "=", null], "folders": "x"}}"#;
        assert!(
            read(odd.as_bytes())
                .values()
                .all(|host| host.cookies.len() <= 1)
        );
    }
}
