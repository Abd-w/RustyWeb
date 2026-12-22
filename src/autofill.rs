//! Which logins belong to a page, and what goes to and comes from its login forms.
//!
//! The script for the forms runs in the world of the page. A page can therefore see the login that
//! the user fills in, which is meant for it anyway, and it can answer whatever it likes. What it
//! answers is used only for its own website, and only after the user agrees.

use std::fmt::Write;
use std::net::IpAddr;
use std::time::{Duration, Instant};

use servo::{JSValue, is_reg_domain};
use url::{Host, Url};

use crate::vault::Secret;

const SCRIPT: &str = include_str!("login_form.js");
/// Runs in every page before its own scripts, and marks those that a website has shut out from the
/// rest of it, for example because somebody else wrote them. Their address does not tell, and a page
/// can change everything else that does, but not this mark.
pub const MARK_SCRIPT: &str = "if (origin === 'null')
    Object.defineProperty(document, 'rustyweb shut out', { value: true });";

/// How long a password that the user typed is kept to offer to save it.
pub const KEEP: Duration = Duration::from_secs(120);
/// When to look if the form is gone after it was sent. A page can take a while to answer, and it
/// does not have to load a new page.
const LOOKS: [Duration; 4] = [
    Duration::from_millis(800),
    Duration::from_millis(2500),
    Duration::from_secs(6),
    Duration::from_secs(15),
];
/// Longer answers of a page are not a login.
const LONGEST: usize = 1024;
const MOST_FIELDS: usize = 8;

/// The website of an address, if logins can belong to it.
pub fn site_of(address: &str) -> Option<String> {
    let url = Url::parse(address).ok()?;
    origin(&url)
}

pub fn origin(url: &Url) -> Option<String> {
    let is_web = matches!(url.scheme(), "http" | "https") && url.has_host();
    is_web.then(|| url.origin().ascii_serialization())
}

/// What the user typed as a website, as the vault keeps it.
pub fn tidy_site(text: &str) -> String {
    let text = text.trim();
    if let Some(site) = site_of(text) {
        return site;
    }
    // `example.com/login`, but not `Router` or `android://…`.
    let is_host = !text.contains("://") && !text.contains(char::is_whitespace);
    let host = text.split(['/', ':']).next().unwrap_or(text);
    if is_host && (host.contains('.') || host == "localhost") {
        let scheme = if host == "localhost" { "http" } else { "https" };
        if let Some(site) = site_of(&format!("{scheme}://{text}")) {
            return site;
        }
    }
    text.to_owned()
}

fn is_local(url: &Url) -> bool {
    match url.host() {
        Some(Host::Domain(name)) => name == "localhost" || name.ends_with(".localhost"),
        Some(Host::Ipv4(ip)) => ip.is_loopback(),
        Some(Host::Ipv6(ip)) => ip.is_loopback(),
        None => false,
    }
}

/// Whether nobody on the way can read what the page sends.
pub fn is_private(url: &Url) -> bool {
    url.scheme() == "https" || (url.scheme() == "http" && is_local(url))
}

/// The part of a host that one owner has, such as `example.co.uk`. An address in numbers has none.
fn owner(host: &str) -> Option<&str> {
    if host.parse::<IpAddr>().is_ok() || host.starts_with('[') {
        return None;
    }
    let dots = host.match_indices('.').map(|(place, _)| &host[place + 1..]);
    std::iter::once(host)
        .chain(dots)
        .find(|name| is_reg_domain(name))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Fit {
    /// Saved for this very origin.
    Exact,
    /// Saved for another address of the same owner. The user must choose it, knowing that.
    Related,
}

/// Whether a login that was saved for `site` may go to `page`.
pub fn fit(site: &str, page: &Url) -> Option<Fit> {
    let site = Url::parse(site).ok()?;
    if origin(&site)? == origin(page)? {
        return Some(Fit::Exact);
    }
    // Anybody on the way could be this page.
    if !is_private(page) {
        return None;
    }
    let (ours, theirs) = (site.host_str()?, page.host_str()?);
    let is_related = ours == theirs || owner(ours).is_some_and(|name| Some(name) == owner(theirs));
    // What was typed into a page on this computer stays there, and the other way round.
    (is_related && is_local(&site) == is_local(page)).then_some(Fit::Related)
}

/// Writes text as a JavaScript string. Everything unusual is written as a number, so nothing in it
/// can end the string, the line or a script element.
fn js_string(text: &str, script: &mut String) {
    script.push('"');
    for unit in text.encode_utf16() {
        match u8::try_from(unit) {
            Ok(byte) if byte.is_ascii_alphanumeric() || b" .,:/-_@".contains(&byte) => {
                script.push(byte.into());
            }
            _ => {
                let _ = write!(script, "\\u{unit:04x}");
            }
        }
    }
    script.push('"');
}

fn script(job: &str, site: &str, arguments: impl FnOnce(&mut String), room: usize) -> Secret {
    // Enough for everything, since a string that grows leaves its old copy behind.
    let mut script = String::with_capacity(SCRIPT.len() + 6 * site.len() + room + 64);
    script.push('(');
    script.push_str(SCRIPT);
    script.push_str(")(");
    js_string(job, &mut script);
    script.push(',');
    js_string(site, &mut script);
    script.push(',');
    arguments(&mut script);
    script.push(')');
    script.into()
}

/// Puts a login into the form of the page, if the page is still on `site`.
pub fn fill_script(site: &str, username: &Secret, password: &Secret) -> Secret {
    let (username, password) = (username.as_str(), password.as_str());
    let arguments = |script: &mut String| {
        js_string(username, script);
        script.push(',');
        js_string(password, script);
    };
    script(
        "fill",
        site,
        arguments,
        6 * (username.len() + password.len()),
    )
}

/// Reads the login form that a click at `place` or the Enter key may send.
pub fn read_script(site: &str, place: Option<(f32, f32)>) -> Secret {
    let arguments = |script: &mut String| {
        let _ = match place {
            Some((x, y)) => write!(script, "{x:.1},{y:.1}"),
            None => write!(script, "null,null"),
        };
    };
    script("read", site, arguments, 64)
}

/// Finds out if the page still has a form for a password, or shows text of this length in a field.
pub fn look_script(site: &str, length: Option<usize>) -> Secret {
    let arguments = |script: &mut String| {
        let _ = match length {
            Some(length) => write!(script, "{length},null"),
            None => write!(script, "null,null"),
        };
    };
    script("look", site, arguments, 32)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filled {
    Everything,
    /// The page asks only for the name now.
    Name,
    /// There is no login form.
    Nothing,
    /// There is none, but another page inside this one could have it.
    Frame,
    /// The form is for choosing a new password.
    NewPassword,
    /// The page did not keep what was filled in.
    Refused,
}

impl Filled {
    pub fn read(answer: &JSValue) -> Self {
        let JSValue::String(answer) = answer else {
            return Self::Nothing;
        };
        match answer.as_str() {
            "filled" => Self::Everything,
            "name" => Self::Name,
            "frame" => Self::Frame,
            "new" => Self::NewPassword,
            "refused" => Self::Refused,
            _ => Self::Nothing,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Look {
    Absent,
    Empty,
    Filled,
}

impl Look {
    pub fn read(answer: &JSValue) -> Option<Self> {
        let JSValue::String(answer) = answer else {
            return None;
        };
        match answer.as_str() {
            "none" => Some(Self::Absent),
            "empty" => Some(Self::Empty),
            "filled" => Some(Self::Filled),
            _ => None,
        }
    }
}

/// What a form held when the user sent it.
#[derive(Debug, PartialEq, Eq)]
pub struct Typed {
    username: Secret,
    /// Empty in the first step of a login that asks for the name first.
    password: Secret,
    /// The contents of all password fields, if there is more than one.
    others: Vec<Secret>,
}

impl Typed {
    /// Reads the answer of [`read_script`]: the name, and then for each password field what it says
    /// about itself and what it holds.
    pub fn read(answer: JSValue) -> Option<Self> {
        let JSValue::Array(answer) = answer else {
            return None;
        };
        // All of them become secrets first, so that none is left behind.
        let mut answer = answer.into_iter().map(|value| match value {
            JSValue::String(text) => Some(Secret::from(text)),
            _ => None,
        });
        let username = answer.next()??;
        let rest: Vec<Secret> = answer.collect::<Option<_>>()?;
        let fits = |text: &Secret| text.as_str().len() <= LONGEST;
        if rest.len() > 2 * MOST_FIELDS || !fits(&username) || !rest.iter().all(fits) {
            return None;
        }
        let (fields, _) = rest.as_chunks::<2>();
        let password = if fields.is_empty() {
            Secret::new()
        } else {
            new_password(fields)?.clone()
        };
        if username.is_empty() && password.is_empty() {
            return None;
        }
        let others = if fields.len() > 1 { fields } else { &[] };
        let others = others.iter().map(|[_, value]| value.clone()).collect();
        Some(Self {
            username,
            password,
            others,
        })
    }
}

/// Which of the fields holds the password that counts from now on. Forms for a change have two or
/// three, in different orders. Returns `None` if the user has not typed the new one twice alike,
/// since the website will not take that.
fn new_password(fields: &[[Secret; 2]]) -> Option<&Secret> {
    let is_new = |hint: &Secret| hint.as_str().contains("new-password");
    let value = |place: usize| Some(&fields[place][1]).filter(|value| !value.is_empty());
    if let Some([_, new]) = fields.iter().find(|[hint, _]| is_new(hint)) {
        let agree = fields
            .iter()
            .all(|[hint, value]| !is_new(hint) || value == new);
        return Some(new).filter(|new| agree && !new.is_empty());
    }
    match fields.len() {
        1 => value(0),
        2 => value(1),
        3 if fields[1][1] == fields[2][1] => value(1),
        3 if fields[0][1] == fields[1][1] => value(0),
        _ => None,
    }
}

/// A login that the user has sent to a website.
#[derive(Debug, PartialEq, Eq)]
pub struct Sent {
    pub site: String,
    pub username: Secret,
    pub password: Secret,
    /// All passwords in a form that had several. One can be the old one.
    pub others: Vec<Secret>,
    /// When to forget it.
    pub until: Instant,
}

struct Waiting<Page> {
    page: Page,
    sent: Sent,
    since: Instant,
    /// How many of [`LOOKS`] are done.
    looks: usize,
}

/// Follows a login from the moment the user sends it until it is clear whether it worked.
pub struct Watch<Page> {
    waiting: Option<Waiting<Page>>,
    /// The name from the first step of a login, until the password follows.
    name: Option<(Page, Sent)>,
}

impl<Page> Default for Watch<Page> {
    fn default() -> Self {
        Self {
            waiting: None,
            name: None,
        }
    }
}

impl<Page: Copy + PartialEq> Watch<Page> {
    /// The user is about to send a form, or has just done so.
    ///
    /// The page may not have seen the last letters yet when the form is read for the first time, and
    /// it may have emptied the form when it is read again. So `again` only completes the password.
    pub fn typed(&mut self, page: Page, site: String, typed: Typed, again: bool, now: Instant) {
        if again {
            if let Some(waiting) = &mut self.waiting
                && waiting.page == page
                && waiting.sent.site == site
                && typed
                    .password
                    .as_str()
                    .starts_with(waiting.sent.password.as_str())
            {
                waiting.sent.password = typed.password;
                return;
            }
            if self
                .waiting
                .as_ref()
                .is_some_and(|waiting| waiting.page == page)
            {
                return;
            }
        }
        let mut sent = Sent {
            site,
            username: typed.username,
            password: typed.password,
            others: typed.others,
            until: now + KEEP,
        };
        if sent.password.is_empty() {
            self.name = Some((page, sent));
            return;
        }
        if sent.username.is_empty()
            && let Some((_, name)) = self
                .name
                .take_if(|(at, name)| *at == page && now < name.until)
            && let Ok(url) = Url::parse(&sent.site)
            && fit(&name.site, &url).is_some()
        {
            sent.username = name.username;
        }
        self.waiting = Some(Waiting {
            page,
            sent,
            since: now,
            looks: 0,
        });
    }

    /// The password that was typed on this page, if it is not clear yet whether it worked.
    pub fn waits_for(&self, page: Page) -> Option<&Secret> {
        let waiting = self.waiting.as_ref()?;
        (waiting.page == page).then_some(&waiting.sent.password)
    }

    /// Whether the password that waits was typed on this website.
    pub fn is_for(&self, site: &str) -> bool {
        self.waiting
            .as_ref()
            .is_some_and(|waiting| waiting.sent.site == site)
    }

    /// When to call [`Watch::due`].
    pub fn next(&self) -> Option<Instant> {
        let look = self.waiting.as_ref().map(|waiting| {
            let next = LOOKS.get(waiting.looks);
            next.map_or(waiting.sent.until, |delay| waiting.since + *delay)
        });
        let name = self.name.as_ref().map(|(_, name)| name.until);
        look.into_iter().chain(name).min()
    }

    /// Forgets what is too old, and returns a page to look at now.
    pub fn due(&mut self, now: Instant) -> Option<Page> {
        self.name.take_if(|(_, name)| name.until <= now);
        self.waiting.take_if(|waiting| waiting.sent.until <= now);
        let waiting = self.waiting.as_mut()?;
        let mut is_due = false;
        while let Some(delay) = LOOKS.get(waiting.looks)
            && waiting.since + *delay <= now
        {
            waiting.looks += 1;
            is_due = true;
        }
        is_due.then_some(waiting.page)
    }

    /// Returns the login if it seems to have worked: the page does not ask for it any more.
    pub fn looked(&mut self, page: Page, look: Look) -> Option<Sent> {
        let waiting = self.waiting.take_if(|waiting| {
            // A website often shows the form for changing the password again, but empty.
            let is_done =
                look == Look::Absent || (look == Look::Empty && !waiting.sent.others.is_empty());
            waiting.page == page && is_done
        })?;
        Some(waiting.sent)
    }

    pub fn forget(&mut self, page: Page) {
        self.waiting.take_if(|waiting| waiting.page == page);
        self.name.take_if(|(at, _)| *at == page);
    }
}

/// The site as it is shown to the user, without the usual scheme.
pub fn shown_site(site: &str) -> &str {
    site.strip_prefix("https://").unwrap_or(site)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fits(site: &str, page: &str) -> Option<Fit> {
        fit(site, &Url::parse(page).unwrap())
    }

    #[test]
    fn logins_go_to_the_very_same_origin() {
        for (site, page) in [
            ("https://example.com", "https://example.com/login?a=b#c"),
            ("https://example.com:443", "https://EXAMPLE.com/"),
            ("http://localhost:8080", "http://localhost:8080/x"),
            ("http://192.168.1.1", "http://192.168.1.1/"),
            ("https://xn--bcher-kva.example", "https://bücher.example/"),
        ] {
            assert_eq!(fits(site, page), Some(Fit::Exact), "{site} {page}");
        }
    }

    #[test]
    fn logins_of_the_same_owner_need_another_click() {
        for (site, page) in [
            ("https://www.example.com", "https://example.com/"),
            ("https://example.com", "https://shop.example.com/"),
            ("https://a.example.co.uk", "https://b.example.co.uk/"),
            ("https://example.com", "https://example.com:8443/"),
            ("http://example.com", "https://example.com/"),
            ("http://localhost:1", "http://localhost:2/"),
            ("https://10.0.0.1", "https://10.0.0.1:81/"),
        ] {
            assert_eq!(fits(site, page), Some(Fit::Related), "{site} {page}");
        }
    }

    #[test]
    fn logins_go_nowhere_else() {
        for (site, page) in [
            ("https://example.com", "http://example.com/"),
            ("https://www.example.com", "http://example.com/"),
            ("http://a.example.com", "http://b.example.com/"),
            ("https://example.com", "https://example.com.evil.net/"),
            ("https://example.com", "https://notexample.com/"),
            ("https://a.co.uk", "https://b.co.uk/"),
            ("https://ann.github.io", "https://eve.github.io/"),
            ("https://10.0.0.1", "https://10.0.0.2/"),
            ("https://1.0.0.1", "https://2.0.0.1/"),
            ("https://localhost", "https://example.com/"),
            ("https://com", "https://example.com/"),
            ("https://example.com", "data:text/html,x"),
            ("https://example.com", "file:///example.com"),
            ("https://example.com", "about:blank"),
            ("https://example.com", "blob:https://example.com/1-2"),
            ("https://example.com", "https://example.com./"),
            ("https://example.com", "https://ex\u{430}mple.com/"),
            ("https://co.uk", "https://a.co.uk/"),
            ("Router", "https://router.example/"),
            ("", "https://example.com/"),
            ("android://x@com.example/", "https://example.com/"),
            ("https://example.com@evil.net", "https://example.com/"),
        ] {
            assert_eq!(fits(site, page), None, "{site} {page}");
        }
    }

    #[test]
    fn only_private_pages_are_watched() {
        for (url, expected) in [
            ("https://example.com/", true),
            ("http://localhost:3000/", true),
            ("http://a.localhost/", true),
            ("http://127.0.0.1/", true),
            ("http://[::1]/", true),
            ("http://example.com/", false),
            ("http://localhost.example.com/", false),
            ("http://192.168.0.1/", false),
            ("file:///x", false),
        ] {
            assert_eq!(is_private(&Url::parse(url).unwrap()), expected, "{url}");
        }
    }

    #[test]
    fn typed_sites_become_origins() {
        for (typed, site) in [
            (" https://Example.com/login?x ", "https://example.com"),
            ("example.com", "https://example.com"),
            ("example.com:8443/a", "https://example.com:8443"),
            ("localhost:3000", "http://localhost:3000"),
            ("My router", "My router"),
            ("Router", "Router"),
            ("android://key@com.example/", "android://key@com.example/"),
        ] {
            assert_eq!(tidy_site(typed), site);
        }
    }

    /// Reads a JavaScript string back, as far as [`js_string`] writes them.
    fn unescape(text: &str) -> String {
        let text = text.strip_prefix('"').unwrap().strip_suffix('"').unwrap();
        let mut units = Vec::new();
        let mut rest = text;
        while let Some(first) = rest.chars().next() {
            if let Some(code) = rest.strip_prefix("\\u") {
                units.push(u16::from_str_radix(&code[..4], 16).unwrap());
                rest = &code[4..];
            } else {
                units.push(first as u16);
                rest = &rest[1..];
            }
        }
        String::from_utf16(&units).unwrap()
    }

    #[test]
    fn nothing_in_a_password_ends_the_string() {
        for text in [
            "",
            "plain",
            "\"); alert(1); (\"",
            "\\",
            "\\\"",
            "a\nb\r\0",
            "</script><!--",
            "${x}`'",
            "\u{2028}\u{2029}",
            "пароль 🔑 \u{202e}",
            "\\u0022",
        ] {
            let mut string = String::new();
            js_string(text, &mut string);
            assert_eq!(unescape(&string), text);
            let inner = &string[1..string.len() - 1];
            assert!(string.is_ascii(), "{string}");
            assert!(
                !inner.contains(['"', '\'', '<', '>', '`', '$', '\n', '\r']),
                "{string}"
            );
            // Every backslash belongs to a number.
            assert_eq!(inner.matches('\\').count(), inner.matches("\\u").count());
        }
    }

    #[test]
    fn scripts_are_calls_with_their_values() {
        let hostile: Secret = "\",alert(1),\"".into();
        let fill = fill_script("https://example.com", &"ann".into(), &hostile);
        let call = fill.as_str().rsplit_once("}\n)(").unwrap().1;
        assert_eq!(
            call,
            r#""fill","https://example.com","ann","\u0022,alert\u00281\u0029,\u0022")"#
        );
        // It did not have to grow, which would leave a copy of the password behind.
        assert!(fill.as_str().len() < SCRIPT.len() + 6 * 40 + 64);
        let read = read_script("https://a.example", Some((1.5, 20.0)));
        assert!(
            read.as_str()
                .ends_with(r#")("read","https://a.example",1.5,20.0)"#)
        );
        let read = read_script("https://a.example", None);
        assert!(read.as_str().ends_with(r#""https://a.example",null,null)"#));
    }

    fn typed(answer: &[&str]) -> Option<Typed> {
        let strings = answer
            .iter()
            .map(|text| JSValue::String((*text).to_owned()));
        Typed::read(JSValue::Array(strings.collect()))
    }

    fn password(answer: &[&str]) -> Option<String> {
        Some(typed(answer)?.password.as_str().to_owned())
    }

    #[test]
    fn the_password_that_counts_is_found() {
        let is = |text: &str| Some(text.to_owned());
        assert_eq!(password(&["ann", "", "pw"]), is("pw"));
        assert_eq!(password(&["ann", "", ""]), None);
        // Signing up, and changing.
        assert_eq!(password(&["ann", "", "pw", "", "pw"]), is("pw"));
        assert_eq!(password(&["", "", "old", "", "new"]), is("new"));
        assert_eq!(password(&["", "", "old", "", "new", "", "new"]), is("new"));
        assert_eq!(password(&["", "", "new", "", "new", "", "old"]), is("new"));
        assert_eq!(password(&["", "", "old", "", "new", "", "typo"]), None);
        let marked = [
            "",
            "new-password",
            "new",
            "current-password",
            "old",
            "new-password",
            "new",
        ];
        assert_eq!(password(&marked), is("new"));
        assert_eq!(
            password(&["", "new-password a", "new", "new-password b", "x"]),
            None
        );
        // The first step of a login.
        assert_eq!(password(&["ann"]), is(""));
    }

    #[test]
    fn odd_answers_of_a_page_are_ignored() {
        assert_eq!(typed(&[]), None);
        assert_eq!(typed(&[""]), None);
        assert_eq!(typed(&["ann", "", &"x".repeat(LONGEST + 1)]), None);
        assert_eq!(typed(&vec!["x"; 100]), None);
        assert_eq!(Typed::read(JSValue::Null), None);
        assert_eq!(
            Typed::read(JSValue::Array(vec![JSValue::Number(1.0)])),
            None
        );
        assert_eq!(Look::read(&JSValue::String("elsewhere".into())), None);
        assert_eq!(Filled::read(&JSValue::Boolean(true)), Filled::Nothing);
    }

    const SITE: &str = "https://example.com";

    fn send(watch: &mut Watch<u8>, answer: &[&str], again: bool, now: Instant) {
        watch.typed(1, SITE.to_owned(), typed(answer).unwrap(), again, now);
    }

    #[test]
    fn a_login_is_offered_once_the_form_is_gone() {
        let now = Instant::now();
        let mut watch = Watch::default();
        send(&mut watch, &["ann", "", "pw"], false, now);
        assert_eq!(watch.next(), Some(now + LOOKS[0]));
        assert_eq!(watch.due(now), None);
        assert_eq!(watch.due(now + LOOKS[0]), Some(1));
        assert!(watch.is_for(SITE) && !watch.is_for("https://evil.example"));
        assert_eq!(watch.looked(1, Look::Filled), None);
        // An empty login form means that the password was wrong.
        assert_eq!(watch.looked(1, Look::Empty), None);
        assert_eq!(watch.looked(2, Look::Absent), None);
        assert_eq!(watch.due(now + LOOKS[0]), None);
        let sent = watch.looked(1, Look::Absent).unwrap();
        assert_eq!(
            (sent.username.as_str(), sent.password.as_str()),
            ("ann", "pw")
        );
        assert_eq!(watch.looked(1, Look::Absent), None);
        assert_eq!(watch.next(), None);
    }

    #[test]
    fn typed_logins_are_forgotten() {
        let now = Instant::now();
        let mut watch = Watch::default();
        send(&mut watch, &["ann", "", "pw"], false, now);
        assert_eq!(watch.due(now + LOOKS[3]), Some(1));
        assert_eq!(watch.next(), Some(now + KEEP));
        assert_eq!(watch.due(now + KEEP), None);
        assert!(watch.waits_for(1).is_none());
        send(&mut watch, &["ann", "", "pw"], false, now);
        watch.forget(1);
        assert!(watch.waits_for(1).is_none());
    }

    #[test]
    fn reading_again_only_completes_the_password() {
        let now = Instant::now();
        let look = |watch: &mut Watch<u8>| {
            let sent = watch.looked(1, Look::Absent).unwrap();
            sent.password.as_str().to_owned()
        };
        let mut watch = Watch::default();
        send(&mut watch, &["ann", "", "secre"], false, now);
        send(&mut watch, &["ann", "", "secret"], true, now);
        assert_eq!(look(&mut watch), "secret");
        // The page replaced it with something else, such as a hash.
        send(&mut watch, &["ann", "", "secret"], false, now);
        send(&mut watch, &["ann", "", "5ebe2294"], true, now);
        assert_eq!(look(&mut watch), "secret");
        // The next try replaces the last one.
        send(&mut watch, &["ann", "", "wrong"], false, now);
        send(&mut watch, &["ann", "", "right"], false, now);
        assert_eq!(look(&mut watch), "right");
    }

    #[test]
    fn a_changed_password_is_offered_when_the_form_is_empty() {
        let mut watch = Watch::default();
        let answer = ["", "", "old", "", "new", "", "new"];
        send(&mut watch, &answer, false, Instant::now());
        assert_eq!(watch.looked(1, Look::Filled), None);
        assert!(watch.looked(1, Look::Empty).is_some());
    }

    #[test]
    fn the_name_of_the_first_step_is_kept() {
        let now = Instant::now();
        let mut watch = Watch::default();
        send(&mut watch, &["ann"], false, now);
        assert!(watch.waits_for(1).is_none());
        send(&mut watch, &["", "", "pw"], false, now);
        assert_eq!(
            watch.looked(1, Look::Absent).unwrap().username.as_str(),
            "ann"
        );

        send(&mut watch, &["ann"], false, now);
        send(&mut watch, &["", "", "pw"], false, now + KEEP);
        assert!(watch.looked(1, Look::Absent).unwrap().username.is_empty());

        // The name was for another website.
        let evil = "https://evil.example".to_owned();
        watch.typed(1, evil, typed(&["eve"]).unwrap(), false, now);
        send(&mut watch, &["", "", "pw"], false, now);
        assert!(watch.looked(1, Look::Absent).unwrap().username.is_empty());
    }
}
