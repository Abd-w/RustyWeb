//! Fetches one file from the web to the disk. This runs on a thread of its own.
//!
//! Servo has no downloads, so this uses the same HTTP and TLS libraries as Servo does, next to it.
//! The cookies stay with Servo: before each request, the thread asks the browser for those that
//! belong to the address.

use std::fs::{self, File, OpenOptions};
use std::future::Future;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::{Context, Poll};
use std::time::Duration;

use data_url::DataUrl;
use flate2::write::GzDecoder;
use http_body_util::{BodyExt, Empty};
use hyper::body::Bytes;
use hyper::header::{self, HeaderMap, HeaderName, HeaderValue};
use hyper::{Request, Response, StatusCode, Uri};
use hyper_rustls::HttpsConnectorBuilder;
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::connect::proxy::Tunnel;
use hyper_util::client::proxy::matcher::Matcher;
use hyper_util::rt::{TokioExecutor, TokioIo};
use rfd::FileDialog;
use rustls::ClientConfig;
use rustls_platform_verifier::ConfigVerifierExt;
use servo::Preferences;
use tokio::net::TcpStream;
use tokio::sync::{Notify, oneshot};
use tokio::time::timeout;
use tower_service::Service;
use url::Url;

use crate::file_names::{self, Disposition};
use crate::reports::{Report, Reporter};

/// As many as other browsers follow.
const MAX_REDIRECTS: usize = 20;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
/// How long a server can take to answer, or to go on sending.
const SILENCE_TIMEOUT: Duration = Duration::from_secs(90);

/// Where to put a file.
pub enum Place {
    /// In this folder, under a name that is not in use yet.
    Folder(PathBuf),
    /// Where the user says. The dialog already has a name.
    Ask(FileDialog),
}

pub struct Job {
    pub id: u64,
    pub url: Url,
    /// The page to name to the website, see [`referrer`].
    pub referrer: Option<Url>,
    /// The name that the link gives the file.
    pub name: Option<String>,
    /// Whether an answer that is a page belongs in the tab instead of on the disk.
    pub maybe_page: bool,
    pub place: Place,
    pub network: Network,
    pub control: Arc<Control>,
    pub reporter: Reporter,
}

/// How to reach the internet, the same way as Servo.
#[derive(Clone)]
pub struct Network {
    pub user_agent: String,
    proxies: Arc<Matcher>,
}

impl Network {
    pub fn new(preferences: &Preferences) -> Self {
        let proxies = Matcher::builder()
            .http(preferences.network_http_proxy_uri.clone())
            .https(preferences.network_https_proxy_uri.clone())
            .no(preferences.network_http_no_proxy.clone())
            .build();
        Self {
            user_agent: preferences.user_agent.clone(),
            proxies: Arc::new(proxies),
        }
    }
}

/// What the browser and the thread share while the download runs.
#[derive(Default)]
pub struct Control {
    /// Bytes that arrived so far.
    pub received: AtomicU64,
    pub cancel: Notify,
}

/// What the thread tells the browser.
pub enum Update {
    /// The thread is about to ask `url` and needs its cookies. The answer before this one set some
    /// too, and those have to be stored first.
    Cookies {
        url: Url,
        set: Vec<(Url, String)>,
        answer: oneshot::Sender<Option<String>>,
    },
    /// The file starts to arrive.
    Started {
        path: PathBuf,
        total: Option<u64>,
    },
    /// This is a page and not a file.
    Page(Url),
    Finished(Result<Saved, Failure>),
}

pub struct Saved {
    pub path: PathBuf,
    pub size: u64,
}

#[derive(Debug, PartialEq)]
pub enum Failure {
    Cancelled,
    /// Says what went wrong, for the user.
    Error(String),
}

impl Failure {
    fn new(text: impl Into<String>) -> Self {
        Self::Error(text.into())
    }

    fn disk(error: &io::Error) -> Self {
        Self::new(match error.kind() {
            io::ErrorKind::StorageFull => "The disk is full".to_owned(),
            io::ErrorKind::PermissionDenied => "The folder does not allow new files".to_owned(),
            _ => format!("Could not write the file: {error}"),
        })
    }
}

type Answer<T> = Result<T, Failure>;

/// Does the whole job. The last thing that the browser hears of it is `Page` or `Finished`.
pub fn run(mut job: Job) {
    let id = job.id;
    let reporter = job.reporter.clone();
    let result = match choose_place(&mut job) {
        Ok(chosen) => match tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        {
            Ok(runtime) => runtime.block_on(async {
                let control = job.control.clone();
                tokio::select! {
                    result = fetch(&job, chosen) => result,
                    // This drops the other branch, which closes the connection and deletes the
                    // unfinished file.
                    () = control.cancel.notified() => Err(Failure::Cancelled),
                }
            }),
            Err(error) => Err(Failure::new(format!("Could not start: {error}"))),
        },
        Err(failure) => Err(failure),
    };
    match result {
        Ok(Some(saved)) => reporter.send(Report::Download(id, Update::Finished(Ok(saved)))),
        // The browser already knows that this is a page.
        Ok(None) => {}
        Err(failure) => reporter.send(Report::Download(id, Update::Finished(Err(failure)))),
    }
}

/// Lets the user choose a file, if the job wants that.
fn choose_place(job: &mut Job) -> Answer<Option<PathBuf>> {
    let folder = Place::Folder(PathBuf::new());
    match std::mem::replace(&mut job.place, folder) {
        Place::Ask(dialog) => dialog.save_file().map(Some).ok_or(Failure::Cancelled),
        folder => {
            job.place = folder;
            Ok(None)
        }
    }
}

/// Returns `None` if the address turned out to be a page.
async fn fetch(job: &Job, chosen: Option<PathBuf>) -> Answer<Option<Saved>> {
    if job.url.scheme() == "data" {
        return save_data(job, chosen).map(Some);
    }
    let (url, response) = follow(job).await?;
    let headers = response.headers();
    let content_type = text(headers, &header::CONTENT_TYPE);
    let disposition = file_names::disposition(&text(headers, &header::CONTENT_DISPOSITION));
    if job.maybe_page && is_page(&job.url, response.status(), &content_type, &disposition) {
        let page = Update::Page(job.url.clone());
        job.reporter.send(Report::Download(job.id, page));
        return Ok(None);
    }
    if !response.status().is_success() {
        return Err(refused(response.status()));
    }

    let total = headers
        .get(header::CONTENT_LENGTH)
        .and_then(|length| length.to_str().ok()?.parse().ok());
    let named = disposition.name.as_deref().or(job.name.as_deref());
    let name = file_names::choose(named, &[&url, &job.url], &content_type);
    // Some servers compress what the request asks for as it is. An archive stays as it is.
    let packed = text(headers, &header::CONTENT_ENCODING);
    let unpack = matches!(packed.as_str(), "gzip" | "x-gzip") && !file_names::is_gzip(&name);

    let mut part = Part::create(job, chosen, &name, &content_type, unpack)?;
    let started = Update::Started {
        path: part.path.clone(),
        total,
    };
    job.reporter.send(Report::Download(job.id, started));

    let mut body = response.into_body();
    loop {
        let frame = timeout(SILENCE_TIMEOUT, body.frame()).await;
        let Some(frame) = frame.map_err(|_| Failure::new("The website stopped sending"))? else {
            break;
        };
        let frame = frame.map_err(|_| Failure::new("The connection was lost"))?;
        if let Some(data) = frame.data_ref() {
            part.write(data)?;
            job.control
                .received
                .fetch_add(data.len() as u64, Ordering::Relaxed);
        }
    }
    part.finish(&url).map(Some)
}

fn save_data(job: &Job, chosen: Option<PathBuf>) -> Answer<Saved> {
    let broken = || Failure::new("The page made a file that cannot be read");
    let data = DataUrl::process(job.url.as_str()).map_err(|_| broken())?;
    let content_type = data.mime_type().to_string();
    let name = file_names::choose(job.name.as_deref(), &[&job.url], &content_type);
    let mut part = Part::create(job, chosen, &name, &content_type, false)?;
    let mut failure = None;
    data.decode::<_, ()>(|bytes| {
        if failure.is_none() {
            failure = part.write(bytes).err();
        }
        Ok(())
    })
    .map_err(|_| broken())?;
    match failure {
        Some(failure) => Err(failure),
        None => part.finish(&job.url),
    }
}

/// Asks for the file, and goes where the answers point to.
async fn follow(job: &Job) -> Answer<(Url, Response<hyper::body::Incoming>)> {
    let tls = ClientConfig::with_platform_verifier()
        .map_err(|error| Failure::new(format!("Could not start a secure connection: {error}")))?;
    let connector = HttpsConnectorBuilder::new()
        .with_tls_config(tls)
        .https_or_http()
        .enable_http1()
        .wrap_connector(Connector::new(job.network.proxies.clone()));
    let client: Client<_, Empty<Bytes>> = Client::builder(TokioExecutor::new()).build(connector);

    let mut url = job.url.clone();
    let mut set = Vec::new();
    for _ in 0..=MAX_REDIRECTS {
        let (answer, cookies) = oneshot::channel();
        let ask = Update::Cookies {
            url: url.clone(),
            set: std::mem::take(&mut set),
            answer,
        };
        job.reporter.send(Report::Download(job.id, ask));
        // The browser drops its end only when it closes.
        let cookies = cookies.await.map_err(|_| Failure::Cancelled)?;

        let request = request(job, &url, cookies)?;
        let response = timeout(SILENCE_TIMEOUT, client.request(request))
            .await
            .map_err(|_| Failure::new("The website does not answer"))?
            .map_err(|error| connection_failure(&error))?;
        set.extend(
            response
                .headers()
                .get_all(header::SET_COOKIE)
                .iter()
                .map(|value| {
                    let value = String::from_utf8_lossy(value.as_bytes()).into_owned();
                    (url.clone(), value)
                }),
        );
        let location = text(response.headers(), &header::LOCATION);
        if !is_redirect(response.status()) || location.is_empty() {
            return Ok((url, response));
        }
        url = redirect(&url, &location)?;
    }
    Err(Failure::new("The website sends the browser in circles"))
}

fn request(job: &Job, url: &Url, cookies: Option<String>) -> Answer<Request<Empty<Bytes>>> {
    let mut address = url.clone();
    address.set_fragment(None);
    let mut request = Request::get(address.as_str())
        .header(header::USER_AGENT, &job.network.user_agent)
        .header(header::ACCEPT, "*/*")
        // The size on the disk is then the one that the server announces.
        .header(header::ACCEPT_ENCODING, "identity");
    if let Some(referrer) = job.referrer.as_ref().and_then(|page| referrer(page, url)) {
        request = request.header(header::REFERER, referrer);
    }
    if let Some(cookies) = cookies
        && let Ok(mut cookies) = HeaderValue::from_bytes(cookies.as_bytes())
    {
        cookies.set_sensitive(true);
        request = request.header(header::COOKIE, cookies);
    }
    request
        .body(Empty::new())
        .map_err(|_| Failure::new("The address is not valid"))
}

fn is_redirect(status: StatusCode) -> bool {
    matches!(status.as_u16(), 301 | 302 | 303 | 307 | 308)
}

/// Where a redirect leads. It cannot leave a secure connection, or the web.
fn redirect(from: &Url, location: &str) -> Answer<Url> {
    let to = from
        .join(location)
        .map_err(|_| Failure::new("The website points to an address that is not valid"))?;
    match (from.scheme(), to.scheme()) {
        (_, "https") | ("http", "http") => Ok(to),
        ("https", "http") => Err(Failure::new(
            "The website points to an address that is not secure",
        )),
        _ => Err(Failure::new("The website points to something else")),
    }
}

/// What to tell `target` about the page with the link: all of its address on the same website,
/// only the name of the website elsewhere, and nothing without encryption.
fn referrer(page: &Url, target: &Url) -> Option<String> {
    let is_web = matches!(page.scheme(), "http" | "https");
    if !is_web || (page.scheme() == "https" && target.scheme() != "https") {
        return None;
    }
    if page.origin() != target.origin() {
        return Some(format!("{}/", page.origin().ascii_serialization()));
    }
    let mut page = page.clone();
    page.set_fragment(None);
    let _ = page.set_username("");
    let _ = page.set_password(None);
    Some(page.into())
}

/// Whether an answer is for the tab. Many pages about files have addresses like those files, and
/// an error is easier to understand in the words of the website.
fn is_page(asked: &Url, status: StatusCode, content_type: &str, disposition: &Disposition) -> bool {
    if disposition.attachment && status.is_success() {
        return false;
    }
    match file_names::essence(content_type).as_str() {
        "text/html" | "application/xhtml+xml" => true,
        // Someone who follows a link to `list.csv` wants that file. Without such a name, only the
        // type counts.
        _ => !file_names::is_file(asked) && file_names::is_showable(content_type),
    }
}

fn refused(status: StatusCode) -> Failure {
    Failure::new(match status.as_u16() {
        401 | 403 => "The website does not allow this download".to_owned(),
        404 | 410 => "The website no longer has this file".to_owned(),
        500..=599 => format!("The website has a problem (error {})", status.as_u16()),
        _ => format!("The website refused (error {})", status.as_u16()),
    })
}

fn connection_failure(error: &hyper_util::client::legacy::Error) -> Failure {
    Failure::new(match tls_error(error) {
        Some(rustls::Error::InvalidCertificate(_)) => "The website's certificate is not valid",
        Some(_) => "Could not make a secure connection to the website",
        None if error.is_connect() => "Could not connect to the website",
        None => "The connection was lost",
    })
}

/// Looks for the reason of an error. The libraries wrap it several times.
fn tls_error<'a>(error: &'a (dyn std::error::Error + 'static)) -> Option<&'a rustls::Error> {
    if let Some(error) = error.downcast_ref() {
        return Some(error);
    }
    // This type hides what it wraps from `source`.
    if let Some(inner) = error
        .downcast_ref::<io::Error>()
        .and_then(io::Error::get_ref)
    {
        return tls_error(inner);
    }
    tls_error(error.source()?)
}

/// A header as text. Names of files often arrive as plain UTF-8, which is not allowed but works in
/// other browsers.
fn text(headers: &HeaderMap, name: &HeaderName) -> String {
    let value = headers.get(name).map_or(&[][..], HeaderValue::as_bytes);
    String::from_utf8_lossy(value).trim().to_owned()
}

/// An unfinished file. It goes away unless it is finished.
struct Part {
    /// Where the file goes in the end.
    path: PathBuf,
    /// Where it is until then.
    part: PathBuf,
    /// Whether the user chose `path`, and agreed to replace what is there.
    chosen: bool,
    output: Option<Output>,
}

enum Output {
    Plain(File),
    Unpacked(Box<GzDecoder<File>>),
}

impl Part {
    fn create(
        job: &Job,
        chosen: Option<PathBuf>,
        name: &str,
        content_type: &str,
        unpack: bool,
    ) -> Answer<Self> {
        let is_chosen = chosen.is_some();
        let (path, part, file) = match (chosen, &job.place) {
            (Some(path), _) => create_chosen(&path, content_type),
            (None, Place::Folder(folder)) => create_free(folder, name),
            (None, Place::Ask(_)) => return Err(Failure::Cancelled),
        }
        .map_err(|error| Failure::disk(&error))?;
        Ok(Self {
            path,
            part,
            chosen: is_chosen,
            output: Some(if unpack {
                Output::Unpacked(Box::new(GzDecoder::new(file)))
            } else {
                Output::Plain(file)
            }),
        })
    }

    fn write(&mut self, data: &[u8]) -> Answer<()> {
        match self.output.as_mut().expect("the file is open") {
            Output::Plain(file) => file.write_all(data),
            Output::Unpacked(decoder) => decoder.write_all(data),
        }
        .map_err(|error| Failure::disk(&error))
    }

    /// Gives the file its real name.
    fn finish(mut self, url: &Url) -> Answer<Saved> {
        let mut finish = || {
            let file = match self.output.take().expect("the file is open") {
                Output::Plain(file) => file,
                Output::Unpacked(decoder) => decoder.finish()?,
            };
            let size = file.metadata()?.len();
            drop(file);
            // Before the file gets its name, so that nobody can open it without the mark.
            #[cfg(windows)]
            mark_as_downloaded(&self.part, url);
            #[cfg(not(windows))]
            let _ = url;
            if !self.chosen {
                self.path = reserve(&self.path)?;
            }
            fs::rename(&self.part, &self.path).inspect_err(|_| {
                if !self.chosen {
                    let _ = fs::remove_file(&self.path);
                }
            })?;
            Ok(size)
        };
        let size = finish().map_err(|error| Failure::disk(&error))?;
        Ok(Saved {
            path: std::mem::take(&mut self.path),
            size,
        })
    }
}

impl Drop for Part {
    fn drop(&mut self) {
        // Windows does not delete open files.
        self.output = None;
        // After `finish`, there is nothing left under this name.
        let _ = fs::remove_file(&self.part);
    }
}

/// Creates the unfinished file next to a path that the user chose.
fn create_chosen(path: &Path, content_type: &str) -> io::Result<(PathBuf, PathBuf, File)> {
    let mut path = path.to_owned();
    // The dialog opens before the website says what the file is.
    if path.extension().is_none()
        && let Some(ending) = file_names::ending_for(content_type)
    {
        let named = path.with_extension(ending);
        if named.symlink_metadata().is_err() {
            path = named;
        }
    }
    let folder = path.parent().unwrap_or(Path::new("")).to_owned();
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let part = file_names::part_path(&file_names::free_path(&folder, &name));
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&part)?;
    Ok((path, part, file))
}

/// Creates the unfinished file for the first free name.
fn create_free(folder: &Path, name: &str) -> io::Result<(PathBuf, PathBuf, File)> {
    fs::create_dir_all(folder)?;
    loop {
        let path = file_names::free_path(folder, name);
        let part = file_names::part_path(&path);
        match OpenOptions::new().write(true).create_new(true).open(&part) {
            Ok(file) => return Ok((path, part, file)),
            // Another download took the name in this moment.
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
    }
}

/// Creates an empty file at the final path, since renaming would replace one that appeared there
/// while the download ran. Returns another path in that case.
fn reserve(path: &Path) -> io::Result<PathBuf> {
    let folder = path.parent().unwrap_or(Path::new(""));
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let mut path = path.to_owned();
    loop {
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(_) => return Ok(path),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                path = file_names::free_path(folder, &name);
            }
            Err(error) => return Err(error),
        }
    }
}

/// Tells Windows that a file is from the internet, so that it checks a program before it runs, and
/// Office opens a document in its protected view. File systems other than NTFS cannot keep this.
#[cfg(windows)]
fn mark_as_downloaded(path: &Path, url: &Url) {
    let mut stream = path.as_os_str().to_owned();
    stream.push(":Zone.Identifier");
    let _ = fs::write(PathBuf::from(stream), zone(url));
}

#[cfg(any(windows, test))]
fn zone(url: &Url) -> String {
    let host = if matches!(url.scheme(), "http" | "https") {
        let mut url = url.clone();
        let _ = url.set_username("");
        let _ = url.set_password(None);
        url.into()
    } else {
        // What Windows itself writes when there is no real address.
        "about:internet".to_owned()
    };
    format!("[ZoneTransfer]\r\nZoneId=3\r\nHostUrl={host}\r\n")
}

/// Connects to a server, through a proxy if there is one for it.
#[derive(Clone)]
struct Connector {
    direct: HttpConnector,
    proxies: Arc<Matcher>,
}

type BoxError = Box<dyn std::error::Error + Send + Sync>;

impl Connector {
    fn new(proxies: Arc<Matcher>) -> Self {
        let mut direct = HttpConnector::new();
        direct.enforce_http(false);
        direct.set_connect_timeout(Some(CONNECT_TIMEOUT));
        Self { direct, proxies }
    }
}

impl Service<Uri> for Connector {
    type Response = TokioIo<TcpStream>;
    type Error = BoxError;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, BoxError>> + Send>>;

    fn poll_ready(&mut self, context: &mut Context<'_>) -> Poll<Result<(), BoxError>> {
        self.direct.poll_ready(context).map_err(BoxError::from)
    }

    fn call(&mut self, target: Uri) -> Self::Future {
        let Some(proxy) = self.proxies.intercept(&target) else {
            let connection = self.direct.call(target);
            return Box::pin(async { connection.await.map_err(BoxError::from) });
        };
        let mut tunnel = Tunnel::new(proxy.uri().clone(), self.direct.clone());
        if let Some(login) = proxy.basic_auth() {
            tunnel = tunnel.with_auth(login.clone());
        }
        Box::pin(async move { tunnel.call(target).await.map_err(BoxError::from) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn url(text: &str) -> Url {
        Url::parse(text).unwrap()
    }

    fn to(from: &str, location: &str) -> Option<String> {
        redirect(&url(from), location).ok().map(String::from)
    }

    #[test]
    fn redirects_stay_secure_and_on_the_web() {
        let secure = "https://a.com/x/y";
        assert_eq!(to(secure, "z?b").unwrap(), "https://a.com/x/z?b");
        assert_eq!(to(secure, "//b.com/z").unwrap(), "https://b.com/z");
        assert_eq!(to(secure, "http://a.com/z"), None);
        assert_eq!(
            to("http://a.com/x", "https://a.com/x").unwrap(),
            "https://a.com/x"
        );
        assert_eq!(
            to("http://a.com/x", "http://b.com/").unwrap(),
            "http://b.com/"
        );
        for other in ["file:///etc/passwd", "data:text/plain,a", "ftp://a.com/a"] {
            assert_eq!(to("http://a.com/x", other), None, "{other}");
        }
    }

    #[test]
    fn other_websites_learn_little_about_the_page() {
        let from =
            |page: &str, target: &str| referrer(&url(page), &url(target)).unwrap_or_default();
        let page = "https://me:pw@a.com/private?id=1#part";
        assert_eq!(from(page, "https://a.com/f"), "https://a.com/private?id=1");
        assert_eq!(from(page, "https://b.com/f"), "https://a.com/");
        assert_eq!(from(page, "http://a.com/f"), "");
        assert_eq!(from("http://a.com/p", "https://b.com/f"), "http://a.com/");
        assert_eq!(from("data:text/html,a", "https://b.com/f"), "");
        assert_eq!(from("file:///home/me/a.html", "https://b.com/f"), "");
    }

    #[test]
    fn pages_are_told_from_files() {
        let answer = |asked, status: u16, content_type, header| {
            let status = StatusCode::from_u16(status).unwrap();
            let disposition = file_names::disposition(header);
            is_page(&url(asked), status, content_type, &disposition)
        };
        let page = |status, content_type, header| {
            answer("https://a.com/a.zip", status, content_type, header)
        };
        assert!(page(200, "text/html; charset=utf-8", ""));
        assert!(page(404, "text/html", ""));
        assert!(page(403, "text/html", "attachment"));
        assert!(!page(200, "text/html", "attachment; filename=a.html"));
        assert!(!page(200, "application/zip", ""));
        assert!(!page(200, "", ""));
        assert!(!page(200, "text/plain", ""));

        let page = |status, content_type, header| {
            answer("https://a.com/download", status, content_type, header)
        };
        assert!(page(200, "text/plain; charset=utf-8", ""));
        assert!(page(200, "image/png", "inline"));
        assert!(!page(200, "text/plain", "attachment"));
        assert!(!page(200, "text/csv", ""));
        assert!(!page(200, "application/octet-stream", ""));
    }

    #[test]
    fn the_mark_of_the_web_names_the_source() {
        assert_eq!(
            zone(&url("https://me:pw@a.com/setup.exe?a=1")),
            "[ZoneTransfer]\r\nZoneId=3\r\nHostUrl=https://a.com/setup.exe?a=1\r\n"
        );
        assert!(zone(&url("data:text/plain,a")).contains("HostUrl=about:internet\r\n"));
    }

    #[test]
    fn a_bad_certificate_is_found_in_other_errors() {
        let reason = rustls::Error::InvalidCertificate(rustls::CertificateError::Expired);
        let error = io::Error::other(io::Error::new(io::ErrorKind::InvalidData, reason.clone()));
        assert_eq!(tls_error(&error), Some(&reason));
        assert_eq!(tls_error(&io::Error::other("something else")), None);
    }

    #[test]
    fn an_unfinished_file_disappears() {
        let folder = std::env::temp_dir().join(format!("fetch-{}", std::process::id()));
        let create = || {
            let (path, part, file) = create_free(&folder, "a.txt").unwrap();
            Part {
                path,
                part,
                chosen: false,
                output: Some(Output::Plain(file)),
            }
        };
        let mut first = create();
        let second = create();
        assert_eq!(second.path, folder.join("a (1).txt"));
        first.write(b"one").unwrap();
        // Something else takes the name before the download is done.
        fs::write(folder.join("a.txt"), "other").unwrap();
        drop(second);
        let saved = first.finish(&url("https://a.com/")).unwrap();
        assert_eq!((saved.path, saved.size), (folder.join("a (1).txt"), 3));
        assert_eq!(fs::read(folder.join("a.txt")).unwrap(), b"other");
        assert_eq!(fs::read_dir(&folder).unwrap().count(), 2);
        fs::remove_dir_all(&folder).unwrap();
    }
}
