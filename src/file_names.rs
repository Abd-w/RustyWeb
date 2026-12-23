//! Names for downloaded files: which name a website gives, and what is left of it that is safe.

use std::path::{Path, PathBuf};

use percent_encoding::percent_decode_str;
use servo_media::SupportsMediaType;
use url::Url;

use crate::media::formats;

/// Addresses that end like this are files to save. Servo could not show any of them, and the
/// website can still answer with a page, see `fetch.rs`.
#[rustfmt::skip]
const FILES: &[&str] = &[
    // Archives and disk images
    "zip", "7z", "rar", "gz", "tgz", "bz2", "tbz2", "xz", "txz", "zst", "tar", "cab", "iso",
    "img", "dmg", "vhd", "vhdx",
    // Programs
    "exe", "msi", "msix", "msixbundle", "appx", "appxbundle", "apk", "deb", "rpm", "appimage",
    "pkg", "jar", "xpi", "crx", "vsix", "whl", "bin",
    // Documents
    "pdf", "doc", "docx", "docm", "dot", "dotx", "xls", "xlsx", "xlsm", "xlsb", "ppt", "pptx",
    "pptm", "pps", "ppsx", "odt", "ods", "odp", "rtf", "csv", "epub", "mobi", "azw3", "djvu",
    "vsdx", "accdb", "mdb", "one", "pub", "psd", "ai", "ics", "vcf",
    // Sound and video that the player does not know
    "wma", "avi", "wmv", "mpg", "mpeg", "ogv", "3gp",
    // Others
    "ttf", "otf", "torrent", "blend", "stl", "dwg", "dxf",
];

/// Files that can run something when they are opened.
#[rustfmt::skip]
const PROGRAMS: &[&str] = &[
    "exe", "com", "scr", "pif", "msi", "msp", "msix", "msixbundle", "appx", "appxbundle",
    "appinstaller", "application", "appref-ms", "gadget", "bat", "cmd", "ps1", "psm1", "vb",
    "vbs", "vbe", "js", "jse", "ws", "wsf", "wsh", "msc", "cpl", "dll", "sys", "inf", "reg",
    "lnk", "url", "scf", "hta", "chm", "hlp", "jar", "jnlp", "py", "pyw", "iso", "img", "vhd",
    "vhdx", "docm", "dotm", "xlsm", "xltm", "xlam", "xll", "pptm", "ppam", "sldm", "library-ms",
    "search-ms", "settingcontent-ms", "website", "diagcab", "rdp", "sh", "run", "desktop",
    "appimage", "deb", "rpm",
];

/// Endings of addresses that say how the website makes the file, not what the file is.
#[rustfmt::skip]
const SCRIPTS: &[&str] = &[
    "php", "asp", "aspx", "ashx", "jsp", "do", "cgi", "pl", "cfm",
];

/// The usual ending for the types that websites often send without one.
const TYPES: &[(&str, &str)] = &[
    ("application/pdf", "pdf"),
    ("application/zip", "zip"),
    ("application/x-zip-compressed", "zip"),
    ("application/gzip", "gz"),
    ("application/x-gzip", "gz"),
    ("application/x-7z-compressed", "7z"),
    ("application/vnd.rar", "rar"),
    ("application/x-msdownload", "exe"),
    ("application/json", "json"),
    ("application/xml", "xml"),
    ("application/epub+zip", "epub"),
    ("application/msword", "doc"),
    ("application/vnd.ms-excel", "xls"),
    ("application/vnd.ms-powerpoint", "ppt"),
    (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "docx",
    ),
    (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "xlsx",
    ),
    (
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "pptx",
    ),
    ("audio/mpeg", "mp3"),
    ("audio/mp4", "m4a"),
    ("audio/ogg", "ogg"),
    ("audio/wav", "wav"),
    ("image/avif", "avif"),
    ("image/bmp", "bmp"),
    ("image/gif", "gif"),
    ("image/jpeg", "jpg"),
    ("image/png", "png"),
    ("image/svg+xml", "svg"),
    ("image/webp", "webp"),
    ("image/x-icon", "ico"),
    ("image/vnd.microsoft.icon", "ico"),
    ("text/calendar", "ics"),
    ("text/css", "css"),
    ("text/csv", "csv"),
    ("text/html", "html"),
    ("application/xhtml+xml", "html"),
    ("text/plain", "txt"),
    ("text/xml", "xml"),
    ("video/mp4", "mp4"),
    ("video/webm", "webm"),
];

/// File systems allow 255 bytes. This leaves room for a number and for `.part`, and keeps the whole
/// path short enough for Windows programs that stop at 260 characters.
const MAX_LEN: usize = 150;

/// Whether an address looks like a file that the browser should save rather than show.
pub fn is_file(url: &Url) -> bool {
    matches!(url.scheme(), "http" | "https") && is_one_of(&name_in_url(url), FILES)
}

/// Whether an address without such an ending still sounds like a file, as in `/report/download` or
/// `/file?id=1&dl=1`. It is worth asking about these before Servo gets them: Servo loads a file that
/// it cannot show completely into memory, and some websites give out a file only once.
pub fn may_be_file(url: &Url) -> bool {
    if !matches!(url.scheme(), "http" | "https") {
        return false;
    }
    let is_word = |word: &str| {
        let word = word.to_ascii_lowercase();
        matches!(word.as_str(), "download" | "dl" | "attachment" | "export")
    };
    is_word(&name_in_url(url))
        || url.query_pairs().any(|(key, value)| {
            // The last two are how links to cloud storage set the header.
            (is_word(&key) && !matches!(&*value, "0" | "false" | "no"))
                || (matches!(&*key, "response-content-disposition" | "rscd")
                    && value.trim_start().starts_with("attachment"))
        })
}

/// Whether Servo can show a type. This has only those that it surely can.
pub fn is_showable(content_type: &str) -> bool {
    let essence = essence(content_type);
    match essence.split_once('/') {
        Some(("text", kind)) => !matches!(kind, "csv" | "calendar" | "x-vcard" | "vcard"),
        Some(("image", kind)) => kind != "vnd.adobe.photoshop",
        Some(("audio" | "video", _)) => is_playable(&essence),
        Some(("application", kind)) => {
            matches!(kind, "json" | "xml" | "xhtml+xml" | "javascript")
                || kind.ends_with("+json")
                || kind.ends_with("+xml")
        }
        _ => false,
    }
}

/// Whether the player knows this type of sound or video.
pub fn is_playable(content_type: &str) -> bool {
    formats::can_play(content_type) != SupportsMediaType::No
}

pub fn is_program(name: &str) -> bool {
    is_one_of(name, PROGRAMS)
}

pub fn is_gzip(name: &str) -> bool {
    is_one_of(name, &["gz", "tgz", "svgz"])
}

fn is_one_of(name: &str, endings: &[&str]) -> bool {
    let ending = split(name).1.to_ascii_lowercase();
    let ending = ending.rsplit('.').next().unwrap_or_default();
    endings.contains(&ending)
}

/// What a `Content-Disposition` header says.
#[derive(Debug, Default, PartialEq)]
pub struct Disposition {
    pub attachment: bool,
    pub name: Option<String>,
}

/// Reads the header as RFC 6266 has it, and more loosely where websites do not follow that.
pub fn disposition(header: &str) -> Disposition {
    let mut parts = split_quoted(header);
    let kind = if parts.is_empty() {
        String::new()
    } else {
        parts.remove(0)
    };
    let mut plain = None;
    let mut encoded = None;
    for part in parts {
        let Some((key, value)) = part.split_once('=') else {
            continue;
        };
        match key.trim().to_ascii_lowercase().as_str() {
            "filename" => plain = plain.or(Some(unquote(value.trim()))),
            "filename*" => encoded = encoded.or_else(|| decode_extended(value.trim())),
            _ => {}
        }
    }
    let kind = kind.trim();
    Disposition {
        // Some websites leave the first word out. RFC 6266 treats unknown ones as an attachment.
        attachment: !kind.is_empty() && !kind.eq_ignore_ascii_case("inline"),
        name: encoded.or(plain).filter(|name| !name.trim().is_empty()),
    }
}

/// Splits at semicolons that are not inside quotes.
fn split_quoted(header: &str) -> Vec<String> {
    let mut parts = vec![String::new()];
    let mut quoted = false;
    let mut escaped = false;
    for character in header.chars() {
        if character == ';' && !quoted {
            parts.push(String::new());
            continue;
        }
        if character == '"' && !escaped {
            quoted = !quoted;
        }
        escaped = quoted && character == '\\' && !escaped;
        parts
            .last_mut()
            .expect("there is always one")
            .push(character);
    }
    parts
}

fn unquote(value: &str) -> String {
    let Some(inner) = value.strip_prefix('"') else {
        return value.to_owned();
    };
    let inner = inner.strip_suffix('"').unwrap_or(inner);
    let mut text = String::new();
    let mut characters = inner.chars();
    while let Some(character) = characters.next() {
        text.extend(if character == '\\' {
            characters.next()
        } else {
            Some(character)
        });
    }
    text
}

/// Decodes a value such as `UTF-8'en'%E2%82%AC.txt`.
fn decode_extended(value: &str) -> Option<String> {
    let value = unquote(value);
    let (charset, rest) = value.split_once('\'')?;
    let (_, text) = rest.split_once('\'')?;
    let bytes: Vec<u8> = percent_decode_str(text).collect();
    if charset.eq_ignore_ascii_case("iso-8859-1") {
        return Some(bytes.into_iter().map(char::from).collect());
    }
    String::from_utf8(bytes).ok()
}

/// The last part of the path in an address.
pub fn name_in_url(url: &Url) -> String {
    let path = if url.scheme() == "data" {
        ""
    } else {
        url.path()
    };
    let last = path.rsplit('/').find(|part| !part.is_empty());
    percent_decode_str(last.unwrap_or_default())
        .decode_utf8_lossy()
        .into_owned()
}

/// Chooses a safe name for a file. `named` is what the website calls it, and `urls` are the
/// addresses it could be called after, the best first.
pub fn choose(named: Option<&str>, urls: &[&Url], content_type: &str) -> String {
    let by_type = ending_for(content_type);
    if let Some(named) = named {
        return with_ending(clean(named), by_type);
    }
    let names: Vec<String> = urls.iter().map(|url| name_in_url(url)).collect();
    let name = names
        .iter()
        .find(|name| is_one_of(name, FILES))
        .or(names.iter().find(|name| !name.is_empty()));
    let name = clean(name.map_or("", String::as_str));
    let (stem, ending) = split(&name);
    if by_type.is_some() && SCRIPTS.contains(&ending.to_ascii_lowercase().as_str()) {
        return with_ending(stem.to_owned(), by_type);
    }
    with_ending(name, by_type)
}

/// Adds an ending to a name that has none.
pub fn with_ending(name: String, ending: Option<&str>) -> String {
    match ending {
        Some(ending) if split(&name).1.is_empty() => format!("{name}.{ending}"),
        _ => name,
    }
}

/// The usual ending for a `Content-Type`.
pub fn ending_for(content_type: &str) -> Option<&'static str> {
    let essence = essence(content_type);
    let found = TYPES.iter().find(|(name, _)| *name == essence);
    found.map(|(_, ending)| *ending)
}

/// A `Content-Type` without its parameters.
pub fn essence(content_type: &str) -> String {
    let essence = content_type.split(';').next().unwrap_or_default();
    essence.trim().to_ascii_lowercase()
}

/// Makes a name from a website safe on Windows, and keeps it from hiding what it is.
pub fn clean(name: &str) -> String {
    let name = name.rsplit(['/', '\\']).next().unwrap_or_default();
    let name: String = name
        .chars()
        .filter(|character| !character.is_control() && !is_invisible(*character))
        .map(|character| match character {
            // The colon also starts the name of a hidden stream of the file.
            '<' | '>' | ':' | '"' | '|' | '?' | '*' => '_',
            _ if character.is_whitespace() => ' ',
            _ => character,
        })
        .collect();
    // Windows drops dots and spaces at the end, and a dot at the start hides a file elsewhere.
    let name = name.trim_start_matches(['.', ' ']);
    let name = shorten(name.trim_end_matches(['.', ' ']));
    if name.is_empty() {
        "download".to_owned()
    } else if is_reserved(&name) {
        format!("_{name}")
    } else {
        name
    }
}

/// Characters that take no space or change the direction of the text. They can make `txt.exe` look
/// like `exe.txt`.
fn is_invisible(character: char) -> bool {
    matches!(character,
        '\u{ad}' | '\u{61c}' | '\u{180e}' | '\u{200b}'..='\u{200f}' | '\u{2028}'..='\u{202e}'
        | '\u{2060}'..='\u{206f}' | '\u{feff}' | '\u{fff9}'..='\u{fffb}')
}

/// Windows keeps these names for devices, with any ending.
fn is_reserved(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or_default();
    let stem = stem.trim_end().to_ascii_uppercase();
    if matches!(
        stem.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) {
        return true;
    }
    let port = stem
        .strip_prefix("COM")
        .or_else(|| stem.strip_prefix("LPT"));
    port.is_some_and(|number| {
        let mut characters = number.chars();
        matches!(characters.next(), Some('0'..='9' | '¹' | '²' | '³'))
            && characters.next().is_none()
    })
}

/// Cuts the middle out of a long name, so that it keeps its ending.
fn shorten(name: &str) -> String {
    if name.len() <= MAX_LEN {
        return name.to_owned();
    }
    let (stem, ending) = split(name);
    let ending = if ending.len() > 20 { "" } else { ending };
    let mut end = MAX_LEN - ending.len() - 1;
    let stem = if ending.is_empty() { name } else { stem };
    while !stem.is_char_boundary(end) {
        end -= 1;
    }
    let stem = stem[..end].trim_end_matches(['.', ' ']);
    if ending.is_empty() {
        stem.to_owned()
    } else {
        format!("{stem}.{ending}")
    }
}

/// Splits a name into the part before the ending and the ending, such as `zip` or `tar.gz`.
fn split(name: &str) -> (&str, &str) {
    let Some((stem, ending)) = name.rsplit_once('.') else {
        return (name, "");
    };
    // In a name like `Version 2.1 of the plan`, the dot does not start an ending.
    if stem.is_empty() || ending.is_empty() || ending.contains(' ') {
        return (name, "");
    }
    let start = stem.len().saturating_sub(4);
    if start > 0
        && stem
            .get(start..)
            .is_some_and(|end| end.eq_ignore_ascii_case(".tar"))
    {
        return (&name[..start], &name[start + 1..]);
    }
    (stem, ending)
}

/// The path of the unfinished file that belongs to `path`.
pub fn part_path(path: &Path) -> PathBuf {
    let mut part = path.as_os_str().to_owned();
    part.push(".part");
    part.into()
}

/// The first of `file.zip`, `file (1).zip` and so on that neither exists nor is being downloaded.
pub fn free_path(folder: &Path, name: &str) -> PathBuf {
    let (stem, ending) = split(name);
    let dot = if ending.is_empty() { "" } else { "." };
    // A broken link does not "exist", but its name is taken all the same.
    let taken = |path: &Path| path.symlink_metadata().is_ok();
    let mut path = folder.join(name);
    let mut number = 1;
    while taken(&path) || taken(&part_path(&path)) {
        path = folder.join(format!("{stem} ({number}){dot}{ending}"));
        number += 1;
    }
    path
}

#[cfg(test)]
mod tests {
    use super::*;

    fn url(text: &str) -> Url {
        Url::parse(text).unwrap()
    }

    fn name(header: &str) -> Option<String> {
        disposition(header).name
    }

    #[test]
    fn files_are_known_by_the_end_of_the_path() {
        for file in [
            "https://a.com/x.zip",
            "https://a.com/x.ZIP?a=b#c",
            "http://a.com/a.tar.gz",
            "https://a.com/My%20Report.PDF",
            "https://a.com/x.zip/",
        ] {
            assert!(is_file(&url(file)), "{file}");
        }
        for page in [
            "https://zip.com/",
            "https://a.zip",
            "https://a.com/x.html",
            "https://a.com/zip",
            "https://a.com/?file=x.zip",
            "https://a.com/x.png",
            "file:///tmp/x.zip",
        ] {
            assert!(!is_file(&url(page)), "{page}");
        }
    }

    #[test]
    fn some_addresses_sound_like_files() {
        for file in [
            "https://a.com/files/setup/download",
            "https://a.com/report/Export/",
            "https://a.com/f?id=1&dl=1",
            "https://a.com/uc?export=download&id=1",
            "https://s3.a.com/8f3a?response-content-disposition=attachment%3B%20filename%3Da",
        ] {
            assert!(may_be_file(&url(file)), "{file}");
        }
        for page in [
            "https://a.com/downloads/",
            "https://a.com/download/thanks",
            "https://a.com/f?dl=0",
            "https://a.com/?q=download",
            "https://download.a.com/",
        ] {
            assert!(!may_be_file(&url(page)), "{page}");
        }
    }

    #[test]
    fn names_come_from_the_header() {
        assert_eq!(name("attachment; filename=a.txt").unwrap(), "a.txt");
        assert_eq!(
            name(r#"attachment; filename="a; b \"c\".txt""#).unwrap(),
            r#"a; b "c".txt"#
        );
        assert_eq!(name("ATTACHMENT;FileName = \"a.txt\" ").unwrap(), "a.txt");
        assert_eq!(name("attachment; filename=\"open.txt").unwrap(), "open.txt");
        assert_eq!(name("attachment"), None);
        assert_eq!(name("attachment; filename=\"\""), None);
    }

    #[test]
    fn the_extended_name_wins() {
        assert_eq!(
            name("attachment; filename=\"EUR.txt\"; filename*=UTF-8''%e2%82%ac%20rates.txt")
                .unwrap(),
            "€ rates.txt"
        );
        assert_eq!(
            name("attachment; filename*=iso-8859-1'en'%A3.txt; filename=b.txt").unwrap(),
            "£.txt"
        );
        // A broken one does not count.
        assert_eq!(
            name("attachment; filename*=UTF-8''%ff%fe; filename=b.txt").unwrap(),
            "b.txt"
        );
        assert_eq!(
            name("attachment; filename*=nonsense; filename=b.txt").unwrap(),
            "b.txt"
        );
    }

    #[test]
    fn what_the_player_knows_opens_in_a_tab() {
        for shown in [
            "video/mp4",
            "audio/mpeg",
            "video/webm; codecs=vp9",
            "image/png",
        ] {
            assert!(is_showable(shown), "{shown}");
        }
        for saved in [
            "video/x-msvideo",
            "audio/x-ms-wma",
            "application/octet-stream",
        ] {
            assert!(!is_showable(saved), "{saved}");
        }
        assert!(!is_file(&url("https://a.com/x.mp4")));
        assert!(is_file(&url("https://a.com/x.avi")));
    }

    #[test]
    fn only_inline_files_can_be_shown() {
        assert!(disposition("attachment").attachment);
        assert!(disposition("unknown; filename=a").attachment);
        assert!(!disposition("inline; filename=a").attachment);
        assert_eq!(disposition(""), Disposition::default());
    }

    #[test]
    fn names_cannot_leave_the_folder() {
        assert_eq!(clean("../../etc/passwd"), "passwd");
        assert_eq!(clean(r"C:\Windows\System32\evil.dll"), "evil.dll");
        assert_eq!(clean(".."), "download");
        assert_eq!(clean("a/"), "download");
        assert_eq!(clean(".bashrc"), "bashrc");
        assert_eq!(
            choose(None, &[&url("https://a.com/x/..%2f..%2fa.zip")], ""),
            "a.zip"
        );
    }

    #[test]
    fn names_are_legal_on_windows() {
        assert_eq!(clean("a<b>c:d\"e|f?g*h.txt"), "a_b_c_d_e_f_g_h.txt");
        assert_eq!(clean("a.exe:Zone.Identifier"), "a.exe_Zone.Identifier");
        assert_eq!(clean("tab\tnew\nline\0.txt"), "tabnewline.txt");
        assert_eq!(clean("setup.exe. . "), "setup.exe");
        assert_eq!(clean("   "), "download");
        for reserved in [
            "CON",
            "nul.txt",
            "com1.tar.gz",
            "LPT9",
            "Aux .txt",
            "COM².txt",
        ] {
            assert_eq!(clean(reserved), format!("_{reserved}"));
        }
        for fine in ["console.txt", "COM10", "common", "null.txt"] {
            assert_eq!(clean(fine), fine);
        }
    }

    #[test]
    fn names_cannot_hide_their_ending() {
        assert_eq!(clean("photo\u{202e}gpj.exe"), "photogpj.exe");
        assert_eq!(clean("a\u{200b}.txt"), "a.txt");
    }

    #[test]
    fn long_names_keep_their_ending() {
        let long = clean(&format!("{}.tar.gz", "ä".repeat(300)));
        assert!(
            long.len() <= MAX_LEN && long.ends_with("ä.tar.gz"),
            "{long}"
        );
        let long = clean(&"x".repeat(1000));
        assert!(long.len() <= MAX_LEN, "{long}");
        let long = clean(&format!("a.{}", "x".repeat(1000)));
        assert!(long.len() <= MAX_LEN, "{long}");
    }

    #[test]
    fn a_name_comes_from_the_best_source() {
        let start = url("https://a.com/Setup%201.0.exe");
        let end = url("https://cdn.a.com/blob/8f3a?sig=x");
        let choose_from = |named, urls: &[&Url]| choose(named, urls, "application/octet-stream");
        assert_eq!(choose_from(None, &[&end, &start]), "Setup 1.0.exe");
        assert_eq!(choose_from(None, &[&end]), "8f3a");
        assert_eq!(choose_from(Some("a.bin"), &[&end, &start]), "a.bin");
        assert_eq!(choose_from(None, &[&url("https://a.com/")]), "download");
    }

    #[test]
    fn the_type_gives_a_missing_ending() {
        let image = url("https://a.com/image.php?id=1");
        assert_eq!(choose(None, &[&image], "image/png"), "image.png");
        assert_eq!(choose(None, &[&image], "unknown/type"), "image.php");
        let report = url("https://a.com/report");
        assert_eq!(
            choose(None, &[&report], "Application/PDF; a=b"),
            "report.pdf"
        );
        assert_eq!(
            choose(Some("Plan 2.1 final"), &[&report], "application/pdf"),
            "Plan 2.1 final.pdf"
        );
        assert_eq!(
            choose(None, &[&url("data:text/csv,a")], "text/csv"),
            "download.csv"
        );
    }

    #[test]
    fn a_name_in_use_gets_a_number() {
        let folder = std::env::temp_dir().join(format!("names-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        assert_eq!(free_path(&folder, "a.tar.gz"), folder.join("a.tar.gz"));
        std::fs::write(folder.join("a.tar.gz"), "").unwrap();
        std::fs::write(folder.join("a (1).tar.gz.part"), "").unwrap();
        assert_eq!(free_path(&folder, "a.tar.gz"), folder.join("a (2).tar.gz"));
        std::fs::write(folder.join("b"), "").unwrap();
        assert_eq!(free_path(&folder, "b"), folder.join("b (1)"));
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn programs_are_known() {
        assert!(is_program("Setup.EXE") && is_program("a.pdf.lnk"));
        assert!(!is_program("a.pdf") && !is_program("exe"));
    }
}
