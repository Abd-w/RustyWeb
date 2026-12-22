//! Reads and writes the file that browsers use to exchange bookmarks. It looks like HTML from 1996:
//! lists that are never closed, and folders as headings.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use rfd::FileDialog;
use url::Url;

use crate::store::Bookmark;

/// No list of bookmarks is larger. A picture that was chosen by mistake can be.
const LARGEST: u64 = 64 * 1024 * 1024;

/// What was in a file.
#[derive(Debug, Default, PartialEq)]
pub struct Contents {
    /// The title and the address of each bookmark, from all folders.
    pub bookmarks: Vec<(String, String)>,
    pub has_folders: bool,
}

/// Lets the user choose a file. This waits for the answer, so it belongs on a thread of its own.
pub fn ask_and_read(dialog: FileDialog) -> Option<Result<Contents, String>> {
    let path = dialog
        .set_title("Import bookmarks")
        .add_filter("Bookmarks", &["html", "htm"])
        .add_filter("All files", &["*"])
        .pick_file()?;
    Some(read_file(&path))
}

fn read_file(path: &Path) -> Result<Contents, String> {
    let size = fs::metadata(path).map_err(|error| error.to_string())?.len();
    if size > LARGEST {
        return Err("the file is too large".to_owned());
    }
    let bytes = fs::read(path).map_err(|error| error.to_string())?;
    let contents = read(&String::from_utf8_lossy(&bytes));
    if contents.bookmarks.is_empty() {
        return Err("there are no bookmarks in this file".to_owned());
    }
    Ok(contents)
}

/// Lets the user choose a place, and writes the file there.
pub fn ask_and_write(
    dialog: FileDialog,
    bookmarks: &[Bookmark],
) -> Option<Result<PathBuf, String>> {
    let path = dialog
        .set_title("Export bookmarks")
        .set_file_name("bookmarks.html")
        .add_filter("Bookmarks", &["html"])
        .save_file()?;
    let written = write_file(&path, &write(bookmarks));
    Some(written.map(|()| path).map_err(|error| error.to_string()))
}

fn write_file(path: &Path, text: &str) -> io::Result<()> {
    fs::write(path, text)
}

fn read(text: &str) -> Contents {
    let mut contents = Contents::default();
    let mut rest = text;
    while let Some(start) = rest.find('<') {
        rest = &rest[start + 1..];
        if let Some(after) = rest.strip_prefix("!--") {
            // Real files have no comments between bookmarks, but a title page can.
            rest = after.split_once("-->").map_or("", |(_, rest)| rest);
            continue;
        }
        let end = tag_end(rest);
        let tag = &rest[..end];
        rest = rest.get(end + 1..).unwrap_or("");
        let name = tag.split(|c: char| c.is_whitespace()).next().unwrap_or("");
        if name.eq_ignore_ascii_case("h3") {
            contents.has_folders = true;
        }
        if !name.eq_ignore_ascii_case("a") {
            continue;
        }
        let Some(address) = attribute(tag, "href") else {
            continue;
        };
        // The title is all text up to the end of the link. A broken file may lack that end.
        let close = find_close(rest);
        let title = plain_text(&rest[..close]);
        rest = &rest[close..];
        if let Ok(url) = Url::parse(address.trim())
            && matches!(url.scheme(), "http" | "https" | "file")
        {
            let title = title.split_whitespace().collect::<Vec<_>>().join(" ");
            contents.bookmarks.push((title, url.into()));
        }
    }
    contents
}

/// Finds the end of a tag. An attribute in quotes can contain the same character.
fn tag_end(text: &str) -> usize {
    let mut quote = None;
    for (place, byte) in text.bytes().enumerate() {
        match (quote, byte) {
            (None, b'>') => return place,
            (None, b'"' | b'\'') => quote = Some(byte),
            (Some(open), _) if open == byte => quote = None,
            _ => {}
        }
    }
    text.len()
}

/// Finds where the text of a link ends: at its closing tag, or where the next entry starts.
fn find_close(text: &str) -> usize {
    let starts = |rest: &str, name: &str| {
        rest.get(..name.len())
            .is_some_and(|start| start.eq_ignore_ascii_case(name))
    };
    text.match_indices('<')
        .map(|(place, _)| place)
        .find(|place| {
            let rest = &text[*place..];
            ["</a", "<dt", "<dl", "</dl", "<a "]
                .iter()
                .any(|name| starts(rest, name))
        })
        .unwrap_or(text.len())
}

/// Finds the value of an attribute in the inside of a tag.
fn attribute(tag: &str, wanted: &str) -> Option<String> {
    let mut rest = tag;
    // The name of the tag comes first.
    rest = rest.trim_start_matches(|c: char| !c.is_whitespace());
    loop {
        rest = rest.trim_start_matches(|c: char| c.is_whitespace() || c == '/');
        if rest.is_empty() {
            return None;
        }
        let end = rest
            .find(|c: char| c.is_whitespace() || c == '=')
            .unwrap_or(rest.len());
        let name = &rest[..end];
        rest = rest[end..].trim_start();
        let mut value = "";
        if let Some(after) = rest.strip_prefix('=') {
            let after = after.trim_start();
            let quote = after.chars().next().filter(|c| matches!(c, '"' | '\''));
            (value, rest) = match quote {
                Some(quote) => after[1..].split_once(quote).unwrap_or((&after[1..], "")),
                None => {
                    let end = after.find(char::is_whitespace).unwrap_or(after.len());
                    after.split_at(end)
                }
            };
        }
        if name.eq_ignore_ascii_case(wanted) {
            return Some(decode(value));
        }
        if name.is_empty() && value.is_empty() {
            // A stray character that is part of nothing.
            let mut letters = rest.chars();
            letters.next();
            rest = letters.as_str();
        }
    }
}

/// Leaves out the tags in a text.
fn plain_text(html: &str) -> String {
    let mut text = String::new();
    let mut rest = html;
    while let Some((before, after)) = rest.split_once('<') {
        text += before;
        rest = after.get(tag_end(after) + 1..).unwrap_or("");
    }
    text += rest;
    decode(&text)
}

/// Reads the characters that HTML writes as names or numbers, as far as browsers write them here.
fn decode(text: &str) -> String {
    let mut decoded = String::new();
    let mut rest = text;
    while let Some((before, after)) = rest.split_once('&') {
        decoded += before;
        rest = after;
        // The longest is `&#1114111;`.
        let Some(end) = after.bytes().take(10).position(|byte| byte == b';') else {
            decoded.push('&');
            continue;
        };
        let name = &after[..end];
        let letter = match name {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            "nbsp" => Some(' '),
            _ => name.strip_prefix('#').and_then(|number| {
                let code = match number.strip_prefix(['x', 'X']) {
                    Some(hex) => u32::from_str_radix(hex, 16),
                    None => number.parse(),
                };
                code.ok().and_then(char::from_u32)
            }),
        };
        match letter {
            Some(letter) => {
                decoded.push(letter);
                rest = &after[end + 1..];
            }
            None => decoded.push('&'),
        }
    }
    decoded + rest
}

fn write(bookmarks: &[Bookmark]) -> String {
    let mut text = String::from(
        "<!DOCTYPE NETSCAPE-Bookmark-file-1>
<!-- This is an automatically generated file.
     It will be read and overwritten.
     DO NOT EDIT! -->
<META HTTP-EQUIV=\"Content-Type\" CONTENT=\"text/html; charset=UTF-8\">
<TITLE>Bookmarks</TITLE>
<H1>Bookmarks</H1>
<DL><p>
",
    );
    for bookmark in bookmarks {
        text += &format!(
            "    <DT><A HREF=\"{}\">{}</A>\n",
            encode(&bookmark.url),
            encode(&bookmark.title)
        );
    }
    text + "</DL><p>\n"
}

fn encode(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pairs(contents: &Contents) -> Vec<(&str, &str)> {
        (contents.bookmarks.iter())
            .map(|(title, url)| (title.as_str(), url.as_str()))
            .collect()
    }

    #[test]
    fn a_file_from_chrome_is_read() {
        let file = r#"<!DOCTYPE NETSCAPE-Bookmark-file-1>
<!-- This is an automatically generated file. <DT><A HREF="https://no.example/">No</A> -->
<META HTTP-EQUIV="Content-Type" CONTENT="text/html; charset=UTF-8">
<TITLE>Bookmarks</TITLE>
<H1>Bookmarks</H1>
<DL><p>
    <DT><H3 ADD_DATE="1700000000" PERSONAL_TOOLBAR_FOLDER="true">Bookmarks bar</H3>
    <DL><p>
        <DT><A HREF="https://a.example/?x=1&amp;y=2" ADD_DATE="17" ICON="data:image/png;base64,iVBO>=">Tom &amp; &quot;Jerry&#39;s&quot;</A>
        <DT><H3>News</H3>
        <DL><p>
            <DT><A HREF="http://b.example/ü">Zeitung für
              alle</A>
            <DT><A HREF="javascript:alert(1)">Script</A>
            <DT><A HREF="chrome://settings/">Settings</A>
        </DL><p>
    </DL><p>
    <DT><A HREF="https://c.example"></A>
</DL><p>"#;
        let contents = read(file);
        assert!(contents.has_folders);
        assert_eq!(
            pairs(&contents),
            [
                ("Tom & \"Jerry's\"", "https://a.example/?x=1&y=2"),
                ("Zeitung für alle", "http://b.example/%C3%BC"),
                ("", "https://c.example/"),
            ]
        );
    }

    #[test]
    fn a_file_from_firefox_is_read() {
        let file = r#"<DL><p>
<DT><A HREF="https://a.example/" TAGS="x,y" SHORTCUTURL="a">First</A>
<DD>A description with a &lt;tag&gt;
<HR>
<DT><A HREF="place:sort=8&maxResults=10">Most visited</A>
<dt><a add_date=5 href='https://b.example/&#x263A;'><b>Se</b>cond &euro; & Co</a>
</DL>"#;
        let contents = read(file);
        assert!(!contents.has_folders);
        assert_eq!(
            pairs(&contents),
            [
                ("First", "https://a.example/"),
                ("Second &euro; & Co", "https://b.example/%E2%98%BA"),
            ]
        );
    }

    #[test]
    fn broken_files_do_no_harm() {
        for text in [
            "",
            "<",
            "<a",
            "<a href",
            "<a href=",
            "<a href=\"",
            "<a href='https://a.example/",
            "<!--",
            "<a = = \" ' >",
            "<A HREF>x</A",
            "&&&#;&#x;&#xFFFFFFFF;",
            "\u{fffd}PNG<\u{fffd}ü=ü a>",
        ] {
            let _ = read(text);
            let _ = plain_text(text);
        }
        let unclosed = read("<DT><A HREF=https://a.example/>A<DT><A HREF=https://b.example/>B");
        assert_eq!(
            pairs(&unclosed),
            [("A", "https://a.example/"), ("B", "https://b.example/")]
        );
    }

    #[test]
    fn what_is_written_can_be_read() {
        let bookmark = |title: &str, url: &str| Bookmark {
            id: 0,
            title: title.to_owned(),
            url: url.to_owned(),
        };
        let bookmarks = [
            bookmark(
                "<b>\"Tom\" & 'Jerry'</b> &amp;",
                "https://a.example/it's?a=1&b=2",
            ),
            bookmark("Größe ☺", "file:///tmp/a%20b.html"),
        ];
        let contents = read(&write(&bookmarks));
        assert_eq!(
            pairs(&contents),
            bookmarks
                .each_ref()
                .map(|b| (b.title.as_str(), b.url.as_str()))
        );
        assert!(!contents.has_folders);
    }

    #[test]
    fn a_wrong_file_is_refused() {
        let folder = std::env::temp_dir().join(format!("rustyweb-import-{}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        let path = folder.join("x.html");
        assert!(read_file(&path).is_err());
        fs::write(&path, b"\x89PNG\r\n\x1a\n<<<>>>").unwrap();
        assert!(read_file(&path).unwrap_err().contains("no bookmarks"));
        fs::write(&path, "<A HREF=https://a.example/>\u{e9}</A>").unwrap();
        assert_eq!(read_file(&path).unwrap().bookmarks.len(), 1);
        fs::remove_dir_all(folder).unwrap();
    }
}
