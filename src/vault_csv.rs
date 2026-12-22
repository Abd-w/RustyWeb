//! Reads the lists of logins that other browsers and password managers export, and writes one.

use std::fmt::Write;

use zeroize::Zeroizing;

use crate::autofill;
use crate::vault::{LONGEST_FIELD, Login, Secret};

/// What came out of a file.
#[derive(Debug, PartialEq, Eq)]
pub struct Import {
    pub logins: Vec<Login>,
    /// Rows that hold no login, or that are broken.
    pub skipped: usize,
}

/// The columns that are of use, each with the names it has in Chrome, Edge and Firefox, and in
/// Bitwarden.
const COLUMNS: [&[&str]; 7] = [
    &["url", "login_uri"],
    &["username", "login_username"],
    &["password", "login_password"],
    &["note", "notes"],
    &["name"],
    &["type"],
    &["login_totp"],
];

pub fn read(bytes: &[u8]) -> Result<Import, String> {
    if bytes.starts_with(&[0xff, 0xfe]) || bytes.starts_with(&[0xfe, 0xff]) || bytes.contains(&0) {
        return Err("This is not a CSV file in UTF-8. Save it again in that format.".to_owned());
    }
    let bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
    let text = std::str::from_utf8(bytes)
        .map_err(|_| "This is not a CSV file in UTF-8. Save it again in that format.")?;
    let mut rows = Rows { rest: text };

    let header = rows
        .next()
        .ok_or("The file is empty.")?
        .ok_or("The first line of the file is broken.")?;
    let places = COLUMNS.map(|names| {
        header
            .iter()
            .position(|name| names.contains(&name.trim().to_lowercase().as_str()))
    });
    let [_, _, Some(_), ..] = places else {
        return Err("The file has no column for passwords in its first line.".to_owned());
    };

    let mut import = Import {
        logins: Vec::new(),
        skipped: 0,
    };
    for row in rows {
        match row.filter(|row| row.len() == header.len()) {
            Some(row) => {
                let fields = places.map(|place| place.map_or("", |place| row[place].as_str()));
                match to_login(fields) {
                    Some(login) => import.logins.push(login),
                    None => import.skipped += 1,
                }
            }
            None => import.skipped += 1,
        }
    }
    Ok(import)
}

fn to_login([url, username, password, notes, name, kind, totp]: [&str; 7]) -> Option<Login> {
    if password.is_empty() || !matches!(kind, "" | "login") {
        return None;
    }
    // Bitwarden puts all addresses of a login into one field.
    let mut addresses = url.split(',').map(str::trim).filter(|url| !url.is_empty());
    let site = match addresses.next() {
        Some(first) if autofill::site_of(first).is_some() => autofill::tidy_site(first),
        // A comma can also be part of an address that is none of the web.
        Some(_) => url.trim().to_owned(),
        None => name.trim().to_owned(),
    };
    let mut notes = Zeroizing::new(notes.to_owned());
    let mut note = |line: &str, value: &str| {
        if !notes.is_empty() {
            notes.push('\n');
        }
        notes.push_str(line);
        notes.push_str(value);
    };
    if autofill::site_of(&site).is_some() {
        for other in addresses.map(autofill::tidy_site) {
            if other != site {
                note("Also for ", &other);
            }
        }
    }
    if !totp.is_empty() {
        note("Key for one-time codes: ", totp);
    }
    // The vault would refuse all of them because of this one.
    let fields = [site.as_str(), username, password, notes.as_str()];
    if fields.iter().any(|field| field.len() > LONGEST_FIELD) {
        return None;
    }
    Some(Login {
        site: site.into(),
        username: username.into(),
        password: password.into(),
        notes: Secret::from(std::mem::take(&mut *notes)),
    })
}

/// Splits a file into rows. A broken one is `None`, and the next begins on the next line.
struct Rows<'a> {
    rest: &'a str,
}

impl Iterator for Rows<'_> {
    type Item = Option<Vec<Zeroizing<String>>>;

    fn next(&mut self) -> Option<Self::Item> {
        // Empty lines are not rows.
        self.rest = self.rest.trim_start_matches(['\r', '\n']);
        if self.rest.is_empty() {
            return None;
        }
        let line_end = self.rest.find('\n').map_or(self.rest.len(), |end| end + 1);
        let next_line = &self.rest[line_end..];
        let mut row = Vec::new();
        loop {
            let Some((field, rest)) = field(self.rest) else {
                self.rest = next_line;
                return Some(None);
            };
            row.push(field);
            if let Some(rest) = rest.strip_prefix(',') {
                self.rest = rest;
                continue;
            }
            self.rest = rest;
            return Some(Some(row));
        }
    }
}

/// Takes one field off the front. What follows is a comma, the end of the line, or nothing.
fn field(text: &str) -> Option<(Zeroizing<String>, &str)> {
    let is_end = |rest: &str| {
        rest.is_empty() || rest.starts_with([',', '\n']) || rest.starts_with("\r\n") || rest == "\r"
    };
    let Some(mut rest) = text.strip_prefix('"') else {
        let end = text.find([',', '\n']).unwrap_or(text.len());
        let field = &text[..end];
        let end = end - usize::from(field.ends_with('\r') && !text[end..].starts_with(','));
        return Some((Zeroizing::new(text[..end].to_owned()), &text[end..]));
    };
    // The length is not known yet, and a string that grows leaves copies behind. No field is longer
    // than the text up to the last quote, but most are far shorter.
    let end = closing_quote(rest)?;
    let mut field = Zeroizing::new(String::with_capacity(end));
    while let Some(quote) = rest.find('"') {
        field.push_str(&rest[..quote]);
        rest = &rest[quote + 1..];
        match rest.strip_prefix('"') {
            Some(after) => {
                field.push('"');
                rest = after;
            }
            None => return is_end(rest).then_some((field, rest)),
        }
    }
    None
}

/// Finds the quote that ends a field: the first one that is not doubled.
fn closing_quote(text: &str) -> Option<usize> {
    let mut from = 0;
    loop {
        let quote = from + text[from..].find('"')?;
        if !text[quote + 1..].starts_with('"') {
            return Some(quote);
        }
        from = quote + 2;
    }
}

/// Writes the columns that Chrome does, which all others can read.
pub fn write<'a>(logins: impl Iterator<Item = &'a Login>) -> Zeroizing<String> {
    let mut length = 64;
    let logins: Vec<_> = logins.collect();
    for login in &logins {
        for field in [&login.site, &login.username, &login.password, &login.notes] {
            // Quotes are doubled, and the site is there twice.
            length += 4 * field.as_str().len() + 16;
        }
    }
    let mut text = Zeroizing::new(String::with_capacity(length));
    text.push_str("name,url,username,password,note\r\n");
    for login in logins {
        let site = login.site.as_str();
        let fields = [
            crate::vault::host(site),
            site,
            login.username.as_str(),
            login.password.as_str(),
            login.notes.as_str(),
        ];
        for (place, field) in fields.into_iter().enumerate() {
            if place > 0 {
                text.push(',');
            }
            text.push('"');
            for part in field.split_inclusive('"') {
                let _ = text.write_str(part);
                if part.ends_with('"') {
                    text.push('"');
                }
            }
            text.push('"');
        }
        text.push_str("\r\n");
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn login(site: &str, username: &str, password: &str, notes: &str) -> Login {
        Login {
            site: site.into(),
            username: username.into(),
            password: password.into(),
            notes: notes.into(),
        }
    }

    /// Shows what a test got, since secrets do not print.
    fn plain(import: &Import) -> Vec<[&str; 4]> {
        import
            .logins
            .iter()
            .map(|l| {
                [
                    l.site.as_str(),
                    l.username.as_str(),
                    l.password.as_str(),
                    l.notes.as_str(),
                ]
            })
            .collect()
    }

    #[test]
    fn chrome_exports_are_read() {
        let import = read(
            b"\xef\xbb\xbfname,url,username,password,note\r\n\
              example.com,https://www.example.com/login?x=1,ann,\"a,b\"\"c\",\r\n\
              \"two\nlines\",http://localhost:8080/,\"\",p\xc3\xa4ss,\"first\r\nsecond\"\r\n\
              app,android://key@com.example/,bob,x,\n",
        )
        .unwrap();
        assert_eq!(
            plain(&import),
            [
                ["https://www.example.com", "ann", "a,b\"c", ""],
                ["http://localhost:8080", "", "päss", "first\r\nsecond"],
                ["android://key@com.example/", "bob", "x", ""],
            ]
        );
        assert_eq!(import.skipped, 0);
    }

    #[test]
    fn bitwarden_exports_are_read() {
        let import = read(
            b"folder,favorite,type,name,notes,fields,reprompt,login_uri,login_username,login_password,login_totp\n\
              ,,login,Shop,hi,,0,\"https://shop.example/a,https://pay.example/\",ann,secret,ABC\n\
              ,,note,Only a note,text,,0,,,,\n\
              ,1,login,Router,,,0,,admin,pw,\n",
        )
        .unwrap();
        assert_eq!(
            plain(&import),
            [
                [
                    "https://shop.example",
                    "ann",
                    "secret",
                    "hi\nAlso for https://pay.example\nKey for one-time codes: ABC"
                ],
                ["Router", "admin", "pw", ""],
            ]
        );
        assert_eq!(import.skipped, 1);
    }

    #[test]
    fn broken_rows_are_skipped() {
        let import = read(
            b"url,username,password\n\
              https://a.example,too few\n\
              https://b.example,too,many,fields\n\
              \"https://c.example\"x,text after,a quote\n\
              https://d.example,no password,\n\
              \n\
              https://e.example,good,pw\r\n\
              https://f.example,it's a \"quote\",inside\n\
              https://g.example,\"never closed,pw\n\
              https://h.example,last,pw",
        )
        .unwrap();
        assert_eq!(
            plain(&import),
            [
                ["https://e.example", "good", "pw", ""],
                ["https://f.example", "it's a \"quote\"", "inside", ""],
                ["https://h.example", "last", "pw", ""],
            ]
        );
        assert_eq!(import.skipped, 5);
    }

    #[test]
    fn a_login_that_is_too_long_does_not_stop_the_others() {
        let long = "x".repeat(LONGEST_FIELD + 1);
        let text = format!("url,username,password\na.example,ann,{long}\nb.example,bob,pw\n");
        let import = read(text.as_bytes()).unwrap();
        assert_eq!((import.logins.len(), import.skipped), (1, 1));
    }

    #[test]
    fn other_files_are_refused() {
        for bytes in [
            &b""[..],
            b"\n\n",
            b"url,username\na,b\n",
            b"\"never closed",
            b"\xff\xfeu\0r\0l\0",
            b"url,username,password\na,\xff,c\n",
            b"\x89PNG\r\n\x1a\n\0\0",
        ] {
            assert!(read(bytes).is_err(), "{bytes:?}");
        }
    }

    #[test]
    fn exports_can_be_read_again() {
        let logins = [
            login("https://example.com", "a\"b", "x,\"\"y\r\n=1+1", " spaces "),
            login("Router", "", "ß\u{2028}", ""),
        ];
        let text = write(logins.iter());
        let import = read(text.as_bytes()).unwrap();
        assert_eq!(import.logins, logins);
        assert_eq!(import.skipped, 0);
    }
}
