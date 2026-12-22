//! Turns what the user typed in the address bar into a URL to load.

use std::path::Path;

use url::{Host, Position, Url};

const SEARCH_URL: &str = "https://duckduckgo.com/html/";

/// A `data:` address can hold a whole file, and laying out all of it takes gigabytes.
const LONGEST_SHOWN: usize = 4096;

/// Whether [`shown`] leaves out the end of an address.
pub fn is_cut(url: &Url) -> bool {
    url.as_str().len() > LONGEST_SHOWN
}

/// An address as the user sees it. In `https://bank.com@evil.com/`, the first name is a login that
/// means nothing, so it is left out. A host longer than `longest_host` loses its start, since the
/// end says whose it is.
pub fn shown(url: &Url, longest_host: usize) -> String {
    let start = if url.host().is_some() {
        format!("{}://", url.scheme())
    } else {
        String::new()
    };
    let mut text = match url.host_str() {
        Some(host) if host.len() > longest_host => {
            let cut = host.ceil_char_boundary(host.len() - longest_host);
            format!("{start}…{}", &host[cut..])
        }
        Some(host) => format!("{start}{host}"),
        None => start,
    };
    let rest = match url.host() {
        Some(_) => &url[Position::AfterHost..],
        None => url.as_str(),
    };
    text.extend(rest.chars().take(LONGEST_SHOWN));
    text
}

/// Returns `None` only when there is nothing to load.
pub fn to_url(input: &str) -> Option<Url> {
    let input = input.trim();
    if input.is_empty() {
        return None;
    }

    // A file path, such as `C:\pages\index.html`. This comes before URL parsing, which would read
    // the drive letter as a scheme.
    if Path::new(input).is_absolute()
        && let Ok(url) = Url::from_file_path(input)
    {
        return Some(url);
    }

    if has_known_scheme(input)
        && let Ok(url) = Url::parse(input)
    {
        return Some(url);
    }

    if !input.contains(char::is_whitespace)
        && let Some(url) = bare_host(input)
    {
        return Some(url);
    }

    Some(search(input))
}

fn has_known_scheme(input: &str) -> bool {
    let Some((scheme, rest)) = input.split_once(':') else {
        return false;
    };
    match scheme.to_ascii_lowercase().as_str() {
        "http" | "https" | "file" => rest.starts_with("//"),
        "about" | "data" | "blob" => true,
        _ => false,
    }
}

/// Accepts an address without a scheme, such as `example.com/page` or `localhost:8000`.
fn bare_host(input: &str) -> Option<Url> {
    let url = Url::parse(&format!("https://{input}")).ok()?;
    // `user@host` is far more likely to be an email address than a login.
    if !url.username().is_empty() {
        return None;
    }

    // Local servers rarely have a certificate, so they get plain HTTP.
    let is_local = match url.host()? {
        Host::Domain(domain) if domain == "localhost" || domain.ends_with(".localhost") => true,
        Host::Domain(domain) if domain.trim_end_matches('.').contains('.') => false,
        Host::Domain(_) => return None,
        // The URL parser reads a plain number as an IP address, so `42` would become 0.0.0.42.
        Host::Ipv4(ip) if !input.starts_with(&ip.to_string()) => return None,
        Host::Ipv4(_) | Host::Ipv6(_) => true,
    };
    if is_local {
        Url::parse(&format!("http://{input}")).ok()
    } else {
        Some(url)
    }
}

fn search(terms: &str) -> Url {
    Url::parse_with_params(SEARCH_URL, [("q", terms)]).expect("the search URL is valid")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(input: &str, expected: &str) {
        assert_eq!(to_url(input).unwrap().as_str(), expected, "input: {input}");
    }

    #[test]
    fn the_shown_address_names_the_real_host() {
        let show = |url: &str| shown(&Url::parse(url).unwrap(), 12);
        for same in [
            "https://a.com:81/b?c#d",
            "http://[::1]/",
            "file:///tmp/a%20b",
            "about:blank",
            "data:text/html,a@b",
        ] {
            assert_eq!(show(same), same);
        }
        assert_eq!(
            show("https://bank.com:x@evil.com/y@z"),
            "https://evil.com/y@z"
        );
        assert_eq!(
            show("https://www.bank.com.a.evil.com:81/"),
            "https://…m.a.evil.com:81/"
        );
        assert_eq!(
            show(&format!("data:,{}", "a".repeat(10_000))).len(),
            LONGEST_SHOWN
        );
    }

    #[test]
    fn full_urls_are_kept() {
        check("https://servo.org/blog/", "https://servo.org/blog/");
        check("  http://example.com ", "http://example.com/");
        check("about:blank", "about:blank");
    }

    #[test]
    fn bare_domains_get_https() {
        check("example.com", "https://example.com/");
        check("example.com:8443/a?b=c", "https://example.com:8443/a?b=c");
    }

    #[test]
    fn local_servers_get_http() {
        check("localhost:8000/x", "http://localhost:8000/x");
        check("127.0.0.1:3000", "http://127.0.0.1:3000/");
        check("[::1]:3000", "http://[::1]:3000/");
    }

    #[test]
    fn everything_else_is_a_search() {
        check("rust", "https://duckduckgo.com/html/?q=rust");
        check("42", "https://duckduckgo.com/html/?q=42");
        check("what is a.b", "https://duckduckgo.com/html/?q=what+is+a.b");
        check("std::fs", "https://duckduckgo.com/html/?q=std%3A%3Afs");
        check(
            "me@example.com",
            "https://duckduckgo.com/html/?q=me%40example.com",
        );
        check("a & b", "https://duckduckgo.com/html/?q=a+%26+b");
    }

    #[test]
    fn nothing_typed_loads_nothing() {
        assert!(to_url("   ").is_none());
    }

    #[cfg(windows)]
    #[test]
    fn windows_paths_become_file_urls() {
        check(r"C:\pages\a b.html", "file:///C:/pages/a%20b.html");
    }

    #[cfg(unix)]
    #[test]
    fn unix_paths_become_file_urls() {
        check("/tmp/a b.html", "file:///tmp/a%20b.html");
    }
}
