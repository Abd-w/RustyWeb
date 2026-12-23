//! The language data of `Intl`, from Unicode CLDR: reads the two files that
//! `scripts/gen-intl-data.py` generates.
//!
//! `locales.bin` holds one compressed block per language and topic. It starts with the number of
//! blocks and an index sorted by language and topic (3 bytes, 1 byte), each with the block's offset
//! and its size when unpacked. A block unpacks to lines of text: `TAB locale TAB parent` opens a
//! locale, and sorted `key TAB value` lines follow, only for what differs from the parent. The parent
//! is of the same language; without one, the locale builds on "und". An empty value removes the
//! parent's. Inside a value, [`LIST`] and [`PAIR`] separate the items.
//!
//! Nothing is unpacked before a script formats something, and then only the blocks it needs, once for
//! the process. `supplement.txt` is plain text in named sections, for what is not per language.

use std::collections::HashMap;
use std::sync::OnceLock;

/// Between the items of a list.
pub const LIST: char = '\x1f';
/// Between the name and the text of a named item.
pub const PAIR: char = '\x1e';

static LOCALES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/locales.bin"));
static SUPPLEMENT: &str = include_str!("cldr/supplement.txt");

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Topic {
    /// The Gregorian calendar, the patterns that other calendars share, and the names of date fields.
    Dates = b'g',
    OtherCalendars = b'c',
    /// Number symbols and patterns, and list patterns.
    Numbers = b'n',
    Currencies = b'm',
    Units = b'u',
    TimeZones = b'z',
    /// The names of languages, scripts, regions and calendars.
    Names = b'l',
}

/// An unpacked block.
struct Block {
    text: String,
    /// Each locale's name and parent, and where its lines are.
    locales: Vec<(String, String, std::ops::Range<usize>)>,
}

impl Block {
    fn new(text: String) -> Block {
        let mut locales: Vec<(String, String, std::ops::Range<usize>)> = Vec::new();
        let mut at = 0;
        for line in text.split_inclusive('\n') {
            let end = at + line.len();
            if let Some(head) = line.strip_prefix('\t') {
                let (name, parent) = head
                    .trim_end()
                    .split_once('\t')
                    .unwrap_or((head.trim_end(), ""));
                locales.push((name.to_string(), parent.to_string(), end..end));
            } else if let Some(last) = locales.last_mut() {
                last.2.end = end;
            }
            at = end;
        }
        locales.sort_by(|a, b| a.0.cmp(&b.0));
        Block { text, locales }
    }

    /// What the locale itself has for a key.
    fn own(&self, lines: &std::ops::Range<usize>, key: &str) -> Option<&str> {
        let text = self.text.get(lines.clone())?;
        let (mut low, mut high) = (0, text.len());
        while low < high {
            let middle = low + (high - low) / 2;
            let start = text.as_bytes()[..middle]
                .iter()
                .rposition(|&b| b == b'\n')
                .map_or(0, |n| n + 1);
            let end = text.as_bytes()[middle..]
                .iter()
                .position(|&b| b == b'\n')
                .map_or(text.len(), |n| middle + n);
            let (found, value) = text[start..end].split_once('\t')?;
            match found.cmp(key) {
                std::cmp::Ordering::Equal => return Some(value),
                std::cmp::Ordering::Less => low = end + 1,
                std::cmp::Ordering::Greater => high = start,
            }
        }
        None
    }
}

fn number(at: usize) -> usize {
    u32::from_le_bytes([
        LOCALES[at],
        LOCALES[at + 1],
        LOCALES[at + 2],
        LOCALES[at + 3],
    ]) as usize
}

fn block(language: &str, topic: Topic) -> Option<&'static Block> {
    static BLOCKS: OnceLock<Vec<OnceLock<Block>>> = OnceLock::new();
    let count = number(0);
    let blocks = BLOCKS.get_or_init(|| (0..count).map(|_| OnceLock::new()).collect());
    let mut key = [0, 0, 0, topic as u8];
    key.get_mut(..language.len().min(3))?
        .copy_from_slice(&language.as_bytes()[..language.len().min(3)]);
    let entry = |n: usize| 4 + 12 * n;
    let (mut low, mut high) = (0, count);
    while low < high {
        let middle = (low + high) / 2;
        let at = entry(middle);
        match LOCALES[at..at + 4].cmp(&key[..]) {
            std::cmp::Ordering::Less => low = middle + 1,
            std::cmp::Ordering::Greater => high = middle,
            std::cmp::Ordering::Equal => {
                return Some(blocks[middle].get_or_init(|| {
                    let data = entry(count) + number(at + 4);
                    let end = if middle + 1 < count {
                        entry(count) + number(entry(middle + 1) + 4)
                    } else {
                        LOCALES.len()
                    };
                    let text = lumen_common::compress::inflate_limited(
                        &LOCALES[data..end],
                        number(at + 8),
                    )
                    .ok()
                    .and_then(|bytes| String::from_utf8(bytes).ok());
                    debug_assert!(text.is_some(), "damaged language data: {language}");
                    Block::new(text.unwrap_or_default())
                }));
            }
        }
    }
    None
}

/// A value of the locale that has the data, or of the locales it builds on; "" when none has it.
fn lookup(data_locale: &str, topic: Topic, key: &str) -> &'static str {
    let language = data_locale.split('-').next().unwrap_or("");
    if let Some(block) = block(language, topic) {
        let mut at = data_locale;
        while let Ok(found) = block.locales.binary_search_by(|l| l.0.as_str().cmp(at)) {
            let (_, parent, lines) = &block.locales[found];
            if let Some(value) = block.own(lines, key) {
                return value;
            }
            at = parent;
        }
    }
    block("und", topic)
        .and_then(|b| b.own(&b.locales.first()?.2, key))
        .unwrap_or("")
}

/// The data of one locale.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Locale {
    /// The supported locale that a tag was matched to.
    pub name: &'static str,
    /// The locale that its data is filed under.
    data: &'static str,
}

impl Locale {
    /// The data for a locale tag (extensions are ignored): that of the closest locale we have.
    pub fn new(tag: &str) -> Locale {
        Locale::best(tag).unwrap_or(Locale {
            name: "en",
            data: "en",
        })
    }

    /// The best available locale for a tag: the tag itself, or without its last parts.
    pub fn best(tag: &str) -> Option<Locale> {
        let mut tag = tag;
        for (at, _) in tag.match_indices('-') {
            // An extension or a private part starts with a single letter or digit.
            if tag.as_bytes().get(at + 2).is_none_or(|&b| b == b'-') {
                tag = &tag[..at];
                break;
            }
        }
        loop {
            if let Some(found) = Locale::exact(tag) {
                return Some(found);
            }
            tag = &tag[..tag.rfind('-')?];
        }
    }

    fn exact(tag: &str) -> Option<Locale> {
        let names = section("locales");
        let (mut low, mut high) = (0, names.len());
        while low < high {
            let middle = low + (high - low) / 2;
            let start = names[..middle].rfind('\n').map_or(0, |n| n + 1);
            let end = names[middle..]
                .find('\n')
                .map_or(names.len(), |n| middle + n);
            let line = &names[start..end];
            let (name, data) = line.split_once(' ').unwrap_or((line, line));
            match name.cmp(tag) {
                std::cmp::Ordering::Equal => {
                    return super::data::locale_selected(name.split('-').next().unwrap_or(""))
                        .then_some(Locale { name, data })
                }
                std::cmp::Ordering::Less => low = end + 1,
                std::cmp::Ordering::Greater => high = start,
            }
        }
        None
    }

    pub fn language(self) -> &'static str {
        self.name.split('-').next().unwrap_or("")
    }

    /// The region of the tag, if it has one.
    pub fn own_region(self) -> Option<&'static str> {
        self.name.split('-').skip(1).find(|p| {
            (p.len() == 2 && p.bytes().all(|b| b.is_ascii_uppercase()))
                || (p.len() == 3 && p.bytes().all(|b| b.is_ascii_digit()))
        })
    }

    /// The region of the tag, else the likely one.
    pub fn region(self) -> String {
        match self.own_region() {
            Some(region) => region.to_string(),
            None => {
                let script = self.name.split('-').nth(1).unwrap_or("");
                super::locale::add_likely(self.language(), script, "")
                    .map(|likely| likely.2)
                    .unwrap_or_default()
            }
        }
    }

    /// The numbering system used unless told otherwise.
    pub fn numbering(self) -> &'static str {
        match self.list(Topic::Numbers, "nu").first() {
            Some(&"") | None => "latn",
            Some(system) => system,
        }
    }

    pub fn text(self, topic: Topic, key: &str) -> &'static str {
        lookup(self.data, topic, key)
    }

    /// The currencies that the language itself has a name for.
    pub fn currencies(self) -> Vec<&'static str> {
        block(self.language(), Topic::Currencies)
            .and_then(|block| Some(&block.text[block.locales.first()?.2.clone()]))
            .unwrap_or("")
            .lines()
            .filter_map(|line| line.split_once('\t'))
            .filter(|(key, entry)| {
                let code = key.len() == 3 && key.bytes().all(|b| b.is_ascii_uppercase());
                code && entry
                    .split(LIST)
                    .nth(2)
                    .is_some_and(|name| !name.is_empty())
            })
            .map(|(key, _)| key)
            .collect()
    }

    pub fn list(self, topic: Topic, key: &str) -> Vec<&'static str> {
        self.text(topic, key).split(LIST).collect()
    }

    /// An entry of a calendar. One calendar's entry may say that it is the same as another's.
    pub fn calendar(self, calendar: &str, key: &str) -> &'static str {
        let mut calendar = match calendar {
            "iso8601" => "gregory",
            c if c.starts_with("islamic") => "islamic",
            c => c,
        };
        loop {
            let topic = match calendar {
                "gregory" | "generic" => Topic::Dates,
                _ => Topic::OtherCalendars,
            };
            let text = self.text(topic, &format!("{calendar}/{key}"));
            match text.strip_prefix('@') {
                Some(other) => calendar = other,
                None => return text,
            }
        }
    }
}

/// The items of a list of named texts.
pub fn pairs(text: &str) -> impl Iterator<Item = (&str, &str)> {
    text.split(LIST).filter_map(|item| item.split_once(PAIR))
}

/// The text for a plural category in a list by category, or else for "other".
pub fn by_plural<'a>(forms: &'a str, category: &str) -> &'a str {
    let form = |wanted| {
        pairs(forms)
            .find(|(name, _)| *name == wanted)
            .map(|(_, text)| text)
    };
    form(category).or_else(|| form("other")).unwrap_or("")
}

/// The lines of a section of the supplement.
pub fn section(name: &str) -> &'static str {
    static SECTIONS: OnceLock<HashMap<&'static str, &'static str>> = OnceLock::new();
    SECTIONS
        .get_or_init(|| {
            SUPPLEMENT
                .split("\n[")
                .skip(1)
                .filter_map(|s| s.split_once("]\n"))
                .collect()
        })
        .get(name)
        .copied()
        .unwrap_or("")
}

/// The line of a section with `name,name...TAB rest` lines that has a name.
pub fn grouped(section_name: &str, name: &str) -> Option<&'static str> {
    section(section_name).lines().find_map(|line| {
        let (names, rest) = line.split_once('\t')?;
        names.split(',').any(|n| n == name).then_some(rest)
    })
}

/// The line of a section with sorted `name TAB rest` lines that has a name.
pub fn line_of(section_name: &str, name: &str) -> Option<&'static str> {
    section(section_name)
        .lines()
        .find_map(|line| line.strip_prefix(name)?.strip_prefix('\t'))
}

/// The preferred hour cycle ('h', 'H', 'K' or 'k') of a language in a region.
pub fn preferred_hour(language: &str, region: &str) -> char {
    grouped("hours", &format!("{language}-{region}"))
        .or_else(|| grouped("hours", region))
        .or_else(|| grouped("hours", "001"))
        .and_then(|line| line.chars().next())
        .unwrap_or('H')
}

/// The number of decimals of a currency.
pub fn currency_digits(code: &str) -> u32 {
    grouped("currencyDigits", code)
        .and_then(|d| d.parse().ok())
        .unwrap_or(2)
}

/// The calendar that a region uses unless told otherwise.
pub fn preferred_calendar(region: &str) -> &'static str {
    grouped("calendars", region).unwrap_or("gregory")
}
