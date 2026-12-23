//! Finds the date pattern of a locale for a set of fields, such as "d. MMM y" for a day, a short month
//! and a year in German. Follows ICU's `DateTimePatternGenerator`, tie-breaking included, because its
//! choice is what other browsers show.
//!
//! A *skeleton* names the fields and their widths in any order ("yMMMd"); a *pattern* also has the
//! order and the text between them. CLDR gives each locale a list of skeletons with their patterns. The
//! closest is taken, and its fields adjusted to the widths asked for. Fields that no single pattern has
//! are appended.

use super::cldr::{self, Locale, Topic};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

const ERA: usize = 0;
const YEAR: usize = 1;
const QUARTER: usize = 2;
const MONTH: usize = 3;
const WEEK: usize = 4;
const WEEK_OF_MONTH: usize = 5;
const WEEKDAY: usize = 6;
const DAY_OF_YEAR: usize = 7;
const WEEKDAY_IN_MONTH: usize = 8;
const DAY: usize = 9;
const DAY_PERIOD: usize = 10;
const HOUR: usize = 11;
const MINUTE: usize = 12;
const SECOND: usize = 13;
const FRACTION: usize = 14;
const ZONE: usize = 15;
const FIELDS: usize = 16;

/// The fields that make up the date; the others are the time.
const DATE_MASK: i32 = (1 << DAY_PERIOD) - 1;
const TIME_MASK: i32 = (1 << FIELDS) - 1 - DATE_MASK;

// How a field shows. Two types that differ less fit each other better.
const NARROW: i32 = -0x101;
const SHORTER: i32 = -0x102;
const SHORT: i32 = -0x103;
const LONG: i32 = -0x104;
const NUMERIC: i32 = 0x100;
const DELTA: i32 = 0x10;

const EXTRA_FIELD: i32 = 0x10000;
const MISSING_FIELD: i32 = 0x1000;

/// Letter, field, type, and the shortest run of the letter that has this type.
#[rustfmt::skip]
const LETTERS: &[(u8, usize, i32, u8)] = &[
    (b'G', ERA, SHORT, 1), (b'G', ERA, LONG, 4), (b'G', ERA, NARROW, 5),
    (b'y', YEAR, NUMERIC, 1), (b'Y', YEAR, NUMERIC + DELTA, 1), (b'u', YEAR, NUMERIC + 2 * DELTA, 1),
    (b'r', YEAR, NUMERIC + 3 * DELTA, 1),
    (b'U', YEAR, SHORT, 1), (b'U', YEAR, LONG, 4), (b'U', YEAR, NARROW, 5),
    (b'Q', QUARTER, NUMERIC, 1), (b'Q', QUARTER, SHORT, 3), (b'Q', QUARTER, LONG, 4), (b'Q', QUARTER, NARROW, 5),
    (b'q', QUARTER, NUMERIC + DELTA, 1), (b'q', QUARTER, SHORT - DELTA, 3), (b'q', QUARTER, LONG - DELTA, 4),
    (b'q', QUARTER, NARROW - DELTA, 5),
    (b'M', MONTH, NUMERIC, 1), (b'M', MONTH, SHORT, 3), (b'M', MONTH, LONG, 4), (b'M', MONTH, NARROW, 5),
    (b'L', MONTH, NUMERIC + DELTA, 1), (b'L', MONTH, SHORT - DELTA, 3), (b'L', MONTH, LONG - DELTA, 4),
    (b'L', MONTH, NARROW - DELTA, 5),
    (b'l', MONTH, NUMERIC + DELTA, 1),
    (b'w', WEEK, NUMERIC, 1),
    (b'W', WEEK_OF_MONTH, NUMERIC, 1),
    (b'E', WEEKDAY, SHORT, 1), (b'E', WEEKDAY, LONG, 4), (b'E', WEEKDAY, NARROW, 5), (b'E', WEEKDAY, SHORTER, 6),
    (b'c', WEEKDAY, NUMERIC + 2 * DELTA, 1), (b'c', WEEKDAY, SHORT - 2 * DELTA, 3),
    (b'c', WEEKDAY, LONG - 2 * DELTA, 4), (b'c', WEEKDAY, NARROW - 2 * DELTA, 5),
    (b'c', WEEKDAY, SHORTER - 2 * DELTA, 6),
    (b'e', WEEKDAY, NUMERIC + DELTA, 1), (b'e', WEEKDAY, SHORT - DELTA, 3), (b'e', WEEKDAY, LONG - DELTA, 4),
    (b'e', WEEKDAY, NARROW - DELTA, 5), (b'e', WEEKDAY, SHORTER - DELTA, 6),
    (b'd', DAY, NUMERIC, 1), (b'g', DAY, NUMERIC + DELTA, 1),
    (b'D', DAY_OF_YEAR, NUMERIC, 1),
    (b'F', WEEKDAY_IN_MONTH, NUMERIC, 1),
    (b'a', DAY_PERIOD, SHORT, 1), (b'a', DAY_PERIOD, LONG, 4), (b'a', DAY_PERIOD, NARROW, 5),
    (b'b', DAY_PERIOD, SHORT - DELTA, 1), (b'b', DAY_PERIOD, LONG - DELTA, 4), (b'b', DAY_PERIOD, NARROW - DELTA, 5),
    (b'B', DAY_PERIOD, SHORT - 3 * DELTA, 1), (b'B', DAY_PERIOD, LONG - 3 * DELTA, 4),
    (b'B', DAY_PERIOD, NARROW - 3 * DELTA, 5),
    (b'H', HOUR, NUMERIC + 10 * DELTA, 1), (b'k', HOUR, NUMERIC + 11 * DELTA, 1),
    (b'h', HOUR, NUMERIC, 1), (b'K', HOUR, NUMERIC + DELTA, 1),
    (b'm', MINUTE, NUMERIC, 1),
    (b's', SECOND, NUMERIC, 1), (b'A', SECOND, NUMERIC + DELTA, 1),
    (b'S', FRACTION, NUMERIC, 1),
    (b'v', ZONE, SHORT - 2 * DELTA, 1), (b'v', ZONE, LONG - 2 * DELTA, 4),
    (b'z', ZONE, SHORT, 1), (b'z', ZONE, LONG, 4),
    (b'Z', ZONE, NARROW - DELTA, 1), (b'Z', ZONE, LONG - DELTA, 4), (b'Z', ZONE, SHORT - DELTA, 5),
    (b'O', ZONE, SHORT - DELTA, 1), (b'O', ZONE, LONG - DELTA, 4),
    (b'V', ZONE, SHORT - DELTA, 1), (b'V', ZONE, LONG - DELTA, 2), (b'V', ZONE, LONG - 1 - DELTA, 3),
    (b'V', ZONE, LONG - 2 - DELTA, 4),
    (b'X', ZONE, NARROW - DELTA, 1), (b'X', ZONE, SHORT - DELTA, 2), (b'X', ZONE, LONG - DELTA, 4),
    (b'x', ZONE, NARROW - DELTA, 1), (b'x', ZONE, SHORT - DELTA, 2), (b'x', ZONE, LONG - DELTA, 4),
];

/// The row of [`LETTERS`] for a run of a letter.
fn letter_row(letter: u8, len: usize) -> Option<&'static (u8, usize, i32, u8)> {
    LETTERS
        .iter()
        .filter(|row| row.0 == letter)
        .take_while(|row| usize::from(row.3) <= len.max(1))
        .last()
}

/// A piece of a pattern.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Token<'a> {
    /// A run of one letter: a field and its width.
    Field(u8, usize),
    /// Text, as written in the pattern (quotes included).
    Text(&'a str),
}

/// The pieces of a pattern or skeleton.
pub fn tokens(pattern: &str) -> impl Iterator<Item = Token<'_>> {
    let mut rest = pattern;
    std::iter::from_fn(move || {
        let first = *rest.as_bytes().first()?;
        let len = if first.is_ascii_alphabetic() {
            rest.bytes().take_while(|&b| b == first).count()
        } else if first == b'\'' {
            quoted_len(rest)
        } else {
            rest.find(|c: char| c.is_ascii_alphabetic() || c == '\'')
                .unwrap_or(rest.len())
        };
        let (token, tail) = rest.split_at(len);
        rest = tail;
        Some(if first.is_ascii_alphabetic() {
            Token::Field(first, len)
        } else {
            Token::Text(token)
        })
    })
}

/// The length of the quoted text at the start, with its quotes. Two quotes in a row stand for one.
fn quoted_len(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut at = 1;
    while at < bytes.len() {
        if bytes[at] == b'\'' {
            if bytes.get(at + 1) != Some(&b'\'') || at == 1 {
                return at + 1;
            }
            at += 1;
        }
        at += 1;
    }
    bytes.len()
}

/// Which fields are asked for or shown, and how.
#[derive(Clone, PartialEq, Debug)]
struct Skeleton {
    types: [i32; FIELDS],
    /// Letter and length of each field.
    letters: [(u8, u8); FIELDS],
    /// The same with each length cut to the shortest that has the same type.
    base: [(u8, u8); FIELDS],
    /// See [`Generator::best`].
    exact_hour: bool,
}

impl Skeleton {
    fn new(text: &str) -> Skeleton {
        let mut s = Skeleton {
            types: [0; FIELDS],
            letters: [(0, 0); FIELDS],
            base: [(0, 0); FIELDS],
            exact_hour: false,
        };
        for token in tokens(text) {
            let Token::Field(letter, len) = token else {
                continue;
            };
            if let Some(row) = letter_row(letter, len) {
                s.set(row, len);
            }
        }
        let has = |s: &Skeleton, field: usize| s.letters[field].1 != 0;
        // Minutes with a fraction but no seconds: show the seconds.
        if has(&s, MINUTE) && has(&s, FRACTION) && !has(&s, SECOND) {
            s.set(&(b's', SECOND, NUMERIC, 1), 1);
        }
        if has(&s, HOUR) {
            if matches!(s.letters[HOUR].0, b'h' | b'K') {
                if !has(&s, DAY_PERIOD) {
                    s.set(&(b'a', DAY_PERIOD, SHORT, 1), 1);
                }
            } else {
                s.types[DAY_PERIOD] = 0;
                s.letters[DAY_PERIOD] = (0, 0);
                s.base[DAY_PERIOD] = (0, 0);
            }
        }
        s
    }

    fn set(&mut self, row: &(u8, usize, i32, u8), len: usize) {
        let &(letter, field, kind, min) = row;
        self.letters[field] = (letter, len.min(127) as u8);
        self.base[field] = (letter, min);
        self.types[field] = if kind > 0 { kind + len as i32 } else { kind };
    }

    fn mask(&self) -> i32 {
        (0..FIELDS)
            .filter(|&f| self.types[f] != 0)
            .fold(0, |mask, f| mask | 1 << f)
    }

    /// How far another skeleton is from what is asked for in the fields of `mask`, and which of those
    /// it lacks and which others it has.
    fn distance(&self, other: &Skeleton, mask: i32) -> (i32, i32, i32) {
        let (mut distance, mut missing, mut extra) = (0, 0, 0);
        for field in 0..FIELDS {
            let mine = if mask & (1 << field) == 0 {
                0
            } else {
                self.types[field]
            };
            let theirs = other.types[field];
            if mine == theirs {
                continue;
            }
            if mine == 0 {
                distance += EXTRA_FIELD;
                extra |= 1 << field;
            } else if theirs == 0 {
                distance += MISSING_FIELD;
                missing |= 1 << field;
            } else {
                distance += (mine - theirs).abs();
            }
        }
        (distance, missing, extra)
    }
}

/// The fields of a pattern as a skeleton: in the order of the fields, without text.
pub fn skeleton_of(pattern: &str) -> String {
    let mut text = String::new();
    let skeleton = Skeleton::new(pattern);
    let added = !tokens(pattern).any(|t| matches!(t, Token::Field(b'a' | b'b' | b'B', _)));
    for (field, &(letter, len)) in skeleton.letters.iter().enumerate() {
        if field == DAY_PERIOD && added {
            continue;
        }
        for _ in 0..len {
            text.push(letter as char);
        }
    }
    text
}

struct Entry {
    skeleton: Skeleton,
    pattern: String,
    /// The skeleton comes with the pattern in CLDR, rather than being that of the pattern's own fields.
    given: bool,
}

/// The patterns of a locale and calendar.
pub struct Generator {
    entries: Vec<Entry>,
    append: Vec<&'static str>,
    field_names: Vec<&'static str>,
    /// How to join a date and a time, for full, long, medium and short.
    joins: Vec<&'static str>,
    /// The letter of the hour that the locale prefers.
    pub hour: char,
    /// Patterns found before, by skeleton, decimal separator and `exact_hour`.
    found: Mutex<HashMap<(String, String, bool), String>>,
}

impl Generator {
    /// The generator of a locale for a calendar. The last few are kept. `hour` is the hour letter that the
    /// user prefers over the locale's, from the "hc" key of a locale tag. Without `standard`, the
    /// patterns of the date and time styles are left out.
    pub fn get(
        locale: Locale,
        calendar: &str,
        hour: Option<char>,
        standard: bool,
    ) -> Arc<Generator> {
        type Key = (Locale, String, Option<char>, bool);
        type Cache = Mutex<HashMap<Key, Arc<Generator>>>;
        static CACHE: OnceLock<Cache> = OnceLock::new();
        let cache = CACHE.get_or_init(Default::default);
        let key = (locale, calendar.to_string(), hour, standard);
        let mut cache = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(found) = cache.get(&key) {
            return found.clone();
        }
        if cache.len() >= 8 {
            cache.clear();
        }
        let mut new = Generator::new(locale, calendar, standard);
        if let Some(hour) = hour {
            new.hour = hour;
        }
        let new = Arc::new(new);
        cache.insert(key, new.clone());
        new
    }

    fn new(locale: Locale, calendar: &str, standard: bool) -> Generator {
        let list = |key: &str| -> Vec<&'static str> {
            locale.calendar(calendar, key).split(cldr::LIST).collect()
        };
        let mut generator = Generator {
            entries: Vec::new(),
            append: list("P"),
            field_names:
                "era year quarter month week weekday day hour minute second zone dayperiod"
                    .split(' ')
                    .map(|f| locale.text(Topic::Dates, &format!("{f}/l")))
                    .collect(),
            joins: list("J"),
            hour: cldr::preferred_hour(locale.language(), &locale.region()),
            found: Mutex::default(),
        };
        for letter in "GyQMwWEDFdaHmsSv".split_inclusive(|_| true) {
            generator.add(letter, None);
        }
        if standard {
            for pattern in list("T").into_iter().chain(list("D")) {
                generator.add(without_numbering(pattern), None);
            }
        }
        for (skeleton, pattern) in cldr::pairs(locale.calendar(calendar, "A")) {
            generator.add(pattern, Some(skeleton));
        }
        // The search goes by the first letter of the skeletons, and for one letter in order of addition.
        generator
            .entries
            .sort_by_key(|e| e.skeleton.base.iter().find(|b| b.1 != 0).map(|b| b.0));
        generator
    }

    fn add(&mut self, pattern: &str, skeleton: Option<&str>) {
        let given = skeleton.is_some();
        let skeleton = Skeleton::new(skeleton.unwrap_or(pattern));
        let known = |e: &&Entry| e.skeleton.base == skeleton.base;
        if !given && self.entries.iter().find(known).is_some_and(|e| !e.given) {
            return;
        }
        if let Some(same) = self
            .entries
            .iter()
            .find(|e| e.skeleton.letters == skeleton.letters)
        {
            if !given || same.given {
                return;
            }
        }
        let duplicate = self
            .entries
            .iter_mut()
            .find(|e| e.skeleton.base == skeleton.base && e.skeleton.types == skeleton.types);
        match duplicate {
            Some(entry) => {
                entry.pattern = pattern.to_string();
                entry.given = given;
            }
            None => self.entries.push(Entry {
                skeleton,
                pattern: pattern.to_string(),
                given,
            }),
        }
    }

    /// The closest entry for the fields of `mask`, and which fields it lacks and has too many.
    fn closest(&self, wanted: &Skeleton, mask: i32) -> Option<(&Entry, i32, i32)> {
        let mut best: Option<(&Entry, i32, i32, i32)> = None;
        for entry in &self.entries {
            let (distance, missing, extra) = wanted.distance(&entry.skeleton, mask);
            if best.is_none_or(|(_, d, m, _)| distance < d || distance == d && m < missing) {
                best = Some((entry, distance, missing, extra));
                if distance == 0 {
                    break;
                }
            }
        }
        let (entry, _, missing, extra) = best?;
        // Several entries can have the same skeleton; the first of them counts.
        let first = self
            .entries
            .iter()
            .find(|e| e.skeleton.letters == entry.skeleton.letters)?;
        Some((first, missing, extra))
    }

    /// The pattern for a skeleton. `decimal` separates the seconds from their fraction. The hour gets the
    /// width of the skeleton with `exact_hour`, otherwise that of the locale's pattern.
    pub fn best(&self, skeleton: &str, decimal: &str, exact_hour: bool) -> String {
        let key = (skeleton.to_string(), decimal.to_string(), exact_hour);
        let mut found = self.found.lock().unwrap_or_else(|e| e.into_inner());
        if found.len() >= 64 {
            found.clear();
        }
        let search = || self.search(skeleton, decimal, exact_hour);
        found.entry(key).or_insert_with(search).clone()
    }

    fn search(&self, skeleton: &str, decimal: &str, exact_hour: bool) -> String {
        let wanted = Skeleton {
            exact_hour,
            ..Skeleton::new(skeleton)
        };
        if let Some((entry, 0, 0)) = self.closest(&wanted, -1) {
            return self.adjust(&entry.pattern, entry, &wanted, None);
        }
        let mask = wanted.mask();
        let date = self.appended(&wanted, mask & DATE_MASK, decimal);
        let time = self.appended(&wanted, mask & TIME_MASK, decimal);
        if date.is_empty() || time.is_empty() {
            return date + &time;
        }
        let style = match wanted.base[MONTH].1 {
            4 if wanted.base[WEEKDAY].1 > 0 => 0,
            4 => 1,
            3 => 2,
            _ => 3,
        };
        fill(self.joins.get(style).unwrap_or(&"{1} {0}"), &[&time, &date])
    }

    /// The pattern for some of the fields, with those appended that the closest pattern lacks.
    fn appended(&self, wanted: &Skeleton, fields: i32, decimal: &str) -> String {
        const SECONDS: i32 = 1 << SECOND | 1 << FRACTION;
        if fields == 0 {
            return String::new();
        }
        let Some((mut entry, mut missing, _)) = self.closest(wanted, fields) else {
            return String::new();
        };
        let mut result = self.adjust(&entry.pattern, entry, wanted, None);
        let mut last = 0;
        while missing != 0 && missing != last {
            if missing & SECONDS == 1 << FRACTION && fields & SECONDS == SECONDS {
                result = self.adjust(&result, entry, wanted, Some(decimal));
                missing &= !(1 << FRACTION);
                continue;
            }
            let before = missing;
            let Some(next) = self.closest(wanted, missing) else {
                break;
            };
            (entry, missing) = (next.0, next.1);
            let addition = self.adjust(&entry.pattern, entry, wanted, None);
            let found = before & !missing;
            let top = if found == 0 {
                0
            } else {
                found.ilog2() as usize
            };
            // The fields that have an entry in the list of ways to append.
            const APPENDED: [usize; 11] = [
                ERA, YEAR, QUARTER, MONTH, WEEK, WEEKDAY, DAY, HOUR, MINUTE, SECOND, ZONE,
            ];
            let at = APPENDED.iter().position(|&f| f == top);
            let format = at
                .and_then(|n| self.append.get(n))
                .filter(|f| !f.is_empty())
                .copied()
                .unwrap_or("{0} \u{251c}{2}: {1}\u{2524}");
            let name = match top {
                DAY_PERIOD => self.field_names.last(),
                FRACTION => Some(&"F14"),
                _ => at.and_then(|n| self.field_names.get(n)),
            };
            let name = name.unwrap_or(&"");
            result = fill(format, &[&result, &addition, &format!("'{name}'")]);
            last = missing;
        }
        result
    }

    /// Gives the fields of a pattern the widths asked for. With `fraction`, only appends the fraction to
    /// the seconds.
    fn adjust(
        &self,
        pattern: &str,
        entry: &Entry,
        wanted: &Skeleton,
        fraction: Option<&str>,
    ) -> String {
        let mut result = String::new();
        for token in tokens(pattern) {
            let (letter, len) = match token {
                Token::Text(text) => {
                    result.push_str(text);
                    continue;
                }
                Token::Field(letter, len) => (letter, len),
            };
            let mut shown = (letter, len);
            if let Some(&(_, field, kind, _)) = letter_row(letter, len) {
                if let (Some(decimal), SECOND) = (fraction, field) {
                    push_run(&mut result, letter, len);
                    result.push_str(decimal);
                    shown = (
                        wanted.letters[FRACTION].0,
                        usize::from(wanted.letters[FRACTION].1),
                    );
                } else if wanted.types[field] != 0 {
                    shown = self.adjusted(field, letter, len, kind, entry, wanted);
                }
            }
            push_run(&mut result, shown.0, shown.1);
        }
        result
    }

    /// The letter and length for one field of a pattern.
    fn adjusted(
        &self,
        field: usize,
        letter: u8,
        len: usize,
        kind: i32,
        entry: &Entry,
        wanted: &Skeleton,
    ) -> (u8, usize) {
        let (asked, asked_len) = wanted.letters[field];
        let mut asked_len = usize::from(asked_len);
        if asked == b'E' && asked_len < 3 {
            asked_len = 3;
        }
        let mut new_len = asked_len;
        if field == MINUTE || field == SECOND || field == HOUR && !wanted.exact_hour {
            new_len = len;
        } else if entry.given && asked != b'c' && asked != b'e' {
            let numeric = kind > 0;
            let asked_numeric = wanted.types[field] > 0;
            if usize::from(entry.skeleton.letters[field].1) == asked_len || numeric != asked_numeric
            {
                new_len = len;
            }
        }
        let keep = match field {
            HOUR | MONTH | WEEKDAY => true,
            YEAR => asked != b'Y',
            _ => false,
        };
        let mut new = if keep { letter } else { asked };
        if new == b'E' && new_len < 3 {
            new = b'e';
        }
        if field == HOUR {
            let preferred = self.hour as u8;
            new = match (asked, preferred) {
                (a, p) if a == p => p,
                (b'h', b'K') => b'K',
                (b'H', b'k') => b'k',
                (b'k', b'H') => b'H',
                (b'K', b'h') => b'h',
                _ => new,
            };
        }
        (new, new_len)
    }
}

fn push_run(text: &mut String, letter: u8, len: usize) {
    text.extend(std::iter::repeat_n(letter as char, len));
}

/// A pattern without the numbering system that it may ask for, "{hebr}" in front.
pub fn without_numbering(pattern: &str) -> &str {
    match pattern.strip_prefix('{').and_then(|p| p.split_once('}')) {
        Some((_, rest)) => rest,
        None => pattern,
    }
}

/// Puts texts in place of "{0}", "{1}" and so on. In the format, '' stands for one quote, and other
/// quotes are around text that is taken as it is.
pub fn fill(format: &str, values: &[&str]) -> String {
    let mut result = String::new();
    let mut chars = format.char_indices().peekable();
    let mut quoted = false;
    while let Some((at, c)) = chars.next() {
        match c {
            '\'' => {
                if chars.next_if(|n| n.1 == '\'').is_some() {
                    result.push('\'');
                } else if quoted || matches!(chars.peek(), Some((_, '{' | '}'))) {
                    quoted = !quoted;
                } else {
                    result.push('\'');
                }
            }
            '{' if !quoted => {
                let digit = format.as_bytes().get(at + 1).copied().unwrap_or(b'0');
                let value = values.get(usize::from(digit.wrapping_sub(b'0')));
                result.push_str(value.copied().unwrap_or(""));
                chars.nth(1);
            }
            c => result.push(c),
        }
    }
    result
}
