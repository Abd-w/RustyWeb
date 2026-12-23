//! Dates written as text: in the standard's form, and in the many that people and servers use.
//!
//! The standard leaves the others to the engine, and pages rely on what V8 takes. So `free` reads
//! as V8's "legacy date parser" does: numbers, month names and signs mean what their order allows,
//! and unknown words are skipped until there was a number.

use super::{parts_to_ms, time_clip};

const MONTHS: [&str; 12] = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];

/// Names of time zones, with their hours east of UTC.
const ZONES: [(&str, i64); 12] = [
    ("ut", 0),
    ("utc", 0),
    ("z", 0),
    ("gmt", 0),
    ("cdt", -5),
    ("cst", -6),
    ("edt", -4),
    ("est", -5),
    ("mdt", -6),
    ("mst", -7),
    ("pdt", -7),
    ("pst", -8),
];

#[derive(Clone, Copy, PartialEq)]
enum Token<'a> {
    /// The value and how many digits it has.
    Number(i64, usize),
    Word(&'a str),
    Symbol(u8),
    Space,
    End,
}

struct Scanner<'a> {
    text: &'a str,
    at: usize,
}

impl<'a> Scanner<'a> {
    fn new(text: &'a str) -> Self {
        Scanner { text, at: 0 }
    }

    /// The token at the current place and where it ends. What is in parentheses is one symbol.
    fn token(&self) -> (Token<'a>, usize) {
        let bytes = self.text.as_bytes();
        let from = self.at;
        let end_of = |is: fn(&u8) -> bool| from + bytes[from..].iter().take_while(|byte| is(byte)).count();
        let Some(&first) = bytes.get(from) else { return (Token::End, from) };
        match first {
            b'0'..=b'9' => {
                let end = end_of(u8::is_ascii_digit);
                // Anything above the last year there is does as "too much".
                let value = self.text[from..end].parse().unwrap_or(i64::MAX).min(9_999_999);
                (Token::Number(value, end - from), end)
            }
            b'(' => {
                let mut depth = 0;
                let length = bytes[from..].iter().position(|byte| {
                    depth += (*byte == b'(') as i32 - (*byte == b')') as i32;
                    depth == 0
                });
                (Token::Symbol(b'('), length.map_or(bytes.len(), |length| from + length + 1))
            }
            _ if self.space_length(from) > 0 => (Token::Space, from + self.space_length(from)),
            // All signs above the letters count as letters, and so does all outside ASCII.
            b'A'.. => {
                let mut end = from + 1;
                while bytes.get(end).is_some_and(|byte| *byte >= b'A') && self.space_length(end) == 0 {
                    end += 1;
                }
                (Token::Word(&self.text[from..end]), end)
            }
            _ => (Token::Symbol(first), from + 1),
        }
    }

    /// How long the white space character at `at` is; none if there is another character.
    fn space_length(&self, at: usize) -> usize {
        let character = self.text.get(at..).and_then(|rest| rest.chars().next());
        let is_space = |character: &char| character.is_whitespace() || *character == '\u{feff}';
        character.filter(is_space).map_or(0, char::len_utf8)
    }

    fn peek(&self) -> Token<'a> {
        self.token().0
    }

    fn next(&mut self) -> Token<'a> {
        let (token, end) = self.token();
        self.at = end;
        token
    }

    fn skip(&mut self, symbol: u8) -> bool {
        let found = self.peek() == Token::Symbol(symbol);
        if found {
            self.next();
        }
        found
    }

    /// The number here as the digits behind a point, in thousandths.
    fn thousandths(&mut self) -> Option<i64> {
        let from = self.at;
        let Token::Number(..) = self.next() else { return None };
        let digits = self.text[from..self.at].bytes().chain([b'0', b'0']).take(3);
        Some(digits.fold(0, |value, digit| value * 10 + (digit - b'0') as i64))
    }
}

/// The numbers that were read for the day or for the time.
struct Parts<const N: usize> {
    values: [i64; N],
    count: usize,
}

impl<const N: usize> Parts<N> {
    fn add(&mut self, value: i64) -> bool {
        let fits = self.count < N;
        if fits {
            self.values[self.count] = value;
            self.count += 1;
        }
        fits
    }
}

impl Parts<4> {
    /// Whether `value` can be the next one, behind the hours.
    fn takes(&self, value: i64) -> bool {
        match self.count {
            1 | 2 => value < 60,
            3 => value < 1000,
            _ => false,
        }
    }
}

/// The time value of `text`, or NaN.
pub(super) fn parse(text: &str) -> f64 {
    standard(text).or_else(|| free(text)).map_or(f64::NAN, time_clip)
}

/// `YYYY[-MM[-DD]][THH:mm[:ss[.sss]][Z|±HH:mm]]`, also with a year of a sign and six digits, and
/// with a zone without its colon.
fn standard(text: &str) -> Option<f64> {
    /// The number in the first `count` characters, which must all be digits, and what follows.
    fn digits(text: &str, count: usize) -> Option<(i64, &str)> {
        let (number, rest) = text.split_at_checked(count)?;
        number.bytes().all(|byte| byte.is_ascii_digit()).then(|| (number.parse().unwrap_or(0), rest))
    }
    /// The same behind `sign`, or nothing where that is not next.
    fn part<'a>(rest: &mut &'a str, sign: char) -> Option<Option<i64>> {
        let Some(behind) = rest.strip_prefix(sign) else { return Some(None) };
        let (number, behind) = digits(behind, 2)?;
        *rest = behind;
        Some(Some(number))
    }

    let (year, mut rest) = match text.as_bytes().first()? {
        b'+' => digits(&text[1..], 6)?,
        b'-' => match digits(&text[1..], 6)? {
            (0, _) => return None,
            (year, rest) => (-year, rest),
        },
        _ => digits(text, 4)?,
    };
    let month = part(&mut rest, '-')?;
    let day = if month.is_some() { part(&mut rest, '-')? } else { None };
    let (month, day) = (month.unwrap_or(1), day.unwrap_or(1));
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    // A day alone is in UTC.
    if rest.is_empty() {
        return Some(parts_to_ms(year, month - 1, day, 0, 0, 0, 0));
    }

    let (hour, behind) = digits(rest.strip_prefix(['T', 't'])?, 2)?;
    rest = behind;
    let minute = part(&mut rest, ':')??;
    let second = part(&mut rest, ':')?;
    let mut thousandth = 0;
    if let (Some(_), Some(fraction)) = (second, rest.strip_prefix('.')) {
        let mut scanner = Scanner::new(fraction);
        thousandth = scanner.thousandths()?;
        rest = &fraction[scanner.at..];
    }
    let second = second.unwrap_or(0);
    let is_time = hour < 24 && minute < 60 && second < 60;
    if !is_time && (hour, minute, second, thousandth) != (24, 0, 0, 0) {
        return None;
    }
    let time = parts_to_ms(year, month - 1, day, hour, minute, second, thousandth);
    let east = match rest {
        "" => return Some(crate::local_tz::local_to_utc(time)),
        "Z" | "z" => 0,
        _ => {
            let sign = if rest.starts_with('-') { -1 } else { 1 };
            let (hours, behind) = digits(rest.strip_prefix(['+', '-'])?, 2)?;
            let (minutes, behind) = digits(behind.strip_prefix(':').unwrap_or(behind), 2)?;
            if hours > 23 || minutes > 59 || !behind.is_empty() {
                return None;
            }
            sign * (hours * 60 + minutes)
        }
    };
    Some(time - (east * 60_000) as f64)
}

fn free(text: &str) -> Option<f64> {
    let mut scanner = Scanner::new(text);
    let mut day = Parts { values: [0; 3], count: 0 };
    let mut time = Parts { values: [0; 4], count: 0 };
    let (mut month, mut half) = (None, None);
    // Minutes east of UTC: the sign, hours and minutes.
    let (mut sign, mut zone_hours, mut zone_minutes) = (1, None, None);
    let mut had_number = false;
    loop {
        match scanner.next() {
            Token::End => break,
            Token::Number(number, _) => {
                had_number = true;
                if scanner.skip(b':') {
                    if scanner.skip(b':') {
                        if time.count != 0 {
                            return None;
                        }
                        time.add(number);
                        time.add(0);
                    } else {
                        if !time.add(number) {
                            return None;
                        }
                        scanner.skip(b'.');
                    }
                } else if scanner.peek() == Token::Symbol(b'.') && time.takes(number) {
                    scanner.next();
                    time.add(number);
                    time.add(scanner.thousandths()?);
                    while time.add(0) {}
                } else if zone_hours.is_some() && zone_minutes.is_none() && number < 60 {
                    zone_minutes = Some(number);
                } else if time.takes(number) {
                    time.add(number);
                    while time.add(0) {}
                    match scanner.peek() {
                        Token::End | Token::Space | Token::Symbol(b'+' | b'-') => {}
                        Token::Word(word) if word.eq_ignore_ascii_case("z") => {}
                        _ => return None,
                    }
                } else {
                    if !day.add(number) {
                        return None;
                    }
                    scanner.skip(b'-');
                }
            }
            Token::Word(word) => {
                let word = word.to_ascii_lowercase();
                let named = word.get(..3).and_then(|start| MONTHS.iter().position(|month| *month == start));
                let zone = ZONES.iter().find(|(name, _)| *name == word);
                match (word.as_str(), named, zone) {
                    ("am", ..) if time.count != 0 => half = Some(0),
                    ("pm", ..) if time.count != 0 => half = Some(12),
                    (_, Some(index), _) => {
                        month = Some(index as i64);
                        scanner.skip(b'-');
                    }
                    (_, _, Some((_, hours))) if had_number => {
                        sign = if *hours < 0 { -1 } else { 1 };
                        zone_hours = Some(hours.abs());
                        zone_minutes = Some(0);
                    }
                    // A word that means nothing is fine only before the first number, and apart from it.
                    _ if had_number || matches!(scanner.peek(), Token::Number(..)) => return None,
                    _ => {}
                }
            }
            Token::Symbol(symbol @ (b'+' | b'-')) if time.count != 0 || zone_hours == Some(0) && zone_minutes == Some(0) => {
                sign = if symbol == b'-' { -1 } else { 1 };
                let (number, length) = match scanner.peek() {
                    Token::Number(number, length) => {
                        scanner.next();
                        (number, length)
                    }
                    _ => (0, 0),
                };
                had_number = true;
                if scanner.peek() == Token::Symbol(b':') {
                    zone_hours = Some(number);
                    zone_minutes = None;
                } else {
                    (zone_hours, zone_minutes) = match length {
                        1 | 2 => (Some(number), Some(0)),
                        3 | 4 => (Some(number / 100), Some(number % 100)),
                        _ => return None,
                    };
                }
            }
            Token::Symbol(b'+' | b'-' | b')') if had_number => return None,
            Token::Symbol(_) | Token::Space => {}
        }
    }

    if day.count == 0 {
        return None;
    }
    while day.add(1) {}
    let is_day = |number: i64| (1..=31).contains(&number);
    let [first, second, third] = day.values;
    let (mut year, month, day) = match month {
        // Year, month, day, or else month, day, year.
        None if !is_day(first) => (first, second - 1, third),
        None => (third, first - 1, second),
        Some(month) if !is_day(first) => (first, month, second),
        Some(month) => (second, month, first),
    };
    year += match year {
        0..=49 => 2000,
        50..=99 => 1900,
        _ => 0,
    };
    if !(0..12).contains(&month) || !is_day(day) {
        return None;
    }
    let [mut hour, minute, second, thousandth] = time.values;
    if let Some(half) = half {
        if hour > 12 {
            return None;
        }
        hour = hour % 12 + half;
    }
    let is_time = hour < 24 && minute < 60 && second < 60 && thousandth < 1000;
    if !is_time && (hour, minute, second, thousandth) != (24, 0, 0, 0) {
        return None;
    }
    let local = parts_to_ms(year, month, day, hour, minute, second, thousandth);
    Some(match zone_hours {
        Some(hours) => local - (sign * (hours * 60 + zone_minutes.unwrap_or(0)) * 60_000) as f64,
        None => crate::local_tz::local_to_utc(local),
    })
}
