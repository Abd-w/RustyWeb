//! Writes ranges of dates: "3 – 5 May", "10:00–11:30". Follows ICU's `DateIntervalFormat`.
//!
//! CLDR has patterns for a range by its fields and by the largest field that differs. The two dates
//! share what comes before and after: in "d–d MMMM" the first repeated letter starts the second date.
//! Where there is no such pattern, both dates are written in full, or the day once with a range of times.

use super::cldr;
use super::dateformat::{Context, Moment, Part, COMPARED};
use super::patterns::{fill, tokens, Generator, Token};

const DATE: usize = 3;
const AM_PM: usize = 4;
const HOUR: usize = 5;
const MINUTE: usize = 6;

/// How to write a range when a certain field is the largest that differs.
#[derive(Clone, Default)]
struct Split {
    first: String,
    /// Without a first part, the pattern to write both dates in full with.
    second: String,
    later_first: bool,
}

/// Which of the two dates a part belongs to.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Source {
    Shared,
    Start,
    End,
}

pub struct IntervalFormat<'a> {
    context: &'a Context,
    patterns: &'a Generator,
    decimal: &'a str,
    skeleton: String,
    /// The pattern of one date.
    pattern: String,
    splits: [Split; COMPARED.len()],
    fallback: &'static str,
    later_first: bool,
    /// How to join a date with a time, and the patterns for those.
    join: Option<&'static str>,
    date: Option<String>,
    time: Option<String>,
}

/// How the skeleton found fits the one asked for.
#[derive(Clone, Copy, PartialEq)]
enum Fit {
    Same,
    OtherWidths,
    /// The same but for letters that the data has no entries for.
    OtherLetters,
    OtherFields,
}

impl<'a> IntervalFormat<'a> {
    pub fn new(
        context: &'a Context,
        patterns: &'a Generator,
        decimal: &'a str,
        skeleton: &str,
    ) -> IntervalFormat<'a> {
        let fallback = cldr::pairs(context.locale.calendar(&context.calendar, "I"))
            .find(|p| p.0.is_empty())
            .map_or("{0} – {1}", |p| p.1);
        let mut format = IntervalFormat {
            context,
            patterns,
            decimal,
            skeleton: skeleton.to_string(),
            pattern: patterns.best(skeleton, decimal, false),
            splits: Default::default(),
            fallback,
            later_first: fallback.find("{0}") > fallback.find("{1}"),
            join: None,
            date: None,
            time: None,
        };
        format.find_patterns();
        format
    }

    fn best(&self, skeleton: &str) -> String {
        self.patterns.best(skeleton, self.decimal, false)
    }

    /// The pattern of a skeleton for a range with a largest differing field.
    fn known(&self, skeleton: &str, field: usize) -> &'static str {
        let letters: &[u8] = match COMPARED[field] {
            b'a' => b"aB",
            b'h' => b"Hh",
            _ => &COMPARED[field..=field],
        };
        cldr::pairs(self.context.locale.calendar(&self.context.calendar, "I"))
            .find(|(key, _)| {
                key.split_once('/').is_some_and(|(s, letter)| {
                    s == skeleton && letters.contains(&letter.as_bytes()[0])
                })
            })
            .map_or("", |p| p.1)
    }

    fn find_patterns(&mut self) {
        let converted = self.with_hour_of_locale();
        let parts = Skeletons::new(&converted);
        if !parts.date.is_empty() && !parts.time.is_empty() {
            let joins = self.context.locale.calendar("gregory", "J");
            self.join = joins.split(cldr::LIST).nth(4);
        }
        let found = self.find_separate(&parts.normal_date, &parts.normal_time);
        if parts.time.is_empty() {
            return;
        }
        if parts.date.is_empty() {
            // On different days, both times need their date.
            let pattern = self.best(&format!("yMd{}", parts.time));
            for field in 1..=DATE {
                self.set_full(field, pattern.clone());
            }
            let pattern = self.best(&format!("GyMd{}", parts.time));
            self.set_full(0, pattern);
            return;
        }
        if !found {
            return;
        }
        // With a date and a time: on different days, both in full.
        let mut skeleton = self.skeleton.clone();
        for field in (0..=DATE).rev() {
            let letter = COMPARED[field] as char;
            if !parts.date.contains(letter) {
                skeleton.insert(0, letter);
                self.set_full(field, self.best(&skeleton));
            }
        }
        // On the same day, the date and then the range of times.
        let Some(join) = self.join else { return };
        let date = self.best(&parts.date);
        for field in [AM_PM, HOUR, MINUTE] {
            let split = &self.splits[field];
            if !split.first.is_empty() {
                let range = format!("{}{}", split.first, split.second);
                let later_first = split.later_first;
                self.set_split(field, &fill(join, &[&range, &date]), later_first);
            }
        }
    }

    fn set_full(&mut self, field: usize, pattern: String) {
        self.splits[field] = Split {
            first: std::mem::take(&mut self.splits[field].first),
            second: pattern,
            later_first: self.later_first,
        };
    }

    fn set_split(&mut self, field: usize, pattern: &str, later_first: bool) {
        let (pattern, later_first) = if let Some(rest) = pattern.strip_prefix("latestFirst:") {
            (rest, true)
        } else if let Some(rest) = pattern.strip_prefix("earliestFirst:") {
            (rest, false)
        } else {
            (pattern, later_first)
        };
        let (first, second) = pattern.split_at(second_date_at(pattern));
        self.splits[field] = Split {
            first: first.to_string(),
            second: second.to_string(),
            later_first,
        };
    }

    /// The skeleton with the hour letter that the locale's pattern for that hour has.
    fn with_hour_of_locale(&self) -> String {
        let hours: Vec<Token> = tokens(&self.skeleton)
            .filter(|t| matches!(t, Token::Field(b'h' | b'H' | b'k' | b'K', _)))
            .collect();
        let Some(Token::Field(hour, hour_len)) = hours.first().copied() else {
            return self.skeleton.clone();
        };
        let period = tokens(&self.skeleton).find_map(|t| match t {
            Token::Field(letter @ (b'a' | b'b' | b'B'), len) => Some((letter, len)),
            _ => None,
        });
        let pattern = self.best(&(hour as char).to_string());
        let has = |letters: &[u8]| {
            tokens(&pattern).find_map(|t| match t {
                Token::Field(l, _) if letters.contains(&l) => Some(l),
                _ => None,
            })
        };
        let new_hour = has(b"hKk").unwrap_or(b'H');
        let new_period = has(b"bB").or(period.map(|p| p.0)).unwrap_or(b'a');
        let mut result = String::new();
        let mut done = false;
        for token in tokens(&self.skeleton) {
            match token {
                Token::Field(b'h' | b'H' | b'k' | b'K', _) => {
                    if !done {
                        result.push(new_hour as char);
                        if matches!(new_hour, b'h' | b'K') {
                            let len = match period.map_or(0, |p| p.1).max(hour_len) {
                                5.. => 5,
                                3.. => 3,
                                _ => 1,
                            };
                            result.extend(std::iter::repeat_n(new_period as char, len));
                        }
                        done = true;
                    }
                }
                Token::Field(b'a' | b'b' | b'B', _) => {}
                Token::Field(letter, len) => {
                    result.extend(std::iter::repeat_n(letter as char, len));
                }
                Token::Text(text) => result.push_str(text),
            }
        }
        result
    }

    /// Finds the patterns for only a date or only a time. False if CLDR has none with those fields.
    fn find_separate(&mut self, date: &str, time: &str) -> bool {
        let skeleton = if time.is_empty() { date } else { time };
        let Some((best, fit)) = self.closest(skeleton) else {
            return false;
        };
        if !date.is_empty() {
            self.date = Some(self.best(date));
        }
        if !time.is_empty() {
            self.time = Some(self.best(time));
        }
        if fit == Fit::OtherFields {
            return false;
        }
        if !time.is_empty() {
            for field in [MINUTE, HOUR, AM_PM] {
                self.find_split(field, skeleton, best, fit);
            }
            return true;
        }
        let (mut skeleton, mut best, mut fit) = (skeleton.to_string(), best.to_string(), fit);
        for field in (0..=DATE).rev() {
            let extended = self.find_split(field, &skeleton, &best, fit);
            if let Some((longer, longer_best, new_fit, found)) = extended {
                fit = new_fit;
                if found && field == DATE - 1 {
                    (skeleton, best) = (longer, longer_best);
                }
            }
        }
        true
    }

    /// Finds the pattern for one largest differing field. If only a skeleton with that field added has
    /// one, returns the two longer skeletons and how they fit.
    fn find_split(
        &mut self,
        field: usize,
        skeleton: &str,
        best: &str,
        fit: Fit,
    ) -> Option<(String, String, Fit, bool)> {
        let mut pattern = self.known(best, field);
        let mut extended = None;
        let mut fit = fit;
        let mut used = best.to_string();
        if pattern.is_empty() {
            if shows_less(best, field) {
                return None;
            }
            if field == AM_PM {
                let pattern = self.known(best, HOUR);
                if !pattern.is_empty() {
                    let pattern = widened(skeleton, best, pattern, fit);
                    self.set_split(field, &pattern, self.later_first);
                }
                return None;
            }
            if field < AM_PM {
                let letter = COMPARED[field] as char;
                let longer = format!("{letter}{skeleton}");
                let longer_best = format!("{letter}{best}");
                pattern = self.known(&longer_best, field);
                if pattern.is_empty() && fit == Fit::Same {
                    if let Some((other, new_fit)) = self.closest(&longer_best) {
                        fit = new_fit;
                        if new_fit != Fit::OtherFields {
                            pattern = self.known(other, field);
                            used = other.to_string();
                        }
                    }
                }
                extended = Some((longer, longer_best));
            }
        }
        let found = !pattern.is_empty();
        if found {
            let pattern = if fit == Fit::Same {
                pattern.to_string()
            } else {
                widened(skeleton, &used, pattern, fit)
            };
            self.set_split(field, &pattern, self.later_first);
        }
        extended.map(|(longer, longer_best)| (longer, longer_best, fit, found))
    }

    /// The closest skeleton that CLDR has range patterns for.
    fn closest(&self, skeleton: &str) -> Option<(&'static str, Fit)> {
        let replaced = skeleton.contains(['z', 'k', 'K', 'a', 'b']);
        let wanted: String = skeleton
            .chars()
            .filter_map(|c| match c {
                'z' => Some('v'),
                'k' => Some('H'),
                'K' => Some('h'),
                'a' | 'b' => None,
                c => Some(c),
            })
            .collect();
        let wanted = widths(&wanted);
        let mut best: Option<(&'static str, i32, Fit)> = None;
        let mut last = "";
        for (key, _) in cldr::pairs(self.context.locale.calendar(&self.context.calendar, "I")) {
            let Some((key, _)) = key.split_once('/') else {
                continue;
            };
            if key == last {
                continue;
            }
            last = key;
            let mut distance = 0;
            let mut fit = Fit::OtherWidths;
            for (n, (&mine, &theirs)) in wanted.iter().zip(&widths(key)).enumerate() {
                if mine == theirs {
                    continue;
                }
                if mine == 0 || theirs == 0 {
                    fit = Fit::OtherFields;
                    distance += 0x1000;
                } else if n == usize::from(b'M' - b'A') && (mine > 2) != (theirs > 2) {
                    distance += 0x100;
                } else {
                    distance += (mine - theirs).abs();
                }
            }
            if best.is_none_or(|b| distance < b.1) {
                best = Some((key, distance, fit));
            }
            if distance == 0 {
                best = Some((key, 0, Fit::Same));
                break;
            }
        }
        let (key, _, fit) = best?;
        let fit = if replaced && fit != Fit::OtherFields {
            Fit::OtherLetters
        } else {
            fit
        };
        Some((key, fit))
    }

    /// Writes a range. `None` if the two look the same, so that it is one date.
    pub fn format(&self, start: &Moment, end: &Moment) -> Option<Vec<(Part, Source)>> {
        let field = start.difference(end)?;
        let split = &self.splits[field];
        let mut parts: Vec<Part> = Vec::new();
        let later_first = if split.first.is_empty() {
            let pattern = if split.second.is_empty() {
                if shows_less(&self.pattern, field) {
                    return None;
                }
                &self.pattern
            } else {
                &split.second
            };
            match (&self.date, &self.time, self.join) {
                (Some(date), Some(time), Some(join)) if field > DATE => {
                    let date = self.context.format(date, start);
                    let time = self.both(time, start, end);
                    join_parts(&mut parts, join, &[time, date]);
                }
                _ => parts = self.both(pattern, start, end),
            }
            self.later_first
        } else {
            let (first, second) = if split.later_first {
                (end, start)
            } else {
                (start, end)
            };
            parts = self.context.format(&split.first, first);
            append(&mut parts, self.context.format(&split.second, second));
            split.later_first
        };
        with_sources(parts, later_first)
    }

    /// Both dates in full.
    fn both(&self, pattern: &str, start: &Moment, end: &Moment) -> Vec<Part> {
        let mut parts = Vec::new();
        let dates = [
            self.context.format(pattern, start),
            self.context.format(pattern, end),
        ];
        join_parts(&mut parts, self.fallback, &dates);
        parts
    }
}

/// Appends parts, making one part of text that meets text.
fn append(parts: &mut Vec<Part>, more: Vec<Part>) {
    for (kind, text) in more {
        match parts.last_mut() {
            Some(("literal", last)) if kind == "literal" => last.push_str(&text),
            _ => parts.push((kind, text)),
        }
    }
}

/// Puts parts in place of "{0}" and "{1}".
fn join_parts(parts: &mut Vec<Part>, format: &str, values: &[Vec<Part>]) {
    let format = fill(format, &["\u{0}0", "\u{0}1"]);
    let mut pieces = format.split('\u{0}');
    if let Some(text) = pieces.next().filter(|t| !t.is_empty()) {
        append(parts, vec![("literal", text.to_string())]);
    }
    for piece in pieces {
        let index = usize::from(piece.as_bytes()[0] - b'0');
        append(parts, values[index].clone());
        if piece.len() > 1 {
            append(parts, vec![("literal", piece[1..].to_string())]);
        }
    }
}

/// Finds which parts belong to which date: a date's stretch goes from its first to its last field that
/// both dates have. Without such fields it isn't a range.
fn with_sources(parts: Vec<Part>, later_first: bool) -> Option<Vec<(Part, Source)>> {
    let mut stretches = [(usize::MAX, 0), (usize::MAX, 0)];
    for (i, (kind, _)) in parts.iter().enumerate() {
        if *kind == "literal" {
            continue;
        }
        if let Some(j) = (i + 1..parts.len()).find(|&j| parts[j].0 == *kind) {
            for (stretch, at) in stretches.iter_mut().zip([i, j]) {
                *stretch = (stretch.0.min(at), stretch.1.max(at));
            }
        }
    }
    if stretches[0].0 == usize::MAX {
        return None;
    }
    let sources = if later_first {
        [Source::End, Source::Start]
    } else {
        [Source::Start, Source::End]
    };
    let source = |n: usize| {
        stretches
            .iter()
            .zip(sources)
            .find(|(s, _)| (s.0..=s.1).contains(&n))
            .map_or(Source::Shared, |s| s.1)
    };
    Some(
        parts
            .into_iter()
            .enumerate()
            .map(|(n, part)| (part, source(n)))
            .collect(),
    )
}

/// The fields of a skeleton, split into date and time.
#[derive(Default)]
struct Skeletons {
    date: String,
    time: String,
    /// In the form that CLDR's range skeletons have: few widths, and in a fixed order.
    normal_date: String,
    normal_time: String,
}

impl Skeletons {
    fn new(skeleton: &str) -> Skeletons {
        let mut s = Skeletons::default();
        let widths = widths(skeleton);
        let width = |letter: u8| widths[usize::from(letter - b'A')] as usize;
        for c in skeleton.chars() {
            match c {
                'E' | 'd' | 'M' | 'y' => s.date.push(c),
                'G' | 'Y' | 'u' | 'Q' | 'q' | 'L' | 'l' | 'W' | 'w' | 'D' | 'F' | 'g' | 'e'
                | 'c' | 'U' | 'r' => {
                    s.date.push(c);
                    s.normal_date.push(c);
                }
                'h' | 'H' | 'k' | 'K' | 'm' | 'z' | 'v' => s.time.push(c),
                'a' | 'V' | 'Z' | 's' | 'S' | 'A' | 'b' | 'B' => {
                    s.time.push(c);
                    s.normal_time.push(c);
                }
                _ => {}
            }
        }
        let mut date = |letter: char, len: usize| {
            s.normal_date.extend(std::iter::repeat_n(letter, len));
        };
        date('y', width(b'y'));
        date(
            'M',
            if width(b'M') < 3 {
                width(b'M').min(1)
            } else {
                width(b'M').min(5)
            },
        );
        date(
            'E',
            if width(b'E') <= 3 {
                width(b'E').min(1)
            } else {
                width(b'E').min(5)
            },
        );
        date('d', width(b'd').min(1));
        let hour = skeleton
            .chars()
            .find(|c| matches!(c, 'h' | 'H' | 'k' | 'K'));
        s.normal_time.extend(hour);
        for letter in ['m', 'z', 'v'] {
            if width(letter as u8) > 0 {
                s.normal_time.push(letter);
            }
        }
        s
    }
}

/// How often each letter from 'A' to 'z' is in a skeleton.
fn widths(skeleton: &str) -> [i32; 58] {
    let mut widths = [0; 58];
    for b in skeleton.bytes().filter(u8::is_ascii_alphabetic) {
        widths[usize::from(b - b'A')] += 1;
    }
    widths
}

/// Whether a field is smaller than all that a pattern shows.
fn shows_less(pattern: &str, field: usize) -> bool {
    let level = [0, 10, 20, 30, 40, 50, 60, 70, 80][field];
    !tokens(pattern).any(|t| {
        let Token::Field(letter, _) = t else {
            return false;
        };
        let shown = match letter {
            b'y' | b'Y' | b'u' | b'U' | b'r' => 10,
            b'M' | b'L' | b'Q' | b'q' | b'w' => 20,
            b'd' | b'E' | b'c' | b'e' | b'D' | b'F' | b'W' => 30,
            b'a' | b'A' => 40,
            b'h' | b'H' | b'k' | b'K' => 50,
            b'm' => 60,
            b's' => 70,
            b'S' => 80,
            b'b' | b'B' => -1,
            _ => 0,
        };
        level <= shown
    })
}

/// Where the second date starts in a range pattern: at the first letter that comes again.
fn second_date_at(pattern: &str) -> usize {
    let mut seen = [false; 58];
    let mut at = 0;
    for token in tokens(pattern) {
        match token {
            Token::Text(text) => at += text.len(),
            Token::Field(letter, len) => {
                let seen = &mut seen[usize::from(letter - b'A')];
                if *seen {
                    return at;
                }
                *seen = true;
                at += len;
            }
        }
    }
    at
}

/// Gives the fields of a range pattern the widths of the skeleton asked for.
fn widened(skeleton: &str, best: &str, pattern: &str, fit: Fit) -> String {
    let wanted = widths(skeleton);
    let mut known = widths(best);
    let mut result = String::new();
    let replace = |letter: u8| match letter {
        b'v' if skeleton.contains('z') => b'z',
        b'h' if skeleton.contains('K') => b'K',
        b'H' if skeleton.contains('k') => b'k',
        b'a' if skeleton.contains('b') => b'b',
        other => other,
    };
    let known_period = |known: &mut [i32; 58], letter: u8| {
        let width = &mut known[usize::from(letter - b'A')];
        *width = (*width).max(1);
    };
    known_period(&mut known, b'a');
    known_period(&mut known, b'b');
    for token in tokens(pattern) {
        match token {
            Token::Text(text) => result.push_str(text),
            Token::Field(letter, len) => {
                let letter = if fit == Fit::OtherLetters {
                    replace(letter)
                } else {
                    letter
                };
                let field = usize::from(if letter == b'L' { b'M' } else { letter } - b'A');
                let mut len = len;
                if known[field] == len as i32 && wanted[field] > known[field] {
                    len = wanted[field] as usize;
                }
                result.extend(std::iter::repeat_n(letter as char, len));
            }
        }
    }
    result
}
