//! Writes dates by the patterns of CLDR ("d. MMMM y"). Follows ICU's `SimpleDateFormat`.

use super::cldr::{self, Locale, Topic};
use super::patterns::{fill, tokens, Token};
use super::zonenames::{self, Style};
use crate::intl::numberformat::xlate_digits;
use crate::temporal::{self, IsoDate};

/// A part of the text and its type, as `formatToParts` gives them.
pub type Part = (&'static str, String);

/// A point in time as the fields of a calendar, in the local time to show.
#[derive(Clone, Debug)]
pub struct Moment {
    /// Seconds since 1970 in UTC, for the name of the time zone.
    instant: i64,
    /// Milliseconds since 1970 in the local time.
    pub local: f64,
    /// Index of the era in the CLDR data.
    era: usize,
    /// The year in its era.
    year: i64,
    /// The Gregorian year in which the calendar's year starts, and where that year is in the cycle of
    /// 60, for the Chinese calendar.
    related_year: i64,
    cyclic_year: usize,
    /// From 1. The numbers of the Hebrew calendar are those of its leap years.
    month: usize,
    /// The month is a leap month of the Chinese calendar, or the year a leap year of the Hebrew.
    leap: bool,
    day: i64,
    /// From 0 for Sunday.
    weekday: usize,
    hour: i64,
    minute: i64,
    second: i64,
    millisecond: i64,
}

/// The fields that two moments are compared by, the largest first. The letters are those of patterns.
pub const COMPARED: [u8; 9] = *b"GyMdahmsS";

impl Moment {
    pub fn new(calendar: &str, instant: f64, local: f64) -> Moment {
        let days = (local / 86_400_000.0).floor() as i64;
        let time = local.rem_euclid(86_400_000.0) as i64;
        let (year, month, day) = lumen_common::civil::civil_from_days(days);
        let iso = IsoDate {
            year,
            month: month as u8,
            day: day as u8,
        };
        let mut m = Moment {
            instant: (instant / 1000.0).floor() as i64,
            local,
            era: 0,
            year,
            related_year: 0,
            cyclic_year: 0,
            month: month as usize,
            leap: false,
            day: day as i64,
            weekday: (days + 4).rem_euclid(7) as usize,
            hour: time / 3_600_000,
            minute: time / 60_000 % 60,
            second: time / 1000 % 60,
            millisecond: time % 1000,
        };
        if !matches!(calendar, "gregory" | "iso8601") {
            let fields = temporal::cal_fields(calendar, iso);
            m.month = fields.1 as usize;
            m.day = fields.2;
        }
        let (era, era_year) = temporal::cal_era(
            if calendar == "iso8601" {
                "gregory"
            } else {
                calendar
            },
            iso,
        );
        m.year = era_year.unwrap_or(year);
        m.era = match (calendar, era.unwrap_or("")) {
            ("japanese", "meiji") => 0,
            ("japanese", "taisho") => 1,
            ("japanese", "showa") => 2,
            ("japanese", "heisei") => 3,
            ("japanese", "reiwa") => 4,
            // Before the Meiji era, the eras are the Gregorian ones, after the Japanese in our lists.
            ("japanese", "bce") => 5,
            ("japanese", _) => 6,
            (_, "ce" | "roc") | ("coptic" | "ethiopic", "am") => 1,
            _ => 0,
        };
        match calendar {
            // One era, which the years before it count down from.
            c if c.starts_with("islamic") => m.year = temporal::cal_year_num(calendar, iso),
            "coptic" if m.year <= 0 => (m.era, m.year) = (0, 1 - m.year),
            "chinese" | "dangi" => {
                let (month, leap) = temporal::lunisolar_month_num(calendar, iso);
                (m.month, m.leap) = (month as usize, leap);
                m.related_year = temporal::cal_year_num(calendar, iso);
                m.cyclic_year = (m.related_year - 4).rem_euclid(60) as usize + 1;
                m.year = m.cyclic_year as i64;
            }
            "hebrew" => {
                m.month = temporal::hebrew_cldr_month(iso) as usize;
                m.leap = temporal::cal_fields(calendar, iso).7;
            }
            _ => {}
        }
        m
    }

    /// The largest field in which two moments differ, as its place in [`COMPARED`].
    pub fn difference(&self, other: &Moment) -> Option<usize> {
        let fields = |m: &Moment| {
            [
                m.era as i64,
                m.year,
                m.month as i64 * 2 + i64::from(m.leap),
                m.day,
                m.hour / 12,
                m.hour,
                m.minute,
                m.second,
                m.millisecond,
            ]
        };
        (0..COMPARED.len()).find(|&n| fields(self)[n] != fields(other)[n])
    }
}

/// What the text depends on besides the pattern.
#[derive(Clone, Debug)]
pub struct Context {
    pub locale: Locale,
    pub calendar: String,
    /// The numbering system.
    pub numbering: String,
    pub zone: String,
}

impl Context {
    fn number(&self, value: i64, min_digits: usize, system: &str) -> String {
        let system = match system {
            "" => self.numbering.as_str(),
            "hebr" => return hebrew_number(value),
            "hanidays" => return chinese_day(value),
            "jpanyear" if value == 1 => return "元".to_string(),
            "jpanyear" => self.numbering.as_str(),
            "romanlow" => return roman_number(value),
            other => other,
        };
        let text = format!("{:0min_digits$}", value.unsigned_abs());
        let sign = if value < 0 {
            self.locale.symbols(&self.numbering).minus
        } else {
            ""
        };
        format!("{sign}{}", xlate_digits(&text, system))
    }

    /// An item of a list of names of the calendar.
    fn name(&self, key: &str, index: usize) -> &'static str {
        self.locale
            .calendar(&self.calendar, key)
            .split(cldr::LIST)
            .nth(index)
            .unwrap_or("")
    }

    /// Writes a moment by a pattern. The pattern can start with the numbering system of some or all of
    /// its fields, "{d=hanidays}" or "{hebr}".
    pub fn format(&self, pattern: &str, moment: &Moment) -> Vec<Part> {
        let (mut systems, pattern) = pattern
            .strip_prefix('{')
            .and_then(|p| p.split_once('}'))
            .unwrap_or(("", pattern));
        // Japanese writes the first year of an era as 元年.
        if systems.is_empty()
            && self.calendar == "japanese"
            && self.locale.language() == "ja"
            && pattern.contains('年')
        {
            systems = "y=jpanyear";
        }
        let shows = |letter: u8| tokens(pattern).any(|t| matches!(t, Token::Field(l, _) if l == letter));
        let precise = Precision {
            minutes: shows(b'm'),
            seconds: shows(b's'),
        };
        let mut parts: Vec<Part> = Vec::new();
        let literal = |parts: &mut Vec<Part>, text: &str| match parts.last_mut() {
            Some(("literal", last)) => last.push_str(text),
            _ => parts.push(("literal", text.to_string())),
        };
        for token in tokens(pattern) {
            match token {
                Token::Text(text) => literal(&mut parts, &unquoted(text)),
                Token::Field(letter, len) => {
                    let system = systems
                        .split(';')
                        .find_map(|s| match s.split_once('=') {
                            Some((field, system)) => {
                                (field.as_bytes() == [letter]).then_some(system)
                            }
                            None => Some(s),
                        })
                        .unwrap_or("");
                    if let Some((kind, text)) = self.field(letter, len, moment, system, &precise) {
                        if !text.is_empty() {
                            parts.push((kind, text));
                        }
                    }
                }
            }
        }
        parts
    }

    fn field(
        &self,
        letter: u8,
        len: usize,
        m: &Moment,
        system: &str,
        precise: &Precision,
    ) -> Option<Part> {
        let width = match len {
            4 => "w",
            5 => "n",
            _ => "a",
        };
        let number = |value: i64| self.number(value, len, system);
        Some(match letter {
            b'G' if matches!(self.calendar.as_str(), "chinese" | "dangi") => {
                let first = if self.calendar == "dangi" { -2332 } else { -2636 };
                let cycle = (m.related_year - first).div_euclid(60) + 1;
                ("era", self.number(cycle, 1, system))
            }
            b'G' if self.calendar == "japanese" && m.era > 4 => {
                let names = self.locale.calendar("gregory", &format!("G{width}"));
                let name = names.split(cldr::LIST).nth(m.era - 5);
                ("era", name.unwrap_or("").to_string())
            }
            b'G' => (
                "era",
                self.name(&format!("G{width}"), m.era).to_string(),
            ),
            b'U' => {
                let name = self.name("U", m.cyclic_year.wrapping_sub(1));
                let text = if name.is_empty() {
                    number(m.cyclic_year as i64)
                } else {
                    name.to_string()
                };
                ("yearName", text)
            }
            b'r' => ("relatedYear", number(m.related_year)),
            b'y' | b'u' | b'Y' => {
                let mut year = m.year;
                if system == "hebr" && (5001..6000).contains(&year) {
                    year -= 5000;
                }
                if len == 2 {
                    year %= 100;
                }
                ("year", number(year))
            }
            b'M' | b'L' => ("month", self.month(letter, len, width, m, system)),
            b'd' => ("day", number(m.day)),
            b'E' | b'e' => (
                "weekday",
                self.name(&format!("Ef{width}"), m.weekday).to_string(),
            ),
            b'c' => (
                "weekday",
                self.name(&format!("Es{width}"), m.weekday).to_string(),
            ),
            b'a' => ("dayPeriod", self.half_day(width, m)),
            b'B' | b'b' => ("dayPeriod", self.day_period(width, m, precise)),
            b'h' => ("hour", number((m.hour + 11) % 12 + 1)),
            b'H' => ("hour", number(m.hour)),
            b'K' => ("hour", number(m.hour % 12)),
            b'k' => ("hour", number((m.hour + 23) % 24 + 1)),
            b'm' => ("minute", number(m.minute)),
            b's' => ("second", number(m.second)),
            b'S' => {
                let value = m.millisecond / [100, 10, 1][len.clamp(1, 3) - 1];
                ("fractionalSecond", number(value))
            }
            b'z' | b'v' | b'O' => {
                let style = match (letter, len) {
                    (b'z', 4) => Style::Long,
                    (b'z', _) => Style::Short,
                    (b'v', 4) => Style::LongGeneric,
                    (b'v', _) => Style::ShortGeneric,
                    (_, 4) => Style::LongOffset,
                    _ => Style::ShortOffset,
                };
                let digits = |text: &str| xlate_digits(text, &self.numbering);
                let name =
                    zonenames::name(self.locale, &self.zone, m.instant, style, &digits);
                ("timeZoneName", name)
            }
            _ => return None,
        })
    }

    fn month(&self, letter: u8, len: usize, width: &str, m: &Moment, system: &str) -> String {
        let hebrew = self.calendar == "hebrew";
        let context = if letter == b'M' { "f" } else { "s" };
        let (text, pattern) = if len < 3 {
            // The Hebrew month after the one that only leap years have.
            let skipped = hebrew && !m.leap && m.month > 6;
            let number = m.month - usize::from(skipped);
            (self.number(number as i64, len, system), "Ln".to_string())
        } else {
            // In a Hebrew leap year Adar is called Adar II, the last name in the list.
            let index = if hebrew && m.leap && m.month == 7 {
                13
            } else {
                m.month - 1
            };
            let name = self.name(&format!("M{context}{width}"), index);
            (name.to_string(), format!("L{context}{width}"))
        };
        if m.leap && !hebrew {
            let pattern = self.locale.calendar(&self.calendar, &pattern);
            return fill(pattern, &[&text]);
        }
        text
    }

    /// "AM" or "PM".
    fn half_day(&self, width: &str, m: &Moment) -> String {
        let index = if m.hour < 12 { 2 } else { 3 };
        self.name(&format!("B{width}"), index).to_string()
    }

    /// "in the morning", "noon".
    fn day_period(&self, width: &str, m: &Moment, precise: &Precision) -> String {
        const PERIODS: [&str; 12] = [
            "midnight",
            "noon",
            "am",
            "pm",
            "morning1",
            "morning2",
            "afternoon1",
            "afternoon2",
            "evening1",
            "evening2",
            "night1",
            "night2",
        ];
        let Some(rules) = day_period_rules(self.locale) else {
            return self.half_day(width, m);
        };
        let name = |period: &str| {
            PERIODS
                .iter()
                .position(|p| *p == period)
                .map_or("", |n| self.name(&format!("B{width}"), n))
        };
        let on_the_hour =
            (!precise.minutes || m.minute == 0) && (!precise.seconds || m.second == 0);
        if m.hour == 12 && on_the_hour && rules.contains("noon=") && !name("noon").is_empty() {
            return name("noon").to_string();
        }
        let period = rules.split(' ').find_map(|rule| {
            let (period, hours) = rule.split_once('=')?;
            let (from, before) = hours.split_once('-')?;
            let (from, before): (i64, i64) = (from.parse().ok()?, before.parse().ok()?);
            let inside = if from < before {
                (from..before).contains(&m.hour)
            } else {
                m.hour >= from || m.hour < before
            };
            inside.then_some(period)
        });
        let found = period.map_or("", name);
        if found.is_empty() {
            return self.half_day(width, m);
        }
        found.to_string()
    }
}

/// Which smaller units a pattern shows. "12 noon" is only right when they are zero.
struct Precision {
    minutes: bool,
    seconds: bool,
}

fn day_period_rules(locale: Locale) -> Option<&'static str> {
    let mut name = locale.name;
    loop {
        if let Some(rules) = cldr::grouped("dayPeriods", name) {
            return Some(rules);
        }
        name = &name[..name.rfind('-')?];
    }
}

/// The text of a quoted or plain part of a pattern.
pub fn unquoted(text: &str) -> String {
    match text {
        "''" => "'".to_string(),
        t if t.starts_with('\'') => t.trim_matches('\'').replace("''", "'"),
        t => t.to_string(),
    }
}

/// A number from 1 to 999 in Hebrew letters: כ׳, תשפ״ד.
fn hebrew_number(value: i64) -> String {
    const LETTERS: [(i64, char); 22] = [
        (400, 'ת'),
        (300, 'ש'),
        (200, 'ר'),
        (100, 'ק'),
        (90, 'צ'),
        (80, 'פ'),
        (70, 'ע'),
        (60, 'ס'),
        (50, 'נ'),
        (40, 'מ'),
        (30, 'ל'),
        (20, 'כ'),
        (10, 'י'),
        (9, 'ט'),
        (8, 'ח'),
        (7, 'ז'),
        (6, 'ו'),
        (5, 'ה'),
        (4, 'ד'),
        (3, 'ג'),
        (2, 'ב'),
        (1, 'א'),
    ];
    if !(1..=9999).contains(&value) {
        return value.to_string();
    }
    let mut text = String::new();
    if value >= 1000 {
        text = hebrew_number(value / 1000);
        if value % 1000 == 0 {
            return text + " אלף";
        }
        text = text.replace('׳', "") + "׳";
    }
    let mut rest = value % 1000;
    let mut letters: Vec<char> = Vec::new();
    while rest > 0 {
        // 15 and 16 are written 9 + 6 and 9 + 7, to not spell a name of God.
        if rest == 15 || rest == 16 {
            letters.extend(['ט', if rest == 15 { 'ו' } else { 'ז' }]);
            break;
        }
        for (worth, letter) in LETTERS {
            if worth <= rest {
                letters.push(letter);
                rest -= worth;
                break;
            }
        }
    }
    let last = letters.pop();
    text.extend(&letters);
    if !letters.is_empty() {
        text.push('״');
    }
    text.extend(last);
    if letters.is_empty() {
        text.push('׳');
    }
    text
}

/// A day of the month in the Chinese calendar: 初五, 十五, 廿五.
fn chinese_day(day: i64) -> String {
    const DIGITS: [char; 11] = [
        '〇', '一', '二', '三', '四', '五', '六', '七', '八', '九', '十',
    ];
    let digit = |n: i64| DIGITS.get(n as usize).copied().unwrap_or('〇');
    match day {
        1..=10 => format!("初{}", digit(day)),
        11..=19 => format!("十{}", digit(day - 10)),
        20 => "二十".to_string(),
        21..=29 => format!("廿{}", digit(day - 20)),
        30 => "三十".to_string(),
        31 => "三十一".to_string(),
        _ => day.to_string(),
    }
}

/// A month in small Roman numerals.
fn roman_number(value: i64) -> String {
    const MONTHS: [&str; 13] = [
        "i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii", "xiii",
    ];
    match value {
        1..=13 => MONTHS[value as usize - 1].to_string(),
        _ => value.to_string(),
    }
}

/// The symbols of a locale's numbers in one numbering system.
pub struct Symbols {
    pub decimal: &'static str,
    pub group: &'static str,
    pub percent: &'static str,
    pub plus: &'static str,
    pub minus: &'static str,
    pub approximately: &'static str,
    pub exponent: &'static str,
    pub infinity: &'static str,
    pub nan: &'static str,
    pub time_separator: &'static str,
    /// Used in amounts of money instead of the decimal and the group separator, unless empty.
    pub currency_decimal: &'static str,
    pub currency_group: &'static str,
}

impl Locale {
    pub fn symbols(self, numbering: &str) -> Symbols {
        let mut list = self.list(Topic::Numbers, &format!("{numbering}/S"));
        if list.len() < 14 {
            list = self.list(Topic::Numbers, "latn/S");
        }
        let at = |n: usize| list.get(n).copied().unwrap_or("");
        Symbols {
            decimal: at(0),
            group: at(1),
            percent: at(2),
            plus: at(3),
            minus: at(4),
            approximately: at(5),
            exponent: at(6),
            infinity: at(9),
            nan: at(10),
            time_separator: at(11),
            currency_decimal: at(12),
            currency_group: at(13),
        }
    }
}
