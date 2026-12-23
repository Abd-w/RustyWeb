//! Formatting of numbers for `Intl`: exact decimals, rounding, and the building of the text with a
//! language's patterns. It follows ICU's number formatter (Copyright (C) Unicode, Inc., see
//! LICENSE-UNICODE), so that the text is the same as in Chrome and Node.
//!
//! ICU puts a number together from the inside out, and so do we: first the digits, then the exponent,
//! then the pattern around them (sign, currency symbol, percent sign, the short word for "million"),
//! then the pattern of a unit or of a currency's full name.

use super::cldr::{by_plural, Locale, Topic, LIST};
use super::dateformat::Symbols;
use super::plurals::{self, Operands};
use lumen_common::rounding::{round_up, Mode, Tail};
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::VecDeque;
use std::rc::Rc;

// ----- decimals ---------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    Finite,
    Infinite,
    Nan,
}

/// A number with all its decimal digits: `0.d1d2d3... * 10^point`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Decimal {
    pub negative: bool,
    class: Class,
    /// ASCII digits, neither starting nor ending with a zero; none for zero.
    digits: Vec<u8>,
    point: i32,
}

impl Decimal {
    /// The number that a JavaScript number shows as.
    pub fn from_f64(x: f64) -> Decimal {
        let class = match x {
            _ if x.is_nan() => Class::Nan,
            _ if x.is_infinite() => Class::Infinite,
            _ => Class::Finite,
        };
        let negative = x.is_sign_negative() && !x.is_nan();
        if class != Class::Finite {
            return Decimal {
                negative,
                class,
                digits: Vec::new(),
                point: 0,
            };
        }
        Decimal::parse(&format!("{:e}", x.abs()), negative).unwrap_or(Decimal::zero(negative))
    }

    fn zero(negative: bool) -> Decimal {
        Decimal {
            negative,
            class: Class::Finite,
            digits: Vec::new(),
            point: 0,
        }
    }

    /// A decimal literal without a sign: "12.5e3".
    pub fn parse(text: &str, negative: bool) -> Option<Decimal> {
        let (number, exponent) = match text.split_once(['e', 'E']) {
            Some((number, exponent)) => (number, exponent.parse::<i32>().ok()?),
            None => (text, 0),
        };
        let (whole, fraction) = number.split_once('.').unwrap_or((number, ""));
        if whole.len() + fraction.len() == 0
            || !whole
                .bytes()
                .chain(fraction.bytes())
                .all(|b| b.is_ascii_digit())
        {
            return None;
        }
        let mut decimal = Decimal {
            negative,
            class: Class::Finite,
            digits: whole.bytes().chain(fraction.bytes()).collect(),
            point: i32::try_from(whole.len()).ok()?.checked_add(exponent)?,
        };
        decimal.trim();
        Some(decimal)
    }

    fn trim(&mut self) {
        let zeros = self.digits.iter().take_while(|&&d| d == b'0').count();
        self.digits.drain(..zeros);
        self.point -= zeros as i32;
        while self.digits.last() == Some(&b'0') {
            self.digits.pop();
        }
        if self.digits.is_empty() {
            self.point = 0;
        }
    }

    pub fn is_finite(&self) -> bool {
        self.class == Class::Finite
    }

    pub fn is_nan(&self) -> bool {
        self.class == Class::Nan
    }

    pub fn is_zero(&self) -> bool {
        self.is_finite() && self.digits.is_empty()
    }

    /// The power of ten of the first digit.
    fn magnitude(&self) -> i32 {
        self.point - 1
    }

    fn shift(&mut self, powers: i32) {
        if !self.digits.is_empty() {
            self.point += powers;
        }
    }

    /// The digit at a power of ten.
    fn digit(&self, power: i32) -> u8 {
        let at = self.point - 1 - power;
        usize::try_from(at)
            .ok()
            .and_then(|at| self.digits.get(at))
            .map_or(0, |d| d - b'0')
    }

    /// The number of digits after the point.
    fn fraction_length(&self) -> usize {
        usize::try_from(self.digits.len() as i32 - self.point).unwrap_or(0)
    }

    /// Rounds to a multiple of `increment * 10^power`.
    fn round(&mut self, power: i32, increment: u32, mode: Mode) {
        if self.digits.is_empty() {
            return;
        }
        let keep = self.point.saturating_sub(power);
        if increment == 1 && keep >= self.digits.len() as i32 {
            return;
        }
        let (mut kept, dropped) = match usize::try_from(keep) {
            Err(_) => (
                Vec::new(),
                Tail {
                    nonzero: true,
                    half: Ordering::Less,
                },
            ),
            Ok(keep) => {
                let mut kept = std::mem::take(&mut self.digits);
                let dropped = Tail::of_digits(kept.get(keep..).unwrap_or(&[]));
                kept.resize(keep, b'0');
                (kept, dropped)
            }
        };
        // Divide by the increment, round the quotient, and multiply again.
        let mut rest = 0;
        for digit in &mut kept {
            let value = rest * 10 + u32::from(*digit - b'0');
            *digit = b'0' + (value / increment) as u8;
            rest = value % increment;
        }
        let half = match (rest * 2).cmp(&increment) {
            Ordering::Equal if dropped.nonzero => Ordering::Greater,
            // Half of an odd increment lies between two units.
            Ordering::Less if rest * 2 + 1 == increment => dropped.half,
            order => order,
        };
        let tail = Tail {
            nonzero: rest != 0 || dropped.nonzero,
            half,
        };
        let odd = kept.last().is_some_and(|d| d % 2 == 1);
        let mut carry = u32::from(round_up(mode, self.negative, tail, odd, false)) * increment;
        for digit in kept.iter_mut().rev() {
            let value = u32::from(*digit - b'0') * increment + carry;
            *digit = b'0' + (value % 10) as u8;
            carry = value / 10;
        }
        while carry > 0 {
            kept.insert(0, b'0' + (carry % 10) as u8);
            carry /= 10;
        }
        self.point = kept.len() as i32 + power;
        self.digits = kept;
        self.trim();
    }
}

// ----- settings ---------------------------------------------------------------------------------

/// Which of the two limits decides, when there are limits for both kinds of digits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rounding {
    Fraction,
    Significant,
    MorePrecision,
    LessPrecision,
}

/// How many digits to show.
#[derive(Clone, PartialEq, Debug)]
pub struct Digits {
    pub min_integer: usize,
    pub fraction: (i32, i32),
    pub significant: (i32, i32),
    pub rounding: Rounding,
    pub increment: u32,
    pub mode: Mode,
    /// Hide the fraction of a whole number.
    pub strip: bool,
}

impl Digits {
    /// Rounds the number, and returns how many digits to show after the point at least.
    fn apply(&self, value: &mut Decimal) -> usize {
        let significant_power =
            |value: &Decimal, digits: i32| if value.is_zero() { 0 } else { value.magnitude() } - digits + 1;
        let (min_fraction, max_fraction) = self.fraction;
        let (min_significant, max_significant) = self.significant;
        let shown_to = match self.rounding {
            Rounding::Fraction => {
                value.round(-max_fraction, self.increment, self.mode);
                -min_fraction
            }
            Rounding::Significant => {
                value.round(significant_power(value, max_significant), 1, self.mode);
                significant_power(value, min_significant)
            }
            Rounding::MorePrecision | Rounding::LessPrecision => {
                let more = self.rounding == Rounding::MorePrecision;
                let by_fraction = -max_fraction;
                let mut by_significant = significant_power(value, max_significant);
                let power = if more {
                    by_fraction.min(by_significant)
                } else {
                    by_fraction.max(by_significant)
                };
                if !value.is_zero() {
                    let before = value.magnitude();
                    value.round(power, 1, self.mode);
                    if !value.is_zero()
                        && value.magnitude() != before
                        && by_fraction == by_significant
                    {
                        by_significant += 1;
                    }
                }
                if (by_significant <= by_fraction) == more {
                    significant_power(value, min_significant)
                } else {
                    -min_fraction
                }
            }
        };
        if self.strip && value.fraction_length() == 0 {
            return 0;
        }
        usize::try_from(-shown_to).unwrap_or(0)
    }

    /// Scales by the power of ten that `scale` gives for a magnitude, and rounds. Rounding can lead
    /// to the next magnitude (999.9 to 1000), which can have another scale.
    fn apply_scaled(&self, value: &mut Decimal, scale: impl Fn(i32) -> i32) -> (i32, usize) {
        let magnitude = value.magnitude();
        let first = scale(magnitude);
        value.shift(first);
        let shown = self.apply(value);
        if value.is_zero() || value.magnitude() == magnitude + first {
            return (first, shown);
        }
        let second = scale(magnitude + 1);
        if first == second {
            return (first, shown);
        }
        value.shift(second - first);
        let shown = self.apply(value);
        (second, shown)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Notation {
    Standard,
    Scientific,
    Engineering,
    CompactShort,
    CompactLong,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Grouping {
    Never,
    /// As the language does it.
    Auto,
    Always,
    /// Only from two digits before the first separator on.
    MinTwo,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SignDisplay {
    Auto,
    Always,
    Never,
    ExceptZero,
    Negative,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CurrencyDisplay {
    Code,
    Symbol,
    Narrow,
    Name,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Style {
    Decimal,
    Percent,
    Currency {
        code: String,
        display: CurrencyDisplay,
        accounting: bool,
    },
    Unit {
        name: String,
        /// The letter of the width in the data: `l`, `s` or `n`.
        width: char,
    },
}

#[derive(Clone, PartialEq, Debug)]
pub struct Settings {
    pub locale: Locale,
    pub numbering: String,
    pub style: Style,
    pub notation: Notation,
    pub grouping: Grouping,
    pub sign: SignDisplay,
    pub digits: Digits,
}

// ----- text with the kinds of its parts ----------------------------------------------------------

/// Text without a kind of its own.
const LITERAL: &str = "literal";

/// Pieces of text, each with the kind of part it is in `formatToParts`.
#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub struct Text(Vec<(&'static str, String)>);

impl Text {
    fn push(&mut self, kind: &'static str, text: &str) {
        if text.is_empty() {
            return;
        }
        match self.0.last_mut() {
            Some(last) if last.0 == kind => last.1.push_str(text),
            _ => self.0.push((kind, text.to_string())),
        }
    }

    fn extend(&mut self, other: &Text) {
        for (kind, text) in &other.0 {
            self.push(kind, text);
        }
    }

    fn length(&self) -> usize {
        self.0.iter().map(|(_, text)| text.chars().count()).sum()
    }

    fn first(&self) -> Option<(&'static str, char)> {
        self.0
            .first()
            .and_then(|(kind, text)| Some((*kind, text.chars().next()?)))
    }

    fn last(&self) -> Option<(&'static str, char)> {
        self.0
            .last()
            .and_then(|(kind, text)| Some((*kind, text.chars().next_back()?)))
    }
}

impl std::fmt::Display for Text {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.iter().try_for_each(|(_, text)| f.write_str(text))
    }
}

/// Characters that count as literal text at the ends of a part: spaces and invisible marks.
fn is_ignorable(c: char) -> bool {
    matches!(c,
        '\t' | ' ' | '\u{a0}' | '\u{1680}' | '\u{2000}'..='\u{200a}' | '\u{202f}' | '\u{205f}' | '\u{3000}'
        | '\u{61c}' | '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}'
        | '\u{fe00}'..='\u{fe0f}' | '\u{180b}'..='\u{180d}' | '\u{180f}')
}

/// Which number of a range a part belongs to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Source {
    Shared,
    Start,
    End,
}

pub type Part = (&'static str, String, Source);

/// The parts as `formatToParts` returns them.
fn to_parts<'a>(texts: impl IntoIterator<Item = (Source, &'a Text)>) -> Vec<Part> {
    let mut parts: Vec<Part> = Vec::new();
    let mut push = |kind: &'static str, text: &str, source: Source| {
        if text.is_empty() {
            return;
        }
        match parts.last_mut() {
            Some(last) if last.0 == kind && (kind == LITERAL || last.2 == source) => {
                last.1.push_str(text);
                if last.2 != source {
                    last.2 = Source::Shared;
                }
            }
            _ => parts.push((kind, text.to_string(), source)),
        }
    };
    for (source, text) in texts {
        for (kind, text) in &text.0 {
            if matches!(*kind, LITERAL | "group") {
                push(kind, text, source);
                continue;
            }
            let from_first = text.trim_start_matches(is_ignorable);
            let inner = from_first.trim_end_matches(is_ignorable);
            push(LITERAL, &text[..text.len() - from_first.len()], source);
            push(kind, inner, source);
            push(LITERAL, &from_first[inner.len()..], source);
        }
    }
    parts
}

// ----- patterns ---------------------------------------------------------------------------------

/// One half of a number pattern (`positive;negative`), split into what is around the digits.
struct Half<'a> {
    prefix: &'a str,
    suffix: &'a str,
    /// The digits, such as `#,##0.00`.
    body: &'a str,
}

fn split_half(pattern: &str) -> (Half<'_>, &str) {
    let affix_end = |text: &str| {
        let mut quoted = false;
        text.char_indices()
            .find(|&(_, c)| {
                if c == '\'' {
                    quoted = !quoted;
                }
                !quoted && matches!(c, '#' | '@' | ';' | '*' | '.' | ',' | '0'..='9')
            })
            .map_or(text.len(), |(at, _)| at)
    };
    let (prefix, rest) = pattern.split_at(affix_end(pattern));
    let body_end = rest
        .find(|c: char| !matches!(c, '#' | '@' | '.' | ',' | '0'..='9'))
        .unwrap_or(rest.len());
    let (body, rest) = rest.split_at(body_end);
    let (suffix, rest) = rest.split_at(affix_end(rest));
    let half = Half {
        prefix,
        suffix,
        body,
    };
    (half, rest)
}

struct Pattern<'a> {
    positive: Half<'a>,
    negative: Option<Half<'a>>,
}

impl<'a> Pattern<'a> {
    fn new(pattern: &'a str) -> Pattern<'a> {
        let (positive, rest) = split_half(pattern);
        Pattern {
            positive,
            negative: rest.strip_prefix(';').map(|rest| split_half(rest).0),
        }
    }

    /// The sizes of the first group of digits and of the others, if the pattern has groups.
    fn groups(&self) -> Option<(i32, i32)> {
        let whole = self.positive.body.split('.').next().unwrap_or("");
        let mut sizes = whole.rsplit(',').map(|group| group.len() as i32);
        let first = sizes.next()?;
        let second = sizes.next()?;
        Some((
            first,
            if sizes.next().is_some() {
                second
            } else {
                first
            },
        ))
    }
}

/// Whether a pattern's prefix or suffix has a sign (or another character) outside of quotes.
fn has_symbol(affix: &str, symbol: char) -> bool {
    let mut quoted = false;
    affix.chars().any(|c| {
        if c == '\'' {
            quoted = !quoted;
        }
        !quoted && c == symbol
    })
}

/// The sign that a number gets.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Sign {
    None,
    Minus,
    Plus,
}

impl SignDisplay {
    fn of(self, value: &Decimal) -> Sign {
        let zero = value.is_zero() || value.is_nan();
        match self {
            SignDisplay::Never => Sign::None,
            SignDisplay::ExceptZero | SignDisplay::Negative if zero => Sign::None,
            _ if value.negative => Sign::Minus,
            SignDisplay::Always | SignDisplay::ExceptZero => Sign::Plus,
            _ => Sign::None,
        }
    }
}

// ----- formatting --------------------------------------------------------------------------------

/// A number that is rounded and has its patterns, but is not put together yet.
struct Prepared {
    /// The digits alone.
    number: Text,
    exponent: Text,
    prefix: Text,
    suffix: Text,
    /// The prefix stands in for the number ("a thousand").
    replaces: bool,
    /// The form that a unit or the name of a currency takes.
    plural: &'static str,
    value: Decimal,
    operands: Operands,
}

/// What stays the same for all numbers of a formatter.
struct Language {
    settings: Settings,
    symbols: Symbols,
    pattern: Pattern<'static>,
    /// The currency's own separators, if it has any.
    decimal: &'static str,
    group: &'static str,
    /// How many digits the language wants before the first separator.
    min_grouped: i32,
    currency: &'static str,
    zero_digits: Option<&'static [char; 10]>,
}

impl Language {
    /// The language for some settings. The last few are kept, as pages format many numbers alike.
    fn of(settings: &Settings) -> Rc<Language> {
        thread_local! {
            static RECENT: RefCell<VecDeque<Rc<Language>>> = const { RefCell::new(VecDeque::new()) };
        }
        RECENT.with_borrow_mut(|recent| {
            if let Some(found) = recent.iter().find(|l| l.settings == *settings) {
                return found.clone();
            }
            let new = Rc::new(Language::new(settings.clone()));
            recent.truncate(7);
            recent.push_front(new.clone());
            new
        })
    }

    fn new(settings: Settings) -> Language {
        let locale = settings.locale;
        let symbols = locale.symbols(&settings.numbering);
        let mut patterns = locale.list(Topic::Numbers, &format!("{}/P", settings.numbering));
        if patterns.len() < 5 {
            patterns = locale.list(Topic::Numbers, "latn/P");
        }
        let mut pattern = match &settings.style {
            Style::Percent if !settings.is_compact() => patterns.get(1),
            Style::Unit { name, width } if settings.shows_percent_sign(name, *width) => {
                patterns.get(1)
            }
            Style::Currency {
                display: CurrencyDisplay::Name,
                ..
            } => patterns.first(),
            Style::Currency { accounting, .. } => patterns.get(if *accounting { 4 } else { 3 }),
            _ => patterns.first(),
        }
        .copied()
        .unwrap_or("0");
        let (mut decimal, mut group) = (symbols.decimal, symbols.group);
        let mut currency = "";
        if let Style::Currency { code, display, .. } = &settings.style {
            let mut own = locale.list(Topic::Numbers, "own");
            if own.len() < 4 || locale.own_region().is_none() && own[3] != code {
                own = locale.list(Topic::Numbers, &format!("own/{code}"));
            }
            let choose = |own: Option<&&'static str>,
                          general: &'static str,
                          usual: &'static str| match own {
                Some(own) if !own.is_empty() => *own,
                _ if !general.is_empty() => general,
                _ => usual,
            };
            decimal = choose(own.get(1), symbols.currency_decimal, decimal);
            group = choose(own.get(2), symbols.currency_group, group);
            if let Some(own) = own.first().filter(|own| !own.is_empty()) {
                pattern = own;
            }
            let entry = locale.list(Topic::Currencies, code);
            let symbols: &[usize] = match display {
                CurrencyDisplay::Code => &[],
                CurrencyDisplay::Narrow => &[1, 0],
                _ => &[0],
            };
            let mut found = symbols.iter().filter_map(|&n| entry.get(n));
            currency = found
                .find(|symbol| !symbol.is_empty())
                .copied()
                .unwrap_or("");
        }
        let zero_digits = crate::numbering::NUMBERING
            .iter()
            .find(|(name, _)| *name == settings.numbering && *name != "latn")
            .map(|(_, digits)| digits);
        Language {
            settings,
            symbols,
            pattern: Pattern::new(pattern),
            decimal,
            group,
            min_grouped: locale.text(Topic::Numbers, "min2").parse().unwrap_or(1),
            currency,
            zero_digits,
        }
    }

    fn digit(&self, digit: u8) -> char {
        match self.zero_digits {
            Some(digits) => digits[usize::from(digit)],
            None => char::from(b'0' + digit),
        }
    }

    /// The digits of a number that is rounded already.
    fn digits(&self, value: &Decimal, min_fraction: usize) -> Text {
        let mut text = Text::default();
        if value.class == Class::Infinite {
            text.push("infinity", self.symbols.infinity);
            return text;
        }
        if value.is_nan() {
            text.push("nan", self.symbols.nan);
            return text;
        }
        let whole = value
            .point
            .max(self.settings.digits.min_integer as i32)
            .max(1);
        let sizes = match self.settings.grouping {
            Grouping::Never => None,
            Grouping::Always => Some(self.pattern.groups().unwrap_or((3, 3))),
            _ => self.pattern.groups(),
        };
        let min_digits = match self.settings.grouping {
            Grouping::Always => 1,
            Grouping::MinTwo => self.min_grouped.max(2),
            _ => self.min_grouped,
        };
        for power in (0..whole).rev() {
            text.push(
                "integer",
                self.digit(value.digit(power)).encode_utf8(&mut [0; 4]),
            );
            if let Some((first, others)) = sizes {
                let after = power - first;
                if after >= 0 && after % others.max(1) == 0 && whole - first >= min_digits {
                    text.push("group", self.group);
                }
            }
        }
        let fraction = value.fraction_length().max(min_fraction);
        if fraction > 0 {
            text.push("decimal", self.decimal);
            for at in 1..=fraction as i32 {
                text.push(
                    "fraction",
                    self.digit(value.digit(-at)).encode_utf8(&mut [0; 4]),
                );
            }
        }
        text
    }

    /// What a pattern puts around the digits for a sign. Its other characters are of kind `kind`.
    fn affixes(
        &self,
        pattern: &Pattern,
        sign: Sign,
        approximately: bool,
        kind: &'static str,
    ) -> (Text, Text) {
        let has = |half: &Half, symbol| {
            has_symbol(half.prefix, symbol) || has_symbol(half.suffix, symbol)
        };
        let plus = sign == Sign::Plus && !has(&pattern.positive, '+');
        let negative = pattern
            .negative
            .as_ref()
            .filter(|half| sign == Sign::Minus || has(half, '-') && (plus || approximately));
        let in_front = negative.is_none() && (sign == Sign::Minus || plus || approximately);
        let mut signs = String::new();
        if approximately {
            signs.push('~');
        }
        match sign {
            _ if plus => signs.push('+'),
            Sign::Minus => signs.push('-'),
            _ if !approximately => signs.push('-'),
            _ => {}
        }
        let half = negative.unwrap_or(&pattern.positive);
        let mut prefix = Text::default();
        if in_front {
            signs.chars().for_each(|sign| self.sign(sign, &mut prefix));
        }
        self.affix(half.prefix, &signs, kind, &mut prefix);
        let mut suffix = Text::default();
        self.affix(half.suffix, &signs, kind, &mut suffix);
        (prefix, suffix)
    }

    fn affix(&self, affix: &str, signs: &str, kind: &'static str, out: &mut Text) {
        let mut quoted = false;
        let mut characters = affix.chars().peekable();
        while let Some(c) = characters.next() {
            match c {
                '\'' if characters.peek() == Some(&'\'') => {
                    characters.next();
                    out.push(kind, "'");
                }
                '\'' => quoted = !quoted,
                _ if quoted => out.push(kind, c.encode_utf8(&mut [0; 4])),
                '-' => signs.chars().for_each(|sign| self.sign(sign, out)),
                '+' | '~' => self.sign(c, out),
                '%' => out.push(
                    if matches!(self.settings.style, Style::Unit { .. }) {
                        "unit"
                    } else {
                        "percentSign"
                    },
                    self.symbols.percent,
                ),
                '¤' => out.push("currency", self.currency_symbol()),
                _ => out.push(kind, c.encode_utf8(&mut [0; 4])),
            }
        }
    }

    fn currency_symbol(&self) -> &str {
        match &self.settings.style {
            Style::Currency { code, .. } if self.currency.is_empty() => code,
            _ => self.currency,
        }
    }

    fn sign(&self, sign: char, out: &mut Text) {
        match sign {
            '-' => out.push("minusSign", self.symbols.minus),
            '+' => out.push("plusSign", self.symbols.plus),
            _ => out.push("approximatelySign", self.symbols.approximately),
        }
    }

    /// Whether a number stands in a pattern of its own, for a unit or the full name of a currency.
    fn has_outer(&self) -> bool {
        match &self.settings.style {
            Style::Decimal => false,
            Style::Percent => self.settings.is_compact(),
            Style::Currency { display, .. } => *display == CurrencyDisplay::Name,
            Style::Unit { name, width } => !self.settings.shows_percent_sign(name, *width),
        }
    }

    /// The pattern around a unit or the full name of a currency, and the kind of part it is.
    fn outer(&self, plural: &str) -> (String, &'static str) {
        let locale = self.settings.locale;
        match &self.settings.style {
            Style::Currency {
                code,
                display: CurrencyDisplay::Name,
                ..
            } => {
                let mut patterns =
                    locale.text(Topic::Numbers, &format!("{}/N", self.settings.numbering));
                if patterns.is_empty() {
                    patterns = locale.text(Topic::Numbers, "latn/N");
                }
                let entry = locale.text(Topic::Currencies, code);
                let mut items = entry.splitn(4, LIST).skip(2);
                let name = items.next().unwrap_or("");
                let by_count = by_plural(items.next().unwrap_or(""), plural);
                let name = [by_count, name]
                    .into_iter()
                    .find(|n| !n.is_empty())
                    .unwrap_or(code);
                (by_plural(patterns, plural).replace("{1}", name), "currency")
            }
            Style::Percent if self.has_outer() => {
                (unit_pattern(locale, "percent", 's', plural), "unit")
            }
            Style::Unit { name, width } if self.has_outer() => {
                (unit_pattern(locale, name, *width, plural), "unit")
            }
            _ => (String::new(), LITERAL),
        }
    }

    fn prepare(&self, value: &Decimal, approximately: bool) -> Prepared {
        let settings = &self.settings;
        let mut value = value.clone();
        if settings.style == Style::Percent {
            value.shift(2);
        }
        let mut exponent = Text::default();
        let mut min_fraction = 0;
        let mut compact = "";
        let mut power = 0;
        // The words around a compact number depend on the number before it is made short.
        let mut outer_plural = None;
        match settings.notation {
            _ if !value.is_finite() => {}
            Notation::Standard => min_fraction = settings.digits.apply(&mut value),
            Notation::Scientific | Notation::Engineering => {
                if value.is_zero() {
                    min_fraction = settings.digits.apply(&mut value);
                } else {
                    let scale = |magnitude: i32| match settings.notation {
                        Notation::Engineering => magnitude.rem_euclid(3) - magnitude,
                        _ => -magnitude,
                    };
                    let (scaled, shown) = settings.digits.apply_scaled(&mut value, scale);
                    (power, min_fraction) = (-scaled, shown);
                }
                exponent.push("exponentSeparator", self.symbols.exponent);
                if power < 0 && settings.sign != SignDisplay::Never {
                    exponent.push("exponentMinusSign", self.symbols.minus);
                }
                for digit in power.unsigned_abs().to_string().bytes() {
                    let digit = self.digit(digit - b'0');
                    exponent.push("exponentInteger", digit.encode_utf8(&mut [0; 4]));
                }
            }
            Notation::CompactShort | Notation::CompactLong => {
                let mut whole = value.clone();
                let shown = settings.digits.apply(&mut whole);
                outer_plural = Some(plurals::cardinal(
                    settings.locale,
                    &operands(&whole, shown, 0),
                ));
                let words = Compact::new(settings);
                let scaled;
                if value.is_zero() {
                    (scaled, min_fraction) = (0, settings.digits.apply(&mut value));
                } else {
                    (scaled, min_fraction) =
                        settings.digits.apply_scaled(&mut value, |m| words.scale(m));
                }
                let magnitude = if value.is_zero() {
                    0
                } else {
                    value.magnitude()
                } - scaled;
                power = -scaled;
                compact = words.pattern(magnitude, &value, || {
                    plurals::cardinal(settings.locale, &operands(&value, min_fraction, 0))
                });
            }
        }
        let operands = operands(&value, min_fraction, power);
        let plural = outer_plural.unwrap_or_else(|| {
            if value.is_finite() && self.has_outer() {
                plurals::cardinal(settings.locale, &operands)
            } else {
                "other"
            }
        });
        let sign = settings.sign.of(&value);
        let (mut prefix, suffix, replaces);
        if compact.is_empty() {
            (prefix, suffix) = self.affixes(&self.pattern, sign, approximately, LITERAL);
            replaces = false;
        } else {
            let pattern = Pattern::new(compact);
            (prefix, suffix) = self.affixes(&pattern, sign, approximately, "compact");
            replaces = !pattern.positive.body.contains('0');
        }
        if replaces {
            prefix.extend(&suffix);
        }
        Prepared {
            number: self.digits(&value, min_fraction),
            exponent,
            prefix,
            suffix: if replaces { Text::default() } else { suffix },
            replaces,
            plural,
            value,
            operands,
        }
    }
}

impl Prepared {
    /// The digits and the exponent, with the pattern around them unless a range shares it.
    fn body(&self, with_affixes: bool) -> Text {
        let mut body = Text::default();
        if !self.replaces {
            body.extend(&self.number);
            body.extend(&self.exponent);
        }
        if with_affixes {
            surround(&self.prefix, &body, &self.suffix)
        } else {
            body
        }
    }

    fn same_pattern(&self, other: &Prepared) -> bool {
        (&self.prefix, &self.suffix, self.replaces)
            == (&other.prefix, &other.suffix, other.replaces)
    }
}

/// The space between letters of a currency and a digit, as in "USD 5" but not in "$5".
fn currency_space(
    currency: Option<(&'static str, char)>,
    number: Option<(&'static str, char)>,
) -> &'static str {
    let in_category = |c: char, category: &str| {
        lumen_common::unicode_props::lookup("General_Category", Some(category)).is_some_and(
            |ranges| {
                let c = u32::from(c);
                ranges
                    .iter()
                    .any(|&(first, last)| (first..=last).contains(&c))
            },
        )
    };
    match (currency, number) {
        (Some(("currency", c)), Some((_, digit)))
            if !in_category(c, "Symbol")
                && !in_category(c, "Separator")
                && in_category(digit, "Decimal_Number") =>
        {
            "\u{a0}"
        }
        _ => "",
    }
}

fn surround(prefix: &Text, body: &Text, suffix: &Text) -> Text {
    let mut text = prefix.clone();
    text.push(LITERAL, currency_space(prefix.last(), body.first()));
    text.extend(body);
    text.push(LITERAL, currency_space(suffix.first(), body.last()));
    text.extend(suffix);
    text
}

impl Settings {
    /// A plain number with up to three decimals.
    pub fn plain(locale: Locale, numbering: String) -> Settings {
        Settings {
            locale,
            numbering,
            style: Style::Decimal,
            notation: Notation::Standard,
            grouping: Grouping::Auto,
            sign: SignDisplay::Auto,
            digits: Digits {
                min_integer: 1,
                fraction: (0, 3),
                significant: (1, 21),
                rounding: Rounding::Fraction,
                increment: 1,
                mode: Mode::HalfUp,
                strip: false,
            },
        }
    }

    fn is_compact(&self) -> bool {
        matches!(
            self.notation,
            Notation::CompactShort | Notation::CompactLong
        )
    }

    /// The unit "percent" is written like a percentage, unless it is spelled out.
    fn shows_percent_sign(&self, unit: &str, width: char) -> bool {
        unit == "percent" && width != 'l' && !self.is_compact()
    }

    fn put_together(&self, value: &Decimal, approximately: bool) -> Text {
        let language = Language::of(self);
        let number = language.prepare(value, approximately);
        let body = number.body(true);
        let (outer, kind) = language.outer(number.plural);
        if outer.is_empty() {
            return body;
        }
        let mut text = Text::default();
        match outer.split_once("{0}") {
            Some((before, after)) => {
                text.push(kind, before);
                text.extend(&body);
                text.push(kind, after);
            }
            // Words such as "two hours" in one word do not show the number.
            None => text.push(kind, &outer),
        }
        text
    }

    pub fn format(&self, value: &Decimal) -> String {
        self.put_together(value, false).to_string()
    }

    pub fn format_to_parts(&self, value: &Decimal) -> Vec<Part> {
        to_parts([(Source::Shared, &self.put_together(value, false))])
    }

    /// The operands of the plural rules for the number as it is shown.
    pub fn operands(&self, value: &Decimal) -> Operands {
        Language::of(self).prepare(value, false).operands
    }

    fn range(&self, start: &Decimal, end: &Decimal) -> Vec<(Source, Text)> {
        let language = Language::of(self);
        let (first, second) = (language.prepare(start, false), language.prepare(end, false));
        let same = first.same_pattern(&second);
        if same && first.exponent == second.exponent && first.value == second.value {
            return vec![(Source::Shared, self.put_together(start, true))];
        }
        // What both have in common is written once, if it is more than a sign.
        let share = same && first.prefix.length() + first.suffix.length() > 1;
        let (a, b) = (first.body(!share), second.body(!share));
        let locale = self.locale;
        let mut pattern = locale.text(Topic::Numbers, &format!("{}/R", self.numbering));
        if pattern.is_empty() {
            pattern = locale
                .list(Topic::Numbers, "misc")
                .get(2)
                .copied()
                .unwrap_or("");
        }
        let between = pattern.trim_start_matches("{0}").trim_end_matches("{1}");
        let mut infix = String::from(between);
        if first.exponent.length() > 0
            || !share && first.prefix.length() + first.suffix.length() > 0
        {
            let is_space =
                |c: char| c == ' ' || c.is_ascii_whitespace() || c == '\u{200e}' || c == '\u{200f}';
            if !between.starts_with(is_space) {
                infix.insert(0, ' ');
            }
            if !between.ends_with(is_space) {
                infix.push(' ');
            }
        }
        let shared = |kind: &'static str, text: &str| {
            let mut piece = Text::default();
            piece.push(kind, text);
            (Source::Shared, piece)
        };
        let mut range = Vec::new();
        if share {
            let space = currency_space(first.prefix.last(), a.first());
            range.extend([
                (Source::Shared, first.prefix.clone()),
                shared(LITERAL, space),
            ]);
        }
        let last = b.last();
        range.extend([
            (Source::Start, a),
            shared(LITERAL, &infix),
            (Source::End, b),
        ]);
        if share {
            let space = currency_space(first.suffix.first(), last);
            range.extend([
                shared(LITERAL, space),
                (Source::Shared, first.suffix.clone()),
            ]);
        }
        let (outer, kind) = language.outer(plurals::of_range(locale, first.plural, second.plural));
        if !outer.is_empty() {
            match outer.split_once("{0}") {
                Some((before, after)) => {
                    range.insert(0, shared(kind, before));
                    range.push(shared(kind, after));
                }
                None => range = vec![shared(kind, &outer)],
            }
        }
        range
    }

    pub fn format_range(&self, start: &Decimal, end: &Decimal) -> String {
        self.range(start, end)
            .iter()
            .map(|(_, text)| text.to_string())
            .collect()
    }

    pub fn format_range_to_parts(&self, start: &Decimal, end: &Decimal) -> Vec<Part> {
        to_parts(
            self.range(start, end)
                .iter()
                .map(|(source, text)| (*source, text)),
        )
    }
}

/// The operands for a rounded number that is shown as `value * 10^power` with at least
/// `min_fraction` digits after the point.
fn operands(value: &Decimal, min_fraction: usize, power: i32) -> Operands {
    let shown = value.fraction_length().max(min_fraction) as i32;
    let mut full = value.clone();
    full.shift(power);
    let digits = |from: i32, to: i32| {
        (to..from)
            .rev()
            .fold(0u64, |sum, at| sum * 10 + u64::from(full.digit(at)))
    };
    // Like ICU: the last 18 digits of the whole part.
    let whole = digits(full.point.clamp(0, 18), 0);
    let visible = (shown - power).clamp(0, 18);
    let significant = (full.fraction_length() as i32).min(18);
    Operands {
        whole,
        visible: visible as u64,
        fraction: digits(0, -visible),
        trimmed: digits(0, -significant),
        exponent: u64::try_from(power).unwrap_or(0),
    }
}

/// The short forms of large numbers in a language.
struct Compact {
    /// By plural category (or "=1"), the patterns for 1000, 10,000 and so on.
    rows: Vec<(&'static str, Vec<&'static str>)>,
}

impl Compact {
    /// The powers of ten that there are patterns for.
    const FIRST: i32 = 3;
    const LAST: i32 = 14;

    fn new(settings: &Settings) -> Compact {
        let kind = match &settings.style {
            Style::Currency { display, .. } if *display != CurrencyDisplay::Name => 'c',
            _ if settings.notation == Notation::CompactLong => 'l',
            _ => 's',
        };
        let rows = |numbering: &str| {
            ["other", "zero", "one", "two", "few", "many", "=0", "=1"]
                .into_iter()
                .filter_map(|category| {
                    let key = format!("{numbering}/C{kind}/{category}");
                    let text = settings.locale.text(Topic::Numbers, &key);
                    (!text.is_empty()).then(|| (category, text.split(LIST).collect()))
                })
                .collect::<Vec<_>>()
        };
        let mut found = rows(&settings.numbering);
        if found.is_empty() {
            found = rows("latn");
        }
        Compact { rows: found }
    }

    fn at(&self, category: &str, magnitude: i32) -> &'static str {
        let at = (magnitude.min(Self::LAST) - Self::FIRST) as usize;
        self.rows
            .iter()
            .find(|(name, _)| *name == category)
            .and_then(|(_, row)| row.get(at))
            .copied()
            .unwrap_or("")
    }

    /// The power of ten to scale a number of a magnitude by: "00K" leaves two digits of five.
    fn scale(&self, magnitude: i32) -> i32 {
        if magnitude < Self::FIRST {
            return 0;
        }
        let magnitude = magnitude.min(Self::LAST);
        self.rows
            .iter()
            .map(|(category, _)| self.at(category, magnitude))
            .filter(|pattern| *pattern != "0")
            .map(|pattern| {
                let digits = pattern.trim_start_matches(|c| c != '0');
                digits.chars().take_while(|&c| c == '0').count() as i32
            })
            .find(|&zeros| zeros > 0)
            .map_or(0, |zeros| zeros - magnitude - 1)
    }

    /// The pattern for a scaled number that had a magnitude before; empty for the usual pattern.
    fn pattern(
        &self,
        magnitude: i32,
        value: &Decimal,
        plural: impl Fn() -> &'static str,
    ) -> &'static str {
        if magnitude < Self::FIRST {
            return "";
        }
        let exact = match value.digits.as_slice() {
            [] => self.at("=0", magnitude),
            [b'1'] if value.point == 1 => self.at("=1", magnitude),
            _ => "",
        };
        let pattern = [
            exact,
            self.at(plural(), magnitude),
            self.at("other", magnitude),
        ]
        .into_iter()
        .find(|pattern| !pattern.is_empty())
        .unwrap_or("");
        if pattern == "0" {
            ""
        } else {
            pattern
        }
    }
}

/// The pattern of a unit, or of one unit per another, for a plural category.
fn unit_pattern(locale: Locale, unit: &str, width: char, plural: &str) -> String {
    let entry = |unit: &str| {
        locale
            .text(Topic::Units, &format!("{unit}/{width}"))
            .split_once(LIST)
    };
    if let Some((_, forms)) = entry(unit) {
        return by_plural(forms, plural).to_string();
    }
    let Some((upper, lower)) = unit.split_once("-per-") else {
        return String::new();
    };
    let upper = entry(upper).map_or("", |(_, forms)| by_plural(forms, plural));
    let per = match entry(lower) {
        Some((per, _)) if !per.is_empty() => per.to_string(),
        Some((_, forms)) => {
            let lower = by_plural(forms, "one").replace("{0}", "");
            locale
                .text(Topic::Units, &format!("per/{width}"))
                .replace("{1}", lower.trim())
        }
        None => String::new(),
    };
    per.replace("{0}", upper)
}
