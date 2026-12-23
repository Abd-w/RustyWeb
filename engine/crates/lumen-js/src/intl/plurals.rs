//! Plural rules: which form of a word goes with a number ("1 day", "2 days").

use super::cldr::{section, Locale};

/// What the rules ask about a number as it is shown.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Operands {
    /// The whole part: `i`.
    pub whole: u64,
    /// The number of digits after the point: `v`.
    pub visible: u64,
    /// These digits as a number: `f`, and without zeros at the end: `t`.
    pub fraction: u64,
    pub trimmed: u64,
    /// The power of ten that a word stands for, 6 in "2 million": `e` or `c`.
    pub exponent: u64,
}

impl Operands {
    /// Whether one comparison such as `n%100=3..10` holds.
    fn matches(&self, condition: &str) -> bool {
        let Some((left, values)) = condition.split_once('=') else {
            return false;
        };
        let (left, equal) = match left.strip_suffix('!') {
            Some(left) => (left, false),
            None => (left, true),
        };
        let (operand, divisor) = match left.split_once('%') {
            Some((operand, divisor)) => (operand, divisor.parse().unwrap_or(1)),
            None => (left, u64::MAX),
        };
        let value = match operand {
            "v" => self.visible,
            "f" => self.fraction,
            "t" => self.trimmed,
            "e" | "c" => self.exponent,
            // The number itself is in none of the lists when it has decimals.
            "n" if self.trimmed != 0 => return !equal,
            _ => self.whole,
        } % divisor;
        let listed = values.split(',').any(|range| {
            let (first, last) = range.split_once("..").unwrap_or((range, range));
            match (first.parse::<u64>(), last.parse::<u64>()) {
                (Ok(first), Ok(last)) => (first..=last).contains(&value),
                _ => false,
            }
        });
        listed == equal
    }
}

/// The rest of the line for a locale in a section with `name,name...TAB rest` lines.
fn rules(section_name: &str, locale: Locale) -> &'static str {
    let mut name = locale.name;
    loop {
        if let Some(rules) = super::cldr::grouped(section_name, name) {
            return rules;
        }
        match name.rfind('-') {
            Some(end) => name = &name[..end],
            None => return "",
        }
    }
}

fn category(section_name: &str, locale: Locale, operands: &Operands) -> &'static str {
    rules(section_name, locale)
        .split(';')
        .filter_map(|rule| rule.split_once(':'))
        .find(|(_, conditions)| {
            conditions
                .split(" or ")
                .any(|all| all.split(" and ").all(|one| operands.matches(one)))
        })
        .map_or("other", |(category, _)| category)
}

/// The category for a quantity: "zero", "one", "two", "few", "many" or "other".
pub fn cardinal(locale: Locale, operands: &Operands) -> &'static str {
    category("cardinal", locale, operands)
}

/// The category for a position in an order (1st, 2nd).
pub fn ordinal(locale: Locale, operands: &Operands) -> &'static str {
    category("ordinal", locale, operands)
}

/// The categories that a language tells apart, in the order of its rules.
pub fn categories(locale: Locale, ordinal: bool) -> Vec<&'static str> {
    rules(if ordinal { "ordinal" } else { "cardinal" }, locale)
        .split(';')
        .filter_map(|rule| Some(rule.split_once(':')?.0))
        .chain(["other"])
        .collect()
}

/// The category for a range of quantities, from those of its two ends.
pub fn of_range(locale: Locale, start: &str, end: &str) -> &'static str {
    const CATEGORIES: [&str; 6] = ["zero", "one", "two", "few", "many", "other"];
    let number = |category: &str| CATEGORIES.iter().position(|c| *c == category).unwrap_or(5);
    let (start, last) = (number(start), number(end));
    let ranges = section("ranges").lines().find_map(|line| {
        let (names, ranges) = line.split_once('\t')?;
        names
            .split(',')
            .any(|n| n == locale.language())
            .then_some(ranges)
    });
    ranges
        .into_iter()
        .flat_map(|ranges| ranges.split(' '))
        .find_map(|range| match range.as_bytes() {
            [a, b, result] if usize::from(a - b'0') == start && usize::from(b - b'0') == last => {
                CATEGORIES.get(usize::from(result - b'0')).copied()
            }
            _ => None,
        })
        .unwrap_or("other")
}
