//! The names of time zones in every language: "Eastern Standard Time", "GMT-5", "New York Time".
//! Follows ICU's `TimeZoneFormat` and `TimeZoneGenericNames`.
//!
//! CLDR names few zones themselves. Most share the names of a *metazone*, a group of zones that keep
//! the same time ("America_Eastern"); which one a zone belongs to changes over the years.

use super::cldr::{self, Locale, Topic};
use super::patterns::fill;
use lumen_common::local_tz::{zone_index, zone_offset_uncached};

/// How to show a zone, from the `timeZoneName` option.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Style {
    Short,
    Long,
    ShortOffset,
    LongOffset,
    ShortGeneric,
    LongGeneric,
}

// The order of the names in the data.
const STANDARD: usize = 0;
const DAYLIGHT: usize = 1;
const GENERIC: usize = 2;
const SHORT: usize = 3;

/// How far from a change of the clock a zone counts as one that has daylight saving time.
const DST_CHECK_RANGE: i64 = 184 * 86_400;

/// The name of a zone at a time in seconds since 1970. `digits` turns a number into the locale's digits.
pub fn name(
    locale: Locale,
    zone: &str,
    seconds: i64,
    style: Style,
    digits: &dyn Fn(&str) -> String,
) -> String {
    let (offset, daylight) = offset_at(zone, seconds);
    // A zone that is no offset at all is known by a name.
    let id = Zone::new(if fixed_offset(zone) == Some(0) {
        "Etc/GMT"
    } else {
        zone
    });
    let name = match (style, &id) {
        (Style::Short | Style::Long, Some(id)) => {
            let which = if daylight != 0 { DAYLIGHT } else { STANDARD };
            let first = if style == Style::Short { SHORT } else { 0 };
            id.display_name(locale, which + first, seconds)
        }
        (Style::ShortGeneric | Style::LongGeneric, Some(id)) => {
            let first = if style == Style::ShortGeneric {
                SHORT
            } else {
                0
            };
            id.generic_name(locale, first, seconds, offset, daylight)
        }
        _ => String::new(),
    };
    if name.is_empty() {
        let short = matches!(
            style,
            Style::Short | Style::ShortGeneric | Style::ShortOffset
        );
        return gmt_offset(locale, offset, short, digits);
    }
    name
}

/// "GMT-05:00", or the short form "GMT-5".
fn gmt_offset(locale: Locale, offset: i32, short: bool, digits: &dyn Fn(&str) -> String) -> String {
    let formats = locale.list(Topic::TimeZones, "fmt");
    let (positive, negative) = formats[0].split_once(';').unwrap_or(("+HH:mm", "-HH:mm"));
    let pattern = if offset < 0 { negative } else { positive };
    let offset = offset.unsigned_abs();
    let (hours, minutes, seconds) = (offset / 3600, offset / 60 % 60, offset % 60);
    let separator = pattern
        .split_once('H')
        .and_then(|p| p.1.trim_start_matches('H').split_once('m'))
        .map_or(":", |p| p.0);
    let mut text = String::new();
    let mut rest = pattern;
    while let Some(c) = rest.chars().next() {
        let run = rest.len() - rest.trim_start_matches(c).len();
        match c {
            'H' if short => text += &digits(&hours.to_string()),
            'H' => text += &digits(&format!("{hours:02}")),
            'm' => {
                if short && minutes == 0 && seconds == 0 {
                    // Without minutes the separator goes too, and what follows.
                    text.truncate(text.len() - separator.len());
                    break;
                } else {
                    text += &digits(&format!("{minutes:02}"));
                    if seconds != 0 {
                        text += separator;
                        text += &digits(&format!("{seconds:02}"));
                    }
                }
            }
            _ => text.push_str(&rest[..run]),
        }
        rest = &rest[run..];
    }
    fill(formats.get(1).unwrap_or(&"GMT{0}"), &[&text])
}

/// A zone that CLDR knows.
struct Zone {
    id: &'static str,
    region: &'static str,
    /// The zone is the only or the main one of its region.
    main: bool,
}

impl Zone {
    fn new(name: &str) -> Option<Zone> {
        let mut parts = cldr::line_of("zoneRegions", name)?.split('\t');
        let region = parts.next()?;
        let id = match parts.next() {
            Some(id) => id,
            None => cldr::section("zoneRegions")
                .lines()
                .find_map(|l| l.split('\t').next().filter(|n| *n == name))?,
        };
        Some(Zone {
            id,
            region: region.trim_end_matches('*'),
            main: region.ends_with('*'),
        })
    }

    /// The metazone at a time.
    fn metazone(&self, seconds: i64) -> Option<&'static str> {
        let minutes = seconds.div_euclid(60);
        for period in cldr::line_of("metazones", self.id)?.split(',') {
            let (name, until) = match period.split_once(' ') {
                Some((name, until)) => (name, until.parse().unwrap_or(i64::MAX)),
                None => (period, i64::MAX),
            };
            if minutes < until {
                return Some(name).filter(|n| *n != "-");
            }
        }
        None
    }

    fn own_name(&self, locale: Locale, which: usize) -> &'static str {
        let names = locale.text(Topic::TimeZones, &format!("z/{}", self.id));
        names.split(cldr::LIST).nth(1 + which).unwrap_or("")
    }

    /// A standard or daylight name: the zone's own, else its metazone's.
    fn display_name(&self, locale: Locale, which: usize, seconds: i64) -> String {
        let own = self.own_name(locale, which);
        if !own.is_empty() {
            return own.to_string();
        }
        self.metazone(seconds)
            .map_or("", |m| metazone_name(locale, m, which))
            .to_string()
    }

    fn generic_name(
        &self,
        locale: Locale,
        first: usize,
        seconds: i64,
        offset: i32,
        daylight: i32,
    ) -> String {
        let own = self.own_name(locale, first + GENERIC);
        if !own.is_empty() {
            return own.to_string();
        }
        if let Some(metazone) = self.metazone(seconds) {
            let generic = metazone_name(locale, metazone, first + GENERIC);
            // Where the clock doesn't change around that time, the standard name says more.
            if daylight == 0 && !changes_nearby(self.id, seconds) {
                let standard = self.display_name(locale, first + STANDARD, seconds);
                if !standard.is_empty() && standard.to_lowercase() != generic.to_lowercase() {
                    return standard;
                }
            }
            if !generic.is_empty() {
                let golden = golden_zone(metazone, &locale.region());
                return match golden {
                    Some(golden)
                        if golden != self.id
                            && offset_at(golden, seconds) != (offset, daylight) =>
                    {
                        self.with_place(locale, metazone, generic)
                    }
                    _ => generic.to_string(),
                };
            }
        }
        self.location_name(locale)
    }

    /// A metazone's name with the place, for a zone that now has another time than the rest of the
    /// metazone.
    fn with_place(&self, locale: Locale, metazone: &str, name: &str) -> String {
        let place = if self.region != "001" && golden_zone(metazone, self.region) == Some(self.id) {
            region_name(locale, self.region)
        } else {
            let city = self.city(locale);
            if city.is_empty() {
                self.id.to_string()
            } else {
                city
            }
        };
        let formats = locale.list(Topic::TimeZones, "fmt");
        fill(formats.get(4).unwrap_or(&"{1} ({0})"), &[&place, name])
    }

    /// "New York Time", or with the country for its only or main zone.
    fn location_name(&self, locale: Locale) -> String {
        if self.region == "001" {
            return String::new();
        }
        let place = if self.main {
            region_name(locale, self.region)
        } else {
            self.city(locale)
        };
        let formats = locale.list(Topic::TimeZones, "fmt");
        fill(formats.get(3).unwrap_or(&"{0}"), &[&place])
    }

    /// The city that the zone is named after.
    fn city(&self, locale: Locale) -> String {
        let names = locale.text(Topic::TimeZones, &format!("z/{}", self.id));
        let city = names.split(cldr::LIST).next().unwrap_or("");
        if !city.is_empty() {
            return city.to_string();
        }
        match self.id.rsplit_once('/') {
            Some((area, city)) if area != "Etc" => city.replace('_', " "),
            _ => String::new(),
        }
    }
}

fn region_name(locale: Locale, region: &str) -> String {
    let name = locale.text(Topic::TimeZones, &format!("r/{region}"));
    if name.is_empty() { region } else { name }.to_string()
}

fn metazone_name(locale: Locale, metazone: &str, which: usize) -> &'static str {
    locale
        .text(Topic::TimeZones, &format!("m/{metazone}"))
        .split(cldr::LIST)
        .nth(which)
        .unwrap_or("")
}

/// The zone that stands for a metazone in a region.
fn golden_zone(metazone: &str, region: &str) -> Option<&'static str> {
    let zones = cldr::line_of("goldenZones", metazone)?;
    let of = |region: &str| {
        zones
            .split(',')
            .filter_map(|z| z.split_once('='))
            .find(|z| z.0 == region)
            .map(|z| z.1)
    };
    of(region).or_else(|| of("001"))
}

/// The offset of a zone from UTC in seconds, and how much of it is daylight saving.
///
/// The time zone table has the offsets only. A period counts as daylight saving time when the clock was
/// put forward at its start and back at its end, within a year.
fn offset_at(zone: &str, seconds: i64) -> (i32, i32) {
    if let Some(offset) = fixed_offset(zone) {
        return (offset, 0);
    }
    let Some((name, index)) = crate::tz::canonicalize(zone).and_then(|n| Some((n, zone_index(n)?)))
    else {
        return (0, 0);
    };
    let offset = zone_offset_uncached(index, seconds);
    let seconds = tabled(seconds);
    let start = crate::tz::next_transition(name, seconds + 1, false);
    let end = crate::tz::next_transition(name, seconds, true);
    let daylight = match (start, end) {
        (Some(start), Some(end)) if end - start < 340 * 86_400 => {
            let before = zone_offset_uncached(index, start - 1);
            let after = zone_offset_uncached(index, end);
            (offset - before.max(after)).max(0)
        }
        _ => 0,
    };
    (offset, daylight)
}

/// A time that the time zone table covers, with the same calendar, for one that is past its end.
fn tabled(seconds: i64) -> i64 {
    const LAST: i64 = 2_082_758_400; // 2036-01-01
    const CYCLE: i64 = 28 * 1461 / 4 * 86_400;
    if seconds < LAST {
        seconds
    } else {
        seconds - ((seconds - LAST) / CYCLE + 1) * CYCLE
    }
}

/// Whether a zone has daylight saving time within half a year of a time.
fn changes_nearby(zone: &str, seconds: i64) -> bool {
    let Some(name) = crate::tz::canonicalize(zone) else {
        return false;
    };
    let seconds = tabled(seconds);
    let before = crate::tz::next_transition(name, seconds + 1, false)
        .is_some_and(|t| seconds - t < DST_CHECK_RANGE && offset_at(name, t - 1).1 != 0);
    let after = crate::tz::next_transition(name, seconds, true)
        .is_some_and(|t| t - seconds < DST_CHECK_RANGE && offset_at(name, t).1 != 0);
    before || after
}

/// The offset in seconds of a zone given as one ("+05:30").
pub fn fixed_offset(zone: &str) -> Option<i32> {
    let sign = match zone.as_bytes().first()? {
        b'+' => 1,
        b'-' => -1,
        _ => return None,
    };
    let mut parts = zone[1..].split(':').map(|p| p.parse::<i32>().unwrap_or(0));
    let mut next = || parts.next().unwrap_or(0);
    Some(sign * (next() * 3600 + next() * 60 + next()))
}
