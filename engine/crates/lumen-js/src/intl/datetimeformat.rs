//! `Intl.DateTimeFormat`: the options, and which patterns they lead to. The writing itself is in
//! `dateformat` and `interval`.

use super::cldr::{self, Locale};
use super::dateformat::{Context, Moment, Part};
use super::interval::{IntervalFormat, Source};
use super::patterns::{fill, skeleton_of, tokens, without_numbering, Generator, Token};
use super::service::{
    brand_slot, get_option, install_supported_locales, instance_proto, is_supported_nu,
    read_locale_matcher, resolve_locale,
};
use super::{ab, arg, canonicalize_locale_list, coerce_options, make_service};
use crate::interpreter::Interp;
use crate::value::{set_builtin, set_data, Gc, Value};

use lumen_common::civil::days_from_civil;

/// The epoch-milliseconds a Temporal value formats at (ISO calendar, UTC).
fn temporal_to_ms(t: &crate::temporal::Temporal) -> f64 {
    use crate::temporal::Temporal as T;
    let date_ms = |d: &crate::temporal::IsoDate| {
        days_from_civil(d.year, d.month as i64, d.day as i64) as f64 * 86_400_000.0
    };
    let time_ms = |t: &crate::temporal::IsoTime| {
        (t.hour as f64) * 3_600_000.0
            + (t.minute as f64) * 60_000.0
            + (t.second as f64) * 1000.0
            + (t.ms as f64)
    };
    match t {
        T::Date(d) | T::YearMonth(d) | T::MonthDay(d) => date_ms(d),
        T::DateTime(d, tm) => date_ms(d) + time_ms(tm),
        T::Time(tm) => time_ms(tm),
        T::Instant(ns) => (*ns / 1_000_000) as f64,
        // A ZonedDateTime formats at its *local* wall-clock time (epoch + offset), since our
        // DateTimeFormat renders components in UTC.
        T::Zoned {
            epoch_ns,
            offset_ns,
            ..
        } => ((*epoch_ns + *offset_ns as i128) / 1_000_000) as f64,
        T::Duration(_) => 0.0,
    }
}

pub fn install(it: &mut Interp, ns: &Gc) {
    let (ctor, proto) = make_service(it, ns, "DateTimeFormat", 0, construct);
    install_supported_locales(it, &ctor);
    it.def_method(&proto, "formatToParts", 1, |i, this, a| {
        let o = brand_slot(i, &this, "__dtf")?;
        let (ms, kind) = dtf_ms_kind(i, &o, &arg(a, 0))?;
        let format = Format::of(&o);
        let pattern = pattern_for(i, &format, kind)?;
        let parts = format.context.format(&pattern, &format.moment(ms, kind));
        let parts = parts
            .into_iter()
            .map(|(kind, text)| part_object(i, (kind, with_plain_space(&text)), None))
            .collect();
        Ok(i.make_array(parts))
    });
    it.def_method(&proto, "resolvedOptions", 0, resolved_options);
    it.def_method(&proto, "formatRange", 2, |i, this, a| {
        let o = brand_slot(i, &this, "__dtf")?;
        let parts = range_parts(i, &o, &arg(a, 0), &arg(a, 1))?;
        let single = parts.iter().all(|p| p.1 == Source::Shared);
        let text: String = parts.into_iter().map(|((_, text), _)| text).collect();
        Ok(Value::from_string(if single {
            with_plain_space(&text)
        } else {
            text
        }))
    });
    it.def_method(&proto, "formatRangeToParts", 2, |i, this, a| {
        let o = brand_slot(i, &this, "__dtf")?;
        let parts = range_parts(i, &o, &arg(a, 0), &arg(a, 1))?;
        let single = parts.iter().all(|p| p.1 == Source::Shared);
        let parts = parts
            .into_iter()
            .map(|((kind, text), source)| {
                let text = if single {
                    with_plain_space(&text)
                } else {
                    text
                };
                part_object(i, (kind, text), Some(source))
            })
            .collect();
        Ok(i.make_array(parts))
    });
    install_format_getter(it, &proto);
}

fn part_object(i: &mut Interp, (kind, text): Part, source: Option<Source>) -> Value {
    let part = i.new_object();
    set_data(&part, "type", Value::str(kind));
    set_data(&part, "value", Value::from_string(text));
    if let Some(source) = source {
        let source = match source {
            Source::Shared => "shared",
            Source::Start => "startRange",
            Source::End => "endRange",
        };
        set_data(&part, "source", Value::str(source));
    }
    Value::Obj(part)
}

fn range_parts(
    i: &mut Interp,
    o: &Gc,
    start: &Value,
    end: &Value,
) -> Result<Vec<(Part, Source)>, Value> {
    let (start, end, kind) = range_dates(i, o, start, end)?;
    let format = Format::of(o);
    let pattern = pattern_for(i, &format, kind)?;
    let (start, end) = (format.moment(start, kind), format.moment(end, kind));
    let hour = format.shown_cycle.map(hour_letter).or(format.locale_hour);
    let context = &format.context;
    let patterns = Generator::get(context.locale, &context.calendar, hour, true);
    let decimal = context.locale.symbols(&context.numbering).decimal;
    let skeleton = skeleton_of(without_numbering(&pattern));
    let range = IntervalFormat::new(context, &patterns, decimal, &skeleton).format(&start, &end);
    Ok(range.unwrap_or_else(|| {
        let parts = context.format(&pattern, &start);
        parts.into_iter().map(|p| (p, Source::Shared)).collect()
    }))
}

/// Resolve both range endpoints (numbers or Temporal objects) to epoch-ms + kind. The two endpoints
/// must be the same kind; NaN or start > end throws.
fn range_dates(i: &mut Interp, o: &Gc, a: &Value, b: &Value) -> Result<(f64, f64, u8), Value> {
    if matches!(a, Value::Undefined) || matches!(b, Value::Undefined) {
        return Err(i.make_error("TypeError", "formatRange requires two dates"));
    }
    // ToDateTimeFormattable each endpoint IN ORDER: a Temporal value keeps its type, a non-Temporal
    // is ToNumber-coerced now (its valueOf side-effects must run before the kind-mismatch check).
    let ta = range_type_tag(i, a);
    let na = if ta == 0 {
        Some(ab(i.to_number(a))?)
    } else {
        None
    };
    let tb = range_type_tag(i, b);
    let nb = if tb == 0 {
        Some(ab(i.to_number(b))?)
    } else {
        None
    };
    // Two Temporal endpoints must share a calendar (RangeError otherwise).
    let cal_of = |i: &Interp, v: &Value| -> Option<String> {
        let ptr = Gc::as_ptr(v.as_obj()?) as usize;
        if i.temporal.contains_key(&ptr) {
            Some(
                i.temporal_cal
                    .get(&ptr)
                    .map(|c| c.to_string())
                    .unwrap_or_else(|| "iso8601".to_string()),
            )
        } else {
            None
        }
    };
    if let (Some(ca), Some(cb)) = (cal_of(i, a), cal_of(i, b)) {
        if ca != cb {
            return Err(i.make_error(
                "RangeError",
                "formatRange endpoints have different calendars",
            ));
        }
    }
    // The two endpoints must be the same type (checked AFTER coercion, before TimeClip).
    if ta != tb {
        return Err(i.make_error("TypeError", "formatRange endpoints must be the same type"));
    }
    // TimeClip a coerced number; a Temporal reads its own fields (no re-coercion).
    let resolve = |i: &mut Interp, v: &Value, n: Option<f64>| -> Result<(f64, u8), Value> {
        match n {
            Some(x) => {
                if !x.is_finite() || x.abs() > 8.64e15 {
                    return Err(i.make_error("RangeError", "Invalid time value"));
                }
                Ok((x.trunc() + 0.0, 0))
            }
            None => dtf_ms_kind(i, o, v),
        }
    };
    let (s, _) = resolve(i, a, na)?;
    let (e, ks) = resolve(i, b, nb)?;
    Ok((s, e, ks))
}

/// A type discriminant for formatRange: 0 = non-Temporal (number/Date), else the Temporal variant.
fn range_type_tag(i: &Interp, v: &Value) -> u8 {
    use crate::temporal::Temporal as T;
    if let Some(o) = v.as_obj() {
        if let Some(t) = i.temporal.get(&(Gc::as_ptr(o) as usize)) {
            return match t {
                T::Date(_) => 1,
                T::Time(_) => 2,
                T::DateTime(..) => 3,
                T::YearMonth(_) => 4,
                T::MonthDay(_) => 5,
                T::Instant(_) => 6,
                T::Zoned { .. } => 7,
                T::Duration(_) => 8,
            };
        }
    }
    0
}

fn install_format_getter(it: &mut Interp, proto: &Gc) {
    let g = it.make_native("get format", 0, |i, this, _| {
        let o = crate::intl::brand_slot_legacy(i, &this, "__dtf", "Intl.DateTimeFormat")?;
        if let Some(f) = o.borrow().props.get("__dtf_bound").map(|p| p.value()) {
            return Ok(f);
        }
        let f = i.make_native("", 1, |i, that, a| do_format(i, &that, &arg(a, 0)));
        let bound = crate::intl::numberformat::bind_this(i, Value::Obj(f), Value::Obj(o.clone()));
        set_builtin(&o, "__dtf_bound", bound.clone());
        Ok(bound)
    });
    proto.borrow_mut().props.insert(
        "format",
        crate::value::Property::accessor_prop(Some(Value::Obj(g)), None, false, true),
    );
}

/// A Unicode key type identifier: one or more "-"-joined 3..8 alnum subtags.
fn valid_type_id(s: &str) -> bool {
    !s.is_empty()
        && s.split('-')
            .all(|p| p.len() >= 3 && p.len() <= 8 && p.bytes().all(|b| b.is_ascii_alphanumeric()))
}

fn construct(i: &mut Interp, t: Value, a: &[Value]) -> Result<Value, Value> {
    // Legacy service: callable without `new` (returns a fresh instance either way).
    let requested = canonicalize_locale_list(i, &arg(a, 0))?;
    let options = coerce_options(i, &arg(a, 1))?;
    read_locale_matcher(i, &options)?;

    // Spec option read order: calendar, numberingSystem, hour12, hourCycle, timeZone, then the
    // component options, then formatMatcher, dateStyle, timeStyle.
    let calendar = get_option(i, &options, "calendar", &[], None)?.map(|c| {
        // A deprecated calendar id canonicalizes (e.g. ethiopic-amete-alem -> ethioaa).
        let lc = c.to_lowercase();
        crate::intl::tags::canonical_ca(&lc).unwrap_or(lc)
    });
    if let Some(c) = &calendar {
        if !valid_type_id(c) {
            return Err(i.make_error("RangeError", format!("invalid calendar: {c}")));
        }
    }
    // "islamic"/"islamic-rgsa" are not directly available; fall back to a concrete Islamic calendar.
    // Deprecated islamic ids fall back to islamic-civil; any calendar not in AvailableCalendars
    // (a not-yet-supported one like "bangla") falls back to gregory.
    const AVAILABLE_CALENDARS: [&str; 17] = [
        "buddhist",
        "chinese",
        "coptic",
        "dangi",
        "ethioaa",
        "ethiopic",
        "gregory",
        "hebrew",
        "indian",
        "islamic-civil",
        "islamic-tbla",
        "islamic-umalqura",
        "iso8601",
        "japanese",
        "persian",
        "roc",
        "islamicc",
    ];
    // Resolve a calendar VALUE: islamic/islamic-rgsa → islamic-civil, an available id is kept, any
    // other (unsupported) value is None so it is ignored (the -u-ca extension, then gregory, apply).
    let resolve_cal = |c: &str| -> Option<String> {
        if c == "islamic" || c == "islamic-rgsa" {
            Some("islamic-civil".to_string())
        } else if AVAILABLE_CALENDARS.contains(&c) {
            Some(c.to_string())
        } else {
            None
        }
    };
    let calendar = calendar.and_then(|c| resolve_cal(&c));
    let numbering = get_option(i, &options, "numberingSystem", &[], None)?;
    if let Some(ns) = &numbering {
        if !valid_type_id(ns) {
            return Err(i.make_error("RangeError", format!("invalid numberingSystem: {ns}")));
        }
    }
    let hour12 = {
        let v = ab(i.get_member(&options, "hour12"))?;
        if matches!(v, Value::Undefined) {
            None
        } else {
            Some(i.to_boolean(&v))
        }
    };
    let hour_cycle = get_option(
        i,
        &options,
        "hourCycle",
        &["h11", "h12", "h23", "h24"],
        None,
    )?;
    let time_zone = {
        let v = ab(i.get_member(&options, "timeZone"))?;
        if matches!(v, Value::Undefined) {
            crate::local_tz::id().to_string()
        } else {
            let raw = ab(i.to_string(&v))?.to_string();
            match canonicalize_time_zone(&raw) {
                Some(tz) => tz,
                None => return Err(i.make_error("RangeError", format!("invalid time zone: {raw}"))),
            }
        }
    };

    let weekday = get_option(i, &options, "weekday", &["narrow", "short", "long"], None)?;
    let era = get_option(i, &options, "era", &["narrow", "short", "long"], None)?;
    let year = get_option(i, &options, "year", &["2-digit", "numeric"], None)?;
    let month = get_option(
        i,
        &options,
        "month",
        &["2-digit", "numeric", "narrow", "short", "long"],
        None,
    )?;
    let day = get_option(i, &options, "day", &["2-digit", "numeric"], None)?;
    let day_period = get_option(i, &options, "dayPeriod", &["narrow", "short", "long"], None)?;
    let hour = get_option(i, &options, "hour", &["2-digit", "numeric"], None)?;
    let minute = get_option(i, &options, "minute", &["2-digit", "numeric"], None)?;
    let second = get_option(i, &options, "second", &["2-digit", "numeric"], None)?;
    let frac_sec = {
        let v = ab(i.get_member(&options, "fractionalSecondDigits"))?;
        if matches!(v, Value::Undefined) {
            None
        } else {
            // GetNumberOption(1, 3): reject NaN/out-of-range, otherwise floor into [1,3].
            let n = ab(i.to_number(&v))?;
            if n.is_nan() || !(1.0..=3.0).contains(&n) {
                return Err(i.make_error("RangeError", "fractionalSecondDigits out of range"));
            }
            Some(n.floor() as u32)
        }
    };
    let tz_name = get_option(
        i,
        &options,
        "timeZoneName",
        &[
            "short",
            "long",
            "shortOffset",
            "longOffset",
            "shortGeneric",
            "longGeneric",
        ],
        None,
    )?;
    let _format_matcher = get_option(
        i,
        &options,
        "formatMatcher",
        &["basic", "best fit"],
        Some("best fit"),
    )?;
    let date_style = get_option(
        i,
        &options,
        "dateStyle",
        &["full", "long", "medium", "short"],
        None,
    )?;
    let time_style = get_option(
        i,
        &options,
        "timeStyle",
        &["full", "long", "medium", "short"],
        None,
    )?;

    // A dateStyle/timeStyle may not be combined with explicit component options.
    let has_components = weekday.is_some()
        || era.is_some()
        || year.is_some()
        || month.is_some()
        || day.is_some()
        || day_period.is_some()
        || hour.is_some()
        || minute.is_some()
        || second.is_some()
        || frac_sec.is_some()
        || tz_name.is_some();
    if (date_style.is_some() || time_style.is_some()) && has_components {
        return Err(i.make_error(
            "TypeError",
            "dateStyle/timeStyle cannot be combined with explicit date-time components",
        ));
    }

    // era and timeZoneName do not count toward ToDateTimeOptions' needDefaults check (only the date
    // and time components do), so a formatter with only `era` still gets the default date components.
    let has_explicit = weekday.is_some()
        || year.is_some()
        || month.is_some()
        || day.is_some()
        || hour.is_some()
        || minute.is_some()
        || second.is_some()
        || day_period.is_some()
        || frac_sec.is_some();
    let resolved = resolve_locale(i, &requested, &["ca", "nu", "hc"]);
    let locale = resolved.data;
    let keyword = |name: &str| {
        let found = resolved.keywords.iter().find(|(k, _)| k == name);
        found.map(|(_, v)| v.to_lowercase())
    };
    // Each of these comes from the option, else from the locale tag, else from the locale's data. The
    // resolved locale keeps the key of the tag unless an option overrides it.
    let numbering = numbering.filter(|n| is_supported_nu(n));
    let tag_numbering = keyword("nu").filter(|n| is_supported_nu(n));
    let tag_calendar =
        keyword("ca").and_then(|c| resolve_cal(&crate::intl::tags::canonical_ca(&c).unwrap_or(c)));
    let tag_cycle = keyword("hc").filter(|h| matches!(h.as_str(), "h11" | "h12" | "h23" | "h24"));
    let kept = |tag: &Option<String>, option: &Option<String>| {
        tag.clone()
            .filter(|tag| option.as_ref().is_none_or(|option| option == tag))
    };
    let mut resolved_locale = resolved.locale.clone();
    let mut extension = String::new();
    if let Some(ca) = kept(&tag_calendar, &calendar) {
        extension += &format!("-ca-{ca}");
    }
    if let Some(hc) = kept(&tag_cycle, &hour_cycle).filter(|_| hour12.is_none()) {
        extension += &format!("-hc-{hc}");
    }
    if let Some(nu) = kept(&tag_numbering, &numbering) {
        extension += &format!("-nu-{nu}");
    }
    if !extension.is_empty() {
        resolved_locale += &format!("-u{extension}");
    }
    let calendar = calendar
        .or(tag_calendar)
        .unwrap_or_else(|| cldr::preferred_calendar(&locale.region()).to_string());
    let numbering = numbering
        .or(tag_numbering)
        .unwrap_or_else(|| locale.numbering().to_string());

    let locale_hour = tag_cycle.as_deref().map(hour_letter);
    let patterns = Generator::get(locale, &calendar, locale_hour, true);
    let default_cycle = match patterns.hour {
        'K' => "h11",
        'h' => "h12",
        'k' => "h24",
        _ => "h23",
    };
    let cycle = match hour12 {
        Some(true) if matches!(default_cycle, "h11" | "h12") => default_cycle.to_string(),
        Some(true) if locale.region() == "JP" => "h11".to_string(),
        Some(true) => "h12".to_string(),
        Some(false) if matches!(default_cycle, "h23" | "h24") => default_cycle.to_string(),
        Some(false) => "h23".to_string(),
        None => hour_cycle
            .or(tag_cycle.clone())
            .unwrap_or_else(|| default_cycle.to_string()),
    };

    let styled = date_style.is_some() || time_style.is_some();
    let mut skeleton = String::new();
    let mut add = |option: &Option<String>, texts: &[(&str, &str)]| {
        let found = texts.iter().find(|t| Some(t.0) == option.as_deref());
        skeleton += found.map_or("", |t| t.1);
    };
    let hour_letter = hour_letter(&cycle);
    add(
        &weekday,
        &[("narrow", "EEEEE"), ("long", "EEEE"), ("short", "EEE")],
    );
    add(
        &era,
        &[("narrow", "GGGGG"), ("long", "GGGG"), ("short", "GGG")],
    );
    add(&year, &[("2-digit", "yy"), ("numeric", "y")]);
    const MONTHS: [(&str, &str); 5] = [
        ("narrow", "MMMMM"),
        ("long", "MMMM"),
        ("short", "MMM"),
        ("2-digit", "MM"),
        ("numeric", "M"),
    ];
    add(&month, &MONTHS);
    add(&day, &[("2-digit", "dd"), ("numeric", "d")]);
    add(
        &day_period,
        &[("narrow", "BBBBB"), ("long", "BBBB"), ("short", "B")],
    );
    let hours = [hour_letter, hour_letter].iter().collect::<String>();
    add(&hour, &[("2-digit", &hours), ("numeric", &hours[1..])]);
    add(&minute, &[("2-digit", "mm"), ("numeric", "m")]);
    add(&second, &[("2-digit", "ss"), ("numeric", "s")]);
    add(
        &frac_sec.map(|n| n.to_string()),
        &[("1", "S"), ("2", "SS"), ("3", "SSS")],
    );
    const ZONES: [(&str, &str); 6] = [
        ("long", "zzzz"),
        ("short", "z"),
        ("longOffset", "OOOO"),
        ("shortOffset", "O"),
        ("longGeneric", "vvvv"),
        ("shortGeneric", "v"),
    ];
    add(&tz_name, &ZONES);

    let shown_cycle = (hour.is_some() || time_style.is_some()).then(|| cycle.clone());
    let mut format = Format {
        context: Context {
            locale,
            calendar,
            numbering,
            zone: time_zone,
        },
        pattern: String::new(),
        skeleton,
        date_style,
        time_style,
        cycle: static_cycle(&cycle),
        shown_cycle: shown_cycle.as_deref().map(static_cycle),
        locale_hour,
    };
    format.pattern = if styled {
        format.style_pattern(format.date_style.as_deref(), format.time_style.as_deref())
    } else if has_explicit {
        format.best(&format.skeleton, format.shown_cycle, true)
    } else {
        format.best(&format!("{}yMd", format.skeleton), format.shown_cycle, true)
    };

    let obj = i.new_object();
    if let Some(proto) = instance_proto(i, "Intl.DateTimeFormat")? {
        obj.borrow_mut().proto = Some(proto);
    }
    set_builtin(&obj, "__dtf", Value::Bool(true));
    set_builtin(&obj, "__dtf_locale", Value::from_string(resolved_locale));
    format.store(&obj);
    // Legacy "ChainDateTimeFormat": called without `new` on an object inheriting from
    // %DateTimeFormat.prototype%, the fresh instance is stored ON that object under the realm's
    // [[FallbackSymbol]] and the object itself is returned.
    if !i.flags.constructing {
        if let Some(chained) = crate::intl::legacy_chain(i, &t, "Intl.DateTimeFormat", &obj) {
            return Ok(chained);
        }
    }
    Ok(Value::Obj(obj))
}

fn static_cycle(cycle: &str) -> &'static str {
    match cycle {
        "h11" => "h11",
        "h12" => "h12",
        "h24" => "h24",
        _ => "h23",
    }
}

/// The letter of the hour in patterns.
fn hour_letter(cycle: &str) -> char {
    match cycle {
        "h11" => 'K',
        "h12" => 'h',
        "h24" => 'k',
        _ => 'H',
    }
}

/// What a formatter resolved to.
struct Format {
    context: Context,
    pattern: String,
    /// The fields asked for in the options.
    skeleton: String,
    date_style: Option<String>,
    time_style: Option<String>,
    cycle: &'static str,
    /// The hour cycle, if an hour was asked for.
    shown_cycle: Option<&'static str>,
    /// The hour letter from the "hc" key of the locale tag.
    locale_hour: Option<char>,
}

impl Format {
    /// Keeps it in the hidden properties of a formatter.
    fn store(self, o: &Gc) {
        let put = |key: &'static str, value: String| {
            set_builtin(o, key, Value::from_string(value));
        };
        put("__dtf_data", self.context.locale.name.to_string());
        put("__dtf_ca", self.context.calendar);
        put("__dtf_nu", self.context.numbering);
        put("__dtf_tz", self.context.zone);
        put("__dtf_pattern", self.pattern);
        put("__dtf_skeleton", self.skeleton);
        put("__dtf_cycle", self.cycle.to_string());
        if let Some(cycle) = self.shown_cycle {
            put("__dtf_showncycle", cycle.to_string());
        }
        if let Some(hour) = self.locale_hour {
            put("__dtf_localehour", hour.to_string());
        }
        if let Some(style) = self.date_style {
            put("__dtf_datestyle", style);
        }
        if let Some(style) = self.time_style {
            put("__dtf_timestyle", style);
        }
    }

    fn of(o: &Gc) -> Format {
        let object = o.borrow();
        let read = |key: &str| match object.props.get(key).map(|p| p.value()) {
            Some(Value::Str(s)) => Some(s.to_string()),
            _ => None,
        };
        let text = |key: &str| read(key).unwrap_or_default();
        Format {
            context: Context {
                locale: Locale::new(&text("__dtf_data")),
                calendar: text("__dtf_ca"),
                numbering: text("__dtf_nu"),
                zone: text("__dtf_tz"),
            },
            pattern: text("__dtf_pattern"),
            skeleton: text("__dtf_skeleton"),
            date_style: read("__dtf_datestyle"),
            time_style: read("__dtf_timestyle"),
            cycle: static_cycle(&text("__dtf_cycle")),
            shown_cycle: read("__dtf_showncycle").as_deref().map(static_cycle),
            locale_hour: read("__dtf_localehour").and_then(|h| h.chars().next()),
        }
    }

    /// The locale's pattern for a skeleton, with the hour cycle that was asked for.
    fn best(&self, skeleton: &str, cycle: Option<&str>, exact_hour: bool) -> String {
        let context = &self.context;
        let patterns = Generator::get(context.locale, &context.calendar, self.locale_hour, true);
        let decimal = context.locale.symbols(&context.numbering).decimal;
        let pattern = patterns.best(skeleton, decimal, exact_hour);
        match cycle {
            Some(cycle) => with_hour(&pattern, hour_letter(cycle)),
            None => pattern,
        }
    }

    /// The pattern of a date style, a time style or both.
    fn style_pattern(&self, date: Option<&str>, time: Option<&str>) -> String {
        let context = &self.context;
        let index = |style: &str| {
            ["full", "long", "medium", "short"]
                .iter()
                .position(|s| *s == style)
                .unwrap_or(3)
        };
        let of = |key: &str, style: &str| {
            let list = context.locale.calendar(&context.calendar, key);
            list.split(cldr::LIST).nth(index(style)).unwrap_or("")
        };
        let date_pattern = date.map_or("", |style| of("D", style));
        let Some(time) = time else {
            return date_pattern.to_string();
        };
        // An option for 12 hours sets aside a tag for 24, which would leave two digits for the hour.
        let twelve = matches!(self.cycle, "h11" | "h12");
        let tag_hour = self
            .locale_hour
            .filter(|hour| !(twelve && matches!(hour, 'H' | 'k')));
        let time_pattern = match tag_hour {
            // The locale's own time patterns may have another hour than the tag asks for.
            Some(hour) => {
                let hour = match hour {
                    'h' | 'K' => format!("{hour}a"),
                    _ => hour.to_string(),
                };
                let rest = ["mmsszzzz", "mmssz", "mmss", "mm"][index(time)];
                Generator::get(context.locale, &context.calendar, self.locale_hour, false).best(
                    &(hour + rest),
                    "",
                    false,
                )
            }
            None => of("T", time).to_string(),
        };
        let pattern = if let Some(style) = date {
            // The numbering system stays in front.
            let bare = without_numbering(date_pattern);
            let numbering = &date_pattern[..date_pattern.len() - bare.len()];
            numbering.to_string() + &fill(of("J", style), &[&time_pattern, bare])
        } else {
            time_pattern
        };
        let hour = tokens(&pattern).find_map(|t| match t {
            Token::Field(letter @ (b'h' | b'H' | b'k' | b'K'), _) => Some(letter as char),
            _ => None,
        });
        if hour == Some(hour_letter(self.cycle)) {
            return pattern;
        }
        let skeleton = skeleton_of(without_numbering(&pattern))
            .chars()
            .filter(|c| !matches!(c, 'a' | 'b' | 'B'))
            .map(|c| match c {
                'h' | 'H' | 'k' | 'K' => hour_letter(self.cycle),
                c => c,
            })
            .collect::<String>();
        self.best(&skeleton, Some(self.cycle), true)
    }

    /// The pattern for a kind of Temporal object (see [`dtf_ms_kind`]), which only shows the fields that
    /// it has. `None` if those were not asked for.
    fn temporal_pattern(&self, kind: u8) -> Option<String> {
        const TIME: &str = "hHkKmsSabB";
        let (fields, defaults) = match kind {
            1 => ("EcGyMLd", "yMd"),
            2 => ("", "jms"),
            3 => ("EcGyMLd", "yMdjms"),
            4 => ("GyML", "yM"),
            5 => ("MLd", "Md"),
            6 => ("EcGyMLdrU", "yMdjms"),
            _ => return Some(self.pattern.clone()),
        };
        let has_time = matches!(kind, 2 | 3 | 6);
        let shown = |c: &char| {
            fields.contains(*c)
                || has_time && TIME.contains(*c)
                || kind == 6 && matches!(c, 'z' | 'O' | 'v')
        };
        let (date, time) = (self.date_style.as_deref(), self.time_style.as_deref());
        if date.is_some() || time.is_some() {
            match (kind, date, time) {
                (6, ..) => return Some(self.pattern.clone()),
                (1, Some(_), _) => return Some(self.style_pattern(date, None)),
                (3, _, None | Some("short" | "medium")) => return Some(self.pattern.clone()),
                (2, _, Some("short" | "medium")) => return Some(self.style_pattern(None, time)),
                _ => {}
            }
            let skeleton = skeleton_of(without_numbering(&self.pattern));
            let skeleton: String = skeleton.chars().filter(shown).collect();
            return (!skeleton.is_empty()).then(|| self.best(&skeleton, Some(self.cycle), true));
        }
        let counts = |c: char| !matches!(c, 'G' | 'z' | 'O' | 'v');
        let mut skeleton: String = self.skeleton.chars().filter(shown).collect();
        let mut cycle = self.shown_cycle;
        if !skeleton.contains(counts) {
            if self.skeleton.contains(counts) {
                return None;
            }
            skeleton += &defaults.replace('j', &hour_letter(self.cycle).to_string());
            if has_time {
                cycle = Some(self.cycle);
            }
        }
        Some(self.best(&skeleton, cycle, true))
    }

    /// The moment for a time in milliseconds, and the kind of Temporal object that it comes from. Those
    /// without a time zone already are in local time.
    fn moment(&self, ms: f64, kind: u8) -> Moment {
        let zone = &self.context.zone;
        let local = if matches!(kind, 0 | 6) {
            let seconds = (ms / 1000.0).floor() as i64;
            let offset = crate::tz::offset_at(zone, seconds)
                .or_else(|| super::zonenames::fixed_offset(zone));
            ms + f64::from(offset.unwrap_or(0)) * 1000.0
        } else {
            ms
        };
        Moment::new(&self.context.calendar, ms, local)
    }
}

/// Browsers write a plain space in place of the narrow one before "PM", as many sites search for it.
fn with_plain_space(text: &str) -> String {
    text.replace('\u{202f}', " ")
}

/// The pattern for a Temporal kind, or a TypeError if the formatter has no field that the object has.
fn pattern_for(i: &mut Interp, format: &Format, kind: u8) -> Result<String, Value> {
    format.temporal_pattern(kind).ok_or_else(|| {
        i.make_error(
            "TypeError",
            "no overlap between the formatter and the Temporal value",
        )
    })
}

/// A pattern with another letter for the hour.
fn with_hour(pattern: &str, hour: char) -> String {
    let mut result = String::new();
    let mut after_day = false;
    for token in tokens(pattern) {
        match token {
            Token::Field(b'h' | b'H' | b'k' | b'K', len) => {
                if after_day {
                    result.push(' ');
                }
                result.extend(std::iter::repeat_n(hour, len));
            }
            Token::Field(letter, len) => {
                result.extend(std::iter::repeat_n(letter as char, len));
            }
            Token::Text(text) => result.push_str(text),
        }
        after_day = matches!(token, Token::Field(b'd', _));
    }
    result
}

/// Resolve the format argument to epoch-milliseconds. A Temporal receiver uses its ISO fields and
/// must be compatible with the formatter's requested components (else TypeError/RangeError).
/// Resolve to (epoch-ms, Temporal-kind); kind gates the components a Temporal receiver may show
/// (1=Date, 2=Time, 3=DateTime, 4=YearMonth, 5=MonthDay, 0=any/number/instant/zoned).
fn dtf_ms_kind(i: &mut Interp, o: &Gc, date: &Value) -> Result<(f64, u8), Value> {
    use crate::temporal::Temporal as T;
    if matches!(date, Value::Undefined) {
        return Ok((crate::builtins::date::now_ms(), 0));
    }
    if let Some(dobj) = date.as_obj() {
        let ptr = Gc::as_ptr(dobj) as usize;
        if let Some(t) = i.temporal.get(&ptr).cloned() {
            // format()/formatRange() do not accept Temporal.ZonedDateTime directly (the caller can't
            // know which time zone to use); Temporal.ZonedDateTime.prototype.toLocaleString handles it.
            if matches!(t, T::Zoned { .. }) {
                return Err(i.make_error(
                    "TypeError",
                    "Intl.DateTimeFormat does not support Temporal.ZonedDateTime; use zonedDateTime.toLocaleString()",
                ));
            }
            // Calendar mismatch: a non-ISO Temporal calendar must equal the formatter's calendar.
            let tcal = i
                .temporal_cal
                .get(&ptr)
                .map(|c| c.to_string())
                .unwrap_or_else(|| "iso8601".to_string());
            let dcal = match o.borrow().props.get("__dtf_ca").map(|p| p.value()) {
                Some(Value::Str(s)) => s.to_string(),
                _ => "iso8601".to_string(),
            };
            let kind = match t {
                T::Date(_) => 1,
                T::Time(_) => 2,
                T::DateTime(..) => 3,
                T::YearMonth(_) => 4,
                T::MonthDay(_) => 5,
                T::Instant(_) => 6, // absolute (tz-shifted like kind 0) but defaults to date+time
                _ => 0,
            };
            // YearMonth/MonthDay require an EXACT calendar match (no ISO exception, since a bare
            // month-day/year-month is calendar-specific); other types accept an ISO instance.
            let exact = matches!(kind, 4 | 5);
            if tcal != dcal && (exact || tcal != "iso8601") {
                return Err(
                    i.make_error("RangeError", format!("calendar mismatch: {tcal} vs {dcal}"))
                );
            }
            return Ok((temporal_to_ms(&t), kind));
        }
    }
    let n = ab(i.to_number(date))?;
    // TimeClip: the representable range is ±8.64e15 ms; anything outside (or non-finite) is invalid.
    if !n.is_finite() || n.abs() > 8.64e15 {
        return Err(i.make_error("RangeError", "Invalid time value"));
    }
    // TimeClip truncates toward zero (so -0.9 -> +0, not floor's -1).
    Ok((n.trunc() + 0.0, 0))
}

fn do_format(i: &mut Interp, this: &Value, date: &Value) -> Result<Value, Value> {
    let o = brand_slot(i, this, "__dtf")?;
    let (ms, kind) = dtf_ms_kind(i, &o, date)?;
    let format = Format::of(&o);
    let pattern = pattern_for(i, &format, kind)?;
    let parts = format.context.format(&pattern, &format.moment(ms, kind));
    let text: String = parts.into_iter().map(|part| part.1).collect();
    Ok(Value::from_string(with_plain_space(&text)))
}

/// Validate and canonicalize a `timeZone` option. Offset forms (`±HH`, `±HH:MM`, `±HHMM`) are
/// checked strictly (ASCII sign, hour 00-23, minute 00-59) and normalized to `±HH:MM`; the UTC
/// aliases collapse to "UTC"; any other IANA-looking name is accepted as-is (we lack a full DB).
fn canonicalize_time_zone(tz: &str) -> Option<String> {
    let first = tz.bytes().next()?;
    if first == b'+' || first == b'-' {
        return canon_utc_offset(tz);
    }
    // A named IANA zone keeps the given identifier (case-normalized), matching Temporal — the
    // resolved timeZone preserves an alias like Asia/Calcutta rather than canonicalizing it.
    crate::tz::registry_name(tz).map(|s| s.to_string())
}

/// Parse a strict minute-precision UTC offset string, returning the `±HH:MM` canonical form.
fn canon_utc_offset(s: &str) -> Option<String> {
    let sign = s.as_bytes()[0];
    let rest = &s[1..];
    if rest.len() < 2 || !rest.as_bytes()[..2].iter().all(u8::is_ascii_digit) {
        return None;
    }
    let h: u32 = rest[..2].parse().ok()?;
    if h > 23 {
        return None;
    }
    let after = &rest[2..];
    let m: u32 = if after.is_empty() {
        0
    } else {
        let digits = after.strip_prefix(':').unwrap_or(after);
        if digits.len() != 2 || !digits.bytes().all(|c| c.is_ascii_digit()) {
            return None;
        }
        digits.parse().ok()?
    };
    if m > 59 {
        return None;
    }
    // A zero offset canonicalizes to "+00:00" regardless of the written sign.
    let sign_c = if sign == b'-' && (h != 0 || m != 0) {
        '-'
    } else {
        '+'
    };
    Some(format!("{sign_c}{h:02}:{m:02}"))
}

fn resolved_options(i: &mut Interp, this: Value, _a: &[Value]) -> Result<Value, Value> {
    let o = crate::intl::brand_slot_legacy(i, &this, "__dtf", "Intl.DateTimeFormat")?;
    let res = i.new_object();
    let put = |i: &mut Interp, res: &Gc, k: &str, slot: &str| {
        if let Some(v) = o.borrow().props.get(slot).map(|p| p.value()) {
            set_data(res, k, v);
        }
        let _ = i;
    };
    put(i, &res, "locale", "__dtf_locale");
    put(i, &res, "calendar", "__dtf_ca");
    put(i, &res, "numberingSystem", "__dtf_nu");
    put(i, &res, "timeZone", "__dtf_tz");
    let format = Format::of(&o);
    if let Some(cycle) = format.shown_cycle {
        set_data(&res, "hourCycle", Value::str(cycle));
        let hour12 = matches!(cycle, "h11" | "h12");
        set_data(&res, "hour12", Value::Bool(hour12));
    }
    if format.date_style.is_none() && format.time_style.is_none() {
        // The fields as the pattern shows them, which can be other than was asked for.
        const NAMES: [(&str, &str); 11] = [
            ("Ec", "weekday"),
            ("G", "era"),
            ("yur", "year"),
            ("ML", "month"),
            ("d", "day"),
            ("Bb", "dayPeriod"),
            ("hHkK", "hour"),
            ("m", "minute"),
            ("s", "second"),
            ("S", "fractionalSecondDigits"),
            ("zOv", "timeZoneName"),
        ];
        let pattern = without_numbering(&format.pattern);
        for (letters, name) in NAMES {
            let found = tokens(pattern).find_map(|t| match t {
                Token::Field(l, len) if letters.contains(l as char) => Some((l, len)),
                _ => None,
            });
            let Some((letter, len)) = found else { continue };
            let value = match (name, letter, len) {
                ("fractionalSecondDigits", ..) => Value::Num(len as f64),
                ("timeZoneName", b'z', 4) => Value::str("long"),
                ("timeZoneName", b'z', _) => Value::str("short"),
                ("timeZoneName", b'O', 4) => Value::str("longOffset"),
                ("timeZoneName", b'O', _) => Value::str("shortOffset"),
                ("timeZoneName", _, 4) => Value::str("longGeneric"),
                ("timeZoneName", ..) => Value::str("shortGeneric"),
                (_, _, 5) => Value::str("narrow"),
                (_, _, 4) => Value::str("long"),
                ("weekday" | "era" | "dayPeriod", ..) | (_, _, 3) => Value::str("short"),
                (_, _, 2) => Value::str("2-digit"),
                _ => Value::str("numeric"),
            };
            set_data(&res, name, value);
        }
    }
    put(i, &res, "dateStyle", "__dtf_datestyle");
    put(i, &res, "timeStyle", "__dtf_timestyle");
    Ok(Value::Obj(res))
}
