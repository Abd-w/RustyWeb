//! `Intl.NumberFormat`: its options and methods. `numbers` does the formatting.

use super::cldr::Locale;
use super::numbers::{
    CurrencyDisplay, Decimal, Digits, Grouping, Notation, Rounding, Settings, SignDisplay, Source,
    Style,
};
use super::service::{
    brand_slot, get_option, install_supported_locales, instance_proto, read_locale_matcher,
};
use super::{ab, arg, canonicalize_locale_list, coerce_options, make_service};
use crate::interpreter::Interp;
use crate::value::{set_builtin, set_data, Gc, Value};
use lumen_common::rounding::Mode;

pub fn install(it: &mut Interp, ns: &Gc) {
    let (ctor, proto) = make_service(it, ns, "NumberFormat", 0, construct);
    install_supported_locales(it, &ctor);
    it.def_method(&proto, "format", 1, |i, this, a| {
        // `format` is a bound-ish getter in the spec; here it's a plain method (sufficient for most
        // tests) — but many tests read `.format` then call it, so return a stable per-instance fn.
        format_number(i, &this, &arg(a, 0))
    });
    it.def_method(&proto, "formatToParts", 1, |i, this, a| {
        format_to_parts(i, &this, &arg(a, 0))
    });
    it.def_method(&proto, "resolvedOptions", 0, resolved_options);
    it.def_method(&proto, "formatRange", 2, |i, this, a| {
        format_range(i, &this, &arg(a, 0), &arg(a, 1))
    });
    it.def_method(&proto, "formatRangeToParts", 2, |i, this, a| {
        format_range_to_parts(i, &this, &arg(a, 0), &arg(a, 1))
    });
    // A `format` accessor that returns a bound function is what the spec mandates; provide it.
    install_format_getter(it, &proto);
}

/// The two ends of a range as exact numbers (FormatNumericRange throws for undefined and NaN).
fn range_endpoints(
    i: &mut Interp,
    this: &Value,
    x: &Value,
    y: &Value,
) -> Result<(Settings, Decimal, Decimal), Value> {
    let o = instance(i, this)?;
    if matches!(x, Value::Undefined) || matches!(y, Value::Undefined) {
        return Err(i.make_error("TypeError", "formatRange requires two arguments"));
    }
    let a = to_decimal(i, x)?;
    let b = to_decimal(i, y)?;
    if a.is_nan() || b.is_nan() {
        return Err(i.make_error("RangeError", "formatRange arguments must not be NaN"));
    }
    Ok((settings_of(&o), a, b))
}

fn format_range(i: &mut Interp, this: &Value, x: &Value, y: &Value) -> Result<Value, Value> {
    let (settings, start, end) = range_endpoints(i, this, x, y)?;
    Ok(Value::from_string(settings.format_range(&start, &end)))
}

fn format_range_to_parts(
    i: &mut Interp,
    this: &Value,
    x: &Value,
    y: &Value,
) -> Result<Value, Value> {
    let (settings, start, end) = range_endpoints(i, this, x, y)?;
    let parts = settings.format_range_to_parts(&start, &end);
    let parts = parts
        .into_iter()
        .map(|(kind, text, source)| {
            let part = part_object(i, kind, text);
            let source = match source {
                Source::Shared => "shared",
                Source::Start => "startRange",
                Source::End => "endRange",
            };
            set_data(&part, "source", Value::str(source));
            Value::Obj(part)
        })
        .collect();
    Ok(i.make_array(parts))
}

fn part_object(i: &mut Interp, kind: &'static str, text: String) -> Gc {
    let part = i.new_object();
    set_data(&part, "type", Value::str(kind));
    set_data(&part, "value", Value::from_string(text));
    part
}

fn install_format_getter(it: &mut Interp, proto: &Gc) {
    let g = it.make_native("get format", 0, |i, this, _| {
        let o = instance_unwrap(i, &this)?;
        // Cache a bound function on the instance so repeated reads return the same object.
        if let Some(f) = o.borrow().props.get("__nf_boundformat").map(|p| p.value()) {
            return Ok(f);
        }
        let f = i.make_native("", 1, |i, that, a| format_number(i, &that, &arg(a, 0)));
        // Bind `this` = the (possibly unwrapped) NumberFormat instance.
        let bound = crate::intl::numberformat::bind_this(i, Value::Obj(f), Value::Obj(o.clone()));
        set_builtin(&o, "__nf_boundformat", bound.clone());
        Ok(bound)
    });
    proto.borrow_mut().props.insert(
        "format",
        crate::value::Property::accessor_prop(Some(Value::Obj(g)), None, false, true),
    );
}

/// Bind `this_arg` onto `target` via Function.prototype.bind, then normalise the result to match the
/// spec's `format`/`compare` bound functions: name `""`, length 1, and not a constructor.
pub(crate) fn bind_this(i: &mut Interp, target: Value, this_arg: Value) -> Value {
    if let Ok(bindfn) = i.get_member(&target, "bind") {
        if let Ok(bound) = i.call(bindfn, target.clone(), &[this_arg]) {
            if let Value::Obj(o) = &bound {
                o.borrow_mut().is_constructor = false;
                o.borrow_mut().props.insert(
                    "name",
                    crate::value::Property::data(Value::str(""), false, false, true),
                );
            }
            return bound;
        }
    }
    target
}

pub(super) struct DigitOpts {
    min_int: u32,
    min_frac: u32,
    max_frac: u32,
    min_sig: Option<u32>,
    max_sig: Option<u32>,
    /// "significant" | "fraction" | "morePrecision" | "lessPrecision".
    rounding_type: &'static str,
    increment: u32,
    mode: String,
    priority: String,
    trailing_zero: String,
}

/// The raw significant/fraction-digit options, read in spec order before the rounding options.
struct RawDigits {
    min_int: u32,
    mnfd: Option<u32>,
    mxfd: Option<u32>,
    mnsd: Option<u32>,
    mxsd: Option<u32>,
}

fn construct(i: &mut Interp, t: Value, a: &[Value]) -> Result<Value, Value> {
    // Legacy service: callable without `new` (returns a fresh instance either way).
    let requested = canonicalize_locale_list(i, &arg(a, 0))?;
    let options = coerce_options(i, &arg(a, 1))?;
    read_locale_matcher(i, &options)?;
    // numberingSystem is read right after localeMatcher, and must be a valid type identifier.
    let numbering = get_option(i, &options, "numberingSystem", &[], None)?;
    if let Some(ns) = &numbering {
        if !ns
            .split('-')
            .all(|p| p.len() >= 3 && p.len() <= 8 && p.bytes().all(|b| b.is_ascii_alphanumeric()))
        {
            return Err(i.make_error("RangeError", format!("invalid numberingSystem: {ns}")));
        }
    }
    let (resolved_locale, numbering) =
        super::service::resolve_locale_nu(&requested, numbering.as_deref());

    let style = get_option(
        i,
        &options,
        "style",
        &["decimal", "percent", "currency", "unit"],
        Some("decimal"),
    )?
    .unwrap();

    // currency
    let currency = get_option(i, &options, "currency", &[], None)?;
    if style == "currency" && currency.is_none() {
        return Err(i.make_error("TypeError", "currency is required for currency style"));
    }
    if let Some(c) = &currency {
        if !is_well_formed_currency(c) {
            return Err(i.make_error("RangeError", format!("invalid currency: {c}")));
        }
    }
    let currency_display = get_option(
        i,
        &options,
        "currencyDisplay",
        &["code", "symbol", "narrowSymbol", "name"],
        Some("symbol"),
    )?
    .unwrap();
    let currency_sign = get_option(
        i,
        &options,
        "currencySign",
        &["standard", "accounting"],
        Some("standard"),
    )?
    .unwrap();

    // unit
    let unit = get_option(i, &options, "unit", &[], None)?;
    if style == "unit" && unit.is_none() {
        return Err(i.make_error("TypeError", "unit is required for unit style"));
    }
    if let Some(u) = &unit {
        if !is_well_formed_unit(u) {
            return Err(i.make_error("RangeError", format!("invalid unit: {u}")));
        }
    }
    let unit_display = get_option(
        i,
        &options,
        "unitDisplay",
        &["short", "narrow", "long"],
        Some("short"),
    )?
    .unwrap();

    // notation is read before the digit options.
    let notation = get_option(
        i,
        &options,
        "notation",
        &["standard", "scientific", "engineering", "compact"],
        Some("standard"),
    )?
    .unwrap();

    // digit options (minInt, min/maxFrac, min/maxSig), then the rounding options.
    let cur_digits = currency
        .as_deref()
        .map(|c| super::cldr::currency_digits(&c.to_uppercase()))
        .unwrap_or(2);
    let digits = read_digit_options(i, &options, &style, &notation, cur_digits)?;

    let compact_display = get_option(
        i,
        &options,
        "compactDisplay",
        &["short", "long"],
        Some("short"),
    )?
    .unwrap();
    let use_grouping = read_use_grouping(i, &options, &notation)?;
    let sign_display = get_option(
        i,
        &options,
        "signDisplay",
        &["auto", "never", "always", "exceptZero", "negative"],
        Some("auto"),
    )?
    .unwrap();

    let obj = i.new_object();
    if let Some(proto) = instance_proto(i, "Intl.NumberFormat")? {
        obj.borrow_mut().proto = Some(proto);
    }
    set_builtin(&obj, "__nf", Value::Bool(true));
    set_builtin(&obj, "__nf_locale", Value::from_string(resolved_locale));
    set_builtin(&obj, "__nf_nu", Value::from_string(numbering));
    set_builtin(&obj, "__nf_style", Value::from_string(style));
    if let Some(c) = currency.filter(|_| get_str(&obj, "__nf_style") == "currency") {
        set_builtin(&obj, "__nf_currency", Value::from_string(c.to_uppercase()));
        set_builtin(
            &obj,
            "__nf_currencydisplay",
            Value::from_string(currency_display),
        );
        set_builtin(&obj, "__nf_currencysign", Value::from_string(currency_sign));
    }
    if let Some(u) = unit {
        set_builtin(&obj, "__nf_unit", Value::from_string(u));
        set_builtin(&obj, "__nf_unitdisplay", Value::from_string(unit_display));
    }
    set_builtin(&obj, "__nf_notation", Value::from_string(notation));
    set_builtin(
        &obj,
        "__nf_compactdisplay",
        Value::from_string(compact_display),
    );
    set_builtin(&obj, "__nf_grouping", use_grouping);
    set_builtin(&obj, "__nf_signdisplay", Value::from_string(sign_display));
    digits.store(&obj);
    // Legacy "ChainNumberFormat" (see datetimeformat.rs).
    if !i.flags.constructing {
        if let Some(chained) = crate::intl::legacy_chain(i, &t, "Intl.NumberFormat", &obj) {
            return Ok(chained);
        }
    }
    Ok(Value::Obj(obj))
}

/// SetNumberFormatDigitOptions: the options on digits and rounding.
pub(super) fn read_digit_options(
    i: &mut Interp,
    options: &Value,
    style: &str,
    notation: &str,
    cur_digits: u32,
) -> Result<DigitOpts, Value> {
    let raw_digits = read_raw_digits(i, options)?;

    let rounding_increment = {
        let v = ab(i.get_member(options, "roundingIncrement"))?;
        if matches!(v, Value::Undefined) {
            1u32
        } else {
            let n = ab(i.to_number(&v))?;
            let allowed = [
                1u32, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 2500, 5000,
            ];
            if n.fract() != 0.0 || !allowed.contains(&(n as u32)) {
                return Err(i.make_error("RangeError", "invalid roundingIncrement"));
            }
            n as u32
        }
    };
    let rounding_mode = get_option(
        i,
        options,
        "roundingMode",
        &[
            "ceil",
            "floor",
            "expand",
            "trunc",
            "halfCeil",
            "halfFloor",
            "halfExpand",
            "halfTrunc",
            "halfEven",
        ],
        Some("halfExpand"),
    )?
    .unwrap();
    let rounding_priority = get_option(
        i,
        options,
        "roundingPriority",
        &["auto", "morePrecision", "lessPrecision"],
        Some("auto"),
    )?
    .unwrap();
    let mut digits = interpret_digits(
        i,
        &raw_digits,
        style,
        notation,
        &rounding_priority,
        cur_digits,
        rounding_increment,
    )?;
    // A roundingIncrement other than 1 requires fraction-digit rounding (TypeError otherwise), and
    // then maximumFractionDigits must equal minimumFractionDigits (RangeError otherwise).
    if rounding_increment != 1 {
        if digits.rounding_type != "fraction" {
            return Err(i.make_error(
                "TypeError",
                "roundingIncrement is only supported with fractionDigits rounding",
            ));
        }
        if digits.min_frac != digits.max_frac {
            return Err(i.make_error(
                "RangeError",
                "maximumFractionDigits must equal minimumFractionDigits with roundingIncrement",
            ));
        }
    }
    let trailing_zero = get_option(
        i,
        options,
        "trailingZeroDisplay",
        &["auto", "stripIfInteger"],
        Some("auto"),
    )?
    .unwrap();
    digits.mode = rounding_mode;
    digits.trailing_zero = trailing_zero;
    Ok(digits)
}

impl DigitOpts {
    /// Keeps the options on an object, for `settings_of` and `resolvedOptions`.
    pub(super) fn store(&self, obj: &Gc) {
        let number =
            |name: &'static str, value: u32| set_builtin(obj, name, Value::Num(f64::from(value)));
        let text = |name: &'static str, value: &str| set_builtin(obj, name, Value::str(value));
        number("__nf_minint", self.min_int);
        number("__nf_minfrac", self.min_frac);
        number("__nf_maxfrac", self.max_frac);
        if let (Some(min), Some(max)) = (self.min_sig, self.max_sig) {
            number("__nf_minsig", min);
            number("__nf_maxsig", max);
        }
        number("__nf_roundingincrement", self.increment);
        text("__nf_roundingpriority", &self.priority);
        text("__nf_trailingzero", &self.trailing_zero);
        text("__nf_roundingmode", &self.mode);
        text("__nf_roundingtype", self.rounding_type);
    }
}

/// SetNumberFormatDigitOptions, phase 1: read the raw digit options (spec order: minInt, minFrac,
/// maxFrac, minSig, maxSig). The rounding options are read by the caller afterwards; interpretation
/// happens in `interpret_digits` once the rounding priority is known.
fn read_raw_digits(i: &mut Interp, options: &Value) -> Result<RawDigits, Value> {
    let min_int = read_range(i, options, "minimumIntegerDigits", 1, 21, 1)?;
    let mnfd = read_range_opt(i, options, "minimumFractionDigits", 0, 100)?;
    let mxfd = read_range_opt(i, options, "maximumFractionDigits", 0, 100)?;
    let mnsd = read_range_opt(i, options, "minimumSignificantDigits", 1, 21)?;
    let mxsd = read_range_opt(i, options, "maximumSignificantDigits", 1, 21)?;
    Ok(RawDigits {
        min_int,
        mnfd,
        mxfd,
        mnsd,
        mxsd,
    })
}

/// SetNumberFormatDigitOptions, phase 2: derive the effective digit bounds and rounding type from the
/// raw options, the style/notation defaults, and the rounding priority.
fn interpret_digits(
    i: &mut Interp,
    raw: &RawDigits,
    style: &str,
    notation: &str,
    priority: &str,
    cur_digits: u32,
    rounding_increment: u32,
) -> Result<DigitOpts, Value> {
    // The currency minor-unit defaults only apply in standard notation.
    let (mnfd_default, mut mxfd_default) = if style == "currency" && notation == "standard" {
        (cur_digits, cur_digits)
    } else if style == "percent" {
        (0, 0)
    } else {
        (0, 3)
    };
    if rounding_increment != 1 {
        mxfd_default = mnfd_default;
    }
    let has_sd = raw.mnsd.is_some() || raw.mxsd.is_some();
    let has_fd = raw.mnfd.is_some() || raw.mxfd.is_some();
    let mut need_sd = true;
    let mut need_fd = true;
    if priority == "auto" {
        need_sd = has_sd;
        if need_sd || (!has_fd && notation == "compact") {
            need_fd = false;
        }
    }

    let (mut min_sig, mut max_sig) = (None, None);
    if need_sd {
        if has_sd {
            let mn = raw.mnsd.unwrap_or(1);
            let mx = raw.mxsd.unwrap_or(21);
            if mn > mx {
                return Err(i.make_error(
                    "RangeError",
                    "minimumSignificantDigits > maximumSignificantDigits",
                ));
            }
            min_sig = Some(mn);
            max_sig = Some(mx);
        } else {
            min_sig = Some(1);
            max_sig = Some(21);
        }
    }

    let (mut min_frac, mut max_frac) = (0u32, 0u32);
    if need_fd {
        let (mn, mx) = if has_fd {
            match (raw.mnfd, raw.mxfd) {
                (None, Some(mx)) => (mnfd_default.min(mx), mx),
                (Some(mn), None) => (mn, mxfd_default.max(mn)),
                (Some(mn), Some(mx)) => {
                    if mn > mx {
                        return Err(i.make_error(
                            "RangeError",
                            "minimumFractionDigits > maximumFractionDigits",
                        ));
                    }
                    (mn, mx)
                }
                (None, None) => (mnfd_default, mxfd_default),
            }
        } else {
            (mnfd_default, mxfd_default)
        };
        min_frac = mn;
        max_frac = mx;
    }

    let rounding_type = if !need_sd && !need_fd {
        // Neither range requested (compact, auto): the default rounding is morePrecision over 0
        // fraction and (1..2) significant digits.
        min_frac = 0;
        max_frac = 0;
        min_sig = Some(1);
        max_sig = Some(2);
        "morePrecision"
    } else if priority == "morePrecision" {
        "morePrecision"
    } else if priority == "lessPrecision" {
        "lessPrecision"
    } else if has_sd {
        "significant"
    } else {
        "fraction"
    };

    Ok(DigitOpts {
        min_int: raw.min_int,
        min_frac,
        max_frac,
        min_sig,
        max_sig,
        rounding_type,
        increment: rounding_increment,
        mode: String::new(),
        priority: priority.to_string(),
        trailing_zero: String::new(),
    })
}

fn read_range(
    i: &mut Interp,
    options: &Value,
    prop: &str,
    lo: u32,
    hi: u32,
    fallback: u32,
) -> Result<u32, Value> {
    Ok(read_range_opt(i, options, prop, lo, hi)?.unwrap_or(fallback))
}
fn read_range_opt(
    i: &mut Interp,
    options: &Value,
    prop: &str,
    lo: u32,
    hi: u32,
) -> Result<Option<u32>, Value> {
    let v = ab(i.get_member(options, prop))?;
    if matches!(v, Value::Undefined) {
        return Ok(None);
    }
    let n = ab(i.to_number(&v))?;
    if n.is_nan() {
        return Err(i.make_error("RangeError", format!("{prop} is NaN")));
    }
    let f = n.floor();
    if f < lo as f64 || f > hi as f64 {
        return Err(i.make_error("RangeError", format!("{prop} out of range")));
    }
    Ok(Some(f as u32))
}

fn read_use_grouping(i: &mut Interp, options: &Value, notation: &str) -> Result<Value, Value> {
    // GetStringOrBooleanOption: undefined → fallback; `true` → "always"; a falsy value → false;
    // otherwise ToString and validate against ["min2","auto","always"] (so the string "true" is a
    // RangeError, not "always"). The fallback is "auto" (or "min2" for compact notation).
    let v = ab(i.get_member(options, "useGrouping"))?;
    let default = Value::str(if notation == "compact" {
        "min2"
    } else {
        "auto"
    });
    if matches!(v, Value::Undefined) {
        return Ok(default);
    }
    if matches!(v, Value::Bool(true)) {
        return Ok(Value::str("always"));
    }
    if !i.to_boolean(&v) {
        return Ok(Value::Bool(false));
    }
    let s = ab(i.to_string(&v))?.to_string();
    // The strings "true"/"false" fall back to the default (they are not valid values, but
    // GetBooleanOrStringNumberFormatOption returns the fallback for them instead of throwing).
    if s == "true" || s == "false" {
        return Ok(default);
    }
    if !["always", "auto", "min2"].contains(&s.as_str()) {
        return Err(i.make_error("RangeError", format!("invalid useGrouping: {s}")));
    }
    Ok(Value::from_string(s))
}

fn is_well_formed_currency(c: &str) -> bool {
    c.len() == 3 && c.bytes().all(|b| b.is_ascii_alphabetic())
}
fn is_well_formed_unit(u: &str) -> bool {
    // A sanctioned single unit, or "X-per-Y" with both X and Y sanctioned (IsWellFormedUnitIdentifier).
    let sanctioned = |s: &str| crate::units::SANCTIONED_UNITS.contains(&s);
    match u.split_once("-per-") {
        Some((a, b)) => sanctioned(a) && sanctioned(b),
        None => sanctioned(u),
    }
}

// ---- formatting ------------------------------------------------------------------------------

fn instance(i: &mut Interp, this: &Value) -> Result<Gc, Value> {
    brand_slot(i, this, "__nf")
}

/// UnwrapNumberFormat: like `instance`, but follows a legacy chained receiver.
fn instance_unwrap(i: &mut Interp, this: &Value) -> Result<Gc, Value> {
    crate::intl::brand_slot_legacy(i, this, "__nf", "Intl.NumberFormat")
}

fn get_str(o: &Gc, k: &str) -> String {
    match o.borrow().props.get(k).map(|p| p.value()) {
        Some(Value::Str(s)) => s.to_string(),
        _ => String::new(),
    }
}
fn get_num(o: &Gc, k: &str) -> Option<u32> {
    match o.borrow().props.get(k).map(|p| p.value()) {
        Some(Value::Num(n)) => Some(n as u32),
        _ => None,
    }
}

/// The ECMA-402 rounding mode named `mode` (`halfExpand` for anything unrecognised).
pub(crate) fn rounding_mode(mode: &str) -> Mode {
    match mode {
        "trunc" => Mode::Down,
        "expand" => Mode::Up,
        "ceil" => Mode::Ceiling,
        "floor" => Mode::Floor,
        "halfTrunc" => Mode::HalfDown,
        "halfCeil" => Mode::HalfCeil,
        "halfFloor" => Mode::HalfFloor,
        "halfEven" => Mode::HalfEven,
        _ => Mode::HalfUp,
    }
}

/// What a NumberFormat object was made with.
pub(super) fn settings_of(o: &Gc) -> Settings {
    let text = |name: &str| get_str(o, name);
    let number = |name: &str, default: i32| get_num(o, name).map_or(default, |n| n as i32);
    let style = match text("__nf_style").as_str() {
        "percent" => Style::Percent,
        "currency" => Style::Currency {
            code: text("__nf_currency"),
            display: match text("__nf_currencydisplay").as_str() {
                "code" => CurrencyDisplay::Code,
                "name" => CurrencyDisplay::Name,
                "narrowSymbol" => CurrencyDisplay::Narrow,
                _ => CurrencyDisplay::Symbol,
            },
            // Without signs there is no need for the brackets either.
            accounting: text("__nf_currencysign") == "accounting"
                && text("__nf_signdisplay") != "never",
        },
        "unit" => Style::Unit {
            name: text("__nf_unit"),
            width: text("__nf_unitdisplay").chars().next().unwrap_or('s'),
        },
        _ => Style::Decimal,
    };
    let grouping = match o.borrow().props.get("__nf_grouping").map(|p| p.value()) {
        Some(Value::Bool(false)) => Grouping::Never,
        Some(Value::Str(s)) if &*s == "always" => Grouping::Always,
        Some(Value::Str(s)) if &*s == "min2" => Grouping::MinTwo,
        // Short forms have a separator only from 10,000 on.
        _ if text("__nf_notation") == "compact" => Grouping::MinTwo,
        _ => Grouping::Auto,
    };
    Settings {
        locale: Locale::new(&text("__nf_locale")),
        numbering: text("__nf_nu"),
        style,
        notation: match text("__nf_notation").as_str() {
            "scientific" => Notation::Scientific,
            "engineering" => Notation::Engineering,
            "compact" if text("__nf_compactdisplay") == "long" => Notation::CompactLong,
            "compact" => Notation::CompactShort,
            _ => Notation::Standard,
        },
        grouping,
        sign: match text("__nf_signdisplay").as_str() {
            "always" => SignDisplay::Always,
            "never" => SignDisplay::Never,
            "exceptZero" => SignDisplay::ExceptZero,
            "negative" => SignDisplay::Negative,
            _ => SignDisplay::Auto,
        },
        digits: Digits {
            min_integer: number("__nf_minint", 1) as usize,
            fraction: (number("__nf_minfrac", 0), number("__nf_maxfrac", 3)),
            significant: (number("__nf_minsig", 1), number("__nf_maxsig", 21)),
            rounding: match text("__nf_roundingtype").as_str() {
                "significant" => Rounding::Significant,
                "morePrecision" => Rounding::MorePrecision,
                "lessPrecision" => Rounding::LessPrecision,
                _ => Rounding::Fraction,
            },
            increment: number("__nf_roundingincrement", 1) as u32,
            mode: rounding_mode(&text("__nf_roundingmode")),
            strip: text("__nf_trailingzero") == "stripIfInteger",
        },
    }
}

/// ToIntlMathematicalValue: the exact number that a value stands for.
pub(crate) fn to_decimal(i: &mut Interp, x: &Value) -> Result<Decimal, Value> {
    let value = ab(i.to_primitive(x, crate::eval::Hint::Number))?;
    let exact = match &value {
        Value::BigInt(b) => {
            let text = ab(i.bigint_to_string(b, 10))?.unwrap_or_default();
            return Ok(match text.strip_prefix('-') {
                Some(digits) => Decimal::parse(digits, true),
                None => Decimal::parse(&text, false),
            }
            .unwrap_or_else(|| Decimal::from_f64(b.to_f64())));
        }
        Value::Str(s) => {
            let text = s.to_string();
            let text = text.trim_matches(crate::console_fmt::is_js_whitespace);
            match text.strip_prefix('-') {
                Some(digits) => Decimal::parse(digits, true),
                None => Decimal::parse(text.strip_prefix('+').unwrap_or(text), false),
            }
        }
        _ => None,
    };
    let number = ab(i.to_number(&value))?;
    Ok(match exact {
        // Too large or too small for a JavaScript number: that decides.
        Some(exact) if number.is_finite() && number != 0.0 => exact,
        _ => Decimal::from_f64(number),
    })
}

/// Replace the ASCII digits of a formatted number with the glyphs of numbering system `nu` (a no-op
/// for `latn` or an unknown system).
pub(crate) fn xlate_digits(s: &str, nu: &str) -> String {
    if nu == "latn" {
        return s.to_string();
    }
    match crate::numbering::NUMBERING.iter().find(|(id, _)| *id == nu) {
        Some((_, glyphs)) => s
            .chars()
            .map(|c| {
                if c.is_ascii_digit() {
                    glyphs[c as usize - '0' as usize]
                } else {
                    c
                }
            })
            .collect(),
        None => s.to_string(),
    }
}

fn format_number(i: &mut Interp, this: &Value, x: &Value) -> Result<Value, Value> {
    let o = instance(i, this)?;
    let number = to_decimal(i, x)?;
    Ok(Value::from_string(settings_of(&o).format(&number)))
}

fn format_to_parts(i: &mut Interp, this: &Value, x: &Value) -> Result<Value, Value> {
    let o = instance(i, this)?;
    let number = to_decimal(i, x)?;
    let parts = settings_of(&o).format_to_parts(&number);
    let parts = parts
        .into_iter()
        .map(|(kind, text, _)| Value::Obj(part_object(i, kind, text)))
        .collect();
    Ok(i.make_array(parts))
}

/// Copies what is kept on an object to a result of `resolvedOptions`, leaving out what is not there.
pub(super) fn copy_slots(o: &Gc, to: &Gc, names: &[(&'static str, &str)]) {
    for (name, slot) in names {
        let value = o.borrow().props.get(slot).map(|p| p.value());
        if let Some(value) = value {
            set_data(to, name, value);
        }
    }
}

/// The options on digits: of both kinds when both count.
pub(super) fn copy_digit_slots(o: &Gc, to: &Gc) {
    copy_slots(o, to, &[("minimumIntegerDigits", "__nf_minint")]);
    let significant = o.borrow().props.contains("__nf_minsig");
    if !significant || get_str(o, "__nf_roundingtype").contains("Precision") {
        copy_slots(
            o,
            to,
            &[
                ("minimumFractionDigits", "__nf_minfrac"),
                ("maximumFractionDigits", "__nf_maxfrac"),
            ],
        );
    }
    copy_slots(
        o,
        to,
        &[
            ("minimumSignificantDigits", "__nf_minsig"),
            ("maximumSignificantDigits", "__nf_maxsig"),
        ],
    );
}

pub(super) const ROUNDING_SLOTS: [(&str, &str); 4] = [
    ("roundingIncrement", "__nf_roundingincrement"),
    ("roundingMode", "__nf_roundingmode"),
    ("roundingPriority", "__nf_roundingpriority"),
    ("trailingZeroDisplay", "__nf_trailingzero"),
];

fn resolved_options(i: &mut Interp, this: Value, _a: &[Value]) -> Result<Value, Value> {
    let o = instance_unwrap(i, &this)?;
    let res = i.new_object();
    copy_slots(
        &o,
        &res,
        &[
            ("locale", "__nf_locale"),
            ("numberingSystem", "__nf_nu"),
            ("style", "__nf_style"),
            ("currency", "__nf_currency"),
            ("currencyDisplay", "__nf_currencydisplay"),
            ("currencySign", "__nf_currencysign"),
            ("unit", "__nf_unit"),
            ("unitDisplay", "__nf_unitdisplay"),
        ],
    );
    copy_digit_slots(&o, &res);
    copy_slots(
        &o,
        &res,
        &[
            ("useGrouping", "__nf_grouping"),
            ("notation", "__nf_notation"),
        ],
    );
    if get_str(&o, "__nf_notation") == "compact" {
        copy_slots(&o, &res, &[("compactDisplay", "__nf_compactdisplay")]);
    }
    copy_slots(&o, &res, &[("signDisplay", "__nf_signdisplay")]);
    copy_slots(&o, &res, &ROUNDING_SLOTS);
    Ok(Value::Obj(res))
}
