//! `Intl.RelativeTimeFormat`.

use super::cldr::{by_plural, pairs, Locale, Topic};
use super::numbers::{Decimal, Settings};
use super::plurals;
use super::service::{
    brand_slot, get_option, install_supported_locales, instance_proto, read_locale_matcher,
};
use super::{ab, arg, canonicalize_locale_list, coerce_options, make_service};
use crate::interpreter::Interp;
use crate::value::{set_builtin, set_data, Value};

pub fn install(it: &mut Interp, ns: &crate::value::Gc) {
    let (ctor, proto) = make_service(it, ns, "RelativeTimeFormat", 0, construct);
    install_supported_locales(it, &ctor);
    it.def_method(&proto, "format", 2, |i, this, a| {
        format(i, &this, &arg(a, 0), &arg(a, 1), false)
    });
    it.def_method(&proto, "formatToParts", 2, |i, this, a| {
        format(i, &this, &arg(a, 0), &arg(a, 1), true)
    });
    it.def_method(&proto, "resolvedOptions", 0, resolved_options);
}

fn construct(i: &mut Interp, _t: Value, a: &[Value]) -> Result<Value, Value> {
    if !i.flags.constructing {
        return Err(i.make_error("TypeError", "Intl.RelativeTimeFormat requires 'new'"));
    }
    let requested = canonicalize_locale_list(i, &arg(a, 0))?;
    let options = coerce_options(i, &arg(a, 1))?;
    read_locale_matcher(i, &options)?;
    // Read order: numberingSystem, style, numeric.
    let numbering = get_option(i, &options, "numberingSystem", &[], None)?;
    if let Some(ns) = &numbering {
        if !ns
            .split('-')
            .all(|p| p.len() >= 3 && p.len() <= 8 && p.bytes().all(|b| b.is_ascii_alphanumeric()))
        {
            return Err(i.make_error("RangeError", format!("invalid numberingSystem: {ns}")));
        }
    }
    let style = get_option(
        i,
        &options,
        "style",
        &["long", "short", "narrow"],
        Some("long"),
    )?
    .unwrap();
    let numeric = get_option(i, &options, "numeric", &["always", "auto"], Some("always"))?.unwrap();
    let (resolved_locale, numbering) =
        super::service::resolve_locale_nu(&requested, numbering.as_deref());

    let obj = i.new_object();
    if let Some(proto) = instance_proto(i, "Intl.RelativeTimeFormat")? {
        obj.borrow_mut().proto = Some(proto);
    }
    set_builtin(&obj, "__rtf", Value::Bool(true));
    set_builtin(&obj, "__rtf_locale", Value::from_string(resolved_locale));
    set_builtin(&obj, "__rtf_numeric", Value::from_string(numeric));
    set_builtin(&obj, "__rtf_style", Value::from_string(style));
    set_builtin(&obj, "__rtf_nu", Value::from_string(numbering));
    Ok(Value::Obj(obj))
}

/// Singular unit name from an accepted unit string (strips a trailing plural "s").
fn singular(unit: &str) -> Option<&'static str> {
    match unit {
        "year" | "years" => Some("year"),
        "quarter" | "quarters" => Some("quarter"),
        "month" | "months" => Some("month"),
        "week" | "weeks" => Some("week"),
        "day" | "days" => Some("day"),
        "hour" | "hours" => Some("hour"),
        "minute" | "minutes" => Some("minute"),
        "second" | "seconds" => Some("second"),
        _ => None,
    }
}

fn format(
    i: &mut Interp,
    this: &Value,
    value: &Value,
    unit: &Value,
    to_parts: bool,
) -> Result<Value, Value> {
    let o = brand_slot(i, this, "__rtf")?;
    let get = |k: &str| match o.borrow().props.get(k).map(|p| p.value()) {
        Some(Value::Str(s)) => s.to_string(),
        _ => String::new(),
    };
    let value = ab(i.to_number(value))?;
    if !value.is_finite() {
        return Err(i.make_error("RangeError", "value must be finite"));
    }
    let unit_name = ab(i.to_string(unit))?.to_string();
    let unit = singular(&unit_name)
        .ok_or_else(|| i.make_error("RangeError", format!("invalid unit: {unit_name}")))?;
    let locale = Locale::new(&get("__rtf_locale"));
    let key = format!(
        "{unit}/{}",
        get("__rtf_style").chars().next().unwrap_or('l')
    );

    let words = (get("__rtf_numeric") == "auto" && value.fract() == 0.0)
        .then_some(value as i64)
        .and_then(|value| {
            let names = locale.text(Topic::Dates, &format!("{key}r"));
            pairs(names)
                .find(|(n, _)| *n == value.to_string())
                .map(|(_, words)| words)
        });
    let parts = match words {
        Some(words) => vec![("literal", words.to_string(), false)],
        None => {
            // Minus zero is in the past.
            let direction = if value.is_sign_negative() { 'p' } else { 'f' };
            let forms = locale.text(Topic::Dates, &format!("{key}{direction}"));
            let settings = Settings::plain(locale, get("__rtf_nu"));
            let number = Decimal::from_f64(value.abs());
            let category = plurals::cardinal(locale, &settings.operands(&number));
            let mut parts = Vec::new();
            match by_plural(forms, category).split_once("{0}") {
                Some((before, after)) => {
                    parts.push(("literal", before.to_string(), false));
                    let number = settings.format_to_parts(&number);
                    parts.extend(number.into_iter().map(|(kind, text, _)| (kind, text, true)));
                    parts.push(("literal", after.to_string(), false));
                }
                None => parts.push(("literal", by_plural(forms, category).to_string(), false)),
            }
            parts
        }
    };
    if !to_parts {
        return Ok(Value::from_string(
            parts.into_iter().map(|part| part.1).collect(),
        ));
    }
    let parts = parts
        .into_iter()
        .filter(|part| !part.1.is_empty())
        .map(|(kind, text, numeric)| {
            let part = i.new_object();
            set_data(&part, "type", Value::str(kind));
            set_data(&part, "value", Value::from_string(text));
            if numeric {
                set_data(&part, "unit", Value::str(unit));
            }
            Value::Obj(part)
        })
        .collect();
    Ok(i.make_array(parts))
}

fn resolved_options(i: &mut Interp, this: Value, _a: &[Value]) -> Result<Value, Value> {
    let o = brand_slot(i, &this, "__rtf")?;
    let get = |k: &str| {
        o.borrow()
            .props
            .get(k)
            .map(|p| p.value())
            .unwrap_or(Value::Undefined)
    };
    let res = i.new_object();
    set_data(&res, "locale", get("__rtf_locale"));
    set_data(&res, "style", get("__rtf_style"));
    set_data(&res, "numeric", get("__rtf_numeric"));
    set_data(&res, "numberingSystem", get("__rtf_nu"));
    Ok(Value::Obj(res))
}
