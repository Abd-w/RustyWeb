//! `Intl.PluralRules`.

use super::numberformat::{
    copy_digit_slots, copy_slots, read_digit_options, settings_of, to_decimal, ROUNDING_SLOTS,
};
use super::numbers::Decimal;
use super::plurals;
use super::service::{
    brand_slot, get_option, install_supported_locales, instance_proto, read_locale_matcher,
    resolve_locale,
};
use super::{arg, canonicalize_locale_list, get_options_object as coerce_options, make_service};
use crate::interpreter::Interp;
use crate::value::{set_builtin, set_data, Gc, Value};

pub fn install(it: &mut Interp, ns: &crate::value::Gc) {
    let (ctor, proto) = make_service(it, ns, "PluralRules", 0, construct);
    install_supported_locales(it, &ctor);
    it.def_method(&proto, "select", 1, |i, this, a| {
        select(i, &this, &arg(a, 0))
    });
    it.def_method(&proto, "selectRange", 2, |i, this, a| {
        select_range(i, &this, &arg(a, 0), &arg(a, 1))
    });
    it.def_method(&proto, "resolvedOptions", 0, resolved_options);
}

fn construct(i: &mut Interp, _t: Value, a: &[Value]) -> Result<Value, Value> {
    if !i.flags.constructing {
        return Err(i.make_error("TypeError", "Intl.PluralRules requires 'new'"));
    }
    let requested = canonicalize_locale_list(i, &arg(a, 0))?;
    let options = coerce_options(i, &arg(a, 1))?;
    read_locale_matcher(i, &options)?;
    let kind = get_option(
        i,
        &options,
        "type",
        &["cardinal", "ordinal"],
        Some("cardinal"),
    )?
    .unwrap();
    // Read order: type, notation, compactDisplay, then the digit + rounding options.
    let notation = get_option(
        i,
        &options,
        "notation",
        &["standard", "scientific", "engineering", "compact"],
        Some("standard"),
    )?
    .unwrap();
    let compact_display = get_option(
        i,
        &options,
        "compactDisplay",
        &["short", "long"],
        Some("short"),
    )?
    .unwrap();
    let digits = read_digit_options(i, &options, "decimal", &notation, 0)?;
    let resolved = resolve_locale(i, &requested, &[]);

    let obj = i.new_object();
    if let Some(proto) = instance_proto(i, "Intl.PluralRules")? {
        obj.borrow_mut().proto = Some(proto);
    }
    set_builtin(&obj, "__pr", Value::Bool(true));
    set_builtin(&obj, "__nf_locale", Value::from_string(resolved.locale));
    set_builtin(&obj, "__pr_type", Value::from_string(kind));
    digits.store(&obj);
    set_builtin(&obj, "__nf_notation", Value::from_string(notation));
    set_builtin(
        &obj,
        "__nf_compactdisplay",
        Value::from_string(compact_display),
    );
    Ok(Value::Obj(obj))
}

/// The category of a number, by the rules for quantities or for positions.
fn category(o: &Gc, number: &Decimal) -> &'static str {
    let settings = settings_of(o);
    if !number.is_finite() {
        return "other";
    }
    let operands = settings.operands(number);
    if is_ordinal(o) {
        plurals::ordinal(settings.locale, &operands)
    } else {
        plurals::cardinal(settings.locale, &operands)
    }
}

fn is_ordinal(o: &Gc) -> bool {
    matches!(o.borrow().props.get("__pr_type").map(|p| p.value()), Some(Value::Str(s)) if &*s == "ordinal")
}

fn select(i: &mut Interp, this: &Value, n: &Value) -> Result<Value, Value> {
    let o = brand_slot(i, this, "__pr")?;
    let number = to_decimal(i, n)?;
    Ok(Value::str(category(&o, &number)))
}

/// PluralRules.prototype.selectRange: both endpoints are required and must be numbers (NaN throws
/// RangeError).
fn select_range(i: &mut Interp, this: &Value, start: &Value, end: &Value) -> Result<Value, Value> {
    let o = brand_slot(i, this, "__pr")?;
    if matches!(start, Value::Undefined) || matches!(end, Value::Undefined) {
        return Err(i.make_error("TypeError", "selectRange requires two numbers"));
    }
    let x = to_decimal(i, start)?;
    let y = to_decimal(i, end)?;
    if x.is_nan() || y.is_nan() {
        return Err(i.make_error("RangeError", "selectRange arguments must not be NaN"));
    }
    let settings = settings_of(&o);
    let (first, last) = (category(&o, &x), category(&o, &y));
    Ok(Value::str(if settings.format(&x) == settings.format(&y) {
        first
    } else {
        plurals::of_range(settings.locale, first, last)
    }))
}

fn resolved_options(i: &mut Interp, this: Value, _a: &[Value]) -> Result<Value, Value> {
    let o = brand_slot(i, &this, "__pr")?;
    let res = i.new_object();
    copy_slots(
        &o,
        &res,
        &[
            ("locale", "__nf_locale"),
            ("type", "__pr_type"),
            ("notation", "__nf_notation"),
        ],
    );
    let compact = matches!(o.borrow().props.get("__nf_notation").map(|p| p.value()), Some(Value::Str(s)) if &*s == "compact");
    if compact {
        copy_slots(&o, &res, &[("compactDisplay", "__nf_compactdisplay")]);
    }
    copy_digit_slots(&o, &res);
    let categories = plurals::categories(settings_of(&o).locale, is_ordinal(&o))
        .into_iter()
        .map(Value::str)
        .collect();
    set_data(&res, "pluralCategories", i.make_array(categories));
    copy_slots(&o, &res, &ROUNDING_SLOTS);
    Ok(Value::Obj(res))
}
