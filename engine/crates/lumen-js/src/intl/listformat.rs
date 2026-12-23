//! `Intl.ListFormat`.

use super::cldr::{Locale, Topic};
use super::service::{
    brand_slot, get_option, install_supported_locales, instance_proto, read_locale_matcher,
    resolve_locale,
};
use super::{
    ab, arg, canonicalize_locale_list, get_options_object as coerce_options, make_service,
};
use crate::interpreter::Interp;
use crate::value::{set_builtin, set_data, Value};

pub fn install(it: &mut Interp, ns: &crate::value::Gc) {
    let (ctor, proto) = make_service(it, ns, "ListFormat", 0, construct);
    install_supported_locales(it, &ctor);

    it.def_method(&proto, "format", 1, |i, this, a| {
        format(i, &this, &arg(a, 0), false)
    });
    it.def_method(&proto, "formatToParts", 1, |i, this, a| {
        format(i, &this, &arg(a, 0), true)
    });
    it.def_method(&proto, "resolvedOptions", 0, resolved_options);
}

fn construct(i: &mut Interp, _t: Value, a: &[Value]) -> Result<Value, Value> {
    if !i.flags.constructing {
        return Err(i.make_error("TypeError", "Intl.ListFormat requires 'new'"));
    }
    let requested = canonicalize_locale_list(i, &arg(a, 0))?;
    let options = coerce_options(i, &arg(a, 1))?;
    read_locale_matcher(i, &options)?;
    let kind = get_option(
        i,
        &options,
        "type",
        &["conjunction", "disjunction", "unit"],
        Some("conjunction"),
    )?
    .unwrap();
    let style = get_option(
        i,
        &options,
        "style",
        &["long", "short", "narrow"],
        Some("long"),
    )?
    .unwrap();
    let resolved = resolve_locale(i, &requested, &[]);

    let obj = i.new_object();
    if let Some(proto) = instance_proto(i, "Intl.ListFormat")? {
        obj.borrow_mut().proto = Some(proto);
    }
    set_builtin(&obj, "__lf", Value::Bool(true));
    set_builtin(&obj, "__lf_locale", Value::from_string(resolved.locale));
    set_builtin(&obj, "__lf_type", Value::from_string(kind));
    set_builtin(&obj, "__lf_style", Value::from_string(style));
    Ok(Value::Obj(obj))
}

/// StringListFromIterable: iterate the argument, requiring every element to be a String.
fn string_list(i: &mut Interp, list: &Value) -> Result<Vec<String>, Value> {
    if matches!(list, Value::Undefined) {
        return Ok(Vec::new());
    }
    // Iterate LAZILY so a non-string element throws immediately (stopping the iteration), rather than
    // eagerly draining the iterable first.
    let (iter, next) = ab(i.get_iterator(list))?;
    let mut out = Vec::new();
    loop {
        match ab(i.iterator_step(&iter, &next))? {
            None => break,
            Some(Value::Str(s)) => out.push(s.to_string()),
            Some(_) => {
                let err =
                    i.make_error("TypeError", "Intl.ListFormat list elements must be strings");
                i.iterator_close(&iter);
                return Err(err);
            }
        }
    }
    Ok(out)
}

/// CreatePartsFromList: the elements (`true`) and the text between and around them.
pub(super) fn join(
    locale: Locale,
    kind: &str,
    style: &str,
    elements: &[String],
) -> Vec<(bool, String)> {
    let letter = |text: &str| text.chars().next().unwrap_or(' ');
    let key = format!("list/{}{}", letter(kind), letter(style));
    let patterns = locale.list(Topic::Numbers, &key);
    let mut segments: Vec<(bool, String)> = Vec::new();
    for (at, element) in elements.iter().enumerate() {
        let pattern = match at {
            0 => "{0}{1}",
            1 if elements.len() == 2 => patterns.first().copied().unwrap_or(""),
            1 => patterns.get(1).copied().unwrap_or(""),
            _ if at + 1 == elements.len() => patterns.get(3).copied().unwrap_or(""),
            _ => patterns.get(2).copied().unwrap_or(""),
        };
        let pattern = before_sound(locale.language(), pattern, element);
        let (before, rest) = pattern.split_once("{0}").unwrap_or(("", pattern));
        let (between, after) = rest.split_once("{1}").unwrap_or((rest, ""));
        let mut literal = |at: usize, text: &str| {
            if text.is_empty() {
                return;
            }
            let segments_at = if at == 0 { 0 } else { segments.len() };
            segments.insert(segments_at, (false, text.to_string()));
        };
        literal(0, before);
        literal(1, between);
        segments.push((true, element.clone()));
        if !after.is_empty() {
            segments.push((false, after.to_string()));
        }
    }
    segments.dedup_by(|next, last| {
        let both = !next.0 && !last.0;
        if both {
            last.1.push_str(&next.1);
        }
        both
    });
    segments
}

/// Spanish and Hebrew write "and" and "or" in another way before some sounds, as ICU does.
fn before_sound(language: &str, pattern: &'static str, next: &str) -> &'static str {
    let next = next.to_lowercase();
    match (language, pattern) {
        ("es", "{0} y {1}")
            if next.starts_with('i')
                || next.starts_with("hi")
                    && !next.starts_with("hia")
                    && !next.starts_with("hie") =>
        {
            "{0} e {1}"
        }
        ("es", "{0} o {1}")
            if next.starts_with(['o', '8'])
                || next.starts_with("ho")
                || next == "11"
                || next.starts_with("11 ") =>
        {
            "{0} u {1}"
        }
        ("he", "{0} \u{5d5}{1}")
            if next
                .chars()
                .next()
                .is_some_and(|c| !matches!(c, '\u{591}'..='\u{5f4}' | '\u{fb1d}'..='\u{fb4f}')) =>
        {
            "{0} \u{5d5}-{1}"
        }
        _ => pattern,
    }
}

fn format(i: &mut Interp, this: &Value, list: &Value, to_parts: bool) -> Result<Value, Value> {
    let o = brand_slot(i, this, "__lf")?;
    let get = |k: &str| match o.borrow().props.get(k).map(|p| p.value()) {
        Some(Value::Str(s)) => s.to_string(),
        _ => String::new(),
    };
    let (locale, kind, style) = (get("__lf_locale"), get("__lf_type"), get("__lf_style"));
    let parts = string_list(i, list)?;
    let segments = join(Locale::new(&locale), &kind, &style, &parts);
    if !to_parts {
        return Ok(Value::from_string(
            segments.iter().map(|(_, s)| s.as_str()).collect::<String>(),
        ));
    }
    let arr: Vec<Value> = segments
        .into_iter()
        .map(|(is_elem, v)| {
            let ob = i.new_object();
            let t = if is_elem { "element" } else { "literal" };
            set_data(&ob, "type", Value::from_string(t.to_string()));
            set_data(&ob, "value", Value::from_string(v));
            Value::Obj(ob)
        })
        .collect();
    Ok(i.make_array(arr))
}

fn resolved_options(i: &mut Interp, this: Value, _a: &[Value]) -> Result<Value, Value> {
    let o = brand_slot(i, &this, "__lf")?;
    let get = |k: &str| {
        o.borrow()
            .props
            .get(k)
            .map(|p| p.value())
            .unwrap_or(Value::Undefined)
    };
    let res = i.new_object();
    set_data(&res, "locale", get("__lf_locale"));
    set_data(&res, "type", get("__lf_type"));
    set_data(&res, "style", get("__lf_style"));
    Ok(Value::Obj(res))
}
