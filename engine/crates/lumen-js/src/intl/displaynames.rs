//! `Intl.DisplayNames`.

use super::cldr::{Locale, Topic};
use super::service::{
    brand_slot, get_option, install_supported_locales, read_locale_matcher, resolve_locale,
};
use super::{
    ab, arg, canonicalize_locale_list, get_options_object as coerce_options, make_service,
};
use crate::interpreter::Interp;
use crate::intl::tags;
use crate::value::{set_builtin, set_data, Gc, Value};

pub fn install(it: &mut Interp, ns: &Gc) {
    let (ctor, proto) = make_service(it, ns, "DisplayNames", 2, construct);
    install_supported_locales(it, &ctor);
    it.def_method(&proto, "of", 1, |i, this, a| of(i, &this, &arg(a, 0)));
    it.def_method(&proto, "resolvedOptions", 0, resolved_options);
}

fn construct(i: &mut Interp, _t: Value, a: &[Value]) -> Result<Value, Value> {
    if !i.flags.constructing {
        return Err(i.make_error("TypeError", "Intl.DisplayNames requires 'new'"));
    }
    // OrdinaryCreateFromConstructor first: a poisoned newTarget.prototype getter fires before
    // any locale/options validation.
    let obj = crate::builtins::new_from_ctor(i, "Intl.DisplayNames")?;
    let requested = canonicalize_locale_list(i, &arg(a, 0))?;
    // options is required and must be an object.
    let opt_arg = arg(a, 1);
    if matches!(opt_arg, Value::Undefined) {
        return Err(i.make_error("TypeError", "options is required for Intl.DisplayNames"));
    }
    let options = coerce_options(i, &opt_arg)?;
    read_locale_matcher(i, &options)?;
    let style = get_option(
        i,
        &options,
        "style",
        &["narrow", "short", "long"],
        Some("long"),
    )?
    .unwrap();
    let kind = get_option(
        i,
        &options,
        "type",
        &[
            "language",
            "region",
            "script",
            "currency",
            "calendar",
            "dateTimeField",
        ],
        None,
    )?;
    let kind = kind.ok_or_else(|| i.make_error("TypeError", "type option is required"))?;
    let fallback = get_option(i, &options, "fallback", &["code", "none"], Some("code"))?.unwrap();
    let language_display = get_option(
        i,
        &options,
        "languageDisplay",
        &["dialect", "standard"],
        Some("dialect"),
    )?
    .unwrap();
    let resolved = resolve_locale(i, &requested, &[]);

    set_builtin(&obj, "__dn", Value::Bool(true));
    set_builtin(&obj, "__dn_locale", Value::from_string(resolved.locale));
    set_builtin(&obj, "__dn_style", Value::from_string(style));
    set_builtin(&obj, "__dn_type", Value::from_string(kind));
    set_builtin(&obj, "__dn_fallback", Value::from_string(fallback));
    set_builtin(
        &obj,
        "__dn_langdisplay",
        Value::from_string(language_display),
    );
    Ok(Value::Obj(obj))
}

fn of(i: &mut Interp, this: &Value, code: &Value) -> Result<Value, Value> {
    let o = brand_slot(i, this, "__dn")?;
    let kind = match o.borrow().props.get("__dn_type").map(|p| p.value()) {
        Some(Value::Str(s)) => s.to_string(),
        _ => String::new(),
    };
    let fallback = match o.borrow().props.get("__dn_fallback").map(|p| p.value()) {
        Some(Value::Str(s)) => s.to_string(),
        _ => "code".to_string(),
    };
    let s = ab(i.to_string(code))?.to_string();
    // Validate the code per type.
    let canonical = match kind.as_str() {
        "language" => {
            // DisplayNames `language` requires a `unicode_language_id` (language[-script][-region]
            // [-variants]) — a tag carrying extensions or singleton subtags is a RangeError.
            let is_language_id = tags::parse(&s)
                .map(|t| {
                    t.unicode.is_none()
                        && t.transform.is_none()
                        && t.other_ext.is_empty()
                        && t.private.is_empty()
                })
                .unwrap_or(false);
            if !is_language_id {
                return Err(i.make_error("RangeError", format!("invalid language code: {s}")));
            }
            tags::canonicalize_language_tag(&s).unwrap_or(s.clone())
        }
        "region" => {
            if !(s.len() == 2 && s.bytes().all(|b| b.is_ascii_alphabetic())
                || s.len() == 3 && s.bytes().all(|b| b.is_ascii_digit()))
            {
                return Err(i.make_error("RangeError", format!("invalid region code: {s}")));
            }
            s.to_uppercase()
        }
        "script" => {
            if s.len() != 4 || !s.bytes().all(|b| b.is_ascii_alphabetic()) {
                return Err(i.make_error("RangeError", format!("invalid script code: {s}")));
            }
            let mut c = s.to_lowercase();
            c[..1].make_ascii_uppercase();
            c
        }
        "currency" => {
            if s.len() != 3 || !s.bytes().all(|b| b.is_ascii_alphabetic()) {
                return Err(i.make_error("RangeError", format!("invalid currency code: {s}")));
            }
            s.to_uppercase()
        }
        "calendar" => {
            let ok = !s.is_empty()
                && s.split('-').all(|p| {
                    p.len() >= 3 && p.len() <= 8 && p.bytes().all(|b| b.is_ascii_alphanumeric())
                });
            if !ok {
                return Err(i.make_error("RangeError", format!("invalid calendar code: {s}")));
            }
            let lc = s.to_lowercase();
            crate::intl::tags::canonical_ca(&lc).unwrap_or(lc)
        }
        "dateTimeField" => {
            const FIELDS: &[&str] = &[
                "era",
                "year",
                "quarter",
                "month",
                "weekOfYear",
                "weekday",
                "day",
                "dayPeriod",
                "hour",
                "minute",
                "second",
                "timeZoneName",
            ];
            if !FIELDS.contains(&s.as_str()) {
                return Err(i.make_error("RangeError", format!("invalid dateTimeField: {s}")));
            }
            s.clone()
        }
        _ => s.clone(),
    };
    let get = |name: &str| match o.borrow().props.get(name).map(|p| p.value()) {
        Some(Value::Str(s)) => s.to_string(),
        _ => String::new(),
    };
    let names = Names {
        locale: Locale::new(&get("__dn_locale")),
        short: get("__dn_style") != "long",
    };
    let name = match kind.as_str() {
        "currency" => currency_name(&get("__dn_locale"), &canonical),
        "dateTimeField" => field_name(&get("__dn_locale"), &get("__dn_style"), &canonical),
        "region" => names.of('R', &canonical),
        "script" => names.of('S', &canonical),
        "calendar" => names.calendar(&canonical),
        _ => {
            let name = names.language(
                &canonical,
                get("__dn_langdisplay") == "dialect",
                fallback == "code",
            );
            return Ok(name.map_or(Value::Undefined, Value::from_string));
        }
    };
    match name {
        Some(n) => Ok(Value::str(n)),
        None => {
            if fallback == "code" {
                Ok(Value::from_string(canonical))
            } else {
                Ok(Value::Undefined)
            }
        }
    }
}

/// The name of a currency. As in V8, all styles give the full one.
fn currency_name(locale: &str, code: &str) -> Option<&'static str> {
    let entry = Locale::new(locale).list(Topic::Currencies, code);
    entry.get(2).copied().filter(|name| !name.is_empty())
}

/// The name of a field of a date.
fn field_name(locale: &str, style: &str, field: &str) -> Option<&'static str> {
    let field = match field {
        "weekOfYear" => "week",
        "timeZoneName" => "zone",
        "dayPeriod" => "dayperiod",
        field => field,
    };
    let width = style.chars().next().unwrap_or('l');
    let name = Locale::new(locale).text(Topic::Dates, &format!("{field}/{width}"));
    (!name.is_empty()).then_some(name)
}

/// The names of one locale in one style.
struct Names {
    locale: Locale,
    short: bool,
}

impl Names {
    /// The name of a language (`L`), script (`S`), region (`R`), variant (`V`) or calendar (`C`).
    fn of(&self, kind: char, code: &str) -> Option<&'static str> {
        let name = |key: String| {
            Some(self.locale.text(Topic::Names, &key)).filter(|name| !name.is_empty())
        };
        let short = if self.short {
            name(format!("{kind}/{code}/short"))
        } else {
            None
        };
        short.or_else(|| name(format!("{kind}/{code}")))
    }

    /// The name of a language with its script, region and variants, as ICU makes it: "British
    /// English" if `dialect` and there is one, otherwise "English (United Kingdom)". With `codes`,
    /// the code stands for a part without a name.
    fn language(&self, tag: &str, dialect: bool, codes: bool) -> Option<String> {
        let mut parts = tag.split('-').peekable();
        let language = parts.next()?;
        let mut script =
            parts.next_if(|part| part.len() == 4 && part.as_bytes()[0].is_ascii_alphabetic());
        let mut region = parts.next_if(|part| part.len() == 2 || part.len() == 3);
        let variants = parts
            .map(str::to_ascii_uppercase)
            .collect::<Vec<_>>()
            .join("_");
        // The language with all of its script and region can have a name of its own.
        let own = dialect.then(|| {
            [Some(language), script, region]
                .into_iter()
                .flatten()
                .collect::<Vec<_>>()
                .join("-")
        });
        let own = own
            .filter(|code| code != language)
            .and_then(|code| self.of('L', &code));
        if own.is_some() {
            (script, region) = (None, None);
        }
        // ICU calls the language that is not known "root".
        let name = own.or_else(|| self.of('L', language).filter(|_| language != "und"));
        let name = name.or(codes.then_some(if language == "und" { "root" } else { language }))?;
        let mut rest = String::new();
        let pattern = self.locale.list(Topic::Names, "pattern");
        let [with_rest, with_more] = pattern[..] else {
            return Some(name.to_string());
        };
        let variants = Some(variants.as_str()).filter(|variants| !variants.is_empty());
        for (kind, code) in [('S', script), ('R', region), ('V', variants)] {
            let Some(code) = code else { continue };
            let part = self.of(kind, code).or(codes.then_some(code))?;
            let part = if with_rest.contains('（') {
                part.replace('（', "［").replace('）', "］")
            } else {
                part.replace('(', "[").replace(')', "]")
            };
            rest = if rest.is_empty() {
                part
            } else {
                fill(with_more, &rest, &part)
            };
        }
        Some(if rest.is_empty() {
            name.to_string()
        } else {
            fill(with_rest, name, &rest)
        })
    }

    fn calendar(&self, code: &str) -> Option<&'static str> {
        self.of(
            'C',
            match code {
                "gregory" => "gregorian",
                "ethioaa" => "ethiopic-amete-alem",
                code => code,
            },
        )
    }
}

/// A pattern with its two places filled in.
fn fill(pattern: &str, first: &str, second: &str) -> String {
    pattern
        .replace("{0}", "\0")
        .replace("{1}", second)
        .replace('\0', first)
}

fn resolved_options(i: &mut Interp, this: Value, _a: &[Value]) -> Result<Value, Value> {
    let o = brand_slot(i, &this, "__dn")?;
    let get = |k: &str| {
        o.borrow()
            .props
            .get(k)
            .map(|p| p.value())
            .unwrap_or(Value::Undefined)
    };
    let res = i.new_object();
    set_data(&res, "locale", get("__dn_locale"));
    set_data(&res, "style", get("__dn_style"));
    set_data(&res, "type", get("__dn_type"));
    set_data(&res, "fallback", get("__dn_fallback"));
    set_data(&res, "languageDisplay", get("__dn_langdisplay"));
    Ok(Value::Obj(res))
}
