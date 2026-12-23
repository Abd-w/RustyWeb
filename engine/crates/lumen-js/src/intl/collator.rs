//! `Intl.Collator`. The orders come from ICU4X.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::rc::Rc;

use icu_collator::options::{AlternateHandling, CaseLevel, CollatorOptions, Strength};
use icu_collator::preferences::{CollationCaseFirst, CollationNumericOrdering, CollationType};
use icu_collator::{CollatorBorrowed, CollatorPreferences};
use icu_locale_core::extensions::unicode::Value as Keyword;
use icu_locale_core::Locale;

use super::service::{
    brand_slot, get_option, install_supported_locales, instance_proto, read_locale_matcher,
    resolve_locale,
};
use super::{ab, arg, canonicalize_locale_list, coerce_options, make_service};
use crate::interpreter::Interp;
use crate::lstr::LStr;
use crate::value::{set_builtin, set_data, Gc, Value};

pub fn install(it: &mut Interp, ns: &Gc) {
    let (ctor, proto) = make_service(it, ns, "Collator", 0, construct);
    install_supported_locales(it, &ctor);
    it.def_method(&proto, "resolvedOptions", 0, resolved_options);
    install_compare_getter(it, &proto);
}

fn install_compare_getter(it: &mut Interp, proto: &Gc) {
    let g = it.make_native("get compare", 0, |i, this, _| {
        let o = brand_slot(i, &this, "__co")?;
        if let Some(f) = o.borrow().props.get("__co_bound").map(|p| p.value()) {
            return Ok(f);
        }
        let f = i.make_native("", 2, |i, that, a| {
            compare(i, &that, &arg(a, 0), &arg(a, 1))
        });
        let bound = crate::intl::numberformat::bind_this(i, Value::Obj(f), this.clone());
        set_builtin(&o, "__co_bound", bound.clone());
        Ok(bound)
    });
    proto.borrow_mut().props.insert(
        "compare",
        crate::value::Property::accessor_prop(Some(Value::Obj(g)), None, false, true),
    );
}

fn construct(i: &mut Interp, _t: Value, a: &[Value]) -> Result<Value, Value> {
    // Legacy service: callable without `new` (returns a fresh instance either way).
    let requested = canonicalize_locale_list(i, &arg(a, 0))?;
    let options = coerce_options(i, &arg(a, 1))?;
    let usage = get_option(i, &options, "usage", &["sort", "search"], Some("sort"))?.unwrap();
    read_locale_matcher(i, &options)?;
    let collation_opt = get_option(i, &options, "collation", &[], None)?;
    let numeric = {
        let v = ab(i.get_member(&options, "numeric"))?;
        if matches!(v, Value::Undefined) {
            None
        } else {
            Some(i.to_boolean(&v))
        }
    };
    let case_first = get_option(i, &options, "caseFirst", &["upper", "lower", "false"], None)?;
    let sensitivity = get_option(
        i,
        &options,
        "sensitivity",
        &["base", "accent", "case", "variant"],
        Some("variant"),
    )?
    .unwrap();
    let ignore_punct_opt = {
        let v = ab(i.get_member(&options, "ignorePunctuation"))?;
        if matches!(v, Value::Undefined) {
            None
        } else {
            Some(i.to_boolean(&v))
        }
    };
    let resolved = resolve_locale(i, &requested, &["co", "kn", "kf"]);
    // The language of the dictionary order without punctuation.
    let ignore_punct =
        ignore_punct_opt.unwrap_or_else(|| resolved.locale.split('-').next() == Some("th"));
    let kw = |k: &str| {
        resolved
            .keywords
            .iter()
            .find(|(kk, _)| kk == k)
            .map(|(_, v)| v.clone())
    };
    let numeric_opt = numeric;
    let case_first_opt = case_first.clone();
    // The option wins over the locale's -u- keyword; a bare -u-kn (empty value) means numeric=true.
    let numeric = numeric_opt.unwrap_or_else(|| match kw("kn") {
        Some(v) => v != "false",
        None => false,
    });
    let case_first = case_first_opt
        .clone()
        .or_else(|| kw("kf"))
        .unwrap_or_else(|| {
            let upper = matches!(resolved.locale.split('-').next(), Some("da" | "mt"));
            if upper { "upper" } else { "false" }.to_string()
        });
    // The `-u-co-` value must be a known collation type (never the reserved standard/search); an
    // unknown one falls back to "default".
    const COLLATIONS: [&str; 12] = [
        "compat", "dict", "emoji", "eor", "phonebk", "phonetic", "pinyin", "searchjl", "stroke",
        "trad", "unihan", "zhuyin",
    ];
    // A collation is *supported* per locale (phonebk for German; eor broadly). The `collation`
    // option overrides the -u-co extension when supported; an unsupported value is ignored.
    let res_lang = resolved
        .locale
        .split('-')
        .next()
        .unwrap_or("en")
        .to_string();
    let supported = |c: &str| supported_collation(&res_lang, c);
    let opt_co = collation_opt
        .filter(|c| COLLATIONS.contains(&c.as_str()) && supported(c))
        .filter(|_| usage == "sort");
    let ext_co = kw("co")
        .filter(|c| COLLATIONS.contains(&c.as_str()) && supported(c))
        .filter(|_| usage == "sort");
    let collation = opt_co
        .clone()
        .or_else(|| ext_co.clone())
        .unwrap_or_else(|| "default".to_string());

    // ResolveLocale: reflect the surviving `-u-` keywords in the resolved locale string. A keyword
    // survives when its value came from the locale extension and no differing option overrode it
    // (keys are emitted in alphabetical order: co, kf, kn).
    let mut additions: Vec<(&str, String)> = Vec::new();
    if let Some(co) = ext_co {
        if opt_co.as_ref().is_none_or(|o| *o == co) {
            additions.push(("co", co));
        }
    }
    if let Some(kf) = kw("kf") {
        if ["upper", "lower", "false"].contains(&kf.as_str())
            && case_first_opt.as_deref().is_none_or(|o| o == kf)
        {
            additions.push(("kf", kf));
        }
    }
    if let Some(kn) = kw("kn") {
        let kn_bool = kn != "false";
        if numeric_opt.is_none_or(|o| o == kn_bool) {
            // Canonical form: the `true` value is elided (`-u-kn`), `false` is spelled out.
            additions.push((
                "kn",
                if kn_bool {
                    String::new()
                } else {
                    "false".to_string()
                },
            ));
        }
    }
    let locale = if additions.is_empty() {
        resolved.locale.clone()
    } else {
        let ext: String = additions
            .iter()
            .map(|(k, v)| {
                if v.is_empty() {
                    format!("-{k}")
                } else {
                    format!("-{k}-{v}")
                }
            })
            .collect();
        format!("{}-u{}", resolved.locale, ext)
    };

    // ICU4X leaves out the orders for searching. The German one is that of the phone book. These
    // languages have about the same as for sorting, and the others the common one.
    const OWN_SEARCH: &str = "az bs da es fi fo gl hr is kl nb nn no se sk smn sv tr";
    let (used_locale, used) = match (usage.as_str(), res_lang.as_str()) {
        ("search", "de") => ("de", "phonebk"),
        ("search", language) if OWN_SEARCH.split(' ').any(|own| own == language) => (language, ""),
        ("search", _) => ("und", ""),
        _ => (
            resolved.locale.as_str(),
            collation.trim_start_matches("default"),
        ),
    };
    let flags = [
        numeric,
        ignore_punct,
        case_first == "upper",
        case_first == "lower",
    ];
    let settings = settings_text(used_locale, used, &sensitivity, flags);

    let obj = i.new_object();
    if let Some(proto) = instance_proto(i, "Intl.Collator")? {
        obj.borrow_mut().proto = Some(proto);
    }
    set_builtin(&obj, "__co", Value::Bool(true));
    set_builtin(&obj, "__co_settings", Value::from_string(settings));
    set_builtin(&obj, "__co_locale", Value::from_string(locale));
    set_builtin(&obj, "__co_usage", Value::from_string(usage));
    set_builtin(&obj, "__co_sensitivity", Value::from_string(sensitivity));
    set_builtin(&obj, "__co_ignorepunct", Value::Bool(ignore_punct));
    set_builtin(&obj, "__co_numeric", Value::Bool(numeric));
    set_builtin(&obj, "__co_collation", Value::from_string(collation));
    set_builtin(&obj, "__co_casefirst", Value::from_string(case_first));
    Ok(Value::Obj(obj))
}

fn compare(i: &mut Interp, this: &Value, a: &Value, b: &Value) -> Result<Value, Value> {
    let settings = settings_of(i, this)?;
    let a = ab(i.to_string(a))?;
    let b = ab(i.to_string(b))?;
    Ok(Value::Num(
        with_order(&settings, |order| order.compare(&a, &b)) as i32 as f64,
    ))
}

fn settings_of(i: &mut Interp, collator: &Value) -> Result<LStr, Value> {
    let o = brand_slot(i, collator, "__co")?;
    let settings = o.borrow().props.get("__co_settings").map(|p| p.value());
    match settings {
        Some(Value::Str(settings)) => Ok(settings),
        _ => Err(i.make_error("TypeError", "not a collator")),
    }
}

/// What decides an order, as a text: the locale and the options behind it.
fn settings_text(locale: &str, collation: &str, strength: &str, flags: [bool; 4]) -> String {
    let flags: String = flags
        .map(|flag| if flag { '1' } else { '0' })
        .iter()
        .collect();
    format!("{locale};{collation};{strength};{flags}")
}

struct Order {
    collator: CollatorBorrowed<'static>,
    /// For the usual options in a language with the usual order of ASCII: the places of its
    /// characters, twice as far apart as the characters are, with 1 added for capital letters.
    ascii: Option<Box<[u8; 128]>>,
}

impl Order {
    fn compare(&self, a: &str, b: &str) -> Ordering {
        if let Some(places) = &self.ascii {
            if let Some(result) = compare_ascii(places, a.as_bytes(), b.as_bytes()) {
                return result;
            }
        }
        self.collator.compare(a, b)
    }
}

/// `None` if a text has more than letters, numbers and common signs.
fn compare_ascii(places: &[u8; 128], a: &[u8], b: &[u8]) -> Option<Ordering> {
    let place = |c: u8| places.get(c as usize).copied().filter(|place| *place != 0);
    let mut by_case = Ordering::Equal;
    let mut result = None;
    for (a, b) in a.iter().zip(b) {
        let (a, b) = (place(*a)?, place(*b)?);
        if a != b {
            // What follows can still change the order, so it is looked at below.
            if a / 2 != b / 2 {
                result = Some(a.cmp(&b));
                break;
            }
            by_case = by_case.then(a.cmp(&b));
        }
    }
    // A mark after a letter can only change the order where the texts are the same so far.
    match result {
        Some(result) if a.is_ascii() && b.is_ascii() => Some(result),
        Some(_) => None,
        None => {
            let rest = &if a.len() > b.len() { a } else { b }[a.len().min(b.len())..];
            rest.iter()
                .all(|c| place(*c).is_some())
                .then(|| a.len().cmp(&b.len()).then(by_case))
        }
    }
}

thread_local! {
    /// The orders in use, by [`settings_text`].
    static ORDERS: RefCell<Vec<(Box<str>, Rc<Order>)>> = const { RefCell::new(Vec::new()) };
    /// The order of `en`.
    static DEFAULT_ORDER: Order = new_order("en;;variant;0000");
    /// The settings of the last `localeCompare` with a locale only.
    static LAST_LOCALE: RefCell<Option<(LStr, LStr)>> = const { RefCell::new(None) };
}

fn with_order<R>(settings: &str, f: impl FnOnce(&Order) -> R) -> R {
    let known = ORDERS.with_borrow(|orders| {
        Some(
            orders
                .iter()
                .find(|(known, _)| **known == *settings)?
                .1
                .clone(),
        )
    });
    let order = known.unwrap_or_else(|| {
        let order = Rc::new(new_order(settings));
        ORDERS.with_borrow_mut(|orders| {
            // Pages use a handful. Some make a new one for each comparison, always the same.
            if orders.len() == 16 {
                orders.remove(0);
            }
            orders.push((settings.into(), order.clone()));
        });
        order
    });
    f(&order)
}

fn new_order(settings: &str) -> Order {
    let mut parts = settings.split(';');
    let mut next = || parts.next().unwrap_or("");
    let (locale, collation, strength, flags) = (next(), next(), next(), next().as_bytes());
    let is = |at: usize| flags.get(at) == Some(&b'1');
    let locale = locale.parse::<Locale>().unwrap_or(Locale::UNKNOWN);
    let mut preferences = CollatorPreferences::from(&locale);
    preferences.collation_type = collation
        .parse::<Keyword>()
        .ok()
        .and_then(|value| CollationType::try_from(&value).ok());
    preferences.numeric_ordering = Some(if is(0) {
        CollationNumericOrdering::True
    } else {
        CollationNumericOrdering::False
    });
    preferences.case_first = Some(match (is(2), is(3)) {
        (true, _) => CollationCaseFirst::Upper,
        (_, true) => CollationCaseFirst::Lower,
        _ => CollationCaseFirst::False,
    });
    let mut options = CollatorOptions::default();
    let (level, case_level) = match strength {
        "base" => (Strength::Primary, CaseLevel::Off),
        "accent" => (Strength::Secondary, CaseLevel::Off),
        "case" => (Strength::Primary, CaseLevel::On),
        _ => (Strength::Tertiary, CaseLevel::Off),
    };
    options.strength = Some(level);
    options.case_level = Some(case_level);
    options.alternate_handling = Some(if is(1) {
        AlternateHandling::Shifted
    } else {
        AlternateHandling::NonIgnorable
    });
    // The data is in the program, and has an order for every language.
    let collator =
        CollatorBorrowed::try_new(preferences, options).expect("the data of the program");
    let usual = matches!(
        locale.id.language.as_str(),
        "de" | "en" | "es" | "fr" | "it" | "ja" | "ko" | "nl" | "pl" | "pt" | "ru" | "uk" | "zh"
    );
    let ascii = (usual && settings.ends_with(";;variant;0000")).then(|| ascii_places(&collator));
    Order { collator, ascii }
}

fn ascii_places(collator: &CollatorBorrowed) -> Box<[u8; 128]> {
    let text = |c: &u8| char::from(*c).to_string();
    let mut signs: Vec<u8> = (b' '..0x7f).filter(|c| !c.is_ascii_uppercase()).collect();
    signs.sort_by(|a, b| collator.compare(&text(a), &text(b)));
    let mut places = Box::new([0; 128]);
    for (n, c) in signs.iter().enumerate() {
        places[*c as usize] = (n as u8 + 1) * 2;
        if c.is_ascii_lowercase() {
            places[c.to_ascii_uppercase() as usize] = (n as u8 + 1) * 2 + 1;
        }
    }
    places
}

/// `String.prototype.localeCompare(that)` without locales or options, which has the order of `en`.
pub(crate) fn compare_default(a: &str, b: &str) -> Ordering {
    DEFAULT_ORDER.with(|order| order.compare(a, b))
}

/// `String.prototype.localeCompare(that, locale)`. Pages sort with it, so the collator is only
/// made when the locale changes.
pub(crate) fn compare_in(
    i: &mut Interp,
    a: &str,
    b: &str,
    locale: &LStr,
) -> Result<Ordering, Value> {
    let last = LAST_LOCALE.with_borrow(|last| {
        last.as_ref()
            .filter(|(l, _)| l == locale)
            .map(|(_, s)| s.clone())
    });
    let settings = match last {
        Some(settings) => settings,
        None => {
            let collator = construct(i, Value::Undefined, &[Value::Str(locale.clone())])?;
            let settings = settings_of(i, &collator)?;
            LAST_LOCALE.set(Some((locale.clone(), settings.clone())));
            settings
        }
    };
    Ok(with_order(&settings, |order| order.compare(a, b)))
}

fn resolved_options(i: &mut Interp, this: Value, _a: &[Value]) -> Result<Value, Value> {
    let o = brand_slot(i, &this, "__co")?;
    let get = |k: &str| {
        o.borrow()
            .props
            .get(k)
            .map(|p| p.value())
            .unwrap_or(Value::Undefined)
    };
    let res = i.new_object();
    set_data(&res, "locale", get("__co_locale"));
    set_data(&res, "usage", get("__co_usage"));
    set_data(&res, "sensitivity", get("__co_sensitivity"));
    set_data(&res, "ignorePunctuation", get("__co_ignorepunct"));
    set_data(&res, "collation", get("__co_collation"));
    set_data(&res, "numeric", get("__co_numeric"));
    set_data(&res, "caseFirst", get("__co_casefirst"));
    Ok(Value::Obj(res))
}

/// Whether a language has a collation, as the data in the program does.
pub(super) fn supported_collation(lang: &str, c: &str) -> bool {
    match c {
        "eor" | "emoji" => true,
        "phonebk" => lang == "de",
        "compat" => lang == "ar",
        "trad" => matches!(lang, "bn" | "es" | "fi" | "kn" | "sv" | "vi"),
        "dict" => lang == "si",
        "phonetic" => lang == "ln",
        "searchjl" => lang == "ko",
        "pinyin" | "stroke" | "zhuyin" => lang == "zh",
        "unihan" => matches!(lang, "ja" | "ko" | "zh"),
        _ => false,
    }
}
