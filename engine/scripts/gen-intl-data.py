#!/usr/bin/env python3
"""Generates the language data of `Intl` from the CLDR JSON packages.

    gen-intl-data.py CLDR_DIR

CLDR_DIR holds the unpacked npm packages, one folder each, named without "cldr-": core, dates-full, numbers-full,
units-full, misc-full, localenames-full and the cal-*-full packages. All must have the version in CLDR_VERSION:
that is the version of the ICU that Node and Chrome use for our test values.

Writes two files into crates/lumen-js/src/intl/cldr/. `src/intl/cldr.rs` documents their layout and reads them:

  locales.bin      what differs by language: names, patterns, symbols; one compressed block per language and topic
  supplement.txt   what does not: plural rules, day periods, calendar and clock preferences, time zone history
"""

import json
import os
import re
import struct
import sys
import zlib

CLDR_VERSION = "48.0.0"

# Languages that CLDR has some data for but ICU leaves out (Intl.DateTimeFormat.supportedLocalesOf rejects them).
NOT_IN_ICU = set(
    """aa ab an ann apc arn bal bew bgn blt bqi bss byn cad cch cho cic co cop cu dv frr gez gn hnj ht io iu jbo kaa
    kaj kcg kek ken kpe la lld ltg lzz mdf mhn mic moh mus mww myv nr nv ny oka osa pap pi pis quc rhg rif sdh sgs sid
    skr sma smj sms ss ssy suz tig tpi trv trw ts und ve vo wa wal wbp
    az-Arab be-tarask bm-Nkoo ca-ES-valencia el-polyton en-Dsrt en-Shaw ha-Arab ku-Arab mn-Mong mni-Mtei ms-Arab nb-NO
    nb-SJ sat-Deva zh-Latn""".split()
)

# The separators inside values. No CLDR string contains them.
LIST = "\x1f"
PAIR = "\x1e"

CATS = ["zero", "one", "two", "few", "many", "other"]
WIDTHS = [("wide", "w"), ("abbreviated", "a"), ("narrow", "n")]
STYLES = ["full", "long", "medium", "short"]
DAYS = ["sun", "mon", "tue", "wed", "thu", "fri", "sat"]
DAY_PERIODS = ["midnight", "noon", "am", "pm", "morning1", "morning2", "afternoon1", "afternoon2", "evening1",
               "evening2", "night1", "night2"]
APPEND_ITEMS = ["Era", "Year", "Quarter", "Month", "Week", "Day-Of-Week", "Day", "Hour", "Minute", "Second", "Timezone"]

# CLDR's name of a calendar's file, and our key. The other Islamic calendars have the data of "islamic".
CALENDARS = {
    "gregorian": ("dates-full", "gregory"),
    "generic": ("dates-full", "generic"),
    "buddhist": ("cal-buddhist-full", "buddhist"),
    "chinese": ("cal-chinese-full", "chinese"),
    "coptic": ("cal-coptic-full", "coptic"),
    "dangi": ("cal-dangi-full", "dangi"),
    "ethiopic": ("cal-ethiopic-full", "ethiopic"),
    "ethiopic-amete-alem": ("cal-ethiopic-full", "ethioaa"),
    "hebrew": ("cal-hebrew-full", "hebrew"),
    "indian": ("cal-indian-full", "indian"),
    "islamic": ("cal-islamic-full", "islamic"),
    "japanese": ("cal-japanese-full", "japanese"),
    "persian": ("cal-persian-full", "persian"),
    "roc": ("cal-roc-full", "roc"),
}

# The units of ECMA-402 (src/units.rs) and CLDR's compound units that a "-per-" of them can name.
UNITS = """acre bit byte celsius centimeter day degree fahrenheit fluid-ounce foot gallon gigabit gigabyte gram hectare
    hour inch kilobit kilobyte kilogram kilometer liter megabit megabyte meter microsecond mile mile-scandinavian
    milliliter millimeter millisecond minute month nanosecond ounce percent petabyte pound second stone terabit
    terabyte week yard year liter-per-kilometer mile-per-gallon kilometer-per-hour meter-per-second
    mile-per-hour""".split()

# Where ICU's data, which has fixes from after the CLDR release, shows something else than the packages.
WIDE_AM_PM = ["ko", "ps"]
JOINS = {
    "zh-Hant": ["{1} {0}", "{1} {0}", "{1} {0}", "{1}\u2009{0}"],
    "yue": ["{1} {0}", "{1} {0}", "{1} {0}", "{1}\u2009{0}"],
    "yue-Hans": ["{1} {0}"] * 4,
    "fr-ML": ["{1} 'à' {0}", "{1} 'à' {0}", "{1}, {0}", "{1} {0}"],
}
# For calendars other than the Gregorian, ICU has no times of these locales, and uses the plainest 24-hour ones.
ROOT_TIMES = """af-NA bgc bho bo-IN csw ff-Adlm-GH ff-Adlm-GM ff-Adlm-LR ff-Adlm-MR ff-Adlm-SL ff-Latn-GH ff-Latn-GM
    ff-Latn-LR ff-Latn-MR ff-Latn-SL fr-DJ fr-DZ fr-MR fr-SY fr-TD fr-TN fr-VU gaa ha-GH kl ko-CN lkt lrc-IQ ne-IN pt-MO
    raj sat sd-Arab st-LS sv-FI tok tr-CY yrl-CO yrl-VE""".split()
ROOT_TIMES_CHINESE = """ak am ar as bem bg bn brx ccp ceb chr ckb da doi dz ee el en-DK en-FI en-ID es eu fa fil fr-CA
    haw hi-Deva hsb kab km kok ks kxv mai mi ml mni mr ms-ID my naq nus om or pa ps qu sa sd si smn so sq su syr te ti to
    ur uz vai xnr yo""".split()
SAME_JOINS = ["ba", "hu", "tyv", "vec", "xnr"]

# An hour with a time zone: ICU has the word or letter for "hour" only in these languages.
HOUR_WORD_WITH_ZONE = """ba bg br cv de dsb eo fr hsb ie ja ko kok-Latn mn my nb nn no sq syr tr tyv vec yue zh zh-Hans
    zh-Hant-HK zh-Hant-MO""".split()
HOUR_WITH_ZONE = {
    "el": "HH (vvvv)", "eu": "HH (v)", "fa": "HH (v)", "hr": "HH (v)", "ml": "v HH", "si": "v HH", "vi": "HH 'giờ' v",
    "zh-Hant": "HH時 v",
}

FIELDS = "era year quarter month week weekday day dayperiod hour minute second zone".split()
RELATIVE_FIELDS = "year quarter month week day hour minute second".split()

root = sys.argv[1]
out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../crates/lumen-js/src/intl/cldr")


def load(path):
    with open(os.path.join(root, path), encoding="utf-8") as f:
        return json.load(f)


def supplemental(name):
    return load(f"core/supplemental/{name}.json")["supplemental"]


for package in ["core", "localenames-full", "numbers-full", "units-full", "misc-full",
                *{p for p, _ in CALENDARS.values()}]:
    version = load(f"{package}/package.json")["version"]
    assert version == CLDR_VERSION, f"{package} is version {version}, not {CLDR_VERSION}"



def in_icu(locale):
    parts = locale.split("-")
    return not any("-".join(parts[:n]) in NOT_IN_ICU for n in range(1, len(parts) + 1))


LOCALES = sorted(filter(in_icu, os.listdir(os.path.join(root, "dates-full/main"))))
# The locales whose data is that of the locale without the last part ("de-DE"). CLDR leaves out their files.
DEFAULT_LOCALES = sorted(filter(in_icu, load("core/defaultContent.json")["defaultContent"]))
CLDR_PARENTS = supplemental("parentLocales")["parentLocales"]["parentLocale"]


def storage_parent(locale):
    """The locale of the same language that `locale` is stored as a difference from."""
    parent = CLDR_PARENTS.get(locale)
    if parent in LOCALES and parent.split("-")[0] == locale.split("-")[0]:
        return parent
    while "-" in locale:
        locale = locale.rsplit("-", 1)[0]
        if locale in LOCALES:
            return locale
    return None


def cldr_parent(locale):
    """The locale that ICU looks in next."""
    if locale in CLDR_PARENTS:
        return CLDR_PARENTS[locale] if CLDR_PARENTS[locale] != "root" else "und"
    return locale.rsplit("-", 1)[0] if "-" in locale else (None if locale == "und" else "und")


def joined(items):
    items = ["" if i is None else i for i in items]
    assert not any(LIST in i or PAIR in i or "\n" in i or "\t" in i for i in items), items
    return LIST.join(items)


def pairs(items):
    return LIST.join(k + PAIR + v for k, v in items)


def plurals(table, prefix):
    """The strings by plural category; "=0" and "=1" are exact values. Categories equal to "other" are left out."""
    other = table.get(prefix + "other")
    found = []
    for cat in CATS + ["0", "1"]:
        text = table.get(prefix + cat)
        if text is not None and (cat == "other" or text != other):
            found.append((cat if cat in CATS else "=" + cat, text))
    return pairs(found)


# ----- dates ------------------------------------------------------------------------------------------------------------

calendar_cache = {}


def calendar(locale, name):
    key = (locale, name)
    if key not in calendar_cache:
        data = load(f"{CALENDARS[name][0]}/main/{locale}/ca-{name}.json")
        calendar_cache[key] = data["main"][locale]["dates"]["calendars"][name]
    return calendar_cache[key]


def closest(names, locale):
    """The longest of the names that is the locale or a parent of it."""
    return max((n for n in names if locale == n or locale.startswith(n + "-")), key=len, default=None)


def available(locale, name):
    formats = calendar(locale, name)["dateTimeFormats"]["availableFormats"]
    kept = closest(HOUR_WORD_WITH_ZONE, locale) or ""
    changed = closest(HOUR_WITH_ZONE, locale) or ""
    if "Hv" in formats and len(changed) >= len(kept):
        formats = formats | {"Hv": HOUR_WITH_ZONE.get(changed, "HH v")}
    return formats


def available_in_order(locale, name):
    """The available formats in the order that ICU meets them: the locale's own, then each parent's. The order decides
    between two formats that fit a request equally well. A locale's own formats are those that differ from its parent."""
    order = []
    for source in [name] if name in ("gregorian", "generic") else [name, "generic"]:
        at = locale
        while at is not None:
            parent = cldr_parent(at)
            if source not in ("gregorian", "generic"):
                below = [available(at, "generic")] + ([available(parent, source)] if parent else [])
            else:
                below = [available(parent, source)] if parent else [{}]
            here = available(at, source)
            order += [k for k in sorted(here) if k not in order and all(b.get(k) != here[k] for b in below)]
            at = parent
    formats = available(locale, name)
    order += [k for k in sorted(formats) if k not in order]
    # Left out: week formats, which Intl cannot ask for, and variants with only ASCII characters.
    return pairs([(k, formats[k]) for k in order if k in formats and "-" not in k and "W" not in k])


def pattern(p):
    """A date pattern, with the numbering system it asks for in front."""
    return p if isinstance(p, str) else "{" + p["_numbers"] + "}" + p["_value"]


def dates(locale, name):
    data = calendar(locale, name)
    prefix = CALENDARS[name][1]
    entries = {}
    if name != "generic":
        for context, c in [("format", "f"), ("stand-alone", "s")]:
            for width, w in WIDTHS:
                months = data["months"][context][width]
                numbers = [k for k in months if k.isdigit()]
                names = [months[k] for k in sorted(numbers, key=int)]
                if "7-yeartype-leap" in months:
                    names.append(months["7-yeartype-leap"])
                entries[f"{prefix}/M{c}{w}"] = joined(names)
                entries[f"{prefix}/E{c}{w}"] = joined(data["days"][context][width][d] for d in DAYS)
                if context == "format":
                    periods = dict(data["dayPeriods"][context][width])
                    if width == "abbreviated" and locale.split("-")[0] in WIDE_AM_PM:
                        periods |= {k: data["dayPeriods"][context]["wide"][k] for k in ["am", "pm"]}
                    entries[f"{prefix}/B{w}"] = joined(periods.get(p, "") for p in DAY_PERIODS)
                if "monthPatterns" in data:
                    entries[f"{prefix}/L{c}{w}"] = data["monthPatterns"][context][width]["leap"]
        if "monthPatterns" in data:
            entries[f"{prefix}/Ln"] = data["monthPatterns"]["numeric"]["all"]["leap"]
            years = data["cyclicNameSets"]["years"]["format"]["abbreviated"]
            entries[f"{prefix}/U"] = joined(years[str(i)] for i in range(1, 61))
        if "eras" in data:
            for kind, w in [("eraNames", "w"), ("eraAbbr", "a"), ("eraNarrow", "n")]:
                eras = {int(k): v for k, v in data["eras"][kind].items() if k.isdigit()}
                # Of the 237 Japanese eras we use the last five (from Meiji on).
                first = 232 if name == "japanese" else 0
                entries[f"{prefix}/G{w}"] = joined(eras.get(i, "") for i in range(first, max(eras) + 1))
    styles = {s: pattern(data["dateFormats"][s]) for s in STYLES}
    if name == "dangi" and locale.startswith("zh"):
        styles = {s: pattern(calendar(locale, "chinese")["dateFormats"][s]) for s in STYLES}
    entries[f"{prefix}/D"] = joined(styles[s] for s in STYLES)
    entries[f"{prefix}/T"] = joined(pattern(data["timeFormats"][s]) for s in STYLES)
    formats = data["dateTimeFormats"]
    if name == "gregorian":
        joins = [data["dateTimeFormats-atTime"]["standard"][s] for s in STYLES]
        entries["gregory/J"] = joined(
            JOINS.get(closest(JOINS, locale), joins)
            # The last one is for ranges of times on one day.
            + ["{1} {0}" if closest(["zh-Hant", "yue"], locale) in ("zh-Hant", "yue") else formats["medium"]]
        )
    else:
        # ICU has the first kind of joins only for this calendar, and falls back to the second.
        gregorian = calendar(locale, "gregorian")["dateTimeFormats"]
        at_time = calendar(locale, "gregorian")["dateTimeFormats-atTime"]["standard"]
        own = all(at_time[s] == gregorian[s] for s in STYLES) and locale.split("-")[0] not in SAME_JOINS
        entries[f"{prefix}/J"] = joined(formats[s] for s in STYLES) if own else "@gregory"
        if closest(ROOT_TIMES, locale) or name in ("chinese", "dangi") and closest(ROOT_TIMES_CHINESE, locale):
            entries[f"{prefix}/T"] = joined(["HH:mm:ss zzzz", "HH:mm:ss z", "HH:mm:ss", "HH:mm"])
    entries[f"{prefix}/A"] = available_in_order(locale, name)
    entries[f"{prefix}/P"] = joined(formats["appendItems"][i] for i in APPEND_ITEMS)
    intervals = formats["intervalFormats"]
    entries[f"{prefix}/I"] = pairs(
        [("", intervals["intervalFormatFallback"])]
        + [
            (f"{skeleton}/{field}", text)
            for skeleton, fields in sorted(intervals.items())
            if isinstance(fields, dict)
            for field, text in sorted(fields.items())
        ]
    )
    if name != "gregorian":
        # Most calendars share most of their data. An entry that only names the calendar it equals is short.
        for other in ["generic", "gregorian"]:
            if other != name:
                same = dates(locale, other)
                for key in list(entries):
                    twin = CALENDARS[other][1] + key[len(prefix):]
                    if same.get(twin) == entries[key]:
                        entries[key] = "@" + CALENDARS[other][1]
    return entries


def fields(locale):
    data = load(f"dates-full/main/{locale}/dateFields.json")["main"][locale]["dates"]["fields"]
    entries = {}
    for field in FIELDS:
        for suffix, w in [("", "l"), ("-short", "s"), ("-narrow", "n")]:
            entry = data[field + suffix]
            entries[f"{field}/{w}"] = entry["displayName"]
            if field in RELATIVE_FIELDS:
                named = {int(k[14:]): v for k, v in entry.items() if k.startswith("relative-type-")}
                entries[f"{field}/{w}r"] = pairs([(str(k), named[k]) for k in sorted(named)])
                for tense in ["future", "past"]:
                    entries[f"{field}/{w}{tense[0]}"] = plurals(
                        entry["relativeTime-type-" + tense], "relativeTimePattern-count-"
                    )
    return entries


# ----- numbers and lists ------------------------------------------------------------------------------------------------


def compact(table, currency):
    """The patterns for 10^3 ... 10^14 by plural category."""
    powers = [str(10**n) for n in range(3, 15)]
    rows = {}
    for cat in CATS + ["1"]:
        row = [table.get(f"{p}-count-{cat}") for p in powers]
        if any(r is not None for r in row):
            other = [table.get(f"{p}-count-other") for p in powers]
            rows[cat if cat in CATS else "=" + cat] = ["" if r is None or r == o and cat != "other" else r
                                                       for r, o in zip(row, other)]
    return {k: joined(v) for k, v in rows.items() if any(v)}


# The space between letters of a currency and a digit; the engine knows this rule, as it is the same everywhere.
SPACING = {"currencyMatch": "[[:^S:]&[:^Z:]]", "surroundingMatch": "[:digit:]", "insertBetween": "\u00a0"}


# ICU has the separators of the locale that a currency's own pattern was made for.
OWN_SEPARATORS = {"en": [".", ","], "en-AT": [",", "."]}
# Where ICU has another separator between groups of digits than the packages.
GROUP_SEPARATORS = {"fr-CH": "'"}


def numbers(locale):
    data = load(f"numbers-full/main/{locale}/numbers.json")["main"][locale]["numbers"]
    entries = {
        "nu": joined([data["defaultNumberingSystem"], data["otherNumberingSystems"].get("native", "")]),
        "min2": data["minimumGroupingDigits"],
        "misc": joined(data["miscPatterns-numberSystem-latn"][k] for k in ["approximately", "atLeast", "range"]),
    }
    for key, symbols in data.items():
        if not key.startswith("symbols-numberSystem-"):
            continue
        ns = key.rsplit("-", 1)[1]
        if locale in GROUP_SEPARATORS:
            symbols = {**symbols, "group": GROUP_SEPARATORS[locale]}
        entries[f"{ns}/S"] = joined(
            symbols.get(s, "")
            for s in """decimal group percentSign plusSign minusSign approximatelySign exponential
            superscriptingExponent perMille infinity nan timeSeparator currencyDecimal currencyGroup""".split()
        )
        decimal = data[f"decimalFormats-numberSystem-{ns}"]
        currency = data[f"currencyFormats-numberSystem-{ns}"]
        entries[f"{ns}/P"] = joined([
            decimal["standard"],
            data[f"percentFormats-numberSystem-{ns}"]["standard"],
            data[f"scientificFormats-numberSystem-{ns}"]["standard"],
            currency["standard"],
            currency["accounting"],
        ])
        assert all(s == SPACING for s in currency["currencySpacing"].values()), locale
        spans = data[f"miscPatterns-numberSystem-{ns}"]["range"]
        if ns != "latn" and spans != data["miscPatterns-numberSystem-latn"]["range"]:
            entries[f"{ns}/R"] = spans
        entries[f"{ns}/N"] = plurals(currency, "unitPattern-count-")
        for name, table in [
            ("Cs", decimal.get("short", {}).get("decimalFormat", {})),
            ("Cl", decimal.get("long", {}).get("decimalFormat", {})),
            ("Cc", currency.get("short", {}).get("standard", {})),
        ]:
            for cat, row in compact(table, name == "Cc").items():
                entries[f"{ns}/{name}/{cat}"] = row
    # CLDR's root has these, but the packages only list them for the locales that use them.
    for ns, symbols in [
        ("arab", "٫ ٬ ٪\u061c \u061c+ \u061c- ~ اس × ؉ ∞ NaN :"),
        ("arabext", "٫ ٬ ٪ \u200e+\u200e \u200e-\u200e ~ ×۱۰^ × ؉ ∞ NaN :"),
    ]:
        entries.setdefault(f"{ns}/S", joined(symbols.split(" ") + ["", ""]))
    decimal = data["decimalFormats-numberSystem-latn"]["standard"]
    entries.setdefault("arab/P", joined([decimal, "#,##0%", "#E0", "#,##0.00\u00a0¤", "#,##0.00\u00a0¤"]))
    lists = load(f"misc-full/main/{locale}/listPatterns.json")["main"][locale]["listPatterns"]
    for kind, k in [("standard", "c"), ("or", "d"), ("unit", "u")]:
        for suffix, w in [("", "l"), ("-short", "s"), ("-narrow", "n")]:
            p = lists[f"listPattern-type-{kind}{suffix}"]
            entries[f"list/{k}{w}"] = joined([p["2"], p["start"], p["middle"], p["end"]])
    if locale == "my":
        for ns in ["latn", "mymr"]:
            entries[f"{ns}/N"] = "other" + PAIR + "{0} {1}"  # as in ICU
    # A few currencies have a pattern of their own.
    for code, c in currency_data(locale).items():
        if {"pattern", "decimal", "group"} & c.keys():
            usual = OWN_SEPARATORS.get(closest(OWN_SEPARATORS, locale), ["", ""])
            standard = data["currencyFormats-numberSystem-latn"]["standard"]
            own = joined([c.get("pattern", standard), c.get("decimal", usual[0]), c.get("group", usual[1]), code])
            # For a locale with a region, ICU starts with the region's currency, and keeps its pattern for others that
            # have none.
            entries["own" if region_currency(locale) == code else f"own/{code}"] = own
    return entries


def region_currency(locale):
    """The currency in use in a locale's region."""
    region = locale.split("-")[-1]
    if not region.isupper():
        region = supplemental_likely().get(locale, "").split("-")[-1]
    used = supplemental("currencyData")["currencyData"]["region"].get(region, [])
    return next((c for entry in used for c, use in entry.items() if "_to" not in use and "_tender" not in use), None)


def currency_data(locale):
    return load(f"numbers-full/main/{locale}/currencies.json")["main"][locale]["numbers"]["currencies"]


def currencies(locale):
    entries = {}
    for code, c in currency_data(locale).items():
        name = c.get("displayName", "")
        forms = plurals(c, "displayName-count-")
        if forms == "other" + PAIR + name:
            forms = ""
        entries[code] = joined([c.get("symbol", ""), c.get("symbol-alt-narrow", ""), name]) + LIST + forms
        entries[code] = entries[code].rstrip(LIST)
    return {k: v for k, v in entries.items() if v}


def units(locale):
    data = load(f"units-full/main/{locale}/units.json")["main"][locale]["units"]
    entries = {}
    for width, w in [("long", "l"), ("short", "s"), ("narrow", "n")]:
        table = data[width]
        by_name = {k.split("-", 1)[1]: v for k, v in table.items() if "-" in k}
        entries[f"per/{w}"] = table["per"]["compoundUnitPattern"]
        for unit in UNITS:
            u = by_name[unit]
            entries[f"{unit}/{w}"] = u.get("perUnitPattern", "") + LIST + plurals(u, "unitPattern-count-")
    return entries


# ----- time zones -------------------------------------------------------------------------------------------------------

metazone_data = supplemental("metaZones")["metaZones"]


def leaves(tree, prefix="", is_leaf=lambda v: "_type" in v):
    for key, value in tree.items():
        if is_leaf(value):
            yield prefix + key, value
        else:
            yield from leaves(value, prefix + key + "/", is_leaf)


def zone_names(entry):
    return [entry.get(w, {}).get(k, "") for w in ["long", "short"] for k in ["standard", "daylight", "generic"]]


zone_regions = {}
for alias_id, zone in load("bcp47/bcp47/timezone.json")["keyword"]["u"]["tz"].items():
    if isinstance(zone, dict) and "_alias" in zone:
        # The short id of a zone starts with its country, unless it says otherwise.
        region = zone.get("_region") or ("001" if zone["_alias"].startswith("Etc/") else alias_id[:2].upper())
        for name in zone["_alias"].split():
            zone_regions[name] = (zone["_alias"].split()[0], region, "_deprecated" in zone)


def zones(locale):
    data = load(f"dates-full/main/{locale}/timeZoneNames.json")["main"][locale]["dates"]["timeZoneNames"]
    territories = {}
    if locale != "und":
        names = load(f"localenames-full/main/{locale}/territories.json")["main"][locale]["localeDisplayNames"]
        territories = names["territories"]
    entries = {
        "fmt": joined([data["hourFormat"], data["gmtFormat"], data["gmtZeroFormat"], data["regionFormat"],
                       data["fallbackFormat"]])
    }
    for name, zone in leaves(data["zone"]):
        city = zone.get("exemplarCity", "")
        if city == name.rsplit("/", 1)[1].replace("_", " "):
            city = ""
        text = joined([city] + zone_names(zone)).rstrip(LIST)
        if text:
            entries["z/" + name] = text
    for name, zone in data.get("metazone", {}).items():
        text = joined(zone_names(zone)).rstrip(LIST)
        if text:
            entries["m/" + name] = text
    for region in sorted({r for _, r, _ in zone_regions.values()}):
        if region in territories:
            entries["r/" + region] = territories[region]
    return entries


# ----- names of languages and regions -----------------------------------------------------------------------------------


def names(locale):
    """The names of languages, scripts, regions, variants and calendars, each kind with its letter in front."""
    entries = {}

    def add(kind, table, other_forms=()):
        for code, name in table.items():
            code, _, form = code.partition("-alt-")
            # "ku-menu-core" and the like are parts for menus.
            if "-menu-" not in code and form in ("", *other_forms):
                entries[f"{kind}/{code}" + (form and "/" + form)] = name

    def table(file):
        # A locale without names of a kind has no file for it.
        path = f"localenames-full/main/{locale}/{file}.json"
        if not os.path.exists(os.path.join(root, path)):
            return {}
        return load(path)["main"][locale]["localeDisplayNames"]

    add("L", table("languages").get("languages", {}), ["short"])
    add("S", table("scripts").get("scripts", {}), ["short"])
    add("R", table("territories").get("territories", {}), ["short"])
    add("V", table("variants").get("variants", {}))
    others = table("localeDisplayNames")
    add("C", others.get("types", {}).get("calendar", {}))
    patterns = others["localeDisplayPattern"]
    entries["pattern"] = joined([patterns["localePattern"], patterns["localeSeparator"]])
    return entries


# ----- the locale file --------------------------------------------------------------------------------------------------


def write_locales():
    topics = {
        "g": lambda l: {**dates(l, "gregorian"), **dates(l, "generic"), **fields(l)},
        "c": lambda l: {k: v for name in CALENDARS if name not in ("gregorian", "generic")
                        for k, v in dates(l, name).items()},
        "n": numbers,
        "m": currencies,
        "u": units,
        "z": zones,
        "l": names,
    }
    languages = {"und": ["und"]}
    for locale in LOCALES:
        languages.setdefault(locale.split("-")[0], []).append(locale)
    index, blocks, sizes = [], b"", {}
    common = {topic: topics[topic]("und") for topic in topics}
    for language in sorted(languages):
        # Parents first.
        members = sorted(languages[language], key=lambda l: (l != language, l not in CLDR_PARENTS.values(), l))
        for topic in sorted(topics):
            full, text = {}, ""
            for locale in members:
                full[locale] = topics[topic](locale)
                base = full.get(storage_parent(locale), common[topic] if locale != "und" else {})
                rows = [f"{k}\t{v}\n" for k, v in sorted(full[locale].items()) if base.get(k) != v]
                rows += [f"{k}\t\n" for k in base if k not in full[locale]]
                text += f"\t{locale}\t{storage_parent(locale) or ''}\n" + "".join(sorted(rows))
            raw = text.encode()
            deflate = zlib.compressobj(9, zlib.DEFLATED, -15, 9)
            packed = deflate.compress(raw) + deflate.flush()
            assert "\n\n" not in text
            index.append(struct.pack("<3sBII", language.encode(), ord(topic), len(blocks), len(raw)))
            blocks += packed
            sizes[topic] = sizes.get(topic, 0) + len(packed)
        calendar_cache_trim(language)
    with open(os.path.join(out_dir, "locales.bin"), "wb") as f:
        f.write(struct.pack("<I", len(index)) + b"".join(index) + blocks)
    print("compressed bytes by topic:", sizes)


def calendar_cache_trim(language):
    for key in [k for k in calendar_cache if k[0].split("-")[0] == language and k[0] != "und"]:
        del calendar_cache[key]


# ----- the supplement ---------------------------------------------------------------------------------------------------


def rule(text):
    return re.sub(r"\s*([=%,]|!=|\.\.)\s*", r"\1", text.split("@")[0].strip())


def minutes(date):
    """A CLDR time of the metazone history ("1971-10-31 02:00", UTC) in minutes since 1970."""
    import calendar as c
    import time

    return c.timegm(time.strptime(date, "%Y-%m-%d %H:%M")) // 60


def supplemental_likely():
    return supplemental("likelySubtags")["likelySubtags"]


def write_supplement():
    lines = ["# Generated by scripts/gen-intl-data.py from CLDR " + CLDR_VERSION + ". DO NOT EDIT.",
             "# Copyright (c) 1991-2025 Unicode, Inc. Unicode License v3; see LICENSE-UNICODE."]

    def section(name, rows):
        lines.append("[" + name + "]")
        lines.extend(" ".join(r) if isinstance(r, tuple) else r for r in rows)

    # The locales that Intl supports, and in a second word the locale that has the data where it is another one.
    data_of = {locale: locale for locale in LOCALES}
    for locale in DEFAULT_LOCALES:
        data_of[locale] = locale
        while data_of[locale] not in LOCALES:
            data_of[locale] = data_of[locale].rsplit("-", 1)[0]
    data_of["no-NO"] = "no"
    # A locale with a script and a region can be named without the script. Of two such, the likely one is meant.
    likely = supplemental_likely()
    for locale in sorted(data_of):
        language, *rest = locale.split("-")
        if len(rest) == 2:
            short = f"{language}-{rest[1]}"
            if short not in data_of or likely.get(short, likely[language]).split("-")[1] == rest[0]:
                data_of[short] = data_of[locale]
    section("locales", [(k,) if k == v else (k, v) for k, v in sorted(data_of.items())])
    for name, file, key in [("cardinal", "plurals", "plurals-type-cardinal"),
                            ("ordinal", "ordinals", "plurals-type-ordinal")]:
        by_rules = {}
        for language, rules in supplemental(file)[key].items():
            text = ";".join(f"{c}:{rule(rules['pluralRule-count-' + c])}" for c in CATS[:-1]
                            if "pluralRule-count-" + c in rules)
            by_rules.setdefault(text, []).append(language)
        section(name, [",".join(v) + "\t" + k for k, v in sorted(by_rules.items(), key=lambda i: i[1])])
    by_ranges = {}
    for language, ranges in supplemental("pluralRanges")["plurals"].items():
        text = " ".join("{}{}{}".format(*(CATS.index(p) for p in [*k[18:].split("-end-"), v]))
                        for k, v in ranges.items())
        by_ranges.setdefault(text, []).append(language)
    section("ranges", [",".join(v) + "\t" + k for k, v in sorted(by_ranges.items(), key=lambda i: i[1])])
    by_periods = {}
    for language, periods in supplemental("dayPeriods")["dayPeriodRuleSet"].items():
        text = " ".join(
            p + "=" + (r["_at"][:2] if "_at" in r else r["_from"][:2] + "-" + r["_before"][:2])
            for p, r in sorted(periods.items())
        )
        by_periods.setdefault(text, []).append(language)
    section("dayPeriods", [",".join(v) + "\t" + k for k, v in sorted(by_periods.items(), key=lambda i: i[1])])
    by_time = {}
    for region, t in supplemental("timeData")["timeData"].items():
        by_time.setdefault(t["_preferred"] + "\t" + t["_allowed"], []).append(region.replace("_", "-"))
    section("hours", [",".join(v) + "\t" + k for k, v in sorted(by_time.items(), key=lambda i: i[1])])
    by_calendar = {}
    for region, c in supplemental("calendarPreferenceData")["calendarPreferenceData"].items():
        if c[0] != "gregorian":
            by_calendar.setdefault(c[0], []).append(region)
    section("calendars", [",".join(v) + "\t" + k for k, v in sorted(by_calendar.items())])
    digits = {}
    for code, f in supplemental("currencyData")["currencyData"]["fractions"].items():
        if code != "DEFAULT" and f["_digits"] != "2":
            digits.setdefault(f["_digits"], []).append(code)
    section("currencyDigits", [",".join(v) + "\t" + k for k, v in sorted(digits.items())])
    # Metazone history: "zone<TAB>metazone[ until]..." with the time in minutes since 1970. A "-" is no metazone.
    rows = []
    for name, uses in leaves(metazone_data["metazoneInfo"]["timezone"], is_leaf=lambda v: isinstance(v, list)):
        parts, end = [], None
        for use in (u["usesMetazone"] for u in uses):
            start = minutes(use["_from"]) if "_from" in use else None
            if start != end:
                parts.append(f"- {start}")
            end = minutes(use["_to"]) if "_to" in use else None
            parts.append(use["_mzone"] + (f" {end}" if end is not None else ""))
        if end is not None:
            parts.append("-")
        rows.append(name + "\t" + ",".join(parts))
    section("metazones", sorted(rows))
    golden = {}
    for m in (z["mapZone"] for z in metazone_data["metazones"]):
        golden.setdefault(m["_other"], []).append((m["_territory"], m["_type"]))
    section("goldenZones", [k + "\t" + ",".join(f"{t}={z}" for t, z in sorted(v)) for k, v in sorted(golden.items())])
    # "zone<TAB>region", with "*" where the region's own name stands for the zone: its only or its main zone.
    primary = supplemental("primaryZones")["primaryZones"]
    by_region = {}
    for zone, region, deprecated in zone_regions.values():
        if not deprecated:
            by_region.setdefault(region, set()).add(zone)
    rows = []
    for name, (zone, region, _) in sorted(zone_regions.items()):
        main = primary.get(region) == zone or len(by_region.get(region, [])) == 1
        rows.append(name + "\t" + region + ("*" if main else "") + ("" if name == zone else "\t" + zone))
    section("zoneRegions", rows)
    with open(os.path.join(out_dir, "supplement.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


write_supplement()
write_locales()
