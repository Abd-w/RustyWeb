// What Intl gives in many languages, one line per result. `expected.txt` is Node's output:
//     node -p "$(cat samples.js)" > expected.txt
// Use the Node version whose process.versions.cldr is the CLDR_VERSION of scripts/gen-intl-data.py.
(() => {
  const out = [];
  const add = (locale, name, value) => out.push(`${locale} ${name}: ${value}`);
  const parts = (list) => list.map((part) => `${part.type}=${part.value}`).join("|");
  const UTC = { timeZone: "UTC" };
  const morning = new Date(Date.UTC(2026, 1, 3, 4, 5, 6));
  const evening = new Date(Date.UTC(2026, 1, 3, 21, 30));
  const nextMonth = new Date(Date.UTC(2026, 2, 12, 9, 0));

  const COMMON = `en-US en-GB en-CA en-AU en-IN de-DE de-AT de-CH fr-FR fr-CA fr-CH es-ES es-MX it-IT pt-BR pt-PT nl-NL
    sv-SE da-DK nb-NO fi-FI pl-PL cs-CZ sk-SK sl-SI hr-HR sr-RS hu-HU ro-RO bg-BG el-GR tr-TR ru-RU uk-UA et-EE lv-LV
    lt-LT ja-JP ko-KR zh-CN zh-TW zh-HK ar-EG ar-SA ar-AE he-IL fa-IR ur-PK hi-IN bn-BD ta-IN te-IN mr-IN gu-IN th-TH
    vi-VN id-ID ms-MY fil-PH sw-KE af-ZA ca-ES eu-ES gl-ES is-IS ga-IE cy-GB ka-GE hy-AM az-AZ kk-KZ uz-UZ mn-MN ne-NP
    si-LK km-KH lo-LA my-MM am-ET zu-ZA`.split(/\s+/);

  const DATES = {
    numeric: {},
    time: { hour: "numeric", minute: "2-digit" },
    medium: { dateStyle: "medium" },
    long: { dateStyle: "long", timeStyle: "short" },
    full: { dateStyle: "full", timeStyle: "medium" },
    monthDay: { month: "short", day: "numeric" },
    yearMonth: { month: "long", year: "numeric" },
    weekday: { weekday: "short", hour: "numeric" },
    zone: { timeZone: "Europe/Paris", hour: "2-digit", minute: "2-digit", timeZoneName: "long" },
  };
  const RANGES = {
    day: [{ dateStyle: "medium" }, nextMonth],
    hours: [{ hour: "numeric", minute: "numeric" }, evening],
  };
  const NUMBERS = {
    decimal: [{}, 1234567.891],
    euro: [{ style: "currency", currency: "EUR" }, -1234.5],
    dollarName: [{ style: "currency", currency: "USD", currencyDisplay: "name" }, 1],
    accounting: [{ style: "currency", currency: "JPY", currencySign: "accounting" }, -5000],
    percent: [{ style: "percent", signDisplay: "exceptZero" }, 0.256],
    compact: [{ notation: "compact" }, 1234567],
    compactLong: [{ notation: "compact", compactDisplay: "long" }, 98765],
    unit: [{ style: "unit", unit: "kilometer-per-hour" }, 50],
    unitLong: [{ style: "unit", unit: "day", unitDisplay: "long" }, 2],
    scientific: [{ notation: "scientific" }, 0.00012345],
  };
  for (const locale of COMMON) {
    for (const [name, options] of Object.entries(DATES)) {
      add(locale, name, new Intl.DateTimeFormat(locale, { ...UTC, ...options }).format(morning));
    }
    for (const [name, [options, end]] of Object.entries(RANGES)) {
      add(locale, name, new Intl.DateTimeFormat(locale, { ...UTC, ...options }).formatRange(morning, end));
    }
    add(locale, "toLocaleString", morning.toLocaleString(locale, UTC));
    for (const [name, [options, value]] of Object.entries(NUMBERS)) {
      add(locale, name, new Intl.NumberFormat(locale, options).format(value));
    }
    const euros = new Intl.NumberFormat(locale, { style: "currency", currency: "EUR" });
    add(locale, "range", euros.formatRange(3, 5.5));
    const relative = new Intl.RelativeTimeFormat(locale, { numeric: "auto" });
    add(locale, "relative", [relative.format(-1, "day"), relative.format(3, "hour"), relative.format(-5, "month")]);
    for (const type of ["conjunction", "disjunction"]) {
      add(locale, type, new Intl.ListFormat(locale, { type }).format(["a", "b", "c"]));
    }
    const plural = new Intl.PluralRules(locale);
    const ordinal = new Intl.PluralRules(locale, { type: "ordinal" });
    const counts = [0, 1, 2, 3, 5, 11, 21, 101, 1.5, 1000000];
    add(locale, "plurals", counts.map((n) => `${plural.select(n)}/${ordinal.select(n)}`));
    add(locale, "currency", new Intl.DisplayNames(locale, { type: "currency" }).of("USD"));
    add(locale, "field", new Intl.DisplayNames(locale, { type: "dateTimeField" }).of("month"));
  }

  const CALENDARS = `en-u-ca-buddhist th-u-ca-buddhist ja-u-ca-japanese zh-u-ca-chinese zh-TW-u-ca-roc ko-u-ca-dangi
    he-u-ca-hebrew ar-u-ca-islamic-umalqura fa-u-ca-persian hi-u-ca-indian am-u-ca-ethiopic en-u-ca-hebrew
    en-u-ca-chinese de-u-ca-coptic`.split(/\s+/);
  for (const locale of CALENDARS) {
    for (const dateStyle of ["full", "medium", "short"]) {
      add(locale, dateStyle, new Intl.DateTimeFormat(locale, { ...UTC, dateStyle }).format(morning));
    }
  }

  for (const locale of ["en", "de", "ja", "ar-EG", "hi", "zh-TW"]) {
    const date = new Intl.DateTimeFormat(locale, { ...UTC, dateStyle: "full", timeStyle: "full" });
    // Only the text of the parts is compared, as V8 takes letters between the fields for fields in some of these. And
    // as the standard wants, the text is that of format(), which has a plain space in V8 where the parts have U+202F.
    const dateText = date.formatToParts(evening).map((part) => part.value).join("");
    add(locale, "dateParts", dateText.replace("\u202f", " "));
    const number = new Intl.NumberFormat(locale, { style: "currency", currency: "USD", notation: "compact" });
    add(locale, "numberParts", parts(number.formatToParts(-1234567)));
    const relative = new Intl.RelativeTimeFormat(locale);
    add(locale, "relativeParts", parts(relative.formatToParts(-12, "minute")));
    add(locale, "listParts", parts(new Intl.ListFormat(locale).formatToParts(["x", "y", "z"])));
  }
  return out.join("\n");
})();
