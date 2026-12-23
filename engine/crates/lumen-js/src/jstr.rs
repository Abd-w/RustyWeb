//! UTF-16 string semantics over Rust strings.
//!
//! JS strings are sequences of UTF-16 code units, including lone surrogates, which a Rust `str`
//! cannot hold. Lone surrogates are *smuggled* as the plane-16 private-use scalars
//! `U+10F800 + (unit - 0xD800)` (the same trick as Python's surrogateescape), so any unit
//! sequence round-trips through `Value::Str` while remaining a valid `str`. Everything that
//! speaks spec semantics — `length`, indexing, `charCodeAt`, JSON escapes, relational
//! comparison — goes through this module. A *real* character in the smuggle range
//! (U+10F800..U+10FFFF) is itself represented as its smuggled surrogate PAIR, so the encoding is
//! total: adjacent smuggled high+low is the canonical form of those two code points' character,
//! and a solitary smuggled scalar is always a lone surrogate.

pub use lumen_common::smuggle::{
    paired_char, push_char_utf16, smuggle, smuggled, smuggled_high, smuggled_low, SMUGGLE_BASE,
};
/// String concatenation with the smuggle join fix-up (shared with every UTF-8 string layer).
pub use lumen_vm::string::{concat, needs_join_fixup};

/// The UTF-16 code units of `s` (smuggled scalars decode to their lone surrogates).
pub fn units(s: &str) -> Vec<u16> {
    lumen_common::smuggle::utf16_units(s)
}

/// The UTF-16 length of `s` without materializing the units.
pub fn unit_len(s: &str) -> usize {
    lumen_common::smuggle::utf16_unit_len(s)
}

/// Rebuild a string from code units: valid surrogate pairs combine into their code point, lone
/// surrogates are smuggled.
pub fn from_units(units: &[u16]) -> String {
    lumen_common::smuggle::utf16_from_units(units)
}

/// The single-unit string for one code unit.
pub fn unit_str(unit: u16) -> String {
    from_units(&[unit])
}

thread_local! {
    /// Immutable one-code-unit ASCII strings are returned constantly by `charAt`, string
    /// indexing, and string iterators. Share their buffers instead of allocating the same 128
    /// values repeatedly.
    /// Never dropped: when the worker thread of a coroutine ends, its driver can be using them.
    static ASCII_UNITS: std::mem::ManuallyDrop<[crate::lstr::LStr; 128]> =
        std::mem::ManuallyDrop::new(std::array::from_fn(|unit| unit_str(unit as u16).into()));
}

/// The engine string for one UTF-16 code unit, interned for ASCII.
pub fn unit_lstr(unit: u16) -> crate::lstr::LStr {
    if unit < 128 {
        ASCII_UNITS.with(|units| units[unit as usize].clone())
    } else {
        unit_str(unit).into()
    }
}

/// The spec's code-unit-wise string comparison (differs from `str` byte order for strings mixing
/// supplementary-plane characters with U+E000..U+FFFF, and for smuggled surrogates).
pub fn cmp_units(a: &str, b: &str) -> std::cmp::Ordering {
    // Byte order is code-unit order up to the first difference when that difference is between
    // two ASCII bytes, or when one string is a prefix of the other (it ends on a character
    // boundary, so its units are a prefix too).
    let (x, y) = (a.as_bytes(), b.as_bytes());
    let k = lumen_common::scan::common_prefix(x, y);
    if k == x.len().min(y.len()) {
        return x.len().cmp(&y.len());
    }
    if x[k] < 0x80 && y[k] < 0x80 {
        return x[k].cmp(&y[k]);
    }
    let mut ia = UnitIter::new(a);
    let mut ib = UnitIter::new(b);
    loop {
        match (ia.next(), ib.next()) {
            (None, None) => return std::cmp::Ordering::Equal,
            (None, Some(_)) => return std::cmp::Ordering::Less,
            (Some(_), None) => return std::cmp::Ordering::Greater,
            (Some(x), Some(y)) => {
                if x != y {
                    return x.cmp(&y);
                }
            }
        }
    }
}

/// Iterator over `s`'s UTF-16 code units.
pub struct UnitIter<'a> {
    chars: std::str::Chars<'a>,
    trail: Option<u16>,
}

impl<'a> UnitIter<'a> {
    pub fn new(s: &'a str) -> Self {
        UnitIter {
            chars: s.chars(),
            trail: None,
        }
    }
}

impl Iterator for UnitIter<'_> {
    type Item = u16;
    fn next(&mut self) -> Option<u16> {
        if let Some(t) = self.trail.take() {
            return Some(t);
        }
        let c = self.chars.next()?;
        if let Some(u) = smuggled(c) {
            return Some(u);
        }
        let mut buf = [0u16; 2];
        let enc = c.encode_utf16(&mut buf);
        if enc.len() == 2 {
            self.trail = Some(enc[1]);
        }
        Some(enc[0])
    }
}

/// Whether `s` contains a lone surrogate: a smuggled scalar NOT part of an adjacent
/// high+low pair (which canonically encodes a real smuggle-range character).
pub fn has_lone_surrogate(s: &str) -> bool {
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if smuggled_high(c).is_some() {
            if chars.peek().copied().and_then(smuggled_low).is_some() {
                chars.next();
                continue;
            }
            return true;
        }
        if smuggled(c).is_some() {
            return true;
        }
    }
    false
}

/// `s` as well-formed UTF-8, what a JS string encodes to on the wire (`TextEncoder`): each lone
/// surrogate becomes U+FFFD and a smuggled high+low pair its real character.
pub fn well_formed(s: &str) -> std::borrow::Cow<'_, str> {
    // Every smuggled scalar encodes with a leading F4 byte; most text has none.
    if !s.as_bytes().contains(&0xF4) {
        return std::borrow::Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if let Some(real) = chars.peek().and_then(|&n| paired_char(c, n)) {
            out.push(real);
            chars.next();
        } else if smuggled(c).is_some() {
            out.push('\u{FFFD}');
        } else {
            out.push(c);
        }
    }
    std::borrow::Cow::Owned(out)
}

/// Canonicalize any adjacent smuggled high+low surrogate pairs inside `s` (needed after building
/// a string from independently produced pieces, e.g. `join` or `repeat`).
pub fn canonicalize(s: &str) -> Option<String> {
    lumen_common::smuggle::canonicalize_utf16(s)
}

/// The code points of `s`, with lone surrogates as their surrogate values (paired smuggled
/// high+low decode to the real character they canonically encode — see module docs).
pub fn code_points(s: &str) -> Vec<u32> {
    if s.is_ascii() {
        return s.as_bytes().iter().map(|&b| b as u32).collect();
    }
    let units = units(s);
    let mut out = Vec::with_capacity(units.len());
    let mut i = 0;
    while i < units.len() {
        let u = units[i] as u32;
        if (0xD800..0xDC00).contains(&u)
            && i + 1 < units.len()
            && (0xDC00..0xE000).contains(&(units[i + 1] as u32))
        {
            out.push(0x10000 + ((u - 0xD800) << 10) + (units[i + 1] as u32 - 0xDC00));
            i += 2;
        } else {
            out.push(u);
            i += 1;
        }
    }
    out
}

/// Rebuild a string from code points (surrogate values become lone surrogates).
pub fn from_code_points(cps: &[u32]) -> String {
    let mut units: Vec<u16> = Vec::with_capacity(cps.len());
    for &cp in cps {
        if cp < 0x10000 {
            units.push(cp as u16);
        } else {
            let v = cp - 0x10000;
            units.push(0xD800 + (v >> 10) as u16);
            units.push(0xDC00 + (v & 0x3FF) as u16);
        }
    }
    from_units(&units)
}

#[cfg(test)]
mod tests {
    #[test]
    fn well_formed_undoes_smuggling() {
        // U+10FFFF and U+10F800 (stored as smuggled pairs), a lone low and a lone high surrogate.
        let s = super::from_units(&[0x78, 0xDBFF, 0xDFFF, 0xDBFE, 0xDC00, 0xDC00, 0xD800, 0x79]);
        assert_eq!(
            super::well_formed(&s),
            "x\u{10FFFF}\u{10F800}\u{FFFD}\u{FFFD}y"
        );
        assert!(matches!(
            super::well_formed("plain é"),
            std::borrow::Cow::Borrowed(_)
        ));
    }
}
