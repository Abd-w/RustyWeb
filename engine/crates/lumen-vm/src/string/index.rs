//! Positions in a language's units (UTF-16 code units for JS, code points for Python) of a
//! [`super::Utf8Str`], without a copy in those units.
//!
//! An all-ASCII string (see [`super::StrCore::ascii_hint`]) needs nothing: byte index == unit
//! index. For any other string a [`PosIndex`] records a checkpoint every [`STRIDE`] units (a few
//! bytes per hundred units, against two or four bytes per unit for a copy) plus the last
//! position looked up, so a random access walks at most one stride and a sequential scan
//! (`charCodeAt` in a loop) advances from the previous position in O(1).
//!
//! Positions are `(byte, mid)`: the char starting at `byte` holds the unit, and `mid` says the
//! unit is the trailing half of that char's units (a UTF-16 surrogate pair; never for code
//! points). [`Units`] says how many bytes and units each char takes.

use std::cell::Cell;
use std::marker::PhantomData;

const STRIDE: usize = 64;

/// A unit system over the smuggle spelling of [`lumen_common::smuggle`].
pub trait Units {
    /// `(bytes, units)` of the char whose lead byte is at `b[i]`.
    fn width(b: &[u8], i: usize) -> (usize, usize);
}

/// UTF-16 code units of a UTF-16 string (JS): smuggled lone surrogates (U+10F800..,
/// `F4 8F A0..`) are one unit like any BMP char; other four-byte chars are a surrogate pair.
pub enum Utf16 {}

impl Units for Utf16 {
    #[inline]
    fn width(b: &[u8], i: usize) -> (usize, usize) {
        let c = b[i];
        if c < 0x80 {
            (1, 1)
        } else if c < 0xE0 {
            (2, 1)
        } else if c < 0xF0 {
            (3, 1)
        } else if c == 0xF4 && b[i + 1] == 0x8F && b[i + 2] >= 0xA0 {
            (4, 1)
        } else {
            (4, 2)
        }
    }
}

/// Code points of a code-point string (Python): every char is one code point, except an
/// escaped reserved-block character (a head scalar U+10F000.. `F4 8F 80..8F` and its tail
/// U+10F400.. `F4 8F 90..9F`), which is one code point in eight bytes.
pub enum CodePoints {}

impl Units for CodePoints {
    #[inline]
    fn width(b: &[u8], i: usize) -> (usize, usize) {
        let c = b[i];
        if c < 0x80 {
            (1, 1)
        } else if c < 0xE0 {
            (2, 1)
        } else if c < 0xF0 {
            (3, 1)
        } else if c == 0xF4
            && b[i + 1] == 0x8F
            && b[i + 2] < 0x90
            && b.get(i + 4) == Some(&0xF4)
            && b[i + 5] == 0x8F
            && (0x90..0xA0).contains(&b[i + 6])
        {
            (8, 1)
        } else {
            (4, 1)
        }
    }
}

/// From the char boundary `(byte, unit)`, the position of unit `t >= unit` (`t` at most the
/// string's unit length).
#[inline]
fn walk<U: Units>(b: &[u8], mut byte: usize, mut unit: usize, t: usize) -> (usize, bool) {
    loop {
        // ASCII run: one byte per unit.
        let run = b[byte..(byte + (t - unit)).min(b.len())]
            .iter()
            .position(|&c| c >= 0x80)
            .unwrap_or_else(|| (t - unit).min(b.len() - byte));
        byte += run;
        unit += run;
        if unit == t || byte >= b.len() {
            return (byte, false);
        }
        let (n, w) = U::width(b, byte);
        if unit + w > t {
            return (byte, true);
        }
        byte += n;
        unit += w;
    }
}

/// Units of `b[from..to]` (both char boundaries).
#[inline]
fn count<U: Units>(b: &[u8], from: usize, to: usize) -> usize {
    let mut units = 0;
    let mut i = from;
    while i < to {
        if b[i] < 0x80 {
            i += 1;
            units += 1;
            continue;
        }
        let (n, w) = U::width(b, i);
        i += n;
        units += w;
    }
    units
}

/// Unit length of a string with no index (short strings).
#[inline]
pub fn unit_len<U: Units>(s: &str) -> usize {
    count::<U>(s.as_bytes(), 0, s.len())
}

/// Position of unit `t` in a string with no index (short strings).
#[inline]
pub fn locate_scan<U: Units>(s: &str, t: usize) -> (usize, bool) {
    walk::<U>(s.as_bytes(), 0, 0, t)
}

/// Unit offset of char boundary `byte` in a string with no index.
#[inline]
pub fn unit_of_byte_scan<U: Units>(s: &str, byte: usize) -> usize {
    count::<U>(s.as_bytes(), 0, byte)
}

/// The UTF-16 code unit at position `(byte, mid)` of `s`.
#[inline]
pub fn utf16_unit_at_pos(s: &str, byte: usize, mid: bool) -> u16 {
    let b0 = s.as_bytes()[byte];
    if b0 < 0x80 {
        return b0 as u16;
    }
    let c = s[byte..]
        .chars()
        .next()
        .expect("position inside the string");
    if let Some(u) = lumen_common::smuggle::smuggled(c) {
        return u;
    }
    let mut buf = [0u16; 2];
    c.encode_utf16(&mut buf)[mid as usize]
}

/// See the module docs.
pub struct PosIndex<U: Units> {
    /// Unit length.
    pub len: usize,
    /// `marks[k]`: `(byte, unit)` of the first char boundary at or after unit `k * STRIDE`.
    marks: Box<[(u32, u32)]>,
    /// The char boundary of the last lookup.
    cursor: Cell<(u32, u32)>,
    units: PhantomData<fn() -> U>,
}

impl<U: Units> PosIndex<U> {
    pub fn new(s: &str) -> PosIndex<U> {
        let b = s.as_bytes();
        let mut marks = Vec::with_capacity(b.len() / STRIDE + 1);
        let (mut byte, mut unit, mut next) = (0usize, 0usize, 0usize);
        while byte < b.len() {
            if unit >= next {
                marks.push((byte as u32, unit as u32));
                next += STRIDE;
            }
            // Jump straight to the next mark through an ASCII run.
            let room = next - unit;
            let run = b[byte..(byte + room).min(b.len())]
                .iter()
                .position(|&c| c >= 0x80)
                .unwrap_or_else(|| room.min(b.len() - byte));
            byte += run;
            unit += run;
            if run == room || byte >= b.len() {
                continue;
            }
            let (n, w) = U::width(b, byte);
            byte += n;
            unit += w;
        }
        if unit >= next || marks.is_empty() {
            marks.push((byte as u32, unit as u32));
        }
        PosIndex {
            len: unit,
            marks: marks.into_boxed_slice(),
            cursor: Cell::new((0, 0)),
            units: PhantomData,
        }
    }

    /// Position of unit `t <= len` in `s` (the string this index was built for).
    pub fn locate(&self, s: &str, t: usize) -> (usize, bool) {
        let mut k = (t / STRIDE).min(self.marks.len() - 1);
        if self.marks[k].1 as usize > t {
            k -= 1;
        }
        let (mut byte, mut unit) = (self.marks[k].0 as usize, self.marks[k].1 as usize);
        let (cb, cu) = self.cursor.get();
        if cu as usize <= t && cu as usize > unit {
            (byte, unit) = (cb as usize, cu as usize);
        }
        let (pb, mid) = walk::<U>(s.as_bytes(), byte, unit, t);
        self.cursor.set((pb as u32, (t - mid as usize) as u32));
        (pb, mid)
    }

    /// Unit offset of the char boundary `byte` of `s`.
    pub fn unit_of_byte(&self, s: &str, byte: usize) -> usize {
        let k = self.marks.partition_point(|m| m.0 as usize <= byte) - 1;
        let (mut from, mut unit) = (self.marks[k].0 as usize, self.marks[k].1 as usize);
        let (cb, cu) = self.cursor.get();
        if cb as usize <= byte && cb as usize > from {
            (from, unit) = (cb as usize, cu as usize);
        }
        unit + count::<U>(s.as_bytes(), from, byte)
    }
}

impl PosIndex<Utf16> {
    /// Code unit `t` of `s`; `None` past the end.
    #[inline]
    pub fn unit_at(&self, s: &str, t: usize) -> Option<u16> {
        if t >= self.len {
            return None;
        }
        let b = s.as_bytes();
        let (cb, cu) = self.cursor.get();
        let (cb, cu) = (cb as usize, cu as usize);
        // Sequential scan: the unit at or just after the last position.
        if t == cu || t == cu + 1 {
            let (n, w) = Utf16::width(b, cb);
            if t == cu || w == 2 {
                return Some(utf16_unit_at_pos(s, cb, t != cu));
            }
            let nb = cb + n;
            self.cursor.set((nb as u32, t as u32));
            return Some(utf16_unit_at_pos(s, nb, false));
        }
        let (pb, mid) = self.locate(s, t);
        Some(utf16_unit_at_pos(s, pb, mid))
    }
}

impl PosIndex<CodePoints> {
    /// Code point `t` of `s` (lone surrogates as their surrogate values); `None` past the end.
    #[inline]
    pub fn code_point_at(&self, s: &str, t: usize) -> Option<u32> {
        if t >= self.len {
            return None;
        }
        let (pb, _) = self.locate(s, t);
        Some(lumen_common::smuggle::decode_at(s, pb).0)
    }
}
