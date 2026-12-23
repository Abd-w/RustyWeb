//! [`Utf8Str`]: a [`StrCore`] holding valid UTF-8 with lone surrogates smuggled (see
//! [`lumen_common::smuggle`]). JS's `LStr` is this type.
//!
//! The content is always `len` bytes of valid UTF-8, so the string derefs to `str`. Joining two
//! strings keeps the smuggle spelling canonical: a smuggled high surrogate ending one and a
//! smuggled low surrogate starting the next combine into the character they spell ([`concat`]).

use super::strcore::{StrCore, CONS_LAYER_BITS};
use lumen_common::smuggle::{smuggled_high, smuggled_low, SMUGGLE_BASE};

/// See the module docs. One pointer.
#[repr(transparent)]
pub struct Utf8Str {
    core: StrCore,
}

impl Clone for Utf8Str {
    #[inline(always)]
    fn clone(&self) -> Utf8Str {
        Utf8Str { core: self.core.clone() }
    }
}

/// Layer bits of a concatenation node (see [`CONS_LAYER_BITS`]).
const CONS_FIRST_LOW: u32 = 1;
const CONS_LAST_HIGH: u32 = 2;
const _: () = assert!((CONS_FIRST_LOW | CONS_LAST_HIGH) & !CONS_LAYER_BITS == 0);

/// `bytes` as text when they are valid UTF-8 held as is. A 0xF4 byte may start a character
/// spelled as a surrogate pair (see [`lumen_common::smuggle`]), so those go the long way round.
pub fn plain_utf8(bytes: &[u8]) -> Option<&str> {
    if bytes.contains(&0xF4) {
        return None;
    }
    lumen_common::utf::from_utf8(bytes).ok()
}

/// String concatenation with the canonical-form fix-up: a smuggled high surrogate at the end of
/// `a` followed by a smuggled low surrogate at the start of `b` combines into the astral scalar,
/// so `"\uD834" + "\uDF06"` equals the literal `"𝌆"`.
pub fn concat(a: &str, b: &str) -> String {
    if let (Some(last), Some(first)) = (a.chars().next_back(), b.chars().next()) {
        if let (Some(hi), Some(lo)) = (smuggled_high(last), smuggled_low(first)) {
            let cp = 0x10000 + ((hi as u32 - 0xD800) << 10) + (lo as u32 - 0xDC00);
            // Adjacent smuggled high+low IS the canonical form for smuggle-range characters.
            if cp < SMUGGLE_BASE {
                let mut out = String::with_capacity(a.len() + b.len());
                out.push_str(&a[..a.len() - last.len_utf8()]);
                out.push(char::from_u32(cp).unwrap());
                out.push_str(&b[first.len_utf8()..]);
                return out;
            }
        }
    }
    let mut out = String::with_capacity(a.len() + b.len());
    out.push_str(a);
    out.push_str(b);
    out
}

/// Whether joining `a + b` needs the smuggled-surrogate canonicalization fix-up (a smuggled
/// high surrogate ending `a` meeting a smuggled low starting `b` — see [`concat`]). Callers
/// building the result allocation directly must take the slow [`concat`] path when this holds.
pub fn needs_join_fixup(a: &str, b: &str) -> bool {
    if b.as_bytes().first() != Some(&0xF4) {
        return false;
    }
    match (a.chars().next_back(), b.chars().next()) {
        (Some(last), Some(first)) => smuggled_high(last).is_some() && smuggled_low(first).is_some(),
        _ => false,
    }
}

#[inline]
fn as_cores<'a>(parts: &'a [&'a Utf8Str]) -> &'a [&'a StrCore] {
    // `Utf8Str` is a transparent `StrCore`.
    unsafe { &*(parts as *const [&Utf8Str] as *const [&StrCore]) }
}

impl Utf8Str {
    /// `core` as text.
    ///
    /// # Safety
    /// The bytes of `core` are valid UTF-8 in the smuggle spelling.
    #[inline]
    pub unsafe fn from_core_unchecked(core: StrCore) -> Utf8Str {
        Utf8Str { core }
    }

    #[inline]
    pub fn core(&self) -> &StrCore {
        &self.core
    }

    #[inline]
    pub fn into_core(self) -> StrCore {
        self.core
    }

    /// A string filled straight from `read` (the `read(2)` shape: bytes written, 0 at the end),
    /// so the bytes exist once, in the string. `size_hint` is the expected length; a source that
    /// turns out longer grows the buffer. Content that is not valid UTF-8 (or holds characters
    /// spelled as surrogate pairs) is decoded lossily through a temporary copy.
    pub fn from_utf8_reader<E>(
        size_hint: usize,
        read: impl FnMut(&mut [u8]) -> Result<usize, E>,
    ) -> Result<Utf8Str, E> {
        let core = StrCore::from_reader(size_hint, read)?;
        if let Some(text) = plain_utf8(core.as_bytes()) {
            if text.is_ascii() {
                core.mark_ascii();
            }
            return Ok(Utf8Str { core });
        }
        let text = String::from_utf8_lossy(core.as_bytes()).into_owned();
        Ok(Utf8Str::from(lumen_common::smuggle::utf16_text_owned(text)))
    }

    /// Whether the content is KNOWN all-ASCII (see [`super::ASCII_HINT`]).
    #[inline]
    pub fn ascii_hint(&self) -> bool {
        self.core.ascii_hint()
    }

    /// Record content found to be all-ASCII (mutators clear the hint again as needed).
    #[inline]
    pub fn mark_ascii(&self) {
        self.core.mark_ascii()
    }

    /// The two halves concatenated (a single copy of each into the result; plain byte
    /// concatenation: the caller has ruled out surrogate halves meeting at the seam).
    pub fn concat2(a: &str, b: &str) -> Utf8Str {
        Utf8Str { core: StrCore::concat2(a.as_bytes(), b.as_bytes()) }
    }

    /// The parts concatenated in one allocation (plain byte concatenation: the caller has
    /// ruled out surrogate halves meeting at a seam).
    pub fn concat_n(parts: &[&str]) -> Utf8Str {
        // `&str` and `&[u8]` have the same layout.
        let bytes = unsafe { &*(parts as *const [&str] as *const [&[u8]]) };
        Utf8Str { core: StrCore::concat_n(bytes) }
    }

    /// Whether this string is a lazy concatenation (see [`StrCore`]).
    #[inline]
    pub fn is_cons(&self) -> bool {
        self.core.is_cons()
    }

    /// `a + b` without copying when the result is long: a lazy concatenation, flattened on
    /// first read. `None` when the result is short, one side is empty, or a smuggled surrogate
    /// pair would form across the seam (the caller concatenates the flat bytes, with the join
    /// fix-up).
    pub fn cons(a: &Utf8Str, b: &Utf8Str) -> Option<Utf8Str> {
        Utf8Str::cons_core(&a.core, &b.core).map(|core| Utf8Str { core })
    }

    #[inline]
    fn cons_core(a: &StrCore, b: &StrCore) -> Option<StrCore> {
        StrCore::cons_with(a, b, || {
            let (a, b) = unsafe { (as_utf8(a), as_utf8(b)) };
            if a.last_high() && b.first_low() {
                return None;
            }
            let mut bits = 0;
            if a.first_low() {
                bits |= CONS_FIRST_LOW;
            }
            if b.last_high() {
                bits |= CONS_LAST_HIGH;
            }
            Some(bits)
        })
    }

    /// The byte length (no flattening).
    #[inline]
    pub fn len(&self) -> usize {
        self.core.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.core.is_empty()
    }

    /// Whether the first character is a smuggled low surrogate.
    pub fn first_low(&self) -> bool {
        if self.is_cons() {
            return self.core.cons_layer_bits() & CONS_FIRST_LOW != 0;
        }
        self.as_str()
            .chars()
            .next()
            .is_some_and(|c| smuggled_low(c).is_some())
    }

    /// Whether the last character is a smuggled high surrogate.
    pub fn last_high(&self) -> bool {
        if self.is_cons() {
            return self.core.cons_layer_bits() & CONS_LAST_HIGH != 0;
        }
        self.as_str()
            .chars()
            .next_back()
            .is_some_and(|c| smuggled_high(c).is_some())
    }

    /// All of `parts` concatenated, `None` when a smuggled surrogate pair would form across a
    /// seam. A long first part (a growing accumulator in `s = s + a + b`) stays a lazy
    /// concatenation with the rest; everything else is one allocation.
    pub fn concat_all(parts: &[&Utf8Str]) -> Option<Utf8Str> {
        if parts.windows(2).any(|w| w[0].last_high() && w[1].first_low()) {
            return None;
        }
        Some(Utf8Str {
            core: StrCore::concat_all_with(as_cores(parts), Utf8Str::cons_core),
        })
    }

    /// `a + b` (ToString'd operands), a lazy concatenation when long.
    pub fn join(a: &Utf8Str, b: &Utf8Str) -> Utf8Str {
        if let Some(c) = Utf8Str::cons(a, b) {
            return c;
        }
        if a.last_high() && b.first_low() {
            return Utf8Str::from(concat(a, b));
        }
        Utf8Str::concat2(a, b)
    }

    /// `piece` (a subslice of `self`) as a string: a view of `self`'s root when it is long
    /// enough to be worth one (see [`StrCore`]), else a copy (or `self` for all of it).
    #[inline]
    pub fn sub(&self, piece: &str) -> Utf8Str {
        Utf8Str { core: self.core.sub(piece.as_bytes()) }
    }

    /// Whether this string is a view (see [`StrCore`]).
    #[inline]
    pub fn is_view(&self) -> bool {
        self.core.is_view()
    }

    /// `prefix + self` as a view of `self`'s root, when `self` is a view whose root holds
    /// exactly `prefix` right before it. Lets a chain of prefixed strings ("bound bound … f")
    /// share one buffer instead of copying the whole string per link.
    #[inline]
    pub fn view_extend_front(&self, prefix: &str) -> Option<Utf8Str> {
        // `prefix` and `self` are valid UTF-8 inside the valid root, so both ends of the
        // extended piece are char boundaries.
        self.core
            .view_extend_front(prefix.as_bytes())
            .map(|core| Utf8Str { core })
    }

    #[inline]
    pub fn as_str(&self) -> &str {
        unsafe { std::str::from_utf8_unchecked(self.core.as_bytes()) }
    }

    /// Pointer identity (cache keys — same contract as `Rc::as_ptr`).
    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.core.as_ptr()
    }

    #[inline]
    pub fn ptr_eq(a: &Utf8Str, b: &Utf8Str) -> bool {
        StrCore::ptr_eq(&a.core, &b.core)
    }

    #[inline]
    pub fn strong_count(&self) -> usize {
        self.core.strong_count()
    }

    /// The cached content hash (see [`StrCore::cached_hash`]). `std::hash::Hash` stays the
    /// `str` hash, as `Borrow<str>` requires.
    #[inline]
    pub fn cached_hash(&self) -> u32 {
        self.core.cached_hash()
    }

    /// Append in place when this is the ONLY reference and capacity suffices. Returns false
    /// (without modifying anything) otherwise — the caller copies (see
    /// [`StrCore::append_in_place`]).
    #[inline]
    pub fn append_in_place(&mut self, x: &str) -> bool {
        self.core.append_in_place(x.as_bytes())
    }

    /// `self + x` with growth capacity: used by the fused append ops when in-place didn't apply.
    /// Doubles (at least) so a rebuilt accumulator amortizes the next appends.
    #[inline]
    pub fn concat_grown(&self, x: &str) -> Utf8Str {
        Utf8Str { core: self.core.concat_grown(x.as_bytes()) }
    }
}

/// Safety: `core` is the core of a `Utf8Str`.
#[inline]
unsafe fn as_utf8(core: &StrCore) -> &Utf8Str {
    &*(core as *const StrCore as *const Utf8Str)
}

impl std::ops::Deref for Utf8Str {
    type Target = str;
    #[inline]
    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl std::borrow::Borrow<str> for Utf8Str {
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

impl AsRef<str> for Utf8Str {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl From<&str> for Utf8Str {
    fn from(s: &str) -> Utf8Str {
        Utf8Str { core: StrCore::from_bytes(s.as_bytes()) }
    }
}

impl From<String> for Utf8Str {
    fn from(s: String) -> Utf8Str {
        Utf8Str::from(s.as_str())
    }
}

impl From<std::rc::Rc<str>> for Utf8Str {
    fn from(s: std::rc::Rc<str>) -> Utf8Str {
        Utf8Str::from(&*s)
    }
}

impl From<&String> for Utf8Str {
    fn from(s: &String) -> Utf8Str {
        Utf8Str::from(s.as_str())
    }
}

impl From<char> for Utf8Str {
    fn from(c: char) -> Utf8Str {
        Utf8Str::from(c.encode_utf8(&mut [0u8; 4]) as &str)
    }
}

impl PartialEq for Utf8Str {
    fn eq(&self, other: &Utf8Str) -> bool {
        self.core == other.core
    }
}
impl Eq for Utf8Str {}

impl PartialEq<str> for Utf8Str {
    fn eq(&self, other: &str) -> bool {
        lumen_common::scan::bytes_equal(self.as_bytes(), other.as_bytes())
    }
}

impl std::hash::Hash for Utf8Str {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.as_str().hash(state)
    }
}

impl std::fmt::Display for Utf8Str {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::fmt::Debug for Utf8Str {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(self.as_str(), f)
    }
}

impl From<&Utf8Str> for std::rc::Rc<str> {
    fn from(s: &Utf8Str) -> std::rc::Rc<str> {
        std::rc::Rc::from(s.as_str())
    }
}

impl From<Utf8Str> for std::rc::Rc<str> {
    fn from(s: Utf8Str) -> std::rc::Rc<str> {
        std::rc::Rc::from(s.as_str())
    }
}
