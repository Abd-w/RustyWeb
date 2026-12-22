//! [`ByteStr`]: a [`StrCore`] holding arbitrary bytes (Luau strings: any byte, NULs included,
//! no encoding). Concatenation, in-place append and views are the core's.

use super::strcore::StrCore;

/// See the module docs. One pointer, 8-byte aligned (8 bytes, the pointer first, on 32-bit hosts:
/// see `heap::GcPayload::HandleAlign`).
#[cfg_attr(target_pointer_width = "64", repr(transparent))]
#[cfg_attr(not(target_pointer_width = "64"), repr(C, align(8)))]
#[derive(Clone)]
pub struct ByteStr {
    core: StrCore,
}

#[inline]
fn as_cores<'a>(parts: &'a [&'a ByteStr]) -> &'a [&'a StrCore] {
    // `ByteStr` starts with its `StrCore`; only references are reinterpreted.
    unsafe { &*(parts as *const [&ByteStr] as *const [&StrCore]) }
}

impl ByteStr {
    #[inline]
    pub fn from_core(core: StrCore) -> ByteStr {
        ByteStr { core }
    }

    #[inline]
    pub fn core(&self) -> &StrCore {
        &self.core
    }

    #[inline]
    pub fn into_core(self) -> StrCore {
        self.core
    }

    /// An exactly sized copy of `bytes`.
    #[inline]
    pub fn from_bytes(bytes: &[u8]) -> ByteStr {
        ByteStr { core: StrCore::from_bytes(bytes) }
    }

    /// A string filled straight from `read` (see [`StrCore::from_reader`]).
    pub fn from_reader<E>(
        size_hint: usize,
        read: impl FnMut(&mut [u8]) -> Result<usize, E>,
    ) -> Result<ByteStr, E> {
        let core = StrCore::from_reader(size_hint, read)?;
        if core.as_bytes().is_ascii() {
            core.mark_ascii();
        }
        Ok(ByteStr { core })
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        self.core.as_bytes()
    }

    /// The content as text, when it is valid UTF-8.
    #[inline]
    pub fn to_str(&self) -> Option<&str> {
        lumen_common::utf::from_utf8(self.as_bytes()).ok()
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

    /// Whether the content is KNOWN all-ASCII (see [`super::ASCII_HINT`]).
    #[inline]
    pub fn ascii_hint(&self) -> bool {
        self.core.ascii_hint()
    }

    /// The two halves concatenated in one allocation.
    pub fn concat2(a: &[u8], b: &[u8]) -> ByteStr {
        ByteStr { core: StrCore::concat2(a, b) }
    }

    /// The parts concatenated in one allocation.
    pub fn concat_n(parts: &[&[u8]]) -> ByteStr {
        ByteStr { core: StrCore::concat_n(parts) }
    }

    /// `a + b`: a lazy concatenation when long (see [`StrCore::cons`]), else one allocation.
    pub fn join(a: &ByteStr, b: &ByteStr) -> ByteStr {
        if let Some(core) = StrCore::cons(&a.core, &b.core) {
            return ByteStr { core };
        }
        ByteStr::concat2(a, b)
    }

    /// All of `parts` concatenated (Luau's `a .. b .. c`); a long first part stays a lazy
    /// concatenation with the rest.
    pub fn concat_all(parts: &[&ByteStr]) -> ByteStr {
        ByteStr {
            core: StrCore::concat_all_with(as_cores(parts), StrCore::cons),
        }
    }

    /// `piece` (a subslice of `self`) as a string: a view when long enough (see [`StrCore::sub`]).
    #[inline]
    pub fn sub(&self, piece: &[u8]) -> ByteStr {
        ByteStr { core: self.core.sub(piece) }
    }

    /// Whether this string is a view (see [`StrCore`]).
    #[inline]
    pub fn is_view(&self) -> bool {
        self.core.is_view()
    }

    /// Whether this string is a lazy concatenation (see [`StrCore`]).
    #[inline]
    pub fn is_cons(&self) -> bool {
        self.core.is_cons()
    }

    /// Append in place when this is the only reference and capacity suffices (see
    /// [`StrCore::append_in_place`]).
    #[inline]
    pub fn append_in_place(&mut self, x: &[u8]) -> bool {
        self.core.append_in_place(x)
    }

    /// `self + x` with growth capacity for the next appends.
    #[inline]
    pub fn concat_grown(&self, x: &[u8]) -> ByteStr {
        ByteStr { core: self.core.concat_grown(x) }
    }

    /// Pointer identity (cache keys).
    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.core.as_ptr()
    }

    #[inline]
    pub fn ptr_eq(a: &ByteStr, b: &ByteStr) -> bool {
        StrCore::ptr_eq(&a.core, &b.core)
    }

    #[inline]
    pub fn strong_count(&self) -> usize {
        self.core.strong_count()
    }

    /// The cached content hash (see [`StrCore::cached_hash`]).
    #[inline]
    pub fn cached_hash(&self) -> u32 {
        self.core.cached_hash()
    }
}

impl std::ops::Deref for ByteStr {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl AsRef<[u8]> for ByteStr {
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl From<&[u8]> for ByteStr {
    fn from(b: &[u8]) -> ByteStr {
        ByteStr::from_bytes(b)
    }
}

impl<const N: usize> From<&[u8; N]> for ByteStr {
    fn from(b: &[u8; N]) -> ByteStr {
        ByteStr::from_bytes(b)
    }
}

impl From<Vec<u8>> for ByteStr {
    fn from(b: Vec<u8>) -> ByteStr {
        ByteStr::from_bytes(&b)
    }
}

impl From<&str> for ByteStr {
    fn from(s: &str) -> ByteStr {
        ByteStr::from_bytes(s.as_bytes())
    }
}

impl From<String> for ByteStr {
    fn from(s: String) -> ByteStr {
        ByteStr::from_bytes(s.as_bytes())
    }
}

impl PartialEq for ByteStr {
    fn eq(&self, other: &ByteStr) -> bool {
        self.core == other.core
    }
}
impl Eq for ByteStr {}

impl PartialEq<[u8]> for ByteStr {
    fn eq(&self, other: &[u8]) -> bool {
        lumen_common::scan::bytes_equal(self.as_bytes(), other)
    }
}

impl PartialOrd for ByteStr {
    fn partial_cmp(&self, other: &ByteStr) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Byte order (Luau's `<` on strings in the C locale).
impl Ord for ByteStr {
    fn cmp(&self, other: &ByteStr) -> std::cmp::Ordering {
        self.as_bytes().cmp(other.as_bytes())
    }
}

/// Feeds the cached content hash (see [`StrCore::cached_hash`]), so a key is hashed once. For
/// that reason `ByteStr` is not `Borrow<[u8]>`: a `[u8]` key would hash differently.
impl std::hash::Hash for ByteStr {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u32(self.core.cached_hash())
    }
}

impl std::fmt::Debug for ByteStr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "b\"{}\"", self.as_bytes().escape_ascii())
    }
}
