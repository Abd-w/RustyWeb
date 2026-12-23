//! [`StrCore`]: the refcounted byte buffer every language string is built on.
//!
//! An immutable, exactly sized `Rc<str>` makes an append loop (`s += x`) O(n²): every step
//! materializes a fresh allocation of the whole accumulated string. `StrCore` is the classic
//! engine fix (QuickJS's JSString): `{strong, len, cap}` header + bytes, one thin pointer. When a
//! string is *uniquely referenced* an append writes in place (amortized by capacity doubling);
//! shared strings copy first, exactly like `Rc::make_mut`.
//!
//! The bytes are arbitrary: the encoding layers ([`super::Utf8Str`], [`super::ByteStr`]) decide
//! what they mean. Capacity beyond `len` is invisible to every reader.
//!
//! Like `Rc`, `StrCore` is neither `Send` nor `Sync` (non-atomic count; one thread per heap).
//!
//! ## Concatenations
//!
//! A long `a + b` is a *cons* node ([`ConsHdr`]) holding both operands until something reads the
//! bytes, then the one flat buffer. Chains are flattened and dropped iteratively. Two bits of the
//! node's `spare` word ([`CONS_LAYER_BITS`]) belong to the encoding layer (UTF-8 records whether
//! the first / last character is half of a smuggled surrogate pair).
//!
//! ## Views
//!
//! A piece of a long string ([`StrCore::sub`]) is a *view*: a [`ViewHdr`] (the same header, then
//! the offset of its bytes in the string that owns them, the *root*, and a counted reference to
//! it) instead of a copy. A view of a view points at the root directly, so there are never chains.
//! Views never own spare capacity (so they are never appended to in place) and are at least
//! [`VIEW_MIN`] bytes long.
//!
//! A root whose only references are its views, and whose views cover little of it, is
//! *compacted* ([`compact_views`]): the bytes the views use are copied into one tight buffer,
//! the views are repointed at it, and the root is freed. Every root with views is in a
//! driver-owned registry with the list of its views for this (coroutine threads use their
//! driver's registry under the exclusive handoff). Compaction moves view bytes, so it
//! runs only where nothing can hold a slice borrowed from one: between host tasks.
//!
//! ## Hash
//!
//! [`StrCore::cached_hash`] is a seeded 32-bit hash of the bytes, computed on first use and
//! cached in the header's fourth word (`spare`), unused by flat strings and views otherwise, so the
//! header stays 16 bytes and every JIT offset is unchanged. 0 means "not computed". An append in
//! place clears it; a concatenation node flattens and caches the hash in its flat buffer (the
//! node's own `spare` holds its layer bits). Luau table keys and Python dict keys use it; JS
//! keeps hashing through `std::hash::Hash` and never fills the cache, so JS code that writes
//! string bytes directly (the optimizing tier only reads them) needs no invalidation.

use std::alloc::{alloc, dealloc, Layout};
use std::cell::Cell;
use std::ptr::NonNull;

#[repr(C, align(8))]
pub(super) struct Header {
    /// Saturates at `u32::MAX` (then the string is immortal); see [`STRONG_STICKY`].
    strong: Cell<u32>,
    len: Cell<u32>,
    cap: Cell<u32>,
    /// Flat strings and views: the cached hash, 0 when not computed (see
    /// [`StrCore::cached_hash`]).
    /// Concatenation nodes: [`CONS_LAYER_BITS`] | [`CONS_ASCII`].
    spare: Cell<u32>,
    // `cap` bytes follow.
}

/// See the module docs. One pointer.
#[repr(transparent)]
pub struct StrCore {
    p: NonNull<Header>,
}

const HDR: usize = std::mem::size_of::<Header>();
/// Offsets of the header's `u32` byte length and `u32` capacity (with [`ASCII_HINT`]), for a
/// JIT's inline length.
pub const LEN_OFFSET: usize = std::mem::offset_of!(Header, len);
pub const CAP_OFFSET: usize = std::mem::offset_of!(Header, cap);
/// Offset of the header's strong count (a JIT's inline retain / release).
pub const STRONG_OFFSET: usize = std::mem::offset_of!(Header, strong);
/// A strong count at this value never changes again: a string with 2^32 references leaks
/// rather than wrapping into a premature free.
pub const STRONG_STICKY: u32 = u32::MAX;
/// Offset of the content bytes from the header (a JIT's inline byte read).
pub const DATA_OFFSET: usize = HDR;

/// Top bit of `cap`: the content is KNOWN all-ASCII. Purely a hint — never set for non-ASCII
/// content, may be clear for ASCII content. Maintained by every constructor/mutator; capacity
/// readers mask it off.
pub const ASCII_HINT: u32 = 1 << 31;
/// Bit 30 of `cap`: the header is a [`ViewHdr`] (its bytes are elsewhere; capacity 0).
pub const VIEW: u32 = 1 << 30;
/// Bit 29 of `cap`: the string has been the root of views (it may be in the registry).
pub const ROOT: u32 = 1 << 29;
/// Bit 28 of `cap`: the header is a [`ConsHdr`], a lazy concatenation (capacity 0, never the
/// [`ASCII_HINT`] bit: a JIT reads that bit to decide it may read bytes inline).
pub const CONS: u32 = 1 << 28;
/// The capacity bits of `cap`.
pub const CAP_MASK: u32 = CONS - 1;
/// The shortest result `a + b` is left as a lazy concatenation (a [`ConsHdr`]) instead of being
/// copied. JS's inline one-byte compare relies on this exceeding one byte.
pub const CONS_MIN: usize = 256;
/// The bits of a concatenation node's `spare` word the encoding layer owns.
pub const CONS_LAYER_BITS: u32 = 3;
const CONS_ASCII: u32 = 4;
/// Offsets of a view's root pointer and byte offset (a JIT's inline byte read of a view).
pub const VIEW_ROOT_OFFSET: usize = std::mem::offset_of!(ViewHdr, root);
pub const VIEW_OFF_OFFSET: usize = std::mem::offset_of!(ViewHdr, off);
/// The shortest piece made a view: below it a copy (16-byte header + the bytes) is no bigger
/// than a view (32-byte header + its registry entry). JS's inline one-byte string compare
/// relies on views never being that short.
pub const VIEW_MIN: usize = 32;
/// The shortest root views are taken of (pieces of short strings are copied).
const VIEW_ROOT_MIN: usize = 256;

/// The header of a view (see the module docs).
#[repr(C)]
struct ViewHdr {
    h: Header,
    /// The root, one counted reference.
    root: NonNull<Header>,
    /// Where the bytes start in the root's.
    off: u32,
    /// Index in the root's registry entry.
    slot: u32,
}

impl ViewHdr {
    #[inline]
    unsafe fn data(&self) -> *const u8 {
        (self.root.as_ptr() as *const u8).add(HDR + self.off as usize)
    }
}

/// A lazy concatenation: `left + right` until something reads the bytes, then a counted
/// reference to the one flat buffer holding them (`left`/`right` released). `h.len` is the
/// total byte length from the start. Chains are flattened and dropped iteratively, so a
/// million-deep `s = s + x` history costs no stack.
#[repr(C)]
struct ConsHdr {
    h: Header,
    left: Cell<Option<NonNull<Header>>>,
    right: Cell<Option<NonNull<Header>>>,
    flat: Cell<Option<NonNull<Header>>>,
}

/// The registry entry of a root with views.
struct Root {
    views: Vec<NonNull<ViewHdr>>,
    /// Sum of the views' lengths (overlaps counted twice). `u64`: many views of one large root
    /// sum past `usize::MAX` on 32-bit targets.
    bytes: u64,
}

/// Views are on unless `LUMEN_NO_STR_VIEWS` is set (A/B measurement).
fn views_on() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        0 => {
            let on = std::env::var_os("LUMEN_NO_STR_VIEWS").is_none();
            ON.store(if on { 1 } else { 2 }, Relaxed);
            on
        }
        v => v == 1,
    }
}

/// Driver-owned view registry shared only under a coroutine's exclusive ping-pong handoff.
/// Views can be created on a pooled coroutine thread and dropped/compacted by its driver.
#[derive(Default)]
pub struct ViewRegistry {
    roots: std::cell::RefCell<lumen_common::fasthash::FastMap<usize, Root>>,
    native_stacks: Cell<usize>,
    generation: Cell<u32>,
    scanned: Cell<u32>,
    skipped: Cell<u32>,
}
impl ViewRegistry {
    /// A native stack that may borrow view bytes is parked (compaction must wait).
    pub fn start_native_stack(&self) {
        self.native_stacks.set(self.native_stacks.get() + 1);
    }
    pub fn finish_native_stack(&self) {
        self.native_stacks.set(self.native_stacks.get() - 1);
    }
}
/// Whether no parked native stack can hold borrowed view bytes (see
/// [`ViewRegistry::start_native_stack`]).
pub fn views_can_compact() -> bool {
    ROOTS.with(|state| state.borrow().native_stacks.get() == 0)
}
// Like the heap state, access is exclusive because the driver parks while a coroutine runs.
unsafe impl Send for ViewRegistry {}
unsafe impl Sync for ViewRegistry {}
thread_local! {
    static ROOTS: std::cell::RefCell<std::sync::Arc<ViewRegistry>> =
        std::cell::RefCell::new(std::sync::Arc::new(ViewRegistry::default()));
}
/// This thread's current registry.
pub fn view_registry_handle() -> std::sync::Arc<ViewRegistry> {
    ROOTS.with(|state| state.borrow().clone())
}
/// Make `state` this thread's registry; returns the previous one.
pub fn enter_view_registry(state: std::sync::Arc<ViewRegistry>) -> std::sync::Arc<ViewRegistry> {
    ROOTS.with(|current| std::mem::replace(&mut *current.borrow_mut(), state))
}
fn with_roots<R>(
    f: impl FnOnce(&std::cell::RefCell<lumen_common::fasthash::FastMap<usize, Root>>) -> R,
) -> R {
    ROOTS.with(|state| f(&state.borrow().roots))
}

fn bump_generation() {
    ROOTS.with(|state| {
        let s = state.borrow();
        s.generation.set(s.generation.get().wrapping_add(1));
    });
}

const RESCAN_EVERY: u32 = 32;

/// Whether a compaction scan is worth its cost: the registry changed since the last one, or
/// enough calls passed that a root may have become eligible through plain string drops.
pub fn scan_due() -> bool {
    ROOTS.with(|state| {
        let s = state.borrow();
        if s.roots.borrow().is_empty() {
            return false;
        }
        let skipped = s.skipped.get();
        if s.generation.get() == s.scanned.get() && skipped < RESCAN_EVERY {
            s.skipped.set(skipped + 1);
            return false;
        }
        s.scanned.set(s.generation.get());
        s.skipped.set(0);
        true
    })
}

fn layout(cap: u32) -> Layout {
    Layout::from_size_align(HDR + cap as usize, std::mem::align_of::<Header>())
        .expect("string too large")
}

#[inline(always)]
fn mem_category() -> lumen_common::memcat::Guard {
    lumen_common::memcat::enter_if_generic(lumen_common::memcat::CategoryTag::STRINGS)
}

impl StrCore {
    /// Allocate with `cap` bytes of capacity, seeding `content` (must fit).
    fn alloc(content: &[u8], cap: u32) -> StrCore {
        debug_assert!(content.len() <= cap as usize);
        debug_assert!(cap & !CAP_MASK == 0, "capacity claims a flag bit");
        unsafe {
            let _mem = mem_category();
            let p = alloc(layout(cap)) as *mut Header;
            let p = NonNull::new(p).expect("allocation failed");
            // The hint holds for `content`; constructors that append more bytes afterwards
            // re-AND it with the extra bytes' ASCII-ness (see concat2/concat_grown).
            let hint = if content.is_ascii() { ASCII_HINT } else { 0 };
            p.as_ptr().write(Header {
                strong: Cell::new(1),
                len: Cell::new(content.len() as u32),
                cap: Cell::new(cap | hint),
                spare: Cell::new(0),
            });
            let data = (p.as_ptr() as *mut u8).add(HDR);
            std::ptr::copy_nonoverlapping(content.as_ptr(), data, content.len());
            StrCore { p }
        }
    }

    /// An exactly sized copy of `bytes`.
    #[inline]
    pub fn from_bytes(bytes: &[u8]) -> StrCore {
        StrCore::alloc(bytes, u32::try_from(bytes.len()).expect("string too large"))
    }

    /// A string filled straight from `read` (the `read(2)` shape: bytes written, 0 at the end),
    /// so the bytes exist once, in the string. `size_hint` is the expected length; a source that
    /// turns out longer grows the buffer. The ASCII hint is left clear.
    pub fn from_reader<E>(
        size_hint: usize,
        mut read: impl FnMut(&mut [u8]) -> Result<usize, E>,
    ) -> Result<StrCore, E> {
        let cap = size_hint.saturating_add(1);
        assert!(cap <= CAP_MASK as usize, "string too large");
        let mut s = unsafe {
            let _mem = mem_category();
            let p = std::alloc::alloc_zeroed(layout(cap as u32)) as *mut Header;
            let p = NonNull::new(p).expect("allocation failed");
            p.as_ptr().write(Header {
                strong: Cell::new(1),
                len: Cell::new(0),
                cap: Cell::new(cap as u32),
                spare: Cell::new(0),
            });
            StrCore { p }
        };
        let mut len = 0usize;
        loop {
            let cap = (s.hdr().cap.get() & CAP_MASK) as usize;
            if len == cap {
                s.grow_zeroed(cap);
            }
            let cap = (s.hdr().cap.get() & CAP_MASK) as usize;
            let buf = unsafe { std::slice::from_raw_parts_mut(s.data_mut().add(len), cap - len) };
            let n = read(buf)?;
            if n == 0 {
                break;
            }
            len += n;
        }
        s.hdr().len.set(len as u32);
        Ok(s)
    }

    /// Double the capacity of a flag-free, uniquely owned string; the new bytes are zero.
    fn grow_zeroed(&mut self, cap: usize) {
        let grown = (cap * 2).min(CAP_MASK as usize);
        assert!(grown > cap, "string too large");
        unsafe {
            let p = std::alloc::realloc(self.p.as_ptr() as *mut u8, layout(cap as u32), HDR + grown);
            self.p = NonNull::new(p as *mut Header).expect("allocation failed");
            self.hdr().cap.set(grown as u32);
            std::ptr::write_bytes(self.data_mut().add(cap), 0, grown - cap);
        }
    }

    #[inline]
    fn data_mut(&mut self) -> *mut u8 {
        unsafe { (self.p.as_ptr() as *mut u8).add(HDR) }
    }

    /// Whether the content is KNOWN all-ASCII (see [`ASCII_HINT`]).
    #[inline]
    pub fn ascii_hint(&self) -> bool {
        let h = self.hdr();
        h.cap.get() & ASCII_HINT != 0 || h.cap.get() & CONS != 0 && h.spare.get() & CONS_ASCII != 0
    }

    /// Record content found to be all-ASCII (mutators clear the hint again as needed).
    #[inline]
    pub fn mark_ascii(&self) {
        let h = self.hdr();
        if h.cap.get() & CONS != 0 {
            h.spare.set(h.spare.get() | CONS_ASCII);
        } else {
            h.cap.set(h.cap.get() | ASCII_HINT);
        }
    }

    #[inline]
    fn and_ascii(&self, extra_is_ascii: bool) {
        if !extra_is_ascii {
            let h = self.hdr();
            h.cap.set(h.cap.get() & !ASCII_HINT);
        }
    }

    /// The two halves concatenated (a single copy of each into the result).
    pub fn concat2(a: &[u8], b: &[u8]) -> StrCore {
        let total = a.len() + b.len();
        let s = StrCore::alloc(b"", u32::try_from(total).expect("string too large"));
        unsafe {
            let data = (s.p.as_ptr() as *mut u8).add(HDR);
            std::ptr::copy_nonoverlapping(a.as_ptr(), data, a.len());
            std::ptr::copy_nonoverlapping(b.as_ptr(), data.add(a.len()), b.len());
            s.hdr().len.set(total as u32);
        }
        s.and_ascii(a.is_ascii() && b.is_ascii());
        s
    }

    /// The parts concatenated in one allocation.
    pub fn concat_n(parts: &[&[u8]]) -> StrCore {
        let total: usize = parts.iter().map(|p| p.len()).sum();
        let s = StrCore::alloc(b"", u32::try_from(total).expect("string too large"));
        let mut at = 0;
        unsafe {
            let data = (s.p.as_ptr() as *mut u8).add(HDR);
            for p in parts {
                std::ptr::copy_nonoverlapping(p.as_ptr(), data.add(at), p.len());
                at += p.len();
            }
            s.hdr().len.set(total as u32);
        }
        s.and_ascii(parts.iter().all(|p| p.is_ascii()));
        s
    }

    #[inline]
    fn hdr(&self) -> &Header {
        unsafe { self.p.as_ref() }
    }

    #[inline]
    fn data(&self) -> *const u8 {
        let cap = self.hdr().cap.get();
        if cap & (VIEW | CONS) == 0 {
            return unsafe { (self.p.as_ptr() as *const u8).add(HDR) };
        }
        self.data_indirect(cap)
    }

    #[inline(never)]
    fn data_indirect(&self, cap: u32) -> *const u8 {
        unsafe {
            if cap & VIEW != 0 {
                (*(self.p.as_ptr() as *const ViewHdr)).data()
            } else {
                (self.flat_buffer().as_ptr() as *const u8).add(HDR)
            }
        }
    }

    /// Whether this string is a lazy concatenation not flattened yet or already flattened
    /// (see the module docs).
    #[inline]
    pub fn is_cons(&self) -> bool {
        self.hdr().cap.get() & CONS != 0
    }

    /// The encoding layer's bits of a concatenation node ([`CONS_LAYER_BITS`]); 0 otherwise.
    #[inline]
    pub fn cons_layer_bits(&self) -> u32 {
        if !self.is_cons() {
            return 0;
        }
        self.hdr().spare.get() & CONS_LAYER_BITS
    }

    /// The flat buffer of a concatenation node, building it on the first read.
    fn flat_buffer(&self) -> NonNull<Header> {
        debug_assert!(self.is_cons());
        let c = unsafe { &*(self.p.as_ptr() as *const ConsHdr) };
        if let Some(f) = c.flat.get() {
            return f;
        }
        let total = self.hdr().len.get() as usize;
        let out = StrCore::alloc(b"", total as u32);
        unsafe {
            let dst = (out.p.as_ptr() as *mut u8).add(HDR);
            let mut at = 0;
            let mut stack = vec![self.p];
            while let Some(n) = stack.pop() {
                let nh = n.as_ref();
                let leaf = if nh.cap.get() & CONS != 0 {
                    let nc = &*(n.as_ptr() as *const ConsHdr);
                    match nc.flat.get() {
                        Some(f) => f,
                        None => {
                            stack.push(nc.right.get().expect("unflattened node"));
                            stack.push(nc.left.get().expect("unflattened node"));
                            continue;
                        }
                    }
                } else {
                    n
                };
                let piece = std::mem::ManuallyDrop::new(StrCore { p: leaf });
                let bytes = piece.as_bytes();
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.add(at), bytes.len());
                at += bytes.len();
            }
            debug_assert_eq!(at, total);
            out.hdr().len.set(total as u32);
            if self.hdr().spare.get() & CONS_ASCII != 0 {
                out.mark_ascii();
            }
            let (l, r) = (c.left.take(), c.right.take());
            let flat = out.p;
            std::mem::forget(out);
            c.flat.set(Some(flat));
            release_all([l, r]);
            flat
        }
    }

    /// `a + b` without copying when the result is long: a lazy concatenation, flattened on
    /// first read. `None` when the result is short or one side is empty. `layer` runs only when
    /// a node would be made: `None` refuses it (the encoding cannot join these bytes as they
    /// are), `Some(bits)` gives the node's [`CONS_LAYER_BITS`].
    #[inline]
    pub fn cons_with(
        a: &StrCore,
        b: &StrCore,
        layer: impl FnOnce() -> Option<u32>,
    ) -> Option<StrCore> {
        let total = a.len().checked_add(b.len())?;
        if total < CONS_MIN || a.is_empty() || b.is_empty() {
            return None;
        }
        let bits = layer()?;
        debug_assert!(bits & !CONS_LAYER_BITS == 0);
        let total = u32::try_from(total).ok().filter(|&t| t <= CAP_MASK)?;
        Some(StrCore::cons_node(a, b, total, bits))
    }

    /// [`StrCore::cons_with`] for an encoding without layer bits.
    #[inline]
    pub fn cons(a: &StrCore, b: &StrCore) -> Option<StrCore> {
        StrCore::cons_with(a, b, || Some(0))
    }

    fn cons_node(a: &StrCore, b: &StrCore, total: u32, mut spare: u32) -> StrCore {
        if a.ascii_hint() && b.ascii_hint() {
            spare |= CONS_ASCII;
        }
        unsafe {
            let _mem = mem_category();
            let p = alloc(Layout::new::<ConsHdr>()) as *mut ConsHdr;
            let p = NonNull::new(p).expect("allocation failed");
            bump(&a.hdr().strong);
            bump(&b.hdr().strong);
            p.as_ptr().write(ConsHdr {
                h: Header {
                    strong: Cell::new(1),
                    len: Cell::new(total),
                    cap: Cell::new(CONS),
                    spare: Cell::new(spare),
                },
                left: Cell::new(Some(a.p)),
                right: Cell::new(Some(b.p)),
                flat: Cell::new(None),
            });
            StrCore { p: p.cast() }
        }
    }

    /// The byte length (no flattening).
    #[inline]
    pub fn len(&self) -> usize {
        self.hdr().len.get() as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// All of `parts` concatenated. A long first part (a growing accumulator in
    /// `s = s + a + b`) stays a lazy concatenation (`cons`, the layer's) with the rest;
    /// everything else is one allocation.
    pub fn concat_all_with(
        parts: &[&StrCore],
        cons: impl FnOnce(&StrCore, &StrCore) -> Option<StrCore>,
    ) -> StrCore {
        if let [first, rest @ ..] = parts {
            if first.len() >= CONS_MIN && !rest.is_empty() {
                let tail = match rest {
                    [one] => (*one).clone(),
                    _ => StrCore::concat_cores(rest),
                };
                if let Some(c) = cons(first, &tail) {
                    return c;
                }
            }
        }
        StrCore::concat_cores(parts)
    }

    /// The parts' bytes concatenated in one allocation.
    pub fn concat_cores(parts: &[&StrCore]) -> StrCore {
        let total: usize = parts.iter().map(|p| p.len()).sum();
        let s = StrCore::alloc(b"", u32::try_from(total).expect("string too large"));
        let mut at = 0;
        unsafe {
            let data = (s.p.as_ptr() as *mut u8).add(HDR);
            for p in parts {
                let p = p.as_bytes();
                std::ptr::copy_nonoverlapping(p.as_ptr(), data.add(at), p.len());
                at += p.len();
            }
            s.hdr().len.set(total as u32);
        }
        s.and_ascii(parts.iter().all(|p| p.ascii_hint() || p.as_bytes().is_ascii()));
        s
    }

    /// `piece` (a subslice of `self`) as a string: a view of `self`'s root when it is long
    /// enough to be worth one (see the module docs), else a copy (or `self` for all of it).
    pub fn sub(&self, piece: &[u8]) -> StrCore {
        let whole = self.as_bytes();
        let at = (piece.as_ptr() as usize).wrapping_sub(whole.as_ptr() as usize);
        if at == 0 && piece.len() == whole.len() {
            return self.clone();
        }
        if piece.len() < VIEW_MIN || !views_on() {
            return StrCore::from_bytes(piece);
        }
        if at > whole.len() || at + piece.len() > whole.len() {
            debug_assert!(false, "StrCore::sub of a foreign slice");
            return StrCore::from_bytes(piece);
        }
        let root = if self.is_view() {
            unsafe { (*(self.p.as_ptr() as *const ViewHdr)).root }
        } else if self.is_cons() {
            self.flat_buffer()
        } else {
            self.p
        };
        let rh = unsafe { root.as_ref() };
        if (rh.len.get() as usize) < VIEW_ROOT_MIN {
            return StrCore::from_bytes(piece);
        }
        let ascii = self.ascii_hint() || piece.is_ascii();
        bump(&rh.strong);
        rh.cap.set(rh.cap.get() | ROOT);
        unsafe {
            let _mem = mem_category();
            let v = alloc(Layout::new::<ViewHdr>()) as *mut ViewHdr;
            let v = NonNull::new(v).expect("allocation failed");
            let slot = with_roots(|r| {
                bump_generation();
                let mut r = r.borrow_mut();
                let e = r.entry(root.as_ptr() as usize).or_insert_with(|| Root {
                    views: Vec::new(),
                    bytes: 0,
                });
                e.views.push(v);
                e.bytes += piece.len() as u64;
                (e.views.len() - 1) as u32
            });
            v.as_ptr().write(ViewHdr {
                h: Header {
                    strong: Cell::new(1),
                    len: Cell::new(piece.len() as u32),
                    cap: Cell::new(VIEW | if ascii { ASCII_HINT } else { 0 }),
                    spare: Cell::new(0),
                },
                root,
                off: (piece.as_ptr() as usize - (root.as_ptr() as usize + HDR)) as u32,
                slot,
            });
            StrCore { p: v.cast() }
        }
    }

    /// Whether this string is a view (see the module docs).
    #[inline]
    pub fn is_view(&self) -> bool {
        self.hdr().cap.get() & VIEW != 0
    }

    /// `prefix + self` as a view of `self`'s root, when `self` is a view whose root holds
    /// exactly `prefix` right before it. Lets a chain of prefixed strings ("bound bound … f")
    /// share one buffer instead of copying the whole string per link.
    pub fn view_extend_front(&self, prefix: &[u8]) -> Option<StrCore> {
        if !self.is_view() {
            return None;
        }
        let (root, off) = unsafe {
            let v = &*(self.p.as_ptr() as *const ViewHdr);
            (
                std::mem::ManuallyDrop::new(StrCore { p: v.root }),
                v.off as usize,
            )
        };
        let start = off.checked_sub(prefix.len())?;
        let whole = root.as_bytes();
        if whole.get(start..off)? != prefix {
            return None;
        }
        let piece = whole.get(start..off + self.len())?;
        Some(root.sub(piece))
    }

    #[cold]
    unsafe fn drop_indirect(&mut self, cap: u32) {
        if cap & VIEW != 0 {
            self.drop_view();
        } else {
            release_all([Some(self.p)]);
        }
    }

    /// Free a view whose last reference is going: unregister it and release its root.
    #[cold]
    unsafe fn drop_view(&mut self) {
        let v = self.p.as_ptr() as *mut ViewHdr;
        let (root, slot, len) = ((*v).root, (*v).slot as usize, (*v).h.len.get() as usize);
        bump_generation();
        with_roots(|r| {
            let mut r = r.borrow_mut();
            let key = root.as_ptr() as usize;
            if let Some(e) = r.get_mut(&key) {
                e.views.swap_remove(slot);
                if let Some(moved) = e.views.get(slot) {
                    (*moved.as_ptr()).slot = slot as u32;
                }
                e.bytes = e.bytes.saturating_sub(len as u64);
                if e.views.is_empty() {
                    r.remove(&key);
                } else if e.views.capacity() > 64 && e.views.len() < e.views.capacity() / 4 {
                    // A split's list of 100k views must not stay that big when 1% survive.
                    e.views.shrink_to(e.views.len() * 2);
                }
            }
        });
        dealloc(v as *mut u8, Layout::new::<ViewHdr>());
        drop(StrCore { p: root });
    }

    /// The content (flattens a concatenation).
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.data(), self.hdr().len.get() as usize) }
    }

    /// Pointer identity (cache keys — same contract as `Rc::as_ptr`).
    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.p.as_ptr() as *const u8
    }

    #[inline]
    pub fn ptr_eq(a: &StrCore, b: &StrCore) -> bool {
        a.p == b.p
    }

    #[inline]
    pub fn strong_count(&self) -> usize {
        self.hdr().strong.get() as usize
    }

    /// Append in place when this is the ONLY reference and capacity suffices. Returns false
    /// (without modifying anything) otherwise — the caller copies. The unique-owner requirement
    /// is what makes the mutation invisible: no other handle can observe the content, and the
    /// caller must not hold a borrow of `self` across the call (enforced by `&mut self`).
    #[inline]
    pub fn append_in_place(&mut self, x: &[u8]) -> bool {
        let h = self.hdr();
        if h.strong.get() != 1 {
            return false;
        }
        let len = h.len.get() as usize;
        let n = x.len();
        if len + n > (h.cap.get() & CAP_MASK) as usize {
            return false;
        }
        unsafe {
            let data = (self.p.as_ptr() as *mut u8).add(HDR);
            copy_small(data.add(len), x.as_ptr(), n);
        }
        h.len.set((len + n) as u32);
        h.spare.set(0);
        self.and_ascii(if n == 1 { x[0] < 0x80 } else { x.is_ascii() });
        true
    }

    /// The header that holds this string's cached hash: its own, or a concatenation's flat
    /// buffer (built here).
    #[inline]
    fn hash_header(&self) -> &Header {
        if self.is_cons() {
            unsafe { &*self.flat_buffer().as_ptr() }
        } else {
            self.hdr()
        }
    }

    /// The seeded 32-bit hash of the content (never 0), cached in the header (see the module
    /// docs). Equal content hashes equally whatever the representation (flat, view or rope).
    #[inline]
    pub fn cached_hash(&self) -> u32 {
        let h = self.hash_header();
        let cached = h.spare.get();
        if cached != 0 {
            return cached;
        }
        self.hash_slow(h)
    }

    /// The hash [`StrCore::cached_hash`] gives a string with content `bytes` (lookups by raw
    /// bytes without building a string).
    #[inline]
    pub fn hash_of(bytes: &[u8]) -> u32 {
        let full = lumen_common::fasthash::hash_bytes(bytes);
        let folded = (full ^ (full >> 32)) as u32;
        if folded == 0 {
            1
        } else {
            folded
        }
    }

    #[cold]
    fn hash_slow(&self, h: &Header) -> u32 {
        let v = StrCore::hash_of(self.as_bytes());
        h.spare.set(v);
        v
    }

    /// The cached hash if computed (0 otherwise); never flattens.
    #[inline]
    fn hash_if_known(&self) -> u32 {
        if self.is_cons() {
            let c = unsafe { &*(self.p.as_ptr() as *const ConsHdr) };
            return c.flat.get().map_or(0, |f| unsafe { f.as_ref() }.spare.get());
        }
        self.hdr().spare.get()
    }

    /// `self + x` with growth capacity: used by the fused append ops when in-place didn't apply.
    /// Doubles (at least) so a rebuilt accumulator amortizes the next appends.
    pub fn concat_grown(&self, x: &[u8]) -> StrCore {
        let need = self.as_bytes().len() + x.len();
        let cap = u32::try_from((need * 2).max(32))
            .unwrap_or(CAP_MASK)
            .min(CAP_MASK); // the top bits are flags, never capacity
        let s = StrCore::alloc(self.as_bytes(), cap.max(need as u32));
        unsafe {
            let data = (s.p.as_ptr() as *mut u8).add(HDR);
            std::ptr::copy_nonoverlapping(x.as_ptr(), data.add(self.as_bytes().len()), x.len());
        }
        s.hdr().len.set(need as u32);
        s.and_ascii(x.is_ascii());
        s
    }
}

/// `copy_nonoverlapping` with fixed-size copies for the tiny appends that dominate string
/// building (no `memcpy` call for up to 8 bytes).
#[inline(always)]
unsafe fn copy_small(dst: *mut u8, src: *const u8, n: usize) {
    match n {
        0 => {}
        1 => *dst = *src,
        2..=3 => {
            std::ptr::copy_nonoverlapping(src, dst, 2);
            std::ptr::copy_nonoverlapping(src.add(n - 2), dst.add(n - 2), 2);
        }
        4..=8 => {
            std::ptr::copy_nonoverlapping(src, dst, 4);
            std::ptr::copy_nonoverlapping(src.add(n - 4), dst.add(n - 4), 4);
        }
        _ => std::ptr::copy_nonoverlapping(src, dst, n),
    }
}

impl Clone for StrCore {
    #[inline(always)]
    fn clone(&self) -> StrCore {
        bump(&self.hdr().strong);
        StrCore { p: self.p }
    }
}

impl Drop for StrCore {
    #[inline]
    fn drop(&mut self) {
        let h = self.hdr();
        let s = h.strong.get();
        if s == 1 {
            let cap = h.cap.get();
            if cap & (VIEW | CONS) != 0 {
                unsafe { self.drop_indirect(cap) };
                return;
            }
            unsafe { dealloc(self.p.as_ptr() as *mut u8, layout(cap & CAP_MASK)) };
        } else if s != STRONG_STICKY {
            h.strong.set(s - 1);
        }
    }
}

/// Release one reference to each of `nodes`, freeing the ones that were the last and, for a
/// concatenation node, the references it held — iteratively, however deep the chain.
unsafe fn release_all<const N: usize>(nodes: [Option<NonNull<Header>>; N]) {
    let mut stack: Vec<NonNull<Header>> = nodes.into_iter().flatten().collect();
    while let Some(n) = stack.pop() {
        let h = n.as_ref();
        let strong = h.strong.get();
        if strong == STRONG_STICKY {
            continue;
        }
        if strong > 1 {
            h.strong.set(strong - 1);
            continue;
        }
        let cap = h.cap.get();
        if cap & CONS != 0 {
            let c = &*(n.as_ptr() as *const ConsHdr);
            stack.extend(c.left.take());
            stack.extend(c.right.take());
            stack.extend(c.flat.take());
            dealloc(n.as_ptr() as *mut u8, Layout::new::<ConsHdr>());
        } else {
            drop(StrCore { p: n });
        }
    }
}

#[inline(always)]
fn bump(c: &Cell<u32>) {
    let s = c.get();
    c.set(s + (s != STRONG_STICKY) as u32);
}

/// Content equality; a rope compares its flattened bytes. Two known, different cached hashes
/// settle it without reading the bytes.
impl PartialEq for StrCore {
    fn eq(&self, other: &StrCore) -> bool {
        if StrCore::ptr_eq(self, other) {
            return true;
        }
        if self.len() != other.len() {
            return false;
        }
        let (a, b) = (self.hash_if_known(), other.hash_if_known());
        if a != 0 && b != 0 && a != b {
            return false;
        }
        lumen_common::scan::bytes_equal(self.as_bytes(), other.as_bytes())
    }
}
impl Eq for StrCore {}

/// Compact the roots only views still reference and that the views cover less than half of
/// (see the module docs); returns the bytes freed. The caller guarantees no slice borrowed from
/// a view is alive (it runs between host tasks).
pub fn compact_views() -> usize {
    let keys: Vec<usize> = with_roots(|r| {
        r.borrow()
            .iter()
            .filter(|(&k, e)| unsafe {
                let h = &*(k as *const Header);
                h.strong.get() as usize == e.views.len() && e.bytes < h.len.get() as u64 / 2
            })
            .map(|(&k, _)| k)
            .collect()
    });
    let mut freed = 0;
    for k in keys {
        let Some(mut e) = with_roots(|r| r.borrow_mut().remove(&k)) else {
            continue;
        };
        unsafe {
            let old = k as *mut Header;
            let base = (old as *const u8).add(HDR);
            let off = |v: &NonNull<ViewHdr>| (*v.as_ptr()).off as usize;
            // The used ranges, merged (views overlap: a line and its trimmed middle).
            let mut ranges: Vec<(usize, usize)> = e
                .views
                .iter()
                .map(|v| (off(v), off(v) + (*v.as_ptr()).h.len.get() as usize))
                .collect();
            ranges.sort_unstable();
            // (from, to, offset in the new buffer)
            let mut merged: Vec<(usize, usize, usize)> = Vec::new();
            let mut total = 0;
            for (a, b) in ranges {
                match merged.last_mut() {
                    Some(m) if a <= m.1 => {
                        if b > m.1 {
                            total += b - m.1;
                            m.1 = b;
                        }
                    }
                    _ => {
                        merged.push((a, b, total));
                        total += b - a;
                    }
                }
            }
            let new = StrCore::alloc(b"", total as u32);
            let nd = (new.p.as_ptr() as *mut u8).add(HDR);
            for &(a, b, at) in &merged {
                std::ptr::copy_nonoverlapping(base.add(a), nd.add(at), b - a);
            }
            let nh = new.hdr();
            nh.len.set(total as u32);
            nh.cap
                .set(total as u32 | ((*old).cap.get() & ASCII_HINT) | ROOT);
            nh.strong.set(e.views.len() as u32);
            for v in &e.views {
                let at = off(v);
                let m = merged[merged.partition_point(|m| m.0 <= at) - 1];
                (*v.as_ptr()).off = (m.2 + (at - m.0)) as u32;
                (*v.as_ptr()).root = new.p;
            }
            freed += (*old).len.get() as usize - total;
            dealloc(old as *mut u8, layout((*old).cap.get() & CAP_MASK));
            let nk = new.p.as_ptr() as usize;
            std::mem::forget(new);
            e.views.shrink_to_fit();
            e.bytes = e
                .views
                .iter()
                .map(|v| (*v.as_ptr()).h.len.get() as u64)
                .sum();
            with_roots(|r| r.borrow_mut().insert(nk, e));
        }
    }
    freed
}

/// `(roots, views, root bytes)` of the view registry (memory accounting and tests).
pub fn view_stats() -> (usize, usize, usize) {
    with_roots(|r| {
        let r = r.borrow();
        let views = r.values().map(|e| e.views.len()).sum();
        let bytes = r
            .keys()
            .map(|&k| unsafe { (*(k as *const Header)).len.get() as usize })
            .sum();
        (r.len(), views, bytes)
    })
}

#[cfg(test)]
impl StrCore {
    /// The raw `cap` word (flag bits included).
    pub(super) fn cap_word(&self) -> u32 {
        self.hdr().cap.get()
    }
}
