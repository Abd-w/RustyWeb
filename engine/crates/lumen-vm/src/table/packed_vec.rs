//! Growable packed element buffer with room at both ends.
//!
//! A `Vec<Property>` whose live run may start `head` slots into its allocation, so `shift` and
//! `unshift` move one pointer instead of every element: removing the first element advances
//! the start, and inserting before it reuses the slots freed that way (or opens a fresh run of
//! front slack). Indexed access is unchanged, and the JIT reads `ptr` and the `u32` `len`.
//!
//! A small array's buffer can instead be the element slots trailing its own heap box (`inline`):
//! the vector then owns the elements but not the memory, and outgrowing the slots moves the
//! run to an ordinary heap buffer.
//!
//! Each element is one [`DenseSlot`] (JS: a NaN-boxed word): packed elements are plain values or
//! holes, so no per-element attributes are stored. A language whose element needs anything else
//! moves the array to classic storage (see [`super::dense`]).
use std::cell::Cell;
use std::mem::ManuallyDrop;

/// A packed element slot. `pack` builds one from a language value; a hole marks an absent
/// element.
///
/// # Safety
/// A slot whose `needs_drop()` is false (holes included) must own nothing: [`PackedVec`] skips
/// dropping it and copies runs of such slots bitwise as their clones.
pub unsafe trait DenseSlot: Clone {
    type Value;
    fn pack(v: Self::Value) -> Self;
    fn is_hole(&self) -> bool;
    fn needs_drop(&self) -> bool;
}

// SAFETY: `needs_drop` is false exactly for words that hold no counted handle (see `PackSpec`),
// and such words are plain bits.
unsafe impl<P: crate::value::PackSpec> DenseSlot for crate::value::Packed<P> {
    type Value = P::Value;
    #[inline(always)]
    fn pack(v: P::Value) -> Self {
        crate::value::Packed::pack(v)
    }
    #[inline(always)]
    fn is_hole(&self) -> bool {
        crate::value::Packed::is_hole(self)
    }
    #[inline(always)]
    fn needs_drop(&self) -> bool {
        crate::value::Packed::needs_drop(self)
    }
}

/// A slot type for layout facts that do not depend on the slot (offsets, the empty sidecar).
#[derive(Clone)]
pub(crate) struct NoSlot(#[allow(dead_code)] u64);

unsafe impl DenseSlot for NoSlot {
    type Value = u64;
    fn pack(v: u64) -> Self {
        NoSlot(v)
    }
    fn is_hole(&self) -> bool {
        self.0 == 0
    }
    fn needs_drop(&self) -> bool {
        false
    }
}

#[repr(C)]
pub struct PackedVec<E: DenseSlot> {
    /// First live element; `head` slots after the allocation start. Null only in the absent
    /// state ([`Self::NONE`]) a sidecar holds while its elements are not packed.
    ptr: *mut E,
    len: u32,
    /// Capacity counted from `ptr` (the allocation holds `head + cap`).
    cap: u32,
    /// Uninitialized slots in front of `ptr`.
    head: u32,
    /// No live element is known to be a hole. Cleared by any mutable element access that could
    /// change that; [`PackedVec::all_plain`] re-proves it with a scan.
    plain: Cell<bool>,
    /// Every live element is known to be plain and to hold no heap handle (numbers, booleans,
    /// `undefined`, `null`): copies are a `memcpy` and dropping needs no per-element work.
    /// Implies `plain`; [`PackedVec::all_flat`] re-proves it.
    flat: Cell<bool>,
    /// The slots are the element area of the owning array's heap box (see `DenseStorage`), not
    /// an allocation of this vector: never freed here.
    inline: bool,
}

#[inline]
fn is_plain<E: DenseSlot>(p: &E) -> bool {
    !p.is_hole()
}

/// Plain, and no handle to release or retain.
#[inline]
fn is_flat<E: DenseSlot>(p: &E) -> bool {
    !p.is_hole() && !p.needs_drop()
}

/// Drop `len` words at `ptr`, skipping those that hold no handle.
unsafe fn drop_elems<E: DenseSlot>(ptr: *mut E, len: usize) {
    for k in 0..len {
        let p = ptr.add(k);
        if (*p).needs_drop() {
            std::ptr::drop_in_place(p);
        }
    }
}

pub const PACKED_PTR: usize = std::mem::offset_of!(PackedVec<NoSlot>, ptr);
pub const PACKED_LEN: usize = std::mem::offset_of!(PackedVec<NoSlot>, len);
/// The `plain` and `flat` proofs (one byte each): native code that writes a hole or a handle
/// into an element clears them.
pub const PACKED_PLAIN: usize = std::mem::offset_of!(PackedVec<NoSlot>, plain);
pub const PACKED_FLAT: usize = std::mem::offset_of!(PackedVec<NoSlot>, flat);
const _: () = assert!(std::mem::size_of::<Cell<bool>>() == 1);

#[inline]
fn u32_len(n: usize) -> u32 {
    u32::try_from(n).expect("packed elements exceed u32 capacity")
}

impl<E: DenseSlot> PackedVec<E> {
    /// The absent state: no packed elements (see `DenseBuffers::packed`).
    pub const NONE: Self = PackedVec {
        ptr: std::ptr::null_mut(),
        len: 0,
        cap: 0,
        head: 0,
        plain: Cell::new(true),
        flat: Cell::new(true),
        inline: false,
    };

    #[inline(always)]
    pub fn is_none(&self) -> bool {
        self.ptr.is_null()
    }

    /// Packed storage over `cap` in-box slots at `buf` whose first `len` are initialized.
    ///
    /// # Safety
    /// `buf` must be the element area of the heap box holding the sidecar this vector is
    /// stored in, valid for `cap` elements for as long as that box's object lives.
    #[inline(always)]
    pub const unsafe fn inline_raw(
        buf: *mut E,
        len: usize,
        cap: usize,
    ) -> Self {
        PackedVec {
            ptr: buf,
            len: len as u32,
            cap: cap as u32,
            head: 0,
            plain: Cell::new(len == 0),
            flat: Cell::new(len == 0),
            inline: true,
        }
    }

    pub fn with_capacity(n: usize) -> Self {
        Self::from(Vec::with_capacity(n))
    }

    /// The buffer as an ordinary vector of capacity at least `min_cap`: the live run is moved
    /// down to the allocation start, or out of in-box slots into a fresh allocation.
    pub fn into_vec(self, min_cap: usize) -> Vec<E> {
        let me = ManuallyDrop::new(self);
        let len = me.len as usize;
        unsafe {
            if me.inline {
                let mut v = Vec::with_capacity(min_cap.max(len));
                std::ptr::copy_nonoverlapping(me.ptr, v.as_mut_ptr(), len);
                v.set_len(len);
                return v;
            }
            let base = me.ptr.sub(me.head as usize);
            if me.head != 0 {
                std::ptr::copy(me.ptr, base, len);
            }
            Vec::from_raw_parts(base, len, (me.cap + me.head) as usize)
        }
    }

    /// Whether every element is a plain data property (see `plain`); a failed proof costs a
    /// scan, a successful one is remembered.
    pub fn all_plain(&self) -> bool {
        if !self.plain.get() {
            self.plain.set(self.iter().all(is_plain));
        }
        self.plain.get()
    }

    /// Whether every element is flat (see `flat`); memoized like [`Self::all_plain`].
    pub fn all_flat(&self) -> bool {
        if !self.flat.get() && self.iter().all(is_flat) {
            self.flat.set(true);
            self.plain.set(true);
        }
        self.flat.get()
    }

    /// The remembered proof that every element is plain (no scan: `false` may be stale).
    #[inline]
    pub fn known_plain(&self) -> bool {
        self.plain.get()
    }

    /// A copy of elements `start..end`, which the caller proved flat: one `memcpy`.
    pub fn copy_flat(&self, start: usize, end: usize) -> Self {
        let run = &self[start..end];
        let mut v: Vec<E> = Vec::with_capacity(run.len());
        // SAFETY: flat words own nothing, so a bitwise copy is a clone.
        unsafe {
            std::ptr::copy_nonoverlapping(run.as_ptr(), v.as_mut_ptr(), run.len());
            v.set_len(run.len());
        }
        let p = Self::from(v);
        p.plain.set(true);
        p.flat.set(true);
        p
    }

    /// Record `p`'s effect on the proofs as it joins the elements.
    #[inline]
    fn note(&self, p: &E) {
        let plain = !p.is_hole();
        self.plain.set(self.plain.get() & plain);
        self.flat.set(self.flat.get() & plain & !p.needs_drop());
    }

    /// Element `n` for a value-only write (`set_value` of a non-hole): keeps the `plain` proof
    /// (the value may become a handle: `flat` is dropped).
    #[inline]
    pub fn get_value_mut(&mut self, n: usize) -> Option<&mut E> {
        if n < self.len as usize {
            self.flat.set(false);
            Some(unsafe { &mut *self.ptr.add(n) })
        } else {
            None
        }
    }

    /// Shrink a heap buffer (and any front slack) to the live run. In-box and absent storage is
    /// left alone. Returns the bytes given back.
    pub fn release_slack(&mut self) -> usize {
        if self.ptr.is_null() || self.inline {
            return 0;
        }
        let _mem = lumen_common::memcat::enter_if_generic(lumen_common::memcat::CategoryTag::ARRAYS);
        let slack = (self.cap - self.len + self.head) as usize * std::mem::size_of::<E>();
        if slack == 0 {
            return 0;
        }
        self.with_vec(0, |v| v.shrink_to_fit());
        slack
    }

    /// Run `f` on the buffer as a `Vec` of capacity at least `min_cap` (for operations that
    /// may reallocate).
    fn with_vec<R>(&mut self, min_cap: usize, f: impl FnOnce(&mut Vec<E>) -> R) -> R {
        let (plain, flat) = (self.plain.get(), self.flat.get());
        let taken = std::mem::take(self);
        let mut v = taken.into_vec(min_cap);
        let r = f(&mut v);
        *self = Self::from(v);
        self.plain.set(plain);
        self.flat.set(flat);
        r
    }

    /// Ensure room for `extra` more elements at the back. A buffer with front slack is
    /// compacted first, and then grown so that at least `len` slots stay free: a queue that
    /// shifts and pushes in turn pays for one move per `len` operations. Growth doubles: growing
    /// by half (V8, QuickJS) leaves less slack, but measured a higher peak RSS for large arrays
    /// here — more reallocations, fewer of them extended in place by the system allocator.
    #[inline(never)]
    pub fn reserve(&mut self, extra: usize) {
        let (len, cap) = (self.len as usize, self.cap as usize);
        if cap - len >= extra {
            return;
        }
        let want = if self.head != 0 {
            extra.max(len)
        } else {
            extra
        };
        let total = cap + self.head as usize;
        if !self.inline && total - len >= want {
            self.with_vec(0, |_| ());
            return;
        }
        let new_cap = (len + want).max(total * 2).max(4);
        let _mem = lumen_common::memcat::enter_if_generic(lumen_common::memcat::CategoryTag::ARRAYS);
        self.with_vec(new_cap, |v| v.reserve_exact(new_cap - v.len()));
    }

    #[inline]
    pub fn push(&mut self, p: E) {
        if self.len == self.cap {
            self.reserve(1);
        }
        self.note(&p);
        unsafe { self.ptr.add(self.len as usize).write(p) };
        self.len += 1;
    }

    pub fn pop(&mut self) -> Option<E> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        Some(unsafe { self.ptr.add(self.len as usize).read() })
    }

    /// Remove and return the first element: O(1), the slot becomes front slack.
    pub fn pop_front(&mut self) -> Option<E> {
        if self.len == 0 {
            return None;
        }
        let p = unsafe { self.ptr.read() };
        self.ptr = unsafe { self.ptr.add(1) };
        self.len -= 1;
        self.cap -= 1;
        self.head += 1;
        // Give most of a drained front back once it dwarfs what is live.
        if !self.inline && self.head >= 64 && self.head > 4 * self.len {
            self.with_vec(0, |v| v.shrink_to(v.len() * 2));
        }
        Some(p)
    }

    /// Insert `items` before the first element, in order. Uses front slack when there is
    /// enough, else moves the run once into a buffer with `len` slots of new front slack.
    pub fn prepend(&mut self, items: impl ExactSizeIterator<Item = E>) {
        let n = items.len();
        if n == 0 {
            return;
        }
        if (self.head as usize) < n {
            let slack = n.max(self.len as usize).max(4);
            let mut fresh: Vec<E> = Vec::with_capacity(slack + self.cap as usize);
            let base = fresh.as_mut_ptr();
            let old = std::mem::take(self);
            let (len, plain, flat) = (old.len as usize, old.plain.get(), old.flat.get());
            let mut old = old.into_vec(0);
            unsafe {
                std::ptr::copy_nonoverlapping(old.as_ptr(), base.add(slack), len);
                old.set_len(0);
            }
            drop(old);
            let fresh = ManuallyDrop::new(fresh);
            *self = Self {
                ptr: unsafe { base.add(slack) },
                len: u32_len(len),
                cap: u32_len(fresh.capacity() - slack),
                head: u32_len(slack),
                plain: Cell::new(plain),
                flat: Cell::new(flat),
                inline: false,
            };
        }
        unsafe {
            let start = self.ptr.sub(n);
            for (k, p) in items.take(n).enumerate() {
                self.note(&p);
                start.add(k).write(p);
            }
            self.ptr = start;
        }
        let n = n as u32;
        self.len += n;
        self.cap += n;
        self.head -= n;
    }

    /// Replace `del` elements at `start` with `items`, returning the removed ones. At the front
    /// this is slack bookkeeping; elsewhere one move of the tail.
    pub fn splice(
        &mut self,
        start: usize,
        del: usize,
        items: impl ExactSizeIterator<Item = E>,
    ) -> Vec<E> {
        debug_assert!(start + del <= self.len as usize);
        if start == 0 {
            let removed = (0..del).filter_map(|_| self.pop_front()).collect();
            self.prepend(items);
            return removed;
        }
        let items: Vec<E> = items.collect();
        items.iter().for_each(|p| self.note(p));
        self.with_vec(0, |v| v.splice(start..start + del, items).collect())
    }

    pub fn truncate(&mut self, n: usize) {
        if n >= self.len as usize {
            return;
        }
        let (tail, count) = (unsafe { self.ptr.add(n) }, self.len as usize - n);
        self.len = n as u32;
        if !self.flat.get() {
            unsafe { drop_elems(tail, count) };
        }
    }

    pub fn resize_with(&mut self, n: usize, mut f: impl FnMut() -> E) {
        if n <= self.len as usize {
            self.truncate(n);
            return;
        }
        self.reserve(n - self.len as usize);
        while (self.len as usize) < n {
            self.push(f());
        }
    }

    pub fn extend(&mut self, items: impl Iterator<Item = E>) {
        self.reserve(items.size_hint().0);
        for p in items {
            self.push(p);
        }
    }
}

impl<E: DenseSlot> From<Vec<E>> for PackedVec<E> {
    fn from(v: Vec<E>) -> Self {
        lumen_common::memcat::retag_vec(&v, lumen_common::memcat::CategoryTag::ARRAYS);
        let mut v = ManuallyDrop::new(v);
        PackedVec {
            ptr: v.as_mut_ptr(),
            len: u32_len(v.len()),
            cap: u32_len(v.capacity()),
            head: 0,
            // Unknown until proved (a scan on first need), except for nothing at all.
            plain: Cell::new(v.is_empty()),
            flat: Cell::new(v.is_empty()),
            inline: false,
        }
    }
}

impl<E: DenseSlot> PackedVec<E> {
    /// `v`, whose elements the caller has checked are all present (no holes).
    pub fn from_plain(v: Vec<E>) -> Self {
        let p = Self::from(v);
        p.plain.set(true);
        p
    }
}

impl<E: DenseSlot> Default for PackedVec<E> {
    fn default() -> Self {
        Self::from(Vec::new())
    }
}

impl<E: DenseSlot> Clone for PackedVec<E> {
    /// A copy is always a heap buffer (in-box slots belong to their box).
    fn clone(&self) -> Self {
        if self.is_none() {
            return Self::NONE;
        }
        if self.flat.get() {
            return self.copy_flat(0, self.len as usize);
        }
        Self::from(self.to_vec())
    }
}

impl<E: DenseSlot> Drop for PackedVec<E> {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        unsafe {
            if !self.flat.get() {
                drop_elems(self.ptr, self.len as usize);
            }
            if !self.inline {
                let base = self.ptr.sub(self.head as usize);
                drop(Vec::from_raw_parts(
                    base,
                    0,
                    (self.cap + self.head) as usize,
                ));
            }
        }
    }
}

impl<E: DenseSlot> std::ops::Deref for PackedVec<E> {
    type Target = [E];
    #[inline]
    fn deref(&self) -> &[E] {
        debug_assert!(!self.ptr.is_null());
        unsafe { std::slice::from_raw_parts(self.ptr, self.len as usize) }
    }
}

impl<E: DenseSlot> std::ops::DerefMut for PackedVec<E> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [E] {
        debug_assert!(!self.ptr.is_null());
        self.plain.set(false);
        self.flat.set(false);
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len as usize) }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::rc::Rc;

    #[derive(Clone, Debug)]
    pub(crate) enum Slot {
        Hole,
        Num(f64),
        Obj(#[allow(dead_code)] Rc<()>),
    }

    pub(crate) enum Val {
        Hole,
        Num(f64),
        Obj(Rc<()>),
    }

    unsafe impl DenseSlot for Slot {
        type Value = Val;
        fn pack(v: Val) -> Self {
            match v {
                Val::Hole => Slot::Hole,
                Val::Num(f) => Slot::Num(f),
                Val::Obj(o) => Slot::Obj(o),
            }
        }
        fn is_hole(&self) -> bool {
            matches!(self, Slot::Hole)
        }
        fn needs_drop(&self) -> bool {
            matches!(self, Slot::Obj(_))
        }
    }

    impl Slot {
        fn as_num(&self) -> Option<f64> {
            match self {
                Slot::Num(f) => Some(*f),
                _ => None,
            }
        }
    }

    fn nums(p: &PackedVec<Slot>) -> Vec<f64> {
        p.iter().map(|p| p.as_num().unwrap_or(f64::NAN)).collect()
    }
    fn prop(n: f64) -> Slot {
        Slot::Num(n)
    }

    #[test]
    fn queue_and_deque_operations() {
        let mut p = PackedVec::default();
        for k in 0..10 {
            p.push(prop(k as f64));
        }
        for k in 0..10_000 {
            assert!(p.pop_front().is_some());
            p.push(prop((k + 10) as f64));
        }
        assert_eq!(
            nums(&p),
            (10_000..10_010).map(|k| k as f64).collect::<Vec<_>>()
        );
        p.prepend([prop(-2.0), prop(-1.0)].into_iter());
        assert_eq!(nums(&p)[..3], [-2.0, -1.0, 10_000.0]);
        for k in 0..1000 {
            p.prepend(std::iter::once(prop(-(k as f64) - 3.0)));
        }
        assert_eq!(p.len(), 1012);
        assert_eq!(nums(&p)[0], -1002.0);
        p.truncate(5);
        let q = p.clone();
        assert_eq!(nums(&q), nums(&p));
        while p.pop_front().is_some() {}
        assert!(p.is_empty());
        p.resize_with(3, || prop(7.0));
        assert_eq!(nums(&p), [7.0, 7.0, 7.0]);
    }

    #[test]
    fn inline_slots_spill_on_growth() {
        let mut slots = [const { std::mem::MaybeUninit::<Slot>::uninit() }; 4];
        let buf = slots.as_mut_ptr().cast::<Slot>();
        let mut p = unsafe { PackedVec::inline_raw(buf, 0, 4) };
        for k in 0..3 {
            p.push(prop(k as f64));
        }
        assert!(p.inline && p.ptr == buf);
        assert!(p.pop_front().is_some_and(|p| p.as_num() == Some(0.0)));
        p.prepend(std::iter::once(prop(-1.0)));
        assert!(p.inline);
        for k in 3..12 {
            p.push(prop(k as f64));
        }
        assert!(!p.inline);
        assert_eq!(
            nums(&p),
            [
                -1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0
            ]
        );
        let mut q = unsafe { PackedVec::inline_raw(buf, 0, 4) };
        q.push(prop(1.0));
        q.prepend([prop(-3.0), prop(-2.0)].into_iter());
        assert!(!q.inline);
        assert_eq!(nums(&q), [-3.0, -2.0, 1.0]);
    }

    #[test]
    fn holes_and_handles_drive_the_plain_and_flat_proofs() {
        let o = Rc::new(());
        let mut p = PackedVec::default();
        p.push(prop(1.0));
        assert!(p.all_plain() && p.all_flat());
        p.push(Slot::Hole);
        assert!(!p.known_plain() && !p.all_plain() && !p.all_flat());
        p[1] = Slot::Obj(o.clone());
        assert!(p.all_plain() && !p.all_flat());
        assert_eq!(Rc::strong_count(&o), 2);
        let q = p.clone();
        assert_eq!(Rc::strong_count(&o), 3);
        drop(q);
        p.truncate(1);
        assert_eq!(Rc::strong_count(&o), 1);
        assert!(p.all_flat());
        let copy = p.copy_flat(0, 1);
        assert_eq!(nums(&copy), [1.0]);
    }
}
