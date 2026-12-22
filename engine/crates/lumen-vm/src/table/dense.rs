//! The dense element sidecar: packed elements, or the classic slot map and numeric mirror.
//!
//! The language owns the element semantics (which values may be packed, when the mirror may
//! hold an element, how keys map to indices); this module owns the storage and its layout. JS
//! arrays use `DenseStorage<PackedValue>` (`crates/lumen-js/src/value/props`).
use super::packed_vec::{DenseSlot, NoSlot, PackedVec};
use std::ptr::NonNull;

/// Dense slot map hole marker: `elems[n] == NO_SLOT` names no entry (also caps how many entries
/// dense slots can address).
pub const NO_SLOT: u32 = u32::MAX;

/// Mirror flag (see [`Classic::mirror`]): the mirror is coherent with the elements.
pub const MIRROR_OK: u8 = 1;
/// The mirror holds no hole.
pub const MIRROR_NO_HOLES: u8 = 2;
/// Every non-hole mirror value is an exact i32 (bit-identical through an i32 round trip, which
/// also excludes -0.0).
pub const MIRROR_ALL_I32: u8 = 4;
/// The mirror's hole sentinel: a quiet-NaN payload no arithmetic produces. A user CAN craft
/// this exact bit pattern (typed-array punning), so the write paths refuse to mirror it: it is
/// never stored as data, which is what makes reading it back as "absent" sound.
pub const MIRROR_HOLE: u64 = 0x7FF8_DEAD_0000_0001;

/// Exact-i32 (and not -0.0): the value survives an i32 round trip bit-identically.
#[inline]
pub fn f64_exact_i32(f: f64) -> bool {
    (f as i32 as f64).to_bits() == f.to_bits()
}

/// The classic element representation (sparse, holey and numeric-mirror arrays; JS also uses it
/// for index keys on ordinary objects). Allocated only once a map uses it.
#[derive(Clone)]
pub struct Classic {
    /// `elems[n]` is the owner's entry slot of element `n`, or [`NO_SLOT`].
    pub elems: Vec<u32>,
    /// The raw-f64 read mirror of the elements. While `mirror_flags & MIRROR_OK`:
    /// `mirror.len() == elems.len()`, and `mirror[n]` is [`MIRROR_HOLE`] exactly when `elems[n]`
    /// names no element, else the element is a plain value the language reads as the number
    /// `mirror[n]`. Element reads become one indexed load. The owner's entries stay
    /// authoritative: writers dual-store or turn the mirror off ([`DenseStorage::mirror_off`]).
    pub mirror: Vec<f64>,
    /// Live hole count in `mirror` (descending array fills pad with holes and then fill them:
    /// `MIRROR_NO_HOLES` comes back when this returns to zero).
    pub mirror_holes: u32,
    /// [`MIRROR_OK`] | [`MIRROR_ALL_I32`] | [`MIRROR_NO_HOLES`].
    pub mirror_flags: u8,
}

impl Default for Classic {
    fn default() -> Self {
        Classic {
            elems: Vec::new(),
            mirror: Vec::new(),
            mirror_holes: 0,
            mirror_flags: MIRROR_DEFAULT,
        }
    }
}

/// An element sidecar. Packed mode (`packed` present) keeps the elements themselves, in order;
/// otherwise the elements are the owner's entry slots, addressed through `classic`.
#[repr(C)]
pub struct DenseBuffers<E: DenseSlot> {
    /// The packed elements, or [`PackedVec::NONE`].
    pub packed: PackedVec<E>,
    pub classic: Option<Box<Classic>>,
}

impl<E: DenseSlot> DenseBuffers<E> {
    /// The buffers an absent sidecar reads as: no packed elements, no classic storage.
    #[inline]
    fn empty<'a>() -> &'a DenseBuffers<E> {
        const {
            assert!(
                std::mem::size_of::<DenseBuffers<E>>()
                    == std::mem::size_of::<DenseBuffers<NoSlot>>()
            )
        };
        // SAFETY: the empty value's fields (a null slot pointer, zero lengths, flags, `None`)
        // do not depend on the slot type, `PackedVec` and `DenseBuffers` are `repr(C)`, and the
        // value is never mutated or dropped.
        unsafe { &*(&EMPTY_DENSE_BUFFERS.0 as *const DenseBuffers<NoSlot>).cast::<DenseBuffers<E>>() }
    }
}

impl<E: DenseSlot> Clone for DenseBuffers<E> {
    /// A copy owns heap buffers only (in-box element slots stay with their box).
    fn clone(&self) -> Self {
        DenseBuffers {
            packed: self.packed.clone(),
            classic: self.classic.clone(),
        }
    }
}

/// The mirror state of a map without classic storage: no elements, so vacuously coherent.
pub const MIRROR_DEFAULT: u8 = MIRROR_OK | MIRROR_ALL_I32 | MIRROR_NO_HOLES;

const EMPTY_BUFFERS: DenseBuffers<NoSlot> = DenseBuffers {
    packed: PackedVec::NONE,
    classic: None,
};

struct EmptyDenseBuffers(DenseBuffers<NoSlot>);
// This one value holds a null packed pointer and no classic storage and is never mutated; no
// non-Sync payload is reachable through it. Live DenseBuffers remain thread-local as before.
unsafe impl Sync for EmptyDenseBuffers {}

static EMPTY_DENSE_BUFFERS: EmptyDenseBuffers = EmptyDenseBuffers(EMPTY_BUFFERS);

/// Tag bit of a [`DenseStorage`] word that owns a separate (boxed) allocation.
pub const DENSE_BOXED: usize = 1;

const _: () = assert!(std::mem::align_of::<DenseBuffers<NoSlot>>() > DENSE_BOXED);

/// The nullable sidecar pointer. Usually an array's buffers live in the tail of its object's
/// own heap box, followed by a few element slots its packed storage starts out in
/// ([`DenseStorage::write_in_box`]), so a small array is one allocation; any other map that
/// gains elements owns a boxed [`DenseBuffers`] instead, marked by the [`DENSE_BOXED`] bit.
/// Like inline entry storage (see `EntryVec`), in-box buffers belong to the box: the map
/// holding them must stay inside that object — nothing moves a map out of a live object, and a
/// clone copies the buffers into a fresh allocation.
#[repr(transparent)]
pub struct DenseStorage<E: DenseSlot>(Option<NonNull<DenseBuffers<E>>>);

impl<E: DenseSlot> std::ops::Deref for DenseStorage<E> {
    type Target = DenseBuffers<E>;
    fn deref(&self) -> &DenseBuffers<E> {
        self.as_deref().unwrap_or(DenseBuffers::empty())
    }
}

impl<E: DenseSlot> Clone for DenseStorage<E> {
    fn clone(&self) -> Self {
        DenseStorage::from_box(self.as_deref().map(|d| Box::new(d.clone())))
    }
}

impl<E: DenseSlot> Default for DenseStorage<E> {
    fn default() -> Self {
        DenseStorage(None)
    }
}

impl<E: DenseSlot> Drop for DenseStorage<E> {
    fn drop(&mut self) {
        self.release();
    }
}

/// The element slots trailing in-box buffers at `slot`.
#[inline(always)]
fn in_box_slots<E: DenseSlot>(slot: *mut DenseBuffers<E>) -> *mut E {
    const { assert!(std::mem::size_of::<DenseBuffers<E>>().is_multiple_of(std::mem::align_of::<E>())) };
    unsafe { slot.add(1).cast::<E>() }
}

impl<E: DenseSlot> DenseStorage<E> {
    #[inline]
    pub fn from_box(b: Option<Box<DenseBuffers<E>>>) -> Self {
        DenseStorage(b.map(|b| unsafe {
            NonNull::new_unchecked(Box::into_raw(b).map_addr(|a| a | DENSE_BOXED))
        }))
    }

    #[inline(always)]
    fn raw(&self) -> Option<*mut DenseBuffers<E>> {
        self.0.map(|p| p.as_ptr().map_addr(|a| a & !DENSE_BOXED))
    }

    /// New in-box buffers at `slot` holding `values` as packed elements: in the `k` element
    /// slots that follow `slot` when they fit, else in one exactly-sized heap buffer. Written
    /// field by field; returns the pointer to install (by value, inside the box write).
    ///
    /// # Safety
    /// `slot` must be the uninitialized sidecar area of the heap box the returned storage is
    /// written into, followed by `k` element slots, valid for as long as that box's object
    /// lives.
    #[inline(always)]
    pub unsafe fn write_in_box(
        slot: *mut DenseBuffers<E>,
        k: usize,
        values: impl ExactSizeIterator<Item = E::Value>,
    ) -> Self {
        let len = values.len();
        let packed = if len <= k {
            let buf = in_box_slots(slot);
            let mut n = 0;
            for v in values.take(k) {
                buf.add(n).write(E::pack(v));
                n += 1;
            }
            PackedVec::inline_raw(buf, n, k)
        } else {
            let mut v = Vec::with_capacity(len);
            v.extend(values.map(E::pack));
            PackedVec::from(v)
        };
        slot.write(DenseBuffers {
            packed,
            classic: None,
        });
        DenseStorage(Some(NonNull::new_unchecked(slot)))
    }

    /// Install in-box buffers at `slot` (as [`write_in_box`](DenseStorage::write_in_box)) and
    /// append `values` to their packed elements. The buffers are adopted first, so the
    /// object's drop releases whatever landed if `values` panics.
    ///
    /// # Safety
    /// As [`write_in_box`](DenseStorage::write_in_box), and `self` must live in that box.
    pub unsafe fn adopt_in_box(
        &mut self,
        slot: *mut DenseBuffers<E>,
        k: usize,
        values: impl ExactSizeIterator<Item = E::Value>,
    ) {
        let len = values.len();
        if len <= k {
            self.install_in_box(slot, PackedVec::inline_raw(in_box_slots(slot), 0, k));
            let packed = &mut (*slot).packed;
            for v in values.take(k) {
                packed.push(E::pack(v));
            }
        } else {
            let mut v = Vec::with_capacity(len);
            v.extend(values.map(E::pack));
            self.install_in_box(slot, PackedVec::from(v));
        }
    }

    /// Install in-box buffers at `slot` holding `packed`.
    ///
    /// # Safety
    /// As [`adopt_in_box`](DenseStorage::adopt_in_box).
    #[inline]
    pub unsafe fn install_in_box(
        &mut self,
        slot: *mut DenseBuffers<E>,
        packed: PackedVec<E>,
    ) {
        self.release();
        slot.write(DenseBuffers {
            packed,
            classic: None,
        });
        self.0 = Some(NonNull::new_unchecked(slot));
    }

    /// Shrink the packed and classic element buffers to their lengths. Returns the bytes given
    /// back.
    pub fn release_slack(&mut self) -> usize {
        let Some(d) = self.as_deref_mut() else {
            return 0;
        };
        let _mem = lumen_common::memcat::enter_if_generic(lumen_common::memcat::CategoryTag::ARRAYS);
        let mut bytes = d.packed.release_slack();
        if let Some(c) = d.classic.as_deref_mut() {
            bytes += (c.elems.capacity() - c.elems.len()) * std::mem::size_of::<u32>()
                + (c.mirror.capacity() - c.mirror.len()) * std::mem::size_of::<f64>();
            c.elems.shrink_to_fit();
            c.mirror.shrink_to_fit();
        }
        bytes
    }

    /// Drop the sidecar (freeing it unless it lives in the object's box).
    #[inline]
    fn release(&mut self) {
        if let Some(p) = self.0.take() {
            let p = p.as_ptr();
            unsafe {
                if p.addr() & DENSE_BOXED != 0 {
                    drop(Box::from_raw(p.map_addr(|a| a & !DENSE_BOXED)));
                } else {
                    std::ptr::drop_in_place(p);
                }
            }
        }
    }

    #[inline]
    pub fn as_deref(&self) -> Option<&DenseBuffers<E>> {
        self.raw().map(|p| unsafe { &*p })
    }
    #[inline]
    pub fn as_deref_mut(&mut self) -> Option<&mut DenseBuffers<E>> {
        self.raw().map(|p| unsafe { &mut *p })
    }

    pub fn is_present(&self) -> bool {
        self.0.is_some()
    }
    #[inline]
    fn buffers_mut(&mut self) -> &mut DenseBuffers<E> {
        if self.0.is_none() {
            *self = DenseStorage::from_box(Some(Box::new(DenseBuffers {
                packed: PackedVec::NONE,
                classic: None,
            })));
        }
        self.as_deref_mut().expect("sidecar installed above")
    }
    #[inline]
    fn classic(&self) -> Option<&Classic> {
        self.as_deref().and_then(|d| d.classic.as_deref())
    }
    #[inline]
    fn classic_opt_mut(&mut self) -> Option<&mut Classic> {
        self.as_deref_mut().and_then(|d| d.classic.as_deref_mut())
    }
    /// The classic storage, allocated (empty, mirror coherent) when absent.
    #[inline]
    pub fn classic_mut(&mut self) -> &mut Classic {
        self.buffers_mut().classic.get_or_insert_with(Box::default)
    }
    #[inline]
    pub fn packed_mut(&mut self) -> Option<&mut PackedVec<E>> {
        let dense = self.as_deref_mut()?;
        (!dense.packed.is_none()).then_some(&mut dense.packed)
    }
    #[inline]
    pub fn packed_vec(&self) -> Option<&PackedVec<E>> {
        let dense = self.as_deref()?;
        (!dense.packed.is_none()).then_some(&dense.packed)
    }
    #[inline]
    pub fn packed_ref(&self) -> Option<&[E]> {
        self.packed_vec().map(|p| &**p)
    }
    pub fn packed_known_plain(&self) -> bool {
        self.packed_vec().is_some_and(PackedVec::known_plain)
    }
    #[inline]
    pub fn packed_is_some(&self) -> bool {
        self.packed_vec().is_some()
    }
    /// Switch to packed storage `packed`, dropping any classic storage.
    pub fn install_packed(&mut self, packed: PackedVec<E>) {
        let dense = self.buffers_mut();
        dense.packed = packed;
        dense.classic = None;
    }
    /// Leave packed mode (an empty array taking the classic route).
    pub fn drop_packed(&mut self) {
        if let Some(d) = self.as_deref_mut() {
            d.packed = PackedVec::NONE;
        }
    }
    #[inline]
    pub fn len(&self) -> usize {
        self.classic().map_or(0, |c| c.elems.len())
    }
    #[inline]
    pub fn get(&self, index: usize) -> Option<&u32> {
        self.classic().and_then(|c| c.elems.get(index))
    }
    #[inline]
    pub fn get_mut(&mut self, index: usize) -> Option<&mut u32> {
        self.classic_opt_mut().and_then(|c| c.elems.get_mut(index))
    }
    pub fn reserve_exact(&mut self, additional: usize) {
        if additional != 0 {
            let _mem = lumen_common::memcat::enter_if_generic(lumen_common::memcat::CategoryTag::ARRAYS);
            self.classic_mut().elems.reserve_exact(additional);
        }
    }
    #[inline]
    pub fn push(&mut self, value: u32) {
        let _mem = lumen_common::memcat::enter_if_generic(lumen_common::memcat::CategoryTag::ARRAYS);
        self.classic_mut().elems.push(value);
    }
    #[inline]
    pub fn pop(&mut self) -> Option<u32> {
        self.classic_opt_mut().and_then(|c| c.elems.pop())
    }
    pub fn clear(&mut self) {
        self.release();
    }
    pub fn clear_elems(&mut self) {
        if let Some(c) = self.classic_opt_mut() {
            c.elems.clear();
            c.mirror.clear();
        }
    }
    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, u32> {
        match self.classic_opt_mut() {
            Some(c) => c.elems.iter_mut(),
            None => [].iter_mut(),
        }
    }

    pub fn mirror_reserve_exact(&mut self, additional: usize) {
        if additional != 0 {
            let _mem = lumen_common::memcat::enter_if_generic(lumen_common::memcat::CategoryTag::ARRAYS);
            self.classic_mut().mirror.reserve_exact(additional);
        }
    }
    pub fn mirror_len(&self) -> usize {
        self.classic().map_or(0, |c| c.mirror.len())
    }
    pub fn mirror_get(&self, index: usize) -> Option<&f64> {
        self.classic().and_then(|c| c.mirror.get(index))
    }
    pub fn mirror_get_mut(&mut self, index: usize) -> Option<&mut f64> {
        self.classic_opt_mut().and_then(|c| c.mirror.get_mut(index))
    }
    pub fn mirror_push(&mut self, value: f64) {
        let _mem = lumen_common::memcat::enter_if_generic(lumen_common::memcat::CategoryTag::ARRAYS);
        self.classic_mut().mirror.push(value);
    }
    pub fn mirror_pop(&mut self) -> Option<f64> {
        self.classic_opt_mut().and_then(|c| c.mirror.pop())
    }
    #[inline]
    pub fn mirror_flags(&self) -> u8 {
        self.classic().map_or(MIRROR_DEFAULT, |c| c.mirror_flags)
    }
    /// Mutable flags; allocates the classic storage when absent (a caller clearing a vacuous
    /// mirror should use [`mirror_off`](DenseStorage::mirror_off) instead).
    #[inline]
    pub fn mirror_flags_mut(&mut self) -> &mut u8 {
        &mut self.classic_mut().mirror_flags
    }
    #[inline]
    pub fn mirror_holes_mut(&mut self) -> &mut u32 {
        &mut self.classic_mut().mirror_holes
    }
    /// Drop the mirror, if there is one to drop.
    pub fn mirror_off(&mut self) {
        if let Some(c) = self.classic_opt_mut() {
            if c.mirror_flags & MIRROR_OK != 0 {
                c.mirror_flags = 0;
                c.mirror.clear();
            }
        }
    }
    /// Reset the mirror to the coherent, hole-free, all-i32 state (after the elements went).
    pub fn mirror_reset(&mut self) {
        if let Some(c) = self.classic_opt_mut() {
            c.mirror_flags = MIRROR_DEFAULT;
            c.mirror_holes = 0;
        }
    }
}

impl<E: DenseSlot> std::ops::Index<usize> for DenseStorage<E> {
    type Output = u32;
    fn index(&self, index: usize) -> &u32 {
        self.get(index).expect("dense index out of bounds")
    }
}

impl<E: DenseSlot> std::ops::IndexMut<usize> for DenseStorage<E> {
    fn index_mut(&mut self, index: usize) -> &mut u32 {
        self.get_mut(index).expect("dense index out of bounds")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table::packed_vec::tests::{Slot, Val};
    use std::rc::Rc;

    #[test]
    fn absent_sidecar_reads_as_empty() {
        let d: DenseStorage<Slot> = DenseStorage::default();
        assert!(!d.is_present());
        assert!(d.packed_ref().is_none() && d.len() == 0 && d.get(0).is_none());
        assert_eq!(d.mirror_flags(), MIRROR_DEFAULT);
        assert!(d.packed.is_none() && d.classic.is_none());
        assert_eq!(std::mem::size_of::<DenseStorage<Slot>>(), std::mem::size_of::<usize>());
    }

    #[test]
    fn packed_mode_holds_holes_and_values() {
        let o = Rc::new(());
        let mut d: DenseStorage<Slot> = DenseStorage::default();
        d.install_packed(PackedVec::from(vec![Slot::Num(1.0), Slot::Hole]));
        d.packed_mut().unwrap().push(Slot::pack(Val::Obj(o.clone())));
        let p = d.packed_ref().unwrap();
        assert_eq!(p.len(), 3);
        assert!(!p[0].is_hole() && p[1].is_hole());
        assert!(!d.packed_known_plain());
        let copy = d.clone();
        assert_eq!(Rc::strong_count(&o), 3);
        drop(copy);
        d.drop_packed();
        assert!(!d.packed_is_some() && d.is_present());
        assert_eq!(Rc::strong_count(&o), 1);
    }

    #[test]
    fn classic_slot_map_and_numeric_mirror() {
        let mut d: DenseStorage<Slot> = DenseStorage::default();
        // Elements 0 and 2 live at entry slots 5 and 6; 1 is a hole.
        for slot in [5, NO_SLOT, 6] {
            d.push(slot);
        }
        assert_eq!(d.mirror_flags(), MIRROR_DEFAULT);
        d.mirror_push(1.0);
        d.mirror_push(f64::from_bits(MIRROR_HOLE));
        d.mirror_push(2.5);
        *d.mirror_holes_mut() += 1;
        *d.mirror_flags_mut() &= !(MIRROR_NO_HOLES | MIRROR_ALL_I32);
        assert_eq!((d.len(), d.mirror_len()), (3, 3));
        assert_eq!(d[1], NO_SLOT);
        assert_eq!(d.mirror_get(1).unwrap().to_bits(), MIRROR_HOLE);
        assert!(f64_exact_i32(1.0) && !f64_exact_i32(2.5) && !f64_exact_i32(-0.0));
        d[1] = 7;
        *d.mirror_get_mut(1).unwrap() = 3.0;
        assert_eq!(d.iter_mut().map(|s| *s).collect::<Vec<_>>(), [5, 7, 6]);
        let copy = d.clone();
        assert_eq!(copy.mirror_get(2), Some(&2.5));
        d.mirror_off();
        assert_eq!((d.mirror_flags(), d.mirror_len()), (0, 0));
        d.clear_elems();
        d.mirror_reset();
        assert_eq!((d.len(), d.mirror_flags()), (0, MIRROR_DEFAULT));
        assert_eq!(d.pop(), None);
        d.clear();
        assert!(!d.is_present());
    }

    #[test]
    fn in_box_buffers_spill_to_the_heap() {
        #[repr(C, align(16))]
        struct BoxTail {
            buffers: std::mem::MaybeUninit<DenseBuffers<Slot>>,
            slots: [std::mem::MaybeUninit<Slot>; 4],
        }
        let mut tail = BoxTail {
            buffers: std::mem::MaybeUninit::uninit(),
            slots: [const { std::mem::MaybeUninit::uninit() }; 4],
        };
        let slot = tail.buffers.as_mut_ptr();
        assert_eq!(in_box_slots(slot).cast::<u8>(), tail.slots.as_mut_ptr().cast::<u8>());
        let mut d = unsafe {
            DenseStorage::write_in_box(slot, 4, [Val::Num(1.0), Val::Hole].into_iter())
        };
        assert!(d.is_present());
        assert_eq!(d.packed_ref().unwrap().len(), 2);
        for k in 0..6 {
            d.packed_mut().unwrap().push(Slot::Num(k as f64));
        }
        assert_eq!(d.packed_ref().unwrap().len(), 8);
        drop(d);
    }
}
