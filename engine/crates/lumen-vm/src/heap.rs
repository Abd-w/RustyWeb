//! The object heap every language allocates its objects in: refcounted boxes ([`GcBox`]) in
//! size-aligned slab chunks ([`Heap`]), counted handles ([`Gc`]), weak handles ([`WeakGc`]),
//! `RefCell`-style borrows whose flag lives in the box header ([`Ref`] / [`RefMut`]), bounded
//! deferred drop, heap counters and the per-thread binding of a heap ([`thread_state!`]).
//!
//! A language supplies one payload type `T` per heap and implements [`GcPayload`] for it: how
//! the collector traces and clears it, which slot classes (inline tails) its boxes come in,
//! and optional fast-teardown and pair-release hooks.
//!
//! The box header is the JIT contract: `u32` strong count at offset 0, `u16` weak count at 4
//! (its top bit is [`WEAK_FLAG`], free for the payload), `u16` borrow state at 6, the payload at
//! 8 (for any payload aligned to at most 8). Strong and weak counts saturate: a count that
//! reaches its maximum never changes again (the object becomes immortal rather than freed under
//! a live handle).

use std::cell::{Cell, RefCell, UnsafeCell};
use std::ptr::NonNull;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicI64, AtomicU64, AtomicUsize};
use std::sync::Arc;

mod slab;

pub use slab::{granule as release_granule, CHUNK_BYTES, MAX_CLASSES, SLOTS_OFF};

/// A strong count at this value never changes again: an object with 2^32 references is
/// immortal rather than wrapping into a premature free.
pub const STRONG_STICKY: u32 = u32::MAX;
/// Weak count bits of the header's weak word; a count at the mask never changes again (the box
/// is never freed rather than freed under a live weak handle).
pub const WEAK_MASK: u16 = 0x7fff;
/// Top bit of the weak word: a flag owned by the payload (see [`GcPayload::last_but_one`]). A
/// live box's weak word is never zero either way, so the slab's free-slot test is unaffected,
/// and the flag is cleared before the strong owners' implicit weak reference is released.
pub const WEAK_FLAG: u16 = 1 << 15;
/// The borrow state of a mutably borrowed box; shared borrows count up from 1.
pub const BORROW_MUT: u16 = 0x8000;
const BORROW_MAX: u16 = BORROW_MUT - 1;

/// Mark bit of a [`GcScratch`]; the low bits count internal references.
const GC_MARK: u32 = 1 << 31;
/// Set on the members of the candidate set of a set collection.
const GC_IN_SET: u32 = 1 << 30;

/// The collector's per-object scratch word: the internal-reference count (low bits) and the
/// mark bit while a collection runs; stale between collections (each one leaves it zero).
///
/// Only the collector reads or writes it. It lives inside the payload, at
/// [`GcPayload::SCRATCH_OFFSET`], so it can use the payload's padding: the header is the
/// 8-byte JIT contract and a field after the payload would cost a whole word per object.
#[repr(transparent)]
pub struct GcScratch(Cell<u32>);

impl GcScratch {
    #[inline(always)]
    pub const fn new() -> GcScratch {
        GcScratch(Cell::new(0))
    }
}

impl Default for GcScratch {
    fn default() -> GcScratch {
        GcScratch::new()
    }
}

/// How the collector sees edges: every reference a payload holds to another box of its heap is
/// reported through one of these (see [`GcPayload::trace`]).
pub trait Visitor<T: GcPayload> {
    /// A reference that keeps `target` alive while its holder is reachable.
    fn strong(&mut self, target: &GcBox<T>);
    /// A counted reference that never keeps `target` alive (a weak-table entry): once `target`
    /// turns out to be garbage, the holder drops it in [`GcPayload::sweep_weak`].
    fn weak(&mut self, target: &GcBox<T>);
    /// A counted reference that keeps `target` alive only while `guard` is reachable too (an
    /// ephemeron: a weak-keyed entry's value, guarded by its key).
    fn guarded(&mut self, target: &GcBox<T>, guard: &GcBox<T>);
    /// Not a reference the holder owns (not counted), but `target` stays reachable while the
    /// holder is (two handles sharing one counted reference report it once as `strong` and
    /// otherwise as `reach`).
    fn reach(&mut self, target: &GcBox<T>);
}

/// A payload type of a [`Heap`].
///
/// # Safety
/// [`GcPayload::SCRATCH_OFFSET`] must be the offset of a [`GcScratch`] field of `Self`, and
/// [`GcPayload::SLOT_SIZES`] / [`GcPayload::SLOT_ALIGN`] must describe slots that hold a
/// `GcBox<Self>` (the heap checks sizes and alignment at compile time).
pub unsafe trait GcPayload: Sized + 'static {
    /// The alignment of a `Gc<Self>` beyond its pointer's: `()`, or [`Align8`] for a language
    /// whose `Value` (`repr(u8)`) must find its handles at the 8-byte payload offset on 32-bit
    /// hosts too (the handle is then 8 bytes, the pointer first).
    type HandleAlign: Copy + 'static;
    /// Byte offset of the payload's [`GcScratch`] field.
    const SCRATCH_OFFSET: usize;
    /// Bytes per slot of each slot class, by class index (at most [`MAX_CLASSES`]). A class
    /// larger than `size_of::<GcBox<Self>>()` gives its boxes an inline tail the payload
    /// manages itself (JS keeps small objects' properties and elements there). Class 0 is
    /// conventionally the bare box.
    const SLOT_SIZES: &'static [usize] = &[std::mem::size_of::<GcBox<Self>>()];
    /// Alignment every slot start satisfies (at least `GcBox<Self>`'s; more for a tail that
    /// needs it).
    const SLOT_ALIGN: usize = std::mem::align_of::<GcBox<Self>>();
    /// Whether [`GcPayload::last_but_one`] is implemented (`Gc`'s drop tests [`WEAK_FLAG`] only
    /// then).
    const LAST_BUT_ONE: bool = false;

    /// Report the edges at positions `from..from + limit` (positions are the payload's own,
    /// e.g. property slots) and return where to resume, or `None` once every edge has been
    /// reported. Edges outside positioned storage (a prototype, call behavior) are reported
    /// with `from == 0`. The collector marks a huge object in bounded steps this way and counts
    /// with `from = 0, limit = usize::MAX`.
    fn trace<V: Visitor<Self>>(&self, from: usize, limit: usize, v: &mut V) -> Option<usize>;

    /// Drop every reference the payload holds: it is garbage, and this breaks its cycles.
    fn clear(&mut self);

    /// Drop the weak and guarded edges reported by [`GcPayload::trace`] whose target (or guard)
    /// `is_garbage`. Runs on reachable objects only, after marking, while the garbage is held.
    fn sweep_weak(&mut self, is_garbage: impl FnMut(&GcBox<Self>) -> bool) {
        let _ = is_garbage;
    }

    /// How the collector clears a garbage box: [`GcPayload::clear`] under a mutable borrow. A
    /// [`SharedPayload`] overrides this to clear through interior mutability instead.
    #[inline]
    fn clear_box(this: &GcBox<Self>) {
        this.borrow_mut().clear();
    }

    /// How the collector sweeps a reachable weak holder: [`GcPayload::sweep_weak`] under a
    /// mutable borrow (overridden like [`GcPayload::clear_box`]).
    #[inline]
    fn sweep_weak_box(this: &GcBox<Self>, is_garbage: impl FnMut(&GcBox<Self>) -> bool) {
        this.borrow_mut().sweep_weak(is_garbage);
    }

    /// Fast teardown of a dying payload in its box. Returns `false`, touching nothing, to fall
    /// back to the ordinary drop.
    ///
    /// # Safety
    /// `this` is a dying payload (strong count zero), dropped exactly once.
    #[inline(always)]
    unsafe fn drop_in_box(this: *mut Self) -> bool {
        let _ = this;
        false
    }

    /// Called (when [`GcPayload::LAST_BUT_ONE`]) as a box carrying [`WEAK_FLAG`] drops to one
    /// strong reference: JS frees a function / `.prototype` pair whose last references are
    /// each other's back-pointers this way.
    ///
    /// # Safety
    /// `this` is a live box; no count has moved since the drop that called this.
    unsafe fn last_but_one(this: *mut GcBox<Self>) {
        let _ = this;
    }
}

/// A payload that is only ever accessed through shared references: every mutation goes through
/// interior mutability (`Cell` / `RefCell` fields), so its boxes hand out a plain `&T`
/// ([`GcBox::get`], no borrow-flag traffic) the way an `Rc<T>` does.
///
/// # Safety
/// Nothing may take a mutable borrow of a box of this type while a reference from
/// [`GcBox::get`] can be alive: no [`GcBox::borrow_mut`] / [`GcBox::try_borrow_mut`] and no
/// writes through [`GcBox::as_ptr`]. The type overrides [`GcPayload::clear_box`] and
/// [`GcPayload::sweep_weak_box`] so the collector does not borrow mutably either.
/// [`Gc::get_mut`] stays allowed: it needs the only handle, borrowed mutably, so no reference
/// derived from a handle can be alive; the caller must not hold it across a collection.
pub unsafe trait SharedPayload: GcPayload {}

/// The object box: an 8-byte header — `u32` strong count, `u16` weak count (with
/// [`WEAK_FLAG`]) and `u16` borrow state — followed by the payload. It doubles as the payload's
/// cell: [`GcBox::borrow`] / [`GcBox::borrow_mut`] work like `RefCell`'s, with the borrow flag
/// living in the header instead of a word of its own.
#[repr(C)]
pub struct GcBox<T> {
    strong: Cell<u32>,
    weak: Cell<u16>,
    borrow: Cell<u16>,
    value: UnsafeCell<T>,
}

/// The box under the name engines use for it as a cell.
pub type ObjCell<T> = GcBox<T>;

impl<T> GcBox<T> {
    /// Byte offset from a handle word (the box address) to the payload.
    pub const VALUE_OFFSET: usize = std::mem::offset_of!(GcBox<T>, value);
    /// Byte offset of the strong count (a `u32`; the JIT's inline retain / release).
    pub const STRONG_OFFSET: usize = std::mem::offset_of!(GcBox<T>, strong);
    /// Byte offset of the weak word (a `u16` with [`WEAK_FLAG`]).
    pub const WEAK_OFFSET: usize = std::mem::offset_of!(GcBox<T>, weak);
    /// Byte offset of the borrow state (a `u16`: 0 free, [`BORROW_MUT`] mutably borrowed, else
    /// the number of shared borrows).
    pub const BORROW_OFFSET: usize = std::mem::offset_of!(GcBox<T>, borrow);

    /// A box holding one strong reference (and the strong owners' implicit weak one), to be
    /// written into a slot from [`Heap::alloc`].
    #[inline(always)]
    pub fn new(value: T) -> GcBox<T> {
        GcBox {
            strong: Cell::new(1),
            weak: Cell::new(1),
            borrow: Cell::new(0),
            value: UnsafeCell::new(value),
        }
    }
    #[inline]
    pub fn try_borrow(&self) -> Result<Ref<'_, T>, BorrowError> {
        let b = self.borrow.get();
        if b >= BORROW_MAX {
            return Err(BorrowError);
        }
        self.borrow.set(b + 1);
        Ok(Ref(self))
    }
    #[inline]
    #[track_caller]
    pub fn borrow(&self) -> Ref<'_, T> {
        match self.try_borrow() {
            Ok(r) => r,
            Err(_) => borrow_panic(),
        }
    }
    #[inline]
    pub fn try_borrow_mut(&self) -> Result<RefMut<'_, T>, BorrowMutError> {
        if self.borrow.get() != 0 {
            return Err(BorrowMutError);
        }
        self.borrow.set(BORROW_MUT);
        Ok(RefMut(self))
    }
    #[inline]
    #[track_caller]
    pub fn borrow_mut(&self) -> RefMut<'_, T> {
        match self.try_borrow_mut() {
            Ok(r) => r,
            Err(_) => borrow_mut_panic(),
        }
    }
    /// # Safety
    /// The returned reference must not outlive a mutable borrow of the payload.
    #[inline]
    pub unsafe fn try_borrow_unguarded(&self) -> Result<&T, BorrowError> {
        if self.borrow.get() >= BORROW_MUT {
            return Err(BorrowError);
        }
        Ok(&*self.value.get())
    }
    /// The payload, unchecked (the caller upholds the borrow rules).
    #[inline]
    pub fn as_ptr(&self) -> *mut T {
        self.value.get()
    }
    /// The payload of an exclusively borrowed box.
    #[inline(always)]
    pub fn get_mut(&mut self) -> &mut T {
        self.value.get_mut()
    }
    /// The strong count.
    #[inline(always)]
    pub fn strong(&self) -> u32 {
        self.strong.get()
    }
    /// Whether the payload's [`WEAK_FLAG`] is set.
    #[inline(always)]
    pub fn flagged(&self) -> bool {
        self.weak.get() & WEAK_FLAG != 0
    }
    #[inline]
    pub fn set_flag(&self) {
        self.weak.set(self.weak.get() | WEAK_FLAG);
    }
    #[inline]
    pub fn clear_flag(&self) {
        self.weak.set(self.weak.get() & !WEAK_FLAG);
    }
}

impl<T: SharedPayload> GcBox<T> {
    /// The payload, shared (see [`SharedPayload`] for why no borrow flag is needed).
    #[inline(always)]
    pub fn get(&self) -> &T {
        debug_assert!(self.borrow.get() != BORROW_MUT);
        // SAFETY: a `SharedPayload` box is never mutably borrowed while this can be alive.
        unsafe { &*self.value.get() }
    }
}

impl<T: GcPayload> GcBox<T> {
    #[inline(always)]
    fn gc_scratch(&self) -> &Cell<u32> {
        const {
            assert!(T::SCRATCH_OFFSET % std::mem::align_of::<GcScratch>() == 0);
            assert!(
                T::SCRATCH_OFFSET + std::mem::size_of::<GcScratch>() <= std::mem::size_of::<T>()
            );
        };
        // SAFETY: only the scratch cell is referenced, never the rest of the payload, so this
        // is valid whatever borrow state the payload is in.
        unsafe {
            &*self
                .value
                .get()
                .cast::<u8>()
                .add(T::SCRATCH_OFFSET)
                .cast::<Cell<u32>>()
        }
    }
    /// Whether the running collection marked this box reachable.
    #[inline]
    pub fn gc_marked(&self) -> bool {
        self.gc_scratch().get() & GC_MARK != 0
    }
    #[inline]
    pub(crate) fn gc_set_mark(&self) {
        let c = self.gc_scratch();
        c.set(c.get() | GC_MARK);
    }
    /// References from other heap nodes counted by the running collection.
    #[inline]
    pub fn gc_refs(&self) -> u32 {
        self.gc_scratch().get() & !(GC_MARK | GC_IN_SET)
    }
    /// Whether the running collection is over an explicit set
    /// ([`collect_set`](crate::collect::collect_set)) that holds this box.
    #[inline]
    pub fn gc_in_set(&self) -> bool {
        self.gc_scratch().get() & GC_IN_SET != 0
    }
    #[inline]
    pub(crate) fn gc_enter_set(&self) {
        self.gc_scratch().set(GC_IN_SET);
    }
    #[inline]
    pub(crate) fn gc_add_ref(&self) {
        let c = self.gc_scratch();
        c.set(c.get() + 1);
    }
    #[inline]
    pub(crate) fn gc_reset(&self) {
        self.gc_scratch().set(0);
    }
}

#[cold]
#[inline(never)]
#[track_caller]
fn borrow_panic() -> ! {
    panic!("object already mutably borrowed")
}
#[cold]
#[inline(never)]
#[track_caller]
fn borrow_mut_panic() -> ! {
    panic!("object already borrowed")
}

/// Returned by [`GcBox::try_borrow`] when the payload is mutably borrowed.
#[derive(Debug)]
pub struct BorrowError;
/// Returned by [`GcBox::try_borrow_mut`] when the payload is borrowed.
#[derive(Debug)]
pub struct BorrowMutError;

/// A shared borrow of a payload, released on drop.
pub struct Ref<'a, T>(&'a GcBox<T>);
/// A mutable borrow of a payload, released on drop.
pub struct RefMut<'a, T>(&'a GcBox<T>);

impl<T> std::ops::Deref for Ref<'_, T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        unsafe { &*self.0.value.get() }
    }
}
impl<T> Drop for Ref<'_, T> {
    #[inline(always)]
    fn drop(&mut self) {
        self.0.borrow.set(self.0.borrow.get() - 1);
    }
}
impl<T> std::ops::Deref for RefMut<'_, T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        unsafe { &*self.0.value.get() }
    }
}
impl<T> std::ops::DerefMut for RefMut<'_, T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        unsafe { &mut *self.0.value.get() }
    }
}
impl<T> Drop for RefMut<'_, T> {
    #[inline(always)]
    fn drop(&mut self) {
        self.0.borrow.set(0);
    }
}

/// A counted handle to a heap object (one pointer). Semantics match `Rc`: the strong owners
/// collectively hold one implicit weak count, the payload drops when `strong` reaches zero and
/// the slot is freed when `weak` does.
#[cfg_attr(target_pointer_width = "64", repr(transparent))]
#[cfg_attr(not(target_pointer_width = "64"), repr(C))]
pub struct Gc<T: GcPayload>(
    NonNull<GcBox<T>>,
    #[cfg(not(target_pointer_width = "64"))] [T::HandleAlign; 0],
);

/// See [`GcPayload::HandleAlign`].
#[derive(Clone, Copy)]
#[repr(align(8))]
pub struct Align8;

impl<T: GcPayload> Gc<T> {
    #[inline(always)]
    const fn of(p: NonNull<GcBox<T>>) -> Gc<T> {
        #[cfg(target_pointer_width = "64")]
        return Gc(p);
        #[cfg(not(target_pointer_width = "64"))]
        Gc(p, [])
    }
    #[inline(always)]
    fn inner(&self) -> &GcBox<T> {
        unsafe { self.0.as_ref() }
    }
    #[inline]
    pub fn ptr_eq(a: &Gc<T>, b: &Gc<T>) -> bool {
        a.0 == b.0
    }
    /// The address of the box — stable for the object's lifetime, usable as an identity.
    #[inline]
    pub fn as_ptr(this: &Gc<T>) -> *const GcBox<T> {
        this.0.as_ptr()
    }
    /// The handle word (the box address; the JIT's layout offsets are relative to it).
    #[inline]
    pub fn word(this: &Gc<T>) -> usize {
        this.0.as_ptr() as usize
    }
    #[inline]
    pub fn downgrade(this: &Gc<T>) -> WeakGc<T> {
        weak_bump(this.inner());
        WeakGc(this.0)
    }
    #[inline]
    pub fn strong_count(this: &Gc<T>) -> usize {
        this.inner().strong.get() as usize
    }
    /// Whether this is the only handle, strong or weak: nothing else can observe the object.
    #[inline]
    pub fn is_unique(this: &Gc<T>) -> bool {
        this.inner().strong.get() == 1 && this.inner().weak.get() == 1
    }
    /// Consume the handle into a raw box pointer (see [`Gc::from_raw`]).
    #[inline]
    pub fn into_raw(this: Gc<T>) -> *const GcBox<T> {
        let p = Gc::as_ptr(&this);
        std::mem::forget(this);
        p
    }
    /// # Safety
    /// `ptr` must come from [`Gc::into_raw`] (or [`Gc::as_ptr`] with a matching strong count),
    /// or be a freshly written box from [`Heap::alloc`] (whose one strong count it takes).
    #[inline]
    pub unsafe fn from_raw(ptr: *const GcBox<T>) -> Gc<T> {
        Gc::of(NonNull::new_unchecked(ptr as *mut GcBox<T>))
    }
    /// # Safety
    /// `ptr` must point at a live box obtained from [`Gc::as_ptr`] / [`Gc::into_raw`].
    #[inline]
    pub unsafe fn increment_strong_count(ptr: *const GcBox<T>) {
        strong_bump(&*ptr);
    }
    /// # Safety
    /// As [`Gc::increment_strong_count`], and the count being released must be owned.
    #[inline]
    pub unsafe fn decrement_strong_count(ptr: *const GcBox<T>) {
        drop(Gc::from_raw(ptr));
    }
    #[inline]
    pub fn get_mut(this: &mut Gc<T>) -> Option<&mut GcBox<T>> {
        let b = this.inner();
        if b.strong.get() == 1 && b.weak.get() == 1 {
            Some(unsafe { &mut *this.0.as_ptr() })
        } else {
            None
        }
    }
}

impl<T: GcPayload> Clone for Gc<T> {
    #[inline(always)]
    fn clone(&self) -> Gc<T> {
        strong_bump(self.inner());
        Gc::of(self.0)
    }
}

impl<T: GcPayload> Drop for Gc<T> {
    #[inline]
    fn drop(&mut self) {
        let b = self.inner();
        let s = b.strong.get();
        // One compare for both rare counts: the last reference (1) and a sticky count.
        if s.wrapping_sub(2) >= STRONG_STICKY - 2 {
            unsafe { drop_last(self.0) };
            return;
        }
        b.strong.set(s - 1);
        if T::LAST_BUT_ONE && s == 2 && b.weak.get() & WEAK_FLAG != 0 {
            unsafe { T::last_but_one(self.0.as_ptr()) };
        }
    }
}

/// The release of a handle whose count is 1 (the object dies) or sticky (nothing happens).
#[cold]
#[inline(never)]
unsafe fn drop_last<T: GcPayload>(p: NonNull<GcBox<T>>) {
    let b = p.as_ref();
    if b.strong.get() != STRONG_STICKY {
        b.strong.set(0);
        drop_slow(p);
    }
}

impl<T: GcPayload> std::ops::Deref for Gc<T> {
    type Target = GcBox<T>;
    #[inline]
    fn deref(&self) -> &GcBox<T> {
        self.inner()
    }
}

/// Nesting of [`drop_slow`] beyond which a dying object's teardown is queued rather than run in
/// place, so freeing a deeply nested structure (`a = [a]` a million times) takes bounded native
/// stack.
const DROP_NEST: u32 = 64;

/// A queued teardown: the box and its payload type's [`drop_box`].
type PendingDrop = (NonNull<u8>, unsafe fn(NonNull<u8>));

thread_local! {
    static DROP_DEPTH: Cell<u32> = const { Cell::new(0) };
    /// Whether `DROP_PENDING` may be non-empty, so the outermost drop skips the queue (a
    /// thread-local with a destructor) in the common case.
    static DROP_QUEUED: Cell<bool> = const { Cell::new(false) };
    static DROP_PENDING: RefCell<Vec<PendingDrop>> = const { RefCell::new(Vec::new()) };
}

#[inline(always)]
unsafe fn drop_slow<T: GcPayload>(p: NonNull<GcBox<T>>) {
    let depth = DROP_DEPTH.get();
    // During thread teardown the queue may be gone: fall back to dropping in place.
    if depth >= DROP_NEST
        && DROP_PENDING
            .try_with(|q| q.borrow_mut().push((p.cast(), drop_box_erased::<T>)))
            .is_ok()
    {
        DROP_QUEUED.set(true);
        return;
    }
    DROP_DEPTH.set(depth + 1);
    drop_box(p);
    if depth == 0 && DROP_QUEUED.get() {
        while let Some((q, f)) = DROP_PENDING
            .try_with(|q| q.borrow_mut().pop())
            .ok()
            .flatten()
        {
            f(q);
        }
        DROP_QUEUED.set(false);
    }
    DROP_DEPTH.set(depth);
}

unsafe fn drop_box_erased<T: GcPayload>(p: NonNull<u8>) {
    drop_box::<T>(p.cast());
}

unsafe fn drop_box<T: GcPayload>(p: NonNull<GcBox<T>>) {
    // The live count sits behind the chunk header, so a drop needs no thread-local lookup.
    slab::note_dead(p.as_ptr());
    let value = (*p.as_ptr()).value.get();
    if !T::drop_in_box(value) {
        std::ptr::drop_in_place(value);
    }
    // Release the strong owners' implicit weak reference. The payload flag lives in the weak
    // word; clearing it here lets the count reach zero (the slot's free mark).
    let b = &*p.as_ptr();
    let w = b.weak.get() & WEAK_MASK;
    if w == WEAK_MASK {
        b.weak.set(WEAK_MASK);
    } else if w == 1 {
        slab::free(p.as_ptr());
    } else {
        b.weak.set(w - 1);
    }
}

#[inline(always)]
fn strong_bump<T>(b: &GcBox<T>) {
    let s = b.strong.get();
    b.strong.set(s + (s != STRONG_STICKY) as u32);
}

#[inline(always)]
fn weak_bump<T>(b: &GcBox<T>) {
    let w = b.weak.get();
    if w & WEAK_MASK != WEAK_MASK {
        b.weak.set(w + 1);
    }
}

/// A non-owning [`Gc`]: upgrades while the object is alive. `WeakGc::new()` holds a dangling
/// sentinel (never dereferenced), as `std::rc::Weak::new` does.
#[repr(transparent)]
pub struct WeakGc<T: GcPayload>(NonNull<GcBox<T>>);

const WEAK_DANGLING: usize = usize::MAX;

impl<T: GcPayload> WeakGc<T> {
    #[inline]
    pub fn new() -> WeakGc<T> {
        WeakGc(unsafe { NonNull::new_unchecked(WEAK_DANGLING as *mut GcBox<T>) })
    }
    #[inline]
    fn inner(&self) -> Option<&GcBox<T>> {
        if self.0.as_ptr() as usize == WEAK_DANGLING {
            None
        } else {
            Some(unsafe { self.0.as_ref() })
        }
    }
    #[inline]
    pub fn upgrade(&self) -> Option<Gc<T>> {
        let b = self.inner()?;
        if b.strong.get() == 0 {
            return None;
        }
        strong_bump(b);
        Some(Gc::of(self.0))
    }
    #[inline]
    pub fn as_ptr(&self) -> *const GcBox<T> {
        self.0.as_ptr()
    }
    #[inline]
    pub fn ptr_eq(&self, other: &WeakGc<T>) -> bool {
        self.0 == other.0
    }
    #[inline]
    pub fn strong_count(&self) -> usize {
        self.inner().map_or(0, |b| b.strong.get() as usize)
    }
}

impl<T: GcPayload> Clone for WeakGc<T> {
    #[inline]
    fn clone(&self) -> WeakGc<T> {
        if let Some(b) = self.inner() {
            weak_bump(b);
        }
        WeakGc(self.0)
    }
}

impl<T: GcPayload> Drop for WeakGc<T> {
    #[inline]
    fn drop(&mut self) {
        let Some(b) = self.inner() else { return };
        let w = b.weak.get();
        if w & WEAK_MASK == WEAK_MASK {
            return;
        }
        b.weak.set(w - 1);
        if w == 1 {
            unsafe { slab::free(self.0.as_ptr()) };
        }
    }
}

impl<T: GcPayload> Default for WeakGc<T> {
    fn default() -> WeakGc<T> {
        WeakGc::new()
    }
}

/// The live-object count of one heap. Only the thread currently running on the heap writes it,
/// so a relaxed load and store (no read-modify-write) keep the allocation path as cheap as a
/// plain cell while another thread may read it.
pub struct LiveCount(AtomicI64);

impl LiveCount {
    pub const fn new(value: i64) -> Self {
        Self(AtomicI64::new(value))
    }
    #[inline(always)]
    pub fn get(&self) -> i64 {
        self.0.load(Relaxed)
    }
    #[inline(always)]
    pub fn set(&self, value: i64) {
        self.0.store(value, Relaxed)
    }
    pub fn replace(&self, value: i64) -> i64 {
        self.0.swap(value, Relaxed)
    }
}

impl Default for LiveCount {
    fn default() -> Self {
        Self::new(0)
    }
}

/// O(1) counters of one heap, written by the thread running on it and readable from any thread
/// through [`HeapStats`]. Kept apart from the heap so a handle outliving it pins these few
/// words, not the slab.
#[derive(Default)]
pub struct RealmCounters {
    live: LiveCount,
    /// Slab chunks mapped for this heap (each [`CHUNK_BYTES`] of address space).
    chunks: AtomicUsize,
    /// Wall time coroutine bodies ran on pooled workers while the heap's own thread waited.
    coroutine_nanos: AtomicU64,
}

impl RealmCounters {
    #[inline(always)]
    pub fn live(&self) -> &LiveCount {
        &self.live
    }
    #[inline]
    pub fn chunk_added(&self) {
        self.chunks.fetch_add(1, Relaxed);
    }
    pub fn note_chunks(&self, chunks: usize) {
        self.chunks.store(chunks, Relaxed);
    }
    pub fn add_coroutine_nanos(&self, nanos: u64) {
        self.coroutine_nanos.fetch_add(nanos, Relaxed);
    }
}

/// A cheap, thread-safe view of one heap's counters: every read is a relaxed atomic load.
#[derive(Clone)]
pub struct HeapStats(Arc<RealmCounters>);

impl HeapStats {
    pub fn new(counters: Arc<RealmCounters>) -> HeapStats {
        HeapStats(counters)
    }
    /// Live objects right now (may lag one allocation behind on another thread).
    pub fn live_objects(&self) -> i64 {
        self.0.live.get()
    }
    /// Bytes of address space the object slab holds (whole chunks, used or spare).
    pub fn slab_bytes(&self) -> u64 {
        (self.0.chunks.load(Relaxed) as u64).saturating_mul(CHUNK_BYTES as u64)
    }
    /// Total time coroutine bodies ran on pooled worker threads for this heap, measured as wall
    /// time between handoffs.
    pub fn coroutine_time(&self) -> std::time::Duration {
        std::time::Duration::from_nanos(self.0.coroutine_nanos.load(Relaxed))
    }
}

/// Empty slab chunks a heap keeps between full trims (16 MiB).
pub const SPARE_CHUNKS: usize = 64;

/// One heap: the slab its boxes live in and its counters.
///
/// Exclusivity: a heap is touched by one thread at a time (its owner, or a worker during a
/// strict handoff such as JS's coroutine ping-pong), so its bookkeeping is plain cells; the
/// owning state type asserts `Send` / `Sync` for that protocol.
pub struct Heap<T: GcPayload> {
    slab: slab::ObjHeap<T>,
    counters: Arc<RealmCounters>,
    /// The last [`Heap::trim_after_collection`] that kept a single spare chunk.
    last_full_trim: Cell<Option<web_time::Instant>>,
}

impl<T: GcPayload> Heap<T> {
    /// # Safety
    /// The heap must not move once it has allocated (chunks point back at it): keep it in an
    /// `Arc`, a `Box` or a static before the first [`Heap::alloc`].
    pub unsafe fn new() -> Heap<T> {
        Heap {
            slab: slab::ObjHeap::new(),
            counters: Arc::new(RealmCounters::default()),
            last_full_trim: Cell::new(None),
        }
    }

    /// An uninitialized slot of slot class `class`. The caller writes a complete box
    /// ([`GcBox::new`]) before anything can observe it (its nonzero weak count is what marks
    /// the slot in use) and takes its strong count with [`Gc::from_raw`].
    #[inline(always)]
    pub fn alloc(&self, class: usize) -> *mut GcBox<T> {
        self.slab.alloc(&self.counters, class)
    }

    /// A new object in a bare box (slot class 0).
    #[inline]
    pub fn alloc_box(&self, value: T) -> Gc<T> {
        let p = self.alloc(0);
        unsafe {
            p.write(GcBox::new(value));
            Gc::from_raw(p)
        }
    }

    pub fn counters(&self) -> &Arc<RealmCounters> {
        &self.counters
    }

    pub fn stats(&self) -> HeapStats {
        HeapStats(self.counters.clone())
    }

    #[inline]
    pub fn live_objects(&self) -> i64 {
        self.counters.live.get()
    }

    /// Visit every box whose payload is alive (strong count above zero). `f` must not allocate
    /// or free heap objects (it may take counted handles).
    #[inline]
    pub fn for_each_live(&self, f: impl FnMut(*mut GcBox<T>)) {
        self.slab.for_each_live(f)
    }

    /// [`Heap::for_each_live`] with a borrowed handle. `f` must not release a handle it did not
    /// take.
    #[inline]
    pub fn for_each_live_gc(&self, mut f: impl FnMut(&Gc<T>)) {
        self.slab.for_each_live(|b| {
            // SAFETY: a borrowed view of a live box; never dropped.
            f(&std::mem::ManuallyDrop::new(unsafe { Gc::from_raw(b) }))
        })
    }

    /// Strong handles to every live object. Taking a handle only increments counts, so no
    /// object can disappear mid-walk.
    pub fn snapshot(&self) -> Vec<Gc<T>> {
        let mut live = Vec::with_capacity(self.live_objects().max(0) as usize);
        self.slab.for_each_live(|b| unsafe {
            strong_bump(&*b);
            live.push(Gc::from_raw(b));
        });
        live
    }

    /// Return empty chunks to the system, keeping `keep` (at least one) spare per class, and
    /// rebuild the free lists fullest chunk first.
    pub fn trim(&self, keep: usize) {
        self.slab.trim(keep);
        self.counters.note_chunks(self.slab.chunk_count());
    }

    /// The trim after a collection: a collection interval's worth of empty chunks (up to
    /// [`SPARE_CHUNKS`]) is kept for the next interval, since mapping and first-touch faulting
    /// fresh chunks every collection costs more than the sweep of a churning program;
    /// everything but one spare goes back at most once a second.
    pub fn trim_after_collection(&self) {
        let now = web_time::Instant::now();
        let full = match self.last_full_trim.get() {
            Some(t) if now.duration_since(t) < std::time::Duration::from_secs(1) => false,
            _ => {
                self.last_full_trim.set(Some(now));
                true
            }
        };
        self.trim(if full { 1 } else { SPARE_CHUNKS });
    }

    /// Return every empty chunk, and the whole pages inside runs of free slots of the others, to
    /// the system. For a quiescent host after a collection. Returns the bytes handed back.
    pub fn release_unused(&self) -> usize {
        let bytes = self.slab.release_unused();
        self.counters.note_chunks(self.slab.chunk_count());
        bytes
    }

    /// Return empty chunks once objects dying by reference count have left more than `spare` of
    /// them empty for a while (see the slab's purge delay). Cheap enough for safe points.
    /// Returns whether chunks were freed.
    #[inline]
    pub fn trim_if_emptied(&self, spare: usize) -> bool {
        let trimmed = self.slab.trim_if_emptied(spare);
        if trimmed {
            self.counters.note_chunks(self.slab.chunk_count());
        }
        trimmed
    }

    /// Per slot class: `(chunks, slots in use, slots ever handed out, slot size)`.
    pub fn census(&self) -> [(usize, usize, usize, usize); MAX_CLASSES] {
        self.slab.census()
    }

    pub fn chunk_count(&self) -> usize {
        self.slab.chunk_count()
    }

    /// Bytes of slot memory currently handed back by page-level release.
    pub fn released_bytes(&self) -> usize {
        self.slab.released_bytes()
    }

    /// Make a pending purge of empty chunks due now (tests).
    pub fn expire_purge_delay(&self) {
        self.slab.expire_purge_delay()
    }

    /// Move every chunk (and the live count) of an exclusively owned heap into this one,
    /// preserving box addresses. No allocator or collector may run on either heap meanwhile;
    /// payload-level fixups (JS remaps shapes) are the caller's.
    pub fn absorb(&self, other: &Heap<T>) {
        let live = self.counters.live();
        self.slab.absorb(&other.slab, live);
        live.set(live.get() + other.counters.live().replace(0));
        self.counters.note_chunks(self.slab.chunk_count());
        other.counters.note_chunks(0);
    }
}

/// Declares the per-thread binding of a heap state type (a struct owning a [`Heap`] plus
/// whatever per-heap state the language keeps), as a unit struct with associated functions:
///
/// - `with(f)`: run `f` on the current state (created by the initializer on first use). One
///   plain TLS load on the fast path. `try_with(f)`: the same without creating a state (for
///   destructors, which may run after teardown or while the state is moved away).
/// - `take()` / `put(state)`: move the state off this thread and back (Python moves its heap
///   with the GIL).
/// - `swap(state)`: make `state` current and return the previous one (JS coroutine workers enter
///   their driver's heap).
/// - `handle()`: a counted handle to the current state; `alive()`: false during thread-local
///   teardown.
///
/// ```ignore
/// lumen_vm::thread_state! {
///     pub(crate) struct HeapTls: MyState = MyState::new_arc();
/// }
/// ```
#[macro_export]
macro_rules! thread_state {
    ($(#[$meta:meta])* $vis:vis struct $name:ident: $state:ty = $init:expr;) => {
        $(#[$meta])*
        $vis struct $name;

        const _: () = {
            use ::std::cell::{Cell, RefCell};
            use ::std::sync::Arc;

            /// Owner of the current state; clears `CUR` when the thread's locals are torn down,
            /// so a late drop sees "no state" instead of a freed one.
            struct Owner(RefCell<Option<Arc<$state>>>);

            impl Drop for Owner {
                fn drop(&mut self) {
                    let _ = CUR.try_with(|c| c.set(::std::ptr::null()));
                }
            }

            ::std::thread_local! {
                static OWNER: Owner = const { Owner(RefCell::new(None)) };
                /// `Arc::as_ptr` of `OWNER`'s state, or null before first use / after teardown.
                /// Const-initialized and destructor-free: reading it is a plain TLS load.
                static CUR: Cell<*const $state> = const { Cell::new(::std::ptr::null()) };
            }

            #[cold]
            #[inline(never)]
            fn init() -> *const $state {
                OWNER.with(|o| {
                    let mut s = o.0.borrow_mut();
                    let p = Arc::as_ptr(s.get_or_insert_with(|| $init));
                    CUR.with(|c| c.set(p));
                    p
                })
            }

            #[allow(dead_code)]
            impl $name {
                #[inline(always)]
                $vis fn with<R>(f: impl FnOnce(&$state) -> R) -> R {
                    let mut p = CUR.with(|c| c.get());
                    if p.is_null() {
                        p = init();
                    }
                    // SAFETY: `CUR` always mirrors the `Arc` held by this thread's `OWNER`
                    // (updated by `put` / `swap` / `take`, cleared by the owner's destructor),
                    // which keeps the state alive.
                    f(unsafe { &*p })
                }

                /// `f` on the current state, or `None` (creating nothing) when this thread has
                /// none: never bound, moved away by `take`, or torn down.
                #[inline(always)]
                $vis fn try_with<R>(f: impl FnOnce(&$state) -> R) -> Option<R> {
                    let p = CUR.with(|c| c.get());
                    // SAFETY: as in `with`.
                    (!p.is_null()).then(|| f(unsafe { &*p }))
                }

                $vis fn alive() -> bool {
                    CUR.try_with(|_| ()).is_ok() && OWNER.try_with(|_| ()).is_ok()
                }

                $vis fn handle() -> Arc<$state> {
                    init();
                    OWNER.with(|o| o.0.borrow().clone().expect("thread heap state"))
                }

                $vis fn swap(state: Arc<$state>) -> Arc<$state> {
                    let prev = Self::put(state);
                    prev.unwrap_or_else(|| $init)
                }

                $vis fn put(state: Arc<$state>) -> Option<Arc<$state>> {
                    OWNER.with(|o| {
                        let p = Arc::as_ptr(&state);
                        let prev = o.0.borrow_mut().replace(state);
                        CUR.with(|c| c.set(p));
                        prev
                    })
                }

                $vis fn take() -> Option<Arc<$state>> {
                    OWNER.with(|o| {
                        CUR.with(|c| c.set(::std::ptr::null()));
                        o.0.borrow_mut().take()
                    })
                }
            }
        };
    };
}

#[cfg(test)]
pub(crate) mod tests;
