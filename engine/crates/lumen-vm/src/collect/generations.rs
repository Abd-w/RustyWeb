//! A generational layer over [`collect_set`]: CPython's scheme, for languages that need its
//! observable behaviour (Python's `gc` module) or its cost profile (young collections that
//! never walk the old heap).
//!
//! Objects that can take part in a cycle are *tracked*: kept in one of [`GENERATIONS`] lists,
//! plus a permanent one ([`PERMANENT`], `gc.freeze`). A collection of generation `g` collects
//! the members of generations `0..=g` as one set, moves the survivors one generation up, and
//! follows the allocation-count schedule of [`lumen_common::cycle::Generations`]. Untracked
//! objects (strings, numbers) still die by reference count; they just never enter a set.
//!
//! The lists hold raw box pointers. A payload knows its slot ([`GenSlot`]: list index and
//! generation) so leaving a list is a `swap_remove`, and it must leave before its box dies
//! (see [`Generational`]). No list operation drops an object or runs host code.

use super::{collect_set, CollectHost, Stats};
use crate::heap::{Gc, GcBox, GcPayload, Heap, SPARE_CHUNKS};
use lumen_common::cycle::Generations as Schedule;
pub use lumen_common::cycle::{GenStats, GENERATIONS};
use std::cell::{Cell, RefCell};

/// The list of objects ignored by every collection (`gc.freeze`).
pub const PERMANENT: usize = GENERATIONS;
const UNTRACKED: u8 = u8::MAX;

/// A payload's place in the generation lists: its 1-based list index (0 while untracked), its
/// generation, and the sequence number it was tracked with (allocation order). `flags` is a
/// byte for the payload's own collector bookkeeping (it would otherwise be padding).
pub struct GenSlot {
    idx: Cell<u32>,
    seq: Cell<u32>,
    gen: Cell<u8>,
    pub flags: Cell<u8>,
}

impl GenSlot {
    pub const fn new() -> GenSlot {
        GenSlot {
            idx: Cell::new(0),
            seq: Cell::new(0),
            gen: Cell::new(UNTRACKED),
            flags: Cell::new(0),
        }
    }
    #[inline(always)]
    pub fn is_tracked(&self) -> bool {
        self.idx.get() != 0
    }
    /// The generation (or [`PERMANENT`]) of a tracked payload.
    #[inline]
    pub fn generation(&self) -> Option<usize> {
        self.is_tracked().then(|| self.gen.get() as usize)
    }
    /// Tracking order: a payload tracked later has a larger number (wrapping).
    #[inline]
    pub fn seq(&self) -> u32 {
        self.seq.get()
    }
}

impl Default for GenSlot {
    fn default() -> GenSlot {
        GenSlot::new()
    }
}

/// A payload that can be tracked in [`Generations`].
///
/// # Safety
/// [`Generational::GEN_SLOT_OFFSET`] must be the offset of a [`GenSlot`] field of `Self`, and a
/// tracked payload must call [`Generations::untrack`] (or [`Generations::freed`]) on the
/// generations it was tracked in before its box is freed — in practice first thing in its
/// `Drop`. The slot is reached by offset, like the collector's scratch, whatever the borrow
/// state of the payload.
pub unsafe trait Generational: GcPayload {
    const GEN_SLOT_OFFSET: usize;
}

/// The slot of a payload.
#[inline(always)]
pub fn gen_slot<T: Generational>(payload: &T) -> &GenSlot {
    // SAFETY: a live payload.
    unsafe { slot_at(payload) }
}

/// # Safety
/// `payload` is a live payload; the slot is used only while it stays alive.
#[inline(always)]
unsafe fn slot_at<'a, T: Generational>(payload: *const T) -> &'a GenSlot {
    const {
        assert!(T::GEN_SLOT_OFFSET % std::mem::align_of::<GenSlot>() == 0);
        assert!(T::GEN_SLOT_OFFSET + std::mem::size_of::<GenSlot>() <= std::mem::size_of::<T>());
    };
    // Only the slot's cells are referenced, never the rest of the payload.
    &*payload.cast::<u8>().add(T::GEN_SLOT_OFFSET).cast::<GenSlot>()
}

/// # Safety
/// `b` is a live box; the slot is used only while it stays alive.
#[inline(always)]
unsafe fn slot_of<'a, T: Generational>(b: *const GcBox<T>) -> &'a GenSlot {
    slot_at((*b).as_ptr())
}

/// The generation lists and schedule of one heap.
pub struct Generations<T: Generational> {
    inner: RefCell<Inner<T>>,
    enabled: Cell<bool>,
    collecting: Cell<bool>,
    due: Cell<bool>,
}

/// What tracking touches, under one borrow.
struct Inner<T> {
    lists: [Vec<*const GcBox<T>>; GENERATIONS + 1],
    sched: Schedule,
    seq: u32,
}

impl<T: Generational> Default for Generations<T> {
    fn default() -> Self {
        Generations::new()
    }
}

impl<T: Generational> Generations<T> {
    pub const fn new() -> Generations<T> {
        Generations {
            inner: RefCell::new(Inner {
                lists: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
                sched: Schedule::new(),
                seq: 0,
            }),
            enabled: Cell::new(true),
            collecting: Cell::new(false),
            due: Cell::new(false),
        }
    }

    /// Adds a freshly allocated object to generation 0; raises [`Generations::due`] (and
    /// returns `true`) while the allocation count is past threshold 0.
    #[inline]
    pub fn track(&self, node: &Gc<T>) -> bool {
        // SAFETY: `node` is held.
        let slot = unsafe { slot_of(Gc::as_ptr(node)) };
        let mut inner = self.inner.borrow_mut();
        inner.seq = inner.seq.wrapping_add(1);
        slot.seq.set(inner.seq);
        let list = &mut inner.lists[0];
        list.push(Gc::as_ptr(node));
        slot.idx.set(list.len() as u32);
        slot.gen.set(0);
        let due = inner.sched.allocated();
        if due {
            self.due.set(true);
        }
        due
    }

    /// Takes `payload` out of its list (it stays alive, untracked).
    #[inline]
    pub fn untrack(&self, payload: &T) {
        self.leave(payload, false);
    }

    /// [`Generations::untrack`] for a dying payload: also counts the deallocation against
    /// generation 0's allocation count.
    #[inline]
    pub fn freed(&self, payload: &T) {
        self.leave(payload, true);
    }

    #[inline]
    fn leave(&self, payload: &T, freed: bool) {
        let slot = gen_slot(payload);
        let idx = slot.idx.get() as usize;
        if idx == 0 {
            return;
        }
        let gen = slot.gen.get() as usize;
        slot.idx.set(0);
        slot.gen.set(UNTRACKED);
        let mut inner = self.inner.borrow_mut();
        if freed {
            inner.sched.freed();
        }
        remove_at(&mut inner.lists[gen], idx);
    }

    fn move_to(&self, slot: &GenSlot, b: *const GcBox<T>, to: usize) {
        let idx = slot.idx.get() as usize;
        let from = slot.gen.get() as usize;
        if idx == 0 || from == to {
            return;
        }
        let lists = &mut self.inner.borrow_mut().lists;
        remove_at(&mut lists[from], idx);
        let list = &mut lists[to];
        list.push(b);
        slot.idx.set(list.len() as u32);
        slot.gen.set(to as u8);
    }

    /// Strong handles to the members of the generations `gens`, list by list in the given order.
    pub fn members(&self, gens: &[usize]) -> Vec<Gc<T>> {
        let inner = self.inner.borrow();
        let lists = &inner.lists;
        let mut out = Vec::with_capacity(gens.iter().map(|&g| lists[g].len()).sum());
        for &g in gens {
            for &b in &lists[g] {
                // SAFETY: a listed box is alive (members untrack before they die); taking a
                // handle only increments its count.
                out.push(unsafe {
                    let view = std::mem::ManuallyDrop::new(Gc::from_raw(b));
                    (*view).clone()
                });
            }
        }
        out
    }

    /// Members per generation, and of the permanent generation.
    pub fn sizes(&self) -> ([usize; GENERATIONS], usize) {
        let l = &self.inner.borrow().lists;
        (std::array::from_fn(|g| l[g].len()), l[PERMANENT].len())
    }

    /// `gc.freeze`: every tracked object moves to the permanent generation.
    pub fn freeze(&self) {
        let mut inner = self.inner.borrow_mut();
        let Inner { lists, sched, .. } = &mut *inner;
        for g in 0..PERMANENT {
            let moved = std::mem::take(&mut lists[g]);
            append(&mut lists[PERMANENT], moved, PERMANENT);
            sched.count[g] = 0;
        }
    }

    /// `gc.unfreeze`: the permanent generation joins the oldest one.
    pub fn unfreeze(&self) {
        let lists = &mut self.inner.borrow_mut().lists;
        let moved = std::mem::take(&mut lists[PERMANENT]);
        append(&mut lists[GENERATIONS - 1], moved, GENERATIONS - 1);
    }

    #[inline(always)]
    pub fn due(&self) -> bool {
        self.due.get()
    }

    pub fn enabled(&self) -> bool {
        self.enabled.get()
    }

    pub fn set_enabled(&self, on: bool) {
        self.enabled.set(on);
    }

    pub fn counts(&self) -> [usize; GENERATIONS] {
        self.inner.borrow().sched.count
    }

    pub fn thresholds(&self) -> [usize; GENERATIONS] {
        self.inner.borrow().sched.threshold
    }

    /// Sets the thresholds given (`None` keeps one). Threshold 0 at zero disables automatic
    /// collection.
    pub fn set_thresholds(&self, t: [Option<usize>; GENERATIONS]) {
        let sched = &mut self.inner.borrow_mut().sched;
        for (slot, v) in sched.threshold.iter_mut().zip(t) {
            if let Some(v) = v {
                *slot = v;
            }
        }
    }

    pub fn stats(&self) -> [GenStats; GENERATIONS] {
        self.inner.borrow().sched.stats
    }

    /// Clears [`Generations::due`] and returns the generation an automatic collection should
    /// collect now, if any (enabled, threshold 0 nonzero, no collection running).
    pub fn scheduled(&self) -> Option<usize> {
        self.due.set(false);
        if !self.enabled.get() || self.collecting.get() {
            return None;
        }
        let inner = self.inner.borrow();
        if inner.sched.threshold[0] == 0 {
            return None;
        }
        inner.sched.due()
    }

    /// Marks a collection as running; `false` when one already is (collections do not nest:
    /// finalizers run host code that may ask for one).
    pub fn begin_collecting(&self) -> bool {
        !self.collecting.replace(true)
    }

    pub fn end_collecting(&self) {
        self.collecting.set(false);
    }

    pub fn collecting(&self) -> bool {
        self.collecting.get()
    }

    /// Collects generation `gen` and the younger ones as one set ([`collect_set`]), between
    /// [`Generations::begin_collecting`] and [`Generations::end_collecting`]. `keep` filters the
    /// candidates first (return `false` after untracking one the host knows cannot be in a cycle,
    /// as CPython untracks tuples of atoms). Survivors move up a generation. The returned stats'
    /// `marked` is the number of survivors before finalizers ran.
    pub fn collect<H: CollectHost<T>>(
        &self,
        heap: &Heap<T>,
        gen: usize,
        host: &mut H,
        mut keep: impl FnMut(&Gc<T>) -> bool,
    ) -> Stats {
        assert!(gen < GENERATIONS);
        self.inner.borrow_mut().sched.begin(gen);
        let gens: Vec<usize> = (0..=gen).rev().collect();
        let mut set = self.members(&gens);
        set.retain(|g| keep(g));
        let stats = collect_set(heap, &mut set, host);
        let target = (gen + 1).min(GENERATIONS - 1);
        for node in &set {
            // SAFETY: `node` is held.
            let slot = unsafe { slot_of(Gc::as_ptr(node)) };
            if slot.generation().is_some_and(|g| g <= gen) {
                self.move_to(slot, Gc::as_ptr(node), target);
            }
        }
        drop(set);
        self.inner
            .borrow_mut()
            .sched
            .end(gen, stats.marked, stats.garbage + stats.retained, 0);
        if gen == GENERATIONS - 1 {
            heap.trim_after_collection();
        } else {
            heap.trim_if_emptied(SPARE_CHUNKS);
        }
        stats
    }
}

fn remove_at<T>(list: &mut Vec<*const GcBox<T>>, idx: usize)
where
    T: Generational,
{
    let i = idx - 1;
    list.swap_remove(i);
    if let Some(&moved) = list.get(i) {
        // SAFETY: a listed box is alive.
        unsafe { slot_of(moved) }.idx.set(idx as u32);
    }
}

fn append<T: Generational>(list: &mut Vec<*const GcBox<T>>, moved: Vec<*const GcBox<T>>, gen: usize) {
    for b in moved {
        list.push(b);
        // SAFETY: a listed box is alive.
        let slot = unsafe { slot_of(b) };
        slot.idx.set(list.len() as u32);
        slot.gen.set(gen as u8);
    }
}

#[cfg(test)]
mod tests;
