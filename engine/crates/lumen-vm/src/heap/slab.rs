//! The object slab: every [`GcBox`] lives in a 256 KiB, size-aligned chunk owned by one
//! [`Heap`](super::Heap). The collector enumerates objects by walking chunks, allocation pops a
//! free list or bumps a chunk, and freeing a box needs no thread-local lookup because the chunk
//! is found by masking the pointer.
//!
//! A payload declares several slot classes ([`GcPayload::SLOT_SIZES`]): the bare box, and boxes
//! followed by an inline tail the payload manages itself (JS keeps a small object's properties
//! and a small array's elements there, so `{x, y}` or `[a, b]` is one block). Each chunk holds
//! one class; its header records the slot size.
//!
//! A free slot is marked by a zero weak count (a live box always holds at least the implicit
//! weak reference of its strong owners). The free slots of one class form ONE list across all
//! its chunks, threaded through their second words and headed in the heap itself, so the
//! allocation fast path is a single pop (no chunk lookup, no `RefCell` flag) and the slot just
//! freed — still in cache — is the next one handed out; a chunk bump-allocates only slots it
//! never handed out. A free pushes onto that list through its chunk header's pointer to it.
//! Chunks that become empty are returned to the system by [`ObjHeap::trim`], which the
//! collector calls after a sweep and which rebuilds the lists fullest-chunk-first, so sparse
//! chunks drain. Objects that die by reference count never reach a sweep, so a free that empties
//! a chunk bumps a per-heap counter, and [`ObjHeap::trim_if_emptied`] (polled at the
//! interpreter's safe points) trims once enough chunks have emptied and stayed so.
//!
//! Exclusivity follows the heap: it is touched by one thread at a time, so chunk headers are
//! plain fields.

use super::{GcBox, GcPayload, LiveCount, RealmCounters};
use std::alloc::Layout;
use std::cell::{Cell, UnsafeCell};
use std::ptr::NonNull;

/// Chunk size and alignment: a box's chunk header is at `ptr & !(CHUNK_BYTES - 1)`.
pub const CHUNK_BYTES: usize = 256 << 10;
/// Slots start at a cache-line boundary after the header.
pub const SLOTS_OFF: usize = 64;
/// The most slot classes a payload may declare.
pub const MAX_CLASSES: usize = 8;
/// How long empty chunks must stay unused before [`ObjHeap::trim_if_emptied`] returns them.
const PURGE_DELAY: std::time::Duration = std::time::Duration::from_secs(1);

#[repr(C)]
struct ChunkHdr<T> {
    /// The free list this chunk's slots return to: its class's [`ClassHeap::free`] in the
    /// owning heap (which must not move). Repointed at a leaked sink when the heap is dropped
    /// with this chunk still in use.
    free_head: *const Cell<*mut GcBox<T>>,
    /// The owning heap's live-object count: a dying object decrements it through its chunk,
    /// with no thread-local lookup. Repointed like `free_head`.
    live: *const LiveCount,
    /// The owning heap's [`ObjHeap::emptied`] counter. Repointed like `free_head`.
    emptied: *const Cell<u32>,
    /// Slots `[0, bump)` have been handed out at least once (the rest were never touched).
    bump: u32,
    /// Slots currently holding a box (live or weak-only).
    used: u32,
    /// Bytes per slot and the slot count that fits the chunk.
    slot_size: u32,
    slots: u32,
    /// Bytes of the chunk backed by committed memory, from its start (see [`chunk_alloc`]).
    committed: u32,
    /// Bit `g` set: the pages of granule `g` (see [`granule`]) were handed back to the system.
    /// Every slot overlapping a set granule is free, kept off the free list and never read
    /// until [`ObjHeap::relist_released`] clears the bit. Granule 0 holds this header and is
    /// never released.
    released: u64,
}

/// Compile-time checks of a payload's slot classes.
const fn check_classes<T: GcPayload>() {
    let sizes = T::SLOT_SIZES;
    assert!(!sizes.is_empty() && sizes.len() <= MAX_CLASSES);
    assert!(T::SLOT_ALIGN.is_power_of_two());
    assert!(T::SLOT_ALIGN >= std::mem::align_of::<GcBox<T>>());
    assert!(SLOTS_OFF.is_multiple_of(T::SLOT_ALIGN));
    assert!(std::mem::size_of::<ChunkHdr<T>>() <= SLOTS_OFF);
    // The free list's link must sit past the header (see `FREE_LINK_OFF`).
    assert!(
        GcBox::<T>::VALUE_OFFSET + std::mem::size_of::<usize>() <= std::mem::size_of::<GcBox<T>>()
    );
    let mut k = 0;
    while k < sizes.len() {
        assert!(sizes[k] >= std::mem::size_of::<GcBox<T>>());
        assert!(sizes[k] % T::SLOT_ALIGN == 0);
        assert!(sizes[k] <= CHUNK_BYTES - SLOTS_OFF);
        k += 1;
    }
}

fn chunk_layout() -> Layout {
    Layout::from_size_align(CHUNK_BYTES, CHUNK_BYTES).expect("chunk layout")
}

/// Granule in which a chunk's memory is committed as bump allocation reaches it (Windows).
#[cfg(windows)]
const COMMIT_STEP: usize = 64 << 10;

#[cfg(windows)]
mod os {
    use std::ffi::c_void;
    pub const MEM_COMMIT: u32 = 0x1000;
    pub const MEM_RESERVE: u32 = 0x2000;
    pub const MEM_RELEASE: u32 = 0x8000;
    pub const PAGE_READWRITE: u32 = 0x04;
    #[link(name = "kernel32")]
    extern "system" {
        pub fn VirtualAlloc(addr: *mut c_void, size: usize, kind: u32, protect: u32)
            -> *mut c_void;
        pub fn VirtualFree(addr: *mut c_void, size: usize, kind: u32) -> i32;
    }
}

/// A fresh chunk: `CHUNK_BYTES` of address space aligned to `CHUNK_BYTES`, and how many bytes
/// of it (from the start) are committed.
///
/// On Windows the system allocator serves an over-aligned request by allocating size + align
/// from the heap and committing all of it — a 256 KiB chunk cost 512 KiB of private commit.
/// Instead the chunk is reserved directly (an aligned reservation found by reserving twice the
/// size, releasing it and re-reserving the aligned sub-range) and committed in [`COMMIT_STEP`]
/// granules as bump allocation reaches them, so a class that holds a handful of objects
/// commits 64 KiB, not 512. Elsewhere untouched pages cost no memory and the system allocator
/// is used.
fn chunk_alloc() -> (*mut u8, usize) {
    #[cfg(windows)]
    unsafe {
        use os::*;
        for _ in 0..8 {
            let probe = VirtualAlloc(
                std::ptr::null_mut(),
                2 * CHUNK_BYTES,
                MEM_RESERVE,
                PAGE_READWRITE,
            );
            if probe.is_null() {
                break;
            }
            let aligned = (probe as usize + CHUNK_BYTES - 1) & !(CHUNK_BYTES - 1);
            VirtualFree(probe, 0, MEM_RELEASE);
            // Another thread may take the range between the release and this reserve: retry.
            let p = VirtualAlloc(aligned as *mut _, CHUNK_BYTES, MEM_RESERVE, PAGE_READWRITE);
            if p.is_null() {
                continue;
            }
            if VirtualAlloc(p, COMMIT_STEP, MEM_COMMIT, PAGE_READWRITE).is_null() {
                VirtualFree(p, 0, MEM_RELEASE);
                break;
            }
            #[cfg(feature = "mem-stats")]
            lumen_common::fastalloc::note_slab(CHUNK_BYTES as isize);
            lumen_common::fastalloc::note_external(CHUNK_BYTES as isize);
            return (p.cast(), COMMIT_STEP);
        }
        std::alloc::handle_alloc_error(chunk_layout());
    }
    #[cfg(not(windows))]
    {
        let raw = unsafe { std::alloc::alloc(chunk_layout()) };
        if raw.is_null() {
            std::alloc::handle_alloc_error(chunk_layout());
        }
        (raw, CHUNK_BYTES)
    }
}

/// Commit the chunk's memory up to at least `end` bytes from its start (Windows; see
/// [`chunk_alloc`]).
#[cfg(windows)]
#[cold]
#[inline(never)]
fn chunk_commit<T>(hdr: &mut ChunkHdr<T>, chunk: *mut ChunkHdr<T>, end: usize) {
    let want = (end.div_ceil(COMMIT_STEP) * COMMIT_STEP).min(CHUNK_BYTES);
    let from = hdr.committed as usize;
    let p = unsafe {
        os::VirtualAlloc(
            chunk.cast::<u8>().add(from).cast(),
            want - from,
            os::MEM_COMMIT,
            os::PAGE_READWRITE,
        )
    };
    if p.is_null() {
        std::alloc::handle_alloc_error(chunk_layout());
    }
    hdr.committed = want as u32;
}

/// Release a chunk from [`chunk_alloc`].
unsafe fn chunk_free<T>(c: *mut ChunkHdr<T>) {
    #[cfg(windows)]
    {
        os::VirtualFree(c.cast(), 0, os::MEM_RELEASE);
        #[cfg(feature = "mem-stats")]
        lumen_common::fastalloc::note_slab(-(CHUNK_BYTES as isize));
        lumen_common::fastalloc::note_external(-(CHUNK_BYTES as isize));
    }
    #[cfg(not(windows))]
    std::alloc::dealloc(c.cast(), chunk_layout());
}

#[inline(always)]
fn chunk_of<T>(p: *const GcBox<T>) -> *mut ChunkHdr<T> {
    ((p as usize) & !(CHUNK_BYTES - 1)) as *mut ChunkHdr<T>
}

#[inline(always)]
fn slot<T>(chunk: NonNull<ChunkHdr<T>>, i: usize) -> *mut GcBox<T> {
    unsafe {
        let size = (*chunk.as_ptr()).slot_size as usize;
        chunk
            .as_ptr()
            .cast::<u8>()
            .add(SLOTS_OFF + i * size)
            .cast::<GcBox<T>>()
    }
}

/// The free list's link lives in a dead box's first word after the 8-byte header, whose zero
/// weak count (bytes 4..6) marks the slot free. A pointer-sized step from the box start is the
/// same place on 64-bit targets, but on 32-bit it lands on the header itself: the link
/// overwrote the weak count, free slots read as live, their pages were never released and a
/// free-list rebuild dropped them for good.
#[inline(always)]
unsafe fn free_next<T>(p: *mut GcBox<T>) -> *mut GcBox<T> {
    p.cast::<u8>()
        .add(GcBox::<T>::VALUE_OFFSET)
        .cast::<*mut GcBox<T>>()
        .read()
}

#[inline(always)]
unsafe fn set_free_next<T>(p: *mut GcBox<T>, next: *mut GcBox<T>) {
    p.cast::<u8>()
        .add(GcBox::<T>::VALUE_OFFSET)
        .cast::<*mut GcBox<T>>()
        .write(next)
}

#[inline]
fn is_free<T>(b: *const GcBox<T>) -> bool {
    unsafe { (*b).weak.get() == 0 }
}

/// Bytes per releasable granule: the system page size, or zero where pages cannot be handed
/// back (or the chunk would need more than the 64 bits of [`ChunkHdr::released`]).
pub fn granule() -> usize {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static GRANULE: AtomicUsize = AtomicUsize::new(usize::MAX);
    let g = GRANULE.load(Relaxed);
    if g != usize::MAX {
        return g;
    }
    let page = lumen_os::rlimit::pagesize() as usize;
    let g = if cfg!(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "linux",
        target_os = "android"
    )) && page.is_power_of_two()
        && page <= CHUNK_BYTES / 2
        && CHUNK_BYTES / page <= 64
    {
        page
    } else {
        0
    };
    GRANULE.store(g, Relaxed);
    g
}

/// The bits of [`ChunkHdr::released`] covering slot `i` of a chunk with `slot_size`-byte slots.
#[inline]
fn slot_granule_mask(i: usize, slot_size: usize, gs: usize) -> u64 {
    let lo = (SLOTS_OFF + i * slot_size) / gs;
    let hi = (SLOTS_OFF + (i + 1) * slot_size - 1) / gs;
    let width = hi - lo + 1;
    (if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    }) << lo
}

/// Hand back the pages of every granule of `c` whose overlapping slots are all free and handed
/// out at least once. Returns the bytes released.
///
/// # Safety
/// `c` must be a chunk of this thread's heap with no outstanding reference into a free slot.
unsafe fn release_granules<T>(c: NonNull<ChunkHdr<T>>, gs: usize) -> usize {
    let hdr = &mut *c.as_ptr();
    let (size, slots, bump) = (
        hdr.slot_size as usize,
        hdr.slots as usize,
        hdr.bump as usize,
    );
    let mut bytes = 0;
    for g in 1..CHUNK_BYTES / gs {
        if hdr.released >> g & 1 != 0 {
            continue;
        }
        let start = g * gs;
        let lo = (start - SLOTS_OFF) / size;
        if lo >= slots {
            break;
        }
        let hi = ((start + gs - 1 - SLOTS_OFF) / size).min(slots - 1);
        if hi >= bump {
            break;
        }
        let all_free = (lo..=hi)
            .all(|i| slot_granule_mask(i, size, gs) & hdr.released != 0 || is_free(slot(c, i)));
        if all_free && lumen_os::mmap::discard_pages(c.as_ptr().cast::<u8>().add(start), gs) {
            hdr.released |= 1 << g;
            bytes += gs;
        }
    }
    bytes
}

/// One slot class: its free list and chunks.
struct ClassHeap<T> {
    /// Head of the class-wide free list (threaded through each free box's second word).
    free: Cell<*mut GcBox<T>>,
    /// The chunk bump allocation draws from once the free list is empty, or null.
    cur: Cell<*mut ChunkHdr<T>>,
    /// Every chunk of this class. Only touched on the slow paths (a chunk switch, the
    /// collector's walk, trimming), never while a caller holds a reference into it.
    chunks: UnsafeCell<Vec<NonNull<ChunkHdr<T>>>>,
}

impl<T> ClassHeap<T> {
    const fn new() -> ClassHeap<T> {
        ClassHeap {
            free: Cell::new(std::ptr::null_mut()),
            cur: Cell::new(std::ptr::null_mut()),
            chunks: UnsafeCell::new(Vec::new()),
        }
    }

    #[allow(clippy::mut_from_ref)]
    fn chunks(&self) -> &mut Vec<NonNull<ChunkHdr<T>>> {
        // SAFETY: see the field docs; the heap is used by one thread at a time.
        unsafe { &mut *self.chunks.get() }
    }
}

/// The slab. Interior-mutable (plain cells, no `RefCell` flag on the allocation path): a heap
/// is used by one thread at a time (see the module docs), and it must not move once a chunk
/// exists (chunks point at its free-list heads).
pub(super) struct ObjHeap<T> {
    classes: [ClassHeap<T>; MAX_CLASSES],
    /// Frees that left a chunk empty since the last trim (see [`ObjHeap::trim_if_emptied`]).
    emptied: Cell<u32>,
    /// When a pending purge of empty chunks is due.
    purge_at: Cell<Option<web_time::Instant>>,
}

impl<T: GcPayload> ObjHeap<T> {
    /// Move all chunks from an exclusively owned heap, preserving box addresses.
    /// Both heaps must stay pinned, and no allocator or collector may run during
    /// the move. The caller transfers the live count.
    pub(super) fn absorb(&self, other: &Self, live: &LiveCount) {
        assert!(!std::ptr::eq(self, other), "cannot absorb the same heap");
        for (target, source) in self.classes.iter().zip(&other.classes) {
            let mut head = source.free.replace(std::ptr::null_mut());
            if !head.is_null() {
                let first = head;
                unsafe {
                    while !free_next(head).is_null() {
                        head = free_next(head);
                    }
                    set_free_next(head, target.free.get());
                }
                target.free.set(first);
            }
            source.cur.set(std::ptr::null_mut());
            for chunk in source.chunks().drain(..) {
                unsafe {
                    let header = &mut *chunk.as_ptr();
                    header.free_head = &target.free;
                    header.live = live;
                    header.emptied = &self.emptied;
                }
                target.chunks().push(chunk);
            }
        }
        self.emptied
            .set(self.emptied.get().saturating_add(other.emptied.replace(0)));
        other.purge_at.set(None);
    }

    pub(super) const fn new() -> ObjHeap<T> {
        const { check_classes::<T>() };
        ObjHeap {
            classes: [const { ClassHeap::new() }; MAX_CLASSES],
            emptied: Cell::new(0),
            purge_at: Cell::new(None),
        }
    }

    /// An uninitialized box slot of `class`. The caller writes a complete `GcBox` before
    /// anything can observe it (in particular a nonzero weak count, which is what marks the
    /// slot in use).
    ///
    /// The live count is bumped here (and decremented through the chunk by [`note_dead`]).
    #[inline(always)]
    pub(super) fn alloc(&self, counters: &RealmCounters, class: usize) -> *mut GcBox<T> {
        debug_assert!(class < T::SLOT_SIZES.len());
        let live = counters.live();
        live.set(live.get() + 1);
        // The mask keeps the class index in range without a bounds check; an out-of-range
        // class still fails in `alloc_slow`, which indexes `SLOT_SIZES`.
        let h = &self.classes[class & (MAX_CLASSES - 1)];
        let p = h.free.get();
        if !p.is_null() {
            unsafe {
                h.free.set(free_next(p));
                (*chunk_of(p)).used += 1;
            }
            return p;
        }
        self.alloc_slow(counters, class)
    }

    /// The free list is empty: bump-allocate from the current chunk, switching to another
    /// chunk with untouched slots (or a new one) when it is full.
    #[cold]
    #[inline(never)]
    fn alloc_slow(&self, counters: &RealmCounters, class: usize) -> *mut GcBox<T> {
        let slot_size = T::SLOT_SIZES[class];
        let live = counters.live();
        let emptied = &self.emptied;
        let h = &self.classes[class];
        let mut c = h.cur.get();
        if c.is_null() || unsafe { (*c).bump == (*c).slots } {
            let spare = h
                .chunks()
                .iter()
                .find(|c| unsafe { c.as_ref().bump < c.as_ref().slots })
                .map(|c| c.as_ptr());
            c = match spare {
                Some(c) => c,
                None => {
                    if self.relist_released(h) {
                        let p = h.free.get();
                        unsafe {
                            h.free.set(free_next(p));
                            (*chunk_of(p)).used += 1;
                        }
                        return p;
                    }
                    let chunks = h.chunks();
                    let (raw, committed) = chunk_alloc();
                    let Some(c) = NonNull::new(raw.cast::<ChunkHdr<T>>()) else {
                        std::alloc::handle_alloc_error(chunk_layout());
                    };
                    unsafe {
                        c.as_ptr().write(ChunkHdr {
                            free_head: &h.free,
                            live,
                            emptied,
                            bump: 0,
                            used: 0,
                            slot_size: slot_size as u32,
                            slots: ((CHUNK_BYTES - SLOTS_OFF) / slot_size) as u32,
                            committed: committed as u32,
                            released: 0,
                        })
                    };
                    chunks.push(c);
                    counters.chunk_added();
                    c.as_ptr()
                }
            };
            h.cur.set(c);
        }
        unsafe {
            let hdr = &mut *c;
            #[cfg(windows)]
            {
                let end = SLOTS_OFF + (hdr.bump as usize + 1) * hdr.slot_size as usize;
                if end > hdr.committed as usize {
                    chunk_commit(hdr, c, end);
                }
            }
            let p = slot(NonNull::new_unchecked(c), hdr.bump as usize);
            hdr.bump += 1;
            hdr.used += 1;
            p
        }
    }
}

impl<T> ObjHeap<T> {
    /// Visit every box whose value is alive (strong count above zero). `f` must not allocate
    /// or free heap objects (it may take counted handles).
    pub(super) fn for_each_live(&self, mut f: impl FnMut(*mut GcBox<T>)) {
        for h in &self.classes {
            for &c in h.chunks().iter() {
                let hdr = unsafe { c.as_ref() };
                if hdr.used == 0 {
                    continue;
                }
                let released = hdr.released;
                let gs = if released != 0 { granule() } else { 0 };
                for i in 0..hdr.bump as usize {
                    if gs != 0 && slot_granule_mask(i, hdr.slot_size as usize, gs) & released != 0 {
                        continue;
                    }
                    let b = slot(c, i);
                    if !is_free(b) && unsafe { (*b).strong.get() } > 0 {
                        f(b);
                    }
                }
            }
        }
    }

    /// Return empty chunks to the system, keeping `keep` (at least one) spare per class so a
    /// steady allocate/free cycle does not map and unmap chunks each time, and rebuild each
    /// class's free list: the kept empty chunks start over as untouched bump space, and the
    /// free slots of partly used chunks are listed fullest chunk first, so allocation refills
    /// dense chunks and sparse ones get a chance to drain and be returned.
    pub(super) fn trim(&self, keep: usize) {
        self.trim_impl(keep.max(1), false);
    }

    /// Return every empty chunk, and the whole pages inside runs of free slots of the others,
    /// to the system. For a quiescent host after a collection. Returns the bytes handed back.
    pub(super) fn release_unused(&self) -> usize {
        self.trim_impl(0, true)
    }

    /// Bytes of slot memory currently handed back by page-level release.
    pub(super) fn released_bytes(&self) -> usize {
        let gs = granule();
        self.classes
            .iter()
            .flat_map(|h| h.chunks().iter())
            .map(|c| unsafe { c.as_ref().released }.count_ones() as usize * gs)
            .sum()
    }

    fn trim_impl(&self, keep: usize, release: bool) -> usize {
        let gs = granule();
        let mut returned = 0;
        self.emptied.set(0);
        self.purge_at.set(None);
        for h in &self.classes {
            let chunks = h.chunks();
            let mut spare = 0;
            chunks.retain(|&c| {
                let hdr = unsafe { &mut *c.as_ptr() };
                if hdr.used != 0 {
                    return true;
                }
                if spare < keep {
                    spare += 1;
                    hdr.bump = 0;
                    hdr.released = 0;
                    return true;
                }
                let already = hdr.released.count_ones() as usize * gs;
                unsafe { chunk_free(c.as_ptr()) };
                returned += CHUNK_BYTES - already;
                false
            });
            if release && gs != 0 {
                for &c in chunks.iter() {
                    if unsafe { c.as_ref().used } != 0 {
                        returned += unsafe { release_granules(c, gs) };
                    }
                }
            }
            // Emptiest first: the list is built by pushing, so the fullest chunk's free slots
            // end up at its head.
            chunks.sort_by_key(|c| unsafe { c.as_ref().used });
            let mut head: *mut GcBox<T> = std::ptr::null_mut();
            for &c in chunks.iter() {
                let hdr = unsafe { c.as_ref() };
                if hdr.used == 0 {
                    continue;
                }
                let released = hdr.released;
                for i in (0..hdr.bump as usize).rev() {
                    if released != 0
                        && slot_granule_mask(i, hdr.slot_size as usize, gs) & released != 0
                    {
                        continue;
                    }
                    let b = slot(c, i);
                    if is_free(b) {
                        unsafe { set_free_next(b, head) };
                        head = b;
                    }
                }
            }
            h.free.set(head);
            h.cur.set(
                chunks
                    .iter()
                    .find(|c| unsafe { c.as_ref().bump < c.as_ref().slots })
                    .map_or(std::ptr::null_mut(), |c| c.as_ptr()),
            );
        }
        returned
    }

    /// Put the slots of the first chunk with released granules back on `h`'s free list (the list
    /// is empty) so allocation reuses them before mapping a new chunk; touching them faults the
    /// pages back in, so later chunks stay released until this one fills. Returns whether any
    /// slot was listed.
    fn relist_released(&self, h: &ClassHeap<T>) -> bool {
        let gs = granule();
        let mut head = h.free.get();
        let mut any = false;
        for &c in h.chunks().iter() {
            let hdr = unsafe { &mut *c.as_ptr() };
            let released = std::mem::take(&mut hdr.released);
            if released == 0 {
                continue;
            }
            for i in (0..hdr.bump as usize).rev() {
                if slot_granule_mask(i, hdr.slot_size as usize, gs) & released == 0 {
                    continue;
                }
                let b = slot(c, i);
                unsafe {
                    (*b).weak.set(0);
                    set_free_next(b, head);
                }
                head = b;
                any = true;
            }
            if any {
                break;
            }
        }
        h.free.set(head);
        any
    }

    /// Return empty chunks beyond `spare` once frees have emptied more than `spare` and they are
    /// still empty [`PURGE_DELAY`] later, keeping a quarter of `spare` per class. The delay is
    /// the hysteresis: a program that drops a big structure and immediately builds another
    /// refills the same chunks instead of unmapping and faulting them back in. Returns whether
    /// chunks were freed.
    ///
    /// A counter compare while nothing is pending; while a purge is pending (only after a
    /// burst of frees), a clock read. Scans read one header per chunk.
    #[inline]
    pub(super) fn trim_if_emptied(&self, spare: usize) -> bool {
        if (self.emptied.get() as usize) < spare && self.purge_at.get().is_none() {
            return false;
        }
        self.trim_if_emptied_slow(spare)
    }

    #[cold]
    #[inline(never)]
    fn trim_if_emptied_slow(&self, spare: usize) -> bool {
        let now = web_time::Instant::now();
        match self.purge_at.get() {
            Some(at) if now < at => return false,
            Some(_) => {
                self.purge_at.set(None);
                if self.empty_chunks() > spare {
                    self.trim(spare / 4);
                    return true;
                }
            }
            None => {
                self.emptied.set(0);
                if self.empty_chunks() > spare {
                    self.purge_at.set(Some(now + PURGE_DELAY));
                }
            }
        }
        false
    }

    fn empty_chunks(&self) -> usize {
        self.classes
            .iter()
            .map(|h| {
                h.chunks()
                    .iter()
                    .filter(|c| unsafe { c.as_ref().used == 0 })
                    .count()
            })
            .sum()
    }

    /// Per slot class: `(chunks, slots in use, slots ever handed out, slot size)`.
    pub(super) fn census(&self) -> [(usize, usize, usize, usize); MAX_CLASSES] {
        std::array::from_fn(|k| {
            let h = &self.classes[k];
            let (mut used, mut bumped, mut size) = (0, 0, 0);
            for c in h.chunks().iter() {
                let hdr = unsafe { c.as_ref() };
                used += hdr.used as usize;
                bumped += hdr.bump as usize;
                size = hdr.slot_size as usize;
            }
            (h.chunks().len(), used, bumped, size)
        })
    }

    pub(super) fn expire_purge_delay(&self) {
        if self.purge_at.get().is_some() {
            self.purge_at.set(Some(web_time::Instant::now()));
        }
    }

    pub(super) fn chunk_count(&self) -> usize {
        self.classes.iter().map(|h| h.chunks().len()).sum()
    }
}

impl<T> Drop for ObjHeap<T> {
    fn drop(&mut self) {
        // Boxes still in use belong to objects that outlive this heap's thread (process exit,
        // or handles leaked across threads); their chunks are leaked rather than freed under
        // them. Empty chunks go back to the system. A leaked chunk's live-count and free-list
        // pointers would dangle once the owning heap is gone, so they are repointed at leaked
        // sinks (slots freed into the sink list are simply never reused).
        let mut sink: Option<&'static LiveCount> = None;
        let mut free_sink: Option<&'static Cell<*mut u8>> = None;
        let mut emptied_sink: Option<&'static Cell<u32>> = None;
        for h in &self.classes {
            for &c in h.chunks().iter() {
                let hdr = unsafe { &mut *c.as_ptr() };
                if hdr.used == 0 {
                    unsafe { chunk_free(c.as_ptr()) };
                } else {
                    keep_leaked_chunk(c.as_ptr() as usize);
                    hdr.live = *sink.get_or_insert_with(|| Box::leak(Box::new(LiveCount::new(0))));
                    let sink: *const Cell<*mut u8> = *free_sink.get_or_insert_with(|| {
                        Box::leak(Box::new(Cell::new(std::ptr::null_mut())))
                    });
                    hdr.free_head = sink.cast();
                    hdr.emptied =
                        *emptied_sink.get_or_insert_with(|| Box::leak(Box::new(Cell::new(0))));
                }
            }
        }
    }
}

/// Record a chunk [`ObjHeap::drop`] leaks on purpose. The list is never read: it only keeps the
/// chunk referenced, so leak checkers (LeakSanitizer in the fuzz and ASan jobs) see it and what
/// its boxes own as still reachable instead of reporting the whole graph as leaked.
#[cold]
fn keep_leaked_chunk(c: usize) {
    static LEAKED: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    if let Ok(mut leaked) = LEAKED.lock() {
        leaked.push(c);
    }
}

/// Count a box's object as dead (its value is about to be dropped).
///
/// # Safety
/// `p` must be a box allocated by [`ObjHeap::alloc`] whose chunk is still mapped.
#[inline(always)]
pub(super) unsafe fn note_dead<T>(p: *mut GcBox<T>) {
    let live = &*(*chunk_of(p)).live;
    live.set(live.get() - 1);
}

/// Return a box's slot to its class's free list. The value must already be dropped and both
/// counts zero.
///
/// # Safety
/// `p` must be a box allocated by [`ObjHeap::alloc`] whose chunk is still mapped.
#[inline]
pub(super) unsafe fn free<T>(p: *mut GcBox<T>) {
    let c = &mut *chunk_of(p);
    let head = &*c.free_head;
    (*p).weak.set(0);
    set_free_next(p, head.get());
    head.set(p);
    c.used -= 1;
    if c.used == 0 {
        let e = &*c.emptied;
        e.set(e.get().saturating_add(1));
    }
}
