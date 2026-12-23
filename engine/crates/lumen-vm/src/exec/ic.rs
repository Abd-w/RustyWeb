//! Inline-cache pages: a code unit's per-site cache cells, `WAYS` consecutive cells (ways) per
//! site, allocated a page (one site's ways) at a time on the first access to the site. Most
//! sites of a loaded program never run, so the table keeps one pointer per site until then.
//! Pages never move or free while the table lives: a cell's address stays valid for references
//! baked into JIT code and for stepping between the ways of a site ([`IcPages::way`]).
//!
//! A page is a cache line or two of its own, and code that runs seldom waits for each. So the
//! interpreter keeps the part of a first way that it looks at in most cases next to those of the
//! code's other sites ([`IcPages::fronts`]).
//!
//! The cached state `S` and what a hit means belong to the language.

use std::cell::{Cell, OnceCell};

/// A cached per-site state with an empty value (what an unallocated page reads as).
pub trait IcSlot: Copy {
    const EMPTY: Self;

    /// The part of a state that the quickest check needs. Such a check has to prove by itself that
    /// the part holds, as it may be of a state that the site no longer has.
    type Front: Copy;

    /// That of [`IcSlot::EMPTY`].
    const NO_FRONT: Self::Front;

    fn front(&self) -> Self::Front;
}

/// One site's ways, once it ran.
type Page<S, const WAYS: usize> = OnceCell<Box<[Cell<S>; WAYS]>>;

/// The cache cells of one code unit (see the module docs).
pub struct IcPages<S: IcSlot, const WAYS: usize> {
    pages: Box<[Page<S, WAYS>]>,
    fronts: OnceCell<Box<[Cell<S::Front>]>>,
}

impl<S: IcSlot, const WAYS: usize> IcPages<S, WAYS> {
    /// Room for `cells` cells (rounded up to whole pages), none allocated.
    pub fn new(cells: usize) -> Self {
        IcPages {
            pages: (0..cells.div_ceil(WAYS)).map(|_| OnceCell::new()).collect(),
            fronts: OnceCell::new(),
        }
    }

    /// The cell count, a multiple of `WAYS`.
    #[inline]
    pub fn len(&self) -> usize {
        self.pages.len() * WAYS
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }

    /// What the interpreter last copied from each site's first way.
    #[inline(always)]
    pub(crate) fn fronts(&self) -> &[Cell<S::Front>] {
        match self.fronts.get() {
            Some(fronts) => fronts,
            None => self.make_fronts(),
        }
    }

    #[cold]
    #[inline(never)]
    fn make_fronts(&self) -> &[Cell<S::Front>] {
        self.fronts.get_or_init(|| self.pages.iter().map(|_| Cell::new(S::NO_FRONT)).collect())
    }

    #[cold]
    #[inline(never)]
    fn alloc_page(page: &Page<S, WAYS>) -> &[Cell<S>; WAYS] {
        page.get_or_init(|| Box::new([const { Cell::new(S::EMPTY) }; WAYS]))
    }

    /// Cell `i`, allocating its page on first use. Panics when out of range.
    #[inline(always)]
    pub fn at(&self, i: usize) -> &Cell<S> {
        let page = &self.pages[i / WAYS];
        let cells = match page.get() {
            Some(cells) => cells,
            None => Self::alloc_page(page),
        };
        &cells[i % WAYS]
    }

    /// Cell `i`, allocating its page on first use; `None` when out of range.
    #[inline]
    pub fn get(&self, i: usize) -> Option<&Cell<S>> {
        (i < self.len()).then(|| self.at(i))
    }

    /// Cell `i` only if its page exists (an unallocated page holds only empty states).
    pub fn get_allocated(&self, i: usize) -> Option<&Cell<S>> {
        Some(&self.pages.get(i / WAYS)?.get()?[i % WAYS])
    }

    /// Cell `i`'s state without allocating; `None` when out of range, `EMPTY` when unallocated.
    pub fn peek(&self, i: usize) -> Option<S> {
        let page = self.pages.get(i / WAYS)?;
        Some(page.get().map_or(S::EMPTY, |cells| cells[i % WAYS].get()))
    }

    /// Every allocated page's cells (diagnostics).
    pub fn allocated_pages(&self) -> impl Iterator<Item = &[Cell<S>]> {
        self.pages.iter().filter_map(|p| p.get().map(|c| &c[..]))
    }

    /// Heap bytes: the page table plus the allocated pages.
    pub fn heap_bytes(&self) -> usize {
        self.pages.len() * size_of::<Page<S, WAYS>>()
            + self.fronts.get().map_or(0, |f| size_of_val(&**f))
            + self.allocated_pages().count() * WAYS * size_of::<S>()
    }

    /// Way `k` of the site whose first way is `first`.
    ///
    /// # Safety
    /// `first` is the first cell of a page of some `IcPages<S, WAYS>` (a cell at an index that
    /// is a multiple of `WAYS`), and `k < WAYS`.
    #[inline]
    pub unsafe fn way(first: &Cell<S>, k: usize) -> &Cell<S> {
        debug_assert!(k < WAYS);
        &*(first as *const Cell<S>).add(k)
    }

    /// Install `st` as the first way of the site, demoting the other ways one step (a site
    /// cycling through up to `WAYS` states keeps them all resident).
    ///
    /// # Safety
    /// As [`IcPages::way`].
    #[inline]
    pub unsafe fn insert(first: &Cell<S>, st: S) {
        for k in (1..WAYS).rev() {
            Self::way(first, k).set(Self::way(first, k - 1).get());
        }
        first.set(st);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Shape(u32);

    impl IcSlot for Shape {
        const EMPTY: Shape = Shape(u32::MAX);
        type Front = ();
        const NO_FRONT: () = ();
        fn front(&self) {}
    }

    type Toy = IcPages<Shape, 4>;

    /// The way of `site` holding `shape`, probing every way.
    fn probe(t: &Toy, site: usize, shape: u32) -> Option<usize> {
        let first = t.at(site * 4);
        (0..4).find(|&k| unsafe { Toy::way(first, k) }.get() == Shape(shape))
    }

    #[test]
    fn pages_allocate_lazily_and_stay_put() {
        let t = Toy::new(9);
        assert_eq!(t.len(), 12);
        assert_eq!(t.allocated_pages().count(), 0);
        assert_eq!(t.peek(5), Some(Shape::EMPTY));
        assert!(t.get_allocated(5).is_none());
        let c = t.at(5) as *const Cell<Shape>;
        assert_eq!(t.allocated_pages().count(), 1);
        let _ = t.at(8);
        assert!(std::ptr::eq(c, t.at(5)));
        assert!(t.get(12).is_none() && t.peek(12).is_none());
        assert!(t.heap_bytes() >= 2 * 4 * size_of::<Shape>());
    }

    #[test]
    fn ways_probe_and_demote() {
        let t = Toy::new(8);
        let first = t.at(4);
        for s in 1..=4 {
            unsafe { Toy::insert(first, Shape(s)) };
        }
        assert_eq!(probe(&t, 1, 4), Some(0));
        assert_eq!(probe(&t, 1, 1), Some(3));
        // A fifth state evicts the oldest way.
        unsafe { Toy::insert(first, Shape(5)) };
        assert_eq!(probe(&t, 1, 1), None);
        assert_eq!(probe(&t, 1, 2), Some(3));
        // The other site's page was never touched.
        assert_eq!(t.peek(0), Some(Shape::EMPTY));
        assert_eq!(t.allocated_pages().count(), 1);
    }
}
