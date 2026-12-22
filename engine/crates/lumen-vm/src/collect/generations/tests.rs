use super::*;
use crate::collect::NoHost;
use crate::heap::{GcScratch, Visitor};
use std::cell::RefCell;
use std::rc::Rc;

thread_local! {
    static GENS: Generations<GNode> = const { Generations::new() };
}

struct GNode {
    scratch: GcScratch,
    slot: GenSlot,
    edges: RefCell<Vec<Gc<GNode>>>,
    drops: Rc<Cell<usize>>,
}

impl Drop for GNode {
    fn drop(&mut self) {
        GENS.with(|g| g.freed(self));
        self.drops.set(self.drops.get() + 1);
    }
}

unsafe impl GcPayload for GNode {
    type HandleAlign = ();
    const SCRATCH_OFFSET: usize = std::mem::offset_of!(GNode, scratch);

    fn trace<V: Visitor<Self>>(&self, from: usize, _limit: usize, v: &mut V) -> Option<usize> {
        if from == 0 {
            for e in self.edges.borrow().iter() {
                v.strong(e);
            }
        }
        None
    }

    fn clear(&mut self) {
        self.edges.get_mut().clear();
    }

    fn clear_box(this: &GcBox<Self>) {
        let old = std::mem::take(&mut *this.get().edges.borrow_mut());
        drop(old);
    }
}

unsafe impl crate::heap::SharedPayload for GNode {}

unsafe impl Generational for GNode {
    const GEN_SLOT_OFFSET: usize = std::mem::offset_of!(GNode, slot);
}

fn node(heap: &Heap<GNode>, drops: &Rc<Cell<usize>>) -> Gc<GNode> {
    let g = heap.alloc_box(GNode {
        scratch: GcScratch::new(),
        slot: GenSlot::new(),
        edges: RefCell::new(Vec::new()),
        drops: drops.clone(),
    });
    GENS.with(|gens| gens.track(&g));
    g
}

fn link(a: &Gc<GNode>, b: &Gc<GNode>) {
    a.get().edges.borrow_mut().push(b.clone());
}

fn collect_gen(heap: &Heap<GNode>, gen: usize) -> Stats {
    GENS.with(|g| {
        assert!(g.begin_collecting());
        let s = g.collect(heap, gen, &mut NoHost, |_| true);
        g.end_collecting();
        s
    })
}

#[test]
fn young_collection_frees_young_cycles_and_promotes_survivors() {
    let heap = unsafe { Heap::new() };
    let drops = Rc::new(Cell::new(0));
    let keep = node(&heap, &drops);
    let a = node(&heap, &drops);
    let b = node(&heap, &drops);
    link(&a, &b);
    link(&b, &a);
    drop((a, b));
    assert_eq!(GENS.with(|g| g.sizes()), ([3, 0, 0], 0));
    let s = collect_gen(&heap, 0);
    assert_eq!((s.marked, s.garbage), (1, 2));
    assert_eq!(drops.get(), 2);
    assert_eq!(GENS.with(|g| g.sizes()), ([0, 1, 0], 0));
    assert_eq!(GENS.with(|g| g.counts()), [0, 1, 0]);

    // An old cycle is invisible to a young collection, found by an older one.
    let c = node(&heap, &drops);
    link(&c, &keep);
    link(&keep, &c);
    drop(c);
    let s = collect_gen(&heap, 0);
    assert_eq!((s.marked, s.garbage), (1, 0));
    drop(keep);
    assert_eq!(collect_gen(&heap, 0).garbage, 0);
    assert_eq!(collect_gen(&heap, 1).garbage, 2);
    assert_eq!(drops.get(), 4);
    assert_eq!(GENS.with(|g| g.sizes()), ([0, 0, 0], 0));
    assert_eq!(heap.live_objects(), 0);
}

#[test]
fn a_young_object_held_by_an_old_one_survives() {
    let heap = unsafe { Heap::new() };
    let drops = Rc::new(Cell::new(0));
    let old = node(&heap, &drops);
    collect_gen(&heap, 1);
    assert_eq!(GENS.with(|g| g.sizes()), ([0, 0, 1], 0));
    let young = node(&heap, &drops);
    link(&old, &young);
    link(&young, &old);
    drop(young);
    let s = collect_gen(&heap, 0);
    assert_eq!((s.marked, s.garbage), (1, 0));
    drop(old);
    assert_eq!(collect_gen(&heap, 2).garbage, 2);
    assert_eq!(drops.get(), 2);
}

#[test]
fn frozen_objects_are_never_collected() {
    let heap = unsafe { Heap::new() };
    let drops = Rc::new(Cell::new(0));
    let a = node(&heap, &drops);
    link(&a, &a);
    drop(a);
    GENS.with(|g| g.freeze());
    assert_eq!(GENS.with(|g| (g.sizes(), g.counts()[0])), (([0, 0, 0], 1), 0));
    assert_eq!(collect_gen(&heap, 2).garbage, 0);
    GENS.with(|g| g.unfreeze());
    assert_eq!(GENS.with(|g| g.sizes()), ([0, 0, 1], 0));
    assert_eq!(collect_gen(&heap, 2).garbage, 1);
    assert_eq!(drops.get(), 1);
}

#[test]
fn untracked_and_filtered_objects_stay_out_of_the_set() {
    let heap = unsafe { Heap::new() };
    let drops = Rc::new(Cell::new(0));
    let a = node(&heap, &drops);
    link(&a, &a);
    let p = Gc::as_ptr(&a);
    drop(a);
    let s = GENS.with(|g| {
        g.begin_collecting();
        let s = g.collect(&heap, 0, &mut NoHost, |n| {
            g.untrack(n.get());
            false
        });
        g.end_collecting();
        s
    });
    assert_eq!((s.marked, s.garbage), (0, 0));
    assert_eq!(GENS.with(|g| g.sizes()), ([0, 0, 0], 0));
    // Break the leak by hand.
    let a = unsafe {
        let v = std::mem::ManuallyDrop::new(Gc::from_raw(p));
        (*v).clone()
    };
    a.get().edges.borrow_mut().clear();
    drop(a);
    assert_eq!(drops.get(), 1);
}
