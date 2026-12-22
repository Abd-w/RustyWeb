//! Heap tests, and the small payload type the collector tests share.

use super::*;
use std::rc::Rc;

/// One edge of a test node.
pub(crate) enum E {
    Strong(Gc<Node>),
    /// Counted, never keeps the target alive.
    Weak(Gc<Node>),
    /// Counted reference to the target, alive while the guard (an uncounted pointer) is.
    Guarded(Gc<Node>, *const GcBox<Node>),
    /// Uncounted, keeps the target reachable.
    Reach(*const GcBox<Node>),
}

/// The test payload: a list of edges, a drop counter, and a tag.
pub(crate) struct Node {
    scratch: GcScratch,
    pub(crate) edges: Vec<E>,
    pub(crate) tag: u32,
    drops: Option<Rc<Cell<usize>>>,
}

impl Node {
    pub(crate) fn new(tag: u32) -> Node {
        Node {
            scratch: GcScratch::new(),
            edges: Vec::new(),
            tag,
            drops: None,
        }
    }
    pub(crate) fn counted(tag: u32, drops: &Rc<Cell<usize>>) -> Node {
        Node {
            scratch: GcScratch::new(),
            edges: Vec::new(),
            tag,
            drops: Some(drops.clone()),
        }
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        if let Some(d) = &self.drops {
            d.set(d.get() + 1);
        }
    }
}

thread_local! {
    static LAST_BUT_ONE_CALLS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GcPayload for Node {
    type HandleAlign = ();
    const SCRATCH_OFFSET: usize = std::mem::offset_of!(Node, scratch);
    const SLOT_SIZES: &'static [usize] = &[
        std::mem::size_of::<GcBox<Node>>(),
        std::mem::size_of::<GcBox<Node>>() + 64,
    ];
    const LAST_BUT_ONE: bool = true;

    fn trace<V: Visitor<Self>>(&self, from: usize, limit: usize, v: &mut V) -> Option<usize> {
        let end = self.edges.len().min(from.saturating_add(limit));
        for e in &self.edges[from.min(end)..end] {
            match e {
                E::Strong(t) => v.strong(t),
                E::Weak(t) => v.weak(t),
                E::Guarded(t, g) => v.guarded(t, unsafe { &**g }),
                E::Reach(t) => v.reach(unsafe { &**t }),
            }
        }
        (end < self.edges.len()).then_some(end)
    }

    fn clear(&mut self) {
        self.edges.clear();
    }

    fn sweep_weak(&mut self, mut is_garbage: impl FnMut(&GcBox<Self>) -> bool) {
        self.edges.retain(|e| match e {
            E::Weak(t) => !is_garbage(t),
            E::Guarded(_, g) => !is_garbage(unsafe { &**g }),
            _ => true,
        });
    }

    unsafe fn last_but_one(this: *mut GcBox<Self>) {
        LAST_BUT_ONE_CALLS.with(|c| c.set(c.get() + 1));
        (*this).clear_flag();
    }
}

pub(crate) fn new_heap() -> Box<Heap<Node>> {
    // SAFETY: boxed before the first allocation.
    Box::new(unsafe { Heap::new() })
}

#[test]
fn header_layout_is_the_jit_contract() {
    assert_eq!(GcBox::<Node>::STRONG_OFFSET, 0);
    assert_eq!(GcBox::<Node>::WEAK_OFFSET, 4);
    assert_eq!(GcBox::<Node>::BORROW_OFFSET, 6);
    assert_eq!(GcBox::<Node>::VALUE_OFFSET, 8);
    assert_eq!(
        std::mem::size_of::<GcBox<Node>>(),
        8 + std::mem::size_of::<Node>()
    );
    assert_eq!(
        std::mem::size_of::<Gc<Node>>(),
        std::mem::size_of::<usize>()
    );
    assert_eq!(
        std::mem::size_of::<Option<Gc<Node>>>(),
        std::mem::size_of::<usize>()
    );
}

#[test]
fn alloc_free_and_trim() {
    let heap = new_heap();
    let objs: Vec<Gc<Node>> = (0..20_000).map(|i| heap.alloc_box(Node::new(i))).collect();
    assert_eq!(heap.live_objects(), 20_000);
    let chunks = heap.chunk_count();
    assert!(chunks > 1);
    assert_eq!(heap.stats().slab_bytes(), (chunks * CHUNK_BYTES) as u64);
    let mut seen = 0;
    heap.for_each_live(|_| seen += 1);
    assert_eq!(seen, 20_000);
    // Freed slots are reused before new chunks are mapped (most recently freed first).
    let last = Gc::as_ptr(&objs[19_999]);
    drop(objs);
    assert_eq!(heap.live_objects(), 0);
    let again = heap.alloc_box(Node::new(7));
    assert_eq!(Gc::as_ptr(&again), last);
    assert_eq!(heap.chunk_count(), chunks);
    // The chunk in use and one spare stay.
    heap.trim(1);
    assert_eq!(heap.chunk_count(), 2);
    assert_eq!(again.borrow().tag, 7);
    drop(again);
    heap.trim(1);
    assert_eq!(heap.chunk_count(), 1);
    assert_eq!(heap.release_unused(), CHUNK_BYTES);
    assert_eq!(heap.chunk_count(), 0);
}

#[test]
fn slot_classes_get_their_own_chunks() {
    let heap = new_heap();
    let plain = heap.alloc_box(Node::new(0));
    let p = heap.alloc(1);
    let tailed = unsafe {
        p.write(GcBox::new(Node::new(1)));
        Gc::from_raw(p)
    };
    assert_eq!(heap.chunk_count(), 2);
    let census = heap.census();
    assert_eq!(census[0].1, 1);
    assert_eq!(census[1].1, 1);
    assert_eq!(census[1].3, Node::SLOT_SIZES[1]);
    assert_eq!((p as usize) % CHUNK_BYTES, SLOTS_OFF);
    assert_ne!(
        Gc::as_ptr(&plain) as usize / CHUNK_BYTES,
        p as usize / CHUNK_BYTES
    );
    drop((plain, tailed));
    assert_eq!(heap.live_objects(), 0);
}

#[test]
fn weak_handles_upgrade_while_alive_and_free_the_slot_last() {
    let heap = new_heap();
    let a = heap.alloc_box(Node::new(1));
    let w = Gc::downgrade(&a);
    let w2 = w.clone();
    assert_eq!(w.strong_count(), 1);
    let up = w.upgrade().expect("alive");
    assert!(Gc::ptr_eq(&up, &a));
    drop(up);
    let slot = Gc::as_ptr(&a);
    drop(a);
    assert_eq!(heap.live_objects(), 0);
    assert!(w.upgrade().is_none());
    assert_eq!(w.strong_count(), 0);
    // The slot stays taken while weak handles remain.
    let b = heap.alloc_box(Node::new(2));
    assert_ne!(Gc::as_ptr(&b), slot);
    drop((w, w2));
    drop(b);
    let c = heap.alloc_box(Node::new(3));
    let d = heap.alloc_box(Node::new(4));
    assert!(Gc::as_ptr(&c) == slot || Gc::as_ptr(&d) == slot);
    assert!(WeakGc::<Node>::new().upgrade().is_none());
}

#[test]
fn borrow_flags_live_in_the_header() {
    let heap = new_heap();
    let a = heap.alloc_box(Node::new(1));
    {
        let r1 = a.borrow();
        let r2 = a.try_borrow().expect("shared borrows stack");
        assert_eq!(r1.tag + r2.tag, 2);
        assert!(a.try_borrow_mut().is_err());
    }
    {
        let mut m = a.borrow_mut();
        m.tag = 5;
        assert!(a.try_borrow().is_err());
        assert!(a.try_borrow_mut().is_err());
        assert!(unsafe { a.try_borrow_unguarded() }.is_err());
    }
    assert_eq!(a.borrow().tag, 5);
    assert!(a.try_borrow_mut().is_ok());
}

#[test]
fn counts_saturate_instead_of_wrapping() {
    let heap = new_heap();
    let a = heap.alloc_box(Node::new(1));
    a.strong.set(STRONG_STICKY - 1);
    let b = a.clone();
    assert_eq!(Gc::strong_count(&a), STRONG_STICKY as usize);
    let c = b.clone();
    drop((b, c));
    assert_eq!(Gc::strong_count(&a), STRONG_STICKY as usize);
    a.weak.set(WEAK_MASK - 1);
    let w = Gc::downgrade(&a);
    let w2 = w.clone();
    drop((w, w2));
    assert_eq!(a.weak.get() & WEAK_MASK, WEAK_MASK);
    // Immortal: dropping never frees it (its chunk is leaked with the heap).
    drop(a);
    assert_eq!(heap.live_objects(), 1);
}

#[test]
fn deep_chains_drop_in_bounded_stack() {
    let heap = new_heap();
    let drops = Rc::new(Cell::new(0));
    let mut head = heap.alloc_box(Node::counted(0, &drops));
    for i in 1..200_000 {
        let mut n = Node::counted(i, &drops);
        n.edges.push(E::Strong(head));
        head = heap.alloc_box(n);
    }
    assert_eq!(heap.live_objects(), 200_000);
    // A recursive teardown this deep would overflow the test thread's stack.
    drop(head);
    assert_eq!(heap.live_objects(), 0);
    assert_eq!(drops.get(), 200_000);
}

#[test]
fn flagged_box_dropping_to_one_calls_the_hook() {
    let heap = new_heap();
    let a = heap.alloc_box(Node::new(1));
    let b = a.clone();
    let c = a.clone();
    a.set_flag();
    assert!(a.flagged());
    let before = LAST_BUT_ONE_CALLS.with(Cell::get);
    drop(c);
    assert_eq!(LAST_BUT_ONE_CALLS.with(Cell::get), before);
    drop(b);
    assert_eq!(LAST_BUT_ONE_CALLS.with(Cell::get), before + 1);
    assert!(!a.flagged());
    drop(a);
    assert_eq!(heap.live_objects(), 0);
}

#[test]
fn absorb_moves_chunks_and_counts() {
    let a = new_heap();
    let b = new_heap();
    let objs: Vec<Gc<Node>> = (0..100).map(|i| b.alloc_box(Node::new(i))).collect();
    a.absorb(&b);
    assert_eq!(b.chunk_count(), 0);
    assert_eq!(b.live_objects(), 0);
    assert_eq!(a.live_objects(), 100);
    drop(objs);
    assert_eq!(a.live_objects(), 0);
    a.trim(1);
    assert_eq!(a.chunk_count(), 1);
}

struct TestState {
    heap: Heap<Node>,
    id: u32,
}

fn test_state(id: u32) -> Arc<TestState> {
    // SAFETY: the heap is placed in its `Arc` before it allocates.
    Arc::new(TestState {
        heap: unsafe { Heap::new() },
        id,
    })
}

crate::thread_state! {
    struct TestTls: TestState = test_state(0);
}

#[test]
fn thread_state_take_put_and_swap() {
    assert!(TestTls::alive());
    let first = TestTls::with(|s| s.id);
    assert_eq!(first, 0);
    let obj = TestTls::with(|s| s.heap.alloc_box(Node::new(1)));
    let mine = TestTls::take().expect("initialized");
    // A fresh state is created on next use.
    assert_eq!(TestTls::with(|s| s.heap.live_objects()), 0);
    assert!(TestTls::put(mine.clone()).is_some());
    assert_eq!(TestTls::with(|s| s.heap.live_objects()), 1);
    let prev = TestTls::swap(test_state(9));
    assert!(Arc::ptr_eq(&prev, &mine));
    assert_eq!(TestTls::with(|s| s.id), 9);
    TestTls::swap(prev);
    assert!(Arc::ptr_eq(&TestTls::handle(), &mine));
    drop(obj);
    assert_eq!(TestTls::with(|s| s.heap.live_objects()), 0);
}
