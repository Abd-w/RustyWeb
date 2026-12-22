use super::*;
use crate::heap::tests::{new_heap, Node, E};
use std::cell::Cell;
use std::rc::Rc;

fn link(from: &Gc<Node>, e: E) {
    from.borrow_mut().edges.push(e);
}

#[test]
fn unreachable_cycle_is_freed() {
    let heap = new_heap();
    let drops = Rc::new(Cell::new(0));
    let a = heap.alloc_box(Node::counted(1, &drops));
    let b = heap.alloc_box(Node::counted(2, &drops));
    link(&a, E::Strong(b.clone()));
    link(&b, E::Strong(a.clone()));
    let self_loop = heap.alloc_box(Node::counted(3, &drops));
    link(&self_loop, E::Strong(self_loop.clone()));
    drop((a, b, self_loop));
    assert_eq!(heap.live_objects(), 3);
    let stats = collect(&heap, &mut NoHost);
    assert_eq!(
        stats,
        Stats {
            marked: 0,
            garbage: 3,
            resurrected: 0,
            retained: 0
        }
    );
    assert_eq!(heap.live_objects(), 0);
    assert_eq!(drops.get(), 3);
}

#[test]
fn external_holder_keeps_cycle_and_what_it_reaches() {
    let heap = new_heap();
    let a = heap.alloc_box(Node::new(1));
    let b = heap.alloc_box(Node::new(2));
    let leaf = heap.alloc_box(Node::new(3));
    link(&a, E::Strong(b.clone()));
    link(&b, E::Strong(a.clone()));
    link(&b, E::Strong(leaf.clone()));
    drop((b, leaf));
    let stats = collect(&heap, &mut NoHost);
    assert_eq!(stats.marked, 3);
    assert_eq!(stats.garbage, 0);
    assert_eq!(heap.live_objects(), 3);
    // Scratch is left clean: a second collection sees the same graph.
    assert_eq!(collect(&heap, &mut NoHost).marked, 3);
    a.borrow_mut().edges.clear();
    drop(a);
    assert_eq!(heap.live_objects(), 0);
}

#[test]
fn wide_payloads_are_marked_in_steps() {
    let heap = new_heap();
    let hub = heap.alloc_box(Node::new(0));
    for i in 0..5 * MARK_STEP as u32 {
        let leaf = heap.alloc_box(Node::new(i));
        link(&leaf, E::Strong(hub.clone()));
        link(&hub, E::Strong(leaf));
    }
    let n = heap.live_objects() as usize;
    let stats = collect(&heap, &mut NoHost);
    assert_eq!((stats.marked, stats.garbage), (n, 0));
    drop(hub);
    let stats = collect(&heap, &mut NoHost);
    assert_eq!((stats.marked, stats.garbage), (0, n));
    assert_eq!(heap.live_objects(), 0);
}

#[test]
fn weak_edge_never_keeps_its_target() {
    let heap = new_heap();
    let holder = heap.alloc_box(Node::new(1));
    let target = heap.alloc_box(Node::new(2));
    link(&target, E::Strong(target.clone()));
    link(&holder, E::Weak(target.clone()));
    drop(target);
    let stats = collect(&heap, &mut NoHost);
    assert_eq!(stats.garbage, 1);
    assert!(
        holder.borrow().edges.is_empty(),
        "the holder dropped its dead weak entry"
    );
    assert_eq!(heap.live_objects(), 1);
    // A weak target with an external holder stays, and so does the entry.
    let kept = heap.alloc_box(Node::new(3));
    link(&holder, E::Weak(kept.clone()));
    assert_eq!(collect(&heap, &mut NoHost).garbage, 0);
    assert_eq!(holder.borrow().edges.len(), 1);
}

#[test]
fn guarded_edge_follows_its_guard() {
    // Table `t` (held) maps key `k` -> value `v` (guarded by `k`); `v` refers back to `k`.
    let heap = new_heap();
    let t = heap.alloc_box(Node::new(0));
    let k = heap.alloc_box(Node::new(1));
    let v = heap.alloc_box(Node::new(2));
    link(&v, E::Strong(k.clone()));
    link(&t, E::Weak(k.clone()));
    link(&t, E::Guarded(v.clone(), Gc::as_ptr(&k)));
    drop(v);
    // Rooting the key from outside keeps the value.
    let stats = collect(&heap, &mut NoHost);
    assert_eq!((stats.marked, stats.garbage), (3, 0));
    assert_eq!(t.borrow().edges.len(), 2);
    drop(k);
    let stats = collect(&heap, &mut NoHost);
    assert_eq!((stats.marked, stats.garbage), (1, 2));
    assert!(t.borrow().edges.is_empty());
    assert_eq!(heap.live_objects(), 1);
}

#[test]
fn guarded_edge_resolves_once_the_guard_is_marked_later() {
    // `t` holds `v` guarded by `k`; `k` is reachable only through a chain traced after `t`.
    let heap = new_heap();
    let root = heap.alloc_box(Node::new(0));
    let t = heap.alloc_box(Node::new(1));
    let mid = heap.alloc_box(Node::new(2));
    let k = heap.alloc_box(Node::new(3));
    let v = heap.alloc_box(Node::new(4));
    link(&t, E::Guarded(v.clone(), Gc::as_ptr(&k)));
    link(&mid, E::Strong(k.clone()));
    // The mark stack is LIFO: `t` is traced before `mid`, so its guard is not marked yet.
    link(&root, E::Strong(mid.clone()));
    link(&root, E::Strong(t.clone()));
    drop((t, mid, k, v));
    let stats = collect(&heap, &mut NoHost);
    assert_eq!((stats.marked, stats.garbage), (5, 0));
}

#[test]
fn reach_edge_keeps_without_counting() {
    // `r1` holds the counted reference to `p`, `p` refers back to `r1`; `r2` (held) shares
    // `r1`'s reference and reaches `p` without counting.
    let heap = new_heap();
    let r1 = heap.alloc_box(Node::new(1));
    let p = heap.alloc_box(Node::new(2));
    let r2 = heap.alloc_box(Node::new(3));
    link(&r1, E::Strong(p.clone()));
    link(&p, E::Strong(r1.clone()));
    link(&r2, E::Reach(Gc::as_ptr(&p)));
    drop((r1, p));
    assert_eq!(collect(&heap, &mut NoHost).garbage, 0);
    r2.borrow_mut().edges.clear();
    assert_eq!(collect(&heap, &mut NoHost).garbage, 2);
    assert_eq!(heap.live_objects(), 1);
}

/// A host whose finalizer stores the first garbage object with tag 1 in a slot of its own.
struct Resurrect {
    slot: Option<Gc<Node>>,
    finalized: usize,
    evicted: usize,
}

impl CollectHost<Node> for Resurrect {
    const FINALIZES: bool = true;
    fn finalize(&mut self, garbage: &[Gc<Node>]) -> bool {
        self.finalized += garbage.len();
        self.slot = garbage.iter().find(|g| g.borrow().tag == 1).cloned();
        true
    }
    fn evict(&mut self, _node: &Gc<Node>) {
        self.evicted += 1;
    }
}

#[test]
fn finalizer_resurrection_keeps_what_it_reaches() {
    let heap = new_heap();
    let drops = Rc::new(Cell::new(0));
    // 1 <-> 2 is the resurrected cycle, 2 -> 3 reached from it; 4 <-> 5 stays garbage.
    let n: Vec<Gc<Node>> = (1..=5)
        .map(|i| heap.alloc_box(Node::counted(i, &drops)))
        .collect();
    link(&n[0], E::Strong(n[1].clone()));
    link(&n[1], E::Strong(n[0].clone()));
    link(&n[1], E::Strong(n[2].clone()));
    link(&n[3], E::Strong(n[4].clone()));
    link(&n[4], E::Strong(n[3].clone()));
    drop(n);
    let mut host = Resurrect {
        slot: None,
        finalized: 0,
        evicted: 0,
    };
    let stats = collect(&heap, &mut host);
    assert_eq!(
        stats,
        Stats {
            marked: 0,
            garbage: 2,
            resurrected: 3,
            retained: 0
        }
    );
    assert_eq!((host.finalized, host.evicted), (5, 2));
    assert_eq!(drops.get(), 2);
    assert_eq!(heap.live_objects(), 3);
    let one = host.slot.take().expect("resurrected");
    assert_eq!(
        one.borrow().edges.len(),
        1,
        "a resurrected object is not cleared"
    );
    // Scratch was reset for the next collection: the resurrected cycle is rooted by `one`.
    let mut host = Resurrect {
        slot: None,
        finalized: 0,
        evicted: 0,
    };
    let stats = collect(&heap, &mut host);
    assert_eq!((stats.marked, stats.garbage), (3, 0));
    drop(one);
    let mut quiet = NoHost;
    assert_eq!(collect(&heap, &mut quiet).garbage, 3);
    assert_eq!(heap.live_objects(), 0);
}

/// A host with a side table of extra edges and roots, evicted by address.
struct SideTable {
    /// `(holder address, target)`: an edge of `holder` the payload does not report.
    edges: Vec<(usize, Gc<Node>)>,
    evicted: Vec<usize>,
}

impl CollectHost<Node> for SideTable {
    fn extra_edges(&mut self, c: &mut Counter<Node>) {
        for (_, t) in &self.edges {
            c.edge(t);
        }
    }
    fn trace_node(&mut self, node: &Gc<Node>, m: &mut Marker<Node>) {
        let addr = Gc::as_ptr(node) as usize;
        for (h, t) in &self.edges {
            if *h == addr {
                m.mark(t);
            }
        }
    }
    fn evict(&mut self, node: &Gc<Node>) {
        let addr = Gc::as_ptr(node) as usize;
        self.evicted.push(addr);
        self.edges.retain(|(h, _)| *h != addr);
    }
}

#[test]
fn host_side_table_edges_are_internal() {
    let heap = new_heap();
    let a = heap.alloc_box(Node::new(1));
    let b = heap.alloc_box(Node::new(2));
    link(&b, E::Strong(a.clone()));
    let mut host = SideTable {
        edges: vec![(Gc::as_ptr(&a) as usize, b.clone())],
        evicted: Vec::new(),
    };
    drop(b);
    // `a` held: its side-table edge keeps `b`.
    assert_eq!(collect(&heap, &mut host).garbage, 0);
    let addr = Gc::as_ptr(&a) as usize;
    drop(a);
    // The cycle runs through the side table: both go, and the entry is evicted.
    assert_eq!(collect(&heap, &mut host).garbage, 2);
    assert!(host.evicted.contains(&addr));
    assert!(host.edges.is_empty());
    assert_eq!(heap.live_objects(), 0);
}

/// A host that resurrects like [`Resurrect`] and keeps the garbage with tag 4.
struct ResurrectRetain {
    inner: Resurrect,
    kept: Vec<Gc<Node>>,
}

impl CollectHost<Node> for ResurrectRetain {
    const FINALIZES: bool = true;
    fn finalize(&mut self, garbage: &[Gc<Node>]) -> bool {
        self.inner.finalize(garbage)
    }
    fn retain(&mut self, garbage: &mut Vec<Gc<Node>>) {
        let (kept, rest): (Vec<_>, Vec<_>) =
            garbage.drain(..).partition(|g| g.borrow().tag == 4);
        self.kept = kept;
        *garbage = rest;
    }
}

#[test]
fn set_collection_sees_only_the_set() {
    let heap = new_heap();
    let drops = Rc::new(Cell::new(0));
    let n: Vec<Gc<Node>> = (1..=7)
        .map(|i| heap.alloc_box(Node::counted(i, &drops)))
        .collect();
    // In the set: 1 <-> 2 -> 3 (resurrected by the finalizer), 4 <-> 5 (4 retained), and 7,
    // held from outside by the self-cycle 6, which the collection never looks at.
    link(&n[0], E::Strong(n[1].clone()));
    link(&n[1], E::Strong(n[0].clone()));
    link(&n[1], E::Strong(n[2].clone()));
    link(&n[3], E::Strong(n[4].clone()));
    link(&n[4], E::Strong(n[3].clone()));
    link(&n[5], E::Strong(n[5].clone()));
    link(&n[5], E::Strong(n[6].clone()));
    let mut set: Vec<Gc<Node>> = n.iter().filter(|g| g.borrow().tag != 6).cloned().collect();
    let outside = Gc::as_ptr(&n[5]);
    drop(n);
    let mut host = ResurrectRetain {
        inner: Resurrect {
            slot: None,
            finalized: 0,
            evicted: 0,
        },
        kept: Vec::new(),
    };
    let stats = collect_set(&heap, &mut set, &mut host);
    assert_eq!(
        stats,
        Stats {
            marked: 1,
            garbage: 1,
            resurrected: 3,
            retained: 1
        }
    );
    assert_eq!(set.iter().map(|g| g.borrow().tag).collect::<Vec<_>>(), [7, 1, 2, 3]);
    assert_eq!(host.inner.finalized, 5);
    assert_eq!(host.kept[0].borrow().edges.len(), 1, "retained garbage is not cleared");
    // 5 was cleared, but the retained 4 still holds it.
    assert_eq!(drops.get(), 0);
    assert!(unsafe { (*outside).gc_refs() == 0 && !(*outside).gc_marked() });
    for g in &set {
        assert!(g.gc_refs() == 0 && !g.gc_marked() && !g.gc_in_set());
    }
    drop(set);
    host.inner.slot = None;
    host.kept.clear();
    assert_eq!(drops.get(), 2);
    let stats = collect(&heap, &mut NoHost);
    assert_eq!(stats.garbage, 5);
    assert_eq!(heap.live_objects(), 0);
    assert_eq!(drops.get(), 7);
}
