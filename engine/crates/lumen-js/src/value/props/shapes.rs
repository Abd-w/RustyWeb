//! JS object shapes: the property-key policy for `lumen_vm::table`'s generic shapes (interned
//! `Rc<str>` keys, `length` / `prototype` as the memoized special keys, each key's shared string
//! value), the per-heap shape table, prototype epochs, and common property keys.
use lumen_vm::table::ShapeKeys;
use std::mem::ManuallyDrop;
use std::rc::Rc;

pub(super) use lumen_vm::table::shapes::{OWNED_THRESHOLD, SHAPE_EMPTY};
pub use lumen_vm::table::ShapeTableCensus;

/// `Shape::special` index of the `length` key's slot (read by compiled code).
pub(super) const LENGTH: usize = 0;
/// `Shape::special` index of the `prototype` key's slot.
pub(super) const PROTOTYPE: usize = 1;

/// The JS property-key policy (see [`ShapeKeys`]).
pub(crate) struct JsKeys;

impl ShapeKeys for JsKeys {
    type Key = Rc<str>;
    type Ref = str;
    /// The string value handed out for an interned key (by key address), shared by every
    /// enumeration of it instead of one copy per object.
    type Side = crate::fasthash::FastMap<usize, crate::lstr::LStr>;

    #[inline(always)]
    fn special(key: &str) -> Option<usize> {
        // `length` and `prototype` are the hottest keys in array-heavy / allocation-heavy code
        // (every push/pop/length read; every `new`).
        if key == "length" {
            Some(LENGTH)
        } else if key == "prototype" {
            Some(PROTOTYPE)
        } else {
            None
        }
    }

    #[inline]
    fn hash(key: &str) -> u64 {
        crate::fasthash::hash_bytes(key.as_bytes())
    }

    /// Pointer-equal (interned) or equal.
    #[inline(always)]
    fn key_eq(k: &Rc<str>, key: &str) -> bool {
        (k.as_ptr() == key.as_ptr() && k.len() == key.len()) || &**k == key
    }

    fn make(key: &str) -> Rc<str> {
        Rc::from(key)
    }

    fn placeholder() -> Rc<str> {
        Rc::from("")
    }

    fn referenced_elsewhere(k: &Rc<str>) -> bool {
        Rc::strong_count(k) > 1
    }

    fn evict(side: &mut Self::Side, k: &Rc<str>) {
        side.remove(&(k.as_ptr() as usize));
    }
}

pub(crate) type Shape = lumen_vm::table::Shape<JsKeys>;

/// The property-creation epoch (see [`Props::proto_flag`]): bumped whenever a marked prototype
/// mutates structurally, its `[[SetPrototypeOf]]` succeeds, or a `defineProperty` rewrites its
/// attributes — every event that could shadow a creation IC's "the chain has no setter /
/// non-writable / own copy of this name" proof. Process-global and atomic, NOT thread-local:
/// generator/async bodies run JS on pooled worker threads sharing the same `Interp` (one thread
/// at a time via channel handoff, which also orders these accesses), so a bump from a worker
/// must be visible to caches validated on the main thread. Starts at 1; saturates at `u32::MAX`,
/// which no cache hit accepts — after ~4e9 invalidations the creation ICs simply turn off
/// instead of ABA-cycling.
static PROTO_EPOCH: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);

/// The current creation-IC epoch. `u32::MAX` = permanently invalidated (see [`PROTO_EPOCH`]).
#[inline]
pub(crate) fn proto_epoch() -> u32 {
    PROTO_EPOCH.load(std::sync::atomic::Ordering::Relaxed)
}

/// Invalidate every property-creation inline cache (see [`PROTO_EPOCH`]).
pub(crate) fn bump_proto_epoch() {
    let _ = PROTO_EPOCH.try_update(
        std::sync::atomic::Ordering::Relaxed,
        std::sync::atomic::Ordering::Relaxed,
        |v| Some(v.saturating_add(1)),
    );
}

/// The per-heap shape transition tree (see [`lumen_vm::table::ShapeTable`]) plus the JS shapes
/// every array starts from.
///
/// Lives in the [`crate::value::GcState`] shared by a driver thread and the coroutine workers that
/// run its generator bodies: objects flow between those threads, and a worker looking up a key on
/// an object the driver built must find its shape here.
pub(crate) struct ShapeTable {
    tree: lumen_vm::table::ShapeTable<JsKeys>,
    /// Shape reached by adding the intrinsic `"length"` key to an empty map. Array literals
    /// create this same one-property named map constantly.
    array_length: Option<Rc<Shape>>,
    /// `{length, index, input, groups}`: the `RegExp.prototype.exec` match array's named map.
    exec_result: Option<Rc<Shape>>,
}

impl ShapeTable {
    pub(crate) fn new() -> ShapeTable {
        ShapeTable {
            tree: lumen_vm::table::ShapeTable::new(),
            array_length: None,
            exec_result: None,
        }
    }
}

fn with_shapes<R>(f: impl FnOnce(&mut ShapeTable) -> R) -> R {
    crate::value::with_gc_state(|state| f(&mut state.shapes.borrow_mut()))
}

/// The interned key for `key`'s content.
pub(crate) fn intern_key(key: &str) -> Rc<str> {
    with_shapes(|t| t.tree.intern(key))
}

/// The string value for property key `key`: one shared string per interned key.
pub(crate) fn key_value(key: &Rc<str>) -> crate::lstr::LStr {
    with_shapes(|t| {
        let ptr = key.as_ptr() as usize;
        if let Some(v) = t.tree.side().get(&ptr) {
            return v.clone();
        }
        let v = crate::lstr::LStr::from(&**key);
        if t.tree.interned(key).is_some_and(|k| Rc::ptr_eq(k, key)) {
            t.tree.side_mut().insert(ptr, v.clone());
        }
        v
    })
}

/// Whether `key` already has a transition out of shape `parent` (so `parent` lacks it).
fn has_transition(parent: u32, key: &str) -> bool {
    with_shapes(|t| t.tree.has_transition(parent, key))
}

/// [`Shape::find_for_insert`], proving absence through this heap's transitions.
#[inline]
pub(super) fn find_for_insert(shape: &Shape, key: &str) -> Option<u32> {
    shape.find_for_insert(key, has_transition)
}

/// The child shape reached by adding `key` to shared shape `parent` (memoized so it is shared).
/// `None` parent = the empty shape. `None` result: `parent` has too many transitions (see
/// [`lumen_vm::table::shapes::MAX_TRANSITIONS`]) and the object should detach to an owned shape.
pub(super) fn shape_transition(parent: Option<&Rc<Shape>>, key: &str) -> Option<Rc<Shape>> {
    with_shapes(|t| t.tree.transition_from(parent, key))
}

/// The shared shape with id `id` as its `Rc` handle word and key count, for compiled code that
/// switches an object to it. The shape is pinned: the code embeds the handle, so the table must
/// keep it for the heap's lifetime. `None` for an owned or reclaimed id.
#[cfg(any(feature = "jit", test))]
pub(crate) fn jit_shared_shape(id: u32) -> Option<(usize, u32)> {
    with_shapes(|t| {
        let s = t.tree.pin(id)?;
        Some((unsafe { *(s as *const Rc<Shape> as *const usize) }, s.len() as u32))
    })
}

/// The address of the creation-IC epoch (a `u32`, see [`PROTO_EPOCH`]), for compiled code.
#[cfg(feature = "jit")]
pub(crate) fn proto_epoch_addr() -> usize {
    PROTO_EPOCH.as_ptr() as usize
}

/// The shared shape with id `id` (a creation IC's recorded child), or `None` once it has been
/// reclaimed. The fills that record ids only ever record shared ones.
pub(super) fn shape_by_id(id: u32) -> Option<Rc<Shape>> {
    with_shapes(|t| t.tree.by_id(id).cloned())
}

/// A fresh owned shape holding `keys` (the object detaches from the tree).
pub(super) fn shape_owned_from(keys: Option<&Shape>) -> Rc<Shape> {
    with_shapes(|t| t.tree.owned_from(keys))
}

/// A fresh id for an owned shape that just mutated structurally.
pub(super) fn fresh_owned_id() -> u32 {
    with_shapes(|t| t.tree.fresh_owned_id())
}

/// The `{length}` shape every array's named map starts from.
pub(in crate::value) fn array_length_shape() -> Rc<Shape> {
    with_shapes(|t| {
        if let Some(s) = &t.array_length {
            return s.clone();
        }
        let empty = t.tree.root();
        let s = t.tree.transition(&empty, "length", false).expect("uncapped");
        t.array_length = Some(s.clone());
        s
    })
}

/// The `{length, index, input, groups}` shape of a `RegExp.prototype.exec` match array (the
/// array's own `length`, then the three data properties RegExpBuiltinExec creates in order).
pub(super) fn exec_result_shape() -> Rc<Shape> {
    let s = array_length_shape();
    with_shapes(|t| {
        if let Some(s) = &t.exec_result {
            return s.clone();
        }
        let mut s = s;
        for key in ["index", "input", "groups"] {
            s = t.tree.transition(&s, key, false).expect("uncapped");
        }
        t.exec_result = Some(s.clone());
        s
    })
}

/// Shared-shape table sizes for the heap census (`LUMEN_HEAP_CENSUS`).
pub(crate) fn shape_table_census() -> ShapeTableCensus {
    with_shapes(|t| t.tree.census())
}

thread_local! {
    /// Interned key strings for small array indices — every dense array element key "0".."63"
    /// shares one allocation per thread instead of allocating per element.
    ///
    /// Never dropped: when the worker thread of a coroutine ends, its driver can be using them.
    static INDEX_KEYS: ManuallyDrop<Vec<Rc<str>>> =
        ManuallyDrop::new((0..64).map(|i| Rc::from(i.to_string().as_str())).collect());
    /// Interned keys for the properties every function object carries — closure creation in a
    /// hot loop would otherwise allocate each key string per closure.
    static FN_KEYS: ManuallyDrop<[Rc<str>; 4]> =
        ManuallyDrop::new(["length", "name", "prototype", "constructor"].map(Rc::from));
}

/// The property key for array index `n`, interned for small `n`.
pub(crate) fn index_key(n: usize) -> Rc<str> {
    if n < 64 {
        INDEX_KEYS.with(|k| k[n].clone())
    } else {
        Rc::from(n.to_string().as_str())
    }
}

/// Interned `"length"` / `"name"` / `"prototype"` / `"constructor"` keys (see `FN_KEYS`).
pub(crate) fn fn_key(i: usize) -> Rc<str> {
    FN_KEYS.with(|k| k[i].clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use lumen_vm::table::shapes::MAX_TRANSITIONS;

    fn sweep() {
        with_shapes(|t| t.tree.sweep());
    }

    #[test]
    fn unreferenced_shapes_are_reclaimed_and_their_ids_never_reused() {
        std::thread::spawn(|| {
            let key = "reclaim_probe";
            let parent = shape_transition(None, key).unwrap();
            let child = shape_transition(Some(&parent), "second").unwrap();
            let (pid, cid) = (parent.id, child.id);
            drop(parent);
            sweep();
            assert!(shape_by_id(pid).is_some(), "a live child keeps its parent");
            drop(child);
            sweep();
            assert!(shape_by_id(cid).is_none() && shape_by_id(pid).is_none());
            let again = shape_transition(None, key).unwrap();
            assert!(again.id > cid, "a reclaimed id is not handed out again");
            // Compiled code embeds a pinned shape's handle: it outlives every other reference.
            let id = again.id;
            assert!(jit_shared_shape(id).is_some());
            drop(again);
            sweep();
            assert!(shape_by_id(id).is_some());
            assert!(array_length_shape().id == exec_result_shape().chain().last().unwrap().0.id);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn a_shape_mints_at_most_max_transitions_children() {
        std::thread::spawn(|| {
            let parent = shape_transition(None, "cap_probe").unwrap();
            let held: Vec<_> = (0..MAX_TRANSITIONS)
                .map(|i| shape_transition(Some(&parent), &format!("c{i}")).unwrap())
                .collect();
            assert!(shape_transition(Some(&parent), "one_more").is_none());
            // Existing transitions still resolve.
            assert!(Rc::ptr_eq(
                &shape_transition(Some(&parent), "c0").unwrap(),
                &held[0]
            ));
            drop(held);
            sweep();
            assert!(shape_transition(Some(&parent), "one_more").is_some());
        })
        .join()
        .unwrap();
    }

    #[test]
    fn equal_keys_share_one_allocation_and_unreferenced_ones_are_swept() {
        std::thread::spawn(|| {
            let a = intern_key("intern_probe");
            let b = intern_key(&(String::from("intern_") + "probe"));
            assert!(Rc::ptr_eq(&a, &b));
            let shape = shape_transition(None, "intern_probe_shape").unwrap();
            assert!(Rc::ptr_eq(
                shape.last_key().unwrap(),
                &intern_key("intern_probe_shape")
            ));
            let before = with_shapes(|t| t.tree.interned_len());
            for i in 0..100 {
                intern_key(&format!("transient_{i}"));
            }
            assert_eq!(with_shapes(|t| t.tree.interned_len()), before + 100);
            with_shapes(|t| t.tree.sweep_keys());
            assert_eq!(with_shapes(|t| t.tree.interned_len()), before);
            assert!(Rc::ptr_eq(&a, &intern_key("intern_probe")));
            assert!(Rc::ptr_eq(shape.last_key().unwrap(), &intern_key("intern_probe_shape")));
        })
        .join()
        .unwrap();
    }

    #[test]
    fn a_keys_string_value_is_shared_until_the_key_goes() {
        std::thread::spawn(|| {
            let k = intern_key("value_probe");
            let (v1, v2) = (key_value(&k), key_value(&k));
            assert!(crate::lstr::LStr::ptr_eq(&v1, &v2) && &*v1 == "value_probe");
            let loose: Rc<str> = Rc::from("value_probe");
            assert!(!crate::lstr::LStr::ptr_eq(&key_value(&loose), &v1));
            drop(k);
            with_shapes(|t| t.tree.sweep_keys());
            assert_eq!(with_shapes(|t| t.tree.side().len()), 0);
            assert_eq!(&*v1, "value_probe");
        })
        .join()
        .unwrap();
    }
}
