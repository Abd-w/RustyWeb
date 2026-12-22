//! Heap edges for cycle collection, visited in place: no handle is cloned and no property value
//! is materialized. `Object`'s [`GcPayload`] impl is here: what the shared collector
//! (`lumen_vm::collect`) traces and clears.
use super::{heap, Callable, Exotic, Gc, GcBox, JsPacked, Object, Property, Props, Value};
use lumen_vm::heap::{GcPayload, Visitor};
use std::mem::ManuallyDrop;

// SAFETY: `gc_internal` is the object's `GcScratch`; the slot sizes are the JS slot classes,
// each holding a whole `GcBox` and its tail (see `value::heap`).
unsafe impl GcPayload for Object {
    type HandleAlign = ();
    const SCRATCH_OFFSET: usize = std::mem::offset_of!(Object, gc_internal);
    const SLOT_SIZES: &'static [usize] = &heap::SLOT_SIZES;
    const SLOT_ALIGN: usize = heap::SLOT_ALIGN_ALL;
    const LAST_BUT_ONE: bool = true;

    /// The head edges (prototype, call behavior) at `from == 0`, then property slots
    /// `from..from + limit` (packed elements, then entries).
    #[inline]
    fn trace<V: Visitor<Self>>(&self, from: usize, limit: usize, v: &mut V) -> Option<usize> {
        if from == 0 {
            visit_object_head(self, v);
        }
        self.props.visit_object_refs(from, limit, &mut |c| v.strong(c))
    }

    fn clear(&mut self) {
        self.props.clear();
        self.proto = None;
        self.call = Callable::None;
        self.exotic = Exotic::None;
    }

    #[inline(always)]
    unsafe fn drop_in_box(this: *mut Self) -> bool {
        Object::drop_in_box(this)
    }

    unsafe fn last_but_one(this: *mut GcBox) {
        super::fn_pair_release(this)
    }
}

/// Visit the edges an object holds outside its property map: its prototype and the objects its
/// call behavior references.
fn visit_object_head<V: Visitor<Object>>(object: &Object, v: &mut V) {
    if let Some(proto) = &object.proto {
        v.strong(proto);
    }
    match &object.call {
        Callable::Bound(bound) => {
            v.strong(&bound.target);
            if let Value::Obj(object) = &bound.this {
                v.strong(object);
            }
            for argument in &bound.args {
                if let Value::Obj(object) = argument {
                    v.strong(object);
                }
            }
        }
        // A promise's result and pending reactions are heap edges (its suspended coroutine, if
        // any, is not traced: what it holds counts as external, i.e. roots).
        Callable::Promise(slot) => slot.visit_object_refs(&mut |c| v.strong(c)),
        // The pair shares one cell holding a single reference: only the resolve function counts
        // it, so the count never exceeds the promise's real reference count. Either function
        // keeps the promise reachable, though: a live reject function must not leave it
        // unmarked because its resolve function died in a cycle.
        Callable::Resolver(cell, resolve) => {
            if let Value::Obj(object) = &cell.promise {
                if *resolve {
                    v.strong(object);
                } else {
                    v.reach(object);
                }
            }
        }
        _ => {}
    }
}

/// Every counted edge of `object` (what the collector's count phase sees). The caller must not
/// mutate it meanwhile.
#[cfg(test)]
pub(crate) fn visit_object_refs(object: &Object, f: &mut impl FnMut(&Gc)) {
    struct Counted<F>(F);
    impl<F: FnMut(&Gc)> Visitor<Object> for Counted<F> {
        fn strong(&mut self, target: &GcBox) {
            (self.0)(&ManuallyDrop::new(unsafe { Gc::from_raw(target) }));
        }
        fn weak(&mut self, target: &GcBox) {
            self.strong(target);
        }
        fn guarded(&mut self, target: &GcBox, _guard: &GcBox) {
            self.strong(target);
        }
        fn reach(&mut self, _target: &GcBox) {}
    }
    object.trace(0, usize::MAX, &mut Counted(f));
}

impl Props {
    /// Visit the objects held by property slots `from..from + limit`, in the order `values`
    /// yields them (packed elements, then entries). Returns where to resume, or `None` once
    /// every slot has been visited, so a huge array is walked in bounded steps.
    pub(crate) fn visit_object_refs(
        &self,
        from: usize,
        limit: usize,
        f: &mut impl FnMut(&Gc),
    ) -> Option<usize> {
        let packed = self.elems.packed_ref().unwrap_or(&[]);
        // A shared block's references belong to the block, not to each map sharing it: counting
        // them per map would overstate the edges into the (realm-owned) objects they name.
        let entries = if self.entries.is_shared() {
            &[]
        } else {
            &self.entries[..]
        };
        let total = packed.len() + entries.len();
        let end = total.min(from.saturating_add(limit));
        for i in from..end {
            if let Some(i) = i.checked_sub(packed.len()) {
                entries[i].visit_object_refs(f);
            } else if let Some(p) = packed[i].obj_ptr() {
                // SAFETY: a packed object word is a live handle; it is only borrowed.
                f(&ManuallyDrop::new(unsafe { Gc::from_raw(p) }));
            }
        }
        (end < total).then_some(end)
    }

    /// The objects that a shared entry block names, which [`Self::visit_object_refs`] skips.
    pub(crate) fn visit_shared_refs(&self, f: &mut impl FnMut(&Gc)) {
        if self.entries.is_shared() {
            self.entries.iter().for_each(|p| p.visit_object_refs(f));
        }
    }
}

impl Props {
    /// Every own property slot, for a heap snapshot: packed elements by index, then the keyed
    /// entries (named keys in slot order, then the element region, keyed by index strings).
    pub(crate) fn visit_snapshot_slots(
        &self,
        f: &mut impl FnMut(Result<u32, std::rc::Rc<str>>, &Property),
    ) {
        if let Some(packed) = self.elems.packed_ref() {
            for (i, w) in packed.iter().enumerate() {
                if !w.is_hole() {
                    f(Ok(i as u32), &super::PropRef::elem(w));
                }
            }
        }
        for (k, p) in self.iter() {
            f(Err(k), p);
        }
    }
}

impl Property {
    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.packed.tag() == super::PACK_EMPTY
    }

    pub(crate) fn visit_object_refs(&self, f: &mut impl FnMut(&Gc)) {
        if let Some(p) = self.packed.obj_ptr() {
            // SAFETY: a packed object word is a live handle; it is only borrowed.
            f(&ManuallyDrop::new(unsafe { Gc::from_raw(p) }));
        }
        if let Some(Value::Obj(object)) = self.getter() {
            f(object);
        }
        if let Some(Value::Obj(object)) = self.setter() {
            f(object);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::value::Object;
    use std::rc::Rc;

    fn property_refs(property: &Property) -> Vec<Gc> {
        let mut refs = Vec::new();
        property.visit_object_refs(&mut |g| refs.push(g.clone()));
        refs
    }

    fn object_refs(object: &Gc) -> Vec<Gc> {
        let mut refs = Vec::new();
        visit_object_refs(&object.borrow(), &mut |g| refs.push(g.clone()));
        refs
    }

    #[test]
    fn scalar_payloads_have_no_edges_and_only_empty_is_a_hole() {
        let values = [
            Value::Undefined,
            Value::Empty,
            Value::Null,
            Value::Bool(true),
            Value::Num(f64::NAN),
            Value::Num(f64::NEG_INFINITY),
            Value::BigInt(42i64.into()),
            Value::Str("text".into()),
            Value::Sym(Rc::new(crate::value::SymbolData {
                id: 123,
                description: None,
            })),
        ];
        for value in values {
            let empty = matches!(value, Value::Empty);
            let property = Property::plain(value);
            assert!(property_refs(&property).is_empty());
            assert_eq!(property.is_empty(), empty);
        }
    }

    #[test]
    fn counts_accessor_storage_even_without_accessor_flag() {
        let target = Object::new(None);
        let mut property = Property::plain(Value::Obj(target.clone()));
        property.set_getter(Some(Value::Obj(target.clone())));
        property.set_setter(Some(Value::Obj(target.clone())));
        assert!(!property.accessor());
        let before = Gc::strong_count(&target);
        let mut refs = property_refs(&property);
        assert_eq!(refs.len(), 3);
        assert!(refs.iter().all(|edge| Gc::ptr_eq(edge, &target)));
        assert_eq!(Gc::strong_count(&target), before + 3);
        refs.clear();
        assert_eq!(Gc::strong_count(&target), before);
    }

    #[test]
    fn preserves_duplicate_edges_and_releases_source_borrow() {
        let object = Object::new(None);
        let target = Object::new(None);
        {
            let mut source = object.borrow_mut();
            source.proto = Some(target.clone());
            source.props.insert(
                "self",
                Property::data(Value::Obj(object.clone()), true, true, true),
            );
            source.props.insert(
                "data",
                Property::data(Value::Obj(target.clone()), true, true, true),
            );
            source.props.insert(
                "accessor",
                Property::accessor_prop(
                    Some(Value::Obj(target.clone())),
                    Some(Value::Obj(target.clone())),
                    true,
                    true,
                ),
            );
            source.props.insert(
                "text",
                Property::data(Value::Str("ignored".into()), true, true, true),
            );
            source.props.insert(
                "number",
                Property::data(Value::Num(f64::NAN), true, true, true),
            );
        }
        let before = Gc::strong_count(&target);
        let mut refs = object_refs(&object);
        assert_eq!(refs.len(), 5);
        assert_eq!(
            refs.iter()
                .filter(|value| Gc::ptr_eq(value, &target))
                .count(),
            4
        );
        assert_eq!(Gc::strong_count(&target), before + 4);
        for value in &refs {
            drop(value.borrow_mut());
        }
        refs.clear();
        assert_eq!(Gc::strong_count(&target), before);
        object.borrow_mut().props.remove("self");
    }
}
