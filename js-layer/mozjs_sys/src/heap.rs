//! Freeing what neither the engine nor Servo can reach any more.
//!
//! A cell holds a counted reference to its object, and the engine's collector is told that such a
//! reference keeps nothing by itself. What Servo needs, it says in SpiderMonkey's way: lists of
//! roots on its stack, functions that trace the rest of its roots, and for each object the trace
//! function of its class. An object that is reached through none of these, nor in the engine, is
//! freed together with its cell, after its class's finalizer has run.
//!
//! Nothing ever moves, so writes need no barriers.

use std::cell::Cell;

use lumen_js::embed::{HostHeap, Value};

use crate::api;
use crate::cells::{class_of, realm_of, string_cell, ObjectCell, RealmCell};
use crate::context::Cx;
use crate::jsapi::{jsid, JSObject, JSString, JSTracer, JS};
use crate::jsgc::{CustomAutoRooterVFTable, RootedBase, RootedVFTable};

thread_local! {
    /// Whether a collection is running on this thread.
    static COLLECTING: Cell<bool> = const { Cell::new(false) };
}

pub fn is_collecting() -> bool {
    COLLECTING.with(Cell::get)
}

/// What `*mut JSTracer` points to while Servo traces.
#[repr(C)]
struct Tracer<'a> {
    base: JSTracer,
    visit: &'a mut dyn FnMut(&Value),
}

impl<'a> Tracer<'a> {
    fn new(visit: &'a mut dyn FnMut(&Value)) -> Tracer<'a> {
        // SAFETY: null pointers, and zero is a variant of each enum. Servo only passes it on.
        Tracer { base: unsafe { std::mem::zeroed() }, visit }
    }

    fn raw(&mut self) -> *mut JSTracer {
        self as *mut Tracer as *mut JSTracer
    }
}

/// Servo holds `object`, which may be null.
pub unsafe fn trace_object(tracer: *mut JSTracer, object: *mut JSObject) {
    if !object.is_null() {
        let tracer = &mut *(tracer as *mut Tracer);
        (tracer.visit)(&(*(object as *mut ObjectCell)).value);
    }
}

pub unsafe fn trace_string(string: *mut JSString) {
    if !string.is_null() {
        string_cell(string).marked.set(true);
    }
}

pub unsafe fn trace_bigint(bigint: *mut JS::BigInt) {
    if !bigint.is_null() {
        (*(bigint as *mut crate::cells::ValueCell)).marked.set(true);
    }
}

pub unsafe fn trace_value(tracer: *mut JSTracer, value: JS::Value) {
    if value.is_object() {
        trace_object(tracer, value.to_object());
    } else if value.is_string() {
        trace_string(value.to_string());
    } else if value.is_bigint() {
        trace_bigint(value.to_bigint());
    }
}

/// Symbols stay as long as the context, so they need no tracing.
pub unsafe fn trace_id(id: jsid) {
    if id.is_string() {
        trace_string(id.to_string());
    }
}

/// The context's part of a collection.
pub struct ContextHeap(pub Cx);

impl ContextHeap {
    /// The lists that Servo links the variables of its functions into.
    unsafe fn stack_roots(&self, tracer: *mut JSTracer) {
        let rooting = &raw const (*self.0 .0).rooting;
        for (kind, head) in (*rooting).stackRoots_.0.into_iter().enumerate() {
            let mut root = head as *mut RootedBase;
            while !root.is_null() {
                // The variable follows its links.
                let data = root.add(1);
                if kind == JS::RootKind::Object as usize || kind == JS::RootKind::Script as usize {
                    // A script is held by an object (see `api/scripts.rs`).
                    trace_object(tracer, *(data as *const *mut JSObject));
                } else if kind == JS::RootKind::Value as usize {
                    trace_value(tracer, *(data as *const JS::Value));
                } else if kind == JS::RootKind::String as usize {
                    trace_string(*(data as *const *mut JSString));
                } else if kind == JS::RootKind::BigInt as usize {
                    trace_bigint(*(data as *const *mut JS::BigInt));
                } else if kind == JS::RootKind::Id as usize {
                    trace_id(*(data as *const jsid));
                } else if kind == JS::RootKind::Traceable as usize {
                    // Before the links there is the table with the trace function.
                    let this = (root as *mut *const RootedVFTable).sub(1);
                    ((**this).trace)(this as *mut _, tracer, c"root".as_ptr());
                }
                root = (*root).prev;
            }
        }
        for head in (*rooting).autoGCRooters_.0 {
            let mut rooter = head as *mut JS::AutoGCRooter;
            while !rooter.is_null() {
                assert!((*rooter).kind_ == JS::AutoGCRooterKind::Custom, "only the engine makes other kinds");
                let this = (rooter as *mut *const CustomAutoRooterVFTable).sub(1);
                ((**this).trace)(this as *mut _, tracer);
                rooter = (*rooter).down;
            }
        }
    }
}

impl HostHeap for ContextHeap {
    fn references(&mut self, visit: &mut dyn FnMut(&Value)) {
        COLLECTING.with(|c| c.set(true));
        // SAFETY: the context outlives its engine, and nobody else is at work on the cells.
        unsafe {
            let cx = self.0 .0;
            for object in (*cx).cells.objects() {
                visit(&(*object).value);
            }
            for realm in &*(&raw const (*cx).realms) {
                visit(&realm.handle.global());
            }
        }
    }

    fn roots(&mut self, visit: &mut dyn FnMut(&Value)) {
        let mut tracer = Tracer::new(visit);
        let tracer = tracer.raw();
        // SAFETY: Servo keeps its roots valid.
        unsafe {
            let cx = self.0 .0;
            self.stack_roots(tracer);
            for &(trace, data) in &*(&raw const (*cx).tracers) {
                trace.expect("a tracer")(tracer, data);
            }
            for &(values, count) in &*(&raw const (*cx).frames) {
                for at in 0..count {
                    trace_value(tracer, *values.add(at));
                }
            }
            for &realm in (*(&raw const (*cx).entered)).iter().chain([&self.0.realm()]) {
                if !realm.is_null() {
                    trace_object(tracer, (*realm).global);
                }
            }
            if let Some(thrown) = (*cx).exception {
                trace_value(tracer, thrown);
            }
            (*(&raw mut (*cx).tasks)).trace(tracer);
            for &value in &*(&raw const (*cx).raw_roots) {
                trace_value(tracer, *value);
            }
            for &ids in &*(&raw const (*cx).id_lists) {
                (*ids).iter().for_each(|id| trace_id(*id));
            }
            for &objects in &*(&raw const (*cx).object_lists) {
                (*objects).iter().for_each(|object| trace_object(tracer, *object));
            }
            for &descriptor in &*(&raw const (*cx).descriptors) {
                trace_value(tracer, (*descriptor).value_);
                trace_object(tracer, (*descriptor).getter_);
                trace_object(tracer, (*descriptor).setter_);
            }
        }
    }

    fn trace(&mut self, object: usize, visit: &mut dyn FnMut(&Value)) {
        // SAFETY: the object is alive, and so is its cell.
        unsafe {
            let Some(object) = (*self.0 .0).cells.at(object) else { return };
            let mut tracer = Tracer::new(visit);
            let tracer = tracer.raw();
            for slot in &(*(object as *mut ObjectCell)).slots {
                trace_value(tracer, *slot);
            }
            let realm = realm_of(object) as *mut RealmCell;
            if !realm.is_null() {
                trace_object(tracer, (*realm).global);
                if (*realm).global == object {
                    trace_object(tracer, (*realm).window_proxy);
                }
            }
            api::trace_proxy(tracer, object);
            let ops = (*class_of(object)).cOps;
            if let Some(trace) = (!ops.is_null()).then(|| (*ops).trace).flatten() {
                trace(tracer, object);
            }
        }
    }

    fn free(&mut self, identity: usize) {
        // SAFETY: nothing refers to the object any more, but its cell is still whole.
        unsafe {
            let cx = self.0 .0;
            let Some(object) = (*cx).cells.at(identity) else { return };
            finalize(object);
            let realms = &mut *(&raw mut (*cx).realms);
            if let Some(at) = realms.iter().position(|realm| realm.global == object) {
                // The realm's other objects still point to it: they go in this collection too.
                let mut dead = realms.swap_remove(at);
                api::set_principals(&mut dead, std::ptr::null_mut());
                (*(&raw mut (*cx).dead_realms)).push(dead);
            }
            (*cx).cells.remove(identity);
        }
    }

    fn done(&mut self) {
        // SAFETY: as in `references`.
        unsafe {
            let cx = self.0 .0;
            for realm in std::mem::take(&mut (*cx).dead_realms) {
                (*cx).cells.forget_realm(&*realm as *const RealmCell as *mut JS::Realm);
            }
            (*cx).cells.sweep();
        }
        COLLECTING.with(|c| c.set(false));
    }
}

/// Tell Servo that an object goes away. Its slots are still there to read.
pub unsafe fn finalize(object: *mut JSObject) {
    api::finalize_proxy(object);
    let ops = (*class_of(object)).cOps;
    if let Some(finalize) = (!ops.is_null()).then(|| (*ops).finalize).flatten() {
        // Servo's finalizers do not use the first argument.
        finalize(std::ptr::null_mut(), object);
    }
}
