//! Garbage collection, and the functions that Servo traces with.

use std::ffi::{c_char, c_void};

use crate::cells::{realm_of, ObjectCell, RealmCell};
use crate::context::Cx;
use crate::heap::{is_collecting, trace_bigint, trace_id, trace_object, trace_string, trace_value};
use crate::jsapi::{
    jsid, JSContext, JSFunction, JSGCCallback, JSGCParamKey, JSObject, JSScript, JSString, JSTraceDataOp, JSTracer, JS,
};
use crate::jsgc::Heap;

pub unsafe fn JS_GC(cx: *mut JSContext, _reason: JS::GCReason) {
    Cx::of(cx).collect();
}

pub unsafe fn JS_MaybeGC(cx: *mut JSContext) {
    Cx::of(cx).safe_point();
}

pub unsafe fn JS_SetGCCallback(cx: *mut JSContext, callback: JSGCCallback, data: *mut c_void) {
    (*Cx::of(cx).0).gc_callback = (callback, data);
}

/// SpiderMonkey's collector works in slices and reports each. This one does not.
pub unsafe fn SetGCSliceCallback(_cx: *mut JSContext, _callback: JS::GCSliceCallback) -> JS::GCSliceCallback {
    None
}

/// SpiderMonkey's heap settings. The engine sizes its heap itself.
pub unsafe fn JS_SetGCParameter(_cx: *mut JSContext, _key: JSGCParamKey, _value: u32) {}

pub unsafe fn JS_GetGCParameter(_cx: *mut JSContext, _key: JSGCParamKey) -> u32 {
    0
}

pub unsafe fn RuntimeHeapState() -> JS::HeapState {
    if is_collecting() { JS::HeapState::MajorCollecting } else { JS::HeapState::Idle }
}

pub unsafe fn GetGCContext(_cx: *mut JSContext) -> *mut JS::GCContext {
    std::ptr::null_mut()
}

pub unsafe fn JS_AddExtraGCRootsTracer(cx: *mut JSContext, trace: JSTraceDataOp, data: *mut c_void) -> bool {
    (*(&raw mut (*Cx::of(cx).0).tracers)).push((trace, data));
    true
}

pub unsafe fn AddRawValueRoot(cx: *mut JSContext, value: *mut JS::Value, _name: *const c_char) -> bool {
    (*(&raw mut (*Cx::of(cx).0).raw_roots)).push(value);
    true
}

pub unsafe fn RemoveRawValueRoot(cx: *mut JSContext, value: *mut JS::Value) {
    (*(&raw mut (*Cx::of(cx).0).raw_roots)).retain(|root| *root != value);
}

/// Memory that goes when `object` goes. It counts towards the next collection.
pub unsafe fn AddAssociatedMemory(object: *mut JSObject, bytes: usize, _use: JS::MemoryUse) {
    (*(object as *mut ObjectCell)).associated += bytes;
}

pub unsafe fn RemoveAssociatedMemory(object: *mut JSObject, bytes: usize, _use: JS::MemoryUse) {
    (*(object as *mut ObjectCell)).associated -= bytes;
}

/// The trace function of the classes of globals. The one for this global came with its realm.
pub unsafe fn JS_GlobalObjectTraceHook(tracer: *mut JSTracer, global: *mut JSObject) {
    if let Some(trace) = (*(realm_of(global) as *mut RealmCell)).trace_global {
        trace(tracer, global);
    }
}

pub unsafe fn CallObjectTracer(tracer: *mut JSTracer, object: *mut Heap<*mut JSObject>, _name: *const c_char) {
    trace_object(tracer, (*object).get());
}

/// A script is held by an object.
pub unsafe fn CallScriptTracer(tracer: *mut JSTracer, script: *mut Heap<*mut JSScript>, _name: *const c_char) {
    trace_object(tracer, (*script).get() as *mut JSObject);
}

pub unsafe fn CallObjectRootTracer(tracer: *mut JSTracer, object: *mut *mut JSObject, _name: *const c_char) {
    trace_object(tracer, *object);
}

pub unsafe fn CallFunctionTracer(tracer: *mut JSTracer, function: *mut Heap<*mut JSFunction>, _name: *const c_char) {
    trace_object(tracer, (*function).get() as *mut JSObject);
}

pub unsafe fn CallValueTracer(tracer: *mut JSTracer, value: *mut Heap<JS::Value>, _name: *const c_char) {
    trace_value(tracer, (*value).get());
}

pub unsafe fn CallValueRootTracer(tracer: *mut JSTracer, value: *mut JS::Value, _name: *const c_char) {
    trace_value(tracer, *value);
}

pub unsafe fn TraceValueArray(tracer: *mut JSTracer, length: usize, values: *mut JS::Value) {
    for at in 0..length {
        trace_value(tracer, *values.add(at));
    }
}

pub unsafe fn CallStringTracer(_tracer: *mut JSTracer, string: *mut Heap<*mut JSString>, _name: *const c_char) {
    trace_string((*string).get());
}

pub unsafe fn CallBigIntTracer(_tracer: *mut JSTracer, bigint: *mut Heap<*mut JS::BigInt>, _name: *const c_char) {
    trace_bigint((*bigint).get());
}

/// A symbol's cell stays as long as the context.
pub unsafe fn CallSymbolTracer(_tracer: *mut JSTracer, _symbol: *mut Heap<*mut JS::Symbol>, _name: *const c_char) {}

pub unsafe fn CallIdTracer(_tracer: *mut JSTracer, id: *mut Heap<jsid>, _name: *const c_char) {
    trace_id((*id).get());
}

pub unsafe fn CallPropertyDescriptorTracer(tracer: *mut JSTracer, descriptor: *mut JS::PropertyDescriptor) {
    trace_object(tracer, (*descriptor).getter_);
    trace_object(tracer, (*descriptor).setter_);
    trace_value(tracer, (*descriptor).value_);
}

// Nothing moves and a collection runs in one go, so a write needs no note.

pub unsafe fn HeapObjectWriteBarriers(_at: *mut *mut JSObject, _old: *mut JSObject, _new: *mut JSObject) {}
pub unsafe fn HeapStringWriteBarriers(_at: *mut *mut JSString, _old: *mut JSString, _new: *mut JSString) {}
pub unsafe fn HeapBigIntWriteBarriers(_at: *mut *mut JS::BigInt, _old: *mut JS::BigInt, _new: *mut JS::BigInt) {}
pub unsafe fn HeapScriptWriteBarriers(_at: *mut *mut JSScript, _old: *mut JSScript, _new: *mut JSScript) {}
pub unsafe fn HeapValueWriteBarriers(_at: *mut JS::Value, _old: *const JS::Value, _new: *const JS::Value) {}

/// The list of objects behind `PersistentRootedObjectVector`.
pub type Objects = Vec<*mut JSObject>;

pub unsafe fn CreateRootedObjectVector(cx: *mut JSContext) -> *mut JS::PersistentRootedObjectVector {
    let list = Box::into_raw(Box::new(Objects::new()));
    (*(&raw mut (*Cx::of(cx).0).object_lists)).push(list);
    // The list itself does not know its context, and it is destroyed without one.
    set_owner(list as usize, cx);
    list as *mut JS::PersistentRootedObjectVector
}

pub unsafe fn DeleteRootedObjectVector(list: *mut JS::PersistentRootedObjectVector) {
    if let Some(cx) = take_owner(list as usize) {
        (*(&raw mut (*Cx::of(cx).0).object_lists)).retain(|l| *l != list as *mut Objects);
    }
    drop(Box::from_raw(list as *mut Objects));
}

pub unsafe fn GetObjectVectorAddress(list: *mut JS::PersistentRootedObjectVector) -> *mut c_void {
    list as *mut c_void
}

pub unsafe fn AppendToRootedObjectVector(list: *mut JS::PersistentRootedObjectVector, object: *mut JSObject) -> bool {
    (*(list as *mut Objects)).push(object);
    true
}

thread_local! {
    /// The contexts of the lists that Servo made: (list, context).
    static OWNERS: std::cell::RefCell<Vec<(usize, *mut JSContext)>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub(super) fn set_owner(list: usize, cx: *mut JSContext) {
    OWNERS.with(|owners| owners.borrow_mut().push((list, cx)));
}

/// The context of `list`, which is about to go. `None` if the context went first.
pub(super) fn take_owner(list: usize) -> Option<*mut JSContext> {
    OWNERS.with(|owners| {
        let mut owners = owners.borrow_mut();
        let at = owners.iter().position(|(l, _)| *l == list)?;
        Some(owners.swap_remove(at).1)
    })
}

/// `cx` is about to go: its lists belong to nobody now.
pub(crate) fn forget_owner(cx: *mut JSContext) {
    OWNERS.with(|owners| owners.borrow_mut().retain(|(_, owner)| *owner != cx));
}
