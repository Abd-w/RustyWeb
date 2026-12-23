//! Global objects and the realms they belong to.

use std::ffi::c_void;
use std::rc::Rc;

use lumen_js::embed::{Ctx, Value};

use crate::cells::{class_of, key, object_value, realm_of, RealmCell};
use crate::context::Cx;
use crate::jsapi::JS::{OnNewGlobalHookOption, Realm, RealmOptions};
use crate::jsapi::{jsid, JSAtomState, JSClass, JSContext, JSIterateCompartmentCallback, JSObject, JSPrincipals, JS};
use crate::jsval::StringValue;

use super::principals::set_principals;
use super::proxies::{failure, handle};

pub unsafe fn JS_NewRealmOptions() -> *mut RealmOptions {
    // SAFETY: every field is a flag, a number, a null pointer or an enum with a zero variant.
    Box::into_raw(Box::new(std::mem::zeroed()))
}

pub unsafe fn DeleteRealmOptions(options: *mut RealmOptions) {
    drop(Box::from_raw(options));
}

pub unsafe fn JS_NewGlobalObject(
    cx: *mut JSContext,
    class: *const JSClass,
    principals: *mut JSPrincipals,
    _hook: OnNewGlobalHookOption,
    options: *const RealmOptions,
) -> *mut JSObject {
    let cx = Cx::of(cx);
    let ctx = cx.engine();
    // The engine starts with a realm of its own, which the first global takes.
    let first = (*cx.0).realms.is_empty();
    let handle = if first { ctx.current_host_realm() } else { ctx.create_host_realm() };
    let value = handle.global();
    for name in ["$262", "ShadowRealm", "console", "print"] {
        // Not in SpiderMonkey, or the engine's own version of what Servo makes.
        let deleted = ctx.reflect_delete(&value, &Value::str(name));
        assert!(matches!(deleted, Ok(true)), "a new global");
    }
    let mut realm = Box::new(RealmCell {
        handle,
        global: std::ptr::null_mut(),
        window_proxy: std::ptr::null_mut(),
        principals: std::ptr::null_mut(),
        trace_global: (*options).creationOptions_.traceGlobal_,
        lacks_classes: false,
    });
    set_principals(&mut realm, principals);
    realm.global = (*cx.0).cells.new_object(&value, class, &mut *realm as *mut RealmCell as *mut Realm);
    let global = realm.global;
    let realms = &mut (*cx.0).realms;
    realms.push(realm);
    let outer = EnterRealm(cx.raw(), global);
    super::webassembly::install(cx);
    LeaveRealm(cx.raw(), outer);
    global
}

/// A realm is made with everything in it.
pub unsafe fn InitRealmStandardClasses(_cx: *mut JSContext) -> bool {
    true
}

pub unsafe fn EnterRealm(cx: *mut JSContext, target: *mut JSObject) -> *mut Realm {
    let cx = Cx::of(cx).0;
    let old = std::mem::replace(&mut (*cx).rooting.realm_, realm_of(target));
    (*(&raw mut (*cx).entered)).push(old as *mut RealmCell);
    old
}

pub unsafe fn LeaveRealm(cx: *mut JSContext, old: *mut Realm) {
    let cx = Cx::of(cx).0;
    (*(&raw mut (*cx).entered)).pop();
    (*cx).rooting.realm_ = old;
}

pub unsafe fn GetCurrentRealmOrNull(cx: *mut JSContext) -> *mut Realm {
    Cx::of(cx).realm() as *mut Realm
}

pub unsafe fn CurrentGlobalOrNull(cx: *mut JSContext) -> *mut JSObject {
    let realm = Cx::of(cx).realm();
    if realm.is_null() { std::ptr::null_mut() } else { (*realm).global }
}

/// Where the active realm keeps its global, which Servo reads through a handle.
pub unsafe fn CurrentGlobal(cx: *mut JSContext) -> *const *mut JSObject {
    let realm = Cx::of(cx).realm();
    assert!(!realm.is_null(), "no realm was entered");
    &raw const (*realm).global
}

pub unsafe fn GetRealmGlobalOrNull(realm: *mut Realm) -> *mut JSObject {
    (*(realm as *mut RealmCell)).global
}

unsafe fn prototype(cx: *mut JSContext, kind: &str) -> *mut JSObject {
    let cx = Cx::of(cx);
    let proto = cx.with(|ctx| ctx.intrinsic_prototype(kind)).expect("every realm has one");
    cx.object(&proto)
}

pub unsafe fn GetRealmObjectPrototype(cx: *mut JSContext) -> *mut JSObject {
    prototype(cx, "Object")
}

pub unsafe fn GetRealmFunctionPrototype(cx: *mut JSContext) -> *mut JSObject {
    prototype(cx, "Function")
}

pub unsafe fn GetRealmErrorPrototype(cx: *mut JSContext) -> *mut JSObject {
    prototype(cx, "Error")
}

pub unsafe fn GetRealmIteratorPrototype(cx: *mut JSContext) -> *mut JSObject {
    prototype(cx, "%IteratorPrototype%")
}

pub unsafe fn GetFunctionRealm(_cx: *mut JSContext, function: crate::jsapi::JS::HandleObject) -> *mut Realm {
    debug_assert!(object_value(*function).is_callable());
    realm_of(*function)
}

/// Servo has made `global` and set it up as far as its own code needs.
pub unsafe fn JS_FireOnNewGlobalObject(_cx: *mut JSContext, global: JS::HandleObject) {
    (*(realm_of(*global) as *mut RealmCell)).lacks_classes = true;
}

/// Give the scripts of `realm` the classes of its global, if they do not have them yet.
///
/// Servo decides by the page's address which classes there are, so this has to wait until the
/// window has a document: it is done when the first script runs, or another realm looks. Each
/// class is made when a script first uses it.
pub(crate) unsafe fn provide_classes(cx: Cx, realm: *mut RealmCell) {
    if realm.is_null() || !std::mem::replace(&mut (*realm).lacks_classes, false) {
        return;
    }
    let object = (*realm).global;
    let ops = (*class_of(object)).cOps;
    if ops.is_null() {
        return;
    }
    let (Some(enumerate), Some(resolve)) = ((*ops).newEnumerate, (*ops).resolve) else { return };
    let outer = std::mem::replace(&mut (*cx.0).rooting.realm_, realm as *mut Realm);
    let mut names: Vec<jsid> = Vec::new();
    let global = handle(&object);
    let lists = &raw mut (*cx.0).id_lists;
    (*lists).push(&mut names);
    let done = enumerate(cx.raw(), global, JS::MutableHandleIdVector { ptr: &raw mut names as *mut _ }, false);
    assert!(done, "the names of the classes");
    for &name in &names {
        let Value::Str(name) = key(name) else { continue };
        let name = name.as_str().to_owned();
        let of_closure: Rc<str> = name.as_str().into();
        let make = move |engine: &mut Ctx, _: &Value| {
            let name = of_closure.clone();
            // SAFETY: the engine lives no longer than the context, and this belongs to the global.
            let run = move |engine: &mut Ctx| unsafe { make_class(cx, engine, realm, object, resolve, &name) };
            if engine.is_off_driver() {
                return engine.on_driver(move |engine| run(engine).map(|()| Value::Undefined)).map(|_| ());
            }
            run(engine)
        };
        cx.with(|ctx| ctx.install_lazy_global_group(&[&name], Rc::new(make)));
    }
    (*lists).pop();
    (*cx.0).rooting.realm_ = outer;
    super::proxies::use_window_directly(cx, realm);
}

type Resolve = unsafe extern "C" fn(*mut JSContext, JS::HandleObject, JS::HandleId, *mut bool) -> bool;

/// Let Servo define the class `name` on its global.
unsafe fn make_class(
    cx: Cx,
    engine: &mut Ctx,
    realm: *mut RealmCell,
    global: *mut JSObject,
    resolve: Resolve,
    name: &str,
) -> Result<(), Value> {
    cx.native(engine, realm, || {
        let id = (*cx.0).cells.string_id(name);
        let root = [StringValue(&*id.to_string())];
        let frames = &raw mut (*cx.0).frames;
        (*frames).push((root.as_ptr(), root.len()));
        let mut resolved = false;
        let done = resolve(cx.raw(), handle(&global), handle(&id), &mut resolved);
        (*frames).pop();
        if done { Ok(()) } else { Err(failure(cx)) }
    })
}

/// An object that stands for the active realm in Servo's tables.
pub unsafe fn GetRealmKeyObject(cx: *mut JSContext) -> *mut JSObject {
    CurrentGlobalOrNull(cx)
}

// Compartments. All realms are in one, so that their objects can refer to each other directly.
// Servo compares the origins of the realms itself where that matters.

static COMPARTMENT: u8 = 0;

pub unsafe fn JS_IterateCompartments(cx: *mut JSContext, data: *mut c_void, callback: JSIterateCompartmentCallback) {
    if !(*Cx::of(cx).0).realms.is_empty() {
        callback.expect("a callback")(cx, data, &raw const COMPARTMENT as *mut JS::Compartment);
    }
}

pub unsafe fn IsSharableCompartment(_compartment: *mut JS::Compartment) -> bool {
    true
}

pub unsafe fn IsSystemCompartment(_compartment: *mut JS::Compartment) -> bool {
    false
}

pub unsafe fn AssertSameCompartment(_cx: *mut JSContext, _object: *mut JSObject) {}

// SpiderMonkey makes the standard classes of a realm when a script first names them. Here a realm
// has them from the start, so there is nothing left to find.

pub unsafe fn JS_ResolveStandardClass(_cx: *mut JSContext, _global: JS::HandleObject, _id: JS::HandleId, resolved: *mut bool) -> bool {
    *resolved = false;
    true
}

pub unsafe fn JS_MayResolveStandardClass(_names: *const JSAtomState, _id: jsid, _object: *mut JSObject) -> bool {
    false
}

pub unsafe fn JS_EnumerateStandardClasses(_cx: *mut JSContext, _global: JS::HandleObject) -> bool {
    true
}

pub unsafe fn JS_NewEnumerateStandardClasses(
    _cx: *mut JSContext,
    _global: JS::HandleObject,
    _names: JS::MutableHandleIdVector,
    _enumerable_only: bool,
) -> bool {
    true
}

/// TODO: there is no `Debugger`. Servo's own debugger script fails without it, and nothing else.
pub unsafe fn JS_DefineDebuggerObject(_cx: *mut JSContext, _global: JS::HandleObject) -> bool {
    true
}
