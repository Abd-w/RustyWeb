//! Global objects and the realms they belong to.

use crate::cells::{object_value, realm_of, RealmCell};
use crate::context::Cx;
use crate::jsapi::JS::{OnNewGlobalHookOption, Realm, RealmOptions};
use crate::jsapi::{JSClass, JSContext, JSObject, JSPrincipals};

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
    _principals: *mut JSPrincipals,
    _hook: OnNewGlobalHookOption,
    _options: *const RealmOptions,
) -> *mut JSObject {
    let cx = Cx::of(cx);
    let ctx = cx.engine();
    // The engine starts with a realm of its own, which the first global takes.
    let first = (*cx.0).realms.is_empty();
    let handle = if first { ctx.current_host_realm() } else { ctx.create_host_realm() };
    let value = handle.global();
    let mut realm = Box::new(RealmCell { handle, global: std::ptr::null_mut() });
    realm.global = (*cx.0).cells.new_object(&value, class, &mut *realm as *mut RealmCell as *mut Realm);
    let global = realm.global;
    let realms = &mut (*cx.0).realms;
    realms.push(realm);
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
