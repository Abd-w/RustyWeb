//! Global objects and the realms they belong to.

use crate::cells::RealmCell;
use crate::context::Context;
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
    let cx = Context::of(cx);
    let ctx = cx.engine.ctx();
    // The engine starts with a realm of its own, which the first global takes.
    let handle = if cx.realms.is_empty() { ctx.current_host_realm() } else { ctx.create_host_realm() };
    let value = handle.global();
    let mut realm = Box::new(RealmCell { handle, global: std::ptr::null_mut() });
    realm.global = cx.cells.new_object(&value, class, &mut *realm as *mut RealmCell as *mut Realm);
    let global = realm.global;
    cx.realms.push(realm);
    global
}

pub unsafe fn EnterRealm(cx: *mut JSContext, target: *mut JSObject) -> *mut Realm {
    let realm = crate::cells::realm_of(target);
    std::mem::replace(&mut Context::of(cx).rooting.realm_, realm)
}

pub unsafe fn LeaveRealm(cx: *mut JSContext, old: *mut Realm) {
    Context::of(cx).rooting.realm_ = old;
}
