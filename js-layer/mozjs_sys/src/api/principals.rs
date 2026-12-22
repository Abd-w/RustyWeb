//! What Servo notes on each realm to know its origin.

use std::ffi::c_void;
use std::ptr;

use crate::cells::RealmCell;
use crate::context::Cx;
use crate::glue::JSPrincipalsCallbacks;
use crate::jsapi::{JSContext, JSDestroyPrincipalsOp, JSPrincipals, JSReadPrincipalsOp, JS};

/// What `*mut JSPrincipals` points to.
#[repr(C)]
struct Principals {
    base: JSPrincipals,
    private: *mut c_void,
}

/// The callbacks are for copying principals between realms, which Servo does not do.
pub unsafe fn CreateRustJSPrincipals(_callbacks: *const JSPrincipalsCallbacks, private: *mut c_void) -> *mut JSPrincipals {
    let base = JSPrincipals { vtable_: ptr::null(), refcount: 0 };
    Box::into_raw(Box::new(Principals { base, private })) as *mut JSPrincipals
}

pub unsafe fn DestroyRustJSPrincipals(principals: *mut JSPrincipals) {
    drop(Box::from_raw(principals as *mut Principals));
}

pub unsafe fn GetRustJSPrincipalsPrivate(principals: *mut JSPrincipals) -> *mut c_void {
    (principals as *mut Principals).as_ref().map_or(ptr::null_mut(), |principals| principals.private)
}

pub unsafe fn JS_HoldPrincipals(principals: *mut JSPrincipals) {
    (*principals).refcount += 1;
}

pub unsafe fn JS_DropPrincipals(cx: *mut JSContext, principals: *mut JSPrincipals) {
    (*principals).refcount -= 1;
    if (*principals).refcount == 0 {
        if let Some(destroy) = (*Cx::of(cx).0).settings.destroy_principals {
            destroy(principals);
        }
    }
}

pub unsafe fn JS_InitDestroyPrincipalsCallback(cx: *mut JSContext, destroy: JSDestroyPrincipalsOp) {
    (*Cx::of(cx).0).settings.destroy_principals = destroy;
}

pub unsafe fn JS_InitReadPrincipalsCallback(_cx: *mut JSContext, _read: JSReadPrincipalsOp) {}

/// SpiderMonkey treats realms with these as its own.
pub unsafe fn JS_SetTrustedPrincipals(_cx: *mut JSContext, _principals: *mut JSPrincipals) {}

pub unsafe fn GetRealmPrincipals(realm: *mut JS::Realm) -> *mut JSPrincipals {
    (*(realm as *mut RealmCell)).principals
}

pub unsafe fn SetRealmPrincipals(realm: *mut JS::Realm, principals: *mut JSPrincipals) {
    set_principals(&mut *(realm as *mut RealmCell), principals);
}

pub(crate) unsafe fn set_principals(realm: &mut RealmCell, principals: *mut JSPrincipals) {
    if !principals.is_null() {
        JS_HoldPrincipals(principals);
    }
    let old = std::mem::replace(&mut realm.principals, principals);
    if !old.is_null() {
        JS_DropPrincipals(Cx::current().raw(), old);
    }
}
