//! What the interface declares as data: handles to constant values, and tables of functions.

use crate::jsapi::{js, JSClassOps, JS};
use crate::jsval::{BooleanValue, NullValue, UndefinedValue};

/// A handle that other threads may read, since nothing writes the value behind it.
#[repr(transparent)]
struct Constant(JS::HandleValue);

// SAFETY: see above.
unsafe impl Sync for Constant {}

const fn handle(ptr: &'static JS::Value) -> Constant {
    Constant(JS::Handle { _phantom_0: std::marker::PhantomData, ptr })
}

static NULL: JS::Value = NullValue();
static UNDEFINED: JS::Value = UndefinedValue();
static TRUE: JS::Value = BooleanValue(true);
static FALSE: JS::Value = BooleanValue(false);

#[export_name = "_ZN2JS15NullHandleValueE"]
static NULL_HANDLE: Constant = handle(&NULL);
#[export_name = "_ZN2JS20UndefinedHandleValueE"]
static UNDEFINED_HANDLE: Constant = handle(&UNDEFINED);
#[export_name = "_ZN2JS15TrueHandleValueE"]
static TRUE_HANDLE: Constant = handle(&TRUE);
#[export_name = "_ZN2JS16FalseHandleValueE"]
static FALSE_HANDLE: Constant = handle(&FALSE);

// SpiderMonkey puts its own functions for proxies in these tables. Here a proxy's cell says that it
// is one, so they only need to exist: Servo's classes point to them.

/// Tables that nothing writes.
#[repr(transparent)]
struct Table<T>(T);

// SAFETY: see above.
unsafe impl<T> Sync for Table<T> {}

/// A table without any function.
const fn empty<T>() -> Table<T> {
    // SAFETY: the tables consist of optional functions.
    Table(unsafe { std::mem::zeroed() })
}

#[export_name = "_ZN2js13ProxyClassOpsE"]
static PROXY_CLASS_OPS: Table<JSClassOps> = empty();
#[export_name = "_ZN2js19ProxyClassExtensionE"]
static PROXY_CLASS_EXTENSION: Table<js::ClassExtension> = empty();
#[export_name = "_ZN2js14ProxyObjectOpsE"]
static PROXY_OBJECT_OPS: Table<js::ObjectOps> = empty();
