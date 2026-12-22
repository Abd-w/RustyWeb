//! The handles to constant values that the interface declares as data.

use crate::jsapi::JS;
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
