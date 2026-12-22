//! Exceptions.

use std::ffi::{c_char, c_uint, c_void, CStr};

use crate::context::Cx;
use crate::jsapi::{JSContext, JSErrorCallback, JS};
use crate::jsval::UndefinedValue;

pub unsafe fn JS_IsExceptionPending(cx: *mut JSContext) -> bool {
    (*Cx::of(cx).0).exception.is_some()
}

pub unsafe fn JS_GetPendingException(cx: *mut JSContext, value: JS::MutableHandleValue) -> bool {
    match (*Cx::of(cx).0).exception {
        Some(thrown) => {
            *value.ptr = thrown;
            true
        }
        None => {
            *value.ptr = UndefinedValue();
            false
        }
    }
}

/// An error keeps the stack it was made with, so `behavior` has nothing to add.
pub unsafe fn JS_SetPendingException(cx: *mut JSContext, value: JS::HandleValue, _behavior: JS::ExceptionStackBehavior) {
    (*Cx::of(cx).0).exception = Some(*value);
}

pub unsafe fn JS_ClearPendingException(cx: *mut JSContext) {
    (*Cx::of(cx).0).exception = None;
}

/// The constructors' names in the order of `JSExnType`.
const KINDS: [&str; 10] = [
    "Error",
    "InternalError",
    "AggregateError",
    "EvalError",
    "RangeError",
    "ReferenceError",
    "SuppressedError",
    "SyntaxError",
    "TypeError",
    "URIError",
];

/// The `JSExnType` for an error's name.
pub fn exception_type(name: &str) -> i16 {
    KINDS.iter().position(|kind| *kind == name).unwrap_or(0) as i16
}

/// The constructor's name for a `JSExnType`.
fn kind(exn_type: i16) -> &'static str {
    KINDS.get(exn_type as usize).copied().unwrap_or("Error")
}

/// Throw the error that `callback` describes. `{0}` in its text stands for the first of `args`.
unsafe fn report(cx: *mut JSContext, callback: JSErrorCallback, data: *mut c_void, number: c_uint, args: &[*const c_char]) {
    let format = callback.expect("an error callback")(data, number);
    let mut message = CStr::from_ptr((*format).format).to_string_lossy().into_owned();
    let count = (*format).argCount as usize;
    assert!(count <= args.len(), "an error with {count} arguments");
    // From the last, so that text put in place of one is not read as another.
    for at in (0..count).rev() {
        message = message.replace(&format!("{{{at}}}"), &CStr::from_ptr(args[at]).to_string_lossy());
    }
    Cx::of(cx).throw_error(kind((*format).exnType), message);
}

pub unsafe fn JS_ReportErrorNumberUTF8(
    cx: *mut JSContext,
    callback: JSErrorCallback,
    data: *mut c_void,
    number: c_uint,
    a: *const c_char,
    b: *const c_char,
) {
    report(cx, callback, data, number, &[a, b]);
}

/// Servo's tests pass text without `%`, and nothing else calls this.
pub unsafe fn JS_ReportErrorASCII(cx: *mut JSContext, format: *const c_char, _a: *const c_char, _b: *const c_char) {
    let message = CStr::from_ptr(format).to_string_lossy();
    assert!(!message.contains('%'), "an error message with arguments");
    Cx::of(cx).throw_error("Error", message);
}

pub unsafe fn ReportErrorASCII(cx: *mut JSContext, error: *const c_char) {
    Cx::of(cx).throw_error("Error", CStr::from_ptr(error).to_string_lossy());
}

pub unsafe fn ReportErrorUTF8(cx: *mut JSContext, error: *const c_char) {
    Cx::of(cx).throw_error("Error", CStr::from_ptr(error).to_string_lossy());
}
