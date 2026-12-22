//! Compiling and running scripts.

use std::ffi::{c_char, c_uint, CStr};

use lumen_js::embed::HostRealmEvalError;

use crate::cells::RealmCell;
use crate::context::{clear, Context};
use crate::jsapi::mozilla::Utf8Unit;
use crate::jsapi::{JSContext, JS};

pub unsafe fn NewCompileOptions(_cx: *mut JSContext, file: *const c_char, line: c_uint) -> *mut JS::ReadOnlyCompileOptions {
    // SAFETY: every field is a flag, a number, a null pointer or an enum with a zero variant.
    let mut options: Box<JS::ReadOnlyCompileOptions> = Box::new(std::mem::zeroed());
    // The caller keeps the name for as long as the options.
    options._base.filename_ = JS::ConstUTF8CharsZ { data_: file };
    options.lineno = line;
    Box::into_raw(options)
}

pub unsafe fn DeleteCompileOptions(options: *mut JS::ReadOnlyCompileOptions) {
    drop(Box::from_raw(options));
}

// TODO: the first line's number (`lineno`) is not passed on yet.
pub unsafe fn Evaluate2(
    cx: *mut JSContext,
    options: *const JS::ReadOnlyCompileOptions,
    source: *mut JS::SourceText<Utf8Unit>,
    rval: JS::MutableHandle<JS::Value>,
) -> bool {
    let cx = Context::of(cx);
    clear(rval);
    let file = (*options)._base.filename_.data_;
    let file = (!file.is_null()).then(|| CStr::from_ptr(file).to_string_lossy());
    let bytes = std::slice::from_raw_parts((*source).units_ as *const u8, (*source).length_ as usize);
    let text = String::from_utf8_lossy(bytes);
    let strict = (*options)._base.forceStrictMode_;
    let handle = (*(cx.rooting.realm_ as *mut RealmCell)).handle.clone();
    let result = match cx.engine.ctx().eval_value_in_host_realm_named(&handle, &text, strict, file.as_deref()) {
        Ok(result) => result,
        Err(HostRealmEvalError::Parse(e)) => {
            Err(cx.in_realm(|ctx| lumen_js::embed::OpError::syntax_error(e.message).to_value(ctx)))
        }
        Err(HostRealmEvalError::Scope(e)) => panic!("the entered realm is gone: {e:?}"),
    };
    cx.finish(result, rval)
}
