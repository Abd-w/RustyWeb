//! Starting and stopping the engine, and its settings.

use std::ffi::c_void;

use crate::context::Context;
use crate::jsapi::{JSContext, JSGCParamKey, JSRuntime, JSTraceDataOp, JS};

pub unsafe fn JS_Init() -> bool {
    true
}

pub unsafe fn JS_ShutDown() {}

pub unsafe fn JS_NewContext(_max_bytes: u32, parent: *mut JSRuntime) -> *mut JSContext {
    Box::into_raw(Context::new(parent)) as *mut JSContext
}

pub unsafe fn JS_DestroyContext(cx: *mut JSContext) {
    drop(Box::from_raw(cx as *mut Context));
}

/// A context is its own runtime here.
pub unsafe fn JS_GetRuntime(cx: *mut JSContext) -> *mut JSRuntime {
    cx as *mut JSRuntime
}

/// SpiderMonkey's heap settings. The engine sizes its heap itself.
pub unsafe fn JS_SetGCParameter(_cx: *mut JSContext, _key: JSGCParamKey, _value: u32) {}

pub unsafe fn JS_AddExtraGCRootsTracer(cx: *mut JSContext, trace: JSTraceDataOp, data: *mut c_void) -> bool {
    Context::of(cx).tracers.push((trace, data));
    true
}

/// The engine finds the end of the native stack itself.
pub unsafe fn JS_SetNativeStackQuota(
    _cx: *mut JSContext,
    _system: JS::NativeStackSize,
    _trusted: JS::NativeStackSize,
    _untrusted: JS::NativeStackSize,
) {
}

/// The engine's built-in functions are Rust, so there is no code of its own to load.
pub unsafe fn InitSelfHostedCode(_cx: *mut JSContext, _cache: JS::SelfHostedCache, _writer: JS::SelfHostedWriter) -> bool {
    true
}

pub unsafe fn SetWarningReporter(cx: *mut JSContext, reporter: JS::WarningReporter) -> JS::WarningReporter {
    std::mem::replace(&mut Context::of(cx).warning_reporter, reporter)
}
