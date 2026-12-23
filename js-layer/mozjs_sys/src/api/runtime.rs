//! Starting and stopping the engine, and its settings.

use crate::cells::ObjectCell;
use crate::context::Cx;
use crate::jsapi::{JSContext, JSObject, JSRuntime, JS};

pub unsafe fn JS_Init() -> bool {
    // No browser has proper tail calls: scripts see every caller in a stack trace.
    lumen_js::set_tail_calls(false);
    // Measured with Speedometer 3 and Octane: pages run as fast as without machine code, and long
    // computations nearly as fast as with all of it.
    lumen_js::set_jit_for_pages(64);
    true
}

pub unsafe fn JS_ShutDown() {}

pub unsafe fn JS_NewContext(_max_bytes: u32, parent: *mut JSRuntime) -> *mut JSContext {
    let cx = Cx::new(parent);
    if let Some(path) = std::env::var_os("RUSTYWEB_JS_PROFILE") {
        // Each context has a file of its own.
        let mut path = std::path::PathBuf::from(path);
        path.add_extension(format!("{:x}", cx.0 as usize));
        cx.engine().start_cpu_profile(Some(path), 1000);
    }
    cx.raw()
}

pub unsafe fn JS_DestroyContext(cx: *mut JSContext) {
    let cx = Cx::of(cx);
    super::webassembly::forget_event_loop(cx);
    cx.engine().write_cpu_profile();
    let objects: Vec<*mut ObjectCell> = (*cx.0).cells.objects().collect();
    for object in objects {
        crate::heap::finalize(object as *mut JSObject);
    }
    super::collection::forget_owner(cx.raw());
    cx.retire();
    drop(Box::from_raw(cx.0));
}

/// A context is its own runtime here.
pub unsafe fn JS_GetRuntime(cx: *mut JSContext) -> *mut JSRuntime {
    cx as *mut JSRuntime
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
    std::mem::replace(&mut (*Cx::of(cx).0).warning_reporter, reporter)
}
