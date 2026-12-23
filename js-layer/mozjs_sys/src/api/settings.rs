//! Settings, and the functions of Servo's that the engine asks.

use std::ffi::{c_char, c_uint, c_void};
use std::ptr;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use lumen_js::embed::{CodeKind, CodePolicy, Ctx, DynamicCode, Value};

use crate::cells::string_cell;
use crate::context::Cx;
use crate::glue::{GetSize, JSErrorFormatString, WantToMeasure};
use crate::jsapi::{
    js, mozilla, JSClass, JSContext, JSDestroyPrincipalsOp, JSInterruptCallback, JSJitCompilerOption, JSSecurityCallbacks, JSString, JS,
};
use crate::jsgc::StackGCVector;

pub struct Settings {
    security: *const JSSecurityCallbacks,
    interrupts: Vec<JSInterruptCallback>,
    /// Set by any thread that wants the functions above called.
    pub interrupt: Arc<AtomicBool>,
    options: JS::ContextOptions,
    /// Whether the objects of a class of Servo's are errors: those of `DOMException`.
    is_error: Option<unsafe extern "C" fn(*const JSClass) -> bool>,
    pub destroy_principals: JSDestroyPrincipalsOp,
}

impl Default for Settings {
    fn default() -> Settings {
        // SAFETY: flags, and enums with a zero variant.
        let options = unsafe { std::mem::zeroed() };
        Settings { security: ptr::null(), interrupts: Vec::new(), interrupt: Arc::default(), options, is_error: None, destroy_principals: None }
    }
}

// Interrupts

pub unsafe fn JS_AddInterruptCallback(cx: *mut JSContext, callback: JSInterruptCallback) -> bool {
    (*(&raw mut (*Cx::of(cx).0).settings.interrupts)).push(callback);
    true
}

/// Called on any thread. The context has the same flag for as long as it lives.
pub unsafe fn JS_RequestInterruptCallback(cx: *mut JSContext) {
    (*(&raw const (*(cx as *mut crate::context::Context)).settings.interrupt)).store(true, Ordering::Relaxed);
}

pub unsafe fn JS_RequestInterruptCallbackCanWait(cx: *mut JSContext) {
    JS_RequestInterruptCallback(cx);
}

/// The engine saw the flag, took it down and paused the script.
pub fn interrupted() {
    let Some(cx) = Cx::if_current() else {
        // A generator that runs on a thread of its own. TODO: it has to come back for this.
        return;
    };
    // SAFETY: the script waits, as if it had called one of Servo's functions.
    unsafe {
        let callbacks = (*(&raw const (*cx.0).settings.interrupts)).clone();
        for callback in callbacks {
            if !callback.expect("an interrupt callback")(cx.raw()) {
                cx.engine().stop_script();
            }
        }
    }
}

// Code from text

pub unsafe fn JS_SetSecurityCallbacks(cx: *mut JSContext, callbacks: *const JSSecurityCallbacks) {
    let cx = Cx::of(cx);
    (*cx.0).settings.security = callbacks;
    cx.engine().set_code_policy(Some(Rc::new(Policy(cx))));
}

struct Policy(Cx);

fn handle<T>(ptr: &T) -> JS::Handle<T> {
    JS::Handle { _phantom_0: std::marker::PhantomData, ptr }
}

/// These lists are opaque to Servo: it reads them with the functions below.
unsafe fn list<T: Copy>(items: &Vec<T>) -> JS::Handle<StackGCVector<T>> {
    JS::Handle { _phantom_0: std::marker::PhantomData, ptr: items as *const Vec<T> as *const StackGCVector<T> }
}

impl Policy {
    /// Call one of Servo's functions, which says `false` for an exception.
    unsafe fn ask<R>(&self, engine: &mut Ctx, f: impl FnOnce(&JSSecurityCallbacks) -> (bool, R)) -> Result<R, Value> {
        let cx = self.0;
        let realm = cx.realm_cell(&engine.current_host_realm()).expect("script runs in a realm of Servo's");
        cx.native(engine, realm, || match f(&*(*cx.0).settings.security) {
            (true, answer) => Ok(answer),
            _ => Err((*cx.0).exception.take().map_or(Value::Undefined, |thrown| crate::cells::from_js(thrown))),
        })
    }
}

impl CodePolicy for Policy {
    fn code_of(&self, engine: &mut Ctx, object: &Value) -> Result<Option<String>, Value> {
        let cx = self.0;
        // SAFETY: the engine lives no longer than the context.
        unsafe {
            self.ask(engine, |callbacks| {
                let Some(callback) = callbacks.codeForEvalGets else { return (true, None) };
                let mut code: *mut JSString = ptr::null_mut();
                let dest = JS::MutableHandle { _phantom_0: std::marker::PhantomData, ptr: &raw mut code };
                let done = callback(cx.raw(), handle(&cx.object(object)), dest);
                (done, (!code.is_null()).then(|| string_cell(code).text().to_owned()))
            })
        }
    }

    fn allows(&self, engine: &mut Ctx, code: DynamicCode) -> Result<bool, Value> {
        let cx = self.0;
        // SAFETY: as above. Collections do not free strings while Servo's function works with them,
        // because `frames` names them.
        unsafe {
            self.ask(engine, |callbacks| {
                let Some(callback) = callbacks.contentSecurityPolicyAllows else { return (true, true) };
                let text = |text: String| (*(&raw mut (*cx.0).cells)).string(Value::from_string(text));
                let kind = match code.kind {
                    CodeKind::DirectEval => JS::CompilationType::DirectEval,
                    CodeKind::IndirectEval => JS::CompilationType::IndirectEval,
                    CodeKind::Function => JS::CompilationType::Function,
                };
                let (source, body) = (text(code.source), text(code.body));
                let params: Vec<*mut JSString> = code.params.into_iter().map(text).collect();
                let args: Vec<JS::Value> = code.param_args.iter().map(|arg| cx.to_js(arg)).collect();
                let body_arg = cx.to_js(&code.body_arg);
                let strings = params.iter().chain([&source, &body]).map(|text| crate::jsval::StringValue(&**text));
                let roots: Vec<JS::Value> = strings.chain(args.iter().copied()).chain([body_arg]).collect();
                let frames = &raw mut (*cx.0).frames;
                (*frames).push((roots.as_ptr(), roots.len()));
                let mut allowed = false;
                let done = callback(
                    cx.raw(),
                    JS::RuntimeCode::JS,
                    handle(&source),
                    kind,
                    list(&params),
                    handle(&body),
                    list(&args),
                    handle(&body_arg),
                    &mut allowed,
                );
                (*frames).pop();
                (done, allowed)
            })
        }
    }
}

/// Whether the page's policy lets the running realm compile WebAssembly.
pub(crate) unsafe fn may_compile_wasm(cx: Cx, engine: &mut Ctx) -> Result<bool, Value> {
    if (*cx.0).settings.security.is_null() {
        return Ok(true);
    }
    Policy(cx).ask(engine, |callbacks| {
        let Some(callback) = callbacks.contentSecurityPolicyAllows else { return (true, true) };
        // There is no text to look at.
        let text: *mut JSString = ptr::null_mut();
        let (params, args, body_arg) = (Vec::new(), Vec::new(), crate::jsval::UndefinedValue());
        let mut allowed = false;
        let done = callback(
            cx.raw(),
            JS::RuntimeCode::WASM,
            handle(&text),
            JS::CompilationType::Undefined,
            list::<*mut JSString>(&params),
            handle(&text),
            list::<JS::Value>(&args),
            handle(&body_arg),
            &mut allowed,
        );
        (done, allowed)
    })
}

type Strings = JS::StackGCVector<*mut JSString, js::TempAllocPolicy>;
type Values = JS::StackGCVector<JS::Value, js::TempAllocPolicy>;

pub unsafe fn StackGCVectorStringLength(list: JS::Handle<Strings>) -> u32 {
    (*(list.ptr as *const Vec<*mut JSString>)).len() as u32
}

pub unsafe fn StackGCVectorStringAtIndex(list: JS::Handle<Strings>, at: u32) -> *const *mut JSString {
    (&*(list.ptr as *const Vec<*mut JSString>)).get(at as usize).map_or(ptr::null(), |item| item)
}

pub unsafe fn StackGCVectorValueLength(list: JS::Handle<Values>) -> u32 {
    (*(list.ptr as *const Vec<JS::Value>)).len() as u32
}

pub unsafe fn StackGCVectorValueAtIndex(list: JS::Handle<Values>, at: u32) -> *const JS::Value {
    (&*(list.ptr as *const Vec<JS::Value>)).get(at as usize).map_or(ptr::null(), |item| item)
}

// Options. The engine decides itself what it compiles to machine code, and when.

/// Servo writes its options to this place.
pub unsafe fn ContextOptionsRef(cx: *mut JSContext) -> *mut JS::ContextOptions {
    &raw mut (*Cx::of(cx).0).settings.options
}

pub unsafe fn DisableJitBackend() {}

pub unsafe fn JS_SetGlobalJitCompilerOption(_cx: *mut JSContext, _option: JSJitCompilerOption, _value: u32) {}

pub unsafe fn JS_SetOffthreadIonCompilationEnabled(_cx: *mut JSContext, _enabled: bool) {}

/// The JIT gets to know Servo's getters and methods through `JSJitInfo` alone.
pub unsafe fn SetDOMCallbacks(cx: *mut JSContext, callbacks: *const js::DOMCallbacks) {
    (*Cx::of(cx).0).settings.is_error = callbacks.as_ref().and_then(|callbacks| callbacks.instanceClassIsError);
}

/// Whether objects of `class` are errors to scripts, with a stack.
pub(crate) unsafe fn is_error_class(cx: Cx, class: *const JSClass) -> bool {
    (*cx.0).settings.is_error.is_some_and(|is_error| is_error(class))
}

/// SpiderMonkey asks these for weak maps with an object of Servo's as the key. An object keeps its
/// cell here for as long as anything knows it.
pub unsafe fn SetPreserveWrapperCallbacks(
    _cx: *mut JSContext,
    _preserve: js::PreserveWrapperCallback,
    _released: js::HasReleasedWrapperCallback,
) {
}

/// The name of the build, which goes with cached machine code. There is none here.
pub unsafe fn SetProcessBuildIdOp(_op: JS::BuildIdOp) {}

pub unsafe fn SetBuildId(_id: *mut JS::BuildIdCharVector, _chars: *const c_char, _length: usize) -> bool {
    unreachable!("nobody asked for the name of the build");
}

// Memory reports

static MEASURE: OnceLock<WantToMeasure> = OnceLock::new();

/// Which of Servo's objects a report covers. Servo measures those itself.
pub unsafe fn InitializeMemoryReporter(measure: WantToMeasure) {
    let _ = MEASURE.set(measure);
}

/// The engine counts its memory as a whole, for all threads of the process.
pub unsafe fn CollectServoSizes(_cx: *mut JSContext, sizes: *mut JS::ServoSizes, _size: GetSize) -> bool {
    let objects = lumen_js::embed::live_objects() as usize * SMALL_OBJECT;
    (*sizes).gcHeapUsed += lumen_js::Engine::heap_bytes().unwrap_or(objects);
    true
}

/// What an object takes at least, for when the engine does not have the allocator to ask.
const SMALL_OBJECT: usize = 64;

unsafe extern "C" fn no_size(_at: *const c_void) -> usize {
    0
}

pub unsafe fn GetDebuggerMallocSizeOf(_cx: *mut JSContext) -> mozilla::MallocSizeOf {
    Some(no_size)
}

// Small questions

pub unsafe fn GCTraceKindToAscii(kind: JS::TraceKind) -> *const c_char {
    match kind {
        JS::TraceKind::Object => c"JS Object",
        JS::TraceKind::BigInt => c"JS BigInt",
        JS::TraceKind::String => c"JS String",
        JS::TraceKind::Symbol => c"JS Symbol",
        JS::TraceKind::Script => c"JS Script",
        _ => c"JS Internal",
    }
    .as_ptr()
}

/// Only WebAssembly has errors that Servo reports by their number.
pub unsafe fn RUST_js_GetErrorMessage(_data: *mut c_void, _number: c_uint) -> *const JSErrorFormatString {
    ptr::null()
}
