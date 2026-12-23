//! Modules. Servo fetches them; this side asks for what each one needs, and links and runs them.

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::ffi::c_uint;
use std::ptr;
use std::rc::Rc;

use lumen_js::embed::{Ctx, HostImport, HostModule, HostModuleRequest, HostSource, Value};

use super::scripts::{referrer, script_data, utf8_text, ScriptData};
use crate::cells::{class, from_js, held, object_value, RealmCell};
use crate::context::{clear, Cx};
use crate::jsapi::mozilla::Utf8Unit;
use crate::jsapi::{JSClass, JSContext, JSObject, JSRuntime, JSScript, JSString, JS};
use crate::jsval::UndefinedValue;
use crate::natives::{new_function, new_holder, Behavior};

static MODULE_CLASS: JSClass = class(c"Module");
static REQUEST_CLASS: JSClass = class(c"ModuleRequestObject");
static LOADING_CLASS: JSClass = class(c"GraphLoadingState");

/// The functions of Servo's that take part.
#[derive(Default)]
pub struct Hooks {
    load: JS::ModuleLoadHook,
    metadata: JS::ModuleMetadataHook,
}

fn handle<T>(ptr: &T) -> JS::Handle<T> {
    JS::Handle { _phantom_0: std::marker::PhantomData, ptr }
}

/// Run `f` in the realm that the module or script belongs to.
unsafe fn within<R>(cx: Cx, realm: *mut RealmCell, f: impl FnOnce(&mut Ctx) -> R) -> R {
    let handle = (*realm).handle.clone();
    cx.engine().with_host_realm(&handle, f).expect("the realm of a module lives as long as the module")
}

// Module objects. Several of them can stand for one module.

unsafe fn module_object(cx: Cx, data: Rc<ScriptData>) -> *mut JSObject {
    let realm = data.realm;
    new_holder(cx, &MODULE_CLASS, realm, Box::new(data), &[])
}

unsafe fn module_data<'a>(object: *mut JSObject) -> &'a Rc<ScriptData> {
    held(object).expect("a module")
}

fn module_of(data: &ScriptData) -> &HostModule {
    data.module.get().expect("the data of a module")
}

unsafe fn made(cx: Cx, data: Rc<ScriptData>, module: Result<HostModule, Value>) -> *mut JSObject {
    let Some(module) = cx.check(module) else { return ptr::null_mut() };
    let _ = data.module.set(module);
    module_object(cx, data)
}

unsafe fn file_name<'a>(options: *const JS::ReadOnlyCompileOptions) -> Cow<'a, str> {
    let name = (*options)._base.filename_.data_;
    if name.is_null() { "".into() } else { std::ffi::CStr::from_ptr(name).to_string_lossy() }
}

pub unsafe fn CompileModule1(
    cx: *mut JSContext,
    options: *const JS::ReadOnlyCompileOptions,
    source: *mut JS::SourceText<Utf8Unit>,
) -> *mut JSObject {
    let cx = Cx::of(cx);
    let data = ScriptData::new(cx, cx.realm());
    let text = utf8_text(source);
    let name = file_name(options);
    let (line, column) = ((*options).lineno, (*options).column._base.max(1));
    let source = HostSource { text: &text, name: &name, line, column, data: Some(data.clone()) };
    let module = cx.with(|ctx| ctx.compile_host_module(&source));
    made(cx, data, module)
}

pub unsafe fn CompileJsonModule1(
    cx: *mut JSContext,
    options: *const JS::ReadOnlyCompileOptions,
    source: *mut JS::SourceText<Utf8Unit>,
) -> *mut JSObject {
    let cx = Cx::of(cx);
    let text = utf8_text(source);
    let name = file_name(options);
    let source = HostSource { text: &text, name: &name, line: (*options).lineno, column: 1, data: None };
    let module = cx.with(|ctx| {
        let value = ctx.parse_json_module(&source)?;
        Ok(ctx.new_default_export_module(value))
    });
    made(cx, ScriptData::new(cx, cx.realm()), module)
}

pub unsafe fn CreateDefaultExportSyntheticModule(cx: *mut JSContext, default: JS::Handle<JS::Value>) -> *mut JSObject {
    let cx = Cx::of(cx);
    let default = from_js(*default);
    let module = cx.with(|ctx| ctx.new_default_export_module(default));
    made(cx, ScriptData::new(cx, cx.realm()), Ok(module))
}

pub unsafe fn SetModulePrivate(module: *mut JSObject, value: *const JS::Value) {
    module_data(module).set_private(*value);
}

pub unsafe fn JS_GetModulePrivate(module: *mut JSObject, dest: JS::MutableHandleValue) {
    *dest.ptr = module_data(module).private();
}

pub unsafe fn GetModuleNamespace(cx: *mut JSContext, module: JS::Handle<*mut JSObject>) -> *mut JSObject {
    let (cx, data) = (Cx::of(cx), module_data(*module));
    let namespace = within(cx, data.realm, |ctx| ctx.host_module_namespace(module_of(data)));
    cx.object(&namespace)
}

// Servo's functions

pub unsafe fn SetModuleLoadHook(cx: *mut JSRuntime, hook: JS::ModuleLoadHook) {
    (*Cx::of(cx as *mut JSContext).0).module_hooks.load = hook;
}

pub unsafe fn GetModuleLoadHook(cx: *mut JSRuntime) -> JS::ModuleLoadHook {
    (*Cx::of(cx as *mut JSContext).0).module_hooks.load
}

pub unsafe fn SetModuleMetadataHook(cx: *mut JSRuntime, hook: JS::ModuleMetadataHook) {
    (*Cx::of(cx as *mut JSContext).0).module_hooks.metadata = hook;
}

// Requests

fn module_type(request: &HostModuleRequest) -> JS::ModuleType {
    match request.module_type.as_deref() {
        None => JS::ModuleType::JavaScript,
        Some("json") => JS::ModuleType::JSON,
        Some("css") => JS::ModuleType::CSS,
        Some("text") => JS::ModuleType::Text,
        Some("bytes") => JS::ModuleType::Bytes,
        Some(_) => JS::ModuleType::Unknown,
    }
}

unsafe fn request<'a>(object: *mut JSObject) -> &'a HostModuleRequest {
    held(object).expect("a module request")
}

pub unsafe fn GetModuleRequestSpecifier(cx: *mut JSContext, object: JS::Handle<*mut JSObject>) -> *mut JSString {
    (*Cx::of(cx).0).cells.string(Value::str(&request(*object).specifier))
}

pub unsafe fn GetModuleRequestType(_cx: *mut JSContext, object: JS::Handle<*mut JSObject>) -> JS::ModuleType {
    module_type(request(*object))
}

/// HostLoadImportedModule. If it fails at once, that is the pending exception.
unsafe fn load(cx: Cx, from: Rc<ScriptData>, wanted: HostModuleRequest, host_defined: JS::Value, payload: &Value) -> bool {
    if module_type(&wanted) == JS::ModuleType::Unknown {
        let kind = wanted.module_type.unwrap_or_default();
        cx.throw_error("TypeError", format!("'{kind}' is not a module type"));
        return false;
    }
    let Some(hook) = (*cx.0).module_hooks.load else {
        cx.throw_error("TypeError", "modules cannot be imported here");
        return false;
    };
    let realm = from.realm;
    let wanted = new_holder(cx, &REQUEST_CLASS, realm, Box::new(wanted), &[]);
    let from = referrer(cx, from);
    // These keep the objects while Servo's function runs.
    let _roots = (object_value(wanted), object_value(from as *mut JSObject));
    let payload = cx.to_js(payload);
    // TODO: the place of the import, which Servo does not look at.
    let column = JS::ColumnNumberOneOrigin { _base: 1 };
    hook(cx.raw(), handle(&from), handle(&wanted), handle(&host_defined), handle(&payload), 1, column)
}

// Loading what a module needs, and what that needs

/// GraphLoadingState. The object that holds it has the promise and Servo's own value in its slots.
struct Loading {
    pending: Cell<usize>,
    running: Cell<bool>,
    visited: RefCell<HashSet<HostModule>>,
}

const PROMISE: usize = 0;
const HOST_DEFINED: usize = 1;

unsafe fn slot(object: &Value, at: usize) -> JS::Value {
    let object = Cx::current().object(object);
    (&(*(object as *mut crate::cells::ObjectCell)).slots)[at]
}

unsafe fn loading<'a>(state: &'a Value) -> &'a Loading {
    held(Cx::current().object(state)).expect("the state of loading a graph")
}

pub unsafe fn LoadRequestedModules1(
    cx: *mut JSContext,
    module: JS::Handle<*mut JSObject>,
    host_defined: JS::Handle<JS::Value>,
    promise_out: JS::MutableHandle<*mut JSObject>,
) -> bool {
    let cx = Cx::of(cx);
    let data = module_data(*module).clone();
    super::provide_classes(cx, data.realm);
    let promise = within(cx, data.realm, |ctx| ctx.new_pending_promise());
    let state = Loading { pending: Cell::new(1), running: Cell::new(true), visited: RefCell::default() };
    let slots = [cx.to_js(&promise), *host_defined];
    let state = object_value(new_holder(cx, &LOADING_CLASS, data.realm, Box::new(state), &slots));
    let module = module_of(&data);
    visit(cx, &state, data.realm, module);
    *promise_out.ptr = cx.object(&promise);
    true
}

/// InnerModuleLoading.
unsafe fn visit(cx: Cx, state: &Value, realm: *mut RealmCell, module: &HostModule) {
    let progress = loading(state);
    let linked = within(cx, realm, |ctx| ctx.is_host_module_linked(module));
    if !linked && progress.visited.borrow_mut().insert(module.clone()) {
        let requests = within(cx, realm, |ctx| ctx.host_module_requests(module));
        progress.pending.set(progress.pending.get() + requests.len());
        for request in requests {
            let (found, data) = within(cx, realm, |ctx| {
                (ctx.host_module_dependency(module, &request), ctx.host_module_data(module))
            });
            if let Some(found) = found {
                visit(cx, state, realm, &found);
            } else {
                let data = data.and_then(|data| data.downcast::<ScriptData>().ok()).expect("made by CompileModule1");
                if !load(cx, data, request, slot(state, HOST_DEFINED), state) {
                    fail(cx, state);
                }
            }
            if !progress.running.get() {
                return;
            }
        }
    }
    progress.pending.set(progress.pending.get() - 1);
    if progress.pending.get() == 0 {
        progress.running.set(false);
        let promise = from_js(slot(state, PROMISE));
        cx.with(|ctx| ctx.resolve_promise_value(&promise, Value::Undefined));
    }
}

/// The pending exception ends the loading, or the `import()`, that `payload` stands for.
unsafe fn fail(cx: Cx, payload: &Value) {
    let thrown = (*cx.0).exception.take().map_or(Value::Undefined, |thrown| from_js(thrown));
    reject(cx, payload, thrown);
}

unsafe fn reject(cx: Cx, payload: &Value, reason: Value) {
    if held::<Loading>(cx.object(payload)).is_some() {
        if loading(payload).running.replace(false) {
            let promise = from_js(slot(payload, PROMISE));
            cx.with(|ctx| ctx.reject_promise_value(&promise, reason));
        }
    } else {
        cx.with(|ctx| ctx.reject_promise_value(payload, reason));
    }
}

/// The module says from now on that `wanted` leads to `found`. A script has no use for that.
unsafe fn connect(cx: Cx, from: &ScriptData, wanted: &HostModuleRequest, found: &ScriptData) {
    if let Some(module) = from.module.get() {
        within(cx, from.realm, |ctx| {
            if ctx.host_module_dependency(module, wanted).is_none() {
                ctx.set_host_module_dependency(module, wanted, module_of(found));
            }
        });
    }
}

pub unsafe fn FinishLoadingImportedModule(
    cx: *mut JSContext,
    from: JS::Handle<*mut JSScript>,
    wanted: JS::Handle<*mut JSObject>,
    payload: JS::Handle<JS::Value>,
    result: JS::Handle<*mut JSObject>,
    _use_promise: bool,
) -> bool {
    let cx = Cx::of(cx);
    let found = module_data(*result);
    connect(cx, script_data(*from), request(*wanted), found);
    let state = from_js(*payload);
    if loading(&state).running.get() {
        visit(cx, &state, found.realm, module_of(found));
    }
    true
}

/// Servo goes on itself with the module that an `import()` asked for.
pub unsafe fn FinishLoadingDynamicImportedModule(
    cx: *mut JSContext,
    from: JS::Handle<*mut JSScript>,
    wanted: JS::Handle<*mut JSObject>,
    _payload: JS::Handle<JS::Value>,
    result: JS::Handle<*mut JSObject>,
) -> bool {
    connect(Cx::of(cx), script_data(*from), request(*wanted), module_data(*result));
    true
}

pub unsafe fn FinishLoadingImportedModuleFailed(
    cx: *mut JSContext,
    payload: JS::Handle<JS::Value>,
    error: JS::Handle<JS::Value>,
) -> bool {
    reject(Cx::of(cx), &from_js(*payload), from_js(*error));
    true
}

pub unsafe fn FinishLoadingImportedModuleFailedWithPendingException(
    cx: *mut JSContext,
    payload: JS::Handle<JS::Value>,
) -> bool {
    fail(Cx::of(cx), &from_js(*payload));
    true
}

/// A script ran `import()`.
pub(crate) unsafe fn import(cx: Cx, engine: &mut Ctx, import: HostImport) {
    let from = import.data.and_then(|data| data.downcast::<ScriptData>().ok());
    // Not the realm of `from`, if that gave the text to the `eval` of another window.
    let active = engine.current_host_realm();
    let realm = cx.realm_cell(&active).expect("script runs in a realm of Servo's");
    cx.native(engine, realm, || {
        let from = match from {
            Some(from) if from.realm == realm => from,
            // The code of an `eval` is a script of its own, with the private value of the script
            // that called it.
            other => {
                let code = ScriptData::new(cx, realm);
                if let Some(caller) = other {
                    code.set_private(caller.private());
                }
                code
            }
        };
        if !load(cx, from, import.request, UndefinedValue(), &import.promise) {
            fail(cx, &import.promise);
        }
    });
}

// Linking and running

pub unsafe fn ModuleLink(cx: *mut JSContext, module: JS::Handle<*mut JSObject>) -> bool {
    let (cx, data) = (Cx::of(cx), module_data(*module));
    let linked = within(cx, data.realm, |ctx| ctx.link_host_module(module_of(data)));
    let Some(asking) = cx.check(linked) else { return false };
    let Some(hook) = (*cx.0).module_hooks.metadata else { return true };
    asking.iter().all(|module| {
        let (meta, data) =
            within(cx, data.realm, |ctx| (ctx.host_module_meta(module), ctx.host_module_data(module)));
        let data = data.and_then(|data| data.downcast::<ScriptData>().ok()).expect("made by CompileModule1");
        let module = module_object(cx, data);
        let _root = object_value(module);
        hook(cx.raw(), handle(&module), handle(&cx.object(&meta)))
    })
}

/// The result is a promise, also when the module fails at once.
pub unsafe fn ModuleEvaluate(
    cx: *mut JSContext,
    module: JS::Handle<*mut JSObject>,
    rval: JS::MutableHandleValue,
) -> bool {
    let cx = Cx::of(cx);
    clear(rval);
    let data = module_data(*module).clone();
    super::provide_classes(cx, data.realm);
    let promise = within(cx, data.realm, |ctx| ctx.evaluate_host_module(module_of(&data)));
    if cx.was_stopped() {
        return false;
    }
    *rval.ptr = cx.to_js(&promise);
    true
}

/// See that the failure of a module is reported. True if there is nothing to report now.
pub unsafe fn ThrowOnModuleEvaluationFailure(
    cx: *mut JSContext,
    promise: JS::Handle<*mut JSObject>,
    behavior: JS::ModuleErrorBehaviour,
) -> bool {
    if (*promise).is_null() {
        return false;
    }
    let cx = Cx::of(cx);
    let promise = object_value(*promise);
    match cx.engine().promise_state_for_host(&promise) {
        Some((2, reason)) if behavior == JS::ModuleErrorBehaviour::ThrowModuleErrorsSync => {
            cx.with(|ctx| ctx.mark_promise_handled(&promise));
            cx.throw(&reason);
            false
        }
        Some((1, _)) => true,
        _ => {
            // It waits at an `await` outside of functions.
            let report = Behavior { call: Some(report_rejection), construct: None };
            let report = new_function(cx, "", 1, report, None, ptr::null());
            let report = object_value(report);
            cx.with(|ctx| ctx.promise_react(&promise, Value::Undefined, report));
            true
        }
    }
}

/// What `*mut js::ScriptEnvironmentPreparer_Closure` points to: an error to report.
struct Report(JS::Value);

unsafe extern "C" fn report_rejection(cx: *mut JSContext, argc: c_uint, vp: *mut JS::Value) -> bool {
    let cx = Cx::of(cx);
    let error = if argc > 0 { *vp.add(2) } else { UndefinedValue() };
    if let Some(prepare) = (*cx.0).script_preparer {
        // Servo's function calls the one below, and reports what that leaves behind.
        let mut report = Report(error);
        let global = (*cx.realm()).global;
        prepare(handle(&global), &raw mut report as *mut _);
    }
    *vp = UndefinedValue();
    true
}

pub unsafe fn RegisterScriptEnvironmentPreparer(cx: *mut JSContext, hook: crate::glue::InvokeScriptPreparerHook) {
    (*Cx::of(cx).0).script_preparer = hook;
}

pub unsafe fn RunScriptEnvironmentPreparerClosure(
    cx: *mut JSContext,
    closure: *mut crate::jsapi::js::ScriptEnvironmentPreparer_Closure,
) -> bool {
    (*Cx::of(cx).0).exception = Some((*(closure as *mut Report)).0);
    false
}
