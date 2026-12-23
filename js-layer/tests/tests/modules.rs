//! Modules, driven as Servo drives them. Not a test of the original crate.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::ptr::{self, NonNull};

use mozjs::context::{JSContext, RawJSContext};
use mozjs::conversions::jsstr_to_string;
use mozjs::glue::{CreateJobQueue, DeleteJobQueue, JS_GetPromiseResult, JS_GetModulePrivate, JS_GetScriptPrivate, JobQueueTraps};
use mozjs::jsapi::js::{GetFunctionNativeReserved, SetFunctionNativeReserved};
use mozjs::jsapi::{
    JS_GetFunctionObject, SetModuleLoadHook, SetModuleMetadataHook, SetModulePrivate,
    SetScriptPrivate, SetScriptPrivateReferenceHooks,
};
use mozjs::jsapi::{
    CallArgs, ColumnNumberOneOrigin, GenericMicroTask, Handle, JSMicroTask, JSObject, JSScript, JSTracer,
    ModuleErrorBehaviour, ModuleType, MutableHandle, OnNewGlobalHookOption, Value,
};
use mozjs::jsval::{ObjectValue, PrivateValue, UndefinedValue};
use mozjs::realm::AutoRealm;
use mozjs::rooted;
use mozjs::rust::wrappers2::{
    AddPromiseReactions, CompileJsonModule1, CompileModule1, CreateDefaultExportSyntheticModule,
    FinishLoadingDynamicImportedModule, FinishLoadingImportedModule,
    FinishLoadingImportedModuleFailedWithPendingException, GetModuleNamespace, GetModuleRequestSpecifier,
    GetModuleRequestType, HasAnyMicroTasks, JS_DefineFunction, JS_DefineProperty, JS_DequeueNextMicroTask,
    JS_ExecuteScript, JS_NewGlobalObject, JS_NewStringCopyN, LoadRequestedModules1, ModuleEvaluate, ModuleLink,
    NewFunctionWithReserved, RejectPromise, ResolvePromise, RunJSMicroTask, SetJobQueue,
    ThrowOnModuleEvaluationFailure, JS_GC,
};
use mozjs::rust::{
    transform_str_to_source_text, CompileOptionsWrapper, HandleValue, JSEngine, RealmOptions, Runtime,
    SIMPLE_GLOBAL_CLASS,
};

thread_local! {
    static LOG: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    /// The compiled modules by name. They are roots by way of the object that each is a property of.
    static MODULES: RefCell<HashMap<&'static str, usize>> = RefCell::default();
    /// Modules that finish loading later, as over a network.
    static LATER: RefCell<Vec<Box<dyn FnOnce(&mut JSContext)>>> = const { RefCell::new(Vec::new()) };
    static SLOW: Cell<bool> = const { Cell::new(false) };
    static REFERENCES: RefCell<HashMap<usize, isize>> = RefCell::default();
}

/// Each has an id, its place in this list, as its private value.
const DATA: &[(&str, &str)] = &[("data", "{ \"list\": [1, 2, 3] }"), ("broken", "{\n  \"list\": [1,, 3] }")];

const FILES: &[(&str, &str)] = &[
    ("none", ""),
    ("main", "import { a, count } from 'a'; import * as b from 'b'; import data from 'data' with { type: 'json' };
      log(a, count(), b.name, b.default(), data.list[1], import.meta.url); export const done = 'main';"),
    ("a", "import { name } from 'b'; let n = 0; export const a = 'a+' + name; export function count() { return ++n; }"),
    ("b", "import * as self from 'b'; export const name = 'b'; export default () => Object.keys(self).join('');"),
    ("cycle1", "import { two } from 'cycle2'; export let one = 1; export const sum = () => one + two;
      log('cycle1');"),
    ("cycle2", "import { sum } from 'cycle1'; export let two = 2; log('cycle2'); export const later = () => sum();"),
    ("waits", "import { sum } from 'cycle1'; log('before'); await null; await Promise.resolve(); log('after', sum()); export default 7;"),
    ("failing1", "import { two } from 'failing2'; export const one = 1; log('never');"),
    ("failing2", "import { one } from 'failing1'; export const two = 2; log('failing2'); one;"),
    ("throws", "log('throws'); throw new RangeError('from the module');"),
    ("needs-throws", "import 'throws'; log('never');"),
    ("throws-later", "await null; throw new RangeError('late');"),
    ("syntax", "import x from; "),
    ("unresolved", "import { missing } from 'a';"),
    ("no-file", "import 'not here';"),
    ("needs-syntax", "import 'syntax';"),
    ("dynamic", "log('dynamic'); const m = await import('waits'); log(m.default, import.meta.url);
      try { await import('throws'); } catch (error) { log(error.name); }
      try { await import('syntax'); } catch (error) { log(error.name); }
      try { await import('a', { with: { type: 'odd' } }); } catch (error) { log(error.name); }
      globalThis.fromModule = name => import(name);"),
];

fn log(text: impl Into<String>) {
    LOG.with(|log| log.borrow_mut().push(text.into()));
}

fn logged() -> String {
    LOG.with(|log| std::mem::take(&mut *log.borrow_mut()).join(" "))
}

unsafe extern "C" fn no_data(_: *mut RawJSContext, _: MutableHandle<*mut JSObject>, _: MutableHandle<*mut JSObject>) -> bool {
    true
}
unsafe extern "C" fn no_global(_: *mut RawJSContext, _: MutableHandle<*mut JSObject>) -> bool {
    true
}
unsafe extern "C" fn run_jobs(_: *mut RawJSContext) {}
unsafe extern "C" fn trace_task(_: *mut JSTracer, _: *mut Value) {}

static TRAPS: JobQueueTraps = JobQueueTraps {
    getHostDefinedData: Some(no_data),
    getHostDefinedGlobal: Some(no_global),
    runJobs: Some(run_jobs),
    traceNonGCThingMicroTask: Some(trace_task),
};

unsafe extern "C" fn log_native(cx: *mut RawJSContext, argc: u32, vp: *mut Value) -> bool {
    let args = CallArgs::from_vp(vp, argc);
    let cx = &mut JSContext::from_ptr(NonNull::new(cx).unwrap());
    for at in 0..argc {
        log(text_of(cx, HandleValue::from_raw(args.get(at))));
    }
    args.rval().set(UndefinedValue());
    true
}

unsafe fn text_of(cx: &mut JSContext, value: HandleValue) -> String {
    let text = mozjs::rust::ToString(cx, value);
    jsstr_to_string(cx, NonNull::new(text).unwrap())
}

unsafe extern "C" fn add_reference(value: *const Value) {
    REFERENCES.with(|all| *all.borrow_mut().entry((*value).to_private() as usize / 8).or_default() += 1);
}

unsafe extern "C" fn release_reference(value: *const Value) {
    REFERENCES.with(|all| *all.borrow_mut().entry((*value).to_private() as usize / 8).or_default() -= 1);
}

fn references(id: usize) -> isize {
    REFERENCES.with(|all| all.borrow().get(&id).copied().unwrap_or(0))
}

/// The module, or null with an exception.
unsafe fn module(cx: &mut JSContext, name: &str) -> *mut JSObject {
    if let Some(found) = MODULES.with(|all| all.borrow().get(name).copied()) {
        return found as *mut JSObject;
    }
    let Some(id) = FILES.iter().position(|(file, _)| *file == name) else {
        if let Some((file, text)) = DATA.iter().find(|(file, _)| *file == name) {
            let options = CompileOptionsWrapper::new(cx, CString::new(name).unwrap(), 1);
            let made = CompileJsonModule1(cx, options.ptr, &mut transform_str_to_source_text(text));
            return if made.is_null() { made } else { keep(cx, file, made) };
        }
        if name == "style" {
            rooted!(&in(cx) let value = mozjs::jsval::Int32Value(5));
            let made = CreateDefaultExportSyntheticModule(cx, value.handle());
            return keep(cx, "style", made);
        }
        mozjs::error::throw_type_error(cx, c"no such module");
        return ptr::null_mut();
    };
    let options = CompileOptionsWrapper::new(cx, CString::new(name).unwrap(), 1);
    let mut text = transform_str_to_source_text(FILES[id].1);
    rooted!(&in(cx) let made = CompileModule1(cx, options.ptr, &mut text));
    if made.is_null() {
        return ptr::null_mut();
    }
    SetModulePrivate(made.get(), &PrivateValue((id * 8) as *const c_void));
    keep(cx, FILES[id].0, made.get())
}

unsafe fn keep(cx: &mut JSContext, name: &'static str, made: *mut JSObject) -> *mut JSObject {
    rooted!(&in(cx) let made = made);
    rooted!(&in(cx) let value = ObjectValue(made.get()));
    rooted!(&in(cx) let global = mozjs::jsapi::CurrentGlobalOrNull(cx.raw_cx()));
    let key = CString::new(format!("module {name}")).unwrap();
    assert!(JS_DefineProperty(cx, global.handle(), key.as_ptr(), value.handle(), 0));
    MODULES.with(|all| all.borrow_mut().insert(name, made.get() as usize));
    made.get()
}

unsafe extern "C" fn load(
    cx: *mut RawJSContext,
    referrer: Handle<*mut JSScript>,
    request: Handle<*mut JSObject>,
    _host_defined: Handle<Value>,
    payload: Handle<Value>,
    _: u32,
    _: ColumnNumberOneOrigin,
) -> bool {
    let cx = &mut JSContext::from_ptr(NonNull::new(cx).unwrap());
    let request = mozjs::rust::Handle::from_raw(request);
    let referrer = mozjs::rust::Handle::from_raw(referrer);
    let payload = mozjs::rust::Handle::from_raw(payload);
    let name = GetModuleRequestSpecifier(cx, request);
    let name = jsstr_to_string(cx, NonNull::new(name).unwrap());
    let kind = GetModuleRequestType(cx, request);
    assert_eq!(kind == ModuleType::JSON, DATA.iter().any(|(file, _)| *file == name));
    let mut private = UndefinedValue();
    JS_GetScriptPrivate(referrer.get(), MutableHandle::from_marked_location(&mut private));
    assert!(!private.is_undefined(), "{name} is imported by something without an id");

    rooted!(&in(cx) let promise = payload.get().to_object());
    let dynamic = mozjs::rust::wrappers2::IsPromiseObject(promise.handle());
    if !SLOW.get() || dynamic {
        loaded(cx, &name, referrer, request, payload, dynamic);
        return true;
    }
    // Keep what the call needs in the way that Servo does.
    let kept = (
        Box::new(mozjs::jsapi::Heap::<*mut JSObject>::default()),
        Box::new(mozjs::jsapi::Heap::<*mut JSObject>::default()),
        Box::new(mozjs::jsapi::Heap::<Value>::default()),
    );
    kept.0.set(referrer.get() as *mut JSObject);
    kept.1.set(request.get());
    kept.2.set(payload.get());
    // The collector does not see these. The test makes no collection while it waits.
    LATER.with(|later| {
        later.borrow_mut().push(Box::new(move |cx| {
            rooted!(&in(cx) let referrer = kept.0.get() as *mut JSScript);
            rooted!(&in(cx) let request = kept.1.get());
            rooted!(&in(cx) let payload = kept.2.get());
            loaded(cx, &name, referrer.handle(), request.handle(), payload.handle(), false);
        }))
    });
    true
}

unsafe fn loaded(
    cx: &mut JSContext,
    name: &str,
    referrer: mozjs::rust::Handle<*mut JSScript>,
    request: mozjs::rust::Handle<*mut JSObject>,
    payload: HandleValue,
    dynamic: bool,
) {
    rooted!(&in(cx) let found = module(cx, name));
    if found.is_null() {
        FinishLoadingImportedModuleFailedWithPendingException(cx, payload);
        return;
    }
    if !dynamic {
        assert!(FinishLoadingImportedModule(cx, referrer, request, payload, found.handle(), true));
        return;
    }
    FinishLoadingDynamicImportedModule(cx, referrer, request, payload, found.handle());
    rooted!(&in(cx) let nothing = UndefinedValue());
    rooted!(&in(cx) let mut graph = ptr::null_mut::<JSObject>());
    assert!(LoadRequestedModules1(cx, found.handle(), nothing.handle(), graph.handle_mut()));
    then(cx, graph.handle(), link_and_run, found.get(), payload.get().to_object());
}

unsafe fn then(
    cx: &mut JSContext,
    promise: mozjs::rust::Handle<*mut JSObject>,
    next: unsafe extern "C" fn(*mut RawJSContext, u32, *mut Value) -> bool,
    module: *mut JSObject,
    result: *mut JSObject,
) {
    rooted!(&in(cx) let module = ObjectValue(module));
    rooted!(&in(cx) let result = ObjectValue(result));
    let make = |cx: &mut JSContext, native| {
        let function = NewFunctionWithReserved(cx, Some(native), 1, 0, ptr::null());
        let object = JS_GetFunctionObject(function);
        SetFunctionNativeReserved(object, 0, &module.get());
        SetFunctionNativeReserved(object, 1, &result.get());
        object
    };
    rooted!(&in(cx) let fulfilled = make(cx, next));
    rooted!(&in(cx) let rejected = make(cx, failed));
    assert!(AddPromiseReactions(cx, promise, fulfilled.handle(), rejected.handle()));
}

unsafe extern "C" fn failed(cx: *mut RawJSContext, argc: u32, vp: *mut Value) -> bool {
    let args = CallArgs::from_vp(vp, argc);
    let cx = &mut JSContext::from_ptr(NonNull::new(cx).unwrap());
    rooted!(&in(cx) let result = (*GetFunctionNativeReserved(args.callee(), 1)).to_object());
    RejectPromise(cx, result.handle(), HandleValue::from_raw(args.get(0)))
}

unsafe extern "C" fn link_and_run(cx: *mut RawJSContext, argc: u32, vp: *mut Value) -> bool {
    let args = CallArgs::from_vp(vp, argc);
    let cx = &mut JSContext::from_ptr(NonNull::new(cx).unwrap());
    rooted!(&in(cx) let module = (*GetFunctionNativeReserved(args.callee(), 0)).to_object());
    rooted!(&in(cx) let result = (*GetFunctionNativeReserved(args.callee(), 1)).to_object());
    if !ModuleLink(cx, module.handle()) {
        rooted!(&in(cx) let mut error = UndefinedValue());
        assert!(mozjs::rust::wrappers2::JS_GetPendingException(cx, error.handle_mut()));
        mozjs::rust::wrappers2::JS_ClearPendingException(cx);
        return RejectPromise(cx, result.handle(), error.handle());
    }
    rooted!(&in(cx) let mut value = UndefinedValue());
    assert!(ModuleEvaluate(cx, module.handle(), value.handle_mut()));
    rooted!(&in(cx) let promise = value.to_object());
    then(cx, promise.handle(), ran, module.get(), result.get());
    true
}

unsafe extern "C" fn ran(cx: *mut RawJSContext, argc: u32, vp: *mut Value) -> bool {
    let args = CallArgs::from_vp(vp, argc);
    let cx = &mut JSContext::from_ptr(NonNull::new(cx).unwrap());
    rooted!(&in(cx) let module = (*GetFunctionNativeReserved(args.callee(), 0)).to_object());
    rooted!(&in(cx) let result = (*GetFunctionNativeReserved(args.callee(), 1)).to_object());
    rooted!(&in(cx) let namespace = ObjectValue(GetModuleNamespace(cx, module.handle())));
    ResolvePromise(cx, result.handle(), namespace.handle())
}

unsafe extern "C" fn metadata(cx: *mut RawJSContext, module: Handle<*mut JSObject>, meta: Handle<*mut JSObject>) -> bool {
    let cx = &mut JSContext::from_ptr(NonNull::new(cx).unwrap());
    let mut private = UndefinedValue();
    JS_GetModulePrivate(module.get(), MutableHandle::from_marked_location(&mut private));
    let id = private.to_private() as usize / 8;
    let text = format!("url:{}", FILES[id].0);
    let text = JS_NewStringCopyN(cx, text.as_ptr() as *const _, text.len());
    rooted!(&in(cx) let value = mozjs::jsval::StringValue(&*text));
    JS_DefineProperty(cx, mozjs::rust::Handle::from_raw(meta), c"url".as_ptr(), value.handle(), 0)
}

unsafe fn checkpoint(cx: &mut JSContext) {
    rooted!(&in(cx) let mut task: GenericMicroTask);
    rooted!(&in(cx) let mut job: *mut JSMicroTask);
    while HasAnyMicroTasks(cx) {
        JS_DequeueNextMicroTask(cx, task.handle_mut());
        job.set(mozjs::jsapi::ToMaybeWrappedJSMicroTask(task.as_ptr()));
        rooted!(&in(cx) let global = mozjs::jsapi::GetExecutionGlobalFromJSMicroTask(job.get()));
        // As in Servo: such a job has nothing to run, or its page is gone.
        if global.is_null() {
            continue;
        }
        let mut realm = AutoRealm::new_from_handle(cx, global.handle());
        assert!(RunJSMicroTask(&mut realm, job.handle()));
    }
}

unsafe fn take_error(cx: &mut JSContext) -> String {
    rooted!(&in(cx) let mut error = UndefinedValue());
    assert!(mozjs::rust::wrappers2::JS_GetPendingException(cx, error.handle_mut()));
    mozjs::rust::wrappers2::JS_ClearPendingException(cx);
    text_of(cx, error.handle())
}

/// What `<script type=module>` does. The result is what got logged, and the error if there was one.
unsafe fn run(cx: &mut JSContext, name: &str) -> String {
    rooted!(&in(cx) let root = module(cx, name));
    if root.is_null() {
        return take_error(cx);
    }
    rooted!(&in(cx) let nothing = UndefinedValue());
    rooted!(&in(cx) let mut graph = ptr::null_mut::<JSObject>());
    assert!(LoadRequestedModules1(cx, root.handle(), nothing.handle(), graph.handle_mut()));
    while let Some(next) = LATER.with(|later| later.borrow_mut().pop()) {
        next(cx);
    }
    match mozjs::jsapi::GetPromiseState(graph.handle().into()) {
        mozjs::jsapi::PromiseState::Rejected => {
            rooted!(&in(cx) let mut reason = UndefinedValue());
            JS_GetPromiseResult(graph.handle().into(), reason.handle_mut().into());
            mozjs::rust::wrappers2::SetAnyPromiseIsHandled(cx, graph.handle());
            return format!("not loaded: {}", text_of(cx, reason.handle()));
        }
        state => assert_eq!(state, mozjs::jsapi::PromiseState::Fulfilled),
    }
    if !ModuleLink(cx, root.handle()) {
        return format!("not linked: {}", take_error(cx));
    }
    rooted!(&in(cx) let mut value = UndefinedValue());
    assert!(ModuleEvaluate(cx, root.handle(), value.handle_mut()));
    rooted!(&in(cx) let promise = value.to_object());
    if !ThrowOnModuleEvaluationFailure(cx, promise.handle(), ModuleErrorBehaviour::ThrowModuleErrorsSync) {
        let error = take_error(cx);
        log(format!("failed: {error}"));
    }
    checkpoint(cx);
    logged()
}

unsafe fn run_script(cx: &mut JSContext, text: &str, id: usize) -> String {
    let options = CompileOptionsWrapper::new(cx, c"script".to_owned(), 1);
    rooted!(&in(cx) let script = mozjs::rust::wrappers2::Compile1(cx, options.ptr, &mut transform_str_to_source_text(text)));
    assert!(!script.is_null());
    SetScriptPrivate(script.get(), &PrivateValue((id * 8) as *const c_void));
    rooted!(&in(cx) let mut value = UndefinedValue());
    assert!(JS_ExecuteScript(cx, script.handle(), value.handle_mut()));
    checkpoint(cx);
    logged()
}

#[test]
fn modules() {
    let engine = JSEngine::init().unwrap();
    let mut runtime = Runtime::new(engine.handle());
    let context = runtime.cx();
    let hook = OnNewGlobalHookOption::FireOnNewGlobalHook;
    unsafe {
        let queue = CreateJobQueue(&TRAPS);
        SetJobQueue(context, queue as *mut _);
        let rt = mozjs::jsapi::JS_GetRuntime(context.raw_cx());
        SetModuleLoadHook(rt, Some(load));
        SetModuleMetadataHook(rt, Some(metadata));
        SetScriptPrivateReferenceHooks(rt, Some(add_reference), Some(release_reference));
        rooted!(&in(context) let global =
            JS_NewGlobalObject(context, &SIMPLE_GLOBAL_CLASS, ptr::null_mut(), hook, &*RealmOptions::default()));
        let mut realm = AutoRealm::new_from_handle(context, global.handle());
        let cx = &mut *realm;
        JS_DefineFunction(cx, global.handle(), c"log".as_ptr(), Some(log_native), 1, 0);

        SLOW.set(true);
        assert_eq!(run(cx, "main"), "a+b 1 b defaultname 2 url:main");
        SLOW.set(false);
        assert_eq!(run(cx, "main"), "", "a module runs once");
        assert_eq!(references(1), 1);

        assert_eq!(run(cx, "waits"), "cycle2 cycle1 before after 3");
        assert!(run(cx, "failing1").starts_with("failing2 failed: ReferenceError"));
        assert!(run(cx, "failing2").starts_with("failed: ReferenceError"));
        assert_eq!(run(cx, "throws"), "throws failed: RangeError: from the module");
        assert_eq!(run(cx, "needs-throws"), "failed: RangeError: from the module");
        assert!(run(cx, "syntax").starts_with("SyntaxError"));
        assert!(run(cx, "needs-syntax").starts_with("not loaded: SyntaxError"));
        assert_eq!(run(cx, "no-file"), "not loaded: TypeError: no such module");
        assert!(run(cx, "unresolved").starts_with("not linked: SyntaxError"));
        assert_eq!(run(cx, "dynamic"), "dynamic 7 url:dynamic RangeError SyntaxError TypeError");

        let broken = "import('broken', { with: { type: 'json' } }).catch(e => log(e.name, e.stack.includes('broken:2:14')))";
        assert_eq!(run_script(cx, broken, 39), "SyntaxError true");

        // Code that a module or script made still knows where it comes from.
        assert_eq!(run_script(cx, "fromModule('style').then(m => log(m.default))", 40), "5");
        assert_eq!(run_script(cx, "import('b').then(m => log(m.name))", 41), "b");
        assert_eq!(run_script(cx, "eval(\"import('b')\").then(m => log(m.name))", 42), "b");
        assert_eq!(run_script(cx, "new Function('x', 'return import(x)')('b').then(m => log(m.name))", 43), "b");
        assert_eq!(run_script(cx, "globalThis.later = () => import('b')", 44), "");
        assert_eq!(run_script(cx, "later().then(m => log(m.name)); delete globalThis.later", 45), "b");
        JS_GC(cx, mozjs::jsapi::GCReason::API);
        assert_eq!((40..46).map(references).collect::<Vec<_>>(), [0; 6], "scripts that nothing knows are gone");

        SetJobQueue(cx, ptr::null_mut());
        DeleteJobQueue(queue);
    }
}
