//! WebAssembly with what Servo gives it: an event loop, streams, a policy and messages. Not a test
//! of the original crate.

use std::cell::RefCell;
use std::ffi::c_void;
use std::ptr;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::time::Duration;

use mozjs::context::{JSContext, RawJSContext};
use mozjs::conversions::jsstr_to_string;
use mozjs::glue::{CreateJobQueue, DeleteJobQueue, DispatchablePointer, JobQueueTraps, StreamConsumerConsumeChunk, StreamConsumerStreamEnd, StreamConsumerStreamError};
use mozjs::jsapi::{
    CallArgs, CloneDataPolicy, CompilationType, Dispatchable_MaybeShuttingDown, GenericMicroTask, Handle,
    JSMicroTask, JSObject, JSSecurityCallbacks, JSString, JSStructuredCloneCallbacks, JSTracer, MimeType,
    MutableHandle, OnNewGlobalHookOption, RuntimeCode, StackGCVector, StreamConsumer, StructuredCloneScope, Value,
    JS_STRUCTURED_CLONE_VERSION,
};
use mozjs::jsapi::js::TempAllocPolicy;
use mozjs::jsval::UndefinedValue;
use mozjs::realm::AutoRealm;
use mozjs::rooted;
use mozjs::rust::wrappers2::{
    CurrentGlobalOrNull, DispatchableRun, HasAnyMicroTasks, InitConsumeStreamCallback, JS_DefineFunction, JS_DequeueNextMicroTask,
    JS_GetProperty, JS_NewGlobalObject, JS_ReadStructuredClone, JS_SetSecurityCallbacks, JS_WriteStructuredClone, RunJSMicroTask,
    SetJobQueue, SetUpEventLoopDispatch,
};
use mozjs::rust::{
    evaluate_script, CompileOptionsWrapper, HandleObject, HandleValue, JSAutoStructuredCloneBufferWrapper, JSEngine,
    RealmOptions, Runtime, SIMPLE_GLOBAL_CLASS,
};

/// (module (func (export "add") (param i32 i32) (result i32) (i32.add (local.get 0) (local.get 1))))
const MODULE: &[u8] = b"\0asm\x01\0\0\0\x01\x07\x01\x60\x02\x7f\x7f\x01\x7f\x03\x02\x01\0\x07\x07\x01\x03add\0\0\x0a\x09\x01\x07\0\x20\0\x20\x01\x6a\x0b";

/// (module
///   (import "wasm:js-string" "length" (func $length (param externref) (result i32)))
///   (import "text" "hi" (global $hi externref))
///   (func (export "size") (param externref) (result i32) (call $length (local.get 0)))
///   (export "hi" (global $hi)))
const STRINGS: &[u8] = b"\x00asm\x01\x00\x00\x00\x01\x06\x01`\x01o\x01\x7f\x02$\x02\x0ewasm:js-string\x06length\x00\x00\x04text\x02hi\x03o\x00\x03\x02\x01\x00\x07\x0d\x02\x04size\x00\x01\x02hi\x03\x00\x0a\x08\x01\x06\x00 \x00\x10\x00\x0b\x00\x17\x04name\x01\x09\x01\x00\x06length\x07\x05\x01\x00\x02hi";

thread_local! {
    static LOG: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    /// The streams that the engine reads, with whether they end well.
    static STREAMS: RefCell<Vec<(*mut StreamConsumer, bool)>> = const { RefCell::new(Vec::new()) };
}

/// A task on its way from a thread of the engine.
struct Task(*mut DispatchablePointer);
// SAFETY: that is what it is for.
unsafe impl Send for Task {}

unsafe extern "C" fn dispatch(tasks: *mut c_void, task: *mut DispatchablePointer) -> bool {
    (*(tasks as *const Sender<Task>)).send(Task(task)).is_ok()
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

unsafe extern "C" fn note(cx: *mut RawJSContext, argc: u32, vp: *mut Value) -> bool {
    let args = CallArgs::from_vp(vp, argc);
    let cx = &mut JSContext::from_ptr(ptr::NonNull::new(cx).unwrap());
    let text = mozjs::rust::ToString(cx, HandleValue::from_raw(args.get(0)));
    let text = jsstr_to_string(cx, ptr::NonNull::new(text).unwrap());
    LOG.with(|log| log.borrow_mut().push(text));
    args.rval().set(UndefinedValue());
    true
}

/// An object with a `body` is a response. It arrives when there is nothing else to do.
unsafe extern "C" fn consume(
    cx: *mut RawJSContext,
    object: Handle<*mut JSObject>,
    kind: MimeType,
    consumer: *mut StreamConsumer,
) -> bool {
    assert!(kind == MimeType::Wasm);
    let cx = &mut JSContext::from_ptr(ptr::NonNull::new(cx).unwrap());
    rooted!(&in(cx) let mut body = UndefinedValue());
    let object = HandleObject::from_raw(object);
    assert!(JS_GetProperty(cx, object, c"body".as_ptr(), body.handle_mut()));
    if !body.is_boolean() {
        mozjs::error::throw_type_error(cx, c"not a response");
        return false;
    }
    STREAMS.with(|streams| streams.borrow_mut().push((consumer, body.to_boolean())));
    true
}

/// A policy against code from bytes, for as long as `forbidden` is true.
unsafe extern "C" fn allows(
    cx: *mut RawJSContext,
    code: RuntimeCode,
    _: Handle<*mut JSString>,
    _: CompilationType,
    _: Handle<StackGCVector<*mut JSString, TempAllocPolicy>>,
    _: Handle<*mut JSString>,
    _: Handle<StackGCVector<Value, TempAllocPolicy>>,
    _: Handle<Value>,
    allowed: *mut bool,
) -> bool {
    assert!(code == RuntimeCode::WASM);
    let cx = &mut JSContext::from_ptr(ptr::NonNull::new(cx).unwrap());
    rooted!(&in(cx) let global = CurrentGlobalOrNull(cx));
    rooted!(&in(cx) let mut forbidden = UndefinedValue());
    assert!(JS_GetProperty(cx, global.handle(), c"forbidden".as_ptr(), forbidden.handle_mut()));
    *allowed = !forbidden.to_boolean();
    true
}

static SECURITY: JSSecurityCallbacks =
    JSSecurityCallbacks { contentSecurityPolicyAllows: Some(allows), codeForEvalGets: None, subsumes: None };

static CLONE: JSStructuredCloneCallbacks = JSStructuredCloneCallbacks {
    read: None,
    write: None,
    reportError: None,
    readTransfer: None,
    writeTransfer: None,
    freeTransfer: None,
    canTransfer: None,
    sabCloned: None,
};

/// `clone(value)`: a message, with the policy of Servo.
unsafe extern "C" fn clone(cx: *mut RawJSContext, argc: u32, vp: *mut Value) -> bool {
    let args = CallArgs::from_vp(vp, argc);
    let cx = &mut JSContext::from_ptr(ptr::NonNull::new(cx).unwrap());
    let policy = CloneDataPolicy { allowIntraClusterClonableSharedObjects_: false, allowSharedMemoryObjects_: false };
    let scope = StructuredCloneScope::DifferentProcess;
    let buffer = JSAutoStructuredCloneBufferWrapper::new(scope, &CLONE);
    let data = &raw mut (*buffer.as_raw_ptr()).data_;
    let value = HandleValue::from_raw(args.get(0));
    rooted!(&in(cx) let none = UndefinedValue());
    rooted!(&in(cx) let mut result = UndefinedValue());
    let done = JS_WriteStructuredClone(cx, value, data, scope, &policy, &CLONE, ptr::null_mut(), none.handle())
        && JS_ReadStructuredClone(cx, data, JS_STRUCTURED_CLONE_VERSION, scope, result.handle_mut(), &policy, &CLONE, ptr::null_mut());
    args.rval().set(result.get());
    done
}

unsafe fn checkpoint(cx: &mut JSContext) {
    rooted!(&in(cx) let mut task: GenericMicroTask);
    rooted!(&in(cx) let mut job: *mut JSMicroTask);
    while HasAnyMicroTasks(cx) {
        JS_DequeueNextMicroTask(cx, task.handle_mut());
        job.set(mozjs::jsapi::ToMaybeWrappedJSMicroTask(task.as_ptr()));
        rooted!(&in(cx) let global = mozjs::jsapi::GetExecutionGlobalFromJSMicroTask(job.get()));
        let mut realm = AutoRealm::new_from_handle(cx, global.handle());
        assert!(RunJSMicroTask(&mut realm, job.handle()));
    }
}

/// Run a script, then give it `tasks` of its modules, and what it noted.
unsafe fn run(cx: &mut JSContext, global: HandleObject, arrived: &Receiver<Task>, tasks: usize, script: &str) -> String {
    rooted!(&in(cx) let mut result = UndefinedValue());
    let options = CompileOptionsWrapper::new(&cx, c"test".to_owned(), 1);
    assert!(evaluate_script(cx, global, script, result.handle_mut(), options).is_ok());
    checkpoint(cx);
    for (consumer, whole) in STREAMS.with(|streams| std::mem::take(&mut *streams.borrow_mut())) {
        let (start, end) = MODULE.split_at(20);
        assert!(StreamConsumerConsumeChunk(consumer, start.as_ptr(), start.len()));
        if whole {
            assert!(StreamConsumerConsumeChunk(consumer, end.as_ptr(), end.len()));
            StreamConsumerStreamEnd(consumer);
        } else {
            StreamConsumerStreamError(consumer, 1);
        }
        checkpoint(cx);
    }
    for _ in 0..tasks {
        let task = arrived.recv_timeout(Duration::from_secs(60)).expect("a module").0;
        DispatchableRun(cx, task, Dispatchable_MaybeShuttingDown::NotShuttingDown);
        checkpoint(cx);
    }
    LOG.with(|log| std::mem::take(&mut *log.borrow_mut()).join(" "))
}

#[test]
fn webassembly() {
    let engine = JSEngine::init().unwrap();
    let (send, arrived) = channel::<Task>();
    let mut runtime = Runtime::new(engine.handle());
    let context = runtime.cx();
    let hook = OnNewGlobalHookOption::FireOnNewGlobalHook;
    unsafe {
        JS_SetSecurityCallbacks(context, &SECURITY);
        SetUpEventLoopDispatch(context, Some(dispatch), None, None, &raw const send as *mut c_void);
        InitConsumeStreamCallback(context, Some(consume), None);
        rooted!(&in(context) let global =
            JS_NewGlobalObject(context, &SIMPLE_GLOBAL_CLASS, ptr::null_mut(), hook, &*RealmOptions::default()));
        let mut realm = AutoRealm::new_from_handle(context, global.handle());
        let cx: &mut JSContext = &mut realm;
        let queue = CreateJobQueue(&TRAPS);
        SetJobQueue(cx, queue as *mut _);
        assert!(!JS_DefineFunction(cx, global.handle(), c"note".as_ptr(), Some(note), 1, 0).is_null());
        assert!(!JS_DefineFunction(cx, global.handle(), c"clone".as_ptr(), Some(clone), 1, 0).is_null());
        let global = global.handle();
        let mut run = |tasks, script: &str| run(cx, global, &arrived, tasks, script);

        let bytes = format!("var forbidden = false; var bytes = new Uint8Array({MODULE:?});");
        assert_eq!(run(0, &bytes), "");
        let failed = "const failed = error => note(error.name);";

        // Other threads compile; the promises go on in tasks of the event loop.
        let seen = run(2, "
            WebAssembly.instantiate(bytes).then(({ instance }) => note(instance.exports.add(1, 2)));
            WebAssembly.compile(bytes.slice(0, 30)).catch(error => note(error.name));
            note('script');");
        assert!(["script 3 CompileError", "script CompileError 3"].contains(&&*seen), "{seen}");

        // Streams
        let seen = run(1, "WebAssembly.instantiateStreaming({ body: true }).then(({ instance }) => note(instance.exports.add(3, 4)));");
        assert_eq!(seen, "7");
        let seen = run(0, &format!("{{ {failed} WebAssembly.compileStreaming(Promise.resolve({{ body: false }})).catch(failed);
            WebAssembly.compileStreaming({{}}).catch(failed); WebAssembly.compileStreaming(1).catch(failed); }}"));
        assert_eq!(seen, "TypeError TypeError TypeError");

        // Messages
        let seen = run(0, "
            var module = new WebAssembly.Module(bytes);
            var copy = clone({ module }).module;
            note(copy instanceof WebAssembly.Module && copy !== module);
            note(new WebAssembly.Instance(copy).exports.add(5, 6));");
        assert_eq!(seen, "true 11");

        // Strings: the module keeps what it was compiled with.
        let strings = format!("var strings = new Uint8Array({STRINGS:?});
            var options = {{ builtins: ['js-string'], importedStringConstants: 'text' }};
            WebAssembly.instantiate(strings, {{}}, options).then(({{ instance, module }}) => {{
                note(instance.exports.size(instance.exports.hi.value));
                note(WebAssembly.Module.imports(clone(module)).length);
                note(new WebAssembly.Instance(clone(module)).exports.size('four'));
            }});
            note(WebAssembly.validate(strings) && WebAssembly.validate(strings, options));
            WebAssembly.instantiate(strings).catch(error => note(error.name));");
        assert_eq!(run(2, &strings), "true 2 0 4 TypeError");

        // The page's policy
        let seen = run(0, &format!("{{ {failed} forbidden = true;
            try {{ new WebAssembly.Module(bytes); }} catch (error) {{ failed(error); }}
            WebAssembly.compile(bytes).catch(failed); note(new WebAssembly.Instance(module).exports.add(7, 8)); }}"));
        assert_eq!(seen, "CompileError 15 CompileError");
        assert_eq!(run(1, "forbidden = false; WebAssembly.compile(bytes).then(() => note('again'));"), "again");

        // One that nobody waits for any more
        let script = "WebAssembly.compile(bytes).then(() => note('never'));";
        assert_eq!(run(0, script), "");
        SetJobQueue(cx, ptr::null_mut());
        DeleteJobQueue(queue);
    }
    drop(runtime);
    drop(arrived);
}
