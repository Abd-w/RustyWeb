//! Promises and the queue of microtasks, driven as Servo drives them. Not a test of the original
//! crate.

use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::ptr;

use mozjs::context::{JSContext, RawJSContext};
use mozjs::glue::{CreateJobQueue, DeleteJobQueue, JobQueueTraps};
use mozjs::jsapi::{
    CallArgs, GenericMicroTask, Handle, JSMicroTask, JSObject, JSTracer, MutableHandle, OnNewGlobalHookOption,
    PromiseRejectionHandlingState, PromiseState, Value,
};
use mozjs::jsval::{Int32Value, PrivateValue, UndefinedValue};
use mozjs::realm::AutoRealm;
use mozjs::rooted;
use mozjs::rust::wrappers2::{
    AddPromiseReactions, CallOriginalPromiseReject, CallOriginalPromiseResolve, ClearKeptObjects, EnqueueMicroTask,
    HasAnyMicroTasks, JS_AddInterruptCallback, JS_DefineFunction, JS_DequeueNextMicroTask, JS_NewFunction,
    JS_NewGlobalObject, JS_SetProperty, JS_GC, MapSet, NewMapObject, NewPromiseObject, RejectPromise, ResolvePromise,
    RunJSMicroTask, SetAnyPromiseIsHandled, SetJobQueue, SetPromiseRejectionTrackerCallback,
};
use mozjs::rust::{evaluate_script, CompileOptionsWrapper, HandleObject, JSEngine, RealmOptions, Runtime, SIMPLE_GLOBAL_CLASS};

thread_local! {
    static INCUMBENT: Cell<*mut JSObject> = const { Cell::new(ptr::null_mut()) };
    static LOG: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    static TRACED: RefCell<usize> = const { RefCell::new(0) };
}

fn log(text: impl Into<String>) {
    LOG.with(|log| log.borrow_mut().push(text.into()));
}

fn logged() -> String {
    LOG.with(|log| std::mem::take(&mut *log.borrow_mut()).join(" "))
}

unsafe extern "C" fn incumbent(_: *mut RawJSContext, global: MutableHandle<*mut JSObject>, _: MutableHandle<*mut JSObject>) -> bool {
    *global.ptr = INCUMBENT.get();
    true
}
unsafe extern "C" fn no_global(_: *mut RawJSContext, _: MutableHandle<*mut JSObject>) -> bool {
    true
}
unsafe extern "C" fn run_jobs(_: *mut RawJSContext) {}
unsafe extern "C" fn trace_task(_: *mut JSTracer, _: *mut Value) {
    TRACED.with(|traced| *traced.borrow_mut() += 1);
}

static TRAPS: JobQueueTraps = JobQueueTraps {
    getHostDefinedData: Some(incumbent),
    getHostDefinedGlobal: Some(no_global),
    runJobs: Some(run_jobs),
    traceNonGCThingMicroTask: Some(trace_task),
};

unsafe extern "C" fn note(cx: *mut RawJSContext, argc: u32, vp: *mut Value) -> bool {
    let args = CallArgs::from_vp(vp, argc);
    let cx = &mut JSContext::from_ptr(ptr::NonNull::new(cx).unwrap());
    let text = mozjs::rust::ToString(cx, mozjs::rust::HandleValue::from_raw(args.get(0)));
    log(mozjs::conversions::jsstr_to_string(cx, ptr::NonNull::new(text).unwrap()));
    args.rval().set(UndefinedValue());
    true
}

/// [`note`] that returns itself.
unsafe extern "C" fn note_itself(cx: *mut RawJSContext, argc: u32, vp: *mut Value) -> bool {
    let args = CallArgs::from_vp(vp, argc);
    let callee = args.callee();
    let done = note(cx, argc, vp);
    args.rval().set(mozjs::jsval::ObjectValue(callee));
    done
}

/// `task(n)`: queue one of our own microtasks.
unsafe extern "C" fn task(cx: *mut RawJSContext, argc: u32, vp: *mut Value) -> bool {
    let args = CallArgs::from_vp(vp, argc);
    let number = args.get(0).to_int32() as usize;
    let cx = &JSContext::from_ptr(ptr::NonNull::new(cx).unwrap());
    assert!(EnqueueMicroTask(cx, &PrivateValue((number * 8) as *const c_void)));
    args.rval().set(UndefinedValue());
    true
}

unsafe extern "C" fn tracker(
    _: *mut RawJSContext,
    _: bool,
    promise: Handle<*mut JSObject>,
    state: PromiseRejectionHandlingState,
    _: *mut c_void,
) {
    assert_eq!(mozjs::jsapi::GetPromiseState(promise), PromiseState::Rejected);
    log(if state == PromiseRejectionHandlingState::Handled { "handled" } else { "unhandled" });
}

unsafe extern "C" fn stop(_: *mut RawJSContext) -> bool {
    log("stop");
    false
}

unsafe fn checkpoint(cx: &mut JSContext) {
    assert!(run_jobs_until_stopped(cx));
}

/// Whether none was stopped.
unsafe fn run_jobs_until_stopped(cx: &mut JSContext) -> bool {
    rooted!(&in(cx) let mut task: GenericMicroTask);
    rooted!(&in(cx) let mut job: *mut JSMicroTask);
    while HasAnyMicroTasks(cx) {
        JS_DequeueNextMicroTask(cx, task.handle_mut());
        if !mozjs::jsapi::IsJSMicroTask(task.as_ptr()) {
            log(format!("task{}", task.get().to_private() as usize / 8));
            continue;
        }
        job.set(mozjs::jsapi::ToMaybeWrappedJSMicroTask(task.as_ptr()));
        rooted!(&in(cx) let global = mozjs::jsapi::GetExecutionGlobalFromJSMicroTask(job.get()));
        assert!(!global.get().is_null());
        rooted!(&in(cx) let mut origin: *mut JSObject);
        rooted!(&in(cx) let mut data: *mut JSObject);
        let (of_job, more) = (origin.handle_mut().into(), data.handle_mut().into());
        assert!(mozjs::jsapi::MaybeGetHostDefinedDataFromJSMicroTask(job.get(), of_job, more));
        if !origin.get().is_null() {
            assert_eq!(origin.get(), INCUMBENT.get());
            log("origin");
        }
        let mut realm = AutoRealm::new_from_handle(cx, global.handle());
        if !RunJSMicroTask(&mut realm, job.handle()) {
            return false;
        }
    }
    ClearKeptObjects(cx);
    true
}

unsafe fn run(cx: &mut JSContext, global: HandleObject, script: &str) -> String {
    rooted!(&in(cx) let mut result = UndefinedValue());
    let options = CompileOptionsWrapper::new(&cx, c"test".to_owned(), 1);
    assert!(evaluate_script(cx, global, script, result.handle_mut(), options).is_ok());
    checkpoint(cx);
    logged()
}

#[test]
fn promises() {
    let engine = JSEngine::init().unwrap();
    let mut runtime = Runtime::new(engine.handle());
    let remote = runtime.thread_safe_js_context();
    let context = runtime.cx();
    let hook = OnNewGlobalHookOption::FireOnNewGlobalHook;
    unsafe {
        rooted!(&in(context) let global =
            JS_NewGlobalObject(context, &SIMPLE_GLOBAL_CLASS, ptr::null_mut(), hook, &*RealmOptions::default()));
        let mut realm = AutoRealm::new_from_handle(context, global.handle());
        let cx: &mut JSContext = &mut realm;
        let queue = CreateJobQueue(&TRAPS);
        SetJobQueue(cx, queue as *mut _);
        SetPromiseRejectionTrackerCallback(cx, Some(tracker), ptr::null_mut());
        assert!(!JS_DefineFunction(cx, global.handle(), c"note".as_ptr(), Some(note), 1, 0).is_null());
        assert!(!JS_DefineFunction(cx, global.handle(), c"task".as_ptr(), Some(task), 1, 0).is_null());
        let global = global.handle();

        // Both kinds of tasks run in the order in which they were queued.
        let order = run(cx, global, "
            Promise.resolve().then(() => { note('a'); task(3); }).then(() => note('c'));
            task(1);
            Promise.resolve().then(() => note('b'));
            task(2);
            note('script');");
        assert_eq!(order, "script a task1 b task2 task3 c");
        let order = run(cx, global, "
            (async () => { note(1); await null; note(2); await null; note(3); })();
            (async () => { await null; note('x'); task(5); await null; note('y'); })();");
        assert_eq!(order, "1 2 x 3 task5 y");

        // The engine runs these on threads of their own. Our functions stay on this one.
        let order = run(cx, global, "
            (async function () { eval(''); note(typeof arguments); await null; task(6); note('later'); throw 1; })();
            function* g() { eval(''); yield note('g'); Array.from({ length: 200000 }, () => ({})); note('h'); }
            note([...g()].length);");
        assert_eq!(order, "object g h 1 later unhandled task6");

        // A job that calls one of Servo's functions knows where it comes from.
        INCUMBENT.set(global.get());
        let order = run(cx, global, "
            Promise.resolve().then(note.bind(null, 'bound'));
            Promise.resolve().then(() => note('script'));
            Promise.reject().catch(note.bind(null, 'caught'));
            Promise.resolve({ then: note.bind(null, 'then') });");
        assert_eq!(order, "unhandled handled origin bound script origin caught origin then");
        INCUMBENT.set(ptr::null_mut());

        // Rejections
        assert_eq!(run(cx, global, "Promise.reject(1).catch(() => note('caught'));"), "unhandled handled caught");
        assert_eq!(run(cx, global, "var p = Promise.reject(1);"), "unhandled");
        assert_eq!(run(cx, global, "p.catch(() => {});"), "handled");
        assert_eq!(run(cx, global, "(async () => { throw 1; })();"), "unhandled");
        assert_eq!(run(cx, global, "class P extends Promise {}; new P((_, no) => no(1)).catch(() => {});"), "unhandled handled");

        // Our tasks are traced for as long as they wait.
        assert!(EnqueueMicroTask(cx, &PrivateValue(8 as *const c_void)));
        JS_GC(cx, mozjs::jsapi::GCReason::API);
        assert_eq!(TRACED.with(|traced| traced.replace(0)), 1);
        checkpoint(cx);
        assert_eq!(logged(), "task1");

        // Promises that native code makes and settles
        rooted!(&in(cx) let none = ptr::null_mut::<JSObject>());
        rooted!(&in(cx) let one = Int32Value(1));
        rooted!(&in(cx) let promise = NewPromiseObject(cx, none.handle()));
        assert!(mozjs::jsapi::IsPromiseObject(promise.handle().into()));
        assert!(!mozjs::jsapi::IsPromiseObject(global.into()));
        assert_eq!(mozjs::jsapi::GetPromiseState(promise.handle().into()), PromiseState::Pending);
        rooted!(&in(cx) let yes = JS_NewFunction(cx, Some(note_itself), 1, 0, c"yes".as_ptr()) as *mut JSObject);
        rooted!(&in(cx) let no = JS_NewFunction(cx, Some(note), 1, 0, c"no".as_ptr()) as *mut JSObject);
        assert!(AddPromiseReactions(cx, promise.handle(), yes.handle(), no.handle()));
        assert!(ResolvePromise(cx, promise.handle(), one.handle()));
        assert_eq!(mozjs::jsapi::GetPromiseState(promise.handle().into()), PromiseState::Fulfilled);
        rooted!(&in(cx) let mut result = UndefinedValue());
        mozjs::glue::JS_GetPromiseResult(promise.handle().into(), result.handle_mut().into());
        assert_eq!(result.get().to_int32(), 1);
        // What the handler returns is dropped: scripts cannot see it.
        let watch = "Object.defineProperty(Object.prototype, 'then', { get() { note('then'); }, configurable: true })";
        assert_eq!(run(cx, global, watch), "1");
        run(cx, global, "delete Object.prototype.then");

        rooted!(&in(cx) let promise = NewPromiseObject(cx, none.handle()));
        assert!(SetAnyPromiseIsHandled(cx, promise.handle()));
        assert!(RejectPromise(cx, promise.handle(), one.handle()));
        assert_eq!(logged(), "");
        assert!(mozjs::jsapi::GetPromiseIsHandled(promise.handle().into()));

        rooted!(&in(cx) let promise = CallOriginalPromiseReject(cx, one.handle()));
        assert!(SetAnyPromiseIsHandled(cx, promise.handle()));
        assert_eq!(logged(), "unhandled handled");
        rooted!(&in(cx) let value = mozjs::jsval::ObjectValue(promise.get()));
        assert_eq!(CallOriginalPromiseResolve(cx, value.handle()), promise.get());

        // Maps that native code fills
        rooted!(&in(cx) let map = NewMapObject(cx));
        assert!(MapSet(cx, map.handle(), one.handle(), value.handle()));
        rooted!(&in(cx) let map = mozjs::jsval::ObjectValue(map.get()));
        assert!(JS_SetProperty(cx, global, c"map".as_ptr(), map.handle()));
        let seen = "note(map instanceof Map); note(map.size); note(map.get(1) instanceof Promise)";
        assert_eq!(run(cx, global, seen), "true 1 true");

        // A job that is stopped, and an async function that is. The next script runs again.
        assert!(JS_AddInterruptCallback(cx, Some(stop)));
        rooted!(&in(cx) let mut result = UndefinedValue());
        for (script, stops_at_once) in [
            ("(async () => { while (true) await null; })(); 1", false),
            ("(async () => { await null; while (true) {} })(); 1", false),
            ("(async () => { while (true) {} })()", true),
        ] {
            let remote = remote.clone();
            let other = std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(30));
                remote.request_interrupt_callback();
            });
            let options = CompileOptionsWrapper::new(&cx, c"test".to_owned(), 1);
            let done = evaluate_script(cx, global, script, result.handle_mut(), options);
            assert_eq!(done.is_err(), stops_at_once, "{script}");
            assert_eq!(run_jobs_until_stopped(cx), stops_at_once, "{script}");
            other.join().unwrap();
            assert_eq!(run(cx, global, "note((() => 'goes on')())"), "stop goes on", "{script}");
        }

        SetJobQueue(cx, ptr::null_mut());
        DeleteJobQueue(queue);
    }
}
