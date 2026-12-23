//! Promises, and the queue of microtasks that Servo runs.
//!
//! Servo's own microtasks and the engine's jobs share one order. The engine keeps its jobs, and
//! each of Servo's tasks remembers how many jobs came before it.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::rc::Rc;

use lumen_js::embed::{Ctx, HostJob, JobOrigin, Value};

use crate::cells::{from_js, object_value, ObjectCell};
use crate::context::Cx;
use crate::glue::{JobQueueTraps, RustJobQueue};
use crate::jsapi::{JSContext, JSObject, JSTracer, JS};
use crate::jsval::{ObjectValue, UndefinedValue};

/// The part of a context for microtasks.
pub struct Tasks {
    queue: *mut RustJobQueue,
    /// Servo's tasks, each with the number of engine jobs that were queued before it.
    host: VecDeque<(usize, JS::Value)>,
    /// How many engine jobs were taken out so far.
    taken: usize,
    /// The job that Servo is about to run. To Servo each job is the same object.
    current: Option<HostJob>,
    job_object: *mut JSObject,
}

impl Default for Tasks {
    fn default() -> Tasks {
        Tasks {
            queue: std::ptr::null_mut(),
            host: VecDeque::new(),
            taken: 0,
            current: None,
            job_object: std::ptr::null_mut(),
        }
    }
}

impl Tasks {
    pub unsafe fn trace(&mut self, tracer: *mut JSTracer) {
        crate::heap::trace_object(tracer, self.job_object);
        if !self.queue.is_null() {
            for (_, task) in &mut self.host {
                (*self.queue).mTraps.traceNonGCThingMicroTask.expect("a tracer")(tracer, task);
            }
        }
    }
}

unsafe fn tasks<'a>(cx: *mut JSContext) -> &'a mut Tasks {
    &mut (*Cx::of(cx).0).tasks
}

pub unsafe fn CreateJobQueue(traps: *const JobQueueTraps) -> *mut RustJobQueue {
    Box::into_raw(Box::new(RustJobQueue { vtable_: std::ptr::null(), mTraps: std::ptr::read(traps), draining: false }))
}

pub unsafe fn DeleteJobQueue(queue: *mut RustJobQueue) {
    drop(Box::from_raw(queue));
}

pub unsafe fn SetJobQueue(cx: *mut JSContext, queue: *mut JS::JobQueue) {
    tasks(cx).queue = queue as *mut RustJobQueue;
    let cx = Cx::of(cx);
    let ask = tasks(cx.raw()).queue.as_ref().and_then(|queue| queue.mTraps.getHostDefinedData);
    cx.engine().set_job_origin(ask.map(|ask| -> JobOrigin {
        Rc::new(move |_: &mut Ctx| {
            let (mut incumbent_global, mut data) = (std::ptr::null_mut(), std::ptr::null_mut());
            let handle = |ptr| JS::MutableHandle { _phantom_0: PhantomData, ptr };
            // SAFETY: the engine lives no longer than the context, and Servo sets a queue as long
            // as that exists. No objects are freed between the answer and its use.
            unsafe {
                ask(cx.raw(), handle(&mut incumbent_global), handle(&mut data));
                object_value(incumbent_global)
            }
        })
    }));
}

pub unsafe fn GetJobQueue(cx: *mut JSContext) -> *mut JS::JobQueue {
    tasks(cx).queue as *mut JS::JobQueue
}

// Hints for SpiderMonkey's compiler.

pub unsafe fn JobQueueIsEmpty(_cx: *mut JSContext) {}
pub unsafe fn JobQueueMayNotBeEmpty(_cx: *mut JSContext) {}

pub unsafe fn EnqueueMicroTask(cx: *mut JSContext, task: *const JS::GenericMicroTask) -> bool {
    assert!(!(*task).is_object(), "the engine queues its own jobs");
    let before = tasks(cx).taken + Cx::of(cx).engine().job_count();
    tasks(cx).host.push_back((before, *task));
    Cx::of(cx).engine().host_task_queued();
    true
}

pub unsafe fn HasAnyMicroTasks(cx: *mut JSContext) -> bool {
    !tasks(cx).host.is_empty() || Cx::of(cx).engine().job_count() != 0
}

pub unsafe fn JS_DequeueNextMicroTask(cx: *mut JSContext, task: JS::MutableHandle<JS::GenericMicroTask>) {
    let cx = Cx::of(cx);
    if let Some((before, next)) = tasks(cx.raw()).host.front().copied() {
        if before <= tasks(cx.raw()).taken {
            tasks(cx.raw()).host.pop_front();
            *task.ptr = next;
            return;
        }
    }
    let Some(job) = cx.engine().take_job() else {
        *task.ptr = UndefinedValue();
        return;
    };
    if tasks(cx.raw()).job_object.is_null() {
        let object = cx.with(|ctx| ctx.plain_object(&[]));
        tasks(cx.raw()).job_object = cx.object(&object);
    }
    let tasks = tasks(cx.raw());
    tasks.taken += 1;
    tasks.current = Some(job);
    *task.ptr = ObjectValue(tasks.job_object);
}

pub unsafe fn IsJSMicroTask(task: *const JS::GenericMicroTask) -> bool {
    (*task).is_object()
}

pub unsafe fn ToMaybeWrappedJSMicroTask(task: *const JS::GenericMicroTask) -> *mut JS::JSMicroTask {
    (*task).to_object()
}

/// The global of the realm that the job runs in, or null if that is gone or the job does nothing.
pub unsafe fn GetExecutionGlobalFromJSMicroTask(_job: *mut JS::JSMicroTask) -> *mut JSObject {
    let cx = Cx::current();
    let Some(job) = &tasks(cx.raw()).current else { return std::ptr::null_mut() };
    let realm = cx.engine().job_realm(job);
    realm.and_then(|realm| cx.realm_cell(&realm)).map_or(std::ptr::null_mut(), |realm| (*realm).global)
}

/// The incumbent global at the time of `then`, for a reaction that is a function of Servo's, such
/// as `postMessage`. Other jobs have none: Servo finds it by the script that runs.
pub unsafe fn MaybeGetHostDefinedDataFromJSMicroTask(
    _job: *mut JS::JSMicroTask,
    incumbent_global: JS::MutableHandleObject,
    data: JS::MutableHandleObject,
) -> bool {
    let cx = Cx::current();
    let origin = tasks(cx.raw()).current.as_ref().map(|job| job.origin());
    *incumbent_global.ptr = match origin {
        Some(global @ Value::Obj(_)) => cx.object(&global),
        _ => std::ptr::null_mut(),
    };
    *data.ptr = std::ptr::null_mut();
    true
}

/// The promise of the job, or null if there is none that Servo has seen. Servo asks only for what
/// it has set on the promise.
pub unsafe fn MaybeGetPromiseFromJSMicroTask(_job: *mut JS::JSMicroTask) -> *mut JSObject {
    let cx = Cx::current();
    let Some(job) = &tasks(cx.raw()).current else { return std::ptr::null_mut() };
    match job.promise() {
        promise @ Value::Obj(_) => (*cx.0).cells.known(promise).unwrap_or(std::ptr::null_mut()),
        _ => std::ptr::null_mut(),
    }
}

pub unsafe fn RunJSMicroTask(cx: *mut JSContext, _job: JS::Handle<*mut JS::JSMicroTask>) -> bool {
    let Some(job) = tasks(cx).current.take() else { return true };
    let is_last = tasks(cx).host.is_empty();
    Cx::of(cx).with(|ctx| ctx.run_host_job(job, is_last));
    !Cx::of(cx).was_stopped()
}

pub unsafe fn ClearKeptObjects(cx: *mut JSContext) {
    Cx::of(cx).with(|ctx| ctx.clear_kept_objects());
}

pub unsafe fn SetPromiseRejectionTrackerCallback(
    cx: *mut JSContext,
    callback: JS::PromiseRejectionTrackerCallback,
    data: *mut c_void,
) {
    let cx = Cx::of(cx);
    cx.engine().set_rejection_tracker(callback.map(|callback| -> Rc<dyn Fn(&mut Ctx, &Value, bool)> {
        Rc::new(move |engine: &mut Ctx, promise: &Value, handled: bool| {
            // SAFETY: the engine lives no longer than the context, and Servo's callback no shorter.
            unsafe {
                let realm = engine.promise_realm(promise).and_then(|realm| cx.realm_cell(&realm));
                let Some(realm) = realm else { return };
                let state = if handled {
                    JS::PromiseRejectionHandlingState::Handled
                } else {
                    JS::PromiseRejectionHandlingState::Unhandled
                };
                // TODO: whether the script comes from another site, which hides its errors.
                let muted = false;
                cx.native(engine, realm, || {
                    let promise = cx.object(promise);
                    let promise = JS::Handle { _phantom_0: std::marker::PhantomData, ptr: &promise };
                    callback(cx.raw(), muted, promise, state, data);
                });
            }
        })
    }));
}

// Promises

unsafe fn made(cx: Cx, promise: Result<Value, Value>) -> *mut JSObject {
    cx.check(promise).map_or(std::ptr::null_mut(), |promise| cx.object(&promise))
}

/// `new Promise(executor)`, or a pending promise if `executor` is null.
pub unsafe fn NewPromiseObject(cx: *mut JSContext, executor: JS::HandleObject) -> *mut JSObject {
    let (cx, executor) = (Cx::of(cx), object_value(*executor));
    let promise = cx.with(|ctx| {
        let promise = ctx.new_pending_promise();
        if !matches!(executor, Value::Null) {
            let (resolve, reject) = ctx.promise_resolvers(&promise);
            if let Err(thrown) = ctx.invoke(executor, Value::Undefined, &[resolve, reject]) {
                ctx.reject_promise_value(&promise, thrown);
            }
        }
        Ok(promise)
    });
    made(cx, promise)
}

pub unsafe fn CallOriginalPromiseResolve(cx: *mut JSContext, value: JS::HandleValue) -> *mut JSObject {
    let (cx, value) = (Cx::of(cx), from_js(*value));
    let promise = cx.with(|ctx| ctx.promise_resolved_with(value));
    made(cx, promise)
}

pub unsafe fn CallOriginalPromiseReject(cx: *mut JSContext, reason: JS::HandleValue) -> *mut JSObject {
    let (cx, reason) = (Cx::of(cx), from_js(*reason));
    let promise = cx.with(|ctx| {
        let promise = ctx.new_pending_promise();
        ctx.reject_promise_value(&promise, reason);
        promise
    });
    cx.object(&promise)
}

pub unsafe fn ResolvePromise(cx: *mut JSContext, promise: JS::HandleObject, value: JS::HandleValue) -> bool {
    let (promise, value) = (object_value(*promise), from_js(*value));
    Cx::of(cx).with(|ctx| ctx.resolve_promise_value(&promise, value));
    true
}

pub unsafe fn RejectPromise(cx: *mut JSContext, promise: JS::HandleObject, reason: JS::HandleValue) -> bool {
    let (promise, reason) = (object_value(*promise), from_js(*reason));
    Cx::of(cx).with(|ctx| ctx.reject_promise_value(&promise, reason));
    true
}

pub unsafe fn AddPromiseReactions(
    cx: *mut JSContext,
    promise: JS::HandleObject,
    on_fulfilled: JS::HandleObject,
    on_rejected: JS::HandleObject,
) -> bool {
    let (promise, on_fulfilled, on_rejected) =
        (object_value(*promise), object_value(*on_fulfilled), object_value(*on_rejected));
    Cx::of(cx).with(|ctx| ctx.promise_react(&promise, on_fulfilled, on_rejected));
    true
}

unsafe fn state(promise: *mut JSObject) -> Option<(u8, Value)> {
    Cx::current().engine().promise_state_for_host(&object_value(promise))
}

pub unsafe fn IsPromiseObject(object: JS::HandleObject) -> bool {
    state(*object).is_some()
}

pub unsafe fn GetPromiseState(promise: JS::HandleObject) -> JS::PromiseState {
    match state(*promise) {
        Some((1, _)) => JS::PromiseState::Fulfilled,
        Some((2, _)) => JS::PromiseState::Rejected,
        _ => JS::PromiseState::Pending,
    }
}

pub unsafe fn JS_GetPromiseResult(promise: JS::HandleObject, result: JS::MutableHandleValue) {
    *result.ptr = match state(*promise) {
        Some((1 | 2, value)) => Cx::current().to_js(&value),
        _ => UndefinedValue(),
    };
}

pub unsafe fn GetPromiseIsHandled(promise: JS::HandleObject) -> bool {
    Cx::current().engine().promise_is_handled(&object_value(*promise)).unwrap_or(false)
}

pub unsafe fn SetAnyPromiseIsHandled(cx: *mut JSContext, promise: JS::HandleObject) -> bool {
    Cx::of(cx).with(|ctx| ctx.mark_promise_handled(&object_value(*promise)));
    true
}

pub unsafe fn GetPromiseUserInputEventHandlingState(promise: *mut JSObject) -> JS::PromiseUserInputEventHandlingState {
    (*(promise as *mut ObjectCell)).user_input
}

pub unsafe fn SetPromiseUserInputEventHandlingState(
    promise: JS::HandleObject,
    state: JS::PromiseUserInputEventHandlingState,
) -> bool {
    (*(*promise as *mut ObjectCell)).user_input = state;
    true
}
