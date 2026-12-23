//! Promises and their jobs for a host that has the queue of microtasks itself, such as the layer
//! under Servo. The engine still collects its own jobs; the host takes them out one at a time.

use std::rc::Rc;

use crate::embed_realms::RealmHandle;
use crate::eval::promise_fast::{JOB_REACTION, JOB_TASK, JOB_THENABLE};
use crate::interpreter::{Interp, Job};
use crate::value::{Callable, Value};

/// HostPromiseRejectionTracker: called when a promise without a handler is rejected, and again
/// with `true` when such a promise gets one, on the thread of the engine. It must not run script.
pub type RejectionTracker = Rc<dyn Fn(&mut Interp, &Value, bool)>;

/// HostMakeJobCallback: what the host wants to know again when the job runs, asked for while the
/// script that makes the job runs.
pub type JobOrigin = Rc<dyn Fn(&mut Interp) -> Value>;

/// A job that the host took out of the queue.
pub struct HostJob(Job);

impl HostJob {
    /// The promise that the job settles, or that belongs to the async function it resumes.
    pub fn promise(&self) -> &Value {
        if self.is_await() { &self.0.handler } else { &self.0.result }
    }

    /// What [`JobOrigin`] said, or undefined.
    pub fn origin(&self) -> Value {
        self.0.context.get().clone()
    }

    fn is_await(&self) -> bool {
        self.0.kind == JOB_REACTION && matches!(self.0.result, Value::Empty)
    }
}

impl Interp {
    /// Let `tracker` know of rejections, in place of the engine's own list of them.
    pub fn set_rejection_tracker(&mut self, tracker: Option<RejectionTracker>) {
        self.rejection_tracker = tracker;
    }

    /// Ask `origin` about jobs that call a function of the host or a bound one. A function of a
    /// script tells the host by itself where it comes from.
    pub fn set_job_origin(&mut self, origin: Option<JobOrigin>) {
        self.job_origin = origin;
    }

    #[inline]
    pub(crate) fn job_origin(&mut self, function: &Value, other: &Value) -> Option<Value> {
        self.job_origin.as_ref()?;
        let is_asked_for = |function: &Value| {
            let is_native = |object: &crate::value::Gc| matches!(object.borrow().call, Callable::NativeData(_) | Callable::Bound(_));
            function.as_obj().is_some_and(is_native)
        };
        if self.is_off_driver() || !(is_asked_for(function) || is_asked_for(other)) {
            return None;
        }
        let origin = self.job_origin.clone()?;
        Some(origin(self))
    }

    /// Call the tracker, if there is one.
    pub(crate) fn track_rejection(&mut self, promise: &Value, handled: bool) -> bool {
        let Some(tracker) = self.rejection_tracker.clone() else { return false };
        if self.is_off_driver() {
            let promise = promise.clone();
            let _ = self.on_driver(move |engine| {
                tracker(engine, &promise, handled);
                Ok(Value::Undefined)
            });
        } else {
            tracker(self, promise, handled);
        }
        true
    }

    pub fn job_count(&self) -> usize {
        self.microtasks.len()
    }

    pub fn take_job(&mut self) -> Option<HostJob> {
        self.microtasks.pop_front().map(HostJob)
    }

    /// The realm in which `job` runs script, or `None` if that realm is gone.
    pub fn job_realm(&mut self, job: &HostJob) -> Option<RealmHandle> {
        let handler = &job.0.handler;
        if matches!(job.0.kind, JOB_REACTION | JOB_TASK | JOB_THENABLE) {
            if let Some(function) = crate::embed::JsFunction::from_value(handler.clone()) {
                return self.function_host_realm(&function).ok();
            }
        }
        self.promise_realm(job.promise())
    }

    /// The realm that `promise` was made in, or `None` if it is gone.
    pub fn promise_realm(&mut self, promise: &Value) -> Option<RealmHandle> {
        let key = match &promise.as_obj()?.borrow().call {
            Callable::Promise(slot) => slot.realm_key,
            _ => return None,
        };
        self.host_realm_for_key(key)
    }

    /// Run a job. `is_last` says that no other task waits, neither here nor at the host: an async
    /// function may then continue at once behind an `await` instead of queueing a job for it.
    pub fn run_host_job(&mut self, job: HostJob, is_last: bool) {
        self.lang.promise.host_waits.set(!is_last);
        self.lang.promise.drain_job.set(is_last);
        self.run_job(job.0);
        self.lang.promise.drain_job.set(false);
    }

    /// The host has queued a task, which comes before the jobs that are made from now on.
    pub fn host_task_queued(&self) {
        self.lang.promise.host_waits.set(true);
    }

    /// ClearKeptObjects, which ends a checkpoint, and queue the cleanup jobs that are due.
    pub fn clear_kept_objects(&mut self) {
        self.weak_checkpoint();
    }

    pub fn new_pending_promise(&mut self) -> Value {
        self.new_promise()
    }

    /// `Promise.resolve(value)` with the original constructor.
    pub fn promise_resolved_with(&mut self, value: Value) -> Result<Value, Value> {
        self.promise_resolve_checked(value)
    }

    /// Resolve a pending promise as its resolving function does.
    pub fn resolve_promise_value(&mut self, promise: &Value, value: Value) {
        self.resolve_promise(promise, value);
    }

    pub fn reject_promise_value(&mut self, promise: &Value, reason: Value) {
        self.reject_promise(promise, reason);
    }

    /// PerformPromiseThen without a dependent promise: what the handlers return or throw is
    /// dropped, and no script can see that they ran.
    pub fn promise_react(&mut self, promise: &Value, on_fulfilled: Value, on_rejected: Value) {
        self.promise_then_into(promise, on_fulfilled, on_rejected, Value::Undefined);
    }

    /// The two functions that settle a pending promise.
    pub fn promise_resolvers(&mut self, promise: &Value) -> (Value, Value) {
        self.make_resolver_pair(promise)
    }
}
