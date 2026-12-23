//! What WebAssembly needs of Servo: modules straight from the network, a task when another thread has
//! compiled one, and the page's policy.

use std::ffi::{c_char, c_void};
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use lumen_js::embed::{Ctx, RealmHandle, Value};
use lumen_wasm::{Compiled, Done, Host, Options};

use super::settings::may_compile_wasm;
use crate::cells::from_js;
use crate::context::Cx;
use crate::glue::{DispatchablePointer, RustDispatchToEventLoopCallback};
use crate::jsapi::{JSContext, JSObject, JS};

/// Give the active realm its `WebAssembly`.
pub(crate) unsafe fn install(cx: Cx) {
    let host = (*(&raw mut (*cx.0).wasm)).host.get_or_insert_with(|| Rc::new(Servo(cx))).clone();
    cx.with(|ctx| lumen_wasm::install(ctx, host));
}

/// The part of the context that belongs to WebAssembly.
#[derive(Default)]
pub struct Wasm {
    host: Option<Rc<Servo>>,
    consume: JS::ConsumeStreamCallback,
    event_loop: Arc<Mutex<EventLoop>>,
    /// What to do with the modules that other threads compile, by number.
    waiting: Vec<(u64, Waiting<Result<Compiled, String>>)>,
    last: u64,
}

/// Servo's way to a task in its event loop. It is good until the context goes away.
#[derive(Default)]
struct EventLoop(Option<(RustDispatchToEventLoopCallback, *mut c_void)>);

// SAFETY: Servo made this for other threads to use.
unsafe impl Send for EventLoop {}

struct Waiting<T> {
    realm: RealmHandle,
    done: Done<T>,
}

impl<T> Waiting<T> {
    fn new(ctx: &mut Ctx, done: Done<T>) -> Waiting<T> {
        Waiting { realm: ctx.current_host_realm(), done }
    }

    /// Go on in the realm that waits, if it is still there. Servo calls this between scripts.
    unsafe fn go_on(self, cx: Cx, result: T) {
        let Some(realm) = cx.realm_cell(&self.realm) else { return };
        let outer = super::EnterRealm(cx.raw(), (*realm).global);
        cx.with(|ctx| (self.done)(ctx, result));
        super::LeaveRealm(cx.raw(), outer);
    }
}

/// A module that another thread has compiled.
struct Finished {
    number: u64,
    result: Result<Compiled, String>,
}

pub struct Servo(Cx);

impl Host for Servo {
    fn allows(&self, ctx: &mut Ctx) -> Result<bool, Value> {
        // SAFETY: the engine lives no longer than the context.
        unsafe { may_compile_wasm(self.0, ctx) }
    }

    fn can_read(&self) -> bool {
        true
    }

    fn read(&self, ctx: &mut Ctx, response: &Value, done: Done<Result<Vec<u8>, Value>>) -> Result<(), Value> {
        let cx = self.0;
        if !matches!(response, Value::Obj(_)) {
            return Err(ctx.make_error("TypeError", "expected a Response or a promise of one"));
        }
        let stream = Box::into_raw(Box::new(Stream { cx, bytes: Vec::new(), waiting: Waiting::new(ctx, done) }));
        // SAFETY: as above. Servo has the stream until it says that it is at its end; an exception
        // means that it did not take it.
        unsafe {
            let consume = (*cx.0).wasm.consume.expect("Servo reads streams");
            let realm = cx.realm_cell(&ctx.current_host_realm()).expect("script runs in a realm of Servo's");
            let started = cx.native(ctx, realm, || {
                let object: *mut JSObject = cx.object(response);
                let object = JS::Handle { _phantom_0: std::marker::PhantomData, ptr: &raw const object };
                consume(cx.raw(), object, JS::MimeType::Wasm, stream as *mut JS::StreamConsumer)
            });
            if started {
                return Ok(());
            }
            drop(Box::from_raw(stream));
            Err((*cx.0).exception.take().map_or(Value::Undefined, |thrown| from_js(thrown)))
        }
    }

    fn compile(&self, ctx: &mut Ctx, bytes: Vec<u8>, options: Options, done: Done<Result<Compiled, String>>) {
        let waiting = Waiting::new(ctx, done);
        // SAFETY: as above.
        let (number, event_loop) = unsafe {
            let wasm = &mut (*self.0 .0).wasm;
            wasm.last += 1;
            wasm.waiting.push((wasm.last, waiting));
            (wasm.last, wasm.event_loop.clone())
        };
        let compile = move || {
            let result = Compiled::new(&bytes, &options);
            let event_loop = event_loop.lock().unwrap();
            let Some((Some(dispatch), closure)) = event_loop.0 else { return };
            let finished = Box::into_raw(Box::new(Finished { number, result }));
            let task = Box::into_raw(Box::new(DispatchablePointer { ptr: finished as u64 }));
            // SAFETY: the context is there as long as its event loop is. `DispatchableRun` gets the
            // task, or nobody.
            unsafe {
                if !dispatch(closure, task) {
                    drop(Box::from_raw(finished));
                    drop(Box::from_raw(task));
                }
            }
        };
        std::thread::Builder::new().name("WebAssembly".into()).spawn(compile).expect("a thread");
    }
}

/// The body of a response on its way in.
struct Stream {
    cx: Cx,
    bytes: Vec<u8>,
    waiting: Waiting<Result<Vec<u8>, Value>>,
}

pub unsafe fn InitConsumeStreamCallback(
    cx: *mut JSContext,
    consume: JS::ConsumeStreamCallback,
    _report: JS::ReportStreamErrorCallback,
) {
    (*Cx::of(cx).0).wasm.consume = consume;
}

pub unsafe fn StreamConsumerConsumeChunk(consumer: *mut JS::StreamConsumer, begin: *const u8, length: usize) -> bool {
    if length != 0 {
        (*(consumer as *mut Stream)).bytes.extend_from_slice(std::slice::from_raw_parts(begin, length));
    }
    true
}

pub unsafe fn StreamConsumerStreamEnd(consumer: *mut JS::StreamConsumer) {
    let stream = *Box::from_raw(consumer as *mut Stream);
    stream.waiting.go_on(stream.cx, Ok(stream.bytes));
}

pub unsafe fn StreamConsumerStreamError(consumer: *mut JS::StreamConsumer, _code: usize) {
    let stream = *Box::from_raw(consumer as *mut Stream);
    let error = stream.cx.with(|ctx| ctx.make_error("TypeError", "the WebAssembly module did not arrive"));
    stream.waiting.go_on(stream.cx, Err(error));
}

/// Where a module comes from. Its functions have no positions that could name it.
pub unsafe fn StreamConsumerNoteResponseURLs(
    _consumer: *mut JS::StreamConsumer,
    _url: *const c_char,
    _source_map: *const c_char,
) {
}

pub unsafe fn SetUpEventLoopDispatch(
    cx: *mut JSContext,
    dispatch: RustDispatchToEventLoopCallback,
    _started: JS::AsyncTaskStartedCallback,
    _finished: JS::AsyncTaskFinishedCallback,
    closure: *mut c_void,
) {
    (*(&raw const (*Cx::of(cx).0).wasm.event_loop)).lock().unwrap().0 = Some((dispatch, closure));
}

/// Servo runs a task that a thread above gave it.
pub unsafe fn DispatchableRun(
    cx: *mut JSContext,
    task: *mut DispatchablePointer,
    shutting_down: JS::Dispatchable_MaybeShuttingDown,
) {
    let task = Box::from_raw(task);
    let finished = *Box::from_raw(task.ptr as *mut Finished);
    let cx = Cx::of(cx);
    let waiting = &mut *(&raw mut (*cx.0).wasm.waiting);
    let Some(at) = waiting.iter().position(|(number, _)| *number == finished.number) else { return };
    let (_, waiting) = waiting.remove(at);
    if shutting_down == JS::Dispatchable_MaybeShuttingDown::NotShuttingDown {
        waiting.go_on(cx, finished.result);
    }
}

/// The context goes away: no thread gives Servo a task from here on.
pub(crate) unsafe fn forget_event_loop(cx: Cx) {
    let wasm = &mut *(&raw mut (*cx.0).wasm);
    wasm.event_loop.lock().unwrap().0 = None;
    wasm.waiting.clear();
}
