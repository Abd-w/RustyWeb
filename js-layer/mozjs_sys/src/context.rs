//! What `*mut JSContext` points to: one engine and the state that Servo's side of it needs.

use std::cell::Cell;
use std::ptr;
use std::rc::Rc;
use std::sync::Arc;

use lumen_js::embed::{Ctx, JsFunction, RealmHandle, Value};
use lumen_js::Engine;

use crate::api::{self, Hooks, ReferenceHooks, Settings, Tasks};
use crate::cells::{self, Cells, RealmCell};
use crate::glue::InvokeScriptPreparerHook;
use crate::heap::ContextHeap;
use crate::jsapi::{jsid, JSContext, JSGCCallback, JSGCStatus, JSObject, JSRuntime, JSTraceDataOp, JS};
use crate::jsval;

#[repr(C)]
pub struct Context {
    /// Servo links its stack roots into this directly, so it comes first.
    pub rooting: JS::RootingContext,
    engine: Engine,
    /// The engine as the innermost running native function got it, or null when no script runs.
    active: *mut Ctx,
    pub cells: Cells,
    /// The realms made so far; `rooting.realm_` points to the active one.
    #[allow(clippy::vec_box)] // Servo holds their addresses.
    pub realms: Vec<Box<RealmCell>>,
    pub exception: Option<JS::Value>,
    pub tracers: Vec<(JSTraceDataOp, *mut std::ffi::c_void)>,
    pub warning_reporter: JS::WarningReporter,
    pub parent: *mut JSRuntime,
    /// The arguments of the native functions that are running: (first value, count).
    pub frames: Vec<(*const JS::Value, usize)>,
    /// The realms that were active before the ones entered since; Servo returns to them.
    pub entered: Vec<*mut RealmCell>,
    /// Other places that Servo keeps values in: single ones, and lists.
    pub raw_roots: Vec<*mut JS::Value>,
    pub id_lists: Vec<*mut Vec<jsid>>,
    pub object_lists: Vec<*mut Vec<*mut JSObject>>,
    /// Descriptors that Servo reads or fills in.
    pub descriptors: Vec<*mut JS::PropertyDescriptor>,
    /// Realms whose global was freed in the collection that is running.
    #[allow(clippy::vec_box)]
    pub dead_realms: Vec<Box<RealmCell>>,
    pub gc_callback: (JSGCCallback, *mut std::ffi::c_void),
    pub tasks: Tasks,
    pub script_hooks: Rc<Cell<ReferenceHooks>>,
    pub module_hooks: Hooks,
    /// Runs something that may leave an exception behind, which it reports.
    pub script_preparer: InvokeScriptPreparerHook,
    /// How deep the stack was each time that Servo hid what is on it.
    pub hidden: Vec<usize>,
    pub wasm: api::Wasm,
    pub settings: Settings,
}

/// The context behind Servo's pointer.
///
/// Script and native functions call each other in turn, so several functions of this crate can be
/// at work on one context. None of them holds a reference into it while script can run: each
/// access goes through the pointer.
#[derive(Clone, Copy)]
pub struct Cx(pub *mut Context);

thread_local! {
    /// The context of this thread, for the functions that Servo does not hand one.
    static CURRENT: Cell<*mut Context> = const { Cell::new(ptr::null_mut()) };
}

impl Cx {
    pub fn new(parent: *mut JSRuntime) -> Cx {
        let cx = Cx(Box::into_raw(Box::new(Context {
            // SAFETY: empty lists and null pointers are all zeros.
            rooting: unsafe { std::mem::zeroed() },
            engine: Engine::new(),
            active: ptr::null_mut(),
            cells: Cells::default(),
            realms: Vec::new(),
            exception: None,
            tracers: Vec::new(),
            warning_reporter: None,
            parent,
            frames: Vec::new(),
            entered: Vec::new(),
            raw_roots: Vec::new(),
            id_lists: Vec::new(),
            object_lists: Vec::new(),
            descriptors: Vec::new(),
            dead_realms: Vec::new(),
            gc_callback: (None, ptr::null_mut()),
            tasks: Tasks::default(),
            script_hooks: Rc::default(),
            module_hooks: Hooks::default(),
            script_preparer: None,
            hidden: Vec::new(),
            settings: Settings::default(),
            wasm: api::Wasm::default(),
        })));
        // SAFETY: the context is new.
        unsafe {
            let engine = cx.engine();
            engine.set_host_heap(Box::new(ContextHeap(cx)));
            engine.set_host_import_hook(Some(Rc::new(move |engine: &mut Ctx, import| api::import(cx, engine, import))));
            let interrupt = (*cx.0).settings.interrupt.clone();
            (*(&raw mut (*cx.0).engine)).set_yield_hook(interrupt, Arc::new(api::interrupted));
        }
        CURRENT.set(cx.0);
        cx
    }

    /// The context of this thread. There is one, because the caller has an object of it.
    pub fn current() -> Cx {
        let cx = CURRENT.get();
        assert!(!cx.is_null(), "this thread has no context");
        Cx(cx)
    }

    /// The context of this thread, if it has one.
    pub fn if_current() -> Option<Cx> {
        let cx = CURRENT.get();
        (!cx.is_null()).then_some(Cx(cx))
    }

    /// The context is about to go.
    pub fn retire(self) {
        if CURRENT.get() == self.0 {
            CURRENT.set(ptr::null_mut());
        }
    }

    /// Free what nobody can reach.
    pub unsafe fn collect(self) {
        self.report(JSGCStatus::JSGC_BEGIN);
        self.engine().collect_garbage_for_host();
        self.report(JSGCStatus::JSGC_END);
    }

    unsafe fn report(self, status: JSGCStatus) {
        let (callback, data) = (*self.0).gc_callback;
        if let Some(callback) = callback {
            callback(self.raw(), status, JS::GCReason::API, data);
        }
    }

    /// Collect if many strings were made since the last collection. The engine starts collections
    /// itself when it makes objects, but it does not see these.
    ///
    /// Everything that the caller works with has to be rooted.
    pub unsafe fn safe_point(self) {
        if (*self.0).cells.is_full() {
            self.collect();
        }
    }

    /// # Safety
    /// `cx` came from `JS_NewContext` and is not destroyed yet.
    pub unsafe fn of(cx: *mut JSContext) -> Cx {
        Cx(cx as *mut Context)
    }

    pub fn raw(self) -> *mut JSContext {
        self.0 as *mut JSContext
    }

    /// The engine, in whichever realm it is.
    ///
    /// # Safety
    /// The context is alive, and no reference from an earlier call is used after this one.
    pub unsafe fn engine<'a>(self) -> &'a mut Ctx {
        if (*self.0).active.is_null() {
            (*self.0).engine.ctx()
        } else {
            &mut *(*self.0).active
        }
    }

    /// The active realm, which is null before Servo entered one.
    pub unsafe fn realm(self) -> *mut RealmCell {
        (*self.0).rooting.realm_ as *mut RealmCell
    }

    /// Run `f` with the realm active that Servo entered. Without one, the engine's own first realm
    /// serves for what does not depend on it.
    pub unsafe fn with<R>(self, f: impl FnOnce(&mut Ctx) -> R) -> R {
        let realm = self.realm();
        if realm.is_null() {
            return f(self.engine());
        }
        let engine = self.engine();
        if engine.is_active_host_realm(&(*realm).handle) {
            return f(engine);
        }
        let handle = (*realm).handle.clone();
        match engine.with_host_realm(&handle, f) {
            Ok(result) => result,
            Err(e) => panic!("the entered realm is gone: {e:?}"),
        }
    }

    /// Run `f`, which uses the engine many times, with the realm active that Servo entered: each
    /// use would enter and leave it otherwise.
    pub unsafe fn stay<R>(self, f: impl FnOnce() -> R) -> R {
        let realm = self.realm();
        self.with(|engine| self.native(engine, realm, f))
    }

    /// Run `native` as a native function that the engine called with `engine`, in `realm`.
    pub unsafe fn native<R>(self, engine: &mut Ctx, realm: *mut RealmCell, native: impl FnOnce() -> R) -> R {
        let outer = std::mem::replace(&mut (*self.0).active, engine);
        let outer_realm = std::mem::replace(&mut (*self.0).rooting.realm_, realm as *mut JS::Realm);
        (*(&raw mut (*self.0).entered)).push(outer_realm as *mut RealmCell);
        let result = native();
        (*(&raw mut (*self.0).entered)).pop();
        (*self.0).rooting.realm_ = outer_realm;
        (*self.0).active = outer;
        result
    }

    /// Servo's side of an engine realm.
    pub unsafe fn realm_cell(self, handle: &RealmHandle) -> Option<*mut RealmCell> {
        let realms = &mut *(&raw mut (*self.0).realms);
        realms.iter_mut().find(|r| r.handle.same_realm(handle)).map(|realm| &mut **realm as *mut RealmCell)
    }

    /// The realm that `value` belongs to, as far as the engine knows it: a function has one, and
    /// for other objects the prototypes tell. Without them, it is taken to belong to the realm in
    /// which Servo first sees it.
    unsafe fn realm_of_new(self, value: &Value) -> *mut JS::Realm {
        if (*self.0).realms.len() > 1 {
            let of_function = || {
                let function = JsFunction::from_value(value.clone())?;
                self.with(|ctx| ctx.function_host_realm(&function)).ok()
            };
            let of_proxy = self.with(|ctx| ctx.proxy_host_realm(value));
            let known = of_proxy.or_else(of_function);
            if let Some(handle) = known.or_else(|| self.with(|ctx| ctx.object_host_realm(value))) {
                if let Some(realm) = self.realm_cell(&handle) {
                    return realm as *mut JS::Realm;
                }
            }
        }
        (*self.0).rooting.realm_
    }

    /// `value` as Servo sees it.
    pub unsafe fn to_js(self, value: &Value) -> JS::Value {
        match value {
            Value::Obj(_) => jsval::ObjectValue(self.object(value)),
            _ => (*self.0).cells.primitive(value),
        }
    }

    /// The cell of `value`, which is an object.
    pub unsafe fn object(self, value: &Value) -> *mut JSObject {
        if let Some(cell) = (*self.0).cells.known(value) {
            return cell;
        }
        let realm = self.realm_of_new(value);
        (*self.0).cells.new_object(value, cells::default_class(value), realm)
    }

    pub unsafe fn throw(self, thrown: &Value) {
        (*self.0).exception = Some(self.to_js(thrown));
    }

    pub unsafe fn throw_error(self, kind: &str, message: impl Into<String>) {
        let error = self.with(|ctx| ctx.make_error(kind, message));
        self.throw(&error);
    }

    /// The value of an engine call, or `None` with the thrown value as the pending exception.
    pub unsafe fn check<T>(self, result: Result<T, Value>) -> Option<T> {
        match result {
            // An async function returns a promise also when it was stopped.
            Ok(_) if self.engine().stack_depth() == 0 && self.was_stopped() => None,
            Ok(value) => Some(value),
            Err(thrown) => {
                if !self.was_stopped() {
                    self.throw(&thrown);
                }
                None
            }
        }
    }

    /// Whether the script that just returned was stopped, which leaves no exception behind. Once
    /// the outermost script is gone, the next one can run.
    pub unsafe fn was_stopped(self) -> bool {
        let engine = self.engine();
        let stopped = engine.is_stopping();
        if stopped && engine.stack_depth() == 0 {
            engine.end_stop();
        }
        stopped
    }

    /// Run `f` in the active realm and store its result for Servo: the value in `rval`, or the
    /// thrown one as the pending exception.
    pub unsafe fn eval(self, rval: JS::MutableHandle<JS::Value>, f: impl FnOnce(&mut Ctx) -> Result<Value, Value>) -> bool {
        let result = self.with(f);
        self.finish(result, rval)
    }

    /// The same for what runs scripts.
    pub unsafe fn run(self, rval: JS::MutableHandle<JS::Value>, f: impl FnOnce(&mut Ctx) -> Result<Value, Value>) -> bool {
        crate::api::provide_classes(self, self.realm());
        self.eval(rval, f)
    }

    /// Store an engine result for Servo.
    pub unsafe fn finish(self, result: Result<Value, Value>, rval: JS::MutableHandle<JS::Value>) -> bool {
        match self.check(result) {
            Some(value) => {
                *rval.ptr = self.to_js(&value);
                true
            }
            None => false,
        }
    }
}

/// An empty value for a handle that may be null.
pub unsafe fn clear(rval: JS::MutableHandle<JS::Value>) {
    if !rval.ptr.is_null() {
        *rval.ptr = jsval::UndefinedValue();
    }
}
