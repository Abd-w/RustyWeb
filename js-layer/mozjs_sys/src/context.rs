//! What `*mut JSContext` points to: one engine and the state that Servo's side of it needs.

use std::ptr;

use lumen_js::embed::Ctx;
use lumen_js::Engine;

use crate::cells::{Cells, RealmCell};
use crate::jsapi::{JSContext, JSRuntime, JSTraceDataOp, JS};
use crate::jsval;

#[repr(C)]
pub struct Context {
    /// Servo links its stack roots into this directly, so it comes first.
    pub rooting: JS::RootingContext,
    pub engine: Engine,
    pub cells: Cells,
    /// The realms made so far; `rooting.realm_` points to the active one.
    #[allow(clippy::vec_box)] // Servo holds their addresses.
    pub realms: Vec<Box<RealmCell>>,
    pub exception: Option<JS::Value>,
    pub tracers: Vec<(JSTraceDataOp, *mut std::ffi::c_void)>,
    pub warning_reporter: JS::WarningReporter,
    pub parent: *mut JSRuntime,
}

impl Context {
    pub fn new(parent: *mut JSRuntime) -> Box<Context> {
        Box::new(Context {
            // SAFETY: empty lists and null pointers are all zeros.
            rooting: unsafe { std::mem::zeroed() },
            engine: Engine::new(),
            cells: Cells::default(),
            realms: Vec::new(),
            exception: None,
            tracers: Vec::new(),
            warning_reporter: None,
            parent,
        })
    }

    /// The context behind Servo's pointer.
    ///
    /// # Safety
    /// `cx` came from `JS_NewContext` and is not destroyed yet. A native function called by the
    /// engine makes a second reference; neither may be used across a call that runs script.
    pub unsafe fn of<'a>(cx: *mut JSContext) -> &'a mut Context {
        &mut *(cx as *mut Context)
    }

    /// Run `f` with the realm active that Servo entered.
    pub fn in_realm<R>(&mut self, f: impl FnOnce(&mut Ctx) -> R) -> R {
        let realm = self.rooting.realm_ as *mut RealmCell;
        assert!(!realm.is_null(), "no realm was entered");
        // SAFETY: `realm_` is null or points into `realms`, which only grows.
        let handle = unsafe { (*realm).handle.clone() };
        match self.engine.ctx().with_host_realm(&handle, f) {
            Ok(result) => result,
            Err(e) => panic!("the entered realm is gone: {e:?}"),
        }
    }

    /// Store an engine result for Servo: the value in `rval`, or the thrown one as the pending exception.
    pub fn finish(
        &mut self,
        result: Result<lumen_js::embed::Value, lumen_js::embed::Value>,
        rval: JS::MutableHandle<JS::Value>,
    ) -> bool {
        let realm = self.rooting.realm_;
        match result {
            Ok(value) => {
                // SAFETY: Servo passes a handle to a live root.
                unsafe { *rval.ptr = self.cells.to_js(&value, realm) };
                true
            }
            Err(thrown) => {
                self.exception = Some(self.cells.to_js(&thrown, realm));
                false
            }
        }
    }
}

/// An empty value for a handle that may be null.
pub fn clear(rval: JS::MutableHandle<JS::Value>) {
    if rval.ptr != ptr::null_mut() {
        // SAFETY: Servo passes a handle to a live root.
        unsafe { *rval.ptr = jsval::UndefinedValue() };
    }
}
