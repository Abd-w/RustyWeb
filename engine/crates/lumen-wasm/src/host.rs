//! What a browser adds: threads, answers from the network and the page's security policy.

use std::cell::Cell;
use std::rc::Rc;

use lumen_js::embed::{Ctx, Value};

use crate::binary::{Compiled, Options};

/// What to do with a result, in the realm that asked for it.
pub type Done<T> = Box<dyn FnOnce(&mut Ctx, T)>;

/// What a browser gives to WebAssembly.
pub trait Host {
    /// HostEnsureCanCompileWasmBytes: whether the page's policy lets the realm compile modules.
    fn allows(&self, _ctx: &mut Ctx) -> Result<bool, Value> {
        Ok(true)
    }

    /// Whether [`Host::read`] works, so that scripts get `compileStreaming` and
    /// `instantiateStreaming`.
    fn can_read(&self) -> bool {
        false
    }

    /// Check `response`, and give all of its bytes to `done`, or the reason why there are none.
    fn read(&self, _ctx: &mut Ctx, _response: &Value, _done: Done<Result<Vec<u8>, Value>>) -> Result<(), Value> {
        Ok(())
    }

    /// Compile `bytes` with [`Compiled::new`] while the script goes on, then give the result to
    /// `done`.
    fn compile(&self, ctx: &mut Ctx, bytes: Vec<u8>, options: Options, done: Done<Result<Compiled, String>>) {
        let done = Cell::new(Some(done));
        soon(ctx, move |ctx| {
            if let Some(done) = done.take() {
                done(ctx, Compiled::new(&bytes, &options));
            }
        });
    }
}

/// A host without any of that.
pub struct NoHost;

impl Host for NoHost {}

struct Installed(Rc<dyn Host>);

pub(crate) fn set(ctx: &mut Ctx, host: Rc<dyn Host>) {
    ctx.op_state().put(Installed(host));
}

pub(crate) fn get(ctx: &mut Ctx) -> Rc<dyn Host> {
    ctx.op_state().get::<Installed>().map_or_else(|| Rc::new(NoHost) as Rc<dyn Host>, |installed| installed.0.clone())
}

/// Run `f` once the script that is running is done.
pub(crate) fn soon(ctx: &mut Ctx, f: impl Fn(&mut Ctx) + 'static) {
    let ready = ctx.new_pending_promise();
    ctx.resolve_promise_value(&ready, Value::Undefined);
    let then = move |ctx: &mut Ctx, _: Value, _: &[Value]| {
        f(ctx);
        Ok(Value::Undefined)
    };
    let then = ctx.new_native_fn("", 0, Rc::new(then));
    ctx.promise_then_value(&ready, then, Value::Undefined);
}
