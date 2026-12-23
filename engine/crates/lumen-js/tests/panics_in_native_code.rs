//! A panic in a function that compiled code calls reaches the host, as it does from the interpreter.
#![cfg(all(feature = "embed", feature = "jit", target_os = "linux", target_arch = "x86_64"))]

use std::backtrace::Backtrace;
use std::panic::{catch_unwind, AssertUnwindSafe};

use lumen_js::embed::{Ctx, Value};
use lumen_js::Engine;

fn panics_late(_: &mut Ctx, _: Value, args: &[Value]) -> Result<Value, Value> {
    match args {
        [Value::Num(number)] if *number > 200_000.0 => {
            panic!("{}", Backtrace::force_capture());
        }
        _ => Ok(Value::Num(1.0)),
    }
}

#[test]
fn a_panic_passes_compiled_code() {
    let mut engine = Engine::new();
    engine.set_tier_threshold(0);
    engine.define_global("panicsLate", 1, panics_late);
    let script = "function hot() { let sum = 0; for (let i = 0; i < 1e6; i++) sum += panicsLate(i); return sum } hot()";
    let panic = catch_unwind(AssertUnwindSafe(|| engine.eval(script, false).is_ok())).unwrap_err();
    let trace = panic.downcast::<String>().expect("the panic of `panics_late`");
    // Compiled code has no name. Behind it the trace goes on to this test.
    let compiled = trace.find("<unknown>").expect("the loop was compiled");
    assert!(trace[compiled..].contains("a_panic_passes_compiled_code"), "{trace}");
}
