//! The JavaScript engine examples of `docs/embedding.md`. The guide quotes this file verbatim
//! (`crates/lumen-bind/tests/docs_sync.rs` checks it).

#![cfg(feature = "embed")]

use lumen_js::embed::{abrupt_value, Ctx, State, Value};
use lumen_js::{Completion, Engine};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

trait Settled<T, E> {
    fn settled(self) -> T;
    fn thrown(self) -> E;
}

impl<T, E> Settled<T, E> for Result<T, E> {
    fn settled(self) -> T {
        match self {
            Ok(value) => value,
            Err(_) => panic!("the call threw"),
        }
    }

    fn thrown(self) -> E {
        match self {
            Ok(_) => panic!("the call returned"),
            Err(error) => error,
        }
    }
}

fn on_big_stack(f: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(lumen_common::stack::MAIN_THREAD_STACK_SIZE)
        .spawn(f)
        .settled()
        .join()
        .settled();
}

#[test]
fn evaluate_a_script() {
    on_big_stack(|| {
        let mut engine = Engine::new();
        match engine.eval("[1, 2, 3].map(x => x * 2).join('-')", false) {
            Ok(Completion::Value(text)) => assert_eq!(text, "2-4-6"),
            Ok(Completion::Throw { name, message }) => panic!("{name}: {message}"),
            Err(parse_error) => panic!("{}", parse_error.message),
        }
    });
}

#[test]
fn errors_come_back_as_data() {
    on_big_stack(|| {
        let mut engine = Engine::new();

        let thrown = engine.eval("null.x", false).settled();
        let Completion::Throw { name, message } = thrown else { panic!("expected a throw") };
        assert_eq!(name, "TypeError");
        assert!(message.contains("null"));

        let syntax = engine.eval("let = ;", false);
        assert!(syntax.is_err());
    });
}

#[test]
fn call_a_function_from_rust() {
    on_big_stack(|| {
        let mut engine = Engine::new();
        engine.eval("function add(a, b) { return a + b; }", false).settled();

        let global = engine.global_this();
        let add = engine.ctx().get_member(&global, "add").settled();
        let sum = engine
            .call_function(&add, Value::Undefined, &[Value::Num(2.0), Value::Num(3.0)])
            .settled();
        assert!(matches!(sum, Value::Num(n) if n == 5.0));

        let text = engine
            .call_function(&add, Value::Undefined, &[Value::str("a"), Value::str("b")])
            .settled();
        let Value::Str(text) = text else { panic!("expected a string") };
        assert_eq!(text.to_string(), "ab");
    });
}

#[test]
fn read_a_thrown_error() {
    on_big_stack(|| {
        let mut engine = Engine::new();
        engine
            .eval("function boom() { throw new RangeError('too far'); }", false)
            .settled();
        let global = engine.global_this();
        let boom = engine.ctx().get_member(&global, "boom").settled();

        let thrown = engine.call_function(&boom, Value::Undefined, &[]).thrown();
        let ctx = engine.ctx();
        let message = ctx.get_member(&thrown, "message").settled();
        assert_eq!(&*ctx.coerce_string(&message).settled(), "too far");
        let stack = ctx.get_member(&thrown, "stack").settled();
        assert!(ctx.coerce_string(&stack).settled().contains("boom"));
    });
}

#[test]
fn build_and_read_objects() {
    on_big_stack(|| {
        let mut engine = Engine::new();
        let ctx = engine.ctx();

        let config = ctx.json_parse(r#"{"name": "demo", "sizes": [1, 2, 3]}"#).settled();
        let sizes = ctx.get_member(&config, "sizes").settled();
        let length = ctx.get_member(&sizes, "length").settled();
        assert!(matches!(length, Value::Num(n) if n == 3.0));

        let object = Value::Obj(ctx.new_object());
        ctx.set_member(&object, "answer", Value::Num(42.0)).settled();
        let global = engine.global_this();
        let ctx = engine.ctx();
        ctx.set_member(&global, "settings", object).settled();
        let completion = engine.eval("settings.answer + 1", false).settled();
        assert!(matches!(completion, Completion::Value(v) if v == "43"));
    });
}

fn host_add(ctx: &mut Ctx, _this: Value, args: &[Value]) -> Result<Value, Value> {
    match args {
        [Value::Num(a), Value::Num(b)] => Ok(Value::Num(a + b)),
        _ => Err(ctx.make_error("TypeError", "hostAdd expects two numbers")),
    }
}

#[test]
fn a_bare_native_function() {
    on_big_stack(|| {
        let mut engine = Engine::new();
        engine.define_global("hostAdd", 2, host_add);
        let ok = engine.eval("hostAdd(2, 3)", false).settled();
        assert!(matches!(ok, Completion::Value(v) if v == "5"));
        let bad = engine.eval("hostAdd('x')", false).settled();
        assert!(matches!(bad, Completion::Throw { name, .. } if name == "TypeError"));
    });
}

#[lumen_bind::module(name = "host")]
pub mod host {
    use super::*;

    #[derive(Default)]
    pub struct Visits(pub u32);

    #[op]
    pub fn visit(visits: &mut State<Visits>, who: &str) -> String {
        visits.0 += 1;
        format!("{who} is visitor {}", visits.0)
    }
}

#[test]
fn natives_declared_with_lumen_bind() {
    on_big_stack(|| {
        let mut engine = Engine::new();
        engine.ctx().op_state().put(host::Visits::default());
        assert!(engine.define_module::<host::Module>().is_ok());
        let completion = engine.eval("host.visit('ada'); host.visit('grace')", false).settled();
        assert!(matches!(completion, Completion::Value(v) if v == "grace is visitor 2"));
        assert_eq!(engine.ctx().op_state().get_mut::<host::Visits>().unwrap().0, 2);
    });
}

#[test]
fn the_caller_owns_the_microtask_queue() {
    on_big_stack(|| {
        let mut engine = Engine::new();
        let first = engine
            .eval_value("var order = []; Promise.resolve().then(() => order.push('then')); order.push('sync'); order.join()")
            .settled()
            .settled();
        let ctx = engine.ctx();
        assert_eq!(&*ctx.coerce_string(&first).settled(), "sync");

        engine.run_microtasks();
        let after = engine.eval_value("order.join()").settled().settled();
        assert_eq!(&*engine.ctx().coerce_string(&after).settled(), "sync,then");
    });
}

#[test]
fn unhandled_rejections_are_collected() {
    on_big_stack(|| {
        let mut engine = Engine::new();
        engine.eval_value("Promise.reject(new Error('nobody listens'))").settled().settled();
        engine.run_microtasks();
        let reasons = engine.take_unhandled_rejections();
        assert_eq!(reasons.len(), 1);
    });
}

#[test]
fn stop_a_script_from_another_thread() {
    on_big_stack(|| {
        let mut engine = Engine::new();
        let stop = Arc::new(AtomicBool::new(false));
        engine.set_interrupt(stop.clone());
        let watchdog = std::thread::spawn({
            let stop = stop.clone();
            move || {
                std::thread::sleep(std::time::Duration::from_millis(100));
                stop.store(true, Ordering::SeqCst);
            }
        });
        let _ = engine.eval("for (;;) {}", false);
        watchdog.join().unwrap();
        assert!(engine.is_terminated());
    });
}

#[test]
fn bound_the_call_depth() {
    on_big_stack(|| {
        let mut engine = Engine::new();
        engine.set_max_depth(200);
        let completion = engine
            .eval("function f() { return f() + 1; } try { f(); } catch (e) { e.name }", false)
            .settled();
        assert!(matches!(completion, Completion::Value(v) if v == "RangeError"));
    });
}

#[test]
fn abrupt_completions_convert_to_values() {
    on_big_stack(|| {
        let mut engine = Engine::new();
        let global = engine.global_this();
        let ctx = engine.ctx();
        let missing = ctx.get_member(&global, "missing").settled();
        assert!(matches!(missing, Value::Undefined));
        let error = ctx
            .get_member(&Value::Undefined, "x")
            .map_err(abrupt_value)
            .thrown();
        let name = ctx.get_member(&error, "name").settled();
        assert_eq!(&*ctx.coerce_string(&name).settled(), "TypeError");
    });
}
