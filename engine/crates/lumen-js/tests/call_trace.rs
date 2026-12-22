//! Call tracing counts every call of a JS function exactly, merged per call path, on every
//! tier; it brackets by take, survives throws, and gives the JIT mode back when stopped.
#![cfg(feature = "profiler")]
use lumen_js::bytecode::Tier;
use lumen_js::calltrace::{CallTraceTake, NO_PARENT};
use lumen_js::embed::{Ctx, Value};
use lumen_js::{Engine, JitMode};

const SCRIPT: &str = r#"
function fib(n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
function leaf() { let s = 0; for (let i = 0; i < 1000; i++) s += i; return s; }
function outer() { leaf(); leaf(); return fib(10); }
function thrower() { throw new Error("x"); }
function catcher() { try { thrower(); } catch (e) {} leaf(); }
"#;

struct Paths(CallTraceTake);

impl Paths {
    fn name(&self, frame: u32) -> &str {
        &self.0.frames[(frame - self.0.first_frame) as usize].name
    }

    /// `(calls, total_ns)` of the node reached by `path` from a root.
    fn get(&self, path: &[&str]) -> Option<(u64, u64)> {
        let mut parent = NO_PARENT;
        let mut found = None;
        for step in path {
            let (i, n) = self
                .0
                .nodes
                .iter()
                .enumerate()
                .find(|(_, n)| n.parent == parent && self.name(n.frame) == *step)?;
            parent = i as u32;
            found = Some((n.calls, n.total_ns));
        }
        found
    }
}

fn traced(tier: Tier, jit: JitMode, code: &str) -> Paths {
    let mut engine = Engine::new();
    engine.set_tier(tier);
    engine.set_tier_threshold(0);
    engine.set_jit_mode(jit);
    engine.eval_value(SCRIPT).unwrap().ok().expect("no throw");
    // Warm up so the JIT (when on) has code the trace must keep out of.
    for _ in 0..50 {
        engine.eval_value("outer()").unwrap().ok().expect("no throw");
    }
    engine.start_call_trace();
    engine.eval_value(code).unwrap().ok().expect("no throw");
    let mut out = CallTraceTake::default();
    assert!(engine.take_call_trace(&mut out));
    assert!(engine.stop_call_trace());
    Paths(out)
}

fn check(tier: Tier, jit: JitMode) {
    let p = traced(tier, jit, "outer()");
    let (calls, total) = p
        .get(&["outer"])
        .unwrap_or_else(|| panic!("{tier:?} {jit:?}: {:?}", p.0));
    assert_eq!(calls, 1);
    assert_eq!(p.get(&["outer", "leaf"]).unwrap().0, 2, "both calls on one path");
    assert_eq!(p.get(&["outer", "fib"]).unwrap().0, 1);
    assert_eq!(p.get(&["outer", "fib", "fib"]).unwrap().0, 2);
    let all_fib: u64 = p
        .0
        .nodes
        .iter()
        .filter(|n| p.name(n.frame) == "fib")
        .map(|n| n.calls)
        .sum();
    assert_eq!(all_fib, 177, "fib(10) makes 177 calls");
    let (_, leaf_total) = p.get(&["outer", "leaf"]).unwrap();
    assert!(leaf_total > 0 && leaf_total <= total, "a callee's time is inside its caller's");
    assert_eq!(p.0.context, 0);
    assert_eq!(p.0.open, 0);
}

#[test]
fn tree_walker_counts_every_call() {
    check(Tier::Interp, JitMode::Disabled);
}

#[test]
fn bytecode_interpreter_counts_every_call() {
    check(Tier::Bytecode, JitMode::Disabled);
}

#[test]
fn default_tier_counts_every_call_and_gets_its_jit_back() {
    check(Tier::Bytecode, JitMode::Hot);
    let mut engine = Engine::new();
    engine.set_jit_mode(JitMode::Eager);
    engine.start_call_trace();
    engine.start_call_trace();
    assert!(engine.stop_call_trace());
    assert!(!engine.stop_call_trace());
    let r = engine
        .eval_value("(function f(n){let s=0;for(let i=0;i<n;i++)s+=i;return s})(1000)")
        .unwrap();
    assert!(r.is_ok(), "the engine still runs (and compiles) after the trace");
}

#[test]
fn a_throw_closes_the_frames_it_unwinds() {
    let p = traced(Tier::Bytecode, JitMode::Disabled, "catcher()");
    assert_eq!(p.get(&["catcher"]).unwrap().0, 1);
    assert_eq!(p.get(&["catcher", "thrower"]).unwrap().0, 1);
    assert_eq!(
        p.get(&["catcher", "leaf"]).unwrap().0,
        1,
        "leaf is catcher's callee, not thrower's"
    );
}

thread_local! {
    static INNER: std::cell::RefCell<CallTraceTake> = std::cell::RefCell::new(CallTraceTake::default());
}

fn take_inside(cx: &mut Ctx, _: Value, _: &[Value]) -> Result<Value, Value> {
    INNER.with(|t| cx.take_call_trace(&mut t.borrow_mut()));
    Ok(Value::Undefined)
}

#[test]
fn a_take_inside_a_call_starts_the_next_with_its_context() {
    let mut engine = Engine::new();
    engine.eval_value(SCRIPT).unwrap().ok().expect("no throw");
    engine.define_global("takeTrace", 0, take_inside);
    engine.start_call_trace();
    engine
        .eval_value("function bracketed() { leaf(); takeTrace(); leaf(); leaf(); } bracketed()")
        .unwrap()
        .ok()
        .expect("no throw");
    let mut out = CallTraceTake::default();
    engine.take_call_trace(&mut out);
    let inner = INNER.with(|t| t.take());
    assert_eq!(inner.open, 1, "bracketed() is running at the inner take");
    assert_eq!(inner.first_frame, 0);
    assert_eq!(out.first_frame as usize, inner.frames.len(), "frames are reported once");
    let mut frames = inner.frames;
    frames.append(&mut out.frames);
    out.frames = frames;
    out.first_frame = 0;
    let p = Paths(out);
    assert_eq!(p.0.context, 1);
    assert!(p.0.nodes[0].context && p.0.nodes[0].calls == 0, "{:?}", p.0);
    assert_eq!(p.get(&["bracketed"]).unwrap().0, 0, "counted by the previous take");
    assert_eq!(p.get(&["bracketed", "leaf"]).unwrap().0, 2);
}
