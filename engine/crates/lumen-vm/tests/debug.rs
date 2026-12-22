//! The shared loop's debugger (`bytecode::debug`) on the toy language: breakpoints, stepping,
//! locals, suspension at a breakpoint, pause, exceptions and JIT invalidation.

mod support;

use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;

use lumen_vm::bytecode::debug::{self, trace, Action, Debugger, Event};
use lumen_vm::bytecode::*;
use lumen_vm::exec::{Resume, Suspend};
use support::toy::*;

/// One stop: kind, function, line, the innermost frame's locals.
type Stop = (String, String, u32, Vec<(String, Value)>);

struct Rec {
    log: Rc<RefCell<Vec<Stop>>>,
    actions: VecDeque<Action>,
}

impl Debugger<Toy> for Rec {
    fn event(&mut self, _: &mut Toy, th: &mut Thread<Toy>, ev: Event<'_, Value>) -> Action {
        let kind = match ev {
            Event::Breakpoint => "bp".to_string(),
            Event::Step => "step".into(),
            Event::Pause => "pause".into(),
            Event::Trap => "trap".into(),
            Event::Call => "call".into(),
            Event::Line => "line".into(),
            Event::Return => "return".into(),
            Event::Exception { value, uncaught } => format!("exc {value:?} {uncaught}"),
        };
        let frames = th.debug_frames();
        let f = &frames[0];
        let locals = th.frame_locals(0).into_iter().map(|l| (l.name.to_string(), l.value)).collect();
        self.log.borrow_mut().push((kind, f.proto.name.to_string(), f.line, locals));
        self.actions.pop_front().unwrap_or(Action::Continue)
    }
}

fn attach(toy: &mut Toy, actions: &[Action]) -> Rc<RefCell<Vec<Stop>>> {
    let log = Rc::new(RefCell::new(Vec::new()));
    toy.debug.attach(Box::new(Rec {
        log: log.clone(),
        actions: actions.iter().copied().collect(),
    }));
    log
}

/// `g(x)`: line 10 `local y = x * 2`, line 11 `return y`.
fn g_proto() -> Rc<Proto<Toy>> {
    let mut b = Builder::<Toy>::new("g", 1, false);
    let two = b.konst(num(2.0));
    b.line(10);
    b.abc(Op::MulK, 1, 0, two as u8);
    b.line(11);
    b.abc(Op::Return, 1, 2, 0);
    b.local("x", 0, 0, 2, false);
    b.local("y", 1, 1, 2, false);
    build(b)
}

/// `f(n)`: line 1 `local a = n + 1`, line 2 `local b = g(a)`, line 3 `return a + b`.
fn f_proto() -> Rc<Proto<Toy>> {
    let mut b = Builder::<Toy>::new("f", 1, false);
    let one = b.konst(num(1.0));
    let g = b.konst(Value::str("g"));
    b.line(1);
    b.abc(Op::AddK, 1, 0, one as u8);
    b.line(2);
    let start_b = b.pc();
    b.keyed(Op::GetGlobal, 2, 0, g);
    b.abc(Op::Move, 3, 1, 0);
    b.abc(Op::Call, 2, 2, 2);
    b.line(3);
    let end_b = b.pc();
    b.abc(Op::Add, 3, 1, 2);
    b.abc(Op::Return, 3, 2, 0);
    let end = b.pc();
    b.local("n", 0, 0, end, false);
    b.local("a", 1, start_b, end, false);
    b.local("b", 2, end_b, end, false);
    build(b)
}

fn setup(toy: &mut Toy) -> (Rc<Proto<Toy>>, Rc<Proto<Toy>>, Value) {
    let (f, g) = (f_proto(), g_proto());
    toy.set_global("g", func(g.clone()));
    (f.clone(), g, func(f))
}

fn kinds(log: &[Stop]) -> Vec<(String, String, u32)> {
    log.iter().map(|(k, f, l, _)| (k.clone(), f.clone(), *l)).collect()
}

fn s(k: &str, f: &str, l: u32) -> (String, String, u32) {
    (k.into(), f.into(), l)
}

#[test]
fn breakpoint_reports_locals_and_runs_the_original() {
    let mut toy = Toy::default();
    let (f, _, fv) = setup(&mut toy);
    let log = attach(&mut toy, &[]);
    assert_eq!(debug::line_breakpoint(&f, 3, true).len(), 1);
    assert_eq!(run_fn(&mut toy, fv.clone(), &[num(4.0)]).unwrap(), vec![num(15.0)]);
    let l = log.borrow();
    assert_eq!(kinds(&l), vec![s("bp", "f", 3)]);
    assert_eq!(
        l[0].3,
        vec![("n".to_string(), num(4.0)), ("a".into(), num(5.0)), ("b".into(), num(10.0))]
    );
    drop(l);
    // Cleared: the code is the original again.
    assert_eq!(debug::line_breakpoint(&f, 3, false).len(), 1);
    assert!(debug::breakpoints(&f).is_empty());
    assert_eq!(run_fn(&mut toy, fv, &[num(4.0)]).unwrap(), vec![num(15.0)]);
    assert_eq!(log.borrow().len(), 1);
}

#[test]
fn step_in_over_and_out() {
    let mut toy = Toy::default();
    let (f, g, fv) = setup(&mut toy);
    let log = attach(&mut toy, &[Action::StepIn, Action::StepIn, Action::StepOver, Action::StepOut]);
    debug::loaded(&mut toy, &f);
    debug::loaded(&mut toy, &g);
    debug::set_breakpoint(&f, 0);
    assert_eq!(run_fn(&mut toy, fv, &[num(1.0)]).unwrap(), vec![num(6.0)]);
    assert_eq!(
        kinds(&log.borrow()),
        vec![s("bp", "f", 1), s("step", "f", 2), s("step", "g", 10), s("step", "g", 11), s("step", "f", 3)]
    );
    // In `g` at line 11 the local `y` is live.
    assert_eq!(log.borrow()[3].3[1], ("y".to_string(), num(4.0)));
}

#[test]
fn step_over_skips_the_callee() {
    let mut toy = Toy::default();
    let (f, _, fv) = setup(&mut toy);
    let log = attach(&mut toy, &[Action::StepOver, Action::StepOver, Action::Continue]);
    debug::loaded(&mut toy, &f);
    debug::set_breakpoint(&f, 0);
    assert_eq!(run_fn(&mut toy, fv, &[num(1.0)]).unwrap(), vec![num(6.0)]);
    assert_eq!(kinds(&log.borrow()), vec![s("bp", "f", 1), s("step", "f", 2), s("step", "f", 3)]);
}

#[test]
fn trace_events() {
    let mut toy = Toy::default();
    let (f, g, fv) = setup(&mut toy);
    let log = attach(&mut toy, &[]);
    debug::loaded(&mut toy, &f);
    debug::loaded(&mut toy, &g);
    toy.debug.trace = trace::CALL | trace::LINE | trace::RETURN;
    debug::enable_twins(&mut toy);
    assert_eq!(run_fn(&mut toy, fv, &[num(1.0)]).unwrap(), vec![num(6.0)]);
    assert_eq!(
        kinds(&log.borrow()),
        vec![
            s("call", "f", 1),
            s("line", "f", 1),
            s("line", "f", 2),
            s("call", "g", 10),
            s("line", "g", 10),
            s("line", "g", 11),
            s("return", "g", 11),
            s("line", "f", 3),
            s("return", "f", 3),
        ]
    );
}

struct Setter;
impl Debugger<Toy> for Setter {
    fn event(&mut self, _: &mut Toy, th: &mut Thread<Toy>, _: Event<'_, Value>) -> Action {
        // At line 3: `a` = 100.
        assert_eq!(th.setlocal(0, 2, num(100.0)).as_deref(), Some("a"));
        assert_eq!(th.getlocal(0, 2), Some(("a".into(), num(100.0))));
        assert_eq!(th.getargument(0, 1), Some(num(1.0)));
        Action::Continue
    }
}

#[test]
fn a_debugger_writes_locals() {
    let mut toy = Toy::default();
    let (f, _, fv) = setup(&mut toy);
    toy.debug.attach(Box::new(Setter));
    debug::line_breakpoint(&f, 3, true);
    assert_eq!(run_fn(&mut toy, fv, &[num(1.0)]).unwrap(), vec![num(104.0)]);
}

#[test]
fn suspend_at_a_breakpoint_and_resume() {
    let mut toy = Toy::default();
    let (f, _, fv) = setup(&mut toy);
    // First hit suspends, the second (after resume) continues: Luau's `lua_break`.
    let log = attach(&mut toy, &[Action::Suspend, Action::Continue]);
    debug::line_breakpoint(&f, 3, true);
    let mut co = coroutine(&mut toy, fv, &[num(1.0)]).unwrap();
    match co.resume(&mut toy, Resume::Next(Value::Nil)) {
        Suspend::Yield(_) => {}
        _ => panic!("expected a break"),
    }
    let th = co.frame().expect("parked thread");
    assert!(th.suspended_in_debugger());
    assert_eq!(th.debug_frames()[0].line, 3);
    assert_eq!(th.getlocal(0, 3), Some(("b".into(), num(4.0))));
    match co.resume(&mut toy, Resume::Next(Value::Nil)) {
        Suspend::Done(v) => assert_eq!(v, num(6.0)),
        _ => panic!("expected completion"),
    }
    assert_eq!(kinds(&log.borrow()), vec![s("bp", "f", 3), s("bp", "f", 3)]);
}

#[test]
fn exception_events() {
    let mut toy = Toy::default();
    toy.set_global("error", Value::Native(n_error));
    let mut b = Builder::<Toy>::new("thrower", 0, false);
    let e = b.konst(Value::str("error"));
    let msg = b.konst(Value::str("boom"));
    b.line(7);
    b.keyed(Op::GetGlobal, 0, 0, e);
    b.load_k(1, msg);
    b.abc(Op::Call, 0, 2, 1);
    b.abc(Op::Return, 0, 1, 0);
    let fv = func(build(b));
    let log = attach(&mut toy, &[]);
    toy.debug.trace = trace::EXCEPTION;
    assert!(run_fn(&mut toy, fv, &[]).is_err());
    assert_eq!(kinds(&log.borrow()), vec![s("exc \"boom\" true", "thrower", 7)]);
}

/// `function(n) local s = 0; for i = 1, n do s = s + i end; return s end` with lines.
fn sum_lines() -> Rc<Proto<Toy>> {
    let mut b = Builder::<Toy>::new("sum", 1, false);
    b.line(1);
    b.load_int(1, 0).unwrap();
    b.abc(Op::Move, 2, 0, 0);
    b.load_int(3, 1).unwrap();
    b.load_int(4, 1).unwrap();
    let exit = b.jump(Op::ForNPrep, 2);
    let body = b.pc();
    b.line(2);
    b.abc(Op::Add, 1, 1, 4);
    b.line(1);
    b.jump_to(Op::ForNLoop, 2, None, body).unwrap();
    b.here(exit).unwrap();
    b.line(3);
    b.abc(Op::Return, 1, 2, 0);
    build(b)
}

#[test]
fn pause_stops_a_running_loop() {
    let mut toy = Toy::default();
    let p = sum_lines();
    let log = attach(&mut toy, &[]);
    debug::loaded(&mut toy, &p);
    toy.debug.pause_handle().pause();
    assert_eq!(run_fn(&mut toy, func(p), &[num(100000.0)]).unwrap(), vec![num(5000050000.0)]);
    let l = log.borrow();
    assert_eq!(l.len(), 1);
    assert_eq!(l[0].0, "pause");
}

/// A pause reaches a loop running in native code through the thread's attention word: the loop
/// exits at its header and the interpreter's next backedge moves it onto its twin.
#[test]
fn pause_stops_a_native_loop() {
    let mut toy = Toy::default();
    toy.jit = ToyJit(jit::JitMode::Eager);
    let p = sum_lines();
    let f = func(p.clone());
    assert_eq!(run_fn(&mut toy, f.clone(), &[num(10.0)]).unwrap(), vec![num(55.0)]);
    assert!(p.jit.has_code());
    let log = attach(&mut toy, &[]);
    debug::loaded(&mut toy, &p);
    toy.debug.pause_handle().pause();
    let mut th = Thread::new();
    th.request_attention(debug::attn::DEBUG);
    let r = call(&mut toy, &mut th, f, &[num(100000.0)]).unwrap();
    assert_eq!(th.rets(r), &[num(5000050000.0)]);
    let l = log.borrow();
    assert_eq!(l.len(), 1);
    assert_eq!(l[0].0, "pause");
}

#[test]
fn a_breakpoint_retires_native_code() {
    let mut toy = Toy::default();
    toy.jit = ToyJit(jit::JitMode::Eager);
    let (f, _, fv) = setup(&mut toy);
    assert_eq!(run_fn(&mut toy, fv.clone(), &[num(1.0)]).unwrap(), vec![num(6.0)]);
    let compiled = f.jit.has_code();
    let log = attach(&mut toy, &[]);
    debug::line_breakpoint(&f, 2, true);
    assert!(!f.jit.has_code());
    assert_eq!(run_fn(&mut toy, fv.clone(), &[num(1.0)]).unwrap(), vec![num(6.0)]);
    assert_eq!(kinds(&log.borrow()), vec![s("bp", "f", 2)]);
    assert!(!f.jit.has_code(), "a prototype with breakpoints stays interpreted");
    debug::line_breakpoint(&f, 2, false);
    assert_eq!(run_fn(&mut toy, fv, &[num(1.0)]).unwrap(), vec![num(6.0)]);
    if compiled {
        assert!(f.jit.has_code(), "native code comes back once the breakpoints are gone");
    }
}
