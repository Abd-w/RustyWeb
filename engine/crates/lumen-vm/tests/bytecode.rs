//! The shared bytecode loop on the toy language of `support/toy.rs`.

mod support;

use std::rc::Rc;

use lumen_vm::bytecode::*;
use lumen_vm::exec::{tier, Resume, Suspend};
use support::toy::*;

fn s(x: &str) -> Value {
    Value::str(x)
}

fn ok(toy: &mut Toy, f: &Value, args: &[Value]) -> Vec<Value> {
    run_fn(toy, f.clone(), args).unwrap_or_else(|e| panic!("threw {e:?}"))
}

fn first(toy: &mut Toy, f: &Value, args: &[Value]) -> Value {
    ok(toy, f, args).into_iter().next().unwrap_or_default()
}

fn thrown(toy: &mut Toy, f: &Value, args: &[Value]) -> Value {
    match run_fn(toy, f.clone(), args) {
        Ok(v) => panic!("returned {v:?}"),
        Err(e) => e,
    }
}

/// A closure over `proto` whose upvalue 0 is a cell holding the closure itself.
fn recursive(toy: &mut Toy, proto: Rc<Proto<Toy>>) -> Value {
    let cell = toy.new_cell(Value::Nil);
    let f = Value::Func(Rc::new(Closure {
        proto,
        upvals: Box::new([cell.clone()]),
    }));
    Toy::cell_set(&cell, f.clone());
    f
}

fn native(f: NativeFn) -> Value {
    Value::Native(f)
}

// ---- loads, moves, arithmetic, compares ------------------------------------------------------

#[test]
fn loads_and_moves() {
    let mut b = Builder::<Toy>::new("loads", 0, false);
    b.word(Op::Nop as u32);
    b.abc(Op::LoadNil, 0, 1, 0);
    b.abc(Op::LoadBool, 2, 1, 1);
    b.load_int(2, 99).unwrap();
    b.load_int(3, -7).unwrap();
    let hi = b.konst(s("hi"));
    b.load_k(4, hi);
    for _ in 0..40_000 {
        b.konst(num(0.0));
    }
    let far = b.konst(num(40_000.0));
    b.load_k(5, far);
    b.abc(Op::Move, 6, 3, 0);
    b.abc(Op::Return, 0, 8, 0);
    let p = build(b);
    assert!(p.insns().any(|(_, i)| i.op() == Some(Op::LoadKX)));
    let mut toy = Toy::default();
    assert_eq!(
        ok(&mut toy, &func(p), &[]),
        [Value::Nil, Value::Nil, Value::Bool(true), num(-7.0), s("hi"), num(40_000.0), num(-7.0)]
    );
}

#[test]
fn wide_registers_move_through_low_ones() {
    // R(1000) = a; R(700) = R(1000) + 1 through low registers; return R(700), R(1000).
    let mut b = Builder::<Toy>::new("wide", 1, false);
    b.reserve_wide(1001);
    b.abc(Op::MoveTo, 0, 0, 0);
    b.word(1000);
    b.abc(Op::MoveFrom, 1, 0, 0);
    b.word(1000);
    let one = b.konst(num(1.0));
    b.abc(Op::AddK, 1, 1, one as u8);
    b.abc(Op::MoveTo, 1, 0, 0);
    b.word(700);
    b.abc(Op::MoveFrom, 2, 0, 0);
    b.word(700);
    b.abc(Op::MoveFrom, 3, 0, 0);
    b.word(1000);
    b.abc(Op::Return, 2, 3, 0);
    let p = build(b);
    assert_eq!(p.max_stack, 1001);
    let mut toy = Toy::default();
    assert_eq!(ok(&mut toy, &func(p), &[num(41.0)]), [num(42.0), num(41.0)]);

    let mut b = Builder::<Toy>::new("out_of_frame", 0, false);
    b.abc(Op::MoveFrom, 0, 0, 0);
    b.word(70_000);
    b.abc(Op::Return, 0, 1, 0);
    assert!(b.finish(()).is_err());
}

fn binop(op: Op) -> Value {
    let mut b = Builder::<Toy>::new("binop", 2, false);
    b.abc(op, 2, 0, 1);
    b.abc(Op::Return, 2, 2, 0);
    func(build(b))
}

fn kop(op: Op, k: Value) -> Value {
    let mut b = Builder::<Toy>::new("kop", 1, false);
    let k = b.konst(k);
    b.abc(op, 1, 0, k as u8);
    b.abc(Op::Return, 1, 2, 0);
    func(build(b))
}

fn unop(op: Op) -> Value {
    let mut b = Builder::<Toy>::new("unop", 1, false);
    b.abc(op, 1, 0, 0);
    b.abc(Op::Return, 1, 2, 0);
    func(build(b))
}

#[test]
fn number_arithmetic_fast_paths() {
    let mut toy = Toy::default();
    let cases = [
        (Op::Add, 9.0, Op::AddK),
        (Op::Sub, 5.0, Op::SubK),
        (Op::Mul, 14.0, Op::MulK),
        (Op::Div, 3.5, Op::DivK),
        (Op::IDiv, 3.0, Op::IDivK),
        (Op::Mod, 1.0, Op::ModK),
        (Op::Pow, 49.0, Op::PowK),
    ];
    for (op, want, kop_) in cases {
        assert_eq!(first(&mut toy, &binop(op), &[num(7.0), num(2.0)]), num(want), "{op:?}");
        assert_eq!(first(&mut toy, &kop(kop_, num(2.0)), &[num(7.0)]), num(want), "{kop_:?}");
    }
    // The toy's `%` is C's fmod (the dividend's sign); its `//` floors.
    assert_eq!(first(&mut toy, &binop(Op::Mod), &[num(-7.0), num(2.0)]), num(-1.0));
    assert_eq!(first(&mut toy, &binop(Op::IDiv), &[num(-7.0), num(2.0)]), num(-4.0));
    assert_eq!(first(&mut toy, &unop(Op::Neg), &[num(7.0)]), num(-7.0));
}

#[test]
fn typed_arithmetic_facts_fallbacks_and_breakpoints() {
    use op::RegType::*;
    let mut toy = Toy::default();
    for kind in [I32, I64, F32, F64] {
        assert_eq!(kind.binary(ArithOp::Pow, kind), None);
        for (op, expected) in [(Op::Add, 9.0), (Op::Sub, 5.0), (Op::Mul, 14.0), (Op::Div, 3.5), (Op::Mod, 1.0)] {
            let typed = kind.binary(ArithOp::of(op).unwrap(), kind).unwrap();
            assert_eq!(typed.untyped(), op);
            assert_eq!(typed.reg_type(), Some(kind));
            // The toy stores only f64. Wrong hints must be harmless.
            assert_eq!(first(&mut toy, &binop(typed), &[num(7.0), num(2.0)]), num(expected));
        }
    }
    assert_eq!(F32.binary(ArithOp::Add, F64), None);
    assert_eq!(first(&mut toy, &binop(Op::AddF64), &[s("a"), s("b")]), s("ab"));
    let mut b = Builder::<Toy>::new("typed", 3, false);
    b.abc(Op::AddF64, 0, 0, 1);
    b.abc(Op::MulF64, 0, 0, 0);
    b.abc(Op::SubF64, 0, 1, 0);
    b.abc(Op::DivF64, 1, 0, 2);
    b.abc(Op::Return, 0, 3, 0);
    let p = build(b);
    let f = func(p.clone());
    let check = |toy: &mut Toy| {
        assert_eq!(ok(toy, &f, &[num(2.0), num(3.0), num(2.0)]), [num(-22.0), num(-11.0)]);
    };
    check(&mut toy);
    assert!(matches!(thrown(&mut toy, &f, &[num(2.0), num(3.0), s("x")]), Value::Str(_)));
    let stops = record_stops(&mut toy);
    assert!(debug::set_breakpoint(&p, 1));
    assert!(debug::set_breakpoint(&p, 2));
    check(&mut toy);
    assert_eq!(*stops.borrow(), [1, 2]);
}

#[test]
fn constant_into_typed_arithmetic_preserves_dynamic_fallback() {
    // The toy's narrow hints always miss. A fused LoadK + AddI32 still
    // executes the string slow path once and can stop on the Add.
    let mut b = Builder::<Toy>::new("constant_add", 1, false);
    let k = b.konst(s("!"));
    b.load_k(1, k);
    b.abc(Op::AddI32, 0, 0, 1);
    b.abc(Op::Return, 0, 2, 0);
    let p = build(b);
    let f = func(p.clone());
    let mut toy = Toy::default();
    assert_eq!(first(&mut toy, &f, &[s("a")]), s("a!"));
    let stops = record_stops(&mut toy);
    assert!(debug::set_breakpoint(&p, 1));
    assert_eq!(first(&mut toy, &f, &[s("b")]), s("b!"));
    assert_eq!(*stops.borrow(), [1]);
}

#[test]
fn arithmetic_slow_paths() {
    let mut toy = Toy::default();
    assert_eq!(first(&mut toy, &binop(Op::Add), &[s("a"), s("b")]), s("ab"));
    assert!(matches!(thrown(&mut toy, &binop(Op::Sub), &[s("a"), num(1.0)]), Value::Str(m) if m.contains("arithmetic")));
    assert!(matches!(thrown(&mut toy, &unop(Op::Neg), &[s("x")]), Value::Str(m) if m.contains("negate")));

    // A metamethod-style slow path that runs bytecode reentrantly: `t + x` calls `t.add(t, x)`.
    let mut add = Builder::<Toy>::new("add", 2, false);
    let ten = add.konst(num(10.0));
    add.abc(Op::MulK, 2, 1, ten as u8);
    add.abc(Op::Return, 2, 2, 0);
    let t = Value::table();
    if let Value::Table(t) = &t {
        t.borrow_mut().map.insert("add".into(), func(build(add)));
    }
    assert_eq!(first(&mut toy, &binop(Op::Add), &[t.clone(), num(5.0)]), num(50.0));
    assert_eq!(first(&mut toy, &kop(Op::AddK, num(4.0)), &[t]), num(40.0));
}

#[test]
fn not_len_concat() {
    let mut toy = Toy::default();
    assert_eq!(first(&mut toy, &unop(Op::Not), &[Value::Nil]), Value::Bool(true));
    assert_eq!(first(&mut toy, &unop(Op::Not), &[num(0.0)]), Value::Bool(false));
    assert_eq!(first(&mut toy, &unop(Op::Len), &[s("hello")]), num(5.0));
    assert!(matches!(thrown(&mut toy, &unop(Op::Len), &[num(1.0)]), Value::Str(m) if m.contains("length")));

    let mut b = Builder::<Toy>::new("concat", 3, false);
    b.abc(Op::Concat, 3, 0, 2);
    b.abc(Op::Return, 3, 2, 0);
    let f = func(build(b));
    assert_eq!(first(&mut toy, &f, &[s("a"), num(1.0), s("b")]), s("a1b"));
}

#[test]
fn comparisons() {
    let mut toy = Toy::default();
    let ops = [Op::Eq, Op::Ne, Op::Lt, Op::Le, Op::Gt, Op::Ge];
    let want = [false, true, false, false, true, true];
    for (op, w) in ops.into_iter().zip(want) {
        assert_eq!(first(&mut toy, &binop(op), &[num(7.0), num(2.0)]), Value::Bool(w), "{op:?}");
    }
    assert_eq!(first(&mut toy, &binop(Op::Le), &[num(2.0), num(2.0)]), Value::Bool(true));
    assert_eq!(first(&mut toy, &binop(Op::Lt), &[num(f64::NAN), num(1.0)]), Value::Bool(false));
    assert_eq!(first(&mut toy, &binop(Op::Ge), &[num(f64::NAN), num(1.0)]), Value::Bool(false));
    // Fast hook, slow path, and an error.
    assert_eq!(first(&mut toy, &binop(Op::Eq), &[Value::Nil, Value::Nil]), Value::Bool(true));
    assert_eq!(first(&mut toy, &binop(Op::Eq), &[num(1.0), s("1")]), Value::Bool(false));
    assert_eq!(first(&mut toy, &binop(Op::Lt), &[s("a"), s("b")]), Value::Bool(true));
    assert!(matches!(thrown(&mut toy, &binop(Op::Lt), &[s("a"), num(1.0)]), Value::Str(m) if m.contains("compare")));
}

// ---- jumps ---------------------------------------------------------------------------------

/// `s = 0; i = 1; while not (i > n) do s = s + i; i = i + 1 end; return s`
#[test]
fn while_loop_with_compare_jump_and_backedge() {
    let mut b = Builder::<Toy>::new("while", 1, false);
    let one = b.konst(num(1.0));
    b.load_int(1, 0).unwrap();
    b.load_int(2, 1).unwrap();
    let head = b.pc();
    let exit = b.cmp_jump(Op::JumpIfGt, 2, 0, false);
    b.abc(Op::Add, 1, 1, 2);
    b.abc(Op::AddK, 2, 2, one as u8);
    b.jump_to(Op::JumpBack, 0, None, head).unwrap();
    b.here(exit).unwrap();
    b.abc(Op::Return, 1, 2, 0);
    let f = func(build(b));
    let mut toy = Toy::default();
    assert_eq!(first(&mut toy, &f, &[num(100.0)]), num(5050.0));
    assert_eq!(first(&mut toy, &f, &[num(0.0)]), num(0.0));
}

/// `if not x then return "falsy" elseif not (x >= 0) then return "neg" else return "pos" end`,
/// plus a `JumpX` over dead code and string `==` / `~=` jumps.
#[test]
fn conditional_jumps() {
    let mut b = Builder::<Toy>::new("classify", 1, false);
    let (falsy, neg, pos, zero, yes) = (b.konst(s("falsy")), b.konst(s("neg")), b.konst(s("pos")), b.konst(s("zero")), b.konst(s("yes")));
    let skip = b.jump_far();
    b.abc(Op::Return, 0, 1, 0);
    b.here(skip).unwrap();
    let not_falsy = b.jump(Op::JumpIf, 0);
    b.load_k(1, falsy);
    b.abc(Op::Return, 1, 2, 0);
    b.here(not_falsy).unwrap();
    // Strings: `if x == "yes" then return "yes" end`, `if x ~= "zero" ... `.
    b.load_k(1, yes);
    let not_yes = b.cmp_jump(Op::JumpIfEq, 0, 1, true);
    b.abc(Op::Return, 1, 2, 0);
    b.here(not_yes).unwrap();
    b.load_int(1, 0).unwrap();
    let nonzero = b.cmp_jump(Op::JumpIfNe, 0, 1, false);
    b.load_k(1, zero);
    b.abc(Op::Return, 1, 2, 0);
    b.here(nonzero).unwrap();
    let positive = b.cmp_jump(Op::JumpIfGe, 0, 1, false);
    b.load_k(1, neg);
    b.abc(Op::Return, 1, 2, 0);
    b.here(positive).unwrap();
    let falsy2 = b.jump(Op::JumpIfNot, 0);
    b.load_k(1, pos);
    b.abc(Op::Return, 1, 2, 0);
    b.here(falsy2).unwrap();
    b.abc(Op::Return, 0, 1, 0);
    let f = func(build(b));
    let mut toy = Toy::default();
    for (arg, want) in [
        (Value::Nil, "falsy"),
        (Value::Bool(false), "falsy"),
        (num(-3.0), "neg"),
        (num(0.0), "zero"),
        (num(4.0), "pos"),
        (s("yes"), "yes"),
    ] {
        assert_eq!(first(&mut toy, &f, std::slice::from_ref(&arg)), s(want), "{arg:?}");
    }
    // Every compare-and-jump op, both senses.
    for (op, a, c, taken) in [
        (Op::JumpIfLt, 1.0, 2.0, true),
        (Op::JumpIfLe, 2.0, 2.0, true),
        (Op::JumpIfGt, 1.0, 2.0, false),
        (Op::JumpIfGe, 1.0, 2.0, false),
        (Op::JumpIfEq, 1.0, 1.0, true),
        (Op::JumpIfNe, 1.0, 1.0, false),
    ] {
        for negate in [false, true] {
            let mut b = Builder::<Toy>::new("cj", 2, false);
            let l = b.cmp_jump(op, 0, 1, negate);
            b.abc(Op::LoadBool, 2, 0, 0);
            b.abc(Op::Return, 2, 2, 0);
            b.here(l).unwrap();
            b.abc(Op::LoadBool, 2, 1, 0);
            b.abc(Op::Return, 2, 2, 0);
            let f = func(build(b));
            assert_eq!(first(&mut toy, &f, &[num(a), num(c)]), Value::Bool(taken != negate), "{op:?} {negate}");
        }
    }
}

// ---- calls ---------------------------------------------------------------------------------

fn three() -> Value {
    let mut b = Builder::<Toy>::new("three", 3, false);
    b.abc(Op::Return, 0, 4, 0);
    func(build(b))
}

fn record_stops(toy: &mut Toy) -> Rc<std::cell::RefCell<Vec<usize>>> {
    use lumen_vm::bytecode::debug::{Action, Debugger, Event};
    use std::cell::RefCell;

    struct Stops(Rc<RefCell<Vec<usize>>>);
    impl Debugger<Toy> for Stops {
        fn event(&mut self, _: &mut Toy, th: &mut Thread<Toy>, ev: Event<'_, Value>) -> Action {
            assert!(matches!(ev, Event::Breakpoint));
            self.0.borrow_mut().push(th.debug_frames()[0].pc);
            Action::Continue
        }
    }
    let stops = Rc::new(RefCell::new(Vec::new()));
    toy.debug.attach(Box::new(Stops(stops.clone())));
    stops
}

#[test]
fn call_window_moves_preserve_aliases_and_breakpoints() {
    let mut b = Builder::<Toy>::new("window", 1, false);
    let k = b.konst(three());
    let tmp = b.konst(s("temporary"));
    b.load_k(1, k);
    b.load_k(3, tmp);
    b.abc(Op::Move, 2, 0, 0);
    b.load_k(4, tmp);
    b.abc(Op::Move, 3, 2, 0);
    b.abc(Op::Move, 3, 3, 0);
    b.abc(Op::Move, 4, 3, 0);
    b.abc(Op::Call, 1, 4, 0);
    b.abc(Op::Return, 1, 0, 0);
    let p = build(b);
    let f = func(p.clone());
    let mut toy = Toy::default();
    let value = Rc::new("owned".to_string());
    let check = |toy: &mut Toy| {
        let out = ok(toy, &f, &[Value::Str(value.clone())]);
        assert_eq!(out, [s("owned"), s("owned"), s("owned")]);
        drop(out);
        assert_eq!(Rc::strong_count(&value), 1);
    };
    check(&mut toy);
    let stops = record_stops(&mut toy);
    assert!(debug::set_breakpoint(&p, 3));
    assert!(debug::set_breakpoint(&p, 4));
    assert!(debug::set_breakpoint(&p, 7));
    check(&mut toy);
    assert_eq!(*stops.borrow(), [3, 4, 7]);
}

#[test]
fn tiny_leaf_calls_preserve_tier_results_fallback_and_debugging() {
    use lumen_vm::bytecode::debug::{self, Action, Debugger, Event};
    use std::cell::Cell;

    struct Stop(Rc<Cell<bool>>);
    impl Debugger<Toy> for Stop {
        fn event(&mut self, _: &mut Toy, th: &mut Thread<Toy>, ev: Event<'_, Value>) -> Action {
            assert!(matches!(ev, Event::Breakpoint));
            assert_eq!(th.debug_frames()[0].pc, 1);
            self.0.set(true);
            Action::Continue
        }
    }

    let mut b = Builder::<Toy>::new("sum", 2, false);
    b.abc(Op::Add, 2, 0, 1);
    b.abc(Op::Return, 2, 2, 0);
    let sum = build(b);
    let mut w = Builder::<Toy>::new("wrapper", 3, false);
    w.abc(Op::Move, 3, 0, 0);
    w.abc(Op::Move, 4, 1, 0);
    w.abc(Op::Move, 5, 2, 0);
    w.abc(Op::Call, 3, 3, 2);
    w.abc(Op::Return, 3, 2, 0);
    let caller = func(build(w));
    let mut toy = Toy::default();
    let args = [func(sum.clone()), num(3.0), num(4.0)];
    assert_eq!(ok(&mut toy, &caller, &args), [num(7.0)]);
    assert_eq!(first(&mut toy, &caller, &[func(sum.clone()), s("a"), s("b")]), s("ab"));
    let e = thrown(&mut toy, &caller, &[func(sum.clone()), s("x"), Value::Nil]);
    assert!(format!("{e:?}").contains("arithmetic"));
    // Once compiled, entries no longer advance the interpreter counter.
    if !jit_eager() {
        assert_eq!(sum.tier.calls.get(), 3);
    }

    let stopped = Rc::new(Cell::new(false));
    toy.debug.attach(Box::new(Stop(stopped.clone())));
    assert!(debug::set_breakpoint(&sum, 1));
    assert_eq!(ok(&mut toy, &caller, &args), [num(7.0)]);
    assert!(stopped.get());
}

#[test]
fn fixed_and_variable_results() {
    let mut toy = Toy::default();
    let f = three();
    // Missing arguments are nil, extra ones dropped.
    assert_eq!(ok(&mut toy, &f, &[num(1.0), num(2.0)]), [num(1.0), num(2.0), Value::Nil]);
    assert_eq!(ok(&mut toy, &f, &[num(1.0), num(2.0), num(3.0), num(4.0)]), [num(1.0), num(2.0), num(3.0)]);

    // `return three(1, 2, 3)` through `Call C=0` and `Return B=0`, and `Call` keeping two.
    for (c, ret_b, want) in [(0u8, 0u8, 3usize), (3, 3, 2), (5, 5, 4)] {
        let mut b = Builder::<Toy>::new("g", 0, false);
        let k = b.konst(f.clone());
        b.load_k(0, k);
        b.load_int(1, 1).unwrap();
        b.load_int(2, 2).unwrap();
        b.load_int(3, 3).unwrap();
        b.abc(Op::Call, 0, 4, c);
        b.abc(Op::Return, 0, ret_b, 0);
        let g = func(build(b));
        let got = ok(&mut toy, &g, &[]);
        let mut expect = vec![num(1.0), num(2.0), num(3.0), Value::Nil];
        expect.truncate(want);
        assert_eq!(got, expect, "C={c}");
    }

    // Natives: `count(sumdiff(5, 3))` with both windows open-ended.
    let mut b = Builder::<Toy>::new("natives", 0, false);
    let (count, sd) = (b.konst(native(n_count)), b.konst(native(n_sumdiff)));
    b.load_k(0, count);
    b.load_k(1, sd);
    b.load_int(2, 5).unwrap();
    b.load_int(3, 3).unwrap();
    b.abc(Op::Call, 1, 3, 0);
    b.abc(Op::Call, 0, 0, 2);
    b.load_k(1, sd);
    b.load_int(2, 5).unwrap();
    b.load_int(3, 3).unwrap();
    b.abc(Op::Call, 1, 3, 3);
    b.abc(Op::Return, 0, 4, 0);
    let g = func(build(b));
    assert_eq!(ok(&mut toy, &g, &[]), [num(2.0), num(8.0), num(2.0)]);
}

#[test]
fn calling_values() {
    let mut toy = Toy::default();
    let mut b = Builder::<Toy>::new("call1", 2, false);
    b.abc(Op::Call, 0, 2, 2);
    b.abc(Op::Return, 0, 2, 0);
    let call1 = func(build(b));
    assert!(matches!(thrown(&mut toy, &call1, &[num(1.0), num(2.0)]), Value::Str(m) if m.contains("attempt to call")));

    // `t(x)` is `t.call(t, x)` through `call_other`'s retry.
    let mut inc = Builder::<Toy>::new("inc", 2, false);
    let one = inc.konst(num(1.0));
    inc.abc(Op::AddK, 2, 1, one as u8);
    inc.abc(Op::Return, 2, 2, 0);
    let t = Value::table();
    if let Value::Table(t) = &t {
        t.borrow_mut().map.insert("call".into(), func(build(inc)));
    }
    assert_eq!(first(&mut toy, &call1, &[t, num(41.0)]), num(42.0));
}

#[test]
fn tail_calls_run_in_constant_frames() {
    let mut toy = Toy::default();
    // count(n, acc): if n == 0 then return acc end; return count(n - 1, acc + 1)
    let mut b = Builder::<Toy>::new("count", 2, false);
    b.upvals(1);
    let one = b.konst(num(1.0));
    b.load_int(2, 0).unwrap();
    let rec = b.cmp_jump(Op::JumpIfEq, 0, 2, true);
    b.abc(Op::Return, 1, 2, 0);
    b.here(rec).unwrap();
    b.abc(Op::GetUpvalCell, 2, 0, 0);
    b.abc(Op::SubK, 3, 0, one as u8);
    b.abc(Op::AddK, 4, 1, one as u8);
    b.abc(Op::TailCall, 2, 3, 0);
    let f = recursive(&mut toy, build(b));
    let mut th = Thread::<Toy>::new();
    th.set_max_depth(50);
    let r = call(&mut toy, &mut th, f, &[num(1e6), num(0.0)]).unwrap();
    assert_eq!(th.rets(r), [num(1e6)]);
    th.pop_rets(r);
    assert_eq!((th.depth(), th.top()), (0, 0));

    // Tail calls to a native and to a `call_other` value return all their results.
    let mut b = Builder::<Toy>::new("tail_native", 2, false);
    let sd = b.konst(native(n_sumdiff));
    b.load_k(2, sd);
    b.abc(Op::Move, 3, 0, 0);
    b.abc(Op::Move, 4, 1, 0);
    b.abc(Op::TailCall, 2, 3, 0);
    let g = func(build(b));
    assert_eq!(ok(&mut toy, &g, &[num(5.0), num(3.0)]), [num(8.0), num(2.0)]);
    let t = Value::table();
    if let Value::Table(t) = &t {
        t.borrow_mut().map.insert("call".into(), three());
    }
    let mut b = Builder::<Toy>::new("tail_other", 1, false);
    b.abc(Op::Move, 1, 0, 0);
    b.load_int(2, 7).unwrap();
    b.abc(Op::TailCall, 1, 2, 0);
    let g = func(build(b));
    // `three(t, 7)` returns `t, 7, nil`.
    assert_eq!(ok(&mut toy, &g, std::slice::from_ref(&t)), [t, num(7.0), Value::Nil]);
}

#[test]
fn varargs() {
    let mut toy = Toy::default();
    // all(...): return ...
    let mut b = Builder::<Toy>::new("all", 0, true);
    b.abc(Op::Varargs, 0, 0, 0);
    b.abc(Op::Return, 0, 0, 0);
    let all = func(build(b));
    assert_eq!(ok(&mut toy, &all, &[]), []);
    assert_eq!(ok(&mut toy, &all, &[num(1.0), s("x")]), [num(1.0), s("x")]);

    // two(a, ...): local x, y = ...; return a, x, y
    let mut b = Builder::<Toy>::new("two", 1, true);
    b.abc(Op::Varargs, 1, 3, 0);
    b.abc(Op::Return, 0, 4, 0);
    let two = func(build(b));
    assert_eq!(ok(&mut toy, &two, &[]), [Value::Nil, Value::Nil, Value::Nil]);
    assert_eq!(ok(&mut toy, &two, &[num(1.0)]), [num(1.0), Value::Nil, Value::Nil]);
    assert_eq!(ok(&mut toy, &two, &[num(1.0), num(2.0), num(3.0), num(4.0)]), [num(1.0), num(2.0), num(3.0)]);

    // fwd(...): return count(...), from a nested vararg call
    let mut b = Builder::<Toy>::new("fwd", 0, true);
    let c = b.konst(native(n_count));
    b.load_k(0, c);
    b.abc(Op::Varargs, 1, 0, 0);
    b.abc(Op::Call, 0, 0, 2);
    b.abc(Op::Return, 0, 2, 0);
    let fwd = func(build(b));
    let args: Vec<Value> = (0..300).map(|i| num(i as f64)).collect();
    assert_eq!(ok(&mut toy, &fwd, &args), [num(300.0)]);
}

/// A return to a caller wanting a fixed count leaves `top` after the results, not where the
/// callee's arguments ended: every later return clears up to `top`, so a stale one made deep
/// recursion with many arguments quadratic.
#[test]
fn fixed_count_return_resets_top() {
    let mut toy = Toy::default();
    let mut b = Builder::<Toy>::new("one", 0, true);
    b.load_int(0, 1).unwrap();
    b.abc(Op::Return, 0, 2, 0);
    let one = func(build(b));
    // outer(...): local x = one(...); return top
    let mut b = Builder::<Toy>::new("outer", 0, true);
    let k = b.konst(one);
    b.load_k(0, k);
    b.abc(Op::Varargs, 1, 0, 0);
    b.abc(Op::Call, 0, 0, 2);
    b.ext(EXT_TOP, 1, 0, 0);
    b.abc(Op::Return, 1, 2, 0);
    let outer = func(build(b));
    let args: Vec<Value> = (0..300).map(|i| num(i as f64)).collect();
    // `outer` sits at slot 0 with its 300 arguments below its base; `x` is its register 0.
    assert_eq!(ok(&mut toy, &outer, &args), [num(302.0)]);
}

// ---- closures and upvalues -----------------------------------------------------------------

#[test]
fn counters_share_their_cell() {
    let mut child = Builder::<Toy>::new("tick", 0, false);
    child.upvals(1);
    let one = child.konst(num(1.0));
    child.abc(Op::GetUpvalCell, 0, 0, 0);
    child.abc(Op::AddK, 0, 0, one as u8);
    child.abc(Op::SetUpvalCell, 0, 0, 0);
    child.abc(Op::Return, 0, 2, 0);
    let child = build(child);
    // make(): local c = 0; return function() c = c + 1; return c end, function() return c end
    let mut peek = Builder::<Toy>::new("peek", 0, false);
    peek.upvals(1);
    peek.abc(Op::GetUpvalCell, 0, 0, 0);
    peek.abc(Op::Return, 0, 2, 0);
    let peek = build(peek);
    let mut b = Builder::<Toy>::new("make", 0, false);
    let (ci, pi) = (b.child(child), b.child(peek));
    b.load_int(0, 0).unwrap();
    b.abc(Op::NewCell, 0, 0, 0);
    b.closure(1, ci, &[(CAPTURE_REG, 0)]);
    b.closure(2, pi, &[(CAPTURE_REG, 0)]);
    b.abc(Op::Return, 1, 3, 0);
    let make = func(build(b));
    let mut toy = Toy::default();
    let pair = ok(&mut toy, &make, &[]);
    let (tick, peek) = (&pair[0], &pair[1]);
    for i in 1..=3 {
        assert_eq!(first(&mut toy, tick, &[]), num(i as f64));
    }
    assert_eq!(first(&mut toy, peek, &[]), num(3.0));
    let other = ok(&mut toy, &make, &[]);
    assert_eq!(first(&mut toy, &other[0], &[]), num(1.0));
    assert_eq!(first(&mut toy, peek, &[]), num(3.0));
}

/// `for i = 0, 2 do local x = i; t[i] = function() return x end; u[i] = function() return i end;
/// x = x + 10 end`: every iteration gets a fresh `x` (a new cell) and its own `i` (by value).
#[test]
fn loop_captures_a_fresh_variable_each_iteration() {
    let mut getc = Builder::<Toy>::new("get_x", 0, false);
    getc.upvals(1);
    getc.abc(Op::GetUpvalCell, 0, 0, 0);
    getc.abc(Op::Return, 0, 2, 0);
    let getc = build(getc);
    let mut getv = Builder::<Toy>::new("get_i", 0, false);
    getv.upvals(1);
    getv.abc(Op::GetUpval, 0, 0, 0);
    getv.abc(Op::Return, 0, 2, 0);
    let getv = build(getv);

    let mut b = Builder::<Toy>::new("fill", 2, false);
    let (gc, gv) = (b.child(getc), b.child(getv));
    let ten = b.konst(num(10.0));
    b.load_int(2, 2).unwrap();
    b.load_int(3, 1).unwrap();
    b.load_int(4, 0).unwrap();
    let exit = b.jump(Op::ForNPrep, 2);
    let body = b.pc();
    b.abc(Op::NewCell, 5, 4, 0);
    b.closure(6, gc, &[(CAPTURE_REG, 5)]);
    b.abc(Op::SetIndex, 6, 0, 4);
    b.closure(6, gv, &[(CAPTURE_REG, 4)]);
    b.abc(Op::SetIndex, 6, 1, 4);
    b.abc(Op::GetCell, 7, 5, 0);
    b.abc(Op::AddK, 7, 7, ten as u8);
    b.abc(Op::SetCell, 5, 7, 0);
    b.jump_to(Op::ForNLoop, 2, None, body).unwrap();
    b.here(exit).unwrap();
    b.abc(Op::Return, 0, 1, 0);
    let fill = func(build(b));

    let mut toy = Toy::default();
    let (t, u) = (Value::table(), Value::table());
    ok(&mut toy, &fill, &[t.clone(), u.clone()]);
    let items = |v: &Value| match v {
        Value::Table(t) => t.borrow().arr.clone(),
        _ => unreachable!(),
    };
    let xs: Vec<Value> = items(&t).iter().map(|f| first(&mut toy, f, &[])).collect();
    let is: Vec<Value> = items(&u).iter().map(|f| first(&mut toy, f, &[])).collect();
    assert_eq!(xs, [num(10.0), num(11.0), num(12.0)]);
    assert_eq!(is, [num(0.0), num(1.0), num(2.0)]);
}

#[test]
fn upvalues_of_upvalues() {
    // outer(k): return function() return function() return k end end
    let mut inner = Builder::<Toy>::new("inner", 0, false);
    inner.upvals(1);
    inner.abc(Op::GetUpval, 0, 0, 0);
    inner.abc(Op::Return, 0, 2, 0);
    let inner = build(inner);
    let mut middle = Builder::<Toy>::new("middle", 0, false);
    middle.upvals(1);
    let ii = middle.child(inner);
    middle.closure(0, ii, &[(CAPTURE_UPVAL, 0)]);
    middle.abc(Op::Return, 0, 2, 0);
    let middle = build(middle);
    let mut outer = Builder::<Toy>::new("outer", 1, false);
    let mi = outer.child(middle);
    outer.closure(1, mi, &[(CAPTURE_REG, 0)]);
    outer.abc(Op::Return, 1, 2, 0);
    let outer = func(build(outer));
    let mut toy = Toy::default();
    let m = first(&mut toy, &outer, &[s("k")]);
    let i = first(&mut toy, &m, &[]);
    assert_eq!(first(&mut toy, &i, &[]), s("k"));
}

// ---- tables and globals ------------------------------------------------------------------

#[test]
fn fields_indexes_methods_and_globals() {
    // m(self, a): return self.x + a
    let mut m = Builder::<Toy>::new("m", 2, false);
    let x = m.konst(s("x"));
    m.keyed(Op::GetField, 2, 0, x);
    m.abc(Op::Add, 2, 2, 1);
    m.abc(Op::Return, 2, 2, 0);
    let m = func(build(m));

    // f(t): t.x = 5; t[1] = t.x + 1; local r = t:m(4); g = r; for 1..10 do r = r + g end; return t[1], r
    let mut b = Builder::<Toy>::new("f", 1, false);
    let (x, mk, g, one) = (b.konst(s("x")), b.konst(s("m")), b.konst(s("g")), b.konst(num(1.0)));
    b.load_int(1, 5).unwrap();
    b.keyed(Op::SetField, 1, 0, x);
    b.keyed(Op::GetField, 2, 0, x);
    b.abc(Op::AddK, 2, 2, one as u8);
    b.load_int(3, 1).unwrap();
    b.abc(Op::SetIndex, 2, 0, 3);
    b.keyed(Op::Method, 4, 0, mk);
    b.load_int(6, 4).unwrap();
    b.abc(Op::Call, 4, 3, 2);
    b.keyed(Op::SetGlobal, 4, 0, g);
    b.load_int(5, 10).unwrap();
    b.load_int(6, 1).unwrap();
    b.load_int(7, 1).unwrap();
    let exit = b.jump(Op::ForNPrep, 5);
    let body = b.pc();
    b.keyed(Op::GetGlobal, 8, 0, g);
    b.abc(Op::Add, 4, 4, 8);
    b.jump_to(Op::ForNLoop, 5, None, body).unwrap();
    b.here(exit).unwrap();
    b.abc(Op::GetIndex, 2, 0, 3);
    b.abc(Op::Move, 3, 4, 0);
    b.abc(Op::Return, 2, 3, 0);
    let p = build(b);
    assert_eq!(p.ic_count, 5);
    let f = func(p);

    let mut toy = Toy::default();
    let t = Value::table();
    if let Value::Table(t) = &t {
        t.borrow_mut().map.insert("m".into(), m);
    }
    assert_eq!(ok(&mut toy, &f, std::slice::from_ref(&t)), [num(6.0), num(99.0)]);
    // One miss per global site: the IC serves every later lookup.
    assert_eq!(toy.global_misses, 2);
    assert_eq!(toy.global("g"), num(9.0));
    assert!(matches!(thrown(&mut toy, &f, &[num(1.0)]), Value::Str(m) if m.contains("index")));
}

#[test]
fn keyed_ops_take_a_wide_form_for_large_operands() {
    let mut b = Builder::<Toy>::new("wide", 1, false);
    for _ in 0..70_000 {
        b.konst(Value::Nil);
    }
    let k = b.konst(s("deep"));
    let ic = b.keyed(Op::GetField, 1, 0, k);
    b.abc(Op::Return, 1, 2, 0);
    let p = build(b);
    let (_, i) = p.insns().next().unwrap();
    assert_eq!((i.c(), i.len, i.k(), i.ic()), (1, 3, k as usize, ic as usize));
    let t = Value::table();
    if let Value::Table(t) = &t {
        t.borrow_mut().map.insert("deep".into(), num(3.0));
    }
    let mut toy = Toy::default();
    assert_eq!(first(&mut toy, &func(p), &[t]), num(3.0));
}

// ---- loops ---------------------------------------------------------------------------------

fn numeric_for(start: f64, limit: f64, step: f64) -> (Value, Value) {
    // local n, s = 0, 0; for i = start, limit, step do n = n + 1; s = s + i end; return n, s
    let mut b = Builder::<Toy>::new("nfor", 3, false);
    let one = b.konst(num(1.0));
    b.load_int(3, 0).unwrap();
    b.load_int(4, 0).unwrap();
    b.abc(Op::Move, 5, 1, 0);
    b.abc(Op::Move, 6, 2, 0);
    b.abc(Op::Move, 7, 0, 0);
    let exit = b.jump(Op::ForNPrep, 5);
    let body = b.pc();
    b.abc(Op::AddK, 3, 3, one as u8);
    b.abc(Op::Add, 4, 4, 7);
    b.jump_to(Op::ForNLoop, 5, None, body).unwrap();
    b.here(exit).unwrap();
    b.abc(Op::Return, 3, 3, 0);
    let f = func(build(b));
    let mut toy = Toy::default();
    let r = ok(&mut toy, &f, &[num(start), num(limit), num(step)]);
    (r[0].clone(), r[1].clone())
}

#[test]
fn numeric_for_header_add_preserves_slow_paths_and_breakpoints() {
    let mut b = Builder::<Toy>::new("accumulate", 2, false);
    b.load_int(2, 3).unwrap();
    b.load_int(3, 1).unwrap();
    b.load_int(4, 1).unwrap();
    let exit = b.jump(Op::ForNPrep, 2);
    let body = b.pc();
    b.abc(Op::Add, 0, 0, 1);
    b.jump_to(Op::ForNLoop, 2, None, body).unwrap();
    b.here(exit).unwrap();
    b.abc(Op::Return, 0, 2, 0);
    let p = build(b);
    let f = func(p.clone());
    let mut toy = Toy::default();
    assert_eq!(first(&mut toy, &f, &[num(1.0), num(2.0)]), num(7.0));
    assert_eq!(first(&mut toy, &f, &[s("a"), s("b")]), s("abbb"));
    let stops = record_stops(&mut toy);
    assert!(debug::set_breakpoint(&p, body));
    assert_eq!(first(&mut toy, &f, &[num(1.0), num(2.0)]), num(7.0));
    assert_eq!(*stops.borrow(), [body; 3]);
}

#[test]
fn numeric_for_loops() {
    assert_eq!(numeric_for(1.0, 10.0, 1.0), (num(10.0), num(55.0)));
    assert_eq!(numeric_for(0.0, 2.0, 0.5), (num(5.0), num(5.0)));
    assert_eq!(numeric_for(10.0, 1.0, -3.0), (num(4.0), num(22.0)));
    assert_eq!(numeric_for(5.0, 1.0, 1.0), (num(0.0), num(0.0)));

    let mut b = Builder::<Toy>::new("bad_for", 1, false);
    b.load_int(1, 1).unwrap();
    b.load_int(2, 1).unwrap();
    let exit = b.jump(Op::ForNPrep, 0);
    let body = b.pc();
    b.jump_to(Op::ForNLoop, 0, None, body).unwrap();
    b.here(exit).unwrap();
    b.abc(Op::Return, 0, 1, 0);
    let f = func(build(b));
    let mut toy = Toy::default();
    assert!(matches!(thrown(&mut toy, &f, &[s("x")]), Value::Str(m) if m.contains("Limit")));
}

/// `local s = 0; for k, v in gen, state, control do s = s + v end; return s`
fn generic_for() -> Value {
    let mut b = Builder::<Toy>::new("gfor", 3, false);
    b.abc(Op::Move, 4, 0, 0);
    b.abc(Op::Move, 5, 1, 0);
    b.abc(Op::Move, 6, 2, 0);
    b.load_int(3, 0).unwrap();
    let to_call = b.jump(Op::ForGenPrep, 4);
    let body = b.pc();
    b.abc(Op::Add, 3, 3, 8);
    b.here(to_call).unwrap();
    b.abc(Op::ForGenCall, 4, 0, 2);
    b.jump_to(Op::ForGenLoop, 4, None, body).unwrap();
    b.abc(Op::Return, 3, 2, 0);
    func(build(b))
}

#[test]
fn generic_for_calls_the_generator_or_takes_the_fast_path() {
    // gen(limit, c): if c >= limit then return nil end; return c + 1, (c + 1) * 2
    let mut g = Builder::<Toy>::new("gen", 2, false);
    let (one, two) = (g.konst(num(1.0)), g.konst(num(2.0)));
    let more = g.cmp_jump(Op::JumpIfGe, 1, 0, true);
    g.abc(Op::LoadNil, 2, 0, 0);
    g.abc(Op::Return, 2, 2, 0);
    g.here(more).unwrap();
    g.abc(Op::AddK, 2, 1, one as u8);
    g.abc(Op::MulK, 3, 2, two as u8);
    g.abc(Op::Return, 2, 3, 0);
    let gen = func(build(g));
    let f = generic_for();
    let mut toy = Toy::default();
    assert_eq!(first(&mut toy, &f, &[gen.clone(), num(3.0), num(0.0)]), num(12.0));
    assert_eq!(first(&mut toy, &f, &[gen, num(0.0), num(0.0)]), num(0.0));

    // The toy iterates a table in `iter_next` without a call.
    let t = Value::table();
    if let Value::Table(t) = &t {
        t.borrow_mut().arr = vec![num(5.0), num(6.0), num(7.0)];
    }
    assert_eq!(first(&mut toy, &f, &[t, Value::Nil, Value::Nil]), num(18.0));
}

// ---- handlers ------------------------------------------------------------------------------

/// `local ok, e = pcall(err, msg)` as a handler around a call: returns the caught value, or
/// "no error".
fn protect(callee: Value) -> Value {
    let mut b = Builder::<Toy>::new("protect", 1, false);
    let (f, no) = (b.konst(callee), b.konst(s("no error")));
    let catch = b.jump(Op::PushHandler, 1);
    b.load_k(2, f);
    b.abc(Op::Move, 3, 0, 0);
    b.abc(Op::Call, 2, 2, 1);
    b.abc(Op::PopHandler, 0, 0, 0);
    b.load_k(1, no);
    b.abc(Op::Return, 1, 2, 0);
    b.here(catch).unwrap();
    b.abc(Op::Return, 1, 2, 0);
    func(build(b))
}

#[test]
fn handlers_catch_in_the_frame_and_across_frames() {
    let mut toy = Toy::default();
    assert_eq!(first(&mut toy, &protect(native(n_error)), &[s("boom")]), s("boom"));
    assert_eq!(first(&mut toy, &protect(native(n_count)), &[s("boom")]), s("no error"));

    // h(x): line 7: return x - 1 (throws for a string), caught two frames up.
    let mut h = Builder::<Toy>::new("h", 1, false);
    let one = h.konst(num(1.0));
    h.line(7);
    h.abc(Op::SubK, 1, 0, one as u8);
    h.abc(Op::Return, 1, 2, 0);
    let h = func(build(h));
    let mut mid = Builder::<Toy>::new("mid", 1, false);
    let hk = mid.konst(h);
    mid.line(3);
    mid.load_k(1, hk);
    mid.abc(Op::Move, 2, 0, 0);
    mid.line(4);
    mid.abc(Op::Call, 1, 2, 2);
    mid.abc(Op::Return, 1, 2, 0);
    let mid = func(build(mid));
    toy.trace.clear();
    let caught = first(&mut toy, &protect(mid.clone()), &[s("x")]);
    assert!(matches!(&caught, Value::Str(m) if m.contains("arithmetic")));
    assert_eq!(
        toy.trace,
        [("h".into(), 7, true), ("mid".into(), 4, false), ("protect".into(), 0, false)]
    );
    assert_eq!(first(&mut toy, &protect(mid), &[num(5.0)]), s("no error"));

    // Calling nil is a VM error the handler catches too.
    assert!(matches!(first(&mut toy, &protect(Value::Nil), &[num(1.0)]), Value::Str(m) if m.contains("call")));
}

#[test]
fn nested_handlers_rethrow_and_popped_handlers_do_not_catch() {
    // inner handler catches e, rethrows "re:" .. e; outer catches that.
    let mut b = Builder::<Toy>::new("nested", 1, false);
    let (err, re) = (b.konst(native(n_error)), b.konst(s("re:")));
    let outer = b.jump(Op::PushHandler, 1);
    let inner = b.jump(Op::PushHandler, 2);
    b.load_k(3, err);
    b.abc(Op::Move, 4, 0, 0);
    b.abc(Op::Call, 3, 2, 1);
    b.abc(Op::Return, 0, 1, 0);
    b.here(inner).unwrap();
    b.load_k(3, err);
    b.load_k(4, re);
    b.abc(Op::Move, 5, 2, 0);
    b.abc(Op::Concat, 4, 4, 5);
    b.abc(Op::Call, 3, 2, 1);
    b.abc(Op::Return, 0, 1, 0);
    b.here(outer).unwrap();
    b.abc(Op::Return, 1, 2, 0);
    let f = func(build(b));
    let mut toy = Toy::default();
    assert_eq!(first(&mut toy, &f, &[s("e")]), s("re:e"));

    // A popped handler is gone: the throw leaves the function.
    let mut b = Builder::<Toy>::new("popped", 1, false);
    let err = b.konst(native(n_error));
    let l = b.jump(Op::PushHandler, 1);
    b.abc(Op::PopHandler, 0, 0, 0);
    b.load_k(2, err);
    b.abc(Op::Move, 3, 0, 0);
    b.abc(Op::Call, 2, 2, 1);
    b.abc(Op::Return, 0, 1, 0);
    b.here(l).unwrap();
    b.abc(Op::Return, 1, 2, 0);
    let f = func(build(b));
    let mut th = Thread::<Toy>::new();
    assert_eq!(call(&mut toy, &mut th, f, &[s("out")]), Err(s("out")));
    assert_eq!((th.depth(), th.top()), (0, 0));
}

#[test]
fn throws_unwind_through_reentrant_native_calls() {
    let mut toy = Toy::default();
    // via(x): return apply(error, x), protected: the throw crosses the native.
    let mut via = Builder::<Toy>::new("via", 1, false);
    let (ap, er) = (via.konst(native(n_apply)), via.konst(native(n_error)));
    via.load_k(1, ap);
    via.load_k(2, er);
    via.abc(Op::Move, 3, 0, 0);
    via.abc(Op::Call, 1, 3, 2);
    via.abc(Op::Return, 1, 2, 0);
    let via = func(build(via));
    assert_eq!(first(&mut toy, &protect(via), &[s("deep")]), s("deep"));
    // And a value comes back through it.
    let mut via = Builder::<Toy>::new("via2", 1, false);
    let (ap, f) = (via.konst(native(n_apply)), via.konst(unop(Op::Neg)));
    via.load_k(1, ap);
    via.load_k(2, f);
    via.abc(Op::Move, 3, 0, 0);
    via.abc(Op::Call, 1, 3, 2);
    via.abc(Op::Return, 1, 2, 0);
    let via = func(build(via));
    assert_eq!(first(&mut toy, &via, &[num(4.0)]), num(-4.0));
}

// ---- coroutines ----------------------------------------------------------------------------

/// gen(a): local x = yield(a + 1); local y, z = yield(x * 2, x * 3); return y + z
fn gen() -> Value {
    let mut b = Builder::<Toy>::new("gen", 1, false);
    let (one, two, three) = (b.konst(num(1.0)), b.konst(num(2.0)), b.konst(num(3.0)));
    b.abc(Op::AddK, 1, 0, one as u8);
    b.abc(Op::Yield, 1, 2, 2);
    b.abc(Op::MulK, 2, 1, two as u8);
    b.abc(Op::MulK, 3, 1, three as u8);
    b.abc(Op::Yield, 2, 3, 3);
    b.abc(Op::Add, 4, 2, 3);
    b.abc(Op::Return, 4, 2, 0);
    func(build(b))
}

fn yielded(s: Suspend<Value>) -> Value {
    match s {
        Suspend::Yield(v) => v,
        Suspend::Await(_) => panic!("await"),
        Suspend::Done(v) => panic!("done {v:?}"),
        Suspend::Throw(v) => panic!("throw {v:?}"),
    }
}

fn done(s: Suspend<Value>) -> Value {
    match s {
        Suspend::Done(v) => v,
        Suspend::Throw(v) => panic!("throw {v:?}"),
        _ => panic!("suspended"),
    }
}

#[test]
fn coroutine_yield_and_resume() {
    let mut toy = Toy::default();
    let mut co = coroutine(&mut toy, gen(), &[num(10.0)]).unwrap();
    assert_eq!(yielded(co.resume(&mut toy, Resume::Next(Value::Nil))), num(11.0));
    assert_eq!(yielded(co.resume(&mut toy, Resume::Next(num(5.0)))), num(10.0));
    assert_eq!(co.frame().unwrap().out(), [num(15.0)]);
    co.frame_mut().unwrap().extra_mut().push(num(7.0));
    assert_eq!(done(co.resume(&mut toy, Resume::Next(num(3.0)))), num(10.0));
    assert!(co.done());
    assert_eq!(done(co.resume(&mut toy, Resume::Next(Value::Nil))), Value::Nil);
    // The finished thread's buffers went back to the pool.
    assert_eq!(toy.pool.len(), 1);
    // A first `Return` finishes it unrun.
    let mut co = coroutine(&mut toy, gen(), &[num(1.0)]).unwrap();
    assert_eq!(done(co.resume(&mut toy, Resume::Return(s("r")))), s("r"));
    let mut co = coroutine(&mut toy, gen(), &[num(1.0)]).unwrap();
    co.resume(&mut toy, Resume::Next(Value::Nil));
    assert_eq!(done(co.resume(&mut toy, Resume::Return(s("early")))), s("early"));
}

#[test]
fn coroutines_park_a_whole_call_stack_and_natives_can_yield() {
    // inner(): local a, b = yield(1, 2); return a + b      (a native yield)
    let mut inner = Builder::<Toy>::new("inner", 0, false);
    let y = inner.konst(native(n_yield));
    inner.load_k(0, y);
    inner.load_int(1, 1).unwrap();
    inner.load_int(2, 2).unwrap();
    inner.abc(Op::Call, 0, 3, 3);
    inner.abc(Op::Add, 0, 0, 1);
    inner.abc(Op::Return, 0, 2, 0);
    let inner = func(build(inner));
    // body(): return inner() * 10
    let mut body = Builder::<Toy>::new("body", 0, false);
    let (ik, ten) = (body.konst(inner), body.konst(num(10.0)));
    body.load_k(0, ik);
    body.abc(Op::Call, 0, 1, 2);
    body.abc(Op::MulK, 0, 0, ten as u8);
    body.abc(Op::Return, 0, 2, 0);
    let body = func(build(body));
    let mut toy = Toy::default();
    let mut co = coroutine(&mut toy, body.clone(), &[]).unwrap();
    assert_eq!(yielded(co.resume(&mut toy, Resume::Next(Value::Nil))), num(1.0));
    let th = co.frame().unwrap();
    assert_eq!((th.out(), th.depth()), (&[num(2.0)][..], 2));
    assert_eq!(th.frames().map(|f| f.proto.name.to_string()).collect::<Vec<_>>(), ["inner", "body"]);
    co.frame_mut().unwrap().extra_mut().push(num(8.0));
    assert_eq!(done(co.resume(&mut toy, Resume::Next(num(9.0)))), num(170.0));

    // Not on a coroutine thread, and not across a native call.
    assert!(matches!(thrown(&mut toy, &body, &[]), Value::Str(m) if m.contains("yield outside")));
    let mut via = Builder::<Toy>::new("via", 0, false);
    let (ap, yk) = (via.konst(native(n_apply)), via.konst(native(n_yield)));
    via.load_k(0, ap);
    via.load_k(1, yk);
    via.load_int(2, 1).unwrap();
    via.abc(Op::Call, 0, 3, 2);
    via.abc(Op::Return, 0, 2, 0);
    let mut co = coroutine(&mut toy, func(build(via)), &[]).unwrap();
    assert!(matches!(co.resume(&mut toy, Resume::Next(Value::Nil)), Suspend::Throw(Value::Str(m)) if m.contains("yield outside")));
}

#[test]
fn pending_throws_are_raised_at_the_suspension() {
    // body(): try yield(1) catch e return "caught " .. e end
    let mut b = Builder::<Toy>::new("body", 0, false);
    let pre = b.konst(s("caught "));
    let catch = b.jump(Op::PushHandler, 0);
    b.load_int(1, 1).unwrap();
    b.abc(Op::Yield, 1, 2, 1);
    b.abc(Op::PopHandler, 0, 0, 0);
    b.abc(Op::Yield, 1, 2, 1);
    b.abc(Op::Return, 1, 2, 0);
    b.here(catch).unwrap();
    b.load_k(1, pre);
    b.abc(Op::Move, 2, 0, 0);
    b.abc(Op::Concat, 1, 1, 2);
    b.abc(Op::Return, 1, 2, 0);
    let body = func(build(b));
    let mut toy = Toy::default();
    let mut co = coroutine(&mut toy, body.clone(), &[]).unwrap();
    yielded(co.resume(&mut toy, Resume::Next(Value::Nil)));
    assert_eq!(done(co.resume(&mut toy, Resume::Throw(s("x")))), s("caught x"));
    // Past the handler the throw escapes and finishes the coroutine.
    let mut co = coroutine(&mut toy, body, &[]).unwrap();
    yielded(co.resume(&mut toy, Resume::Next(Value::Nil)));
    yielded(co.resume(&mut toy, Resume::Next(Value::Nil)));
    assert!(matches!(co.resume(&mut toy, Resume::Throw(s("y"))), Suspend::Throw(v) if v == s("y")));
    assert!(co.done());
}

#[test]
fn extension_ops_can_await() {
    // body(p): local v = await p; return v + 1
    let mut b = Builder::<Toy>::new("body", 1, false);
    let one = b.konst(num(1.0));
    b.ext(EXT_AWAIT, 1, 0, 0);
    b.abc(Op::AddK, 1, 1, one as u8);
    b.abc(Op::Return, 1, 2, 0);
    let mut toy = Toy::default();
    let mut co = coroutine(&mut toy, func(build(b)), &[s("promise")]).unwrap();
    assert!(matches!(co.resume(&mut toy, Resume::Next(Value::Nil)), Suspend::Await(v) if v == s("promise")));
    assert_eq!(done(co.resume(&mut toy, Resume::Next(num(41.0)))), num(42.0));
}

// ---- extension ops -------------------------------------------------------------------------

#[test]
fn fast_extensions_preserve_branches_fallback_and_breakpoints() {
    let mut b = Builder::<Toy>::new("sequence", 1, false);
    b.ext(EXT_ADDI, 0, 0, 2);
    let jump = b.jump(Op::JumpIf, 0);
    b.abc(Op::Return, 0, 2, 0);
    b.here(jump).unwrap();
    b.ext(EXT_ADDI, 0, 0, 3);
    let skip = b.jump(Op::JumpIfNot, 0);
    b.ext(EXT_ADDI, 0, 0, 4);
    b.ext(EXT_ADDI, 0, 0, 5);
    b.ext(EXT_ADDI, 1, 0, 6); // R1 makes ext_fast decline. Execute this once through ext.
    b.here(skip).unwrap();
    b.abc(Op::Return, 1, 2, 0);
    let p = build(b);
    let f = func(p.clone());
    let mut toy = Toy::default();
    assert_eq!(first(&mut toy, &f, &[num(1.0)]), num(21.0));
    let stops = record_stops(&mut toy);
    assert!(debug::set_breakpoint(&p, 4));
    assert!(debug::set_breakpoint(&p, 6));
    assert_eq!(first(&mut toy, &f, &[num(1.0)]), num(21.0));
    assert_eq!(*stops.borrow(), [4, 6]);
}

#[test]
fn interleaved_moves_extensions_and_typed_ops_stop_at_breakpoints() {
    let mut b = Builder::<Toy>::new("mixed", 1, false);
    let four = b.konst(num(4.0));
    let owned = b.konst(s("owned"));
    b.load_k(1, owned);
    b.abc(Op::Move, 1, 1, 0);
    b.abc(Op::Move, 0, 0, 0);
    b.ext(EXT_ADDI, 0, 0, 1);
    b.abc(Op::Move, 1, 0, 0);
    b.ext(EXT_ADDI, 0, 0, 3);
    b.load_k(2, four);
    b.abc(Op::MulF64, 0, 0, 2);
    b.abc(Op::Move, 2, 1, 0);
    b.ext(EXT_JNIL, 2, 0, 0);
    b.aux(12);
    b.ext(EXT_ADDI, 0, 0, 2);
    b.abc(Op::Return, 0, 4, 0);
    let p = build(b);
    let f = func(p.clone());
    let mut toy = Toy::default();
    let check = |toy: &mut Toy| {
        assert_eq!(ok(toy, &f, &[num(2.0)]), [num(26.0), num(3.0), num(3.0)]);
    };
    check(&mut toy);
    let stops = record_stops(&mut toy);
    let pcs = [1, 3, 5, 6, 7, 9, 11, 12];
    for pc in pcs {
        assert!(debug::set_breakpoint(&p, pc));
    }
    check(&mut toy);
    assert_eq!(*stops.borrow(), pcs);
}

#[test]
fn extension_ops_run_and_jump() {
    // f(x): if x == nil then return -1 end; return x + 5 (EXT_ADDI); the aux word of EXT_JNIL is
    // the absolute pc of the nil branch.
    let mut b = Builder::<Toy>::new("ext", 1, false);
    b.ext(EXT_JNIL, 0, 0, 0);
    b.aux(4);
    b.ext(EXT_ADDI, 1, 0, 5);
    b.abc(Op::Return, 1, 2, 0);
    assert_eq!(b.pc(), 4);
    b.load_int(1, -1).unwrap();
    b.abc(Op::Return, 1, 2, 0);
    let f = func(build(b));
    let mut toy = Toy::default();
    assert_eq!(first(&mut toy, &f, &[num(1.0)]), num(6.0));
    assert_eq!(first(&mut toy, &f, &[Value::Nil]), num(-1.0));

    // An opcode the language does not handle.
    let mut b = Builder::<Toy>::new("bad", 0, false);
    b.ext(EXT_BASE + 9, 0, 0, 0);
    b.abc(Op::Return, 0, 1, 0);
    let f = func(build(b));
    assert!(matches!(thrown(&mut toy, &f, &[]), Value::Str(m) if m.contains("bad opcode")));
}

// ---- recursion and the depth guard ---------------------------------------------------------

/// depth(n): if n == 0 then return 0 end; return depth(n - 1) + 1
fn depth_fn(toy: &mut Toy) -> Value {
    let mut b = Builder::<Toy>::new("depth", 1, false);
    b.upvals(1);
    let one = b.konst(num(1.0));
    b.load_int(1, 0).unwrap();
    let rec = b.cmp_jump(Op::JumpIfEq, 0, 1, true);
    b.abc(Op::Return, 1, 2, 0);
    b.here(rec).unwrap();
    b.abc(Op::GetUpvalCell, 1, 0, 0);
    b.abc(Op::SubK, 2, 0, one as u8);
    b.abc(Op::Call, 1, 2, 2);
    b.abc(Op::AddK, 1, 1, one as u8);
    b.abc(Op::Return, 1, 2, 0);
    recursive(toy, build(b))
}

#[test]
fn deep_recursion_and_stack_overflow() {
    let mut toy = Toy::default();
    let d = depth_fn(&mut toy);
    assert_eq!(first(&mut toy, &d, &[num(100_000.0)]), num(100_000.0));
    let fib = fib_closure(&mut toy);
    assert_eq!(first(&mut toy, &fib, &[num(20.0)]), num(6765.0));

    let mut th = Thread::<Toy>::new();
    th.set_max_depth(1000);
    assert_eq!(call(&mut toy, &mut th, d.clone(), &[num(5000.0)]), Err(s("stack overflow")));
    assert_eq!((th.depth(), th.top()), (0, 0));
    // A handler below the overflow catches it.
    let r = call(&mut toy, &mut th, protect(d), &[num(5000.0)]).unwrap();
    assert_eq!(th.rets(r), [s("stack overflow")]);
}

#[test]
fn native_recursion_is_guarded_by_the_native_stack() {
    // f(n): return apply(f, n): unbounded recursion through a native.
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let mut toy = Toy::default();
            let mut b = Builder::<Toy>::new("f", 1, false);
            b.upvals(1);
            let ap = b.konst(native(n_apply));
            b.load_k(1, ap);
            b.abc(Op::GetUpvalCell, 2, 0, 0);
            b.abc(Op::Move, 3, 0, 0);
            b.abc(Op::Call, 1, 3, 2);
            b.abc(Op::Return, 1, 2, 0);
            let f = recursive(&mut toy, build(b));
            assert_eq!(run_fn(&mut toy, f, &[num(1.0)]), Err(s("stack overflow")));
        })
        .unwrap()
        .join()
        .unwrap();
}

// ---- tiering hooks -------------------------------------------------------------------------

#[test]
fn tier_counters_drive_the_hooks() {
    if jit_eager() {
        // Eager compilation replaces the counted looks.
        return;
    }
    let mut toy = Toy::default();
    let f = unop(Op::Not);
    for _ in 0..=tier::CALL_MASK {
        first(&mut toy, &f, &[Value::Nil]);
    }
    assert_eq!(toy.hot_entries, 1);
    let sum = sum_loop();
    first(&mut toy, &sum, &[num(f64::from(tier::TICK_MASK + 2))]);
    assert!(toy.hot_backedges >= 1);
    if let Value::Func(c) = &f {
        assert_eq!(c.proto.tier.calls.get(), tier::CALL_MASK + 1);
    }
}

// ---- builder, verifier and decoder ---------------------------------------------------------

#[test]
fn verifier_rejects_unsafe_code() {
    let fails = |b: Builder<Toy>| match b.finish(()) {
        Ok(_) => panic!("verified"),
        Err(e) => e.msg,
    };
    let mut b = Builder::<Toy>::new("v", 0, false);
    b.abc(Op::LoadNil, 0, 0, 0);
    assert!(fails(b).contains("past its end"));

    let mut b = Builder::<Toy>::new("v", 0, false);
    b.ad(Op::LoadK, 0, 3);
    b.abc(Op::Return, 0, 1, 0);
    assert!(fails(b).contains("constant 3"));

    // A branch into a compare's aux word.
    let mut b = Builder::<Toy>::new("v", 0, false);
    let _ = b.cmp_jump(Op::JumpIfLt, 0, 0, false);
    b.ad(Op::Jump, 0, -2);
    b.abc(Op::Return, 0, 1, 0);
    assert!(fails(b).contains("not an instruction"));

    let mut b = Builder::<Toy>::new("v", 0, false);
    b.abc(Op::Varargs, 0, 0, 0);
    b.abc(Op::Return, 0, 1, 0);
    assert!(fails(b).contains("varargs"));

    let mut b = Builder::<Toy>::new("v", 0, false);
    b.abc(Op::GetUpval, 0, 0, 0);
    b.abc(Op::Return, 0, 1, 0);
    assert!(fails(b).contains("upvalue"));

    let mut b = Builder::<Toy>::new("v", 0, false);
    b.word(0x7f);
    b.abc(Op::Return, 0, 1, 0);
    assert!(fails(b).contains("bad instruction"));

    let mut b = Builder::<Toy>::new("v", 0, false);
    let l = b.jump(Op::Jump, 0);
    assert!(b.patch(l, 100_000).is_err());
}

#[test]
fn decoder_walks_instructions_for_a_jit() {
    let p = fib_proto();
    let ops: Vec<Op> = p.insns().filter_map(|(_, i)| i.op()).collect();
    assert_eq!(
        ops,
        [
            Op::LoadInt,
            Op::JumpIfLt,
            Op::GetUpvalCell,
            Op::SubK,
            Op::Call,
            Op::GetUpvalCell,
            Op::SubK,
            Op::Call,
            Op::Add,
            Op::Return,
            Op::Return
        ]
    );
    let (pc, br) = p.insns().find(|(_, i)| i.op() == Some(Op::JumpIfLt)).unwrap();
    let target = br.target(pc).unwrap();
    assert_eq!(p.insn(target).unwrap().op(), Some(Op::Return));
    assert!(p.is_start(target) && !p.is_start(pc + 1));
    assert_eq!(p.max_stack, 4);
    assert!(Op::Call.has(flags::CALL) && Op::JumpBack.has(flags::BACK) && Op::GetField.has(flags::IC));
    assert_eq!(Op::from_u8(Op::Yield as u8), Some(Op::Yield));
    assert!(p.disassemble().contains("JumpIfLt 0"));
}

// ---- trap instrumentation ------------------------------------------------------------------

#[test]
fn instrumented_twin_traps_and_keeps_control_flow() {
    // f(n, x): sum 1..n in a loop; if x == nil then sum = -1; return sum, i, traps.
    let mut b = Builder::<Toy>::new("traced", 2, false);
    b.load_int(4, 0).unwrap();
    b.load_int(2, 0).unwrap();
    b.load_int(3, 0).unwrap();
    assert_eq!(b.pc(), 3);
    b.ext(EXT_ADDI, 3, 3, 1);
    b.abc(Op::Add, 2, 2, 3);
    b.jump_to(Op::JumpIfLt, 3, Some(0), 3).unwrap();
    assert_eq!(b.pc(), 7);
    b.ext(EXT_JNIL, 1, 0, 0);
    b.aux(11);
    b.abc(Op::Return, 2, 4, 0);
    b.word(Op::Nop as u32);
    assert_eq!(b.pc(), 11);
    b.load_int(2, -1).unwrap();
    b.abc(Op::Return, 2, 4, 0);
    let p = build(b);
    // The trap counts into register 4.
    let trap = lumen_vm::bytecode::insn::abc(EXT_ADDI, 4, 4, 1);
    let mut seen = Vec::new();
    let twin = lumen_vm::bytecode::instrument::instrument(
        &p,
        trap,
        |pc, _| matches!(pc, 3 | 7 | 11),
        |map| seen = map.to_vec(),
    )
    .unwrap();
    assert_eq!(seen[3], 3);
    assert_eq!(seen[7], 8);
    assert_eq!(seen[11], 13);
    assert_eq!(twin.code.len(), p.code.len() + 3);
    let (plain, twin) = (func(p), func(Rc::new(twin)));
    let mut toy = Toy::default();
    let n = num(3.0);
    assert_eq!(ok(&mut toy, &plain, &[n.clone(), num(1.0)]), vec![num(6.0), num(3.0), num(0.0)]);
    assert_eq!(ok(&mut toy, &twin, &[n.clone(), num(1.0)]), vec![num(6.0), num(3.0), num(4.0)]);
    assert_eq!(ok(&mut toy, &twin, &[n, Value::Nil]), vec![num(-1.0), num(3.0), num(5.0)]);
}
