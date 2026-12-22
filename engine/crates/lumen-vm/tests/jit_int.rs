//! The shared JIT on a language with integers of its own (`Lang::HAS_INT`): integer registers
//! stay unboxed, overflow leaves native code for the language's slow path, and every result
//! matches the interpreter's.

mod support;

use std::rc::Rc;
use std::sync::Mutex;

use lumen_vm::bytecode::jit::JitMode;
use lumen_vm::bytecode::*;
use lumen_vm::exec::tier;
use support::itoy::*;

fn toy(mode: JitMode) -> Toy {
    Toy {
        jit: ToyJit(mode),
        ..Toy::default()
    }
}

fn int(i: i64) -> Value {
    Value::Int(i)
}

fn proto_of(f: &Value) -> Rc<Proto<Toy>> {
    match f {
        Value::Func(c) => c.proto.clone(),
        _ => panic!("not a function"),
    }
}

/// Run `f` on every argument list in the interpreter and (several times, so later runs use the
/// recompiled code) with eager compilation; the results must agree.
fn same(f: &Value, args: &[Vec<Value>]) -> Vec<Result<Vec<Value>, Value>> {
    let (mut on, mut off) = (toy(JitMode::Eager), toy(JitMode::Off));
    let mut out = Vec::new();
    for a in args {
        let want = run_fn(&mut off, f.clone(), a);
        for round in 0..tier::DEOPT_LIMIT + 2 {
            assert_eq!(run_fn(&mut on, f.clone(), a), want, "{a:?} round {round}");
        }
        out.push(want);
    }
    out
}

/// `sum(n, s0)`: `s = s0; for i = 1, n do s = s + i * 3 - 1 end; return s`.
fn int_sum() -> Value {
    let mut b = Builder::<Toy>::new("isum", 2, false);
    let (three, one) = (b.konst(int(3)), b.konst(int(1)));
    b.abc(Op::Move, 2, 1, 0);
    b.abc(Op::Move, 3, 0, 0);
    b.load_int(4, 1).unwrap();
    b.load_int(5, 1).unwrap();
    let exit = b.jump(Op::ForNPrep, 3);
    let body = b.pc();
    b.abc(Op::MulK, 6, 5, three as u8);
    b.abc(Op::Add, 2, 2, 6);
    b.abc(Op::SubK, 2, 2, one as u8);
    b.jump_to(Op::ForNLoop, 3, None, body).unwrap();
    b.here(exit).unwrap();
    b.abc(Op::Return, 2, 2, 0);
    func(build(b))
}

#[test]
fn integer_loops_stay_integers() {
    let f = int_sum();
    let r = same(&f, &[vec![int(10), int(0)], vec![int(100_000), int(-7)], vec![int(0), int(5)]]);
    assert_eq!(r[0], Ok(vec![int((1..=10).map(|i| i * 3 - 1).sum())]));
    assert_eq!(r[2], Ok(vec![int(5)]));
    let p = proto_of(&f);
    assert!(p.jit.has_code());
    assert_eq!(p.jit.compiles(), 1);
}

#[test]
fn integer_overflow_takes_the_slow_path() {
    let f = int_sum();
    // The sum overflows partway: the rest of the loop runs in floats, as in the interpreter.
    let near = i64::MAX - 100;
    let r = same(&f, &[vec![int(10), int(near)], vec![int(1_000), int(near - 5_000)], vec![int(10), int(0)]]);
    assert!(matches!(r[0].as_ref().unwrap()[0], Value::Num(_)), "{r:?}");
    assert_eq!(r[2], Ok(vec![int(155)]));
    // Floats from the start: the integer guards fail and the interpreter runs the loop.
    same(&f, &[vec![Value::Num(10.0), int(0)], vec![int(10), Value::Num(0.5)]]);
}

/// `f(t, n)`: `s = 0; for i = 1, n do s = s + t[0] end; return s`, adding with `add`.
fn read_sum(name: &str, add: Op) -> Value {
    let mut b = Builder::<Toy>::new(name, 2, false);
    b.load_int(2, 0).unwrap();
    b.load_int(3, 0).unwrap();
    b.abc(Op::Move, 4, 1, 0);
    b.load_int(5, 1).unwrap();
    b.load_int(6, 1).unwrap();
    let exit = b.jump(Op::ForNPrep, 4);
    let body = b.pc();
    b.abc(Op::GetIndex, 7, 0, 3);
    b.abc(add, 2, 2, 7);
    b.jump_to(Op::ForNLoop, 4, None, body).unwrap();
    b.here(exit).unwrap();
    b.abc(Op::Return, 2, 2, 0);
    func(build(b))
}

#[test]
fn integer_reads_respecialize_instead_of_widening() {
    static LOG: Mutex<Vec<String>> = Mutex::new(Vec::new());
    lumen_vm::bytecode::jit::set_log_sink(|line| LOG.lock().unwrap().push(line.to_owned()));
    for (name, add, guesses) in [("rsum", Op::Add, 1), ("rsum_typed", Op::AddI64, 0)] {
        let f = read_sum(name, add);
        let t = Value::table();
        if let Value::Table(tt) = &t {
            tt.borrow_mut().arr.push(int(7));
        }
        let r = same(&f, &[vec![t.clone(), int(1000)]]);
        assert_eq!(r[0], Ok(vec![int(7000)]));
        let p = proto_of(&f);
        // The read guessed a number, saw integers and recompiled as integer arithmetic. Typed
        // arithmetic leaves nothing to guess.
        assert!(p.jit.has_code());
        assert!(p.jit.compiles() <= 1 + guesses, "{name}: {} compiles", p.jit.compiles());
        let log = LOG.lock().unwrap().clone();
        let retired: Vec<_> = log.iter().filter(|l| l.contains(&format!("retire {name} ("))).collect();
        assert!(retired.len() as u32 == guesses && retired.iter().all(|l| l.ends_with("(integer operands)")), "{name}: {retired:?}");
    }
}

/// `f(x, y)`: products, negation and differences near the edges of `i64`.
fn edges() -> Value {
    let mut b = Builder::<Toy>::new("edges", 2, false);
    b.abc(Op::Mul, 2, 0, 1);
    b.abc(Op::Neg, 3, 0, 0);
    b.abc(Op::Sub, 4, 0, 1);
    b.abc(Op::Add, 5, 0, 1);
    b.abc(Op::Return, 2, 5, 0);
    func(build(b))
}

#[test]
fn integer_edges_match_the_interpreter() {
    let f = edges();
    let cases: Vec<Vec<Value>> = [
        (3, 4),
        (-5, 7),
        (1 << 31, 1 << 31),
        (1 << 40, -3),
        (i64::MAX, 1),
        (i64::MIN, -1),
        (i64::MIN, 1),
        (i64::MAX, i64::MIN),
        (0, 0),
    ]
    .iter()
    .map(|&(x, y)| vec![int(x), int(y)])
    .collect();
    let r = same(&f, &cases);
    assert_eq!(r[0], Ok(vec![int(12), int(-3), int(-1), int(7)]));
    assert_eq!(r[2].as_ref().unwrap()[0], int(1 << 62));
}

/// `cmp(x, y)`: `(x < y) + 2 * (not x) + 4 * (x == y)` through conditional jumps, as integers.
fn compares() -> Value {
    let mut b = Builder::<Toy>::new("cmp", 2, false);
    b.load_int(2, 0).unwrap();
    let lt = b.cmp_jump(Op::JumpIfLt, 0, 1, true);
    b.abc(Op::AddK, 2, 2, 0);
    b.here(lt).unwrap();
    let truthy = b.jump(Op::JumpIf, 0);
    b.load_int(3, 2).unwrap();
    b.abc(Op::Add, 2, 2, 3);
    b.here(truthy).unwrap();
    b.abc(Op::Eq, 3, 0, 1);
    let ne = b.jump(Op::JumpIfNot, 3);
    b.load_int(3, 4).unwrap();
    b.abc(Op::Add, 2, 2, 3);
    b.here(ne).unwrap();
    b.abc(Op::Return, 2, 2, 0);
    let mut p = b;
    let one = p.konst(int(1));
    assert_eq!(one, 0);
    func(build(p))
}

#[test]
fn integer_compares_and_truthiness() {
    let f = compares();
    let r = same(
        &f,
        &[
            vec![int(1), int(2)],
            vec![int(2), int(1)],
            vec![int(0), int(0)],
            vec![int(0), int(5)],
            vec![int(-3), int(-3)],
            vec![Value::Num(0.0), int(1)],
        ],
    );
    assert_eq!(r[0], Ok(vec![int(1)]));
    assert_eq!(r[1], Ok(vec![int(0)]));
    assert_eq!(r[2], Ok(vec![int(6)]));
    assert_eq!(r[3], Ok(vec![int(3)]));
    assert_eq!(r[4], Ok(vec![int(4)]));
}

/// A numeric `for` whose counter would overflow ends the loop (as in the interpreter).
#[test]
fn integer_for_loops_end_before_overflow() {
    // count(lo, hi, step): n = 0; for i = lo, hi, step do n = n + 1 end; return n, i-ish
    let mut b = Builder::<Toy>::new("count", 3, false);
    b.load_int(3, 0).unwrap();
    b.abc(Op::Move, 4, 1, 0);
    b.abc(Op::Move, 5, 2, 0);
    b.abc(Op::Move, 6, 0, 0);
    let exit = b.jump(Op::ForNPrep, 4);
    let body = b.pc();
    b.abc(Op::Add, 3, 3, 5);
    b.jump_to(Op::ForNLoop, 4, None, body).unwrap();
    b.here(exit).unwrap();
    b.abc(Op::Return, 3, 2, 0);
    let f = func(build(b));
    let r = same(
        &f,
        &[
            vec![int(1), int(10), int(1)],
            vec![int(i64::MAX - 3), int(i64::MAX), int(1)],
            vec![int(i64::MIN + 3), int(i64::MIN), int(-2)],
            vec![int(10), int(1), int(-3)],
            vec![int(5), int(1), int(1)],
        ],
    );
    assert_eq!(r[0], Ok(vec![int(10)]));
    assert_eq!(r[1], Ok(vec![int(4)]));
    assert_eq!(r[2], Ok(vec![int(-4)]));
    assert_eq!(r[3], Ok(vec![int(-12)]));
    assert_eq!(r[4], Ok(vec![int(0)]));
}

/// `fib(n)` on integers, with direct calls between compiled frames.
#[test]
fn integer_recursion() {
    let mut b = Builder::<Toy>::new("ifib", 1, false);
    b.upvals(1);
    let one = b.konst(int(1));
    let two = b.konst(int(2));
    b.load_int(1, 2).unwrap();
    let small = b.cmp_jump(Op::JumpIfLt, 0, 1, false);
    b.abc(Op::GetUpvalCell, 1, 0, 0);
    b.abc(Op::SubK, 2, 0, one as u8);
    b.abc(Op::Call, 1, 2, 2);
    b.abc(Op::GetUpvalCell, 2, 0, 0);
    b.abc(Op::SubK, 3, 0, two as u8);
    b.abc(Op::Call, 2, 2, 2);
    b.abc(Op::Add, 1, 1, 2);
    b.abc(Op::Return, 1, 2, 0);
    b.here(small).unwrap();
    b.abc(Op::Return, 0, 2, 0);
    let p = build(b);
    let mut outs = Vec::new();
    for mode in [JitMode::Eager, JitMode::Off] {
        let mut t = toy(mode);
        let cell = t.new_cell(Value::Nil);
        let f = Value::Func(Rc::new(Closure {
            proto: p.clone(),
            upvals: Box::new([cell.clone()]),
        }));
        Toy::cell_set(&cell, f.clone());
        outs.push([0, 1, 2, 10, 20].map(|n| run_fn(&mut t, f.clone(), &[int(n)])));
    }
    assert_eq!(outs[0], outs[1]);
    assert_eq!(outs[0][4], Ok(vec![int(6765)]));
    assert!(p.jit.has_code());
}
