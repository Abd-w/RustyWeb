//! Constant folding (`Builder::fold`): folded prototypes compute what unfolded ones do, in the
//! interpreter and as native code, and lose the work.

mod support;

use std::rc::Rc;

use lumen_vm::bytecode::jit::JitMode;
use lumen_vm::bytecode::*;
use support::toy::*;

fn toy(mode: JitMode) -> Toy {
    Toy {
        jit: ToyJit(mode),
        ..Toy::default()
    }
}

/// The core operations of `p`, placeholders apart.
fn ops(p: &Proto<Toy>) -> Vec<Op> {
    p.insns().filter_map(|(_, i)| i.op()).filter(|&op| op != Op::Nop).collect()
}

/// Build `emit`'s function of `params` parameters, which are the only registers that are not
/// temporaries, with folding; check that it does what it does without, for every argument list.
fn folded(params: u8, emit: impl Fn(&mut Builder<Toy>), args: &[Vec<Value>]) -> Rc<Proto<Toy>> {
    let make = |fold: bool| {
        let mut b = Builder::<Toy>::new("folded", params, false);
        emit(&mut b);
        if fold {
            b.fold(Fold { temps: params as usize, entries: Vec::new(), forward: false });
        }
        build(b)
    };
    let (plain, p) = (make(false), make(true));
    for mode in [JitMode::Off, JitMode::Eager] {
        let mut vm = toy(mode);
        for a in args {
            // As text, which tells -0 from 0 and takes NaN for equal.
            let want = format!("{:?}", run_fn(&mut vm, func(plain.clone()), a));
            assert_eq!(format!("{:?}", run_fn(&mut vm, func(p.clone()), a)), want, "{a:?} {mode:?}\n{}", p.disassemble());
        }
    }
    p
}

#[test]
fn arithmetic_becomes_one_constant_operand() {
    // r0 * (2 / 4)
    let p = folded(
        1,
        |b| {
            let (two, four) = (b.konst(num(2.0)), b.konst(num(4.0)));
            b.load_k(1, two);
            b.load_k(2, four);
            b.abc(Op::Div, 1, 1, 2);
            b.abc(Op::Mul, 1, 0, 1);
            b.abc(Op::Return, 1, 2, 0);
        },
        &[vec![num(10.0)], vec![num(f64::NAN)], vec![Value::str("x")]],
    );
    assert_eq!(ops(&p), [Op::MulK, Op::Return]);
}

#[test]
fn results_are_exact() {
    for (op, x, y) in [
        (Op::Mul, 0.0, -1.0),
        (Op::Div, 1.0, 0.0),
        (Op::Div, 0.0, 0.0),
        (Op::Add, 0.1, 0.2),
        (Op::Pow, 2.0, 0.5),
        (Op::Lt, f64::NAN, 1.0),
        (Op::Ne, f64::NAN, f64::NAN),
        (Op::Eq, 0.0, -0.0),
    ] {
        let p = folded(
            0,
            |b| {
                let (x, y) = (b.konst(num(x)), b.konst(num(y)));
                b.load_k(0, x);
                b.load_k(1, y);
                b.abc(op, 0, 0, 1);
                b.abc(Op::Return, 0, 2, 0);
            },
            &[vec![]],
        );
        assert_eq!(ops(&p).len(), 2, "{op:?}\n{}", p.disassemble());
    }
    let p = folded(
        0,
        |b| {
            b.load_int(0, 0).unwrap();
            b.abc(Op::Neg, 0, 0, 0);
            b.abc(Op::Not, 1, 0, 0);
            b.abc(Op::Return, 0, 3, 0);
        },
        &[vec![]],
    );
    assert!(!ops(&p).iter().any(|op| matches!(op, Op::Neg | Op::Not)));
}

#[test]
fn what_the_language_declines_still_runs() {
    let p = folded(
        0,
        |b| {
            let (x, one) = (b.konst(Value::str("x")), b.konst(num(1.0)));
            b.load_k(0, x);
            b.load_k(1, one);
            b.abc(Op::Sub, 0, 0, 1);
            b.abc(Op::Return, 0, 2, 0);
        },
        &[vec![]],
    );
    assert!(run_fn(&mut toy(JitMode::Off), func(p), &[]).is_err());
}

#[test]
fn constant_branches_drop_the_dead_side() {
    for cond in [false, true] {
        let p = folded(
            0,
            |b| {
                b.abc(Op::LoadBool, 0, cond as u8, 0);
                let other = b.jump(Op::JumpIfNot, 0);
                b.load_int(0, 1).unwrap();
                let end = b.jump(Op::Jump, 0);
                b.here(other).unwrap();
                b.load_int(0, 2).unwrap();
                b.here(end).unwrap();
                b.abc(Op::Return, 0, 2, 0);
            },
            &[vec![]],
        );
        assert_eq!(ops(&p), [Op::LoadInt, Op::Return]);
        assert_eq!(run_fn(&mut toy(JitMode::Off), func(p), &[]), Ok(vec![num(if cond { 1.0 } else { 2.0 })]));
    }
}

#[test]
fn constant_compare_and_jump() {
    for (x, negate) in [(1.0, false), (1.0, true), (3.0, false), (f64::NAN, false), (f64::NAN, true)] {
        let p = folded(
            0,
            |b| {
                let (x, two) = (b.konst(num(x)), b.konst(num(2.0)));
                b.load_k(0, x);
                b.load_k(1, two);
                let l = b.cmp_jump(Op::JumpIfLt, 0, 1, negate);
                b.load_int(0, 10).unwrap();
                b.abc(Op::Return, 0, 2, 0);
                b.here(l).unwrap();
                b.load_int(0, 20).unwrap();
                b.abc(Op::Return, 0, 2, 0);
            },
            &[vec![]],
        );
        assert!(!ops(&p).contains(&Op::JumpIfLt));
    }
}

/// A register a loop changes is no constant inside it, though a constant enters the loop.
#[test]
fn loops_forget_what_they_enter_with() {
    let p = folded(
        0,
        |b| {
            b.load_int(0, 0).unwrap();
            let head = b.pc();
            b.load_int(1, 1).unwrap();
            b.abc(Op::Add, 0, 0, 1);
            b.load_int(1, 5).unwrap();
            b.jump_to(Op::JumpIfLt, 0, Some(1), head).unwrap();
            b.abc(Op::Return, 0, 2, 0);
        },
        &[vec![]],
    );
    assert!(ops(&p).contains(&Op::AddK));
    assert_eq!(run_fn(&mut toy(JitMode::Off), func(p), &[]), Ok(vec![num(5.0)]));
}

#[test]
fn handlers_keep_what_they_read() {
    let p = folded(
        0,
        |b| {
            let (two, f) = (b.konst(num(2.0)), b.konst(Value::Native(n_error)));
            b.load_k(0, two);
            let h = b.jump(Op::PushHandler, 1);
            b.abc(Op::Add, 2, 0, 0);
            b.load_k(3, f);
            b.abc(Op::Move, 4, 2, 0);
            b.abc(Op::Call, 3, 2, 1);
            b.abc(Op::PopHandler, 0, 0, 0);
            b.abc(Op::Return, 2, 2, 0);
            b.here(h).unwrap();
            b.abc(Op::Return, 0, 3, 0);
        },
        &[vec![]],
    );
    assert!(!ops(&p).contains(&Op::Add));
    assert_eq!(run_fn(&mut toy(JitMode::Off), func(p), &[]), Ok(vec![num(2.0), num(4.0)]));
}

#[test]
fn live_lines_keep_an_instruction() {
    let p = folded(
        0,
        |b| {
            b.line(1);
            b.abc(Op::LoadBool, 0, 0, 0);
            b.line(2);
            let l = b.jump(Op::JumpIfNot, 0);
            b.line(3);
            b.load_int(0, 1).unwrap();
            b.abc(Op::Return, 0, 2, 0);
            b.here(l).unwrap();
            b.line(4);
            b.load_int(0, 2).unwrap();
            b.abc(Op::Return, 0, 2, 0);
        },
        &[vec![]],
    );
    let lines: Vec<u32> = p.lines.iter().map(|l| l.1).collect();
    assert_eq!(lines, [1, 2, 4]);
}

/// An error after folded code still has its line.
#[test]
fn errors_keep_their_line() {
    let p = folded(
        1,
        |b| {
            b.line(1);
            b.load_int(1, 2).unwrap();
            b.load_int(2, 3).unwrap();
            b.abc(Op::Add, 1, 1, 2);
            b.line(2);
            b.abc(Op::Add, 1, 0, 1);
            b.line(3);
            b.abc(Op::Return, 1, 2, 0);
        },
        &[vec![num(1.0)], vec![Value::Nil]],
    );
    let mut vm = toy(JitMode::Off);
    assert!(run_fn(&mut vm, func(p), &[Value::Nil]).is_err());
    assert_eq!(vm.trace, [("folded".to_string(), 2, true)]);
}

#[test]
fn extension_operations_fold_and_their_targets_move() {
    let p = folded(
        1,
        |b| {
            b.load_int(1, 1).unwrap();
            b.ext(EXT_ADDI, 1, 1, 3);
            b.ext(EXT_JNIL, 0, 0, 0);
            let aux = b.pc();
            b.aux(aux as u32 + 3);
            b.abc(Op::Add, 1, 1, 0);
            b.abc(Op::Return, 1, 2, 0);
            b.abc(Op::Return, 1, 2, 0);
        },
        &[vec![num(5.0)], vec![Value::Nil]],
    );
    assert!(!p.insns().any(|(_, i)| i.opcode() == EXT_ADDI));
    assert_eq!(run_fn(&mut toy(JitMode::Off), func(p), &[num(5.0)]), Ok(vec![num(9.0)]));
}

/// Registers below `Fold::temps` are the program's own: a debugger may change them.
#[test]
fn variables_are_left_alone() {
    let mut b = Builder::<Toy>::new("variables", 0, false);
    b.load_int(0, 1).unwrap();
    b.load_int(1, 2).unwrap();
    b.abc(Op::Add, 2, 0, 1);
    b.abc(Op::Return, 2, 2, 0);
    b.fold(Fold { temps: 2, entries: Vec::new(), forward: false });
    assert_eq!(ops(&build(b)), [Op::LoadInt, Op::LoadInt, Op::Add, Op::Return]);
}

/// Code control can enter on its own stays, and is found again.
#[test]
fn entries_stay() {
    let mut b = Builder::<Toy>::new("entries", 0, false);
    b.abc(Op::LoadBool, 0, 1, 0);
    let l = b.jump(Op::JumpIf, 0);
    b.load_int(0, 1).unwrap();
    b.abc(Op::Return, 0, 2, 0);
    b.here(l).unwrap();
    b.load_int(0, 2).unwrap();
    b.abc(Op::Return, 0, 2, 0);
    let entry = b.pc();
    b.load_int(0, 3).unwrap();
    b.abc(Op::Return, 0, 2, 0);
    b.fold(Fold { temps: 0, entries: vec![entry], forward: false });
    assert_eq!(ops(&build(b)), [Op::LoadInt, Op::Return, Op::LoadInt, Op::Return]);
}

/// Integers fold with the language's integer operations; an overflow is left to the slow path.
#[test]
fn integers() {
    use support::itoy as int;
    for (x, y, folds) in [(20, 22, true), (i64::MAX, 1, false)] {
        let mut b = Builder::<int::Toy>::new("integers", 0, false);
        let (x, y) = (b.konst(int::Value::Int(x)), b.konst(int::Value::Int(y)));
        b.load_k(0, x);
        b.load_k(1, y);
        b.abc(Op::Add, 0, 0, 1);
        b.abc(Op::Return, 0, 2, 0);
        b.fold(Fold { temps: 0, entries: Vec::new(), forward: false });
        let p = int::build(b);
        let adds = p.insns().any(|(_, i)| matches!(i.op(), Some(Op::Add | Op::AddK)));
        assert_eq!(adds, !folds);
        let r = int::run_fn(&mut int::Toy::default(), int::func(p), &[]);
        assert_eq!(r, Ok(vec![if folds { int::Value::Int(42) } else { int::Value::Num(i64::MAX as f64 + 1.0) }]));
    }
}
