//! Interpreter frame window and return placement.
mod support;

use std::rc::Rc;

use lumen_vm::bytecode::*;
use support::toy::*;

#[test]
fn compacted_windows_preserve_arguments_results_and_debug_locations() {
    let mut callee = Builder::<Toy>::new("pair", 2, false);
    callee.abc(Op::Add, 0, 0, 1);
    callee.abc(Op::Return, 0, 3, 0);

    let mut b = Builder::<Toy>::new("wrapper", 1, false);
    b.reserve(3);
    b.ext(EXT_ADDI, 3, 0, 20);
    let branch = b.cmp_jump(Op::JumpIfEq, 0, 3, true);
    b.load_int(3, -1).unwrap();
    b.here(branch).unwrap();
    for _ in 0..15 {
        b.konst(Value::Nil);
    }
    let k = b.konst(func(build(callee)));
    b.load_k(12, k);
    b.abc(Op::Move, 13, 3, 0);
    b.load_int(14, 17).unwrap();
    b.line(9);
    let call = b.abc(Op::Call, 12, 3, 3);
    b.abc(Op::Add, 2, 12, 13);
    b.abc(Op::Return, 2, 2, 0);
    b.local("saved", 4, 0, b.pc(), false);
    let ext_regs = |i: &Insn| i.a().max(i.b()) + 1;
    assert_eq!(b.compact_window(12, ext_regs), 7);
    let p = b.finish_with_ext_regs((), ext_regs).unwrap();
    assert_eq!(p.max_stack, 8);
    assert_eq!(p.line_pc(9), Some(call));
    assert_eq!(p.locals_at(call).next().unwrap().reg, 4);
    let i = p.insn(call).unwrap();
    assert_eq!((i.a(), i.b(), i.c()), (5, 3, 3));
    assert_eq!(run_fn(&mut Toy::default(), func(Rc::new(p)), &[num(1.)]).unwrap(), [num(55.)]);
}

#[test]
fn ambiguous_windows_leave_the_entire_code_unchanged() {
    for case in 0..9 {
        let mut b = Builder::<Toy>::new("fixed", 1, false);
        b.load_int(12, 49).unwrap();
        match case {
            0 => { b.abc(Op::Call, 12, 0, 2); }
            1 => { b.abc(Op::Call, 12, 2, 0); }
            2 => { b.abc(Op::Call, 10, 4, 2); }
            3 => { b.abc(Op::LoadNil, 10, 3, 0); }
            4 => { b.ext(EXT_ADDI, 2, 12, 1); }
            5 => { b.reserve(13); }
            6 => { b.local("visible", 12, 0, 1, false); }
            7 => {
                let skip = b.cmp_jump(Op::JumpIfEq, 0, 12, false);
                b.here(skip).unwrap();
            }
            _ => { b.abc(Op::MoveFrom, 12, 0, 0); b.aux(300); }
        }
        b.abc(Op::Return, 12, 2, 0);
        let before: Vec<_> = (0..b.pc()).map(|pc| b.word_at(pc)).collect();
        assert_eq!(b.compact_window(12, |i| i.a().max(i.b()) + 1), 0);
        assert!(before.iter().enumerate().all(|(pc, w)| *w == b.word_at(pc)));
    }
}

#[test]
fn extension_bounds_cover_reads_writes_and_reservations() {
    fn program(reserve: u8) -> Builder<Toy> {
        let mut b = Builder::<Toy>::new("extension", 1, false);
        b.reserve(reserve);
        b.ext(EXT_ADDI, 18, 0, 3);
        b.ext(EXT_ADDI, 0, 18, 2);
        b.abc(Op::Return, 0, 2, 0);
        b
    }
    let bound = |i: &Insn| i.a().max(i.b()) + 1;
    let p = program(8).finish_with_ext_regs((), bound).unwrap();
    assert_eq!(p.max_stack, 19);
    assert_eq!(run_fn(&mut Toy::default(), func(Rc::new(p)), &[num(1.)]).unwrap(), [num(6.)]);
    assert_eq!(program(25).finish_with_ext_regs((), bound).unwrap().max_stack, 25);
    assert!(program(0).finish_with_ext_regs((), |_| usize::MAX).is_err());
}

#[test]
fn nested_returns_release_every_owned_slot_once() {
    fn invoke(toy: &mut Toy, th: &mut Thread<Toy>, call: NativeCall) -> Result<NativeRet, Value> {
        let f = th.arg(&call, 0).unwrap().clone();
        let arg = th.arg(&call, 1).unwrap().clone();
        let result = call1(toy, th, f, &[arg])?;
        th.push(result);
        Ok(NativeRet::Return(1))
    }

    let mut th = Thread::new();
    let mut toy = Toy::default();
    let value = Rc::new("held".to_owned());
    for results in [3, 0, 1] {
        let mut b = Builder::<Toy>::new("callee", 1, false);
        b.reserve(41);
        for r in [1, 2, 3, 4, 7, 9, 38, 40] {
            b.abc(Op::Move, r, 0, 0);
        }
        b.abc(Op::Return, 0, results + 1, 0);
        let args = [func(build(b)), Value::Str(value.clone())];
        let result = call1(&mut toy, &mut th, Value::Native(invoke), &args).unwrap();
        drop(args);
        if results == 0 {
            assert!(matches!(result, Value::Nil));
        } else {
            assert!(matches!(&result, Value::Str(s) if Rc::ptr_eq(s, &value)));
            assert_eq!(Rc::strong_count(&value), 2);
        }
        drop(result);
        assert_eq!(Rc::strong_count(&value), 1);
        assert_eq!(th.top(), 0);
        assert!((0..42).all(|i| matches!(th.slot(i), Value::Nil)));
    }
}
