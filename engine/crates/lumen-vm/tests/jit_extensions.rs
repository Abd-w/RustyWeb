//! The native extension helper runs fast and slow members in bytecode order.

#[path = "support/itoy.rs"]
mod itoy;

use itoy::*;
use lumen_vm::bytecode::{jit::JitMode, Builder, Op};

#[test]
fn fast_slow_fast_and_precise_throw() {
    for mode in [JitMode::Off, JitMode::Eager] {
        let mut toy = Toy { jit: ToyJit(mode), ..Toy::default() };
        for throws in [false, true] {
            toy.slow_adds = 0;
            let mut b = Builder::<Toy>::new("sequence", 1, false);
            b.line(10);
            b.ext(EXT_ADDI, 0, 0, 1);
            b.ext(EXT_ADDI, 0, 0, 2);
            b.ext(EXT_ADDI, 1, 0, 3); // the fast path only handles R0
            b.ext(EXT_ADDI, 0, 0, 4);
            if throws {
                b.line(20);
                b.ext(EXT_BAD, 0, 0, 0);
            }
            b.line(30);
            b.ext(EXT_ADDI, 0, 0, 5);
            b.abc(Op::Return, 0, 3, 0);
            let p = build(b);
            let result = run_fn(&mut toy, func(p.clone()), &[num(1.0)]);
            if throws {
                assert!(result.is_err());
                assert_eq!(toy.trace, [("sequence".to_owned(), 20, true)]);
            } else {
                assert_eq!(result.unwrap(), [num(13.0), num(7.0)]);
            }
            if mode == JitMode::Eager {
                assert!(p.jit.has_code());
            }
            // One slow member, plus a possible single initial helper when
            // the entry value is unboxed and cannot join the following run.
            assert!((1..=2).contains(&toy.slow_adds), "{}", toy.slow_adds);
        }
    }
}

#[test]
fn branch_can_enter_in_the_middle_of_adjacent_extensions() {
    let mut toy = Toy { jit: ToyJit(JitMode::Eager), ..Toy::default() };
    let mut b = Builder::<Toy>::new("jump", 2, false);
    let jump = b.jump(Op::JumpIf, 1);
    b.ext(EXT_ADDI, 0, 0, 1);
    b.ext(EXT_ADDI, 0, 0, 2);
    b.here(jump).unwrap();
    b.ext(EXT_ADDI, 0, 0, 4);
    b.ext(EXT_ADDI, 0, 0, 8);
    b.abc(Op::Return, 0, 2, 0);
    let p = build(b);
    for (flag, answer) in [(true, 13.0), (false, 16.0)] {
        assert_eq!(run_fn(&mut toy, func(p.clone()), &[num(1.0), Value::Bool(flag)]).unwrap(), [num(answer)]);
        assert!(p.jit.has_code());
    }
}
