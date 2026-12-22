//! Static leaf substitution on the shared bytecode builder.
mod support;
use lumen_vm::bytecode::*;
use support::toy::*;

#[test]
fn arguments_can_repeat_and_the_result_can_replace_an_input() {
    // f(x,y) = (x + 2) * y
    let mut f = Builder::<Toy>::new("f", 2, false);
    let k = f.konst(num(2.0));
    f.load_k(2, k);
    f.abc(Op::Add, 2, 0, 2);
    f.abc(Op::Mul, 2, 2, 1);
    f.abc(Op::Return, 2, 2, 0);

    let mut b = Builder::<Toy>::new("caller", 1, false);
    b.konst(num(-100.0));
    assert!(b.inline_leaf(&f, &[0, 0], Some(0), 1..2, |_| None).is_some());
    b.abc(Op::Return, 0, 2, 0);
    let proto = build(b);
    assert_eq!(proto.insns().count(), 4);
    assert_eq!(run_fn(&mut Toy::default(), func(proto), &[num(3.0)]), Ok(vec![num(15.0)]));
}

#[test]
fn rejected_inlines_do_not_change_the_caller() {
    let mut b = Builder::<Toy>::new("caller", 1, false);
    let mut f = Builder::<Toy>::new("f", 1, false);
    let k = f.konst(num(2.0));
    f.load_k(1, k);
    f.abc(Op::Call, 1, 1, 2);
    f.abc(Op::Return, 1, 2, 0);
    assert!(b.inline_leaf(&f, &[0], Some(0), 1..8, |_| None).is_none());
    assert!(b.inline_leaf(&f, &[0], Some(0), 1..1, |_| None).is_none());
    assert!(b.inline_leaf(&f, &[0], Some(0), 0..8, |_| None).is_none());
    assert_eq!(b.pc(), 0);
    b.abc(Op::Return, 0, 2, 0);
    let p = build(b);
    assert_eq!(p.max_stack, 1);
    assert!(p.consts.is_empty());
}
