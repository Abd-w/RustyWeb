//! Code variants: one prototype specialised per context key, each an ordinary prototype with
//! its own constants, tier counters and native code.

mod support;

use std::rc::Rc;

use lumen_vm::bytecode::*;
use support::toy::*;

/// `f(x) = x + K` where constant 0 is the slot a variant overrides.
fn adder() -> Rc<Proto<Toy>> {
    let mut b = Builder::<Toy>::new("adder", 1, false);
    let k = b.konst(num(0.0));
    b.load_k(1, k);
    b.abc(Op::Add, 2, 0, 1);
    b.abc(Op::Return, 2, 2, 0);
    build(b)
}

fn call(toy: &mut Toy, p: &Rc<Proto<Toy>>, x: f64) -> Value {
    let f = Value::Func(Rc::new(Closure { proto: p.clone(), upvals: Box::new([]) }));
    run_fn(toy, f, &[num(x)]).unwrap().into_iter().next().unwrap()
}

#[test]
fn variants_override_constants_and_cache_by_key() {
    let mut toy = Toy::default();
    let base = adder();
    let a = base.variant(1, || Some((vec![(0, num(10.0))], ())));
    let b = base.variant(2, || Some((vec![(0, num(20.0))], ())));
    assert_eq!(call(&mut toy, &base, 1.0), num(1.0));
    assert_eq!(call(&mut toy, &a, 1.0), num(11.0));
    assert_eq!(call(&mut toy, &b, 1.0), num(21.0));
    assert_eq!((a.ctx_key, b.ctx_key, base.ctx_key), (1, 2, 0));

    let again = base.variant(1, || panic!("a cached variant is not rebuilt"));
    assert!(Rc::ptr_eq(&a, &again));
    assert_eq!(base.variants().len(), 2);
}

#[test]
fn variants_have_their_own_tier_state() {
    let mut toy = Toy::default();
    let base = adder();
    let a = base.variant(7, || Some((vec![(0, num(1.0))], ())));
    for _ in 0..50 {
        call(&mut toy, &a, 1.0);
    }
    assert!(a.tier.calls.get() > 0);
    assert_eq!(base.tier.calls.get(), 0);
}

#[test]
fn declined_and_excess_keys_run_the_base_code() {
    let base = adder();
    let declined = base.variant(3, || None);
    assert!(Rc::ptr_eq(&base, &declined));
    for key in 1..=Proto::<Toy>::MAX_VARIANTS as u128 {
        base.variant(100 + key, || Some((vec![], ())));
    }
    let extra = base.variant(999, || Some((vec![], ())));
    assert!(Rc::ptr_eq(&base, &extra));
    assert_eq!(base.variants().len(), Proto::<Toy>::MAX_VARIANTS);
}

#[test]
fn bad_override_falls_back_to_base() {
    let base = adder();
    let v = base.variant(5, || Some((vec![(9, num(1.0))], ())));
    assert!(Rc::ptr_eq(&base, &v));
}

#[test]
fn kind_keys_separate_argument_kinds() {
    let ints = kind_key(&[num(1.0), num(2.0)]);
    let mixed = kind_key(&[num(1.0), Value::str("x")]);
    assert_ne!(ints, mixed);
    assert_eq!(ints, kind_key(&[num(5.0), num(6.0)]));
    assert_ne!(kind_key::<Value>(&[]), 0);
}
