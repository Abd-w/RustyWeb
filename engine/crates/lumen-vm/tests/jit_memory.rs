//! Guarded field and constructor inlining in the shared JIT.
mod support;
use lumen_vm::bytecode::{debug, jit::JitMode, Builder, Op};
use support::toy::*;

fn vm() -> Toy {
    Toy { jit: ToyJit(JitMode::Eager), ..Toy::default() }
}

fn object() -> Value {
    let v = Value::table();
    let Value::Table(t) = &v else { unreachable!() };
    for (i, f) in t.borrow().fields.iter().enumerate() {
        f.set(i as f64 + 1.0);
    }
    v
}

fn fields(v: &Value) -> [f64; 3] {
    let Value::Table(t) = v else { unreachable!() };
    let t = t.borrow();
    std::array::from_fn(|i| t.fields[i].get())
}

#[test]
fn guarded_copy_then_store_and_read() {
    // Shift two overlapping words, then set the first field. A late guard
    // miss must run the original body without shifting the data twice.
    let mut init = Builder::<Toy>::new("init", 2, false);
    init.ext(EXT_FIELD_SHIFT, 0, 0, 0);
    init.ext(EXT_FIELD_STORE, 0, 1, 0);
    init.abc(Op::Return, 0, 1, 0);
    let init = build(init);
    let mut get = Builder::<Toy>::new("get", 1, false);
    get.ext(EXT_FIELD_LOAD, 1, 0, 0);
    get.abc(Op::Return, 1, 2, 0);
    let get = build(get);

    let mut b = Builder::<Toy>::new("caller", 2, false);
    let setter = b.konst(func(init.clone()));
    let getter = b.konst(func(get.clone()));
    b.load_k(2, setter);
    b.abc(Op::Move, 3, 0, 0);
    b.abc(Op::Move, 4, 1, 0);
    b.abc(Op::Call, 2, 3, 1);
    b.load_k(2, getter);
    b.abc(Op::Move, 3, 0, 0);
    b.abc(Op::Call, 2, 2, 2);
    b.abc(Op::Return, 2, 2, 0);
    let p = build(b);
    let f = func(p.clone());
    let mut vm = vm();
    let dst = object();
    assert_eq!(run_fn(&mut vm, f.clone(), &[dst.clone(), num(7.0)]), Ok(vec![num(7.0)]));
    assert_eq!(fields(&dst), [7.0, 1.0, 2.0]);
    assert!(p.jit.has_code());
    assert_eq!((init.tier.calls.get(), get.tier.calls.get()), (0, 0));

    let bad = Value::str("not numeric");
    assert_eq!(run_fn(&mut vm, f.clone(), &[dst.clone(), bad]), Err(Value::str("not a number")));
    assert_eq!(fields(&dst), [7.0, 7.0, 1.0]);
    assert!(init.jit.has_code(), "the mismatched tag ran the original call");
    assert_eq!(run_fn(&mut vm, f, &[Value::Nil, num(1.0)]), Err(Value::str("not a table")));
}

#[test]
fn wrong_callee_and_breakpoints_take_the_real_call() {
    let setter = |field| {
        let mut b = Builder::<Toy>::new("set", 2, false);
        b.ext(EXT_FIELD_STORE, 0, 1, field);
        b.abc(Op::Return, 0, 1, 0);
        build(b)
    };
    let first = setter(0);
    let second = setter(1);
    let mut b = Builder::<Toy>::new("choose", 3, false);
    let k1 = b.konst(func(first.clone()));
    let k2 = b.konst(func(second.clone()));
    b.load_k(3, k1);
    let skip = b.jump(Op::JumpIf, 2);
    b.load_k(3, k2);
    b.here(skip).unwrap();
    b.abc(Op::Move, 4, 0, 0);
    b.abc(Op::Move, 5, 1, 0);
    b.abc(Op::Call, 3, 3, 1);
    b.abc(Op::Return, 0, 1, 0);
    let f = func(build(b));
    let mut vm = vm();
    let dst = object();
    let mut set = |flag, x| {
        assert_eq!(run_fn(&mut vm, f.clone(), &[dst.clone(), num(x), Value::Bool(flag)]), Ok(vec![]));
    };
    set(false, 8.0);
    assert_eq!(fields(&dst), [1.0, 8.0, 3.0]);
    assert_eq!(second.tier.calls.get(), 0);
    set(true, 4.0);
    assert_eq!(fields(&dst), [4.0, 8.0, 3.0]);
    assert!(first.jit.has_code());
    assert!(debug::set_breakpoint(&second, 0));
    set(false, 7.0);
    assert_eq!(fields(&dst), [4.0, 7.0, 3.0]);
    assert!(second.tier.calls.get() > 0);
    assert!(!second.jit.has_code());
}

#[test]
fn interior_pointer_transfers_its_owner_before_releasing_arguments() {
    let mut getter = Builder::<Toy>::new("address", 1, false);
    getter.abc(Op::Move, 2, 0, 0);
    getter.ext(EXT_FIELD_ADDR, 3, 0, 0);
    getter.ext(EXT_OWNER_XFER, 2, 1, 0);
    getter.abc(Op::Return, 3, 2, 0);
    let getter = build(getter);
    let mut caller = Builder::<Toy>::new("caller", 1, false);
    let k = caller.konst(func(getter.clone()));
    caller.load_k(1, k);
    caller.abc(Op::Move, 2, 0, 0);
    caller.abc(Op::Call, 1, 2, 2);
    caller.abc(Op::Return, 1, 2, 0);
    let f = func(build(caller));
    let mut vm = vm();
    let dst = object();
    let Value::Table(t) = &dst else { unreachable!() };
    let weak = std::rc::Rc::downgrade(t);
    let expected = Value::Address(t.borrow().fields.as_ptr() as usize);
    assert_eq!(run_fn(&mut vm, f.clone(), &[dst]), Ok(vec![expected]));
    assert_eq!(getter.tier.calls.get(), 0);
    assert_eq!(vm.retained.len(), 1);
    assert!(weak.upgrade().is_some());
    vm.retained.clear();
    assert!(weak.upgrade().is_none());

    assert_eq!(run_fn(&mut vm, f, &[Value::Nil]), Err(Value::str("not a table")));
    assert!(vm.retained.is_empty());
}

#[test]
fn fused_adoption_respects_pending_owners_debugger_and_side_entries() {
    let mut getter = Builder::<Toy>::new("address", 1, false);
    getter.abc(Op::Move, 2, 0, 0);
    getter.ext(EXT_FIELD_ADDR, 3, 0, 0);
    getter.ext(EXT_OWNER_XFER, 2, 1, 0);
    getter.abc(Op::Return, 3, 2, 0);
    let getter = build(getter);
    let make = |branch: bool| {
        let mut b = Builder::<Toy>::new("adopt", 3, false);
        let k = b.konst(func(getter.clone()));
        let skip = branch.then(|| b.jump(Op::JumpIf, 2));
        b.load_k(3, k);
        b.abc(Op::Move, 4, 0, 0);
        b.abc(Op::Call, 3, 2, 2);
        if let Some(at) = skip {
            b.here(at).unwrap();
        }
        b.ext(EXT_OWNER_ADOPT, 1, 0, 0);
        b.abc(Op::Return, 1, 2, 0);
        func(build(b))
    };
    let f = make(false);
    let mut vm = vm();
    let dst = object();
    let old = object();
    let Value::Table(t) = &old else { unreachable!() };
    let weak = std::rc::Rc::downgrade(t);
    let res = run_fn(&mut vm, f.clone(), &[dst.clone(), old, Value::Nil]);
    assert_eq!(res, Ok(vec![dst.clone()]));
    assert!(weak.upgrade().is_none());
    assert_eq!(getter.tier.calls.get(), 0);
    assert_eq!(vm.adoption_helpers, 0);
    assert!(vm.retained.is_empty());

    vm.retained.push(object());
    assert_eq!(run_fn(&mut vm, f.clone(), std::slice::from_ref(&dst)), Err(Value::str("multiple owners")));
    assert_eq!(vm.adoption_helpers, 1);
    assert!(vm.retained.is_empty());

    let branch = make(true);
    let prior = object();
    vm.retained.push(prior.clone());
    assert_eq!(run_fn(&mut vm, branch.clone(), &[dst.clone(), Value::Nil, Value::Bool(true)]), Ok(vec![prior]));
    assert_eq!(run_fn(&mut vm, branch, std::slice::from_ref(&dst)), Ok(vec![dst.clone()]));
    assert_eq!(vm.adoption_helpers, 3);
    assert!(vm.retained.is_empty());

    assert!(debug::set_breakpoint(&getter, 0));
    assert_eq!(run_fn(&mut vm, f, std::slice::from_ref(&dst)), Ok(vec![dst]));
    assert_eq!(vm.adoption_helpers, 4);
    assert!(vm.retained.is_empty());
    assert!(getter.tier.calls.get() > 0);
}
