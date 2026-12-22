//! The shared dispatch loop on a toy language: recursive calls, a numeric loop and closure
//! calls. Compare with the same programs in JS (`docs/lumen-vm.md`, `bytecode`).
//!
//! Run with `cargo bench -p lumen-vm --bench bytecode` (or `--profile fast`).

#[path = "../../lumen-js/benches/support/harness.rs"]
mod harness;
#[path = "../tests/support/toy.rs"]
mod toy;

use harness::{black_box, Bench};
use lumen_vm::bytecode::{call, Builder, Op, Thread};
use toy::{closure_loop, fib_closure, num, sum_loop, Toy};

/// Repeated calls to a tiny leaf with one argument and a fixed return.
fn increment_loop() -> toy::Value {
    let mut inc = Builder::<Toy>::new("increment", 1, false);
    let one = inc.konst(num(1.0));
    inc.abc(Op::AddK, 0, 0, one as u8);
    inc.abc(Op::Return, 0, 2, 0);
    let mut b = Builder::<Toy>::new("increment_loop", 1, false);
    let f = b.konst(toy::func(toy::build(inc)));
    b.load_int(1, 1).unwrap();
    b.load_int(2, 1).unwrap();
    b.load_int(3, 0).unwrap();
    let exit = b.jump(Op::ForNPrep, 0);
    let body = b.pc();
    b.load_k(4, f);
    b.abc(Op::Move, 5, 3, 0);
    b.abc(Op::Call, 4, 2, 2);
    b.abc(Op::Move, 3, 4, 0);
    b.jump_to(Op::ForNLoop, 0, None, body).unwrap();
    b.here(exit).unwrap();
    b.abc(Op::Return, 3, 2, 0);
    toy::func(toy::build(b))
}

fn main() {
    let mut toy = Toy::default();
    let mut th = Thread::<Toy>::new();
    let mut bench = Bench::new();
    let mut run = |toy: &mut Toy, f: &toy::Value, n: f64| {
        let r = call(toy, &mut th, f.clone(), &[num(n)]).unwrap();
        let v = th.rets(r)[0].num();
        th.pop_rets(r);
        v
    };

    let fib = fib_closure(&mut toy);
    assert_eq!(run(&mut toy, &fib, 20.0), 6765.0);
    bench.run("fib(30)", || {
        black_box(run(&mut toy, &fib, 30.0));
    });

    let sum = sum_loop();
    assert_eq!(run(&mut toy, &sum, 100.0), 5050.0);
    bench.run("numeric loop 10M", || {
        black_box(run(&mut toy, &sum, 1e7));
    });

    let cl = closure_loop();
    assert_eq!(run(&mut toy, &cl, 10.0), 10.0);
    bench.run("closure calls 1M", || {
        black_box(run(&mut toy, &cl, 1e6));
    });
    let inc = increment_loop();
    assert_eq!(run(&mut toy, &inc, 10.0), 10.0);
    bench.run("tiny leaf calls 1M", || {
        black_box(run(&mut toy, &inc, 1e6));
    });
    bench.report();
}
