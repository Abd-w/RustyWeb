//! The heap budget example of `docs/embedding.md`. The budget counts what the process allocates
//! through `ClassAlloc`, so this binary installs it as the global allocator and holds one test.

#![cfg(feature = "embed")]

use lumen_js::{Completion, Engine};
use lumen_common::fastalloc::ClassAlloc;

#[global_allocator]
static ALLOC: ClassAlloc = ClassAlloc;

#[test]
fn heap_budget() {
    std::thread::Builder::new()
        .stack_size(lumen_common::stack::MAIN_THREAD_STACK_SIZE)
        .spawn(|| {
            let mut engine = Engine::new();
            engine.set_heap_limit(128 << 20);
            let script = "
                const keep = [];
                try {
                    for (;;) keep.push(new Uint8Array(1 << 20));
                } catch (e) {
                    keep.length = 0;
                    e.name + ': ' + e.message;
                }";
            match engine.eval(script, false) {
                Ok(Completion::Value(text)) => {
                    assert_eq!(text, "RangeError: JavaScript heap out of memory")
                }
                _ => panic!("expected the catch block's value"),
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
