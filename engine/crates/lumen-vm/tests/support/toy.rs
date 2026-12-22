//! A toy language on the shared bytecode loop: numbers, booleans, strings, closures, natives,
//! simple tables, cells and coroutines. Shared by the bytecode tests and benchmark.

#![allow(dead_code)]

const TOY_INT: bool = false;

include!("toy_lang.rs");
