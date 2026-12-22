//! The language-neutral VM core. Every Lumen language (JS in `lumen`, Python in `lumen-py`, Luau
//! in `lumen-luau`) builds on these pieces and keeps only its semantics: its `Value` enum, its
//! object payload, its bytecode and dispatch loop, and its builtins. See `docs/lumen-vm.md`.

pub mod bytecode;
pub mod collect;
pub mod exec;
pub mod heap;
pub mod numeric;
pub mod string;
pub mod table;
pub mod value;

#[cfg(feature = "wasm-host")]
pub mod wasm_host;
