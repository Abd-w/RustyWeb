//! lumen-codegen: a target-neutral optimizing compiler backend.
//!
//! Pipeline: front end → [`builder`] (SSA IR, [`ir`]) → [`opt`] → lowering → register
//! allocation → machine code for x86-64, ARM64 or ARM32, or a WebAssembly module ([`wasm`]). [`interp`] runs IR directly and is the
//! reference every later stage is differentially tested against. See docs/jit.md.

pub mod aarch64;
pub mod arm32;
pub mod aot_image;
pub mod atomics;
pub mod builder;
pub mod cfg;
pub mod divmagic;
pub mod eval;
pub mod ffi;
pub mod guard;
pub mod interp;
pub mod ir;
pub mod jitmem;
pub mod legalize;
pub mod licm;
pub mod machinst;
pub mod opt;
pub mod regalloc;
pub mod target_codegen;
pub mod unroll;
pub mod unwind;
pub mod verify;
pub mod version;
pub mod wasm;
pub mod x64;

pub use builder::{FunctionBuilder, Variable};
pub use ir::*;

#[cfg(test)]
mod tests;
