//! The bytecode suite of `bytecode.rs` with every prototype compiled at its first entry or loop
//! backedge (the toy language turns eager compilation on in `*_jit` binaries): native code and
//! the interpreter must agree on every core op.

#[path = "bytecode.rs"]
mod bytecode;
