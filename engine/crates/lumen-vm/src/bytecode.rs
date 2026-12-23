//! The shared register bytecode and its dispatch loop.
//!
//! - [`op`]: the core op set (`Op`), instruction formats, the extension opcode range
//!   ([`EXT_BASE`]`..=255`) a language fills with its own ops.
//! - [`insn`]: word encoding and the decoder / iterator a JIT front end or disassembler walks.
//! - [`Proto`] / [`Builder`]: prototypes (code, constants, child prototypes, line table, IC
//!   slots, tier counters), assembled and verified by the builder.
//! - [`Lang`]: what the loop asks of a language (value type, number fast paths, slow paths,
//!   cells and closures, call protocol, extension ops, errors, tier hooks).
//! - [`Thread`] / [`call`] / [`run`] / [`coroutine`]: execution. One register stack per thread,
//!   frames switched inside the loop, handlers through `exec::unwind`, coroutines as parked
//!   threads behind `exec::Coroutine`.
//!
//! See `docs/lumen-vm.md` (`bytecode`).

mod chain;
pub mod insn;
pub mod debug;
pub mod image;
pub mod instrument;
pub mod jit;
mod lang;
mod math;
pub mod op;
mod park;
mod proto;
mod run;
mod stack;
mod step;
mod thread;

pub use insn::{decode, Insn, Insns};
pub use lang::{
    CallOther, Callee, ExtCtx, ExtFlow, ForPart, FrameEntry, IterStep, Lang, NativeCall, NativeRet, Site, VmError,
};
pub use math::{F32Op, F64Op, FnTable, IntArgs, IntMath, MathCall, MathFn, MathOp, MathTable};
pub use op::{flags, ArithOp, Aux, CmpOp, Format, Op, OpInfo, CAPTURE_REG, CAPTURE_UPVAL, CMP_NEGATE, EXT_BASE};
pub use proto::{kind_key, Fold, FoldUses, Moved, Inlined, LeafOp, Operand, Storage, Builder, Closure, Label, Parts, Proto, VerifyError, IC_WAYS, MAX_REGS};
pub use run::Exit;
pub use thread::{call, call1, call_closure, call_closure_with, call_resolved, resolved_args, coroutine, run, FrameInfo, Rets, Thread, DEFAULT_MAX_DEPTH};
