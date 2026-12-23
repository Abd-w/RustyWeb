//! Execution machinery every language's dispatch loop builds on: pooled frame buffers, the
//! `try` handler stack and its unwind, frame-based coroutines, the JIT tier state machine with
//! its exit-word and frame contract, inline-cache pages, and the call-depth guard. Bytecode,
//! the dispatch loop and the meaning of cached IC states stay with each language. See
//! `docs/lumen-vm.md` (`exec`).

mod coro;
mod frame;
mod guard;
pub(crate) mod ic;
pub mod mem_class;
pub mod native;
pub mod tier;
mod virtual_cache;

pub use coro::{Body, Coroutine, Delivery, Resumable, Resume, State, Suspend};
pub use frame::{unwind, FrameOps, FramePool, Handler, HandlerStack, Pool, SingleFrame};
pub use guard::{depth_ceiling, over_depth};
pub use ic::{IcPages, IcSlot};
pub use virtual_cache::VirtualCache;
pub use tier::{
    exit, exit_kind, exit_pc, JitFrame, EXIT_ENTRY_FAIL, EXIT_RESUME, EXIT_RETURN, EXIT_THROW,
    SAFEPOINT_BUDGET, STATUS_OK, STATUS_THROW,
};
