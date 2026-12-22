//! The engine string: [`lumen_vm::string::Utf8Str`], a thin refcounted UTF-8 buffer with spare
//! capacity, lazy concatenations and views (see `lumen_vm::string`). Lone surrogates are
//! smuggled (see [`crate::jstr`]).

pub use lumen_vm::string::{Utf8Str as LStr, CONS_MIN, VIEW_MIN};
#[cfg_attr(not(feature = "embed"), allow(unused_imports))]
pub use lumen_vm::string::{compact_views, view_stats};
pub(crate) use lumen_vm::string::{
    enter_view_registry, plain_utf8, view_registry_handle, ViewRegistry, ASCII_HINT, VIEW,
};
#[cfg(feature = "embed")]
pub(crate) use lumen_vm::string::{scan_due, views_can_compact};

/// Header offsets for the JIT's inline string reads (see `bytecode::shared::emit::layout`).
pub(crate) const LSTR_LEN_OFFSET: usize = lumen_vm::string::LEN_OFFSET;
pub(crate) const LSTR_CAP_OFFSET: usize = lumen_vm::string::CAP_OFFSET;
pub(crate) const LSTR_STRONG_OFFSET: usize = lumen_vm::string::STRONG_OFFSET;
pub(crate) const LSTR_DATA_OFFSET: usize = lumen_vm::string::DATA_OFFSET;
pub(crate) const VIEW_ROOT_OFFSET: usize = lumen_vm::string::VIEW_ROOT_OFFSET;
pub(crate) const VIEW_OFF_OFFSET: usize = lumen_vm::string::VIEW_OFF_OFFSET;

// The JIT's string layout, unchanged by the move into lumen-vm.
const _: () = {
    assert!(LSTR_STRONG_OFFSET == 0);
    assert!(LSTR_LEN_OFFSET == 4);
    assert!(LSTR_CAP_OFFSET == 8);
    assert!(LSTR_DATA_OFFSET == 16);
    assert!(VIEW_ROOT_OFFSET == 16);
    assert!(VIEW_OFF_OFFSET == 16 + std::mem::size_of::<usize>());
    assert!(ASCII_HINT == 1 << 31 && VIEW == 1 << 30);
    assert!(CONS_MIN == 256 && VIEW_MIN == 32);
    assert!(std::mem::size_of::<LStr>() == std::mem::size_of::<usize>());
};
