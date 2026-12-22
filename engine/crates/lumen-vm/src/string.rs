//! Strings: one refcounted byte buffer ([`StrCore`]: in-place append, cons ropes, views of large
//! roots) and the encoding layers languages use on top of it:
//!
//! - [`Utf8Str`]: valid UTF-8 with lone surrogates smuggled (JS's `LStr`; Python's strings use
//!   the same spelling). [`index`] maps UTF-16 or code-point positions to bytes.
//! - [`ByteStr`]: arbitrary bytes (Luau).
//!
//! See `docs/lumen-vm.md`.

mod bytes;
pub mod index;
mod strcore;
mod utf8;

#[cfg(test)]
mod tests;

pub use bytes::ByteStr;
pub use strcore::{
    compact_views, enter_view_registry, scan_due, view_registry_handle, view_stats,
    views_can_compact, StrCore, ViewRegistry, ASCII_HINT, CAP_MASK, CAP_OFFSET, CONS,
    CONS_LAYER_BITS, CONS_MIN, DATA_OFFSET, LEN_OFFSET, ROOT, STRONG_OFFSET, STRONG_STICKY, VIEW,
    VIEW_MIN, VIEW_OFF_OFFSET, VIEW_ROOT_OFFSET,
};
pub use utf8::{concat, needs_join_fixup, plain_utf8, Utf8Str};

const _: () = {
    assert!(std::mem::size_of::<StrCore>() == std::mem::size_of::<usize>());
    assert!(std::mem::size_of::<Option<Utf8Str>>() == std::mem::size_of::<usize>());
    // Luau's Value finds its handles at the 8-byte payload offset on 32-bit hosts too.
    assert!(std::mem::size_of::<ByteStr>() == 8 && std::mem::align_of::<ByteStr>() == 8);
    assert!(STRONG_OFFSET == 0 && LEN_OFFSET == 4 && CAP_OFFSET == 8 && DATA_OFFSET == 16);
    assert!(VIEW_ROOT_OFFSET == 16);
    assert!(VIEW_OFF_OFFSET == 16 + std::mem::size_of::<usize>());
};
