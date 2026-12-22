//! Containers every language's objects are built from:
//!
//! - [`OrderedMap`]: insertion-ordered compact hash map (entries + SwissTable-style index,
//!   tombstones, linear scan for small maps), with the hash supplied by the caller and key equality
//!   answered by a caller callback that may ask for a slow comparison (Python's `__eq__`).
//!   Python's dict and Luau's table hash part.
//! - [`Shapes`](shapes::ShapeTable) / [`Shape`]: hidden-class transition tree, generic over the
//!   key type through [`ShapeKeys`]. JS property maps.
//! - [`EntryVec`]: a 16-byte thin vector with inline / shared / owned storage modes.
//! - [`PackedVec`] and the dense element sidecar ([`DenseStorage`], [`DenseBuffers`],
//!   [`Classic`]): packed slots with holes, or a slot map plus a raw-f64 numeric mirror, generic
//!   over the slot type through [`DenseSlot`].
//!
//! See `docs/lumen-vm.md`.

pub mod dense;
pub mod entry_vec;
pub mod ordered_map;
pub mod packed_vec;
pub mod shapes;

pub use dense::{
    Classic, DENSE_BOXED, DenseBuffers, DenseStorage, MIRROR_ALL_I32, MIRROR_DEFAULT,
    MIRROR_HOLE, MIRROR_NO_HOLES, MIRROR_OK, NO_SLOT, f64_exact_i32,
};
pub use entry_vec::EntryVec;
pub use ordered_map::{Entry, KeyEq, Lookup, OrderedMap, Vacant};
pub use packed_vec::{DenseSlot, PackedVec};
pub use shapes::{Shape, ShapeKeys, ShapeTable, ShapeTableCensus};
