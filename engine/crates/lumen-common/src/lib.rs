//! Shared, engine-independent building blocks (big integers, Unicode tables, hashing, byte codecs,
//! calendar and time-zone data) used by the JavaScript engine. The `hash` and `deflate` features add
//! the RustCrypto and zlib-rs crates, and are off by default so the engine carries no others.

extern crate alloc;

pub mod aot;
pub mod bigint;
pub mod buffer;
pub mod bytes;
pub mod civil;
pub mod codec;
#[cfg(feature = "deflate")]
pub mod compress;
pub mod crc32;
pub mod cycle;
pub mod deadline;
pub mod entities;
pub mod import_maps;
#[cfg(feature = "executable")]
pub mod executable;
#[cfg(not(target_arch = "wasm32"))]
pub mod fastalloc;
#[cfg(feature = "mem-stats")]
pub mod memsites;
pub mod fasthash;
pub mod float;
pub mod float16;
#[cfg(feature = "hash")]
pub mod hash;
pub mod http_body;
pub mod json;
pub mod limits;
pub mod local_tz;
pub mod memcat;
pub mod mime;
pub mod native;
pub mod regex;
pub mod rounding;
pub mod scan;
pub mod search;
pub mod smuggle;
pub mod stack;
pub mod static_str;
pub mod target;
pub mod tz;
#[rustfmt::skip]
pub mod tzdata;
pub mod unicode_norm;
pub mod unicode_norm_impl;
pub mod unicode_props;
pub mod url;
pub mod utf;
pub mod wait;

