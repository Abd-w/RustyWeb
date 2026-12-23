//! The functions of the interface, under the names that `generated/` declares them with. `build.rs`
//! finds them by those names: each `pub unsafe fn` in `api/` is one of them.

#![allow(non_snake_case)]


mod arrays;
#[rustfmt::skip] // One line for each kind of typed array.
mod buffers;
mod builtins;
mod clone;
mod collection;
mod conversions;
mod errors;
mod modules;
mod objects;
mod principals;
mod promises;
mod properties;
mod proxies;
mod realms;
mod runtime;
mod scripts;
mod settings;
mod stacks;
mod strings;
mod webassembly;

pub(crate) use {
    arrays::*, buffers::*, builtins::*, clone::*, collection::*, conversions::*, errors::*, modules::*, objects::*, principals::*, promises::*, properties::*, proxies::*, realms::*, runtime::*, scripts::*, settings::*, stacks::*, strings::*, webassembly::*,
};

/// Called by the functions that have no implementation yet.
#[cold]
pub(crate) fn missing(name: &str) -> ! {
    panic!("RustyWeb's JavaScript engine does not have {name} yet")
}
