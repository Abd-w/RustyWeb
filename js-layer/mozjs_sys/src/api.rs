//! The functions of the interface, under the names that `generated/` declares them with. `build.rs`
//! finds them by those names: each `pub unsafe fn` in `api/` is one of them.

#![allow(non_snake_case)]

use std::io::Write;

mod realms;
mod runtime;
mod scripts;

pub(crate) use {realms::*, runtime::*, scripts::*};

/// Called by the functions that have no implementation yet.
#[cold]
pub(crate) fn missing(name: &str) -> ! {
    // Written directly, because the test harness keeps what `eprintln!` prints and then dies here.
    let _ = writeln!(std::io::stderr(), "RustyWeb's JavaScript engine does not have {name} yet");
    std::process::abort()
}
