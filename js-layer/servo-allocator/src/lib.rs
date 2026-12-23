/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

//! The interface of Servo's crate of this name, on the engine's allocator.
//!
//! Scripts make and drop small objects all the time, for which the system's allocator is slow. A program has only one
//! allocator, and Servo's crate sets it, so the engine cannot bring its own.

use std::os::raw::c_void;

use lumen_common::fastalloc::ClassAlloc;

#[global_allocator]
static ALLOCATOR: ClassAlloc = ClassAlloc;

pub struct HeapReport {
    pub path: &'static str,
    pub size: Option<usize>,
}

pub fn heap_reports() -> Vec<HeapReport> {
    Vec::new()
}

/// The size of a block of memory.
///
/// # Safety
///
/// `block` comes from the allocator: every block of [`ClassAlloc`] is one of the system's.
pub unsafe extern "C" fn usable_size(block: *const c_void) -> usize {
    libc::malloc_usable_size(block as *mut c_void)
}

/// Finds a block from a pointer into it. Only Servo's search for unmeasured memory can do that.
#[allow(non_upper_case_globals)]
pub static enclosing_size: Option<unsafe extern "C" fn(*const c_void) -> usize> = None;

pub fn is_tracking_unmeasured() -> bool {
    false
}

pub fn dump_unmeasured(_: impl std::io::Write) {}

pub fn disable_unmeasured_tracking() {}

/// For C code that asks for an allocator.
pub mod libc_compat {
    pub use libc::{free, malloc, realloc};
}
