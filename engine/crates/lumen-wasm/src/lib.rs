//! The JavaScript `WebAssembly` object, as in the WebAssembly JavaScript Interface.
//!
//! [Wasmtime](https://wasmtime.dev) compiles and runs the modules. This crate is what lies between
//! it and scripts:
//! - `machine`: one Wasmtime store per realm, how a script that WebAssembly called gets at it, and
//!   which script objects it keeps;
//! - `values`: ToJSValue and ToWebAssemblyValue;
//! - `link`: reading imports, making an instance and its exports;
//! - `api`: the classes and functions that scripts see;
//! - `host`: what a browser has to give;
//! - `strings`: the functions on strings that WebAssembly can call without a script;
//! - `exceptions`: modules with the first form of exceptions;
//! - `binary`: what Wasmtime does not tell about a module.

mod api;
mod binary;
mod exceptions;
mod host;
mod link;
mod machine;
mod strings;
mod values;

pub use api::{install, module_object, module_of};
pub use binary::{Compiled, Options};
pub use host::{Done, Host, NoHost};
