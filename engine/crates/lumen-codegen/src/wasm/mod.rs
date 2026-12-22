//! The WebAssembly backend: IR functions → one wasm module, for hosts where lumen itself runs as
//! wasm32 and native code cannot be generated. The embedder instantiates the module against
//! lumen's own linear memory and function table, adds the exported functions to that table, and
//! calls them through function pointers (on wasm32 a function pointer is a table index).
//!
//! Module shape:
//! - imports `env.memory` (memory32, min 0 pages) and `env.table` (funcref, min 0);
//! - defines one function per IR function, exported as `"f0"`, `"f1"`, …;
//! - `Call` to an external function with id `id` becomes `call_indirect` through table slot
//!   `resolve(id)` by default. A JIT host can bind stable targets as direct function
//!   imports. `CallIndirect`'s callee value is always a runtime table index.
//!
//! No legalization runs: wasm implements every IR operation directly (the unchecked float → int
//! conversions trap out of range, which the IR leaves undefined). Structured control flow is
//! rebuilt from the CFG in [`func`]; the binary format is written by hand in [`encode`].

mod encode;
mod func;
mod reduce;
#[cfg(test)]
mod tests;

use crate::ir::{Function, Signature};
use encode::*;

#[derive(Clone, Copy, Debug, Default)]
pub struct Config {
    /// Accept I32 address operands (Load/Store addresses and `CallIndirect` callees). I64
    /// addresses are always accepted and wrapped to 32 bits: memory is memory32 either way.
    pub ptr32: bool,
}

/// The module's function types, deduplicated.
#[derive(Default)]
pub(crate) struct Types {
    signatures: Vec<Signature>,
    // Table slot and module signature index, in function import order.
    imports: Vec<(u32, u32)>,
    link: bool,
}

impl Types {
    fn index(&mut self, sig: &Signature) -> u32 {
        let i = self
            .signatures
            .iter()
            .position(|s| s == sig)
            .unwrap_or_else(|| {
                self.signatures.push(sig.clone());
                self.signatures.len() - 1
            });
        i as u32
    }

    fn import(&mut self, slot: u32, ty: u32) -> u32 {
        if let Some(i) = self.imports.iter().position(|&entry| entry == (slot, ty)) {
            return i as u32;
        }
        let i = self.imports.len();
        self.imports.push((slot, ty));
        i as u32
    }
}

/// Compile `funcs` (each of which must verify) into one module. `resolve(id)` gives the table
/// index of external function `id`.
pub fn compile_module(
    funcs: &[Function],
    cfg: &Config,
    resolve: impl Fn(u32) -> Option<u32>,
) -> Result<Vec<u8>, String> {
    Ok(compile(funcs.iter().cloned(), cfg, resolve, false)?.0)
}

/// Consume an IR function for the JIT without cloning its graph. With
/// `link_helpers`, each resolved external target must be stable for the
/// module lifetime. The host supplies the returned slots as functions under
/// `env[slot]`. Dynamic calls still consult the shared table on every use.
pub fn compile_jit(
    func: Function,
    cfg: &Config,
    resolve: impl Fn(u32) -> Option<u32>,
    link_helpers: bool,
) -> Result<(Vec<u8>, Vec<u32>), String> {
    compile(std::iter::once(func), cfg, resolve, link_helpers)
}

fn compile(
    funcs: impl ExactSizeIterator<Item = Function>,
    cfg: &Config,
    resolve: impl Fn(u32) -> Option<u32>,
    link: bool,
) -> Result<(Vec<u8>, Vec<u32>), String> {
    let mut types = Types {
        link,
        ..Types::default()
    };
    let mut func_types = Vec::with_capacity(funcs.len());
    let mut bodies = Vec::with_capacity(funcs.len());
    for mut f in funcs {
        crate::legalize::legalize(
            &mut f,
            crate::legalize::Legal {
                from_u64: true,
                to_uint: true,
                to_int_sat: true,
                srem_min_neg1: true,
                fcopysign: true,
                checked_i32: false,
                checked_i64: false,
                js_to_i32: false,
            },
        );
        f.resolve_aliases();
        crate::opt::remove_unreachable(&mut f);
        func_types.push(types.index(&f.sig));
        bodies.push(func::compile(&f, cfg, &mut types, &resolve)?);
    }

    let mut out = b"\0asm\x01\0\0\0".to_vec();
    let mut s = Vec::new();
    vec(&mut s, &types.signatures, |o, sig| {
        o.push(0x60);
        vec(o, &sig.params, |o, &t| o.push(valtype(t)));
        vec(o, &sig.results, |o, &t| o.push(valtype(t)));
    });
    section(&mut out, 1, &s);

    s.clear();
    uleb(&mut s, 2 + types.imports.len() as u64);
    name(&mut s, "env");
    name(&mut s, "memory");
    s.extend_from_slice(&[0x02, 0x00, 0x00]); // memory, limits {min 0}
    name(&mut s, "env");
    name(&mut s, "table");
    s.extend_from_slice(&[0x01, 0x70, 0x00, 0x00]); // table funcref, limits {min 0}
    for &(slot, ty) in &types.imports {
        name(&mut s, "env");
        name(&mut s, &slot.to_string());
        s.push(0x00); // function
        uleb(&mut s, ty as u64);
    }
    section(&mut out, 2, &s);

    s.clear();
    vec(&mut s, &func_types, |o, &t| uleb(o, t as u64));
    section(&mut out, 3, &s);

    s.clear();
    uleb(&mut s, bodies.len() as u64);
    for i in 0..bodies.len() {
        name(&mut s, &format!("f{i}"));
        s.push(0x00);
        uleb(&mut s, (types.imports.len() + i) as u64);
    }
    section(&mut out, 7, &s);

    s.clear();
    vec(&mut s, &bodies, |o, b| {
        uleb(o, b.len() as u64);
        o.extend_from_slice(b);
    });
    section(&mut out, 10, &s);
    Ok((
        out,
        types.imports.into_iter().map(|(slot, _)| slot).collect(),
    ))
}
