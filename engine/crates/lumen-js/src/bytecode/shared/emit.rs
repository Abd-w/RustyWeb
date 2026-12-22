//! The JS emitters the shared JIT calls through `Lang`'s hooks (see `super::lang`): inline
//! object-layout fast paths ([`layout`]) and binding reads and writes through a chunk's name and
//! capture caches (this module).

pub(super) mod layout;
mod mem;

use std::sync::OnceLock;

use lumen_codegen::{BinaryOp, Block, FunctionBuilder, IntCC, MemKind, Type, Value as V};

use crate::bytecode::Chunk;
use crate::value::Value;
use layout::guard;

/// The target's pointer type and a pointer's memory access.
pub(crate) use lumen_vm::exec::native::{PTR, PTR_MEM};

/// Offset of the f64 / pointer payload in a `Value`.
pub(crate) const VALUE_PAYLOAD: i32 = lumen_vm::value::VALUE_LAYOUT.payload_offset as i32;
const _: () = assert!(
    std::mem::size_of::<Value>() == lumen_vm::value::VALUE_LAYOUT.size
        && VALUE_PAYLOAD == 8
        && lumen_vm::value::VALUE_LAYOUT.tag_offset == 0
);

/// `Value` tags (see `Value`'s layout note).
pub(crate) const TAG_STR: u8 = 6;
pub(crate) const TAG_OBJ: u8 = 8;

/// Where a name cache's scope-mode resolution lives (see `Chunk::name_ic_hit`), for the inline
/// binding reads. Offsets relative to the `RefCell<Scope>` unless noted; measured on this target.
struct ScopeOffs {
    /// `Rc::as_ptr(env)` minus the `Env`'s stored pointer word.
    rc_value: i64,
    /// The cell's borrow counter (an `isize`).
    borrow: i32,
    /// `scope.vars`' generation (a `u32`).
    gen: i32,
    /// `scope.parent`, the parent's `Rc` word (0 for none).
    parent: i32,
    /// `NameIc` fields, relative to the cache cell.
    ic_env: i32,
    ic_binding: i32,
    ic_gen: i32,
    ic_act_gen: i32,
    /// `NameChain` fields, relative to its cell.
    chain_depth: i32,
    chain_gens: i32,
    /// `Binding` fields.
    b_value: i32,
    b_init: i32,
}

fn scope_offs() -> Option<&'static ScopeOffs> {
    use crate::interpreter::{Binding, Scope, VarMap};
    use std::mem::{offset_of, size_of};
    static OFFS: OnceLock<Option<ScopeOffs>> = OnceLock::new();
    OFFS.get_or_init(|| {
        let i = |x: usize| i32::try_from(x).ok();
        // The generation's offset inside a `VarMap`: the one u32 that tracks it across
        // structural changes.
        let gen_off = {
            let mut m = VarMap::default();
            let read = |m: &VarMap, off: usize| unsafe {
                (m as *const VarMap as *const u8)
                    .add(off)
                    .cast::<u32>()
                    .read_unaligned()
            };
            let n = size_of::<VarMap>();
            let mut cands: Vec<usize> = (0..=n.checked_sub(4)?)
                .step_by(4)
                .filter(|&o| read(&m, o) == m.generation())
                .collect();
            // Re-inserting one name bumps the generation but no length.
            for _ in 0..3 {
                m.insert("x", Binding::data(Value::Undefined, true, true));
                let g = m.generation();
                cands.retain(|&o| read(&m, o) == g);
            }
            match cands[..] {
                [o] => o,
                _ => return None,
            }
        };
        let env = crate::interpreter::new_scope(None);
        let word = unsafe { *(&env as *const crate::interpreter::Env as *const usize) };
        let cell = std::rc::Rc::as_ptr(&env) as usize;
        let value = env.as_ptr() as usize - cell;
        let size = size_of::<std::cell::RefCell<Scope>>();
        let w = size_of::<isize>();
        let read = |o: usize| unsafe { ((cell + o) as *const isize).read_unaligned() };
        let outside = |o: usize| o + w <= value || o >= value + size_of::<Scope>();
        let borrow = {
            let g = env.borrow_mut();
            let c: Vec<usize> = (0..=size - w)
                .step_by(w)
                .filter(|&o| outside(o) && read(o) == -1)
                .collect();
            drop(g);
            match c[..] {
                [o] if read(o) == 0 => o,
                _ => return None,
            }
        };
        let parent = {
            let outer = crate::interpreter::new_scope(None);
            let inner = crate::interpreter::new_scope(Some(outer.clone()));
            let at = (std::rc::Rc::as_ptr(&inner) as usize) + (value + offset_of!(Scope, parent));
            let want = unsafe { *(&outer as *const crate::interpreter::Env as *const usize) };
            if unsafe { (at as *const usize).read_unaligned() } != want {
                return None;
            }
            value + offset_of!(Scope, parent)
        };
        let ic = offset_of!(crate::bytecode::NameIc, env);
        Some(ScopeOffs {
            rc_value: (cell as i64) - (word as i64),
            borrow: i(borrow)?,
            gen: i(value + offset_of!(Scope, vars) + gen_off)?,
            parent: i(parent)?,
            ic_env: i(ic)?,
            ic_binding: i(offset_of!(crate::bytecode::NameIc, binding))?,
            ic_gen: i(offset_of!(crate::bytecode::NameIc, gen))?,
            ic_act_gen: i(offset_of!(crate::bytecode::NameIc, act_gen))?,
            chain_depth: i(offset_of!(crate::bytecode::NameChain, depth))?,
            chain_gens: i(offset_of!(crate::bytecode::NameChain, gens))?,
            b_value: i(offset_of!(Binding, value))?,
            b_init: i(offset_of!(Binding, initialized))?,
        })
    })
    .as_ref()
}

/// The global-object entry name cache `c` of `chunk` resolves to (a cache in global-object
/// mode, directly under the global scope or through a static path of scopes to it), read under
/// the environment at `envp` (a `*const Env`) with the interpreter at `interp`: the entry's
/// address, guarded by everything `Chunk::name_ic_hit` checks.
pub(crate) fn glob_entry_ir(fb: &mut FunctionBuilder, chunk: &Chunk, envp: V, interp: V, c: u32, miss: Block) -> Option<V> {
    use crate::interpreter::Interp;
    use std::mem::offset_of;
    if cfg!(target_arch = "wasm32") || !cfg!(target_pointer_width = "64") {
        return None;
    }
    let so = scope_offs()?;
    let (o_global, o_global_env) = (
        i32::try_from(offset_of!(Interp, global)).ok()?,
        i32::try_from(offset_of!(Interp, global_env)).ok()?,
    );
    let cell = chunk.name_caches.get(c as usize)?;
    let static_path = cell.get().env & 4 != 0;
    let chain = chunk.name_chains.get(c as usize)?;
    let depth = chain.get().depth as usize;
    if static_path && !(1..=crate::bytecode::STATIC_CHAIN).contains(&depth) {
        return None;
    }
    let icp = fb.iconst(PTR, cell as *const _ as usize as i64);
    let ic_env = fb.load_with(PTR_MEM, icp, so.ic_env, mem::ics());
    let rc = fb.load_with(PTR_MEM, envp, 0, mem::scope());
    if static_path {
        let anchor = if chunk.activation_layout.is_some() {
            let off = fb.iconst(PTR, so.rc_value);
            let act = fb.binary(BinaryOp::Iadd, rc, off);
            let flag = fb.load_with(PTR_MEM, act, so.borrow, mem::scope());
            let z = fb.iconst(PTR, 0);
            let ok = fb.icmp(IntCC::Sge, flag, z);
            guard(fb, ok, miss);
            let g = fb.load_with(MemKind::I32, act, so.gen, mem::scope());
            let z = fb.iconst(Type::I32, 0);
            let ok = fb.icmp(IntCC::Eq, g, z);
            guard(fb, ok, miss);
            fb.load_with(PTR_MEM, act, so.parent, mem::scope())
        } else {
            rc
        };
        let off = fb.iconst(PTR, so.rc_value + 4);
        let tagged = fb.binary(BinaryOp::Iadd, anchor, off);
        let ok = fb.icmp(IntCC::Eq, ic_env, tagged);
        guard(fb, ok, miss);
        let cp = fb.iconst(PTR, chain as *const _ as usize as i64);
        let stored = fb.load_with(MemKind::I32, cp, so.chain_depth, mem::ics());
        let want = fb.iconst(Type::I32, depth as i64);
        let ok = fb.icmp(IntCC::Eq, stored, want);
        guard(fb, ok, miss);
        let off = fb.iconst(PTR, so.rc_value);
        let mut word = anchor;
        for hop in 0..depth {
            let scope = fb.binary(BinaryOp::Iadd, word, off);
            let flag = fb.load_with(PTR_MEM, scope, so.borrow, mem::scope());
            let z = fb.iconst(PTR, 0);
            let ok = fb.icmp(IntCC::Sge, flag, z);
            guard(fb, ok, miss);
            let g = fb.load_with(MemKind::I32, scope, so.gen, mem::scope());
            let cached = if hop == 0 {
                fb.load_with(MemKind::I32, icp, so.ic_gen, mem::ics())
            } else {
                fb.load_with(
                    MemKind::I32,
                    cp,
                    so.chain_gens + 4 * (hop as i32 - 1),
                    mem::ics(),
                )
            };
            let ok = fb.icmp(IntCC::Eq, g, cached);
            guard(fb, ok, miss);
            word = fb.load_with(PTR_MEM, scope, so.parent, mem::scope());
        }
        let global_env = fb.load(PTR_MEM, interp, o_global_env);
        let ok = fb.icmp(IntCC::Eq, word, global_env);
        guard(fb, ok, miss);
        let gscope = fb.binary(BinaryOp::Iadd, word, off);
        let flag = fb.load_with(PTR_MEM, gscope, so.borrow, mem::scope());
        let z = fb.iconst(PTR, 0);
        let ok = fb.icmp(IntCC::Sge, flag, z);
        guard(fb, ok, miss);
        let g = fb.load_with(MemKind::I32, gscope, so.gen, mem::scope());
        let icg = fb.load_with(MemKind::I32, icp, so.ic_act_gen, mem::ics());
        let ok = fb.icmp(IntCC::Eq, g, icg);
        guard(fb, ok, miss);
    } else {
        let off = fb.iconst(PTR, so.rc_value + 1);
        let tagged = fb.binary(BinaryOp::Iadd, rc, off);
        let ok = fb.icmp(IntCC::Eq, ic_env, tagged);
        guard(fb, ok, miss);
        let off = fb.iconst(PTR, so.rc_value);
        let scope = fb.binary(BinaryOp::Iadd, rc, off);
        let flag = fb.load_with(PTR_MEM, scope, so.borrow, mem::scope());
        let z = fb.iconst(PTR, 0);
        let ok = fb.icmp(IntCC::Sge, flag, z);
        guard(fb, ok, miss);
        let g = fb.load_with(MemKind::I32, scope, so.gen, mem::scope());
        let icg = fb.load_with(MemKind::I32, icp, so.ic_gen, mem::ics());
        let ok = fb.icmp(IntCC::Eq, g, icg);
        guard(fb, ok, miss);
    }
    // The binding word packs the shape id (high half) over the entry slot (low half).
    let slot = fb.load_with(MemKind::I64U32, icp, so.ic_binding, mem::ics());
    let shape = fb.load_with(MemKind::I32, icp, so.ic_binding + 4, mem::ics());
    let gp = fb.load(PTR_MEM, interp, o_global);
    Some(layout::gc_data_entry(fb, gp, shape, slot, miss))
}

/// The address of the value of captured binding `n` of `chunk` read under the environment at
/// `envp` (a `*const Env`): [`Chunk::cap_ic_hit`] inline, the binding its capture cache holds
/// for that environment, initialized.
pub(crate) fn cap_value_ir(fb: &mut FunctionBuilder, chunk: &Chunk, envp: V, n: u32, miss: Block) -> Option<V> {
    binding_value_ir(fb, chunk.cap_caches.get(n as usize)?, envp, false, false, miss)
}

/// [`cap_value_ir`] for free name cache `c` while it holds a scope binding: one of the
/// environment itself, or of its parent under a fresh activation ([`Chunk::name_ic_hit`]'s
/// scope modes).
pub(crate) fn name_value_ir(fb: &mut FunctionBuilder, chunk: &Chunk, envp: V, c: u32, miss: Block) -> Option<V> {
    let cell = chunk.name_caches.get(c as usize)?;
    let env = cell.get().env;
    if env == 0 || env & 5 != 0 {
        return None;
    }
    binding_value_ir(fb, cell, envp, env & 2 != 0, false, miss)
}

/// [`name_value_ir`] for a store ([`Chunk::store_name_ic`]'s scope modes): the scope not
/// borrowed at all, the binding mutable and no import.
pub(crate) fn name_store_ir(fb: &mut FunctionBuilder, chunk: &Chunk, envp: V, c: u32, miss: Block) -> Option<V> {
    let cell = chunk.name_caches.get(c as usize)?;
    let env = cell.get().env;
    if env == 0 || env & 5 != 0 {
        return None;
    }
    binding_value_ir(fb, cell, envp, env & 2 != 0, true, miss)
}

/// The binding cache `cell` holds for the environment at `envp` (`parent`: for its parent, the
/// environment an activation that still has its first generation), initialized: its value's
/// address. `store`: for a write through a free name (the binding's scope unborrowed, the binding
/// mutable and no import).
fn binding_value_ir(
    fb: &mut FunctionBuilder,
    cell: &std::cell::Cell<crate::bytecode::NameIc>,
    envp: V,
    parent: bool,
    store: bool,
    miss: Block,
) -> Option<V> {
    if cfg!(target_arch = "wasm32") || !cfg!(target_pointer_width = "64") {
        return None;
    }
    let so = scope_offs()?;
    let icp = fb.iconst(PTR, cell as *const _ as usize as i64);
    let ic_env = fb.load_with(PTR_MEM, icp, so.ic_env, mem::ics().stable());
    let rc = fb.load_with(PTR_MEM, envp, 0, mem::scope().stable());
    let off = fb.iconst(PTR, so.rc_value);
    let mut scope = fb.binary(BinaryOp::Iadd, rc, off);
    let unborrowed = |fb: &mut FunctionBuilder, scope: V, exclusive: bool| {
        let flag = fb.load_with(PTR_MEM, scope, so.borrow, mem::scope().stable());
        let z = fb.iconst(PTR, 0);
        let ok = fb.icmp(if exclusive { IntCC::Eq } else { IntCC::Sge }, flag, z);
        guard(fb, ok, miss);
    };
    if parent {
        unborrowed(fb, scope, false);
        let g = fb.load_with(MemKind::I32, scope, so.gen, mem::scope().stable());
        let icg = fb.load_with(MemKind::I32, icp, so.ic_act_gen, mem::ics().stable());
        let ok = fb.icmp(IntCC::Eq, g, icg);
        guard(fb, ok, miss);
        let up = fb.load_with(PTR_MEM, scope, so.parent, mem::scope().stable());
        let z = fb.iconst(PTR, 0);
        let ok = fb.icmp(IntCC::Ne, up, z);
        guard(fb, ok, miss);
        scope = fb.binary(BinaryOp::Iadd, up, off);
        let two = fb.iconst(PTR, 2);
        let tagged = fb.binary(BinaryOp::Iadd, scope, two);
        let ok = fb.icmp(IntCC::Eq, ic_env, tagged);
        guard(fb, ok, miss);
    } else {
        let ok = fb.icmp(IntCC::Eq, ic_env, scope);
        guard(fb, ok, miss);
    }
    unborrowed(fb, scope, store);
    let g = fb.load_with(MemKind::I32, scope, so.gen, mem::scope().stable());
    let icg = fb.load_with(MemKind::I32, icp, so.ic_gen, mem::ics().stable());
    let ok = fb.icmp(IntCC::Eq, g, icg);
    guard(fb, ok, miss);
    let binding = fb.load_with(PTR_MEM, icp, so.ic_binding, mem::ics().stable());
    let init = fb.load_with(MemKind::I32U8, binding, so.b_init, mem::scope().stable());
    let z = fb.iconst(Type::I32, 0);
    let ok = fb.icmp(IntCC::Ne, init, z);
    guard(fb, ok, miss);
    if store {
        use crate::interpreter::Binding;
        let mutable = fb.load_with(MemKind::I32U8, binding, std::mem::offset_of!(Binding, mutable) as i32, mem::scope().stable());
        let ok = fb.icmp(IntCC::Ne, mutable, z);
        guard(fb, ok, miss);
        let import = fb.load_with(MemKind::I32U8, binding, std::mem::offset_of!(Binding, import) as i32, mem::scope().stable());
        let ok = fb.icmp(IntCC::Eq, import, z);
        guard(fb, ok, miss);
    }
    let off = fb.iconst(PTR, so.b_value as i64);
    Some(fb.binary(BinaryOp::Iadd, binding, off))
}
