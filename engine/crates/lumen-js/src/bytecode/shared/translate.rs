//! JS stack bytecode (a [`Chunk`]) to the shared register bytecode.
//!
//! The JS compiler's output is translated op by op: the chunk's slots are registers
//! `0..n_slots`, `this` is register `n_slots`, and operand-stack depth `d` is register
//! `s0 + d` (`s0 = n_slots + 1`), the depth at every pc being static. The hot ops become core
//! ops whose number fast paths the loop and the JIT inline and whose slow paths are the JS
//! semantics ([`super::JsLang`]); the rest run through extension ops, most of them the JS
//! interpreter's own arm for the op ([`ext::OP`]).

use std::collections::HashMap;

use lumen_common::aot::wire::{Reader, Writer};
use lumen_vm::bytecode::{Builder, Fold, Label, Moved, Op as V, Proto, EXT_BASE};

use super::JsLang;
use crate::bytecode::{ArithKind, Chunk, CmpKind, Op, UpdKind};
use crate::value::Value;

/// The extension opcodes. Every one is two words: the instruction, then the JS pc it came from.
pub(crate) mod ext {
    use super::EXT_BASE;
    /// The JS op at the aux pc, operands `R(A..A+B)` (its pops), pushing `C` values at `R(A)`.
    pub(crate) const OP: u8 = EXT_BASE;
    /// [`OP`] for an op that may also write slots.
    pub(crate) const OP_SLOTS: u8 = EXT_BASE + 1;
    /// [`OP`] for an op that may jump or return (native code exits to the interpreter).
    pub(crate) const OP_EXIT: u8 = EXT_BASE + 2;
    /// [`OP`] for an op native code first tries in a leaf (see [`super::leafable`]).
    pub(crate) const OP_LEAF: u8 = EXT_BASE + 3;
    /// `R(A) = R(B)` with the TDZ check of slot `B`.
    pub(crate) const LOAD_LOCAL: u8 = EXT_BASE + 5;
    /// `R(A) = R(B) == R(C)` / `!=` (loose).
    pub(crate) const LOOSE_EQ: u8 = EXT_BASE + 6;
    pub(crate) const LOOSE_NE: u8 = EXT_BASE + 7;
    /// `R(A) = R(B) op R(C)` for the bitwise and shift operators, in [`super::BIT_KINDS`] order.
    pub(crate) const BIT: u8 = EXT_BASE + 8;
    pub(crate) const BIT_END: u8 = BIT + 6;
    /// The binding read of the `LoadName` / `LoadCap` op at the aux pc into `R(A)`.
    pub(crate) const LOAD_NAME: u8 = BIT_END;
    /// `LoadNameForCall` at the aux pc: `R(A)` the receiver, `R(A+1)` the callee.
    pub(crate) const LOAD_NAME_CALL: u8 = BIT_END + 1;
    /// The binding write of the `StoreNameCached` / `StoreCap` / `StoreCapInit` op at the aux pc,
    /// of `R(A)`.
    pub(crate) const STORE_NAME: u8 = BIT_END + 2;
    /// `new R(A)(R(A+1..A+1+B))`, three words (the JS pc, then the pc after the call that
    /// follows): a direct construct moves the window up one register and puts the new
    /// instance in `R(A)` for that call; any other construct runs here, its result in `R(A)`,
    /// and continues after the call.
    pub(crate) const NEW_PREP: u8 = BIT_END + 3;
    /// `ToPropKeyLocal` at the aux pc on the key `R(A)` (operands like [`OP`]).
    pub(crate) const TO_KEY: u8 = BIT_END + 4;
    /// `debugger;`: stop in an attached debugger.
    pub(crate) const DEBUGGER: u8 = BIT_END + 5;
    /// `ApplyArgs` at the aux pc over `[f, apply, t]` at `R(A..A+3)`, three words (the JS pc,
    /// then the pc that skips the calls that follow): a plain `f.apply(t, <virtual arguments>)`
    /// becomes `[t, f, args..]` (the whole argument window, undefined past the count) with the
    /// count in the register above the window, for the `Call` of that count; anything else
    /// runs here, its result in `R(A)`. `B` is the count's slot, `C` the first argument's.
    pub(crate) const APPLY_PREP: u8 = BIT_END + 6;
    /// The in-place string append of `AppendProp` at the aux pc over `[obj, old, rhs]` at
    /// `R(A..A+3)`, three words (the JS pc, then the pc after the `+` and the store that
    /// follow): when `old` is the string the property holds and `rhs` a string, the property
    /// is appended to in place and the code after is skipped; anything else falls through to
    /// that `+` and store.
    pub(crate) const APPEND_PROP: u8 = BIT_END + 7;

    /// The `B` and `C` fields of a name read through name cache `site`: where they can hold it,
    /// the cache is found without the JS op.
    pub(crate) fn name_fields(site: u32) -> (u8, u8) {
        let x = u16::try_from(site + 1).unwrap_or(0);
        (x as u8, (x >> 8) as u8)
    }

    /// The name cache in the fields `b` and `c` (see [`name_fields`]).
    #[inline(always)]
    pub(crate) fn name_site(b: usize, c: usize) -> Option<usize> {
        (b | c << 8).checked_sub(1)
    }
}

/// The bitwise operators of [`ext::BIT`]`..`, in opcode order.
pub(crate) const BIT_KINDS: [ArithKind; 6] = [
    ArithKind::BitAnd,
    ArithKind::BitOr,
    ArithKind::BitXor,
    ArithKind::Shl,
    ArithKind::Shr,
    ArithKind::UShr,
];

/// What an arithmetic op at a marked site means when its operand is not a number (see
/// [`Data::mark`]): `x++` / `x--` are `ToNumeric(x) ± 1` (BigInt included), a post-update's
/// old value is `ToNumeric(x)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mark {
    Inc,
    Dec,
    ToNumeric,
}

/// What a call needs of the function's chunk, where it is with what it needs of the prototype.
#[derive(Clone, Copy, Default)]
pub(crate) struct Entry {
    /// The function's strictness and arrow-ness, learned at its first direct entry ([`FN_KNOWN`] |
    /// [`FN_STRICT`] | [`FN_ARROW`] | [`FN_PLAIN`]; 0: not yet).
    pub(crate) flags: u8,
    /// `Chunk::uses_this`.
    pub(crate) uses_this: bool,
    /// `Chunk::n_params` and `Chunk::n_slots`.
    pub(crate) n_params: u16,
    pub(crate) n_slots: u16,
}

/// The JS side of a translated prototype.
#[repr(C)]
pub struct Data {
    /// The chunk this was translated from; it owns the prototype, so it outlives it.
    pub(crate) chunk: *const Chunk,
    /// The JS pc of the `Call` at each pc (`u32::MAX`: not a call).
    calls: Box<[u32]>,
    pub(crate) entry: std::cell::Cell<Entry>,
    /// Shared pc of each JS pc (and of the end).
    pub(crate) pc_map: Box<[u32]>,
    /// Register of operand-stack depth 0.
    pub(crate) s0: u8,
    /// `Return R(s0)`: where a JS op that completes the function continues.
    pub(crate) epilogue: u32,
    /// Arithmetic ops with JS update semantics, by the pc after them.
    marks: Box<[(u32, Mark)]>,
}

impl Data {
    /// The update semantics of the arithmetic op ending at `pc_after`, if any.
    pub(crate) fn mark(&self, pc_after: usize) -> Option<Mark> {
        let i = self.marks.binary_search_by_key(&(pc_after as u32), |&(p, _)| p).ok()?;
        Some(self.marks[i].1)
    }

    /// The JS pc of the op that the instruction at `pc` is part of.
    pub(crate) fn js_pc(&self, pc: usize) -> usize {
        self.pc_map.partition_point(|&start| start as usize <= pc).saturating_sub(1)
    }

    /// The JS pc of the call op whose `Call` is at `pc`.
    pub(crate) fn call_site(&self, pc: usize) -> Option<usize> {
        match self.calls.get(pc) {
            Some(&j) if j != u32::MAX => Some(j as usize),
            _ => None,
        }
    }

    pub(crate) fn chunk(&self) -> &Chunk {
        // SAFETY: the chunk owns this prototype (see `chunk`).
        unsafe { &*self.chunk }
    }

    /// Follow the code to where constant folding put it.
    pub(super) fn moved(&mut self, m: &Moved) {
        for p in self.pc_map.iter_mut() {
            *p = m.to(*p as usize) as u32;
        }
        self.epilogue = m.to(self.epilogue as usize) as u32;
        // The table is by the pc after the (one-word) op.
        self.marks =
            self.marks.iter().filter(|p| m.kept(p.0 as usize - 1)).map(|&(p, k)| (m.to(p as usize - 1) as u32 + 1, k)).collect();
        let mut calls = vec![u32::MAX; m.new_len()];
        for (pc, &j) in self.calls.iter().enumerate() {
            if j != u32::MAX && m.kept(pc) {
                calls[m.to(pc)] = j;
            }
        }
        self.calls = calls.into_boxed_slice();
    }

    /// The image encoding of the translation tables (the chunk is not part of it: an image is
    /// read back against the chunk it was made from).
    pub(crate) fn write(&self, w: &mut Writer) {
        w.usize(self.pc_map.len());
        for &p in self.pc_map.iter() {
            w.uv(p as u64);
        }
        w.u8(self.s0);
        w.uv(self.epilogue as u64);
        w.usize(self.marks.len());
        for &(pc, m) in self.marks.iter() {
            w.uv(pc as u64);
            w.u8(m as u8);
        }
        w.usize(self.calls.len());
        for &c in self.calls.iter() {
            w.uv(c.wrapping_add(1) as u64);
        }
    }

    /// [`Data::write`]'s tables read back for `chunk`, which must outlive the result.
    pub(crate) fn read(r: &mut Reader<'_>, chunk: *const Chunk) -> Result<Data, String> {
        let bad = || "prototype data does not match its chunk".to_string();
        // SAFETY: the caller's chunk is alive for the whole decode.
        let ops = unsafe { &*chunk }.ops.len();
        let n = r.count()?;
        if n != ops + 1 {
            return Err(bad());
        }
        let mut pc_map: Vec<u32> = Vec::with_capacity(n);
        for _ in 0..n {
            pc_map.push(r.u32()?);
        }
        let s0 = r.u8()?;
        let epilogue = r.u32()?;
        if pc_map.last() != Some(&epilogue) {
            return Err(bad());
        }
        let n = r.count()?;
        let mut marks: Vec<(u32, Mark)> = Vec::with_capacity(n);
        for _ in 0..n {
            let pc = r.u32()?;
            let mark = match r.u8()? {
                0 => Mark::Inc,
                1 => Mark::Dec,
                2 => Mark::ToNumeric,
                _ => return Err("unknown update mark".into()),
            };
            if pc > epilogue || marks.last().is_some_and(|&(last, _)| last >= pc) {
                return Err(bad());
            }
            marks.push((pc, mark));
        }
        let n = r.count()?;
        if n != epilogue as usize + 1 {
            return Err(bad());
        }
        let mut calls: Vec<u32> = Vec::with_capacity(n);
        for _ in 0..n {
            let j = r.u32()?.wrapping_sub(1);
            if j != u32::MAX && j as usize >= ops {
                return Err(bad());
            }
            calls.push(j);
        }
        Ok(Data {
            chunk,
            pc_map: pc_map.into_boxed_slice(),
            s0,
            epilogue,
            marks: marks.into_boxed_slice(),
            calls: calls.into_boxed_slice(),
            entry: Default::default(),
        })
    }
}

pub(crate) const FN_KNOWN: u8 = 1;
pub(crate) const FN_STRICT: u8 = 2;
pub(crate) const FN_ARROW: u8 = 4;
/// No environment, `arguments`, rest parameter or slot resets to set up (see
/// `shared::enter_plain`).
pub(crate) const FN_PLAIN: u8 = 8;

/// The constant indices every prototype starts with.
const K_ONE: u8 = 0;
const K_ZERO: u8 = 1;
const K_EMPTY: u16 = 2;
const K_NULL: u16 = 3;
const K_FIXED: u32 = 4;

/// Why a chunk stays on the JS interpreter.
pub(crate) type Bail = String;

struct T<'c> {
    chunk: &'c Chunk,
    b: Builder<JsLang>,
    s0: usize,
    /// See [`uninitialized`].
    uninitialized: Vec<Slots>,
    pc_map: Vec<u32>,
    /// Forward branches to JS pcs.
    fixups: Vec<(Label, usize)>,
    marks: Vec<(u32, Mark)>,
    calls: Vec<(u32, u32)>,
    /// Constant of name `n` as a field key.
    name_k: HashMap<u32, u32>,
}

fn arith_op(k: ArithKind) -> Option<V> {
    Some(match k {
        ArithKind::Add => V::Add,
        ArithKind::Sub => V::Sub,
        ArithKind::Mul => V::Mul,
        ArithKind::Div => V::Div,
        ArithKind::Mod => V::Mod,
        _ => return None,
    })
}

fn arith_k(op: V) -> V {
    match op {
        V::Add => V::AddK,
        V::Sub => V::SubK,
        V::Mul => V::MulK,
        V::Div => V::DivK,
        V::Mod => V::ModK,
        _ => unreachable!("not an arithmetic op"),
    }
}

/// The compare-and-jump of a relational or strict comparison.
fn cmp_jump(k: CmpKind) -> Option<V> {
    Some(match k {
        CmpKind::Lt => V::JumpIfLt,
        CmpKind::Le => V::JumpIfLe,
        CmpKind::Gt => V::JumpIfGt,
        CmpKind::Ge => V::JumpIfGe,
        CmpKind::StrictEq => V::JumpIfEq,
        CmpKind::StrictNotEq => V::JumpIfNe,
        CmpKind::EqEq | CmpKind::NotEq => return None,
    })
}

fn cmp_value(k: CmpKind) -> Option<V> {
    Some(match k {
        CmpKind::Lt => V::Lt,
        CmpKind::Le => V::Le,
        CmpKind::Gt => V::Gt,
        CmpKind::Ge => V::Ge,
        CmpKind::StrictEq => V::Eq,
        CmpKind::StrictNotEq => V::Ne,
        CmpKind::EqEq | CmpKind::NotEq => return None,
    })
}

fn bit_index(k: ArithKind) -> Option<u8> {
    BIT_KINDS.iter().position(|&b| b == k).map(|i| i as u8)
}

/// Ops after which control never falls through.
fn terminal(op: &Op) -> bool {
    matches!(op, Op::Jump(_) | Op::Return | Op::ReturnUndef | Op::Throw | Op::DerivedReturn | Op::IterAbortL(_))
}

/// Ops the translation leaves to the JS interpreter entirely (their functions do not translate).
fn unsupported(op: &Op) -> bool {
    matches!(
        op,
        Op::InitialYield
            | Op::Yield
            | Op::YieldDelegate(_)
            | Op::Await
            | Op::GetAsyncIter
            | Op::AsyncIterNext(..)
            | Op::AsyncIterResult(_)
            | Op::AsyncCloseCall(..)
            | Op::AsyncCloseCheck(_)
            | Op::AsyncDelegateInit
            | Op::AsyncDelegateCall(..)
            | Op::AsyncDelegateResult(..)
            | Op::AsyncDelegateCloseReject(..)
            | Op::AsyncDelegateSpecial(..)
    )
}

/// Ops run by [`ext::OP_EXIT`]: they may continue anywhere (a switch table) or complete the
/// function.
fn exits(op: &Op) -> bool {
    matches!(op, Op::SwitchLK(..) | Op::DerivedReturn | Op::Throw | Op::IterAbortL(_))
}

/// Ops run by [`ext::OP_LEAF`]: `ext::op_leaf` has a fast path for them.
fn leafable(op: &Op) -> bool {
    matches!(
        op,
        Op::InstanceOf(_)
            | Op::TypeofIs(..)
            | Op::LoadNameOrUndef(..)
            | Op::MakeClosure(..)
            | Op::MakeRegExp(..)
            | Op::TemplateObject(..)
            | Op::MakeArray(_)
            | Op::MakeObject(..)
            | Op::ArgsLen(..)
            | Op::ArgsGet(..)
            | Op::UpdateNameCached(..)
            | Op::GenBin(_)
            | Op::DestructureGuard
            | Op::ToStr
            | Op::Concat(_)
            | Op::Plus
            | Op::BitNot
            | Op::Typeof
            | Op::ToPropKey
            | Op::NewObject
            | Op::NewArrayLit
            | Op::ArrayAppend
            | Op::InitProp(_, false)
            | Op::CopyDataProps
            | Op::LoadCallee
    )
}

/// Ops run by [`ext::OP_SLOTS`]: they may write slots.
fn writes_slots(op: &Op) -> bool {
    !crate::bytecode::op_slots(op).is_empty()
        || matches!(
            op,
            Op::BlkNew(..)
                | Op::BlkDecl(..)
                | Op::BlkCopy(_)
                | Op::BlkLoad(..)
                | Op::BlkStore(..)
                | Op::BlkInit(..)
                | Op::BlkUpdate(..)
                | Op::InEnv(_)
        )
}

/// The stack depth before every op (`None`: unreachable).
fn depths(chunk: &Chunk) -> Result<(Vec<Option<u32>>, u32), Bail> {
    let ops = &chunk.ops;
    let n = ops.len();
    let mut depth: Vec<Option<u32>> = vec![None; n + 1];
    let mut work = vec![0usize];
    depth[0] = Some(0);
    let mut max = 0u32;
    let set = |depth: &mut Vec<Option<u32>>, work: &mut Vec<usize>, pc: usize, d: u32| -> Result<(), Bail> {
        if pc > n {
            return Err(format!("branch past the end at {pc}"));
        }
        match depth[pc] {
            None => {
                depth[pc] = Some(d);
                work.push(pc);
                Ok(())
            }
            Some(e) if e == d => Ok(()),
            Some(e) => Err(format!("stack depth {e} vs {d} at {pc}")),
        }
    };
    while let Some(pc) = work.pop() {
        if pc == n {
            continue;
        }
        let d = depth[pc].expect("queued");
        let op = &ops[pc];
        if unsupported(op) {
            return Err(format!("{op:?}"));
        }
        let (mut pops, mut pushes) = chunk.jit_stack_effect(pc).ok_or_else(|| format!("{op:?}"))?;
        let mut len = 1;
        if let Op::InEnv(_) = op {
            let (p2, q2) = chunk
                .jit_stack_effect(pc + 1)
                .ok_or_else(|| "InEnv at the end".to_string())?;
            pops = p2;
            pushes = q2;
            len = 2;
        }
        if (d as usize) < pops {
            return Err(format!("stack underflow at {pc}"));
        }
        let after = d - pops as u32 + pushes as u32;
        max = max.max(after).max(d);
        if let Some(t) = crate::bytecode::jump_target(op) {
            let td = match op {
                Op::PushHandler(_) => d + 1,
                Op::JumpIfFalse(_) | Op::JumpIfNotCmp(..) => after,
                _ => after,
            };
            set(&mut depth, &mut work, t, td)?;
        }
        if !terminal(op) {
            set(&mut depth, &mut work, pc + len, after)?;
        }
    }
    Ok((depth, max))
}

/// A set of slots (all below 256).
type Slots = [u64; 4];

/// Before every op, the slots that may hold `Empty` there: a `let`, `const` or `class` whose
/// declaration may not have run. Everywhere else a read needs no check. Empty when the chunk has
/// no such slot.
fn uninitialized(chunk: &Chunk) -> Vec<Slots> {
    let ops = &chunk.ops;
    let set = |s: &mut Slots, slot: u16| s[slot as usize / 64] |= 1 << (slot % 64);
    let unset = |s: &mut Slots, slot: u16| s[slot as usize / 64] &= !(1 << (slot % 64));
    if !ops.iter().any(|op| matches!(op, Op::Tdz(_))) {
        return Vec::new();
    }
    let mut before = vec![Slots::default(); ops.len() + 1];
    let mut seen = vec![false; ops.len() + 1];
    let mut work = vec![0];
    seen[0] = true;
    while let Some(pc) = work.pop() {
        let Some(op) = ops.get(pc) else { continue };
        let mut after = before[pc];
        let mut len = 1;
        let mut handler = None;
        match *op {
            Op::Tdz(s) => set(&mut after, s),
            // Stores, and reads that threw had the slot been empty.
            Op::StoreLocal(s) | Op::LoadLocal(s) | Op::UpdateLocal(s, _) => unset(&mut after, s),
            Op::ArithLL(_, d, a, b) => [d, a, b].iter().for_each(|&s| unset(&mut after, s)),
            Op::ArithLK(_, d, a, _) => [d, a].iter().for_each(|&s| unset(&mut after, s)),
            Op::InEnv(_) => len = 2,
            // The handler runs from anywhere in the protected code, which may have entered scopes.
            Op::PushHandler(t) => {
                let mut state = after;
                for op in ops.get(pc..t as usize).unwrap_or(ops) {
                    if let Op::Tdz(s) = *op {
                        set(&mut state, s);
                    }
                }
                handler = Some(state);
            }
            _ => {}
        }
        let next = (!terminal(op)).then_some((pc + len, after));
        let jump = crate::bytecode::jump_target(op).map(|t| (t, handler.unwrap_or(after)));
        for (to, state) in next.into_iter().chain(jump) {
            let mut changed = !std::mem::replace(&mut seen[to], true);
            for (have, new) in before[to].iter_mut().zip(state) {
                changed |= *have | new != *have;
                *have |= new;
            }
            if changed {
                work.push(to);
            }
        }
    }
    before
}

/// Translate `chunk`, or say why it stays on the JS interpreter.
pub(crate) fn translate(chunk: &Chunk) -> Result<Proto<JsLang>, Bail> {
    if chunk.derived {
        return Err("derived constructor".into());
    }
    let (depth, max) = depths(chunk)?;
    let ns = chunk.n_slots;
    let s0 = ns + 1;
    // Two scratch registers above the deepest stack, or the argument window of an `ApplyArgs`.
    let window = chunk
        .ops
        .iter()
        .filter_map(|op| match op {
            Op::ApplyArgs(_, tag) => Some(chunk.n_params.saturating_sub((tag & !crate::bytecode::VIRT_REST) as usize)),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    let max = max.max(2) as usize + window.max(2);
    if s0 + max > 250 {
        return Err(format!("{} registers", s0 + max));
    }
    let nparams = u8::try_from(ns + 1).map_err(|_| "too many slots".to_string())?;
    let mut b = Builder::<JsLang>::new(&chunk.debug_name, nparams, false);
    b.reserve((s0 + max) as u8);
    let k = [
        b.konst(Value::Num(1.0)),
        b.konst(Value::Num(0.0)),
        b.konst(Value::Empty),
        b.konst(Value::Null),
    ];
    debug_assert_eq!(k, [K_ONE as u32, K_ZERO as u32, K_EMPTY as u32, K_NULL as u32]);
    for v in &chunk.consts {
        b.konst(v.clone());
    }
    let mut t = T {
        chunk,
        b,
        s0,
        uninitialized: uninitialized(chunk),
        pc_map: vec![0; chunk.ops.len() + 1],
        fixups: Vec::new(),
        marks: Vec::new(),
        calls: Vec::new(),
        name_k: HashMap::new(),
    };
    let mut pc = 0;
    while pc < chunk.ops.len() {
        t.pc_map[pc] = t.b.pc() as u32;
        let Some(d) = depth[pc] else {
            pc += 1;
            continue;
        };
        let len = t.op(pc, d as usize)?;
        if len == 2 {
            t.pc_map[pc + 1] = t.pc_map[pc];
        }
        pc += len;
    }
    let end = t.b.pc() as u32;
    t.pc_map[chunk.ops.len()] = end;
    // The epilogue: `Return R(s0)`, also the end of code the verifier wants terminated.
    t.b.abc(V::Return, s0 as u8, 2, 0);
    for (l, target) in std::mem::take(&mut t.fixups) {
        let to = t.pc_map[target] as usize;
        t.b.patch(l, to).map_err(|e| e.to_string())?;
    }
    for (s, name) in chunk.slot_names.iter().enumerate().take(ns) {
        if !name.is_empty() {
            t.b.local(name, s as u8, 0, end as usize + 1, false);
        }
    }
    let mut marks = t.marks;
    marks.sort_unstable_by_key(|&(p, _)| p);
    let data = Data {
        chunk: chunk as *const Chunk,
        pc_map: t.pc_map.into_boxed_slice(),
        s0: s0 as u8,
        epilogue: end,
        marks: marks.into_boxed_slice(),
        entry: Default::default(),
        calls: {
            let mut calls = vec![u32::MAX; end as usize + 1];
            for &(p, j) in &t.calls {
                calls[p as usize] = j;
            }
            calls.into_boxed_slice()
        },
    };
    // A `SwitchLK` continues at the jumps of the chain after it, which are reached without it.
    t.b.fold(Fold { temps: s0, entries: vec![end as usize], forward: true });
    t.b.finish(data).map_err(|e| e.to_string())
}

impl T<'_> {
    fn r(&self, d: usize) -> u8 {
        (self.s0 + d) as u8
    }

    fn k(&self, js: u32) -> u32 {
        js + K_FIXED
    }

    /// `R(dst) = K(k)`.
    fn load_k(&mut self, dst: u8, k: u32) {
        self.b.load_k(dst, k);
    }

    fn name_key(&mut self, n: u32) -> u32 {
        if let Some(&k) = self.name_k.get(&n) {
            return k;
        }
        let k = self.b.konst(Value::Num(n as f64));
        self.name_k.insert(n, k);
        k
    }

    fn ext(&mut self, op: u8, a: u8, b: u8, c: u8, pc: usize) {
        self.b.ext(op, a, b, c);
        self.b.aux(pc as u32);
    }

    /// A branch to JS pc `target` (patched once every pc is placed when it is forward).
    fn jump_js(&mut self, op: V, a: u8, aux: Option<u32>, pc: usize, target: usize) -> Result<(), Bail> {
        if target <= pc {
            let to = self.pc_map[target] as usize;
            let op = if op == V::Jump { V::JumpBack } else { op };
            return self.b.jump_to(op, a, aux, to).map_err(|e| e.to_string());
        }
        let l = match aux {
            Some(x) => self.b.cmp_jump(op, a, (x & 0xff) as u8, x & lumen_vm::bytecode::CMP_NEGATE != 0),
            None => self.b.jump(op, a),
        };
        self.fixups.push((l, target));
        Ok(())
    }

    fn may_be_uninitialized(&self, s: u16, pc: usize) -> bool {
        self.uninitialized.get(pc).is_some_and(|slots| slots[s as usize / 64] & 1 << (s % 64) != 0)
    }

    /// A register holding slot `s` for a read: the slot itself, or (when it may be in its TDZ)
    /// the checked copy in `tmp`.
    fn read_slot(&mut self, s: u16, tmp: u8, pc: usize) -> u8 {
        if self.may_be_uninitialized(s, pc) {
            self.ext(ext::LOAD_LOCAL, tmp, s as u8, 0, pc);
            tmp
        } else {
            s as u8
        }
    }

    /// The generic path: the JS interpreter runs the op on the stack registers.
    fn generic(&mut self, pc: usize, d: usize) -> Result<usize, Bail> {
        let op = self.chunk.ops[pc];
        let (mut pops, mut pushes) = self.chunk.jit_stack_effect(pc).ok_or_else(|| format!("{op:?}"))?;
        let mut len = 1;
        if let Op::InEnv(_) = op {
            let e = self.chunk.jit_stack_effect(pc + 1).ok_or("InEnv")?;
            pops = e.0;
            pushes = e.1;
            len = 2;
        }
        if pushes > 255 || pops > 255 {
            return Err(format!("{op:?}: wide stack effect"));
        }
        let code = if exits(&op) {
            ext::OP_EXIT
        } else if writes_slots(&op) {
            ext::OP_SLOTS
        } else if leafable(&op) {
            ext::OP_LEAF
        } else {
            ext::OP
        };
        let a = self.r(d - pops);
        self.ext(code, a, pops as u8, pushes as u8, pc);
        Ok(len)
    }

    /// Translate the op at `pc` with stack depth `d`; returns how many JS ops it covered.
    fn op(&mut self, pc: usize, d: usize) -> Result<usize, Bail> {
        let op = self.chunk.ops[pc];
        let s0 = self.s0;
        let top = move |n: usize| (s0 + d - n) as u8;
        match op {
            Op::Const(k) => {
                let k = self.k(k);
                self.load_k(self.r(d), k);
            }
            Op::Undef => {
                self.b.abc(V::LoadNil, self.r(d), 0, 0);
            }
            Op::Dup => {
                self.b.abc(V::Move, self.r(d), top(1), 0);
            }
            Op::Dup2 => {
                self.b.abc(V::Move, self.r(d), top(2), 0);
                self.b.abc(V::Move, self.r(d + 1), top(1), 0);
            }
            Op::Nip => {
                self.b.abc(V::Move, top(2), top(1), 0);
            }
            Op::Pop => {}
            Op::Debugger => self.ext(ext::DEBUGGER, 0, 0, 0, pc),
            Op::LoadLocal(s) => {
                let dst = self.r(d);
                if self.may_be_uninitialized(s, pc) {
                    self.ext(ext::LOAD_LOCAL, dst, s as u8, 0, pc);
                } else {
                    self.b.abc(V::Move, dst, s as u8, 0);
                }
            }
            Op::StoreLocal(s) => {
                self.b.abc(V::Move, s as u8, top(1), 0);
            }
            Op::Tdz(s) => {
                self.load_k(s as u8, K_EMPTY as u32);
            }
            Op::LoadCap(_) => self.ext(ext::LOAD_NAME, self.r(d), 0, 0, pc),
            Op::LoadName(_, site) | Op::LoadNameForCall(_, site) => {
                let (b, c) = ext::name_fields(site);
                let op = if matches!(op, Op::LoadName(..)) { ext::LOAD_NAME } else { ext::LOAD_NAME_CALL };
                self.ext(op, self.r(d), b, c, pc)
            }
            Op::StoreNameCached(..) | Op::StoreCap(_) | Op::StoreCapInit(_) => {
                self.ext(ext::STORE_NAME, top(1), 0, 0, pc)
            }
            Op::LoadThis => {
                self.b.abc(V::Move, self.r(d), self.s0 as u8 - 1, 0);
            }
            Op::UpdateLocal(s16, kind) => {
                let s = s16 as u8;
                let dst = self.r(d);
                let cur = self.read_slot(s16, dst, pc);
                let (inc, mark) = match kind {
                    UpdKind::PreInc | UpdKind::PostInc | UpdKind::IncDiscard => (V::AddK, Mark::Inc),
                    UpdKind::PreDec | UpdKind::PostDec | UpdKind::DecDiscard => (V::SubK, Mark::Dec),
                };
                match kind {
                    UpdKind::PostInc | UpdKind::PostDec => {
                        self.b.abc(V::SubK, dst, cur, K_ZERO);
                        self.mark(Mark::ToNumeric);
                        self.b.abc(inc, s, dst, K_ONE);
                        self.mark(mark);
                    }
                    _ => {
                        self.b.abc(inc, s, cur, K_ONE);
                        self.mark(mark);
                        if matches!(kind, UpdKind::PreInc | UpdKind::PreDec) {
                            self.b.abc(V::Move, dst, s, 0);
                        }
                    }
                }
            }
            Op::UpdateProp(n, _, kind) => {
                let k = self.name_key(n);
                let (obj, old, new) = (top(1), self.r(d), self.r(d + 1));
                let (inc, mark) = match kind {
                    UpdKind::PreInc | UpdKind::PostInc | UpdKind::IncDiscard => (V::AddK, Mark::Inc),
                    UpdKind::PreDec | UpdKind::PostDec | UpdKind::DecDiscard => (V::SubK, Mark::Dec),
                };
                self.b.keyed(V::GetField, old, obj, k);
                let post = matches!(kind, UpdKind::PostInc | UpdKind::PostDec);
                if post {
                    self.b.abc(V::SubK, old, old, K_ZERO);
                    self.mark(Mark::ToNumeric);
                }
                self.b.abc(inc, new, old, K_ONE);
                self.mark(mark);
                self.b.keyed(V::SetField, new, obj, k);
                match kind {
                    UpdKind::PostInc | UpdKind::PostDec => {
                        self.b.abc(V::Move, obj, old, 0);
                    }
                    UpdKind::PreInc | UpdKind::PreDec => {
                        self.b.abc(V::Move, obj, new, 0);
                    }
                    UpdKind::IncDiscard | UpdKind::DecDiscard => {}
                }
            }
            Op::Add | Op::Sub | Op::Mul | Op::Div | Op::Mod => {
                let v = arith_op(ArithKind::of(&op).expect("arith")).expect("core");
                self.b.abc(v, top(2), top(2), top(1));
            }
            Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr | Op::UShr => {
                let i = bit_index(ArithKind::of(&op).expect("arith")).expect("bit");
                self.ext(ext::BIT + i, top(2), top(2), top(1), pc);
            }
            Op::ArithLL(kind, dd, a, bb) => {
                let x = self.read_slot(a, self.r(d), pc);
                let y = self.read_slot(bb, self.r(d + 1), pc);
                match (arith_op(kind), bit_index(kind)) {
                    (Some(v), _) => {
                        self.b.abc(v, dd as u8, x, y);
                    }
                    (None, Some(i)) => self.ext(ext::BIT + i, dd as u8, x, y, pc),
                    _ => unreachable!("arith kind"),
                }
            }
            Op::ArithLK(kind, dd, a, kk) => {
                let x = self.read_slot(a, self.r(d), pc);
                let k = self.k(kk);
                match (arith_op(kind), bit_index(kind)) {
                    (Some(v), _) if k <= 255 => {
                        self.b.abc(arith_k(v), dd as u8, x, k as u8);
                    }
                    (Some(v), _) => {
                        self.load_k(self.r(d + 1), k);
                        self.b.abc(v, dd as u8, x, self.r(d + 1));
                    }
                    (None, Some(i)) => {
                        self.load_k(self.r(d + 1), k);
                        self.ext(ext::BIT + i, dd as u8, x, self.r(d + 1), pc);
                    }
                    _ => unreachable!("arith kind"),
                }
            }
            Op::Lt | Op::Gt | Op::Le | Op::Ge | Op::StrictEq | Op::StrictNotEq => {
                let v = cmp_value(CmpKind::of_op(&op).expect("cmp")).expect("core");
                self.b.abc(v, top(2), top(2), top(1));
            }
            Op::EqEq | Op::NotEq => {
                let code = if op == Op::EqEq { ext::LOOSE_EQ } else { ext::LOOSE_NE };
                self.ext(code, top(2), top(2), top(1), pc);
            }
            Op::Neg => {
                self.b.abc(V::Neg, top(1), top(1), 0);
            }
            Op::Void => {
                self.b.abc(V::LoadNil, top(1), 0, 0);
            }
            Op::Not => {
                self.b.abc(V::Not, top(1), top(1), 0);
            }
            Op::Jump(target) => {
                self.jump_js(V::Jump, 0, None, pc, target as usize)?;
            }
            Op::JumpIfFalse(target) => {
                self.jump_js(V::JumpIfNot, top(1), None, pc, target as usize)?;
            }
            Op::JumpIfFalsePeek(target) => {
                self.jump_js(V::JumpIfNot, top(1), None, pc, target as usize)?;
            }
            Op::JumpIfTruePeek(target) => {
                self.jump_js(V::JumpIf, top(1), None, pc, target as usize)?;
            }
            Op::JumpIfNotNullishPeek(target) => {
                let v = top(1);
                let tmp = self.r(d);
                self.b.abc(V::LoadNil, tmp, 0, 0);
                let undef = self.b.cmp_jump(V::JumpIfEq, v, tmp, false);
                self.load_k(tmp, K_NULL as u32);
                let null = self.b.cmp_jump(V::JumpIfEq, v, tmp, false);
                self.jump_js(V::Jump, 0, None, pc, target as usize)?;
                self.b.here(undef).map_err(|e| e.to_string())?;
                self.b.here(null).map_err(|e| e.to_string())?;
            }
            Op::JumpIfNotCmp(kind, target) => match cmp_jump(kind) {
                Some(v) => {
                    let (x, y) = (top(2), top(1));
                    self.jump_js(v, x, Some(y as u32 | lumen_vm::bytecode::CMP_NEGATE), pc, target as usize)?;
                }
                None => {
                    let code = if kind == CmpKind::EqEq { ext::LOOSE_EQ } else { ext::LOOSE_NE };
                    self.ext(code, top(2), top(2), top(1), pc);
                    self.jump_js(V::JumpIfNot, top(2), None, pc, target as usize)?;
                }
            },
            Op::JumpIfNotCmpLL(kind, a, bb, target) => {
                let x = self.read_slot(a, self.r(d), pc);
                let y = self.read_slot(bb, self.r(d + 1), pc);
                self.cmp_branch(kind, x, y, pc, d, target as usize)?;
            }
            Op::JumpIfNotCmpLK(kind, a, kk, target) => {
                let x = self.read_slot(a, self.r(d), pc);
                let k = self.k(kk);
                self.load_k(self.r(d + 1), k);
                self.cmp_branch(kind, x, self.r(d + 1), pc, d, target as usize)?;
            }
            Op::GetProp(n, _) => {
                let k = self.name_key(n);
                self.b.keyed(V::GetField, top(1), top(1), k);
            }
            Op::GetPropThis(n, _) => {
                let k = self.name_key(n);
                self.b.keyed(V::GetField, self.r(d), self.s0 as u8 - 1, k);
            }
            Op::GetPropLocal(s, n, _) => {
                let o = self.read_slot(s, self.r(d), pc);
                let k = self.name_key(n);
                self.b.keyed(V::GetField, self.r(d), o, k);
            }
            Op::GetMethod(n, _) => {
                let k = self.name_key(n);
                self.b.keyed(V::GetField, self.r(d), top(1), k);
            }
            Op::SetProp(n, _) => {
                let k = self.name_key(n);
                self.b.keyed(V::SetField, top(1), top(2), k);
                self.b.abc(V::Move, top(2), top(1), 0);
            }
            Op::SetPropDrop(n, _) => {
                let k = self.name_key(n);
                self.b.keyed(V::SetField, top(1), top(2), k);
            }
            Op::SetPropThisDrop(n, _) => {
                let k = self.name_key(n);
                self.b.keyed(V::SetField, top(1), self.s0 as u8 - 1, k);
            }
            Op::SetPropLocalDrop(s, n, _) => {
                let o = self.read_slot(s, self.r(d), pc);
                let k = self.name_key(n);
                self.b.keyed(V::SetField, top(1), o, k);
            }
            Op::GetElem => {
                self.b.abc(V::GetIndex, top(2), top(2), top(1));
            }
            Op::GetElemLocal(s) => {
                let o = self.read_slot(s, self.r(d), pc);
                self.b.abc(V::GetIndex, top(1), o, top(1));
            }
            Op::SetElem => {
                self.b.abc(V::SetIndex, top(1), top(3), top(2));
                self.b.abc(V::Move, top(3), top(1), 0);
            }
            Op::SetElemDrop => {
                self.b.abc(V::SetIndex, top(1), top(3), top(2));
            }
            Op::SetElemLocal(s) => {
                let o = self.read_slot(s, self.r(d), pc);
                self.b.abc(V::SetIndex, top(1), o, top(2));
                self.b.abc(V::Move, top(2), top(1), 0);
            }
            Op::SetElemLocalDrop(s) => {
                let o = self.read_slot(s, self.r(d), pc);
                self.b.abc(V::SetIndex, top(1), o, top(2));
            }
            Op::Call(argc) if argc <= 250 => {
                // [callee, args] -> [undefined, callee, args]: the receiver below the callee.
                let a = top(argc as usize + 1);
                for i in (0..=argc as u8).rev() {
                    self.b.abc(V::Move, a + 1 + i, a + i, 0);
                }
                self.b.abc(V::LoadNil, a, 0, 0);
                self.call(a, argc as u8, pc);
            }
            Op::CallWithThis(argc) if argc <= 250 => {
                let a = top(argc as usize + 2);
                self.call(a, argc as u8, pc);
            }
            Op::New(argc) if argc <= 250 => {
                // A direct construct shifts the window up and puts the instance below the
                // callee; any other runs whole and skips the call.
                let a = top(argc as usize + 1);
                self.b.ext(ext::NEW_PREP, a, argc as u8, 0);
                self.b.aux(pc as u32);
                let after = self.b.pc() + 1 + 2;
                self.b.aux(after as u32);
                self.call(a, argc as u8, pc);
                debug_assert_eq!(self.b.pc(), after);
            }
            Op::ApplyArgs(s, tag)
                if s < 250 && ((tag & !crate::bytecode::VIRT_REST) as usize) <= self.chunk.n_params =>
            {
                let base = tag & !crate::bytecode::VIRT_REST;
                let w = (self.chunk.n_params - base as usize) as u8;
                let a = top(3);
                let (count, tmp) = (a + 2 + w, a + 3 + w);
                let jump_len = if V::Jump.info().aux == lumen_vm::bytecode::Aux::One { 2 } else { 1 };
                let skip = self.b.pc() + 3 + jump_len;
                self.b.ext(ext::APPLY_PREP, a, s as u8, base as u8);
                self.b.aux(pc as u32);
                self.b.aux(skip as u32);
                let dispatch = self.b.jump(V::Jump, 0);
                if self.b.pc() != skip {
                    return Err("ApplyArgs layout".into());
                }
                let mut ends = vec![self.b.jump(V::Jump, 0)];
                self.b.here(dispatch).map_err(|e| e.to_string())?;
                let mut arms = Vec::new();
                for k in 0..w {
                    let kk = self.b.konst(Value::Num(k as f64));
                    self.load_k(tmp, kk);
                    arms.push(self.b.cmp_jump(V::JumpIfEq, count, tmp, false));
                }
                self.call(a, w, pc);
                for (k, arm) in arms.into_iter().enumerate() {
                    ends.push(self.b.jump(V::Jump, 0));
                    self.b.here(arm).map_err(|e| e.to_string())?;
                    self.call(a, k as u8, pc);
                }
                for l in ends {
                    self.b.here(l).map_err(|e| e.to_string())?;
                }
            }
            Op::AppendProp(n, _) => {
                let k = self.name_key(n);
                let (obj, old, rhs) = (top(3), top(2), top(1));
                self.b.ext(ext::APPEND_PROP, obj, 0, 0);
                self.b.aux(pc as u32);
                // The `+` is one word, the keyed store two.
                let after = self.b.pc() + 1 + 1 + 2;
                self.b.aux(after as u32);
                self.b.abc(V::Add, old, old, rhs);
                self.b.keyed(V::SetField, old, obj, k);
                if self.b.pc() != after {
                    return Err("AppendProp layout".into());
                }
            }
            Op::ToPropKeyLocal(_) => self.ext(ext::TO_KEY, top(1), 1, 1, pc),
            Op::Return => {
                self.b.abc(V::Return, top(1), 2, 0);
            }
            Op::ReturnUndef => {
                self.b.abc(V::LoadNil, self.r(d), 0, 0);
                self.b.abc(V::Return, self.r(d), 2, 0);
            }
            Op::PushHandler(target) => {
                self.jump_js(V::PushHandler, self.r(d), None, pc, target as usize)?;
            }
            Op::PopHandler => {
                self.b.abc(V::PopHandler, 0, 0, 0);
            }
            _ => return self.generic(pc, d),
        }
        Ok(1)
    }

    /// Branch to `target` unless `x kind y`.
    fn cmp_branch(&mut self, kind: CmpKind, x: u8, y: u8, pc: usize, d: usize, target: usize) -> Result<(), Bail> {
        match cmp_jump(kind) {
            Some(v) => self.jump_js(v, x, Some(y as u32 | lumen_vm::bytecode::CMP_NEGATE), pc, target),
            None => {
                let code = if kind == CmpKind::EqEq { ext::LOOSE_EQ } else { ext::LOOSE_NE };
                let tmp = self.r(d);
                self.ext(code, tmp, x, y, pc);
                self.jump_js(V::JumpIfNot, tmp, None, pc, target)
            }
        }
    }

    /// The call of `R(A + 1)` with receiver `R(A)` and `argc` arguments after the callee, its
    /// result into `R(A)`.
    fn call(&mut self, a: u8, argc: u8, pc: usize) {
        self.calls.push((self.b.pc() as u32, pc as u32));
        self.b.abc(V::Call, a + 1, argc + 1, 2);
        self.b.abc(V::Move, a, a + 1, 0);
    }

    /// Mark the arithmetic op just emitted (see [`Mark`]).
    fn mark(&mut self, m: Mark) {
        self.marks.push((self.b.pc() as u32, m));
    }
}
