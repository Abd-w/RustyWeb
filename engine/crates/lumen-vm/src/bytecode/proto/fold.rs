//! Constant folding over the register bytecode.
//!
//! [`Builder::fold`] turns it on for a prototype; it runs once, when the prototype is built.
//! Operations on registers that hold constants become loads of their result, with the language's
//! own operations ([`Lang::arith_num`], [`Lang::arith_int`], [`Lang::compare_fast`],
//! [`Lang::truthy`], [`Lang::fold_ext`]); what those decline stays, so an operation that raises
//! still raises when it runs. Conditional jumps on constants become jumps or nothing, code that
//! can no longer run is dropped, and so are the loads nothing reads any more.
//!
//! Only temporaries ([`Fold::temps`]) are followed, inside straight lines of code: a debugger, or
//! the language itself, may write a local variable between two instructions. Every run of a source
//! line keeps an instruction, so line events and breakpoints still find it.

use std::collections::BinaryHeap;

use super::{insn, Builder};
use crate::bytecode::insn::{decode, Insn};
use crate::bytecode::op::{flags, ArithOp, CmpOp, Format, Op, RegType, CAPTURE_REG, CMP_NEGATE};
use crate::bytecode::{step, Lang};
use crate::value::VmValue;

/// What constant folding needs to know of a prototype ([`Builder::fold`]).
#[derive(Clone, Debug)]
pub struct Fold {
    /// The registers from here on hold the intermediate values of expressions: nothing but the
    /// instructions themselves reads or writes them.
    pub temps: usize,
    /// Pcs where control can arrive other than by falling through, by a branch or by
    /// [`Lang::ext_target_aux`].
    pub entries: Vec<usize>,
    /// Remove copies between temporaries and variables too (see [`forward`](super::forward)).
    pub forward: bool,
}

/// The registers an extension instruction uses ([`Lang::fold_uses`]).
#[derive(Clone, Copy, Debug)]
pub struct FoldUses {
    /// `(first, count)` ranges it reads.
    pub reads: [(u8, u8); 2],
    /// The range it may write.
    pub writes: (u8, u8),
}

/// Where folding put the instructions ([`Lang::fold_moved`]).
pub struct Moved {
    to: Vec<u32>,
    kept: Vec<bool>,
}

impl Moved {
    /// The pc of what was at `pc`, or of what follows it when that is gone.
    pub fn to(&self, pc: usize) -> usize {
        self.to[pc] as usize
    }
    /// Whether the instruction with a word at `pc` still does its operation.
    pub fn kept(&self, pc: usize) -> bool {
        self.kept[pc]
    }
    /// The length of the code before.
    pub fn old_len(&self) -> usize {
        self.kept.len()
    }
    /// The length of the code now.
    pub fn new_len(&self) -> usize {
        self.to(self.old_len())
    }
}

/// What becomes of an instruction.
pub(super) enum Act<V> {
    Keep,
    Nop,
    Drop,
    /// `R(A)` = a constant.
    Load(V),
    Jump(usize),
    /// `R(A) = R(B) op K(k)`.
    K(Op, u8),
}

pub(super) struct Item<V> {
    pub(super) pc: usize,
    pub(super) i: Insn,
    /// Words, the captures of a `NewClosure` included.
    pub(super) len: usize,
    pub(super) act: Act<V>,
    /// `i` is no longer what the code has at `pc`.
    pub(super) edited: bool,
}

/// A range of registers.
#[derive(Clone, Copy)]
pub(super) enum Span {
    /// From this one on.
    From(usize),
    /// First and count.
    Of(usize, usize),
    Any,
}

impl Span {
    pub(super) fn has(self, r: usize) -> bool {
        match self {
            Span::From(a) => r >= a,
            Span::Of(a, n) => r >= a && r - a < n,
            Span::Any => true,
        }
    }
}

/// The registers `i` may write.
pub(super) fn writes<L: Lang>(i: &Insn) -> Span {
    let (a, b) = (i.a(), i.b());
    let Some(op) = i.op() else {
        return L::fold_uses(i).map_or(Span::Any, |u| Span::Of(u.writes.0 as usize, u.writes.1 as usize));
    };
    match op.untyped() {
        Op::Nop | Op::Capture | Op::SetUpvalCell | Op::SetCell | Op::SetGlobal | Op::SetIndex | Op::SetField
        | Op::Jump | Op::JumpBack | Op::JumpX | Op::JumpIf | Op::JumpIfNot | Op::JumpIfEq | Op::JumpIfNe
        | Op::JumpIfLt | Op::JumpIfLe | Op::JumpIfGt | Op::JumpIfGe | Op::PopHandler | Op::Return | Op::TailCall => {
            Span::Of(0, 0)
        }
        Op::LoadNil => Span::Of(a, b + 1),
        Op::Method => Span::Of(a, 2),
        Op::MoveTo => Span::Of(i.aux as usize, 1),
        Op::Call | Op::Yield | Op::Varargs | Op::ForNPrep | Op::ForNLoop | Op::ForGenPrep | Op::ForGenCall
        | Op::ForGenLoop => Span::From(a),
        _ => Span::Of(a, 1),
    }
}

/// Whether `i` surely leaves nothing of the old value of `R(r)`.
fn kills<L: Lang>(i: &Insn, r: usize) -> bool {
    match i.op() {
        None
        | Some(
            Op::PushHandler | Op::Yield | Op::Varargs | Op::ForNPrep | Op::ForNLoop | Op::ForGenPrep | Op::ForGenCall
            | Op::ForGenLoop,
        ) => false,
        // A call consumes its window, which ends where nothing else is live.
        Some(_) => writes::<L>(i).has(r),
    }
}

/// Whether `i`, whose words are `words`, may read `R(r)`.
pub(super) fn reads<L: Lang>(i: &Insn, words: &[u32], r: usize) -> bool {
    let (a, b, c) = (i.a(), i.b(), i.c());
    let Some(op) = i.op() else {
        return match L::fold_uses(i) {
            None => true,
            Some(u) => u.reads.iter().any(|&(first, n)| Span::Of(first as usize, n as usize).has(r)),
        };
    };
    match op.untyped() {
        Op::Nop | Op::LoadNil | Op::LoadBool | Op::LoadInt | Op::LoadK | Op::LoadKX | Op::GetUpval | Op::GetUpvalCell
        | Op::Capture | Op::GetGlobal | Op::Jump | Op::JumpBack | Op::JumpX | Op::Varargs | Op::PushHandler
        | Op::PopHandler => false,
        Op::Move | Op::NewCell | Op::GetCell | Op::GetField | Op::Method | Op::Neg | Op::Not | Op::Len | Op::AddK
        | Op::SubK | Op::MulK | Op::DivK | Op::IDivK | Op::ModK | Op::PowK => r == b,
        Op::SetUpvalCell | Op::SetGlobal | Op::JumpIf | Op::JumpIfNot | Op::MoveTo => r == a,
        Op::SetCell | Op::SetField => r == a || r == b,
        Op::SetIndex => r == a || r == b || r == c,
        Op::NewClosure => words[1..].iter().any(|&w| insn::a_of(w) as u8 == CAPTURE_REG && insn::b_of(w) == r),
        Op::Concat => (b..=c).contains(&r),
        Op::JumpIfEq | Op::JumpIfNe | Op::JumpIfLt | Op::JumpIfLe | Op::JumpIfGt | Op::JumpIfGe => {
            r == a || r == (i.aux & 0xff) as usize
        }
        Op::Call | Op::TailCall => {
            (L::CALL_RECEIVER && r + 1 == a) || if b == 0 { r >= a } else { Span::Of(a, b).has(r) }
        }
        Op::Return | Op::Yield => if b == 0 { r >= a } else { Span::Of(a, b - 1).has(r) },
        Op::ForNPrep | Op::ForNLoop | Op::ForGenPrep | Op::ForGenCall | Op::ForGenLoop => r >= a,
        Op::MoveFrom => r == i.aux as usize,
        _ => r == b || r == c,
    }
}

/// The form of `op` with a constant second operand.
fn k_form(op: ArithOp) -> Op {
    match op {
        ArithOp::Add => Op::AddK,
        ArithOp::Sub => Op::SubK,
        ArithOp::Mul => Op::MulK,
        ArithOp::Div => Op::DivK,
        ArithOp::IDiv => Op::IDivK,
        ArithOp::Mod => Op::ModK,
        ArithOp::Pow => Op::PowK,
    }
}

fn takes_k(op: Op) -> bool {
    matches!(op, Op::AddK | Op::SubK | Op::MulK | Op::DivK | Op::IDivK | Op::ModK | Op::PowK)
}

/// The constants the temporaries hold at a point of a straight line, each with the item that put
/// it there.
struct Known<V> {
    temps: usize,
    regs: Vec<Option<(usize, V)>>,
}

impl<V: Clone> Known<V> {
    fn entry(&self, r: usize) -> Option<&(usize, V)> {
        self.regs.get(r.checked_sub(self.temps)?)?.as_ref()
    }
    fn get(&self, r: usize) -> Option<&V> {
        self.entry(r).map(|e| &e.1)
    }
    fn def(&self, r: usize) -> Option<usize> {
        self.entry(r).map(|e| e.0)
    }
    fn set(&mut self, r: usize, def: usize, v: V) {
        let Some(k) = r.checked_sub(self.temps) else { return };
        if self.regs.len() <= k {
            self.regs.resize(k + 1, None);
        }
        self.regs[k] = Some((def, v));
    }
    fn forget(&mut self, w: Span) {
        match w {
            Span::Any => self.regs.clear(),
            Span::From(a) => self.regs.truncate(a.saturating_sub(self.temps)),
            Span::Of(a, n) => {
                for r in a.max(self.temps)..(a + n).max(self.temps) {
                    if let Some(x) = self.regs.get_mut(r - self.temps) {
                        *x = None;
                    }
                }
            }
        }
    }
}

/// Where control goes after an item.
pub(super) fn successors<L: Lang>(it: &Item<L::Value>, mut to: impl FnMut(usize)) {
    let next = it.pc + it.len;
    match it.act {
        Act::Jump(t) => return to(t),
        Act::Keep => {}
        _ => return to(next),
    }
    match it.i.op() {
        Some(op) => {
            if let Some(t) = it.i.target(it.pc) {
                to(t);
            }
            if !op.has(flags::TERM) && op != Op::LoadBool {
                to(next);
            }
        }
        None => {
            if let Some(t) = ext_target::<L>(&it.i) {
                to(t);
            }
            to(next);
        }
    }
}

fn ext_target<L: Lang>(i: &Insn) -> Option<usize> {
    L::ext_target_aux(i).map(|k| if k == 1 { i.aux } else { i.aux2 } as usize)
}

pub(super) struct Folder<'a, L: Lang> {
    pub(super) code: &'a [u32],
    consts: &'a mut Vec<L::Value>,
    pub(super) items: Vec<Item<L::Value>>,
    /// The item starting at each pc (`u32::MAX`: none), and one for the end.
    pub(super) at: Vec<u32>,
    /// Whether control can arrive at a pc other than from the instruction before it.
    pub(super) target: Vec<bool>,
}

/// The most instructions looked at to find that nothing reads a register.
const SEARCH: usize = 64;

impl<L: Lang> Folder<'_, L> {
    /// Rewrite what computes constants. Returns the items whose values that used, and for the
    /// moves of constants the item each copies from.
    fn rewrite(&mut self, temps: usize) -> (BinaryHeap<usize>, Vec<(usize, usize)>) {
        let mut known = Known { temps, regs: Vec::new() };
        let mut used = BinaryHeap::new();
        let mut moves = Vec::new();
        for n in 0..self.items.len() {
            let (pc, i) = (self.items[n].pc, self.items[n].i);
            if self.target[pc] {
                known.forget(Span::Any);
            }
            let (a, b, c) = (i.a(), i.b(), i.c());
            let Some(op) = i.op() else {
                let mut value = None;
                if let Some(u) = L::fold_uses(&i) {
                    let regs: Vec<usize> =
                        u.reads.iter().flat_map(|&(first, n)| first as usize..first as usize + n as usize).collect();
                    if !regs.is_empty() && regs.iter().all(|&r| known.get(r).is_some()) {
                        value = L::fold_ext(&i, &|r| known.get(r));
                        if value.is_some() {
                            used.extend(regs.iter().filter_map(|&r| known.def(r)));
                        }
                    }
                }
                known.forget(writes::<L>(&i));
                if let Some(v) = value {
                    known.set(a, n, v.clone());
                    self.items[n].act = Act::Load(v);
                }
                continue;
            };
            let typed = op.reg_type();
            let op = op.untyped();
            // What the instruction itself loads, and what it turns out to compute from `operands`.
            let (mut loaded, mut value, mut operands) = (None, None, [None, None]);
            match op {
                Op::LoadK => loaded = Some(self.consts[i.du()].clone()),
                Op::LoadKX => loaded = Some(self.consts[i.aux as usize].clone()),
                Op::LoadInt => loaded = Some(L::from_int(i.d() as i64)),
                Op::LoadBool if c == 0 => loaded = Some(L::from_bool(b != 0)),
                Op::Move => {
                    if let Some((def, v)) = known.entry(b) {
                        loaded = Some(v.clone());
                        moves.push((n, *def));
                    }
                }
                Op::Not => {
                    value = known.get(b).and_then(L::truthy).map(|t| L::from_bool(!t));
                    operands[0] = Some(b);
                }
                Op::Neg => {
                    value = known.get(b).and_then(|x| match L::num(x) {
                        Some(x) => Some(L::from_num(-x)),
                        None if L::HAS_INT => L::int(x).and_then(|x| L::arith_int(ArithOp::Sub, 0, x)),
                        None => None,
                    });
                    operands[0] = Some(b);
                }
                Op::JumpIf | Op::JumpIfNot => {
                    if let Some(t) = known.get(a).and_then(L::truthy) {
                        used.extend(known.def(a));
                        self.decide(n, t == (op == Op::JumpIf));
                    }
                }
                Op::JumpIfEq | Op::JumpIfNe | Op::JumpIfLt | Op::JumpIfLe | Op::JumpIfGt | Op::JumpIfGe => {
                    if let (Some(x), Some(y), Some(cmp)) =
                        (known.entry(a), known.entry((i.aux & 0xff) as usize), CmpOp::of(op))
                    {
                        if let Some(t) = step::cmp_fast::<L>(cmp, &x.1, &y.1) {
                            used.extend([x.0, y.0]);
                            self.decide(n, t != (i.aux & CMP_NEGATE != 0));
                        }
                    }
                }
                Op::Eq | Op::Ne | Op::Lt | Op::Le | Op::Gt | Op::Ge => {
                    if let (Some(x), Some(y), Some(cmp)) = (known.get(b), known.get(c), CmpOp::of(op)) {
                        value = step::cmp_fast::<L>(cmp, x, y).map(L::from_bool);
                        operands = [Some(b), Some(c)];
                    }
                }
                _ => {
                    // The narrow representations round and wrap in their own way.
                    if let Some(arith) = ArithOp::of(op).filter(|_| !matches!(typed, Some(RegType::I32 | RegType::F32))) {
                        let y = if takes_k(op) { Some(&self.consts[c]) } else { known.get(c) };
                        if let (Some(x), Some(y)) = (known.get(b), y) {
                            value = step::arith_fast::<L>(arith, x, y);
                            operands = [Some(b), (!takes_k(op)).then_some(c)];
                        }
                        if value.is_none() && !takes_k(op) && b != c && typed.is_none() {
                            if let Some(&(def, ref y)) = known.entry(c) {
                                if let Some(k) = self.k_index(def, y) {
                                    used.push(def);
                                    self.items[n].act = Act::K(k_form(arith), k);
                                }
                            }
                        }
                    }
                }
            }
            if value.is_some() {
                used.extend(operands.into_iter().flatten().filter_map(|r| known.def(r)));
            }
            known.forget(writes::<L>(&i));
            if let Some(v) = value {
                known.set(a, n, v.clone());
                self.items[n].act = Act::Load(v);
            } else if let Some(v) = loaded {
                known.set(a, n, v);
            }
        }
        (used, moves)
    }

    /// The conditional jump at item `n` always goes where `taken` says.
    fn decide(&mut self, n: usize, taken: bool) {
        let it = &mut self.items[n];
        it.act = match it.i.target(it.pc) {
            Some(t) if taken => Act::Jump(t),
            _ => Act::Drop,
        };
    }

    /// The index of number `v`, loaded by item `def`, as an operand.
    fn k_index(&mut self, def: usize, v: &L::Value) -> Option<u8> {
        if L::num(v).is_none() && !(L::HAS_INT && L::int(v).is_some()) {
            return None;
        }
        let it = &self.items[def];
        if matches!(it.act, Act::Keep) && it.i.op() == Some(Op::LoadK) {
            return u8::try_from(it.i.du()).ok();
        }
        let k = u8::try_from(self.consts.len()).ok()?;
        self.consts.push(v.clone());
        Some(k)
    }

    /// Whether nothing reads what item `n` writes to `R(A)`. `handlers` are the items where
    /// throws continue.
    fn dead(&self, n: usize, handlers: &[usize]) -> bool {
        let mut work = handlers.to_vec();
        work.push(n + 1);
        self.dead_from(self.items[n].i.a(), work)
    }

    /// Whether nothing reads `R(r)` once control is at one of the items `work`.
    pub(super) fn dead_from(&self, r: usize, mut work: Vec<usize>) -> bool {
        let mut seen: Vec<usize> = Vec::new();
        while let Some(k) = work.pop() {
            let Some(it) = self.items.get(k) else { continue };
            if seen.contains(&k) {
                continue;
            }
            if seen.len() >= SEARCH {
                return false;
            }
            seen.push(k);
            match it.act {
                Act::Drop | Act::Nop | Act::Jump(_) => {}
                Act::Load(_) | Act::K(..) => {
                    if matches!(it.act, Act::K(..)) && it.i.b() == r {
                        return false;
                    }
                    if it.i.a() == r {
                        continue;
                    }
                }
                Act::Keep => {
                    if reads::<L>(&it.i, &self.code[it.pc..it.pc + it.len], r) {
                        return false;
                    }
                    if kills::<L>(&it.i, r) {
                        continue;
                    }
                }
            }
            successors::<L>(it, |pc| work.push(self.at[pc] as usize));
        }
        true
    }

    /// The items that can run.
    fn reachable(&self, entries: &[usize]) -> Vec<bool> {
        let mut live = vec![false; self.items.len()];
        let mut work = entries.to_vec();
        work.push(0);
        while let Some(pc) = work.pop() {
            let n = self.at[pc] as usize;
            if n < live.len() && !std::mem::replace(&mut live[n], true) {
                successors::<L>(&self.items[n], |t| work.push(t));
            }
        }
        live
    }

    /// Drop what cannot run and jumps to what follows them, but leave something of every run of a
    /// source line (`lines`).
    fn prune(&mut self, live: &[bool], lines: &[(u32, u32)]) {
        for (it, &l) in self.items.iter_mut().zip(live) {
            if !l {
                it.act = Act::Drop;
            }
        }
        let dropped = |items: &[Item<L::Value>]| items.iter().all(|it| matches!(it.act, Act::Drop));
        for n in (0..self.items.len()).rev() {
            let it = &self.items[n];
            let t = match it.act {
                Act::Jump(t) => Some(t),
                Act::Keep if matches!(it.i.op(), Some(Op::Jump | Op::JumpX)) => it.i.target(it.pc),
                _ => None,
            };
            if let Some(t) = t {
                let to = self.at[t] as usize;
                if to > n && dropped(&self.items[n + 1..to]) {
                    self.items[n].act = Act::Drop;
                }
            }
        }
        // Languages rely on nothing branching to pc 0.
        let first = self.items.iter().position(|it| !matches!(it.act, Act::Drop)).unwrap_or(0);
        if self.items[1..(first + 1).max(1)].iter().any(|it| self.target[it.pc]) {
            self.items[0].act = Act::Nop;
        }
        for (k, &(start, _)) in lines.iter().enumerate() {
            let end = lines.get(k + 1).map_or(self.code.len(), |l| l.0 as usize);
            let first = self.items.partition_point(|it| it.pc < start as usize);
            let last = self.items.partition_point(|it| it.pc < end);
            if first < last && dropped(&self.items[first..last]) {
                if let Some(n) = (first..last).find(|&n| live[n]) {
                    self.items[n].act = Act::Nop;
                }
            }
        }
    }

    /// The new code, and where everything went.
    fn emit(mut self) -> Option<(Vec<u32>, Moved)> {
        let n = self.code.len();
        let mut moved = Moved { to: vec![0; n + 1], kept: vec![false; n] };
        let mut len = 0;
        for it in &self.items {
            let (words, kept) = match it.act {
                Act::Keep if it.edited => (it.i.len as usize, true),
                Act::Keep => (it.len, true),
                Act::K(..) => (1, true),
                Act::Drop => (0, false),
                _ => (1, false),
            };
            for w in 0..it.len {
                moved.to[it.pc + w] = (len + w.min(words)) as u32;
                moved.kept[it.pc + w] = kept;
            }
            len += words;
        }
        moved.to[n] = len as u32;
        let mut code: Vec<u32> = Vec::with_capacity(len);
        for it in std::mem::take(&mut self.items) {
            let pc = code.len();
            let a = it.i.a() as u8;
            match it.act {
                Act::Drop => {}
                Act::Nop => code.push(Op::Nop as u32),
                Act::K(op, k) => code.push(insn::abc(op as u8, a, it.i.b() as u8, k)),
                Act::Load(v) => code.push(self.load(a, v)?),
                Act::Jump(t) => {
                    let d = moved.to(t) as i64 - (pc + 1) as i64;
                    let op = if d < 0 { Op::JumpBack } else { Op::Jump };
                    code.push(insn::ad(op as u8, 0, i16::try_from(d).ok()?));
                }
                Act::Keep => {
                    if it.edited {
                        code.extend_from_slice(&[it.i.word, it.i.aux, it.i.aux2][..it.i.len as usize]);
                    } else {
                        code.extend_from_slice(&self.code[it.pc..it.pc + it.len]);
                    }
                    if let Some(t) = it.i.target(it.pc) {
                        code[pc] = branch(&it.i, moved.to(t) as i64 - (pc + it.i.len as usize) as i64)?;
                    } else if let Some(k) = it.i.is_ext().then(|| L::ext_target_aux(&it.i)).flatten() {
                        code[pc + k] = moved.to(code[pc + k] as usize) as u32;
                    }
                }
            }
        }
        Some((code, moved))
    }

    /// The instruction loading `v` into `R(a)`.
    fn load(&mut self, a: u8, v: L::Value) -> Option<u32> {
        if L::HAS_INT {
            if let Some(d) = L::int(&v).and_then(|i| i16::try_from(i).ok()) {
                return Some(insn::ad(Op::LoadInt as u8, a, d));
            }
        }
        // SAFETY: the tag of a value is its first byte.
        let tag = unsafe { *std::ptr::from_ref(&v).cast::<u8>() };
        if tag == <L::Value as VmValue>::BOOL_TAG {
            if let Some(b) = L::truthy(&v) {
                return Some(insn::abc(Op::LoadBool as u8, a, b as u8, 0));
            }
        }
        let k = i16::try_from(self.consts.len()).ok()?;
        self.consts.push(v);
        Some(insn::ad(Op::LoadK as u8, a, k))
    }
}

/// Branch `i` with offset `d`.
fn branch(i: &Insn, d: i64) -> Option<u32> {
    let op = i.op()?;
    Some(match op {
        Op::LoadBool => insn::abc(op as u8, i.a() as u8, i.b() as u8, u8::try_from(d).ok()?),
        _ if op.info().format == Format::E => insn::e(op as u8, i32::try_from(d).ok()?),
        _ => insn::ad(op as u8, i.a() as u8, i16::try_from(d).ok()?),
    })
}

impl<L: Lang> Builder<L> {
    /// Fold constants when the prototype is built (see [`Fold`]).
    pub fn fold(&mut self, f: Fold) -> &mut Self {
        self.fold = Some(f);
        self
    }

    /// Whether some operation could have a constant operand to fold: an overestimate, so that
    /// other code costs one walk.
    fn foldable(&self, temps: usize) -> bool {
        // A register once loaded keeps its mark: it may hold the constant on another path.
        let mut loaded = [false; 256];
        let mut pc = 0;
        while let Some(i) = decode::<L>(&self.code, pc) {
            let (a, b, c) = (i.a(), i.b(), i.c());
            pc += i.len as usize;
            let Some(op) = i.op() else {
                let mut regs = L::fold_uses(&i)
                    .into_iter()
                    .flat_map(|u| u.reads)
                    .flat_map(|(first, n)| first as usize..first as usize + n as usize)
                    .peekable();
                if regs.peek().is_some() && regs.all(|r| loaded.get(r) == Some(&true)) {
                    return true;
                }
                continue;
            };
            let op = op.untyped();
            let hit = match op {
                Op::LoadK | Op::LoadKX | Op::LoadInt | Op::LoadBool => {
                    loaded[a] |= a >= temps;
                    false
                }
                Op::Move => {
                    loaded[a] |= a >= temps && loaded[b];
                    false
                }
                Op::JumpIf | Op::JumpIfNot => loaded[a],
                Op::JumpIfEq | Op::JumpIfNe | Op::JumpIfLt | Op::JumpIfLe | Op::JumpIfGt | Op::JumpIfGe => {
                    loaded[a] && loaded[(i.aux & 0xff) as usize]
                }
                Op::Neg | Op::Not => loaded[b],
                Op::Eq | Op::Ne | Op::Lt | Op::Le | Op::Gt | Op::Ge => loaded[b] && loaded[c],
                _ if takes_k(op) => loaded[b],
                _ => ArithOp::of(op).is_some() && loaded[c],
            };
            if hit {
                return true;
            }
            if op == Op::NewClosure {
                pc += self.protos.get(i.du()).map_or(0, |p| p.nupvals as usize);
            }
        }
        false
    }

    /// Run the pass. Code it cannot follow stays as it is, for the verifier to judge.
    pub(super) fn run_fold(&mut self, data: &mut L::ProtoData) {
        let Some(f) = self.fold.take() else { return };
        let consts = self.consts.len();
        if (f.forward || self.foldable(f.temps)) && self.fold_with(&f, data).is_none() {
            self.consts.truncate(consts);
        }
    }

    fn fold_with(&mut self, f: &Fold, data: &mut L::ProtoData) -> Option<()> {
        let n = self.code.len();
        let mut items = Vec::new();
        let mut at = vec![u32::MAX; n + 1];
        let mut pc = 0;
        while pc < n {
            let i = decode::<L>(&self.code, pc)?;
            let mut len = i.len as usize;
            match i.op() {
                Some(Op::NewClosure) => len += self.protos.get(i.du())?.nupvals as usize,
                Some(Op::LoadK) if i.du() >= self.consts.len() => return None,
                Some(Op::LoadKX) if i.aux as usize >= self.consts.len() => return None,
                Some(op) if takes_k(op) && i.c() >= self.consts.len() => return None,
                _ => {}
            }
            at[pc] = items.len() as u32;
            items.push(Item { pc, i, len, act: Act::Keep, edited: false });
            pc += len;
        }
        if pc != n {
            return None;
        }
        at[n] = items.len() as u32;
        let mut target = vec![false; n + 1];
        let mut handlers = Vec::new();
        let mut arrive = |pc: usize| -> Option<usize> {
            let k = *at.get(pc)?;
            target[pc] = true;
            (k != u32::MAX).then_some(k as usize)
        };
        for &e in &f.entries {
            arrive(e)?;
        }
        for it in &items {
            match it.i.op() {
                None => {
                    if let Some(t) = ext_target::<L>(&it.i) {
                        arrive(t)?;
                    }
                }
                Some(Op::LoadBool) if it.i.c() == 0 => {}
                Some(op) if op.has(flags::JUMP) => {
                    let to = arrive(it.i.target(it.pc)?)?;
                    if op == Op::PushHandler {
                        handlers.push(to);
                    }
                }
                _ => {}
            }
        }

        let mut w = Folder::<L> { code: &self.code, consts: &mut self.consts, items, at, target };
        let (mut used, moves) = w.rewrite(f.temps);
        // The last first: a load that is gone reads nothing.
        while let Some(n) = used.pop() {
            if matches!(w.items[n].act, Act::Drop) || !w.dead(n, &handlers) {
                continue;
            }
            w.items[n].act = Act::Drop;
            if let Ok(m) = moves.binary_search_by_key(&n, |m| m.0) {
                used.push(moves[m].1);
            }
        }
        let forwarded = f.forward && w.forward(f.temps, &handlers);
        if !forwarded && w.items.iter().all(|it| matches!(it.act, Act::Keep)) {
            return None;
        }
        let live = w.reachable(&f.entries);
        w.prune(&live, &self.lines);
        let (code, moved) = w.emit()?;

        self.code = code;
        let mut lines: Vec<(u32, u32)> = Vec::with_capacity(self.lines.len());
        for &(pc, line) in &self.lines {
            let pc = moved.to((pc as usize).min(n)) as u32;
            if lines.last().is_some_and(|l| l.0 == pc) {
                lines.pop();
            }
            if (pc as usize) < moved.new_len() && lines.last().is_none_or(|l| l.1 != line) {
                lines.push((pc, line));
            }
        }
        self.lines = lines;
        for l in &mut self.locals {
            l.start = moved.to((l.start as usize).min(n)) as u32;
            l.end = moved.to((l.end as usize).min(n)) as u32;
        }
        L::fold_moved(data, &moved);
        Some(())
    }
}
