//! Fewer copies in the register bytecode ([`Fold::forward`]).
//!
//! Code translated from a stack machine copies a variable to a temporary before each use and each
//! result from a temporary to its variable. Here an instruction reads the variable itself, or
//! writes it itself, and the copy goes. A comparison that only decides a branch becomes part of
//! the branch, and a branch to another one on the same value goes where that one would.
//!
//! As in [`fold`](super::fold), only copies to and from temporaries inside straight lines of code
//! are followed.

use super::fold::{reads, successors, writes, Act, Folder};
use crate::bytecode::insn::{self, Insn};
use crate::bytecode::op::{CmpOp, Op, CMP_NEGATE};
use crate::bytecode::Lang;

/// The most instructions between a copy and its last use.
const REACH: usize = 24;

/// The operand fields of `i` that read one register and leave it alone, as shifts into the word.
fn operands<L: Lang>(i: &Insn) -> &'static [u32] {
    const A: &[u32] = &[8];
    const B: &[u32] = &[16];
    const AB: &[u32] = &[8, 16];
    const BC: &[u32] = &[16, 24];
    const ABC: &[u32] = &[8, 16, 24];
    let Some(op) = i.op() else {
        return if L::forward_ext(i).0 { BC } else { &[] };
    };
    match op.untyped() {
        Op::Move | Op::GetField | Op::Neg | Op::Not | Op::AddK | Op::SubK | Op::MulK | Op::DivK | Op::IDivK
        | Op::ModK | Op::PowK => B,
        Op::SetField => AB,
        Op::SetIndex => ABC,
        Op::GetIndex | Op::Add | Op::Sub | Op::Mul | Op::Div | Op::IDiv | Op::Mod | Op::Pow | Op::Eq | Op::Ne
        | Op::Lt | Op::Le | Op::Gt | Op::Ge => BC,
        // The other register is in the auxiliary word.
        Op::JumpIf | Op::JumpIfNot | Op::JumpIfEq | Op::JumpIfNe | Op::JumpIfLt | Op::JumpIfLe | Op::JumpIfGt
        | Op::JumpIfGe => A,
        Op::Return if i.b() == 2 => A,
        _ => &[],
    }
}

/// Whether the only thing `i` writes is its result, to `R(A)`, once nothing can go wrong any more.
fn has_result<L: Lang>(i: &Insn) -> bool {
    let Some(op) = i.op() else { return L::forward_ext(i).1 };
    match op.untyped() {
        Op::LoadNil => i.b() == 0,
        Op::LoadBool => i.c() == 0,
        Op::LoadInt | Op::LoadK | Op::LoadKX | Op::Move | Op::GetField | Op::GetIndex | Op::Neg | Op::Not
        | Op::Add | Op::Sub | Op::Mul | Op::Div | Op::IDiv | Op::Mod | Op::Pow | Op::AddK | Op::SubK | Op::MulK
        | Op::DivK | Op::IDivK | Op::ModK | Op::PowK | Op::Eq | Op::Ne | Op::Lt | Op::Le | Op::Gt | Op::Ge => true,
        _ => false,
    }
}

/// `i` with the reads of `R(from)` made of `R(to)`; `None` when one of them has to be of a
/// certain register.
fn reading<L: Lang>(i: &Insn, words: &[u32], from: usize, to: usize) -> Option<Insn> {
    let mut o = *i;
    for &shift in operands::<L>(i) {
        if (i.word >> shift & 0xff) as usize == from {
            o.word = o.word & !(0xff << shift) | (to as u32) << shift;
        }
    }
    if i.op().is_some_and(|op| CmpOp::of(op.untyped()).is_some() && op.has(crate::bytecode::op::flags::JUMP))
        && (i.aux & 0xff) as usize == from
    {
        o.aux = o.aux & !0xff | to as u32;
    }
    // A result written over the operand is read by nobody here.
    let mut rest = o;
    if has_result::<L>(i) && i.a() == from {
        rest.word = rest.word & !(0xff << 8) | (to as u32) << 8;
    }
    (!reads::<L>(&rest, words, from)).then_some(o)
}

fn with_a(mut i: Insn, a: usize) -> Insn {
    i.word = i.word & !(0xff << 8) | (a as u32) << 8;
    i
}

impl<L: Lang> Folder<'_, L> {
    /// Run the pass. Whether it changed anything.
    pub(super) fn forward(&mut self, temps: usize, handlers: &[usize]) -> bool {
        let mut any = self.thread_jumps();
        for n in (0..self.items.len()).rev() {
            any |= self.fuse_branch(n, temps, handlers);
        }
        // From the start: a copy of a copy is then one of the original.
        for n in 0..self.items.len() {
            any |= self.forward_copy(n, temps, handlers);
        }
        for n in 0..self.items.len() {
            any |= self.retarget_result(n, temps, handlers);
        }
        any
    }

    fn keeps(&self, n: usize) -> bool {
        self.items.get(n).is_some_and(|it| matches!(it.act, Act::Keep))
    }

    fn set(&mut self, n: usize, i: Insn) {
        self.items[n].i = i;
        self.items[n].edited = true;
    }

    /// The next item after `n` that is still there, if control only reaches it from `n`.
    fn next_in_line(&self, n: usize) -> Option<usize> {
        let mut k = n + 1;
        loop {
            let it = self.items.get(k)?;
            if self.target[it.pc] {
                return None;
            }
            match it.act {
                Act::Drop => k += 1,
                Act::Keep => return Some(k),
                _ => return None,
            }
        }
    }

    /// Give branch item `n` the target `t`, if the offset fits.
    fn aim(&mut self, n: usize, t: usize) -> bool {
        let it = &self.items[n];
        let d = t as i64 - (it.pc + it.i.len as usize) as i64;
        let Ok(d) = i16::try_from(d) else { return false };
        let mut i = it.i;
        i.word = insn::ad(i.opcode(), i.a() as u8, d);
        self.set(n, i);
        self.target[t] = true;
        true
    }

    /// Branches to a branch on the same value.
    fn thread_jumps(&mut self) -> bool {
        let mut any = false;
        for n in 0..self.items.len() {
            let (pc, i) = (self.items[n].pc, self.items[n].i);
            if !self.keeps(n) || !matches!(i.op(), Some(Op::JumpIf | Op::JumpIfNot)) {
                continue;
            }
            let Some(first) = i.target(pc) else { continue };
            let mut t = first;
            for _ in 0..8 {
                let k = self.at[t] as usize;
                if !self.keeps(k) {
                    break;
                }
                let to = &self.items[k];
                let next = match to.i.op() {
                    Some(op) if op == i.op().expect("a branch") && to.i.a() == i.a() => to.i.target(to.pc),
                    Some(Op::JumpIf | Op::JumpIfNot) if to.i.a() == i.a() => Some(to.pc + to.len),
                    Some(Op::Jump) => to.i.target(to.pc),
                    _ => None,
                };
                // Backward jumps are where loops are counted.
                match next {
                    Some(x) if x > t => t = x,
                    _ => break,
                }
            }
            if t != first {
                any |= self.aim(n, t);
            }
        }
        any
    }

    /// `R(t) = x op y` or `R(t) = !x` before a branch on `R(t)` that nothing else reads.
    fn fuse_branch(&mut self, n: usize, temps: usize, handlers: &[usize]) -> bool {
        if !self.keeps(n) {
            return false;
        }
        let (i, pc) = (self.items[n].i, self.items[n].pc);
        let Some(op) = i.op() else { return false };
        let cmp = CmpOp::of(op).filter(|_| matches!(op, Op::Eq | Op::Ne | Op::Lt | Op::Le | Op::Gt | Op::Ge));
        if i.a() < temps || cmp.is_none() && op != Op::Not {
            return false;
        }
        let Some(j) = self.next_in_line(n) else { return false };
        let (branch, at) = (self.items[j].i, self.items[j].pc);
        let when = match branch.op() {
            Some(Op::JumpIf) => true,
            Some(Op::JumpIfNot) => false,
            _ => return false,
        };
        let Some(t) = branch.target(at).filter(|_| branch.a() == i.a()) else { return false };
        if !self.unread(i.a(), &[self.at[t] as usize, j + 1], handlers) {
            return false;
        }
        let old = self.items[j].i;
        let new = match cmp {
            None => Insn {
                word: insn::ad(if when { Op::JumpIfNot } else { Op::JumpIf } as u8, i.b() as u8, 0),
                aux: 0,
                aux2: 0,
                len: 1,
            },
            Some(cmp) => {
                let op = match cmp {
                    CmpOp::Eq => Op::JumpIfEq,
                    CmpOp::Ne => Op::JumpIfNe,
                    CmpOp::Lt => Op::JumpIfLt,
                    CmpOp::Le => Op::JumpIfLe,
                    CmpOp::Gt => Op::JumpIfGt,
                    CmpOp::Ge => Op::JumpIfGe,
                };
                Insn {
                    word: insn::ad(op as u8, i.b() as u8, 0),
                    aux: i.c() as u32 | if when { 0 } else { CMP_NEGATE },
                    aux2: 0,
                    len: 2,
                }
            }
        };
        self.items[j].i = new;
        if !self.aim(j, t) {
            self.items[j].i = old;
            return false;
        }
        debug_assert!(!self.target[at] && pc < at);
        self.items[n].act = Act::Drop;
        true
    }

    /// `R(t) = R(x)`: what reads `R(t)` reads `R(x)`.
    fn forward_copy(&mut self, n: usize, temps: usize, handlers: &[usize]) -> bool {
        let i = self.items[n].i;
        if !self.keeps(n) || i.op() != Some(Op::Move) || i.a() < temps {
            return false;
        }
        let (t, x) = (i.a(), i.b());
        if t == x {
            self.items[n].act = Act::Drop;
            return true;
        }
        let mut edits: Vec<(usize, Insn)> = Vec::new();
        let mut k = n;
        for _ in 0..REACH {
            // Where control goes once the copy is of no more use.
            let Some(next) = self.next_in_line(k) else { break };
            let it = &self.items[next];
            let words = &self.code[it.pc..it.pc + it.len];
            if reads::<L>(&it.i, words, t) {
                match reading::<L>(&it.i, words, t, x) {
                    Some(new) => edits.push((next, new)),
                    None => return false,
                }
            }
            let w = writes::<L>(&it.i);
            k = next;
            let ends = it.i.op().is_none_or(|op| {
                op.has(crate::bytecode::op::flags::JUMP) || op.has(crate::bytecode::op::flags::TERM)
            });
            if w.has(x) || w.has(t) || ends && !edits.is_empty() {
                break;
            }
        }
        let after: Vec<usize> = if k == n {
            vec![n + 1]
        } else if writes::<L>(&self.items[k].i).has(t) && has_result::<L>(&self.items[k].i) {
            Vec::new()
        } else {
            let mut to = Vec::new();
            successors::<L>(&self.items[k], |pc| to.push(self.at[pc] as usize));
            to
        };
        if !self.unread(t, &after, handlers) {
            return false;
        }
        for (k, i) in edits {
            self.set(k, i);
        }
        self.items[n].act = Act::Drop;
        true
    }

    /// A result in `R(t)` that only the copy after it reads goes where the copy puts it.
    fn retarget_result(&mut self, n: usize, temps: usize, handlers: &[usize]) -> bool {
        let i = self.items[n].i;
        if !self.keeps(n) || i.a() < temps || !has_result::<L>(&i) {
            return false;
        }
        let Some(m) = self.next_in_line(n) else { return false };
        let copy = self.items[m].i;
        if copy.op() != Some(Op::Move) || copy.b() != i.a() || copy.a() == i.a() {
            return false;
        }
        if !self.unread(i.a(), &[m + 1], handlers) {
            return false;
        }
        self.set(n, with_a(i, copy.a()));
        self.items[m].act = Act::Drop;
        true
    }

    /// Whether nothing reads `R(r)` from the items `from` on.
    fn unread(&self, r: usize, from: &[usize], handlers: &[usize]) -> bool {
        self.dead_from(r, from.iter().chain(handlers).copied().collect())
    }
}
