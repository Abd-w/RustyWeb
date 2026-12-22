//! What the translator knows about the registers where it stands: the tag a slot holds and the
//! value of its payload. Every write still goes to the slot, so native code can leave anywhere.
use super::*;

/// The payload of a slot, as memory of `kind` reads it.
#[derive(Clone, Copy, PartialEq)]
pub(super) struct Held {
    pub v: V,
    pub kind: MemKind,
    /// A pointer proven not to be null.
    pub nonnull: bool,
}

#[derive(Clone)]
pub(super) struct Facts {
    pub tags: Vec<Option<u8>>,
    pub held: Vec<Option<Held>>,
}

impl Facts {
    pub fn new(n: usize) -> Facts {
        Facts { tags: vec![None; n], held: vec![None; n] }
    }

    pub fn clear(&mut self) {
        self.tags.fill(None);
        self.held.fill(None);
    }

    pub fn forget(&mut self, r: usize) {
        if let (Some(t), Some(h)) = (self.tags.get_mut(r), self.held.get_mut(r)) {
            (*t, *h) = (None, None);
        }
    }

    /// Keep what `other` agrees with.
    fn meet(&mut self, other: &Facts) {
        for r in 0..self.tags.len() {
            // A payload means nothing under another tag.
            self.held[r] = match (self.held[r], other.held[r]) {
                (Some(a), Some(b)) if a.v == b.v && a.kind == b.kind && self.tags[r] == other.tags[r] => {
                    Some(Held { nonnull: a.nonnull && b.nonnull, ..a })
                }
                _ => None,
            };
            if self.tags[r] != other.tags[r] {
                self.tags[r] = None;
            }
        }
    }
}

/// The registers `insn` may write, as `(first, count)`s; `None` for any.
fn written<L: Lang>(insn: &Insn) -> Option<[(usize, usize); 2]> {
    let a = insn.a();
    let one = |r: usize| [(r, 1), (0, 0)];
    let Some(op) = insn.op() else {
        let range = |w: Option<(u8, u8)>| w.map_or((0, 0), |(f, c)| (f as usize, c as usize));
        return Some(match L::jit_ext(insn) {
            ExtJit::Deopt => return None,
            ExtJit::Call { writes, .. } | ExtJit::Leaf { writes, .. } | ExtJit::LeafBranch { writes, .. }
            | ExtJit::State { writes }
            | ExtJit::LeafRead { writes, .. } => [range(writes), (0, 0)],
            ExtJit::Pass { reg, writes, .. } => [range(writes), (reg as usize, 1)],
            ExtJit::Clear { reg, .. } | ExtJit::Store { reg, .. } => one(reg as usize),
            ExtJit::Int32 { dst, .. } | ExtJit::Equal { dst, .. } | ExtJit::Int64 { dst, .. } | ExtJit::Move { dst, .. }
            | ExtJit::ToNum { dst, .. } | ExtJit::I32 { dst, .. } => one(dst as usize),
        });
    };
    Some(match op {
        // What a handler writes when it is entered is the language's: `Lang::jit_outside_writes`.
        Op::Return | Op::PushHandler | Op::PopHandler | Op::Nop | Op::Jump | Op::JumpBack | Op::JumpX | Op::JumpIf | Op::JumpIfNot | Op::JumpIfEq | Op::JumpIfNe
        | Op::JumpIfLt | Op::JumpIfLe | Op::JumpIfGt | Op::JumpIfGe => [(0, 0); 2],
        Op::Move | Op::LoadK | Op::LoadKX | Op::LoadInt | Op::LoadBool | Op::Not | Op::Neg | Op::Eq | Op::Ne | Op::Lt
        | Op::Le | Op::Gt | Op::Ge | Op::Add | Op::Sub | Op::Mul | Op::Div | Op::IDiv | Op::Mod | Op::Pow | Op::AddK
        | Op::SubK | Op::MulK | Op::DivK | Op::IDivK | Op::ModK | Op::PowK | Op::AddI32 | Op::SubI32 | Op::MulI32
        | Op::DivI32 | Op::RemI32 | Op::AddI64 | Op::SubI64 | Op::MulI64 | Op::DivI64 | Op::RemI64 | Op::AddF32
        | Op::SubF32 | Op::MulF32 | Op::DivF32 | Op::RemF32 | Op::AddF64 | Op::SubF64 | Op::MulF64 | Op::DivF64
        | Op::RemF64 => one(a),
        Op::LoadNil => [(a, insn.b() + 1), (0, 0)],
        // The window of a call goes to the callee.
        Op::Call => [(a, usize::MAX / 2), (0, 0)],
        _ => return None,
    })
}

/// The registers that never hold a counted handle: no instruction of `p` puts one there.
pub(in crate::bytecode) fn plain_regs<L: Lang>(lang: &L, p: &Proto<L>) -> Vec<bool> {
    let n = p.max_stack as usize;
    let counted = || vec![false; n];
    if !L::JIT_FACTS || p.vararg || p.bind {
        return counted();
    }
    let mut plain = vec![true; n];
    plain[..(p.nparams as usize).min(n)].fill(false);
    for r in lang.jit_outside_writes(p) {
        if let Some(x) = plain.get_mut(r as usize) {
            *x = false;
        }
    }
    let trivial = |k: usize| p.consts.get(k).is_some_and(L::trivial);
    let mut moves = Vec::new();
    for (_, i) in p.insns() {
        let Some(mut w) = written::<L>(&i) else { return counted() };
        match i.op() {
            Some(Op::LoadNil | Op::LoadInt | Op::LoadBool) => continue,
            Some(Op::LoadK) if trivial(i.du()) => continue,
            Some(Op::LoadKX) if trivial(i.aux as usize) => continue,
            Some(Op::Move) => {
                moves.push((i.a(), i.b()));
                continue;
            }
            // What the callee leaves behind its results is nil.
            Some(Op::Call) if i.c() != 0 => w[0].1 = i.c() - 1,
            _ if lang.jit_plain(&i) => continue,
            _ => {}
        }
        for (first, count) in w {
            let end = first.saturating_add(count).min(n);
            plain[first.min(end)..end].fill(false);
        }
    }
    while let Some(&(a, _)) = moves.iter().find(|&&(a, b)| plain[a] && !plain[b]) {
        plain[a] = false;
    }
    plain
}

impl<L: Lang> Tr<'_, '_, L> {
    /// Whether instruction `k` may write register `r`.
    pub(super) fn may_write(&self, k: usize, r: usize) -> bool {
        written::<L>(&self.an.insns[k].1).is_none_or(|w| w.iter().any(|&(f, n)| r >= f && r - f < n))
    }

    /// Instruction `k` ran without saying what it did to the registers.
    pub(super) fn forget_writes(&mut self, k: usize) {
        match written::<L>(&self.an.insns[k].1).filter(|_| L::JIT_FACTS) {
            Some(w) => {
                for (first, count) in w {
                    for r in first..first.saturating_add(count).min(self.n()) {
                        self.facts.forget(r);
                    }
                }
            }
            None => self.facts.clear(),
        }
    }

    /// Whether instruction `k` may continue elsewhere than at the next one.
    pub(super) fn may_jump(&self, k: usize) -> bool {
        let (pc, i) = self.an.insns[k];
        let (next, _) = analyze::flow(self.p, pc, &i);
        next.len() > 1 || next.first().is_some_and(|&t| t != pc + i.len as usize)
    }

    /// The instructions a later one continues at.
    pub(super) fn back_targets(p: &Proto<L>, an: &Analysis) -> Vec<bool> {
        let mut back = vec![!L::JIT_FACTS; an.insns.len()];
        for (pc, i) in &an.insns {
            for t in analyze::flow(p, *pc, i).0 {
                if t <= *pc {
                    back[an.index(t)] = true;
                }
            }
        }
        back
    }

    /// Native code continues at instruction `k` with what is known here.
    pub(super) fn edge(&mut self, k: usize) {
        if !self.back[k] {
            match &mut self.incoming[k] {
                Some(f) => f.meet(&self.facts),
                none => *none = Some(Box::new(self.facts.clone())),
            }
        }
    }

    /// What every way to leader `k` agrees on.
    pub(super) fn enter(&mut self, k: usize) {
        match self.incoming[k].take().filter(|_| !self.back[k]) {
            Some(f) => self.facts = *f,
            None => self.facts.clear(),
        }
    }

    /// The payload of `r` when it is known as `kind`.
    pub(super) fn held(&self, r: usize, kind: MemKind) -> Option<V> {
        self.facts.held[r].filter(|h| h.kind == kind && L::JIT_FACTS).map(|h| h.v)
    }

    pub(super) fn hold(&mut self, r: usize, v: V, kind: MemKind, nonnull: bool) {
        self.facts.held[r] = Some(Held { v, kind, nonnull });
    }

    /// How the payload of a trivial value of `tag` is read.
    pub(super) fn payload_kind(tag: u8) -> MemKind {
        if L::JIT_I32 == Some(tag) {
            MemKind::I32
        } else if L::JIT_F32 == Some(tag) {
            MemKind::F32
        } else {
            MemKind::I64
        }
    }

    /// Load trivial constant `k` into boxed register `r`.
    pub(super) fn load_trivial(&mut self, r: usize, k: usize) {
        if self.aot {
            self.copy_boxed(r, Src::Const(k));
            return;
        }
        let value: *const u8 = std::ptr::from_ref(&self.p.consts[k]).cast();
        // SAFETY: a `VmValue` has its tag at byte zero and its payload behind it; all of it is
        // initialized for the kinds read here. The constants outlive the translation.
        let (tag, kind, v) = unsafe {
            let tag = *value;
            let at = value.add(PAYLOAD as usize);
            let v = match Self::payload_kind(tag) {
                MemKind::I32 => Some((MemKind::I32, self.i32c(at.cast::<i32>().read() as i64))),
                MemKind::F32 => Some((MemKind::F32, self.fb.f32const_bits(at.cast::<u32>().read()))),
                _ => None,
            };
            (tag, v.map(|v| v.0), v.map(|v| v.1))
        };
        match (kind, v) {
            (Some(kind), Some(v)) => self.memory_result(r as u8, tag, kind, v),
            _ => {
                self.copy_boxed(r, Src::Const(k));
                self.facts.forget(r);
                self.facts.tags[r] = Some(tag);
            }
        }
        self.keep_tags = true;
    }

    /// `R(a) = R(b)` for a source whose tag is known and which needs no count.
    pub(super) fn move_trivial(&mut self, a: usize, b: usize) {
        let held = self.facts.held[b];
        match self.facts.tags[b].filter(|_| L::JIT_FACTS) {
            Some(tag) if a != b && tag != <L::Value as VmValue>::BOOL_TAG => {
                let (kind, v) = match held {
                    Some(h) => (h.kind, h.v),
                    None => {
                        let kind = Self::payload_kind(tag);
                        let s = self.slots();
                        let v = self.fb.load(kind, s, Self::roff(b) + PAYLOAD);
                        self.hold(b, v, kind, false);
                        (kind, v)
                    }
                };
                self.memory_result(a as u8, tag, kind, v);
                self.facts.held[a] = self.facts.held[b];
            }
            _ => {
                self.copy_boxed(a, Src::Reg(b));
                (self.facts.tags[a], self.facts.held[a]) = (self.facts.tags[b], held);
            }
        }
    }
}
