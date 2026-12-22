//! What the translator needs to know about a prototype before emitting IR: its instructions and
//! basic blocks, the loop headers (OSR entries), register liveness under the interpreter's
//! semantics (what an exit must leave correct), and one kind per register (numbers and booleans
//! live unboxed, everything else in its slot).

use super::{ExtJit, Int32Op, JitSpec};
use crate::bytecode::insn::Insn;
use crate::bytecode::op::{flags, Op, RegType, CAPTURE_REG};
use crate::bytecode::{Lang, Proto};
use crate::value::VmValue;

/// How a register is kept in native code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Not written anywhere (yet, during the fixpoint).
    Undef,
    Num,
    /// An integer (`JitSpec::int_tag`, or a number kept as one: `JitSpec::num_ints`).
    Int,
    Bool,
    /// In its slot.
    Boxed,
}

impl Kind {
    /// `mix`: an integer is a number (`JitSpec::num_ints`), so the two meet as a number.
    fn join(self, o: Kind, mix: bool) -> Kind {
        match (self, o) {
            (Kind::Undef, k) | (k, Kind::Undef) => k,
            (a, b) if a == b => a,
            (Kind::Int, Kind::Num) | (Kind::Num, Kind::Int) if mix => Kind::Num,
            _ => Kind::Boxed,
        }
    }
}

/// A set of registers.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) struct RegSet([u64; 4]);

impl RegSet {
    pub(crate) fn from_bits(bits: [u64; 4]) -> RegSet {
        RegSet(bits)
    }
    pub(crate) fn all(n: usize) -> RegSet {
        let mut s = RegSet::default();
        s.range(0, n);
        s
    }
    fn from_one(r: usize) -> RegSet {
        let mut s = RegSet::default();
        s.insert(r);
        s
    }
    fn count(&self) -> u32 {
        self.0.iter().map(|w| w.count_ones()).sum()
    }
    pub(crate) fn insert(&mut self, r: usize) {
        if r < 256 {
            self.0[r / 64] |= 1 << (r % 64);
        }
    }
    /// Insert `lo..hi`.
    fn range(&mut self, lo: usize, hi: usize) {
        for r in lo..hi.min(256) {
            self.insert(r);
        }
    }
    pub(crate) fn contains(&self, r: usize) -> bool {
        r < 256 && self.0[r / 64] >> (r % 64) & 1 != 0
    }
    fn intersect(&self, o: &RegSet) -> RegSet {
        RegSet([self.0[0] & o.0[0], self.0[1] & o.0[1], self.0[2] & o.0[2], self.0[3] & o.0[3]])
    }
    pub(crate) fn minus(&self, o: &RegSet) -> RegSet {
        RegSet([
            self.0[0] & !o.0[0],
            self.0[1] & !o.0[1],
            self.0[2] & !o.0[2],
            self.0[3] & !o.0[3],
        ])
    }
    pub(crate) fn union(&self, o: &RegSet) -> RegSet {
        RegSet([
            self.0[0] | o.0[0],
            self.0[1] | o.0[1],
            self.0[2] | o.0[2],
            self.0[3] | o.0[3],
        ])
    }
    pub(crate) fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        (0..256).filter(|&r| self.contains(r))
    }
}

/// The kind of a value (for entry hints and entry-failure checks).
pub(crate) fn kind_of<L: Lang>(spec: &JitSpec, v: &L::Value) -> Kind {
    // SAFETY: every value starts with its tag byte (the layout contract).
    let tag = unsafe { *(v as *const L::Value as *const u8) };
    if tag == spec.num_tag {
        Kind::Num
    } else if spec.int_tag == Some(tag) {
        Kind::Int
    } else if tag == <L::Value as VmValue>::BOOL_TAG {
        Kind::Bool
    } else {
        Kind::Boxed
    }
}

/// Whether `v` is what a register of kind `kind` holds at an entry.
pub(crate) fn holds<L: Lang>(spec: &JitSpec, v: &L::Value, kind: Kind) -> bool {
    if kind == Kind::Int && spec.num_ints {
        return L::num(v).is_some_and(|x| super::num_int(x).is_some());
    }
    kind_of::<L>(spec, v) == kind
}

/// Registers whose values feed an index or an [`ExtJit::Int32`], directly or through integer
/// arithmetic: the ones worth entering as integers (`JitSpec::num_ints`). A product of two
/// registers is not followed: it stays a float multiplication ([`arith_int`]).
fn int_wanted<L: Lang>(insns: &[(usize, Insn)]) -> RegSet {
    let mut want = RegSet::default();
    for (_, i) in insns {
        match i.op() {
            Some(Op::GetIndex | Op::SetIndex) => want.insert(i.c()),
            Some(_) => {}
            None => {
                if let ExtJit::Int32 { x, y, .. } = L::jit_ext(i) {
                    want.insert(x as usize);
                    want.insert(y as usize);
                }
            }
        }
    }
    loop {
        let before = want;
        for (_, i) in insns {
            let Some(op) = i.op() else { continue };
            if !want.contains(i.a()) {
                continue;
            }
            match op {
                Op::Move | Op::Neg | Op::AddK | Op::SubK | Op::MulK => want.insert(i.b()),
                Op::Add | Op::Sub => {
                    want.insert(i.b());
                    want.insert(i.c());
                }
                _ => {}
            }
        }
        if want == before {
            return want;
        }
    }
}

/// Whether arithmetic op `insn` at `pc` takes the inline numeric path (operand guards, a number
/// result): not widened, no boolean operand, a numeric constant. Without `speculate` only operands
/// known to be numbers qualify (no guard can fail).
pub(crate) fn arith_numeric<L: Lang>(p: &Proto<L>, spec: &JitSpec, insn: &Insn, kinds: &[Kind], widened: bool, speculate: bool, ints: bool) -> bool {
    let Some(op) = insn.op() else { return false };
    let num_ok = |k: Kind| k != Kind::Bool && (k != Kind::Int || spec.num_ints) && (speculate || k != Kind::Boxed);
    if widened || ints || !num_ok(kinds[insn.b()]) {
        return false;
    }
    if op == Op::Neg {
        return true;
    }
    if is_k(op) {
        L::num(&p.consts[insn.c()]).is_some()
    } else {
        num_ok(kinds[insn.c()])
    }
}

/// Arithmetic pcs whose register operands all hold integers in `regs` (the frame's values when
/// the compile starts) or that say so themselves: they speculate on integers rather than numbers
/// from the start.
pub(crate) fn int_seeds<L: Lang>(p: &Proto<L>, spec: &JitSpec, regs: &[L::Value]) -> Vec<u32> {
    if !L::HAS_INT || spec.int_tag.is_none() {
        return Vec::new();
    }
    let int_at = |r: usize| regs.get(r).is_some_and(|v| L::int(v).is_some());
    p.insns()
        .filter(|(_, i)| match i.op().map(Op::untyped) {
            Some(op) if i.op().and_then(Op::reg_type) == Some(RegType::I64) => spec.int_op(op),
            Some(Op::ForNPrep | Op::ForNLoop) => int_at(i.a()) && int_at(i.a() + 1),
            Some(op) if !spec.int_op(op) => false,
            Some(op) if is_k(op) => int_at(i.b()) && L::int(&p.consts[i.c()]).is_some(),
            Some(_) => int_at(i.b()) && int_at(i.c()),
            None => false,
        })
        .map(|(pc, _)| pc as u32)
        .collect()
}

/// Whether arithmetic op `insn` at `pc` takes the inline integer path (overflow checked, an
/// integer result): `Add`, `Sub`, `Mul` or `Neg` of integer registers and constants. With
/// `ints` (integer feedback for the pc) boxed operands count too, guarded to hold integers.
/// `nums`: the pc's integers left their range before (`JitSpec::num_ints`). Numbers kept as
/// integers multiply as floats unless one factor is a constant: the float product needs no
/// range or negative-zero check, the integer one needs both.
pub(crate) fn arith_int<L: Lang>(p: &Proto<L>, spec: &JitSpec, insn: &Insn, kinds: &[Kind], widened: bool, ints: bool, nums: bool) -> bool {
    let Some(op) = insn.op() else { return false };
    let int_ok = |k: Kind| k == Kind::Int || (ints && k == Kind::Boxed);
    if widened || nums || !(spec.int_tag.is_some() || spec.num_ints) || !int_ok(kinds[insn.b()]) {
        return false;
    }
    match op {
        Op::Neg => true,
        Op::Mul if spec.int_tag.is_none() => false,
        Op::Add | Op::Sub | Op::Mul => int_ok(kinds[insn.c()]),
        Op::AddK | Op::SubK | Op::MulK => int_const::<L>(spec, &p.consts[insn.c()]).is_some(),
        _ if !spec.int_op(op) => false,
        _ if is_k(op) => int_const::<L>(spec, &p.consts[insn.c()]).is_some(),
        _ => int_ok(kinds[insn.c()]),
    }
}

/// Whether the interpreter saw the read `insn` at `pc` (a `GetIndex` or `GetField`) produce
/// something other than a number (`Lang::KIND_FEEDBACK`): such a read is not speculated on.
fn read_mixed<L: Lang>(p: &Proto<L>, pc: usize, insn: &Insn) -> bool {
    L::KIND_FEEDBACK && p.jit.feedback(pc + insn.len as usize - 1) & super::FB_OTHER != 0
}

/// Whether the interpreter saw the read `insn` at `pc` produce numbers and nothing else: such a
/// read is speculated on whatever consumes it (a value kept in a variable across a loop, say).
fn read_numbers<L: Lang>(p: &Proto<L>, pc: usize, insn: &Insn) -> bool {
    L::KIND_FEEDBACK && p.jit.feedback(pc + insn.len as usize - 1) == super::FB_NUM
}

/// The integer `v` holds, if the JIT keeps integers unboxed.
pub(crate) fn int_const<L: Lang>(spec: &JitSpec, v: &L::Value) -> Option<i64> {
    if L::HAS_INT && spec.int_tag.is_some() {
        L::int(v)
    } else if spec.num_ints {
        L::num(v).and_then(super::num_int)
    } else {
        None
    }
}

pub(crate) fn is_k(op: Op) -> bool {
    matches!(op, Op::AddK | Op::SubK | Op::MulK | Op::DivK | Op::IDivK | Op::ModK | Op::PowK)
}

/// A value comparison producing an unboxed boolean: both operands are unboxed numbers (of one
/// kind, unless integers are numbers: `JitSpec::num_ints`).
pub(crate) fn cmp_unboxed(spec: &JitSpec, insn: &Insn, kinds: &[Kind]) -> bool {
    let (x, y) = (kinds[insn.b()], kinds[insn.c()]);
    (x == y || spec.num_ints) && matches!(x, Kind::Num | Kind::Int) && matches!(y, Kind::Num | Kind::Int)
}

pub(crate) struct Analysis {
    /// Every instruction, in order.
    pub insns: Vec<(usize, Insn)>,
    /// Instruction index by pc (`u32::MAX` inside an instruction).
    pub at: Vec<u32>,
    /// Reachable in native code from an entry.
    pub reachable: Vec<bool>,
    /// Starts a basic block.
    pub leader: Vec<bool>,
    /// Loop headers (OSR entries), by pc.
    pub headers: Vec<usize>,
    /// Registers live before each instruction (interpreter semantics).
    pub live_in: Vec<RegSet>,
    /// Unboxed kinds before each instruction (`[Num, Int, Bool]`): of its live registers, or of
    /// every register when `global`.
    pub kin: Vec<[RegSet; 3]>,
    /// Registers each instruction writes, and the unboxed kinds of those writes.
    pub defs: Vec<RegSet>,
    pub kdef: Vec<[RegSet; 3]>,
    /// Slots that may hold a value with drop glue before each instruction (an unboxed write
    /// then releases it first, so the slot of a live unboxed register is always trivial).
    pub dirty: Vec<RegSet>,
    /// Per entry (pc 0, then `headers`): registers released and set to nil before jumping in.
    pub entry_drop: Vec<RegSet>,
    /// The unboxed kinds each register takes anywhere (`[Num, Int, Bool]`).
    pub var_kinds: [RegSet; 3],
    /// One kind per register for the whole function (a prototype with handlers: a throw may
    /// land where liveness does not say which value is needed).
    pub global: bool,
    /// Per instruction, what its integer arithmetic on numbers (`JitSpec::num_ints`) cannot do:
    /// [`INT_IN_RANGE`], [`INT_NO_NEG_ZERO`].
    pub int_safe: Vec<u8>,
    /// Per entry (pc 0, then `headers`), the bounds of each integer register live there
    /// (`JitSpec::num_ints`): what its entry guard lets in.
    pub entry_ints: Vec<Vec<(u8, (i64, i64))>>,
    /// Per instruction, the integer registers it reads that hold one known value.
    pub int_consts: Vec<Vec<(u8, i64)>>,
    /// Per instruction: an [`ExtJit::Move`] whose source no path reaches holding a denied tag
    /// (see [`checked_moves_proven`]), so it needs no check.
    pub move_init: Vec<bool>,
    /// Per entry (pc 0, then `headers`): the boxed registers live there that a checked move
    /// reads, as `(register, denied tags)`; a loop entry fails when one holds a denied tag,
    /// which lets [`checked_moves_proven`] take them as initialized.
    pub entry_holes: Vec<Vec<(u8, u64)>>,
}

/// The result stays an integer a number holds exactly, whatever the operands.
pub(crate) const INT_IN_RANGE: u8 = 1;
/// The result is never negative zero.
pub(crate) const INT_NO_NEG_ZERO: u8 = 2;

/// Inclusive bounds of an integer.
type Range = (i64, i64);
/// Every integer a register holds (`JitSpec::num_ints`).
const INT_FULL: Range = (-(1 << 53), 1 << 53);
const INT32: Range = (i32::MIN as i64, i32::MAX as i64);

/// The bounds of an [`ExtJit::Int32`] result from its operands' (`None`: any number).
fn int32_range(op: Int32Op, x: Option<Range>, y: Option<Range>) -> Range {
    // Operands ToInt32 leaves as they are.
    let keep = |r: Option<Range>| r.filter(|&(lo, hi)| lo >= INT32.0 && hi <= INT32.1);
    let (x, y) = (keep(x), keep(y));
    let pos = |r: Option<Range>| r.filter(|&(lo, _)| lo >= 0).map(|(_, hi)| hi);
    let shift = y.filter(|&(lo, hi)| lo == hi).map(|(s, _)| (s & 31) as u32);
    match op {
        Int32Op::And => match (pos(x), pos(y)) {
            (Some(a), Some(b)) => (0, a.min(b)),
            (Some(a), None) | (None, Some(a)) => (0, a),
            _ => INT32,
        },
        Int32Op::Or | Int32Op::Xor => match (pos(x), pos(y)) {
            (Some(a), Some(b)) => (0, ((1i64 << (64 - (a | b).leading_zeros())) - 1).max(0)),
            _ => INT32,
        },
        Int32Op::Shl => match (pos(x), shift) {
            (Some(a), Some(s)) if a << s <= INT32.1 => (0, a << s),
            _ => INT32,
        },
        Int32Op::Shr => {
            let (lo, hi) = x.unwrap_or(INT32);
            match shift {
                Some(s) => (lo >> s, hi >> s),
                None => (lo.min(0), hi.max(0)),
            }
        }
        Int32Op::UShr => match (pos(x), shift) {
            (Some(a), Some(s)) => (0, a >> s),
            (Some(a), None) => (0, a),
            (None, Some(s)) => (0, (u32::MAX >> s) as i64),
            (None, None) => (0, u32::MAX as i64),
        },
    }
}

/// The bounds of `x op y` (`Add`, `Sub`, `Mul` and their constant forms) or of `-x`.
fn arith_range(op: Op, x: Range, y: Range) -> (i128, i128) {
    let (xl, xh, yl, yh) = (x.0 as i128, x.1 as i128, y.0 as i128, y.1 as i128);
    match op {
        Op::Neg => (-xh, -xl),
        Op::Add | Op::AddK => (xl + yl, xh + yh),
        Op::Sub | Op::SubK => (xl - yh, xh - yl),
        _ => {
            let p = [xl * yl, xl * yh, xh * yl, xh * yh];
            (p.into_iter().min().unwrap_or(0), p.into_iter().max().unwrap_or(0))
        }
    }
}

const KINDS: [Kind; 3] = [Kind::Num, Kind::Int, Kind::Bool];

fn kind_index(k: Kind) -> Option<usize> {
    match k {
        Kind::Num => Some(0),
        Kind::Int => Some(1),
        Kind::Bool => Some(2),
        _ => None,
    }
}

fn kind_in_sets(s: &[RegSet; 3], r: usize) -> Kind {
    for (i, set) in s.iter().enumerate() {
        if set.contains(r) {
            return KINDS[i];
        }
    }
    Kind::Boxed
}

impl Analysis {
    pub(crate) fn index(&self, pc: usize) -> usize {
        self.at[pc] as usize
    }
    /// The kind of register `r` before instruction `k` (`Boxed` when dead there).
    pub(crate) fn kind_in(&self, k: usize, r: usize) -> Kind {
        kind_in_sets(&self.kin[k], r)
    }
    /// The kind instruction `k` writes register `r` as.
    pub(crate) fn kind_def(&self, k: usize, r: usize) -> Kind {
        kind_in_sets(&self.kdef[k], r)
    }
    /// The unboxed registers (and kinds) an exit before instruction `k` writes back.
    pub(crate) fn sig_in(&self, k: usize) -> Vec<(u8, Kind)> {
        let mut v = Vec::new();
        for (i, set) in self.kin[k].iter().enumerate() {
            v.extend(set.iter().map(|r| (r as u8, KINDS[i])));
        }
        v.sort_unstable_by_key(|e| e.0);
        v
    }
    /// The same for an exit after instruction `k` completed, at `next`.
    pub(crate) fn sig_after(&self, k: usize, next: usize) -> Vec<(u8, Kind)> {
        let live = if self.global {
            RegSet::all(256)
        } else {
            match self.at.get(next) {
                Some(&nk) if nk != u32::MAX => self.live_in[nk as usize],
                _ => RegSet::default(),
            }
        };
        let mut v = Vec::new();
        for r in live.iter() {
            let kd = if self.defs[k].contains(r) { self.kind_def(k, r) } else { self.kind_in(k, r) };
            if kd != Kind::Boxed {
                v.push((r as u8, kd));
            }
        }
        v
    }
}

/// Union-find over value ids.
struct Webs(Vec<u32>);

impl Webs {
    fn find(&mut self, mut x: u32) -> u32 {
        while self.0[x as usize] != x {
            let p = self.0[x as usize];
            self.0[x as usize] = self.0[p as usize];
            x = p;
        }
        x
    }
    fn union(&mut self, a: u32, b: u32) {
        let (a, b) = (self.find(a), self.find(b));
        if a != b {
            self.0[a.max(b) as usize] = a.min(b);
        }
    }
}

const NONE: u32 = u32::MAX;

/// Rank of `r` among the members of `s` (its index in iteration order).
fn rank(s: &RegSet, r: usize) -> u32 {
    let w = r / 64;
    let mut n = 0;
    for i in 0..w {
        n += s.0[i].count_ones();
    }
    n + (s.0[w] & ((1u64 << (r % 64)) - 1)).count_ones()
}

/// Successors of the instruction at `pc` as the interpreter runs it (handlers aside), and
/// whether native code exits at it instead.
pub(super) fn flow<L: Lang>(p: &Proto<L>, pc: usize, insn: &Insn) -> (Vec<usize>, bool) {
    let next = pc + insn.len as usize;
    let Some(op) = insn.op() else {
        return match L::jit_ext(insn) {
            ExtJit::Deopt => (vec![next], true),
            ExtJit::Call { branch, .. } => {
                let mut s = vec![next];
                s.extend(branch);
                (s, false)
            }
            ExtJit::LeafBranch { branch, .. } => (vec![next, branch], false),
            ExtJit::Int32 { .. }
            | ExtJit::Equal { .. }
            | ExtJit::Pass { .. }
            | ExtJit::Clear { .. }
            | ExtJit::Leaf { .. }
            | ExtJit::State { .. }
            | ExtJit::LeafRead { .. }
            | ExtJit::Int64 { .. }
            | ExtJit::ToNum { .. }
            | ExtJit::Move { .. }
            | ExtJit::Store { .. }
            | ExtJit::I32 { .. } => (vec![next], false),
        };
    };
    let target = insn.target(pc);
    let succ = match op {
        Op::NewClosure => vec![next + p.protos[insn.du()].nupvals as usize],
        Op::Jump | Op::JumpBack | Op::JumpX | Op::LoadBool | Op::ForGenPrep => vec![target.unwrap_or(next)],
        Op::TailCall | Op::Return => vec![],
        Op::PushHandler => vec![next],
        _ if op.has(flags::JUMP) => vec![next, target.unwrap_or(next)],
        _ => vec![next],
    };
    let exits = matches!(op, Op::TailCall | Op::Return | Op::Varargs | Op::Yield);
    (succ, exits)
}

/// Whether every iteration of the loop headed at `h` passes an instruction where native code
/// exits (straight-line from the header: no branch before it skips it within the loop).
pub(crate) fn exits_each_iteration<L: Lang>(p: &Proto<L>, an: &Analysis, h: usize) -> bool {
    let Some(back) = an
        .insns
        .iter()
        .filter(|(pc, i)| i.op().is_some_and(|op| op.has(flags::BACK)) && i.target(*pc) == Some(h))
        .map(|(pc, _)| *pc)
        .max()
    else {
        return false;
    };
    for (pc, i) in an.insns.iter().filter(|(pc, _)| (h..=back).contains(pc)) {
        let (succ, exits) = flow(p, *pc, i);
        if exits {
            return true;
        }
        let next = pc + i.len as usize;
        if succ.iter().any(|&s| s != next && s > *pc && s <= back) {
            return false;
        }
    }
    false
}

/// The last backedge to loop header `h`.
pub(crate) fn loop_back(an: &Analysis, h: usize) -> Option<usize> {
    an.insns
        .iter()
        .filter(|(pc, i)| i.op().is_some_and(|op| op.has(flags::BACK)) && i.target(*pc) == Some(h))
        .map(|(pc, _)| *pc)
        .max()
}

/// Registers an instruction reads and those it surely overwrites (interpreter semantics, with
/// unknowns read rather than written).
fn use_kill<L: Lang>(p: &Proto<L>, insn: &Insn, n: usize) -> (RegSet, RegSet) {
    let (mut u, k) = op_use_kill(p, insn, n);
    if L::JIT_FRAME_VISIBLE && runs_code(insn) {
        u.range(0, L::jit_visible(p).min(n));
    }
    (u, k)
}

/// The instruction may run code that reads the frame ([`Lang::JIT_FRAME_VISIBLE`]).
fn runs_code(insn: &Insn) -> bool {
    !matches!(
        insn.op(),
        Some(
            Op::Nop
                | Op::Capture
                | Op::Jump
                | Op::JumpBack
                | Op::JumpX
                | Op::Move
                | Op::LoadNil
                | Op::LoadBool
                | Op::LoadInt
                | Op::LoadK
                | Op::LoadKX
                | Op::PushHandler
                | Op::PopHandler
                | Op::Return
        )
    )
}

fn op_use_kill<L: Lang>(p: &Proto<L>, insn: &Insn, n: usize) -> (RegSet, RegSet) {
    let mut u = RegSet::default();
    let mut k = RegSet::default();
    let Some(op) = insn.op() else {
        match L::jit_ext(insn) {
            ExtJit::ToNum { dst, src } | ExtJit::Move { dst, src, .. } => {
                u.insert(src as usize);
                k.insert(dst as usize);
                return (u, k);
            }
            ExtJit::Int32 { dst, x, y, .. }
            | ExtJit::Equal { dst, x, y, .. }
            | ExtJit::Int64 { dst, x, y, .. }
            | ExtJit::I32 { dst, x, y, .. } => {
                u.insert(x as usize);
                u.insert(y as usize);
                // The op writes its result or throws.
                k.insert(dst as usize);
                return (u, k);
            }
            ExtJit::LeafRead { writes: Some((first, count)), .. } => {
                k.range(first as usize, (first as usize + count as usize).min(n));
            }
            ExtJit::Clear { reg, .. } => {
                k.insert(reg as usize);
                return (u, k);
            }
            _ => {}
        }
        return match L::jit_ext_reads(p, insn) {
            Some(ranges) => {
                for (first, count) in ranges {
                    u.range(first as usize, (first as usize + count as usize).min(n));
                }
                (u, k)
            }
            None => (RegSet::all(n), k),
        };
    };
    let (a, b, c) = (insn.a(), insn.b(), insn.c());
    match op.untyped() {
        Op::Nop | Op::Capture | Op::Jump | Op::JumpBack | Op::JumpX | Op::PopHandler | Op::PushHandler => {}
        Op::Move => {
            u.insert(b);
            k.insert(a);
        }
        Op::LoadNil => k.range(a, a + b + 1),
        Op::LoadBool | Op::LoadInt | Op::LoadK | Op::LoadKX | Op::GetUpval | Op::GetUpvalCell | Op::GetGlobal => {
            k.insert(a)
        }
        Op::SetUpvalCell | Op::SetGlobal => u.insert(a),
        Op::NewCell | Op::GetCell | Op::GetField | Op::Neg | Op::Not | Op::Len => {
            u.insert(b);
            k.insert(a);
        }
        Op::SetCell => {
            u.insert(a);
            u.insert(b);
        }
        Op::NewClosure => {
            let child = &p.protos[insn.du()];
            for j in 0..child.nupvals as usize {
                let cw = p.code[insn_pc_after(insn) + j];
                if crate::bytecode::insn::a_of(cw) as u8 == CAPTURE_REG {
                    u.insert(crate::bytecode::insn::b_of(cw));
                }
            }
            k.insert(a);
        }
        Op::GetIndex => {
            u.insert(b);
            u.insert(c);
            k.insert(a);
        }
        Op::SetIndex => {
            u.insert(a);
            u.insert(b);
            u.insert(c);
        }
        Op::SetField => {
            u.insert(a);
            u.insert(b);
        }
        Op::Method => {
            u.insert(b);
            k.insert(a);
            k.insert(a + 1);
        }
        Op::Add | Op::Sub | Op::Mul | Op::Div | Op::IDiv | Op::Mod | Op::Pow | Op::Eq | Op::Ne | Op::Lt
        | Op::Le | Op::Gt | Op::Ge => {
            u.insert(b);
            u.insert(c);
            k.insert(a);
        }
        Op::AddK | Op::SubK | Op::MulK | Op::DivK | Op::IDivK | Op::ModK | Op::PowK => {
            u.insert(b);
            k.insert(a);
        }
        Op::Concat => {
            u.range(b, c + 1);
            k.insert(a);
        }
        Op::JumpIf | Op::JumpIfNot => u.insert(a),
        Op::JumpIfEq | Op::JumpIfNe | Op::JumpIfLt | Op::JumpIfLe | Op::JumpIfGt | Op::JumpIfGe => {
            u.insert(a);
            u.insert((insn.aux & 0xff) as usize);
        }
        Op::Call | Op::TailCall => {
            if L::CALL_RECEIVER && a > 0 {
                u.insert(a - 1);
            }
            if b == 0 {
                u.range(a, n);
            } else {
                u.range(a, a + b);
            }
            if op == Op::Call && c > 0 {
                k.range(a, a + c - 1);
            }
        }
        Op::Return | Op::Yield => {
            if b == 0 {
                u.range(a, n);
            } else {
                u.range(a, a + b - 1);
            }
            if op == Op::Yield && c > 0 {
                k.range(a, a + c - 1);
            }
        }
        Op::Varargs => {
            if b > 0 {
                k.range(a, a + b - 1);
            }
        }
        Op::ForNPrep | Op::ForNLoop | Op::ForGenPrep => u.range(a, a + 3),
        Op::ForGenCall => {
            u.range(a, a + 3);
            k.insert(a + 3);
        }
        Op::ForGenLoop => u.insert(a + 3),
        Op::MoveFrom => {
            u.insert(insn.aux as usize);
            k.insert(a);
        }
        Op::MoveTo => {
            u.insert(a);
            k.insert(insn.aux as usize);
        }
        _ => unreachable!("typed arithmetic maps to a core operation"),
    }
    (u, k)
}

/// The pc of a `NewClosure`.s first capture word, which [`analyze`] keeps in its `aux2` (a
/// `NewClosure` has no auxiliary words of its own).
fn insn_pc_after(insn: &Insn) -> usize {
    insn.aux2 as usize
}

/// The pc of the instruction consuming the value a `GetIndex` / `GetField` at `pc` leaves in
/// `R(A)` as a number: the first later instruction of its straight-line run that reads it
/// (following moves), when that is arithmetic, a numeric comparison or an int32 extension op. Such a read is speculated to
/// yield a number (an unboxed `Num` web); native code exits after the read when it does not.
pub(crate) fn num_reader<L: Lang>(p: &Proto<L>, pc: usize, insn: &Insn, n: usize) -> Option<usize> {
    let mut r = insn.a();
    let mut q = pc + insn.len as usize;
    for _ in 0..8 {
        let i = p.insn(q)?;
        let reads = uses(p, &i, n).contains(r);
        match i.op() {
            Some(Op::Move) if reads => r = i.a(),
            Some(op) if reads => {
                return matches!(
                    op,
                    Op::Add | Op::Sub | Op::Mul | Op::Div | Op::IDiv | Op::Mod | Op::Pow | Op::AddK | Op::SubK
                        | Op::MulK | Op::DivK | Op::IDivK | Op::ModK | Op::PowK | Op::Neg | Op::Lt | Op::Le | Op::Gt
                        | Op::Ge | Op::JumpIfLt | Op::JumpIfLe | Op::JumpIfGt | Op::JumpIfGe
                )
                .then_some(q);
            }
            Some(op) => {
                if i.a() == r || op.info().flags & (flags::JUMP | flags::TERM | flags::CALL) != 0 {
                    return None;
                }
            }
            None => {
                return match L::jit_ext(&i) {
                    ExtJit::Int32 { x, y, .. } => (x as usize == r || y as usize == r).then_some(q),
                    _ => None,
                };
            }
        }
        q += i.len as usize;
    }
    None
}

/// Registers an instruction itself reads, whether or not the code it may run reads the frame.
pub(crate) fn op_uses<L: Lang>(p: &Proto<L>, insn: &Insn, n: usize) -> RegSet {
    op_use_kill(p, insn, n).0
}

/// Registers an instruction reads (of an [`Analysis`]).
pub(crate) fn uses<L: Lang>(p: &Proto<L>, insn: &Insn, n: usize) -> RegSet {
    use_kill(p, insn, n).0
}

/// Whether an [`ExtJit::LeafBranch`] with this `idle` is known to do nothing.
pub(super) fn idles(idle: Option<(u8, u8)>, kinds: &[Kind]) -> bool {
    idle.is_some_and(|(x, y)| [x, y].iter().any(|&r| matches!(kinds.get(r as usize), Some(Kind::Num | Kind::Int))))
}

fn undecided(idle: (u8, u8), kinds: &[Kind]) -> bool {
    [idle.0, idle.1].iter().any(|&r| kinds.get(r as usize) == Some(&Kind::Undef))
}

/// Register writes of an instruction with their kinds, given the current kinds.
fn writes<L: Lang>(
    p: &Proto<L>,
    pc: usize,
    insn: &Insn,
    spec: &JitSpec,
    kinds: &[Kind],
    widen: &[u32],
    ints: &[u32],
    nums: &[u32],
    speculate: bool,
    live_out: &RegSet,
    out: &mut Vec<(usize, Kind)>,
) {
    let n = kinds.len();
    let Some(op) = insn.op() else {
        match L::jit_ext(insn) {
            // Doing nothing, the registers keep what they held. While a kind that could
            // decide that is not computed yet, say nothing about them.
            ExtJit::LeafBranch { idle: Some(idle), writes: Some((first, count)), .. }
                if idles(Some(idle), kinds) || undecided(idle, kinds) =>
            {
                if idles(Some(idle), kinds) {
                    for r in first as usize..(first as usize + count as usize).min(n) {
                        out.push((r, kinds[r]));
                    }
                }
            }
            ExtJit::Call {
                writes: Some((first, count)),
                ..
            }
            | ExtJit::Leaf {
                writes: Some((first, count)),
                ..
            }
            | ExtJit::State { writes: Some((first, count)) }
            | ExtJit::LeafBranch {
                writes: Some((first, count)),
                ..
            }
            | ExtJit::LeafRead {
                writes: Some((first, count)),
                ..
            } => {
                for r in first as usize..(first as usize + count as usize).min(n) {
                    out.push((r, Kind::Boxed));
                }
            }
            ExtJit::Store { reg, .. } if (reg as usize) < n => out.push((reg as usize, Kind::Boxed)),
            ExtJit::I32 { dst, .. } if (dst as usize) < n => out.push((dst as usize, Kind::Boxed)),
            ExtJit::Int32 { dst, x, y, .. } if (dst as usize) < n => {
                let (kx, ky) = (kinds[x as usize], kinds[y as usize]);
                let k = if matches!(kx, Kind::Num | Kind::Int) || matches!(ky, Kind::Num | Kind::Int) {
                    if spec.num_ints { Kind::Int } else { Kind::Num }
                } else if kx == Kind::Undef || ky == Kind::Undef {
                    return;
                } else {
                    Kind::Boxed
                };
                out.push((dst as usize, k));
            }
            ExtJit::Int64 { dst, x, y, .. } if (dst as usize) < n => {
                let (kx, ky) = (kinds[x as usize], kinds[y as usize]);
                let k = if kx == Kind::Int && ky == Kind::Int && spec.int_tag.is_some() {
                    Kind::Int
                } else if kx == Kind::Undef || ky == Kind::Undef {
                    return;
                } else {
                    Kind::Boxed
                };
                out.push((dst as usize, k));
            }
            ExtJit::ToNum { dst, src } if (dst as usize) < n => {
                if kinds[src as usize] == Kind::Undef {
                    return;
                }
                out.push((dst as usize, Kind::Num));
            }
            ExtJit::Equal { dst, .. } if (dst as usize) < n => out.push((dst as usize, Kind::Bool)),
            ExtJit::Move { dst, src, deny } if (dst as usize) < n => {
                let ks = kinds[src as usize];
                if ks == Kind::Undef {
                    return;
                }
                // An unboxed value whose tag the op accepts moves as it is.
                let keep = kind_tag::<L>(spec, ks).is_some_and(|t| deny >> t & 1 == 0);
                out.push((dst as usize, if keep { ks } else { Kind::Boxed }));
            }
            ExtJit::Clear { reg, .. } if (reg as usize) < n => out.push((reg as usize, Kind::Boxed)),
            ExtJit::Pass { reg, tags, writes: Some((first, count)) } => {
                let kr = kinds.get(reg as usize).copied().unwrap_or(Kind::Boxed);
                if kr == Kind::Undef {
                    return;
                }
                // An unboxed register whose tag passes keeps its value (and kind).
                let keep = kind_tag::<L>(spec, kr).is_some_and(|t| tags >> t & 1 != 0);
                for r in first as usize..(first as usize + count as usize).min(n) {
                    let k = match kinds[r] {
                        Kind::Undef => Kind::Boxed,
                        k if keep => k,
                        _ => Kind::Boxed,
                    };
                    out.push((r, k));
                }
            }
            _ => {}
        }
        return;
    };
    let (a, b, c) = (insn.a(), insn.b(), insn.c());
    let widened = widen.binary_search(&(pc as u32)).is_ok();
    let int_fb = ints.binary_search(&(pc as u32)).is_ok();
    let num_fb = nums.binary_search(&(pc as u32)).is_ok();
    let boxed_range = |out: &mut Vec<(usize, Kind)>, lo: usize, hi: usize| {
        for r in lo..hi.min(n) {
            out.push((r, Kind::Boxed));
        }
    };
    // Registers a call leaves cleared above its results matter only where still read.
    let clobber = |out: &mut Vec<(usize, Kind)>, lo: usize| {
        for r in lo..n {
            if live_out.contains(r) {
                out.push((r, Kind::Boxed));
            }
        }
    };
    match op {
        Op::AddI32 | Op::SubI32 | Op::MulI32 | Op::DivI32 | Op::RemI32
        | Op::AddF32 | Op::SubF32 | Op::MulF32 | Op::DivF32 | Op::RemF32 => out.push((a, Kind::Boxed)),
        Op::Move => out.push((a, kinds[b])),
        Op::LoadNil => boxed_range(out, a, a + b + 1),
        Op::LoadBool | Op::Not => out.push((a, Kind::Bool)),
        Op::LoadInt => out.push((a, const_kind::<L>(spec, &L::from_int(insn.d() as i64)))),
        Op::LoadK | Op::LoadKX => {
            let k = if op == Op::LoadK { insn.du() } else { insn.aux as usize };
            out.push((a, const_kind::<L>(spec, &p.consts[k])));
        }
        Op::GetIndex | Op::GetField
            if speculate
                && !widened
                && !int_fb
                && !read_mixed(p, pc, insn)
                && match num_reader(p, pc, insn, n) {
                    Some(q) => widen.binary_search(&(q as u32)).is_err() && ints.binary_search(&(q as u32)).is_err(),
                    None => read_numbers(p, pc, insn),
                } =>
        {
            out.push((a, Kind::Num))
        }
        Op::GetUpval | Op::GetUpvalCell | Op::NewCell | Op::GetCell | Op::NewClosure | Op::GetGlobal | Op::GetIndex | Op::GetField
        | Op::Len | Op::Concat => out.push((a, Kind::Boxed)),
        Op::Method => boxed_range(out, a, a + 2),
        Op::Add | Op::Sub | Op::Mul | Op::Div | Op::IDiv | Op::Mod | Op::Pow | Op::AddK | Op::SubK
        | Op::MulK | Op::DivK | Op::IDivK | Op::ModK | Op::PowK | Op::Neg => {
            // An operand of a kind not known yet: decided in a later round.
            if kinds[b] == Kind::Undef || (op != Op::Neg && !is_k(op) && kinds[c] == Kind::Undef) {
                return;
            }
            let k = if arith_int(p, spec, insn, kinds, widened, int_fb, num_fb) {
                Kind::Int
            } else if arith_numeric(p, spec, insn, kinds, widened, speculate, int_fb) {
                Kind::Num
            } else {
                Kind::Boxed
            };
            out.push((a, k));
        }
        Op::Eq | Op::Ne | Op::Lt | Op::Le | Op::Gt | Op::Ge => {
            if kinds[b] == Kind::Undef || kinds[c] == Kind::Undef {
                return;
            }
            let unboxed = cmp_unboxed(spec, insn, kinds) && !widened;
            out.push((a, if unboxed { Kind::Bool } else { Kind::Boxed }));
        }
        Op::Call => {
            if c == 0 {
                boxed_range(out, a, n);
            } else {
                boxed_range(out, a, a + c - 1);
                clobber(out, a + c - 1);
            }
        }
        Op::Varargs | Op::Yield => {
            let m = if op == Op::Varargs { b } else { c };
            if m == 0 {
                boxed_range(out, a, n);
            } else {
                boxed_range(out, a, a + m - 1);
            }
        }
        Op::PushHandler => out.push((a, Kind::Boxed)),
        Op::ForNLoop => {
            if spec.int_tag.is_none() {
                out.push((a + 2, Kind::Num));
            } else if kinds[a] != Kind::Undef && kinds[a + 1] != Kind::Undef {
                out.push((a + 2, if int_loop(kinds, a, !widened, int_fb) { Kind::Int } else { Kind::Num }));
            }
        }
        Op::ForGenPrep => boxed_range(out, a, a + 3),
        Op::ForGenCall => {
            boxed_range(out, a + 3, a + 3 + c.max(1));
            clobber(out, a + 3 + c.max(1));
        }
        Op::ForGenLoop => out.push((a + 2, Kind::Boxed)),
        _ => {}
    }
}

/// Entry assumptions: the registers' current values for those live at the entry that asked
/// (`header`, or pc 0), parameters by their current values, other registers live at pc 0 boxed
/// (nil), and `widen_regs` boxed.
pub(crate) struct Assume<'a, V> {
    pub regs: &'a [V],
    pub header: Option<usize>,
    pub widen_pcs: &'a [u32],
    /// Pcs that speculate on integers (sorted).
    pub int_pcs: &'a [u32],
    /// Pcs whose integers compute as numbers (sorted; `JitSpec::num_ints`).
    pub num_pcs: &'a [u32],
    /// Registers that enter as numbers, whatever integers they hold (`JitSpec::num_ints`).
    pub num_regs: RegSet,
    pub widen_regs: RegSet,
    /// Registers that may hold a denied tag at a loop entry (see [`Analysis::entry_holes`]).
    pub hole_regs: RegSet,
    /// Guard operands of unknown kinds as numbers (`arith_numeric`).
    pub speculate: bool,
}

pub(crate) fn analyze<L: Lang>(p: &Proto<L>, spec: &JitSpec, assume: &Assume<'_, L::Value>) -> Result<Analysis, String> {
    let n = p.max_stack as usize;
    let mut insns: Vec<(usize, Insn)> = p.insns().collect();
    // Remember each `NewClosure`'s pc for its capture words (see `insn_pc_after`).
    for (pc, i) in &mut insns {
        // The existing 64-bit JIT already infers representations and emits
        // guards. Keep narrow ops distinct: their rounding and overflow differ.
        if let Some(op) = i.op() {
            use crate::bytecode::op::RegType;
            if matches!(op.reg_type(), Some(RegType::I64 | RegType::F64)) {
                i.word = (i.word & !0xff) | op.untyped() as u32;
            }
        }
        if i.op() == Some(Op::NewClosure) {
            i.aux2 = (*pc + 1) as u32;
        }
    }
    let mut at = vec![u32::MAX; p.code.len() + 1];
    for (k, (pc, _)) in insns.iter().enumerate() {
        at[*pc] = k as u32;
    }
    let count = insns.len();
    let flows: Vec<(Vec<usize>, bool)> = insns.iter().map(|(pc, i)| flow(p, *pc, i)).collect();
    for (succ, _) in &flows {
        for &s in succ {
            if s >= p.code.len() || at[s] == u32::MAX {
                return Err(format!("branch to {s} is not an instruction"));
            }
        }
    }

    let mut headers: Vec<usize> = insns
        .iter()
        .filter(|(_, i)| i.op().is_some_and(|op| op.has(flags::BACK)))
        .filter_map(|(pc, i)| i.target(*pc))
        .collect();
    headers.sort_unstable();
    headers.dedup();

    let mut leader = vec![false; count];
    if count > 0 {
        leader[0] = true;
    }
    for (k, (pc, i)) in insns.iter().enumerate() {
        let next = pc + i.len as usize;
        let (succ, exits) = &flows[k];
        // A jump to the next instruction still ends its block.
        let ends = *exits || succ.len() != 1 || succ.first() != Some(&next) || i.target(*pc).is_some();
        for &s in succ {
            if s != next || ends {
                leader[at[s] as usize] = true;
            }
        }
        if ends && next < p.code.len() && at[next] != u32::MAX {
            leader[at[next] as usize] = true;
        }
    }
    for &h in &headers {
        leader[at[h] as usize] = true;
    }

    // Native reachability from the entries.
    let mut reachable = vec![false; count];
    let mut work: Vec<usize> = std::iter::once(0).chain(headers.iter().map(|&h| at[h] as usize)).collect();
    while let Some(k) = work.pop() {
        if k >= count || reachable[k] {
            continue;
        }
        reachable[k] = true;
        let (succ, exits) = &flows[k];
        if !exits {
            work.extend(succ.iter().map(|&s| at[s] as usize));
        }
    }

    // Liveness (interpreter semantics). A throw anywhere may continue at a catch pc.
    let catches: Vec<usize> = insns
        .iter()
        .filter(|(_, i)| i.op() == Some(Op::PushHandler))
        .filter_map(|(pc, i)| i.target(*pc))
        .collect();
    let uk: Vec<(RegSet, RegSet)> = insns.iter().map(|(_, i)| use_kill(p, i, n)).collect();
    let mut live_in = vec![RegSet::default(); count];
    let live_out_of = |k: usize, live_in: &[RegSet]| {
        let mut out = RegSet::default();
        for &s in &flows[k].0 {
            out = out.union(&live_in[at[s] as usize]);
        }
        let i = &insns[k].1;
        if !catches.is_empty() && i.op().is_none_or(|op| op.has(flags::SLOW) || op.has(flags::CALL)) {
            for &c in &catches {
                out = out.union(&live_in[at[c] as usize]);
            }
        }
        out
    };
    loop {
        let mut changed = false;
        for k in (0..count).rev() {
            let out = live_out_of(k, &live_in);
            let (u, kill) = &uk[k];
            let inn = u.union(&out.minus(kill));
            if inn != live_in[k] {
                live_in[k] = inn;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let live_out: Vec<RegSet> = (0..count).map(|k| live_out_of(k, &live_in)).collect();

    // Values: each register write, and each register live at an entry. Values that meet where
    // their register is live form a web; each web gets one kind.
    let all_boxed = vec![Kind::Boxed; n];
    let mut defs = vec![RegSet::default(); count];
    let mut w = Vec::new();
    for k in 0..count {
        if !reachable[k] {
            continue;
        }
        let (pc, i) = &insns[k];
        w.clear();
        writes(p, *pc, i, spec, &all_boxed, assume.widen_pcs, assume.int_pcs, assume.num_pcs, assume.speculate, &live_out[k], &mut w);
        for &(r, _) in &w {
            if r < n {
                defs[k].insert(r);
            }
        }
    }
    let mut def_base = vec![0u32; count + 1];
    for k in 0..count {
        def_base[k + 1] = def_base[k] + defs[k].count();
    }
    let entry_ks: Vec<usize> = std::iter::once(0).chain(headers.iter().map(|&h| at[h] as usize)).collect();
    let mut entry_base = Vec::with_capacity(entry_ks.len());
    let mut next_id = def_base[count];
    for &ek in &entry_ks {
        entry_base.push(next_id);
        if ek < count {
            next_id += live_in[ek].count();
        }
    }
    let def_id = |k: usize, r: usize| def_base[k] + rank(&defs[k], r);
    let entry_id = |e: usize, r: usize| entry_base[e] + rank(&live_in[entry_ks[e]], r);
    let mut webs = Webs((0..next_id).collect());
    let global = !catches.is_empty();
    if global {
        let mut first = vec![NONE; n];
        let mut tie = |webs: &mut Webs, r: usize, id: u32| {
            if first[r] == NONE {
                first[r] = id;
            } else {
                webs.union(first[r], id);
            }
        };
        for k in 0..count {
            for r in defs[k].iter() {
                tie(&mut webs, r, def_id(k, r));
            }
        }
        for (e, &ek) in entry_ks.iter().enumerate() {
            if ek < count {
                for r in live_in[ek].iter().filter(|&r| r < n) {
                    tie(&mut webs, r, entry_id(e, r));
                }
            }
        }
    }

    // The value of each live register at each block start; values meeting there are unioned.
    let mut st_in: Vec<Option<Vec<u32>>> = vec![None; count];
    let mut work: Vec<usize> = Vec::new();
    let merge = |st_in: &mut Vec<Option<Vec<u32>>>, webs: &mut Webs, work: &mut Vec<usize>, ks: usize, cur: &[u32]| {
        let fresh = st_in[ks].is_none();
        let slot = st_in[ks].get_or_insert_with(|| vec![NONE; n]);
        let mut changed = fresh;
        for r in live_in[ks].iter().filter(|&r| r < n) {
            let c = cur[r];
            if c == NONE {
                continue;
            }
            if slot[r] == NONE {
                slot[r] = c;
                changed = true;
            } else {
                webs.union(slot[r], c);
            }
        }
        if changed {
            work.push(ks);
        }
    };
    for (e, &ek) in entry_ks.iter().enumerate() {
        if ek >= count {
            continue;
        }
        let mut cur = vec![NONE; n];
        for r in live_in[ek].iter().filter(|&r| r < n) {
            cur[r] = entry_id(e, r);
        }
        merge(&mut st_in, &mut webs, &mut work, ek, &cur);
    }
    // The instruction after `k` within its block, if any; else `k`'s native successors.
    let step = |k: usize| -> Result<usize, &[usize]> {
        let (succ, exits) = &flows[k];
        if *exits {
            return Err(&[]);
        }
        let next = insns[k].0 + insns[k].1.len as usize;
        if succ.len() == 1 && succ[0] == next && !leader[at[next] as usize] {
            Ok(at[next] as usize)
        } else {
            Err(succ)
        }
    };
    while let Some(lk) = work.pop() {
        let mut cur = st_in[lk].clone().expect("block state");
        let mut k = lk;
        loop {
            for r in defs[k].iter() {
                cur[r] = def_id(k, r);
            }
            match step(k) {
                Ok(nk) => k = nk,
                Err(succ) => {
                    for &s in succ {
                        merge(&mut st_in, &mut webs, &mut work, at[s] as usize, &cur);
                    }
                    break;
                }
            }
        }
    }
    // The web of each live register before each instruction.
    let mut win: Vec<Vec<(u8, u32)>> = vec![Vec::new(); count];
    for lk in 0..count {
        let Some(st) = &st_in[lk] else { continue };
        let mut cur = st.clone();
        let mut k = lk;
        loop {
            for r in live_in[k].iter().filter(|&r| r < n) {
                if cur[r] != NONE {
                    win[k].push((r as u8, webs.find(cur[r])));
                }
            }
            for r in defs[k].iter() {
                cur[r] = def_id(k, r);
            }
            match step(k) {
                Ok(nk) => k = nk,
                Err(_) => break,
            }
        }
    }

    // Kinds: a fixpoint over every write, from the entry assumptions.
    let mix = spec.num_ints;
    let as_ints = if mix { int_wanted::<L>(&insns).minus(&assume.num_regs) } else { RegSet::default() };
    let mut kw = vec![Kind::Undef; next_id as usize];
    for (e, &ek) in entry_ks.iter().enumerate() {
        if ek >= count {
            continue;
        }
        let assumed = e > 0 && assume.header == Some(insns[ek].0);
        for r in live_in[ek].iter().filter(|&r| r < n) {
            let k = if assumed || (e == 0 && r < p.nparams as usize) {
                assume.regs.get(r).map_or(Kind::Boxed, |v| {
                    if as_ints.contains(r) && holds::<L>(spec, v, Kind::Int) {
                        Kind::Int
                    } else {
                        kind_of::<L>(spec, v)
                    }
                })
            } else if e == 0 {
                Kind::Boxed
            } else {
                continue;
            };
            let id = webs.find(entry_id(e, r)) as usize;
            kw[id] = kw[id].join(k, mix);
        }
    }
    let widen = assume.widen_regs;
    for k in 0..count {
        for r in defs[k].iter().filter(|&r| widen.contains(r)) {
            let id = webs.find(def_id(k, r)) as usize;
            kw[id] = Kind::Boxed;
        }
    }
    for (e, &ek) in entry_ks.iter().enumerate() {
        if ek < count {
            for r in live_in[ek].iter().filter(|&r| r < n && widen.contains(r)) {
                let id = webs.find(entry_id(e, r)) as usize;
                kw[id] = Kind::Boxed;
            }
        }
    }
    let droot: Vec<Vec<u32>> = (0..count).map(|k| defs[k].iter().map(|r| webs.find(def_id(k, r))).collect()).collect();
    let mut kv = vec![Kind::Undef; n];
    loop {
        let mut changed = false;
        for (k, (pc, i)) in insns.iter().enumerate() {
            if !reachable[k] {
                continue;
            }
            for &(r, id) in &win[k] {
                kv[r as usize] = kw[id as usize];
            }
            w.clear();
            writes(p, *pc, i, spec, &kv, assume.widen_pcs, assume.int_pcs, assume.num_pcs, assume.speculate, &live_out[k], &mut w);
            for &(r, kind) in &w {
                if r < n && defs[k].contains(r) {
                    let id = droot[k][rank(&defs[k], r) as usize] as usize;
                    let j = kw[id].join(kind, mix);
                    if j != kw[id] {
                        kw[id] = j;
                        changed = true;
                    }
                }
            }
            for &(r, _) in &win[k] {
                kv[r as usize] = Kind::Undef;
            }
        }
        if !changed {
            break;
        }
    }
    for k in &mut kw {
        if *k == Kind::Undef {
            *k = Kind::Boxed;
        }
    }
    // Bounds of the integer webs: arithmetic that provably stays an integer needs no check.
    let mut int_safe = vec![0u8; count];
    let mut entry_ints = Vec::new();
    let mut int_consts: Vec<Vec<(u8, i64)>> = vec![Vec::new(); count];
    if mix {
        let mut rw: Vec<Option<Range>> = vec![None; next_id as usize];
        let mut grown = vec![0u8; next_id as usize];
        // What the function is called with is unknown; a loop entry checks the bounds the
        // writes give its registers.
        if count > 0 {
            for r in live_in[0].iter().filter(|&r| r < n) {
                rw[webs.find(entry_id(0, r)) as usize] = Some(INT_FULL);
            }
        }
        let mut rv: Vec<Option<Range>> = vec![None; n];
        loop {
            let mut changed = false;
            for (k, (pc, i)) in insns.iter().enumerate() {
                if !reachable[k] {
                    continue;
                }
                for &(r, id) in &win[k] {
                    kv[r as usize] = kw[id as usize];
                    rv[r as usize] = rw[id as usize];
                }
                let int_at = |r: usize| if kv[r] == Kind::Int { rv[r] } else { None };
                // `(register, bounds)` of the integer the instruction writes; `None` bounds while
                // an operand has none yet.
                let mut def: Option<(usize, Option<Range>)> = None;
                match i.op() {
                    Some(Op::Move) if kv[i.b()] == Kind::Int => def = Some((i.a(), rv[i.b()])),
                    Some(Op::LoadInt) => {
                        def = int_const::<L>(spec, &L::from_int(i.d() as i64)).map(|c| (i.a(), Some((c, c))));
                    }
                    Some(op @ (Op::LoadK | Op::LoadKX)) => {
                        let c = if op == Op::LoadK { i.du() } else { i.aux as usize };
                        def = int_const::<L>(spec, &p.consts[c]).map(|c| (i.a(), Some((c, c))));
                    }
                    Some(op @ (Op::Add | Op::Sub | Op::Mul | Op::AddK | Op::SubK | Op::MulK | Op::Neg)) => {
                        let widened = assume.widen_pcs.binary_search(&(*pc as u32)).is_ok();
                        let nums = assume.num_pcs.binary_search(&(*pc as u32)).is_ok();
                        if arith_int(p, spec, i, &kv, widened, false, nums) {
                            let y = if op == Op::Neg {
                                Some((0, 0))
                            } else if is_k(op) {
                                int_const::<L>(spec, &p.consts[i.c()]).map(|c| (c, c))
                            } else {
                                rv[i.c()]
                            };
                            let bounds = rv[i.b()].zip(y).map(|(x, y)| {
                                let (lo, hi) = arith_range(op, x, y);
                                let mut safe = 0;
                                if lo >= INT_FULL.0 as i128 && hi <= INT_FULL.1 as i128 {
                                    safe |= INT_IN_RANGE;
                                }
                                let nonzero = |r: Range| r.0 > 0 || r.1 < 0;
                                let no_zero = match op {
                                    Op::Neg => nonzero(x),
                                    Op::Mul | Op::MulK => (x.0 >= 0 && y.0 >= 0) || (nonzero(x) && nonzero(y)),
                                    _ => true,
                                };
                                if no_zero {
                                    safe |= INT_NO_NEG_ZERO;
                                }
                                int_safe[k] = safe;
                                (lo.max(INT_FULL.0 as i128) as i64, hi.min(INT_FULL.1 as i128) as i64)
                            });
                            def = Some((i.a(), bounds));
                        }
                    }
                    Some(_) => {}
                    None => {
                        if let ExtJit::Int32 { op, dst, x, y } = L::jit_ext(i) {
                            def = Some((dst as usize, Some(int32_range(op, int_at(x as usize), int_at(y as usize)))));
                        }
                    }
                }
                for (at, r) in defs[k].iter().enumerate() {
                    let id = droot[k][at] as usize;
                    // An integer written any other way (a register an op leaves as it was).
                    let bounds = match def {
                        Some((d, b)) if d == r => b,
                        _ => (kw[id] == Kind::Int).then_some(INT_FULL),
                    };
                    if let Some(b) = bounds {
                        let j = match rw[id] {
                            None => b,
                            Some(o) => (o.0.min(b.0), o.1.max(b.1)),
                        };
                        if rw[id] != Some(j) {
                            // A web that keeps growing (a counter) takes every integer.
                            grown[id] += 1;
                            rw[id] = Some(if grown[id] > 4 { INT_FULL } else { j });
                            changed = true;
                        }
                    }
                }
                for &(r, _) in &win[k] {
                    kv[r as usize] = Kind::Undef;
                    rv[r as usize] = None;
                }
            }
            if !changed {
                break;
            }
        }
        for (k, (_, i)) in insns.iter().enumerate() {
            if !reachable[k] {
                continue;
            }
            let uses = op_uses(p, i, n);
            for &(r, id) in &win[k] {
                if let (Kind::Int, Some((lo, hi))) = (kw[id as usize], rw[id as usize]) {
                    if lo == hi && uses.contains(r as usize) {
                        int_consts[k].push((r, lo));
                    }
                }
            }
        }
        for (e, &ek) in entry_ks.iter().enumerate() {
            let mut bounds = Vec::new();
            if ek < count {
                for r in live_in[ek].iter().filter(|&r| r < n) {
                    let id = webs.find(entry_id(e, r)) as usize;
                    if kw[id] == Kind::Int {
                        bounds.push((r as u8, rw[id].unwrap_or(INT_FULL)));
                    }
                }
            }
            entry_ints.push(bounds);
        }
    }
    let mut kin = vec![[RegSet::default(); 3]; count];
    let mut kdef = vec![[RegSet::default(); 3]; count];
    if global {
        let mut reg_kind = vec![Kind::Boxed; n];
        for k in 0..count {
            for (j, r) in defs[k].iter().enumerate() {
                reg_kind[r] = kw[droot[k][j] as usize];
            }
        }
        for (e, &ek) in entry_ks.iter().enumerate() {
            if ek < count {
                for r in live_in[ek].iter().filter(|&r| r < n) {
                    reg_kind[r] = kw[webs.find(entry_id(e, r)) as usize];
                }
            }
        }
        for k in 0..count {
            if reachable[k] {
                for (r, &kd) in reg_kind.iter().enumerate() {
                    if let Some(i) = kind_index(kd) {
                        kin[k][i].insert(r);
                    }
                }
            }
        }
    } else {
        for k in 0..count {
            for &(r, id) in &win[k] {
                if let Some(i) = kind_index(kw[id as usize]) {
                    kin[k][i].insert(r as usize);
                }
            }
        }
    }
    let mut var_kinds = [RegSet::default(); 3];
    for k in 0..count {
        for (j, r) in defs[k].iter().enumerate() {
            if let Some(i) = kind_index(kw[droot[k][j] as usize]) {
                kdef[k][i].insert(r);
            }
        }
        for i in 0..3 {
            var_kinds[i] = var_kinds[i].union(&kin[k][i]).union(&kdef[k][i]);
        }
    }

    // Slots that may hold a value with drop glue. Entries release the slots of the registers
    // unboxed later (at pc 0, only those written unboxed inside a loop; others release at the
    // write).
    let unboxed_any = var_kinds[0].union(&var_kinds[1]).union(&var_kinds[2]);
    let mut loops: Vec<(usize, usize)> = Vec::new();
    for (pc, i) in &insns {
        if i.op().is_some_and(|op| op.has(flags::BACK)) {
            if let Some(t) = i.target(*pc) {
                loops.push((t, *pc));
            }
        }
    }
    let mut loop_unboxed = RegSet::default();
    for (k, (pc, _)) in insns.iter().enumerate() {
        if loops.iter().any(|&(h, e)| h <= *pc && *pc <= e) {
            let u = kdef[k][0].union(&kdef[k][1]).union(&kdef[k][2]);
            loop_unboxed = loop_unboxed.union(&u);
        }
    }
    let mut entry_drop = Vec::with_capacity(entry_ks.len());
    let mut dirty = vec![RegSet::default(); count];
    let mut seen = vec![false; count];
    let mut work: Vec<usize> = Vec::new();
    for (e, &ek) in entry_ks.iter().enumerate() {
        if ek >= count {
            entry_drop.push(RegSet::default());
            continue;
        }
        let live = live_in[ek];
        let want = if e == 0 { loop_unboxed } else { unboxed_any };
        let drop = want.minus(&live);
        let guarded = kin[ek][0].union(&kin[ek][1]).union(&kin[ek][2]);
        let guarded = RegSet([
            guarded.0[0] & live.0[0],
            guarded.0[1] & live.0[1],
            guarded.0[2] & live.0[2],
            guarded.0[3] & live.0[3],
        ]);
        let d = RegSet::all(n).minus(&drop).minus(&guarded);
        dirty[ek] = dirty[ek].union(&d);
        entry_drop.push(drop);
        if !seen[ek] {
            seen[ek] = true;
        }
        work.push(ek);
    }
    while let Some(k) = work.pop() {
        let mut out = dirty[k];
        for r in defs[k].iter() {
            if kdef[k].iter().any(|s| s.contains(r)) {
                out = out.minus(&RegSet::from_one(r));
            } else {
                out.insert(r);
            }
        }
        let (succ, exits) = &flows[k];
        if *exits {
            continue;
        }
        for &s in succ {
            let sk = at[s] as usize;
            let nd = dirty[sk].union(&out);
            if nd != dirty[sk] || !seen[sk] {
                dirty[sk] = nd;
                seen[sk] = true;
                work.push(sk);
            }
        }
    }

    let (move_init, entry_holes) = checked_moves_proven::<L>(p, &insns, &flows, &at, &reachable, &entry_ks, &defs, &live_in, &kin, &assume.hole_regs, n);

    Ok(Analysis {
        move_init,
        entry_holes,
        insns,
        at,
        reachable,
        leader,
        headers,
        live_in,
        kin,
        defs,
        kdef,
        dirty,
        entry_drop,
        var_kinds,
        global,
        int_safe,
        entry_ints,
        int_consts,
    })
}

/// The registers `p`'s checked [`ExtJit::Move`]s read, with the tags each denies.
pub(crate) fn checked_regs<L: Lang>(p: &Proto<L>) -> impl Iterator<Item = (u8, u64)> + '_ {
    p.insns().filter(|(_, i)| i.op().is_none()).filter_map(|(_, i)| match L::jit_ext(&i) {
        ExtJit::Move { src, deny, .. } if deny != 0 => Some((src, deny)),
        _ => None,
    })
}

/// Whether the tag of `v` is in `deny`.
pub(crate) fn denied<L: Lang>(v: &L::Value, deny: u64) -> bool {
    // SAFETY: every value starts with its tag byte (the layout contract).
    let tag = unsafe { *(v as *const L::Value as *const u8) };
    tag >= 64 || deny >> tag & 1 != 0
}

/// Forward dataflow over the native-reachable code finding the [`ExtJit::Move`]s (a language's
/// checked reads, such as a read of a `let` that may still be in its temporal dead zone) whose
/// source cannot hold a denied tag.
///
/// A register is tracked when some `Move` with a nonzero `deny` reads it. The state is the set of
/// registers that may hold a denied tag (a hole): the tracked registers live at an entry (the
/// interpreter's frame is unknown at pc 0; a loop entry checks them, see [`Analysis::entry_holes`]),
/// a register after a `LoadK` of a constant with a denied tag, a tracked register after an
/// extension op that writes it, and any register a plain move copies from one of those. Any other
/// write clears it, so a store that always runs before a read proves the read. The contract with
/// the language: only constants and extension ops produce a denied tag, and an extension op writes
/// one only into the registers its checked moves read.
#[allow(clippy::too_many_arguments)]
fn checked_moves_proven<L: Lang>(
    p: &Proto<L>,
    insns: &[(usize, Insn)],
    flows: &[(Vec<usize>, bool)],
    at: &[u32],
    reachable: &[bool],
    entry_ks: &[usize],
    defs: &[RegSet],
    live_in: &[RegSet],
    kin: &[[RegSet; 3]],
    hole_regs: &RegSet,
    n: usize,
) -> (Vec<bool>, Vec<Vec<(u8, u64)>>) {
    let count = insns.len();
    let mut deny = vec![0u64; n];
    let mut tracked = RegSet::default();
    for (src, d) in checked_regs(p) {
        if (src as usize) < n {
            deny[src as usize] |= d;
            tracked.insert(src as usize);
        }
    }
    let mut proven = vec![false; count];
    let mut entry_holes: Vec<Vec<(u8, u64)>> = vec![Vec::new(); entry_ks.len()];
    if tracked == RegSet::default() {
        return (proven, entry_holes);
    }
    let deny_all = deny.iter().fold(0u64, |m, d| m | d);
    let const_denied = |k: usize| -> bool {
        let Some(v) = p.consts.get(k) else { return true };
        denied::<L>(v, deny_all)
    };
    let step = |k: usize, m: &RegSet| -> RegSet {
        let i = &insns[k].1;
        let mut out = m.minus(&defs[k]);
        match i.op() {
            Some(Op::Move) => {
                out = out.minus(&RegSet::from_one(i.a()));
                if m.contains(i.b()) {
                    out.insert(i.a());
                }
            }
            Some(Op::MoveFrom) => {
                out = out.minus(&RegSet::from_one(i.a()));
                if m.contains(i.aux as usize) {
                    out.insert(i.a());
                }
            }
            Some(Op::MoveTo) => {
                let dst = i.aux as usize;
                out = out.minus(&RegSet::from_one(dst));
                if m.contains(i.a()) {
                    out.insert(dst);
                }
            }
            Some(op @ (Op::LoadK | Op::LoadKX)) => {
                let k = if op == Op::LoadK { i.du() } else { i.aux as usize };
                if const_denied(k) {
                    out.insert(i.a());
                }
            }
            Some(_) => {}
            None => match L::jit_ext(i) {
                ExtJit::Move { .. }
                | ExtJit::Int32 { .. }
                | ExtJit::Int64 { .. }
                | ExtJit::ToNum { .. }
                | ExtJit::Equal { .. }
                | ExtJit::Clear { .. } => {}
                _ => {
                    for r in defs[k].iter() {
                        if tracked.contains(r) {
                            out.insert(r);
                        }
                    }
                }
            },
        }
        out
    };
    let mut state: Vec<Option<RegSet>> = vec![None; count];
    let mut work: Vec<usize> = Vec::new();
    for (e, &ek) in entry_ks.iter().enumerate() {
        if ek >= count {
            continue;
        }
        let mut m = RegSet::default();
        for r in tracked.intersect(&live_in[ek]).iter() {
            if e == 0 || hole_regs.contains(r) {
                m.insert(r);
            } else if !kin[ek].iter().any(|s| s.contains(r)) {
                entry_holes[e].push((r as u8, deny[r]));
            }
        }
        state[ek] = Some(state[ek].map_or(m, |o| o.union(&m)));
        work.push(ek);
    }
    while let Some(k) = work.pop() {
        let Some(m) = state[k] else { continue };
        let (succ, exits) = &flows[k];
        if *exits {
            continue;
        }
        let out = step(k, &m);
        for &s in succ {
            let sk = at[s] as usize;
            let joined = state[sk].map_or(out, |old| old.union(&out));
            if state[sk] != Some(joined) {
                state[sk] = Some(joined);
                work.push(sk);
            }
        }
    }
    for k in 0..count {
        if !reachable[k] || insns[k].1.op().is_some() {
            continue;
        }
        if let (ExtJit::Move { src, deny: d, .. }, Some(m)) = (L::jit_ext(&insns[k].1), state[k]) {
            proven[k] = d != 0 && !m.contains(src as usize);
        }
    }
    (proven, entry_holes)
}

/// The tag of unboxed kind `k`.
pub(crate) fn kind_tag<L: Lang>(spec: &JitSpec, k: Kind) -> Option<u8> {
    match k {
        Kind::Num => Some(spec.num_tag),
        Kind::Int if spec.num_ints => Some(spec.num_tag),
        Kind::Int => spec.int_tag,
        Kind::Bool => Some(<L::Value as VmValue>::BOOL_TAG),
        _ => None,
    }
}

/// The kind a constant loads as.
fn const_kind<L: Lang>(spec: &JitSpec, v: &L::Value) -> Kind {
    if spec.num_ints && int_const::<L>(spec, v).is_some() {
        Kind::Int
    } else if L::num(v).is_some() {
        Kind::Num
    } else if int_const::<L>(spec, v).is_some() {
        Kind::Int
    } else {
        Kind::Boxed
    }
}

/// A numeric `for` at `a` counts in integers: limit and step are integers, and so is the counter
/// (unless not yet known, during the fixpoint).
pub(crate) fn int_loop(kinds: &[Kind], a: usize, loose: bool, ints: bool) -> bool {
    // `loose` (the loop's guards have not failed): a boxed limit or step next to an integer one
    // is guarded to be an integer too. `ints` (integer feedback for the loop): both may be boxed.
    let ok = |k: Kind| k == Kind::Int || ((loose || ints) && k == Kind::Boxed);
    let (l, s) = (kinds[a], kinds[a + 1]);
    let i = kinds[a + 2];
    ok(l) && ok(s) && (l == Kind::Int || s == Kind::Int || ints) && (matches!(i, Kind::Int | Kind::Undef) || (ints && i == Kind::Boxed))
}
