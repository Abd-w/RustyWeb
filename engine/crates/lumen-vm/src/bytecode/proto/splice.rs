//! Hot calls run their callee's body in place.
//!
//! A prototype that proved hot gets a second version ([`Proto::spliced`]) in which the calls of
//! known, warm functions are replaced by the functions' instructions. A callee's frame starts
//! right after its function slot, so its registers become the caller's registers above the call
//! window and its locals never meet the caller's. The interpreter saves the frame, the argument
//! moves and two dispatches per call; the JIT compiles the callees with their caller instead of
//! crossing into the interpreter for each of them.
//!
//! The version keeps where each instruction came from ([`Inlined`]), so a throw reports every
//! function it passes. The language decides which functions may lose their frame
//! ([`Lang::can_inline`]) and describes its extension ops ([`Lang::ext_operands`]).

use std::cell::{Cell, OnceCell, RefCell};
use std::rc::{Rc, Weak};

use super::{insn, Builder, Callee, Insn, Lang, Op, Proto};
use crate::bytecode::jit;
use crate::bytecode::op::{CmpOp, CMP_NEGATE};
use crate::exec::tier::{FS_CODE, LOOP_HEAT};

/// Code words of the longest function spliced in.
const MAX_BODY: usize = 160;
/// Code words of a spliced prototype.
const MAX_CODE: usize = 2048;
/// Functions spliced into one another.
const MAX_DEPTH: usize = 10;
/// Registers stay 8-bit operands.
const MAX_REGS: usize = 250;
/// A call made less than once in this many entries of the hot function is on a path rarely taken.
const COLD: u32 = 16;
/// Calls a site makes at least while it is watched to be worth a body in place.
const FEW_CALLS: u32 = 8;
/// Calls or loop turns of a function that show which of its calls it makes.
const ENOUGH: u32 = 64;

/// How an instruction names a register in one of its `A`, `B`, `C` fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operand {
    /// No register: unused, or an immediate.
    None,
    Read,
    /// Always written when the instruction completes, after its inputs were read.
    Write,
    /// The first of this many consecutive registers it reads.
    Reads(u8),
    /// The first of this many consecutive registers it writes.
    Writes(u8),
}

/// What an extension instruction does with the memory a language gives each frame besides its
/// registers ([`Lang::storage`]). A function in place keeps its part of it in its caller's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Storage {
    /// `R(A)` = the address of this many zeroed bytes, a multiple of eight, until the frame's
    /// [`Storage::Close`]. `counted`: there are references in it to release.
    Open { bytes: u32, counted: bool },
    /// Give up the block at `R(A)`.
    Close,
    /// `R(A)` = the address of a copy of the plain value at `R(B)` that outlives the block.
    Return,
    /// Copy the value at `R(B)`, which a callee returned, to `R(A)`.
    Take,
    /// `R(A)` = an address in the block at `R(B)`.
    Address,
    /// Right before a return: hand this many owners, from `R(A)` on, to the caller.
    Transfer { count: u8 },
    /// After a call: take what it handed over, if anything, into `R(A)`.
    Adopt,
}

/// The functions running in place in a prototype and which instructions are theirs.
pub struct Inlined {
    calls: Box<[Site]>,
    /// `(pc, call index, pc in that function)` at each break of the sequence, by pc.
    spans: Box<[(u32, u32, u32)]>,
}

#[derive(Clone, Copy)]
struct Site {
    /// The constant holding the function (unused for the prototype itself, index 0).
    func: u32,
    /// Who calls it, and the pc of the call there.
    parent: u32,
    pc: u32,
}

impl Inlined {
    /// The functions active at `pc`, innermost first: the constant holding the function (`None`
    /// for the prototype itself, which comes last) and the pc in that function's own code.
    pub fn at(&self, pc: usize) -> impl Iterator<Item = (Option<usize>, usize)> + '_ {
        let k = self.spans.partition_point(|&(p, ..)| p as usize <= pc);
        let mut next = k.checked_sub(1).map(|k| {
            let (start, site, from) = self.spans[k];
            (site as usize, from as usize + pc - start as usize)
        });
        std::iter::from_fn(move || {
            let (site, at) = next?;
            let s = self.calls[site];
            next = (site != 0).then_some((s.parent as usize, s.pc as usize));
            Some(((site != 0).then_some(s.func as usize), at))
        })
    }
}

/// The register operands of core instruction `i`, the one in its auxiliary word included;
/// `None` for an op that does not move to another frame.
fn core_operands(i: &Insn) -> Option<([Operand; 3], Option<u8>)> {
    use Operand::*;
    let (b, c) = (i.b() as u8, i.c() as u8);
    Some((
        match i.op()?.untyped() {
            Op::Nop | Op::Jump | Op::JumpBack | Op::JumpX => [None; 3],
            Op::Move | Op::Neg | Op::Not => [Write, Read, None],
            Op::LoadNil => [Writes(b.checked_add(1)?), None, None],
            Op::LoadBool if c == 0 => [Write, None, None],
            Op::LoadInt | Op::LoadK | Op::LoadKX => [Write, None, None],
            Op::Add | Op::Sub | Op::Mul | Op::Div | Op::IDiv | Op::Mod | Op::Pow | Op::Eq | Op::Ne | Op::Lt | Op::Le
            | Op::Gt | Op::Ge => [Write, Read, Read],
            Op::JumpIf | Op::JumpIfNot => [Read, None, None],
            Op::JumpIfEq | Op::JumpIfNe | Op::JumpIfLt | Op::JumpIfLe | Op::JumpIfGt | Op::JumpIfGe => {
                return Some(([Read, None, None], Some(i.aux as u8)));
            }
            Op::Call if b != 0 && c != 0 => [Reads(b), None, None],
            Op::Return if b == 1 => [None; 3],
            Op::Return if b == 2 => [Read, None, None],
            _ => return Option::None,
        },
        Option::None,
    ))
}

fn operands<L: Lang>(i: &Insn) -> Option<([Operand; 3], Option<u8>)> {
    match i.op() {
        Some(_) => core_operands(i),
        None => L::ext_operands(i).map(|o| (o, None)),
    }
}

/// An instruction of the new code. Branches name a label until everything is placed.
struct Item {
    i: Insn,
    target: Option<usize>,
    site: u32,
    from: u32,
}

/// A call to replace: the instruction loading its function, and the caller registers its
/// arguments are copied from with the instructions that copy them.
struct Plan {
    k: usize,
    load: usize,
    args: Vec<Option<(usize, u8)>>,
}

/// What a `Return` becomes: a move into the caller's result register and a jump past the body.
struct Landing {
    result: Option<u8>,
    /// The caller copies the value a returned address points at right away.
    takes: bool,
    /// The caller's register for the one owner the function hands over.
    adopts: Option<u8>,
    end: usize,
}

/// Bytes of a block other functions' blocks were merged into.
const MAX_BLOCK: u32 = 4096;

/// The block of a function, with those of the functions it runs in place.
struct Block {
    anchor: u8,
    /// Its plain part: what is in use, and what was at most. Functions running one after the
    /// other share it.
    top: u32,
    plain: u32,
    /// Parts with references, behind the plain one: the items that compute their address and the
    /// instructions that opened them. They are never shared.
    counted: Vec<(usize, Insn, u32)>,
    /// The items that open and close it.
    uses: Vec<usize>,
}

impl Block {
    fn bytes(&self) -> u32 {
        self.plain + self.counted.iter().map(|c| c.2).sum::<u32>()
    }
}

/// Where a function running in place keeps its storage.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Home {
    /// It has none.
    None,
    /// Its own block, this one.
    Own(usize),
    /// Part of a block.
    Plain,
    Counted,
}

struct Splicer<'a, L: Lang> {
    lang: &'a mut L,
    blocks: Vec<Block>,
    items: Vec<Item>,
    /// Per label the index of the item it stands before.
    labels: Vec<usize>,
    consts: Vec<L::Value>,
    calls: Vec<Site>,
    funcs: Vec<Rc<Proto<L>>>,
    words: usize,
    regs: usize,
    /// Calls or loop turns of the hot function.
    heat: u32,
    path: Vec<*const Proto<L>>,
    /// How often each function of `path` runs per entry of the first.
    rates: Vec<f32>,
}

fn leaders<L: Lang>(p: &Proto<L>) -> Vec<bool> {
    let mut at = vec![false; p.code.len() + 1];
    for (pc, i) in p.insns() {
        if let Some(t) = i.target(pc) {
            at[t] = true;
        }
        if let Some(k) = L::ext_target_aux(&i).filter(|_| i.is_ext()) {
            if let Some(l) = at.get_mut(if k == 1 { i.aux } else { i.aux2 } as usize) {
                *l = true;
            }
        }
    }
    at
}

/// Per code word, how often the call ending there was made since the function is watched, and the
/// class most of its receivers had.
struct Sites {
    /// The function's calls and loop turns when that started.
    since: (u32, u32),
    calls: Box<[CallStats]>,
}

#[derive(Clone, Default)]
struct CallStats {
    class: Cell<usize>,
    /// Receivers of `class` less the others, since `class` took the lead.
    lead: Cell<u32>,
    calls: Cell<u32>,
}

impl CallStats {
    fn note(&self, class: usize) {
        let lead = self.lead.get();
        self.calls.set(self.calls.get().saturating_add(1));
        if self.class.get() == class {
            self.lead.set(lead.saturating_add(1));
        } else if lead == 0 {
            self.class.set(class);
            self.lead.set(1);
        } else {
            self.lead.set(lead - 1);
        }
    }

    /// The class of at least three in four receivers.
    fn usual(&self) -> Option<usize> {
        (self.calls.get() != 0 && self.lead.get() >= self.calls.get() / 2 && self.class.get() != usize::MAX).then(|| self.class.get())
    }
}

/// The arguments of the call at `code[at]` when the instruction before it finds the function by
/// looking at the receiver in `R(A+1)`. [`Plan::load`] is that instruction.
fn virtual_plan<L: Lang>(code: &[(usize, Insn)], at: usize, leader: &[bool]) -> Option<Plan> {
    let call = code[at].1;
    let (a, b) = (call.a(), call.b());
    let load = at.checked_sub(1)?;
    let i = code[load].1;
    if b < 2 || call.c() == 0 || call.c() > 2 || leader[code[at].0] || !i.is_ext() || i.a() != a || i.b() != a + 1
        || !L::finds_callee(&i)
    {
        return None;
    }
    let mut args = vec![None; b - 1];
    let mut filled = vec![false; b - 1];
    let mut n = load;
    while n > 0 && !leader[code[n].0] {
        n -= 1;
        let i = code[n].1;
        if !matches!(i.op(), Some(Op::LoadK | Op::LoadKX | Op::Move | Op::LoadInt)) {
            break;
        }
        let Some(slot) = i.a().checked_sub(a + 1).filter(|&s| s < args.len() && !filled[s]) else { break };
        filled[slot] = true;
        if i.op() == Some(Op::Move) && i.b() < a {
            args[slot] = Some((n, i.b() as u8));
        }
    }
    Some(Plan { k: usize::MAX, load, args })
}

/// The setup of the call at `code[at]`: constants and copies into its window right before it, in
/// the same straight line. `None` unless the function is a constant.
fn plan(code: &[(usize, Insn)], at: usize, leader: &[bool]) -> Option<Plan> {
    let call = code[at].1;
    let (a, b) = (call.a(), call.b());
    if b == 0 || call.c() == 0 || call.c() > 2 {
        return None;
    }
    let mut args = vec![None; b - 1];
    let mut filled = vec![false; b - 1];
    let mut n = at;
    while !leader[code[n].0] {
        n = n.checked_sub(1)?;
        let i = code[n].1;
        let r = i.a();
        let k = match i.op()? {
            Op::LoadK => Some(i.du()),
            Op::LoadKX => Some(i.aux as usize),
            Op::Move | Op::LoadInt => None,
            _ => return None,
        };
        if r == a {
            return Some(Plan { k: k?, load: n, args });
        }
        let slot = r.checked_sub(a + 1).filter(|&s| s < args.len() && !filled[s])?;
        filled[slot] = true;
        if i.op() == Some(Op::Move) && i.b() < a {
            args[slot] = Some((n, i.b() as u8));
        }
    }
    None
}

impl<L: Lang> Splicer<'_, L> {
    /// Whether the call of constant `f` with `nargs` arguments and `want` results, made `rate`
    /// times per entry of the hot function, can run `f`'s body with register 0 at `base`.
    fn callee(&self, f: &L::Value, nargs: usize, want: usize, base: usize, rate: Option<f32>) -> Option<Rc<Proto<L>>> {
        let Callee::Closure(c) = L::callee(f) else { return None };
        let p = c.proto.base();
        let refused = self.refusal(&p, nargs, want, base, rate);
        if let Some(why) = refused {
            jit::log_with(|| format!("{}: call of {} stays: {why}", self.path.last().map_or("", |p| unsafe { &(**p).name }), p.name));
        }
        refused.is_none().then_some(p)
    }

    /// Why the call of `p` stays a call.
    fn refusal(&self, p: &Rc<Proto<L>>, nargs: usize, want: usize, base: usize, rate: Option<f32>) -> Option<&'static str> {
        let returns = |i: &Insn| i.op() != Some(Op::Return) || want == 1 || i.b() == 2;
        Some(if p.vararg || p.bind || p.nparams as usize != nargs {
            "it takes more than its arguments"
        } else if p.ic_count != 0 {
            "it has inline caches"
        } else if p.debug.locked() {
            "it is being debugged"
        } else if p.code.len() > MAX_BODY || self.words + p.code.len() > MAX_CODE || self.path.len() > MAX_DEPTH {
            "too long"
        } else if base + p.max_stack as usize > MAX_REGS {
            "out of registers"
        } else if self.path.contains(&Rc::as_ptr(p)) {
            "recursive"
        } else if rate.map_or_else(|| p.entries().is_some_and(|n| n < self.heat / COLD), |r| r * (COLD as f32) < 1.0) {
            "cold"
        } else if !self.lang.can_inline(p) {
            "the language keeps its frame"
        } else if !p.insns().all(|(_, i)| (operands::<L>(&i).is_some() || self.fixed(p, &i).is_some()) && returns(&i)) {
            "an instruction needs its frame"
        } else {
            return None;
        })
    }

    /// How often the call in `p`, the innermost function of `path`, that ends at `last` is made per
    /// entry of the hot function. `None` when `p` was not watched.
    fn rate(&self, p: &Proto<L>, last: usize) -> Option<f32> {
        let sites = p.splice.sites.get().filter(|_| p.watched())?;
        let calls = sites.calls[last].calls.get();
        if calls < FEW_CALLS {
            return Some(0.0);
        }
        let entries = p.tier.calls.get().saturating_sub(sites.since.0).max(1);
        Some(self.rates.last()? * calls as f32 / entries as f32)
    }

    /// Per parameter whether the body only ever reads it as a plain operand: it can then stand
    /// for the register the caller copied, which nothing writes while the body runs.
    fn plain_params(p: &Proto<L>) -> Vec<bool> {
        let mut plain = vec![true; p.nparams as usize];
        for (_, i) in p.insns() {
            // What the language has no operands for is replaced by a load of its `A`.
            let ops = operands::<L>(&i).map_or([Operand::Write, Operand::None, Operand::None], |(ops, _)| ops);
            for (op, r) in ops.into_iter().zip([i.a(), i.b(), i.c()]) {
                let n = match op {
                    Operand::None | Operand::Read => 0,
                    Operand::Write => 1,
                    Operand::Reads(n) | Operand::Writes(n) => n as usize,
                };
                plain.iter_mut().skip(r).take(n).for_each(|x| *x = false);
            }
        }
        plain
    }

    fn fixed(&self, p: &Proto<L>, i: &Insn) -> Option<L::Value> {
        if i.is_ext() { self.lang.fixed_result(p, i) } else { None }
    }

    /// The block the instruction at the start of `p` opens, when it is the only one.
    fn opens(&self, code: &[(usize, Insn)]) -> Option<(Insn, u32, bool)> {
        let mut opens = code.iter().enumerate().filter_map(|(n, (_, i))| match self.storage(i)? {
            Storage::Open { bytes, counted } => Some((n, *i, bytes, counted)),
            _ => None,
        });
        let (0, i, bytes, counted) = opens.next()? else { return None };
        opens.next().is_none().then_some((i, bytes, counted))
    }

    fn storage(&self, i: &Insn) -> Option<Storage> {
        if i.is_ext() { self.lang.storage(i) } else { None }
    }

    /// Whether the caller copies the result of the call at `code[n]` before anything can change
    /// what its address points at.
    fn takes(&self, code: &[(usize, Insn)], n: usize) -> bool {
        let mut a = code[n].1.a();
        let mut at = n + 1;
        // Other calls may lead to the same copy: only what follows this one counts.
        for _ in n..code.len() {
            let Some(&(pc, i)) = code.get(at) else { return false };
            at += 1;
            if matches!(i.op(), Some(Op::Jump | Op::JumpX)) {
                let Some(to) = i.target(pc).filter(|&to| to > pc).and_then(|to| code.binary_search_by_key(&to, |c| c.0).ok()) else { return false };
                at = to;
                continue;
            }
            if i.op() == Some(Op::Move) && i.b() == a {
                a = i.a();
                continue;
            }
            match self.storage(&i) {
                Some(Storage::Take) => return i.b() == a && i.a() != a,
                Some(Storage::Address) if i.a() != a && i.b() != a => {}
                Some(Storage::Adopt) if i.a() != a => {}
                _ => return false,
            }
        }
        false
    }

    /// The register the caller takes over the owner in that `q`, called at `code[n]`, hands to it,
    /// when it can be moved there: `q` hands over one at most.
    fn adopts(&self, code: &[(usize, Insn)], n: usize, leader: &[bool], q: &Proto<L>) -> Option<u8> {
        let &(pc, i) = code.get(n + 1)?;
        let single = q.insns().all(|(_, i)| !matches!(self.storage(&i), Some(Storage::Transfer { count }) if count != 1));
        (!leader[pc] && self.storage(&i) == Some(Storage::Adopt) && single).then_some(i.a() as u8)
    }

    /// Give the function that starts with the block `open` describes a part of block `owner`.
    fn part(&mut self, owner: usize, open: (Insn, u32, bool), a: u8, site: u32, pc: usize) -> Home {
        let (i, bytes, counted) = open;
        let b = &mut self.blocks[owner];
        if b.bytes() + bytes > MAX_BLOCK {
            return Home::None;
        }
        let at = b.top;
        if counted {
            b.counted.push((self.items.len(), i, bytes));
        } else {
            b.top += bytes;
            b.plain = b.plain.max(b.top);
        }
        let anchor = b.anchor;
        for i in self.lang.open_part(&i, a, anchor, at) {
            self.push(i, None, site, pc);
        }
        if counted { Home::Counted } else { Home::Plain }
    }

    /// Place the parts with references and make every block as large as it became.
    fn finish_blocks(&mut self) {
        for b in std::mem::take(&mut self.blocks) {
            let Some(&first) = b.uses.first() else { continue };
            let mut parts = vec![(0, self.items[first].i)];
            let mut at = b.plain;
            for (item, open, bytes) in b.counted {
                let [address, _] = self.lang.open_part(&open, self.items[item].i.a() as u8, b.anchor, at);
                self.items[item].i = address;
                parts.push((at, open));
                at += bytes;
            }
            let Storage::Open { bytes, .. } = self.storage(&parts[0].1).expect("an open block") else { continue };
            if at > bytes {
                let word = self.lang.grown_block(at, &parts);
                for n in b.uses {
                    self.items[n].i = self.lang.with_block(&self.items[n].i, word);
                }
            }
        }
    }

    fn label(&mut self) -> usize {
        self.labels.push(usize::MAX);
        self.labels.len() - 1
    }

    fn push(&mut self, i: Insn, target: Option<usize>, site: u32, from: usize) {
        self.words += i.len as usize;
        self.items.push(Item { i, target, site, from: from as u32 });
    }

    /// Append the code of `p`, its registers renamed by `regs`. `owner` is the block of the
    /// function around it. Returns the label of its pc 0.
    fn body(&mut self, p: &Proto<L>, regs: &[u8], landing: Option<Landing>, site: u32, owner: Option<usize>) -> usize {
        let code: Vec<_> = p.insns().collect();
        let open = self.opens(&code);
        let top = owner.map_or(0, |b| self.blocks[b].top);
        let mut home = Home::None;
        let leader = leaders(p);
        let first = self.labels.len();
        self.labels.resize(first + p.code.len() + 1, usize::MAX);
        let konst = self.consts.len();
        if site != 0 {
            self.consts.extend(p.consts.iter().cloned());
        }
        let mut plans: Vec<Option<(Plan, Rc<Proto<L>>, Option<Insn>, bool, Option<u8>)>> = Vec::new();
        plans.resize_with(code.len(), || None);
        let mut skip = vec![false; code.len()];
        for (n, (_, i)) in code.iter().enumerate() {
            if i.op() != Some(Op::Call) {
                continue;
            }
            let base = regs[i.a()] as usize + 1;
            let last = code[n].0 + i.len as usize - 1;
            let rate = self.rate(p, last);
            let (plan, q, test) = if let Some(plan) = plan(&code, n, &leader) {
                let Some(f) = p.consts.get(plan.k) else { continue };
                let Some(q) = self.callee(f, plan.args.len(), i.c(), base, rate) else { continue };
                (plan, q, None)
            } else if let Some(mut plan) = virtual_plan::<L>(&code, n, &leader) {
                let class = p.splice.sites.get().and_then(|s| s.calls[last].usual());
                let Some((f, test)) = class.and_then(|c| self.lang.callee_for(&code[plan.load].1, c)) else {
                    jit::log_with(|| format!("{}@{}: virtual call stays: {}", p.name, code[n].0,
                        if class.is_some() { "no fixed target" } else { "no usual receiver" }));
                    continue;
                };
                let Some(q) = self.callee(&f, plan.args.len(), i.c(), base, rate) else { continue };
                plan.k = self.consts.len() - if site == 0 { 0 } else { konst };
                self.consts.push(f);
                (plan, q, Some(test))
            } else {
                continue;
            };
            skip[plan.load] = true;
            let plain = Self::plain_params(&q);
            let mut plan = plan;
            for (arg, plain) in plan.args.iter_mut().zip(plain) {
                *arg = arg.filter(|_| plain);
                if let Some((at, _)) = arg {
                    skip[*at] = true;
                }
            }
            let takes = self.takes(&code, n);
            let adopts = self.adopts(&code, n, &leader, &q);
            if adopts.is_some() {
                skip[n + 1] = true;
            }
            plans[n] = Some((plan, q, test, takes, adopts));
        }
        for (n, &(pc, i)) in code.iter().enumerate() {
            self.labels[first + pc] = self.items.len();
            if skip[n] {
                continue;
            }
            if let Some((plan, q, test, takes, adopts)) = plans[n].take() {
                let a = regs[i.a()];
                let mut inner = vec![0u8; 256];
                for (r, x) in inner.iter_mut().enumerate().take(q.max_stack as usize) {
                    *x = (a as usize + 1 + r) as u8;
                }
                for (r, arg) in plan.args.iter().enumerate() {
                    if let Some((_, from)) = arg {
                        inner[r] = regs[*from as usize];
                    }
                }
                self.regs = self.regs.max(a as usize + 1 + q.max_stack as usize);
                self.calls.push(Site { func: (konst + plan.k) as u32, parent: site, pc: pc as u32 });
                if site == 0 {
                    self.calls.last_mut().expect("a call").func = plan.k as u32;
                }
                let id = self.calls.len() as u32 - 1;
                let end = self.label();
                let other = test.map(|mut test| {
                    let other = self.label();
                    let at = code[plan.load].0;
                    test.word = test.word & 0xff00_00ff | (a as u32) << 8 | (inner[0] as u32) << 16;
                    self.push(test, None, site, at);
                    let skip = Insn { word: insn::ad(Op::JumpIfNot as u8, a, 0), aux: 0, aux2: 0, len: 1 };
                    self.push(skip, Some(other), site, at);
                    other
                });
                let rate = self.rate(p, pc + i.len as usize - 1).unwrap_or(1.0);
                self.path.push(Rc::as_ptr(&q));
                self.rates.push(rate);
                let around = if let Home::Own(b) = home { Some(b) } else { owner };
                self.body(&q, &inner, Some(Landing { result: (i.c() == 2).then_some(a), end, takes, adopts: adopts.map(|r| regs[r as usize]) }), id, around);
                self.path.pop();
                self.rates.pop();
                if let Some(other) = other {
                    // Any other receiver: the call as it was, with the copies left out above.
                    self.labels[other] = self.items.len();
                    for (at, _) in plan.args.iter().rev().flatten().copied().chain([(plan.load, 0), (n, 0)]).chain(adopts.map(|_| (n + 1, 0))) {
                        let (pc, i) = code[at];
                        self.push(if site == 0 { i } else { rename::<L>(i, regs, konst) }, None, site, pc);
                    }
                }
                self.labels[end] = self.items.len();
                self.funcs.push(q);
                continue;
            }
            if let (Some(Op::Return), Some(l)) = (i.op(), &landing) {
                if let Some(dst) = l.result {
                    let mv = insn::abc(Op::Move as u8, dst, regs[i.a()], 0);
                    self.push(Insn { word: mv, aux: 0, aux2: 0, len: 1 }, None, site, pc);
                }
                self.push(Insn { word: insn::e(Op::JumpX as u8, 0), aux: 0, aux2: 0, len: 1 }, Some(l.end), site, pc);
                continue;
            }
            if let Some(v) = self.fixed(p, &i) {
                let k = self.consts.len();
                self.consts.push(v);
                self.push(load_const(regs[i.a()], k), None, site, pc);
                continue;
            }
            match self.storage(&i) {
                Some(Storage::Open { .. }) => {
                    if let (Some(open), Some(b)) = (open, owner) {
                        home = self.part(b, open, regs[i.a()], site, pc);
                    }
                    if home != Home::None {
                        continue;
                    }
                    if let Some((_, bytes, _)) = open {
                        home = Home::Own(self.blocks.len());
                        self.blocks.push(Block {
                            anchor: regs[i.a()],
                            top: bytes,
                            plain: bytes,
                            counted: Vec::new(),
                            uses: vec![self.items.len()],
                        });
                    }
                }
                Some(Storage::Close) => match home {
                    Home::Own(b) => self.blocks[b].uses.push(self.items.len()),
                    Home::Plain => continue,
                    Home::Counted => {
                        let (open, ..) = open.expect("the block it opened");
                        let [_, clear] = self.lang.open_part(&open, regs[i.a()], 0, 0);
                        self.push(clear, None, site, pc);
                        continue;
                    }
                    Home::None => {}
                },
                Some(Storage::Return) if landing.as_ref().is_some_and(|l| l.takes) && home == Home::Plain => {
                    let mv = insn::abc(Op::Move as u8, regs[i.a()], regs[i.b()], 0);
                    self.push(Insn { word: mv, aux: 0, aux2: 0, len: 1 }, None, site, pc);
                    continue;
                }
                Some(Storage::Transfer { .. }) => {
                    if let Some(dst) = landing.as_ref().and_then(|l| l.adopts) {
                        let mv = insn::abc(Op::Move as u8, dst, regs[i.a()], 0);
                        self.push(Insn { word: mv, aux: 0, aux2: 0, len: 1 }, None, site, pc);
                        continue;
                    }
                }
                _ => {}
            }
            let target = i.target(pc).filter(|_| i.op() != Some(Op::LoadBool)).or_else(|| {
                let k = L::ext_target_aux(&i).filter(|_| i.is_ext())?;
                Some(if k == 1 { i.aux } else { i.aux2 } as usize)
            });
            self.push(if site == 0 { i } else { rename::<L>(i, regs, konst) }, target.map(|t| first + t), site, pc);
        }
        self.labels[first + p.code.len()] = self.items.len();
        if let Some(b) = owner {
            self.blocks[b].top = top;
        }
        first
    }
}

/// `i` with its registers renamed by `regs` and its constants moved up by `konst`.
fn rename<L: Lang>(mut i: Insn, regs: &[u8], konst: usize) -> Insn {
    let (ops, aux) = operands::<L>(&i).expect("a known instruction");
    for (shift, op) in [8, 16, 24].into_iter().zip(ops) {
        if op != Operand::None {
            let r = regs[(i.word >> shift & 0xff) as usize] as u32;
            i.word = i.word & !(0xff << shift) | r << shift;
        }
    }
    if let Some(r) = aux {
        i.aux = i.aux & CMP_NEGATE | regs[r as usize] as u32;
    }
    let k = match i.op() {
        Some(Op::LoadK) => i.du() + konst,
        Some(Op::LoadKX) => i.aux as usize + konst,
        _ => return i,
    };
    load_const(i.a() as u8, k)
}

/// Load constant `k` into register `a`.
fn load_const(a: u8, k: usize) -> Insn {
    match i16::try_from(k) {
        Ok(d) => Insn { word: insn::ad(Op::LoadK as u8, a, d), aux: 0, aux2: 0, len: 1 },
        Err(_) => Insn { word: insn::abc(Op::LoadKX as u8, a, 0, 0), aux: k as u32, aux2: 0, len: 2 },
    }
}

type Regs = [u64; 4];

fn set(s: &mut Regs, r: usize, on: bool) {
    let bit = 1 << (r % 64);
    if on {
        s[(r / 64) & 3] |= bit;
    } else {
        s[(r / 64) & 3] &= !bit;
    }
}

fn has(s: &Regs, r: usize) -> bool {
    s[(r / 64) & 3] >> (r % 64) & 1 != 0
}

/// Turn the registers live after `i` into the ones live before it.
fn step_back<L: Lang>(i: &Insn, live: &mut Regs) {
    if i.op() == Some(Op::Call) && i.b() != 0 && i.c() != 0 {
        // The window is gone once the call is over; its result is written back into it.
        for r in i.a()..256 {
            set(live, r, r < i.a() + i.b());
        }
        return;
    }
    let Some((ops, aux)) = operands::<L>(i) else {
        *live = [u64::MAX; 4];
        return;
    };
    let fields = ops.into_iter().zip([i.a(), i.b(), i.c()]);
    for (op, r) in fields.clone() {
        match op {
            Operand::Write => set(live, r, false),
            Operand::Writes(n) => (r..r + n as usize).for_each(|r| set(live, r, false)),
            _ => {}
        }
    }
    for (op, r) in fields.chain(aux.map(|r| (Operand::Read, r as usize))) {
        match op {
            Operand::Read => set(live, r, true),
            Operand::Reads(n) => (r..r + n as usize).for_each(|r| set(live, r, true)),
            _ => {}
        }
    }
}

impl<L: Lang> Splicer<'_, L> {
    fn ends(i: &Insn) -> bool {
        i.op().is_some_and(|op| op.has(crate::bytecode::flags::TERM))
    }

    /// A forward jump and nothing else.
    fn jump(i: &Insn) -> bool {
        matches!(i.op(), Some(Op::Jump | Op::JumpX))
    }

    fn at(&self, label: usize) -> usize {
        self.labels[label]
    }

    /// Follow jumps to jumps, copying a lone move on the way (a result on its way from one
    /// callee's return through its caller's), then drop the jumps to the next instruction.
    fn thread_jumps(&mut self) {
        let mut n = 0;
        while n < self.items.len() {
            if self.items[n].i.op().is_some_and(|op| matches!(op, Op::JumpIf | Op::JumpIfNot) || CmpOp::of(op).is_some()) {
                for _ in 0..8 {
                    let Some(next) = self.items[n].target.and_then(|t| self.items.get(self.at(t))) else { break };
                    let Some(t) = next.target.filter(|&t| Self::jump(&next.i) && self.at(t) > n) else { break };
                    self.items[n].target = Some(t);
                }
            }
            if Self::jump(&self.items[n].i) {
                for _ in 0..8 {
                    let at = self.at(self.items[n].target.expect("a jump"));
                    if at == n + 1 || at >= self.items.len() {
                        break;
                    }
                    let next = &self.items[at];
                    match next.i.op() {
                        Some(Op::Jump | Op::JumpX) => self.items[n].target = next.target,
                        Some(Op::Move) if n > 0 && self.items[n - 1].i.op() == Some(Op::Move) && at > n => {
                            let (i, site, from) = (next.i, next.site, next.from);
                            let after = self.label();
                            self.labels[after] = at + 1;
                            self.insert(n, Item { i, target: None, site, from });
                            n += 1;
                            self.items[n].target = Some(after);
                        }
                        _ => break,
                    }
                }
            }
            n += 1;
        }
        self.remove(|s, n| Self::jump(&s.items[n].i) && s.items[n].target.is_some_and(|t| s.at(t) == n + 1));
    }

    fn insert(&mut self, at: usize, item: Item) {
        self.items.insert(at, item);
        for l in &mut self.labels {
            if *l != usize::MAX && *l > at {
                *l += 1;
            }
        }
    }

    fn remove(&mut self, dead: impl Fn(&Self, usize) -> bool) {
        let mut map = Vec::with_capacity(self.items.len() + 1);
        let mut kept = 0;
        for n in 0..self.items.len() {
            map.push(kept);
            kept += usize::from(!dead(self, n));
        }
        map.push(kept);
        let mut n = 0;
        self.items.retain(|_| {
            n += 1;
            map[n] > map[n - 1]
        });
        for l in &mut self.labels {
            if *l != usize::MAX {
                *l = map[*l];
            }
        }
    }

    /// Let an instruction write its result where the next one would move it.
    fn forward_results(&mut self) {
        // A handler sees the registers as the throwing instruction left them.
        if self.items.iter().any(|x| x.i.op() == Some(Op::PushHandler)) {
            return;
        }
        let n = self.items.len();
        let mut entry = vec![false; n + 1];
        for it in &self.items {
            if let Some(t) = it.target {
                entry[self.at(t)] = true;
            }
        }
        let mut live_in = vec![[0u64; 4]; n + 1];
        loop {
            let mut changed = false;
            for k in (0..n).rev() {
                let it = &self.items[k];
                let mut live = if Self::ends(&it.i) { [0; 4] } else { live_in[k + 1] };
                if let Some(t) = it.target {
                    let l = live_in[self.at(t)];
                    live.iter_mut().zip(l).for_each(|(x, y)| *x |= y);
                }
                step_back::<L>(&it.i, &mut live);
                if live != live_in[k] {
                    live_in[k] = live;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let mut dead = vec![false; n];
        let mut last = None::<usize>;
        for k in 0..n {
            if entry[k] {
                last = None;
            }
            let i = self.items[k].i;
            if i.op() == Some(Op::Move) && i.a() == i.b() {
                dead[k] = true;
                continue;
            }
            let moved = last.filter(|&j| {
                let d = self.items[j].i;
                i.op() == Some(Op::Move) && d.a() == i.b() && !has(&live_in[k + 1], i.b())
                    && operands::<L>(&d).is_some_and(|(ops, _)| {
                        // An operand read in place of the old result must stay readable until
                        // the instruction is done with it.
                        ops[0] == Operand::Write && !ops[1..].iter().any(|o| matches!(o, Operand::Reads(_)))
                    })
            });
            if let Some(j) = moved {
                let w = &mut self.items[j].i.word;
                *w = *w & !0xff00 | (i.a() as u32) << 8;
                dead[k] = true;
            } else {
                last = Some(k);
            }
        }
        self.remove(|_, k| dead[k]);
    }
}

/// A prototype's spliced version, or what it is the spliced version of.
pub(in crate::bytecode) struct Splice<L: Lang> {
    /// The version to run instead, once built.
    better: RefCell<Option<Rc<Proto<L>>>>,
    tried: Cell<bool>,
    /// The prototype this one was made from.
    origin: Option<Weak<Proto<L>>>,
    /// Spliced versions with this prototype's code in them, its own included.
    users: RefCell<Vec<Weak<Proto<L>>>>,
    sites: OnceCell<Sites>,
    /// The loop turns taken when `better` was built.
    built: Cell<u32>,
}

impl<L: Lang> Default for Splice<L> {
    fn default() -> Self {
        Splice { better: RefCell::new(None), tried: Cell::new(false), origin: None, users: RefCell::new(Vec::new()), sites: OnceCell::new(), built: Cell::new(0) }
    }
}

impl<L: Lang> Splice<L> {
    /// The prototypes to leave when this one's code must run as written (a debugger patched it).
    pub(in crate::bytecode) fn users(&self) -> Vec<Rc<Proto<L>>> {
        self.users.borrow().iter().filter_map(Weak::upgrade).collect()
    }

    pub(in crate::bytecode) fn origin(&self) -> Option<Rc<Proto<L>>> {
        self.origin.as_ref()?.upgrade()
    }
}

impl<L: Lang> Proto<L> {
    /// The prototype as it was translated.
    pub(in crate::bytecode) fn base(self: &Rc<Self>) -> Rc<Self> {
        self.splice.origin().unwrap_or_else(|| self.clone())
    }

    /// How often this function was called, in whichever version. `None` when its native code
    /// runs, which does not count.
    fn entries(&self) -> Option<u32> {
        let better = self.splice.better.borrow();
        let tier = better.as_ref().map_or(&self.tier, |p| &p.tier);
        (tier.fstate.get() != FS_CODE).then(|| tier.calls.get())
    }

    /// Whether the next call runs another version: the loops of this one are not worth compiling,
    /// unless a frame stays in them.
    pub(in crate::bytecode) fn superseded(&self) -> bool {
        self.splice.better.borrow().is_some() && self.tier.ticks.get().wrapping_sub(self.splice.built.get()) < LOOP_HEAT
    }

    /// Start counting the calls made by this prototype and by the functions it may run in place.
    /// Whether there was any not counted yet.
    fn watch_calls(&self, path: &mut Vec<*const Self>) -> bool {
        if path.len() > MAX_DEPTH || path.contains(&(self as *const Self)) {
            return false;
        }
        path.push(self);
        let mut started = false;
        if self.splice.sites.get().is_none() && self.insns().any(|(_, i)| i.op() == Some(Op::Call)) {
            self.splice.sites.get_or_init(|| Sites { since: (self.tier.calls.get(), self.tier.ticks.get()), calls: vec![CallStats::default(); self.code.len()].into() });
            started = true;
        }
        for (_, i) in self.insns() {
            let k = match i.op() {
                Some(Op::LoadK) => i.du(),
                Some(Op::LoadKX) => i.aux as usize,
                _ => continue,
            };
            if let Callee::Closure(c) = L::callee(&self.consts[k]) {
                started |= c.proto.code.len() <= MAX_BODY && c.proto.base().watch_calls(path);
            }
        }
        path.pop();
        started
    }

    /// Whether [`Self::better`] should wait until the calls of this hot prototype were counted,
    /// which starts now if it did not before.
    pub(in crate::bytecode) fn wait_for_calls(&self) -> bool {
        !self.splice.tried.get() && !self.debug.locked()
            && (self.splice.sites.get().is_none() && self.watch_calls(&mut Vec::new()) || !self.watched())
    }

    /// Whether [`Self::better`] decided already.
    pub(in crate::bytecode) fn tried_inlining(&self) -> bool {
        self.splice.tried.get()
    }

    /// Whether its calls were counted for long enough.
    fn watched(&self) -> bool {
        self.splice.sites.get().is_none_or(|s| {
            self.tier.calls.get().saturating_sub(s.since.0) >= ENOUGH || self.tier.ticks.get().saturating_sub(s.since.1) >= ENOUGH
        })
    }

    /// Note the call whose instruction ends at `last` and its first argument.
    #[inline(always)]
    pub(in crate::bytecode) fn note_call(&self, last: usize, receiver: Option<&L::Value>) {
        if let Some(r) = self.splice.sites.get().and_then(|s| s.calls.get(last)) {
            r.note(receiver.map_or(usize::MAX, L::receiver_class));
        }
    }

    /// The prototypes whose code a spliced version runs.
    pub(in crate::bytecode) fn functions(&self) -> impl Iterator<Item = Rc<Self>> + '_ {
        let calls = self.inlined.iter().flat_map(|x| x.calls.iter().skip(1));
        let called = calls.filter_map(|s| match L::callee(&self.consts[s.func as usize]) {
            Callee::Closure(c) => Some(c.proto.base()),
            _ => None,
        });
        called.chain(self.splice.origin())
    }

    /// The version of this hot prototype with its warm callees in place, built on first use.
    pub(in crate::bytecode) fn better(self: &Rc<Self>, lang: &mut L) -> Option<Rc<Self>> {
        if self.debug.locked() {
            return None;
        }
        if !self.splice.tried.replace(true) {
            let (mut p, funcs) = self.spliced(lang)?;
            p.splice.origin = Some(Rc::downgrade(self));
            p.tier.calls.set(self.tier.calls.get());
            p.tier.ticks.set(self.tier.ticks.get());
            let p = Rc::new(p);
            for f in funcs.iter().chain([self]) {
                f.splice.users.borrow_mut().push(Rc::downgrade(&p));
            }
            *self.splice.better.borrow_mut() = Some(p);
            self.splice.built.set(self.tier.ticks.get());
        }
        self.splice.better.borrow().clone()
    }

    /// This prototype with the bodies of the warm functions it calls in place of the calls;
    /// `None` when there are none, or the language keeps its code as it is. Also returns the
    /// functions now part of it.
    fn spliced(&self, lang: &mut L) -> Option<(Proto<L>, Vec<Rc<Proto<L>>>)> {
        if !L::INLINE_CALLS || self.debug.locked() || self.inlined.is_some() || self.code.len() > MAX_CODE / 2
            || self.max_stack as usize > MAX_REGS || !self.protos.is_empty()
            || self.insns().any(|(_, i)| i.op() == Some(Op::LoadBool) && i.c() != 0)
        {
            return None;
        }
        let mut s = Splicer {
            lang,
            blocks: Vec::new(),
            items: Vec::new(),
            labels: Vec::new(),
            consts: self.consts.to_vec(),
            calls: vec![Site { func: 0, parent: 0, pc: 0 }],
            funcs: Vec::new(),
            words: 0,
            regs: self.max_stack as usize,
            heat: self.tier.calls.get().max(self.tier.ticks.get()),
            path: vec![self],
            rates: vec![1.0],
        };
        let regs: Vec<u8> = (0..=255).collect();
        let first = s.body(self, &regs, None, 0, None);
        if s.funcs.is_empty() {
            return None;
        }
        s.finish_blocks();
        s.thread_jumps();
        s.forward_results();

        let mut pcs = Vec::with_capacity(s.items.len() + 1);
        let mut pc = 0;
        for it in &s.items {
            pcs.push(pc);
            pc += it.i.len as usize;
        }
        pcs.push(pc);
        let place = |label: usize| pcs[s.labels[label]];
        let mut map = vec![usize::MAX; self.code.len() + 1];
        for (old, _) in self.insns() {
            map[old] = place(first + old);
        }
        map[self.code.len()] = pc;
        let data = s.lang.moved_data(self, &map)?;

        let mut b = Builder::<L>::new(&self.name, self.nparams, self.vararg);
        let mut spans: Vec<(u32, u32, u32)> = Vec::new();
        for (it, &at) in s.items.iter().zip(&pcs) {
            // Lines are the prototype's own: a callee's instructions are on its call's line.
            let (mut site, mut from) = (it.site, it.from);
            while site != 0 {
                (site, from) = (s.calls[site as usize].parent, s.calls[site as usize].pc);
            }
            b.line(self.line_at(from as usize));
            let follows = spans.last().is_some_and(|&(p, c, f)| c == it.site && f + (at as u32 - p) == it.from);
            if !follows {
                spans.push((at as u32, it.site, it.from));
            }
            let mut i = it.i;
            if i.is_ext() {
                if let (Some(t), Some(k)) = (it.target, L::ext_target_aux(&i)) {
                    *(if k == 1 { &mut i.aux } else { &mut i.aux2 }) = place(t) as u32;
                }
            }
            b.word(i.word);
            if i.len > 1 {
                b.aux(i.aux);
            }
            if i.len > 2 {
                b.aux(i.aux2);
            }
            if let Some(t) = it.target.filter(|_| !i.is_ext()) {
                b.patch(super::Label(at), place(t)).ok()?;
            }
        }
        b.consts = s.consts;
        b.ics = self.ic_count;
        b.bind(self.bind).upvals(self.nupvals).reserve_wide(s.regs);
        let mut p = b.finish(data).ok()?;
        p.ctx_key = self.ctx_key;
        p.debug = self.debug.remapped(&map);
        p.set_param_guards(self.param_guards());
        p.inlined = Some(Box::new(Inlined { calls: s.calls.into(), spans: spans.into() }));
        Some((p, s.funcs))
    }
}
