//! Callees spliced into their caller (`Lang::CALL_FEEDBACK`): when the interpreter saw a call
//! site enter one short loop-free prototype that has native code, the caller's code pushes the
//! callee's frame as a direct call does and then runs the callee's body translated in place,
//! instead of calling its code. The body is translated as the callee's own code is (the same
//! analysis, so the same guards at the same pcs) on the callee's frame; where that code would
//! return an exit word the body jumps to the block the call's word arrives in, so every way out
//! of it is one a direct call has. The site runs the body only while the callee's direct entry
//! is the one it had when the caller was translated: a callee retired for its failing guards
//! takes the spliced copies of its code out of use with it.

use std::rc::Rc;

use lumen_codegen::{Block, Value as V, Variable};

use super::{assumed, declare_vars, Tr, PTR, VS};
use crate::bytecode::jit::analyze::{Analysis, Kind};
use crate::bytecode::{Lang, Proto};

/// Code words of the longest body spliced in, and of all bodies spliced into one caller.
const MAX_WORDS: usize = 64;
const MAX_TOTAL: usize = 192;

/// Splicing is opt-in (`LUMEN_VM_JIT_SPLICE=1`) until it stops costing RayTrace.
fn splicing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LUMEN_VM_JIT_SPLICE").is_ok_and(|v| v == "1"))
}

/// A callee to splice in at a call site.
pub(super) struct Splice<L: Lang> {
    pub q: Rc<Proto<L>>,
    /// Its direct entry now.
    pub entry: usize,
    an: Analysis,
    widen: Vec<u32>,
    ints: Vec<u32>,
    nums: Vec<u32>,
    speculate: bool,
}

/// What the translator holds per prototype: swapped while a spliced body is translated.
struct Unit<'a, L: Lang> {
    p: &'a Proto<L>,
    an: Analysis,
    widen: Vec<u32>,
    ints: Vec<u32>,
    nums: Vec<u32>,
    frame: V,
    consts: V,
    upvals: V,
    budget: Option<Variable>,
    slots: Variable,
    vars: Vec<[Option<Variable>; 3]>,
    cur: usize,
    kv: Vec<Kind>,
    blocks: Vec<Option<Block>>,
    tails: Vec<(Vec<(u8, Kind)>, Block)>,
    status_tails: Vec<(Vec<(u8, Kind)>, Block)>,
    guarded: Vec<u32>,
    read_guards: Vec<(u32, u32, u32)>,
    typed: Option<(usize, Block)>,
    speculate: bool,
    outer: Option<(V, i64)>,
    ret_to: Option<Block>,
}

impl<'a, L: Lang> Tr<'a, '_, L> {
    /// The prototype to splice in at the call at `pc`, if the site has one that qualifies.
    pub(super) fn splice_target(&self, pc: usize) -> Option<Splice<L>> {
        if self.aot || !L::CALL_FEEDBACK || self.outer.is_some() || !splicing() {
            return None;
        }
        let q = self.p.jit.callee_at::<L>(pc)?;
        let (len, entry) = (q.code.len(), q.jit.dentry.get());
        if std::ptr::eq(Rc::as_ptr(&q), self.p)
            || entry == 0
            || q.debug.locked()
            || len > MAX_WORDS
            || self.spliced + len > MAX_TOTAL
            || q.max_stack > 256
        {
            return None;
        }
        let h = q.jit.hints::<L::Value>(&[], None, self.call_epoch);
        let (an, widen, ints, nums) = assumed::<L>(&q, &self.spec, &h).ok()?;
        if !an.headers.is_empty() {
            return None;
        }
        if crate::bytecode::jit::log_enabled() {
            eprintln!("[vm-jit] {}@{pc}: callee {} is spliced in", self.p.name, q.name);
        }
        Some(Splice { q, entry, an, widen, ints, nums, speculate: h.speculate })
    }

    /// Run `s.q`'s body in place of a call of its code, on the frame the call at `R(a)` pushed:
    /// `jf` is its native frame, `consts` and `upvals` what that frame holds. Every path ends in
    /// a jump to `after` with the word the callee's code would have returned.
    pub(super) fn splice(&mut self, s: Splice<L>, jf: V, consts: V, upvals: V, a: usize, after: Block) {
        let Splice { q, an, widen, ints, nums, speculate, .. } = s;
        self.spliced += q.code.len();
        self.inlined.push(Rc::downgrade(&q));
        // SAFETY: `kept` holds the prototype for as long as the translator lives.
        let p: &'a Proto<L> = unsafe { &*Rc::as_ptr(&q) };
        self.kept.push(q);
        let n = p.max_stack as usize;
        let vars = declare_vars(&mut self.fb, &an, &self.spec, n);
        let slots = self.fb.declare_var(PTR);
        let blocks = vec![None; an.insns.len()];
        let mut unit = Unit {
            p,
            an,
            widen,
            ints,
            nums,
            frame: jf,
            consts,
            upvals,
            budget: None,
            slots,
            vars,
            cur: 0,
            kv: vec![Kind::Boxed; n],
            blocks,
            tails: Vec::new(),
            status_tails: Vec::new(),
            guarded: Vec::new(),
            read_guards: Vec::new(),
            typed: None,
            speculate,
            outer: Some((self.frame, (a as i64 + 1) * VS as i64)),
            ret_to: Some(after),
        };
        self.swap_unit(&mut unit);
        self.reload();
        self.entry_at(0, 0);
        if let Err(e) = self.body(None) {
            if self.failed.is_none() {
                self.failed = Some(e);
            }
            if !self.fb.is_filled() {
                let w = self.i64c(0);
                self.ret_word(w);
            }
        }
        self.finish_tail();
        self.swap_unit(&mut unit);
    }

    fn swap_unit(&mut self, u: &mut Unit<'a, L>) {
        use std::mem::swap;
        swap(&mut self.p, &mut u.p);
        swap(&mut self.an, &mut u.an);
        swap(&mut self.widen, &mut u.widen);
        swap(&mut self.ints, &mut u.ints);
        swap(&mut self.nums, &mut u.nums);
        swap(&mut self.frame, &mut u.frame);
        swap(&mut self.consts, &mut u.consts);
        swap(&mut self.upvals, &mut u.upvals);
        swap(&mut self.budget, &mut u.budget);
        swap(&mut self.slots, &mut u.slots);
        swap(&mut self.vars, &mut u.vars);
        swap(&mut self.cur, &mut u.cur);
        swap(&mut self.kv, &mut u.kv);
        swap(&mut self.blocks, &mut u.blocks);
        swap(&mut self.tails, &mut u.tails);
        swap(&mut self.status_tails, &mut u.status_tails);
        swap(&mut self.guarded, &mut u.guarded);
        swap(&mut self.read_guards, &mut u.read_guards);
        swap(&mut self.typed, &mut u.typed);
        swap(&mut self.speculate, &mut u.speculate);
        swap(&mut self.outer, &mut u.outer);
        swap(&mut self.ret_to, &mut u.ret_to);
    }
}
