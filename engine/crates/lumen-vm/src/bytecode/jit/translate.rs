//! Bytecode → `lumen-codegen` IR for one prototype (see the contract in the module above).

use lumen_codegen::{
    AliasClass, BinaryOp, Block, CheckedOp, ConvOp, FloatCC, FuncRef, Function, FunctionBuilder, IntCC, Lane,
    MemFlags, MemKind, Signature, Type, UnaryOp, Value as V, Variable, VectorOp,
};

use super::analyze::{self, Analysis, Assume, Kind, RegSet};
use super::helpers::{self, arith_index};
use super::layout::{layout, Layout};
use super::trace::{Action, Region};
use super::{off, ExtJit, FloatMod, I32Op, Int32Op, IntDivSpec, IntRound, JitSpec, Truth, EXIT_DONE, EXIT_SUSPEND, STATUS_SUSPEND};
use crate::bytecode::insn::Insn;
use crate::bytecode::op::{ArithOp, CmpOp, Op, CMP_NEGATE};
use crate::bytecode::{Lang, Proto};
use crate::exec::native::{HANDLE_AS_I64, PTR, PTR_MEM, U32_AS_PTR};
use crate::exec::tier::{exit, ENTRY_BUDGET, SAFEPOINT_BUDGET, EXIT_ENTRY_FAIL, EXIT_RESUME, EXIT_RETURN, EXIT_THROW};
use crate::value::{VmValue, VALUE_LAYOUT};
use std::rc::Rc;

mod facts;
pub(super) use facts::plain_regs;
mod inline;
mod math;
mod memory;
mod params;
mod scalar;
mod splice;
mod table;

const VS: i32 = VALUE_LAYOUT.size as i32;
const PAYLOAD: i32 = VALUE_LAYOUT.payload_offset as i32;

/// Returns of at most this many values with a frame of at most `MAX_FAST_CLEAR` registers to release
/// finish inline when the caller wants exactly those values.
const MAX_FAST_RETS: usize = 3;
/// About how many IR instructions a code word becomes.
const INSTS_PER_WORD: usize = 24;
const MAX_FAST_CLEAR: usize = 64;

/// What a compile starts from (see [`Assume`]).
pub(crate) struct Hints<'a, V> {
    pub regs: &'a [V],
    pub header: Option<usize>,
    pub widen_pcs: Vec<u32>,
    /// Pcs that speculate on integers (see `ProtoJit::int_pcs`).
    pub int_pcs: Vec<u32>,
    /// Pcs whose integers compute as numbers (see `ProtoJit::num_pcs`).
    pub num_pcs: Vec<u32>,
    pub num_regs: [u64; 4],
    pub widen_regs: [u64; 4],
    /// See `ProtoJit::hole_regs`.
    pub hole_regs: [u64; 4],
    /// Pcs that kept leaving native code where nothing can be widened (see
    /// `ProtoJit::exit_pcs`): loops containing one get no entry.
    pub exit_pcs: Vec<u32>,
    /// Exits whose slow paths keep doing what the code did not expect (`ProtoJit::loose_pcs`).
    pub loose_pcs: Vec<u32>,
    /// [`plain_regs`].
    pub plain: Vec<bool>,
    /// Guard operands of unknown kinds as numbers (off for prototypes asked to run natively,
    /// which take the generic path instead and stay native).
    pub speculate: bool,
    /// `Lang::jit_call_epoch` (0: none).
    pub call_epoch: usize,
    /// Code for an AOT image: no address of the prototype, its caches or this process is
    /// embedded; each is a symbol (`symbol_addr` of an import id [`Rest::syms`] names), and
    /// nothing is inlined from feedback.
    pub aot: bool,
    /// The variables at fixed addresses, by the pc of the instruction that copies them.
    pub slots: Vec<(usize, super::FixedSlot)>,
}

/// What an import id of an AOT compile ([`Hints::aot`]) names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sym {
    /// A helper function or static data of this binary, at this address in the compiling process.
    Code(usize),
    /// The prototype.
    Proto,
    /// `Lang::jit_call_epoch`.
    Epoch,
    /// The inline cache cells of slot `n`.
    Ic(u32),
    /// The ways of call site `n` (`CallCell`s the loader allocates).
    Site(u32),
}

/// Everything of a compile but the IR.
pub(crate) struct Rest {
    /// Helper addresses by import id.
    pub externs: Vec<u64>,
    /// With [`Hints::aot`]: what each import id names.
    pub syms: Vec<Sym>,
    /// Call sites (`Sym::Site`).
    pub sites: u32,
    pub osr: Vec<u32>,
    pub trace: bool,
    /// `(header, last backedge)` of the loops with an entry.
    pub loops: Vec<(u32, u32)>,
    /// `(exit pc, read pc)` of the exits after typed reads that got no number, sorted.
    pub read_guards: Vec<(u32, u32, u32)>,
    pub guarded: Vec<u32>,
    /// `Native::fact_exits`.
    pub fact_exits: Vec<u32>,
    pub entries: Vec<Vec<(u8, Kind)>>,
    /// The call-site caches (`CallCell`s) the code addresses.
    pub cells: Box<dyn std::any::Any>,
}

/// Where a boxed value is copied from.
#[derive(Clone, Copy)]
enum Src {
    Reg(usize),
    Const(usize),
    Upval(usize),
    /// At a pointer plus an offset (a cell's value).
    Mem(V, i32),
}

struct Tr<'a, 'f, L: Lang> {
    p: &'a Proto<L>,
    spec: JitSpec,
    an: Analysis,
    widen: Vec<u32>,
    ints: Vec<u32>,
    nums: Vec<u32>,
    fb: FunctionBuilder<'f>,
    frame: V,
    consts: V,
    upvals: V,
    /// The frame's `Ctx` and its thread.
    interp: V,
    th: V,
    /// The language (`Ctx::lang`).
    lang: V,
    /// Loop turns left before the next periodic safepoint (`Lang::SAFEPOINTS`).
    budget: Option<Variable>,
    lay: Layout,
    slots: Variable,
    /// Per register, a variable for each unboxed kind it takes (`[Num, Int, Bool]`).
    vars: Vec<[Option<Variable>; 3]>,
    /// The instruction being translated and its registers' kinds before it.
    cur: usize,
    /// What is known of the boxed registers, and what was known on the ways to each leader
    /// translated so far (never of one that a later instruction continues at).
    facts: facts::Facts,
    /// The registers that never hold a counted handle (empty: not known).
    plain: Vec<bool>,
    incoming: Vec<Option<Box<facts::Facts>>>,
    back: Vec<bool>,
    /// The instruction being translated brought `facts` up to date itself.
    keep_tags: bool,
    fixed: Vec<(usize, super::FixedSlot)>,
    kv: Vec<Kind>,
    blocks: Vec<Option<Block>>,
    /// Exit blocks by the unboxed registers they write back.
    tails: Vec<(Vec<(u8, Kind)>, Block)>,
    /// Shared helper-status exits by the same signature: they take the status and the exit pc
    /// and pick the exit kind once for every call site.
    status_tails: Vec<(Vec<(u8, Kind)>, Block)>,
    externs: Vec<u64>,
    funcs: Vec<(usize, FuncRef)>,
    guarded: Vec<u32>,
    read_guards: Vec<(u32, u32, u32)>,
    fact_exits: Vec<u32>,
    loose: Vec<u32>,
    /// The destination of the typed read being lowered (written boxed, then unboxed).
    typed: Option<(usize, Block)>,
    speculate: bool,
    cells: Vec<Box<[super::CallCell<L>; super::CALL_WAYS]>>,
    /// Prototypes run in place of a call: held weakly so the address the code compares stays theirs.
    inlined: Vec<std::rc::Weak<Proto<L>>>,
    /// Values whose addresses the code compares.
    pins: Vec<Rc<dyn std::any::Any>>,
    /// Commit guards whose addresses the inlined calls embed.
    inline_checks: Vec<Box<inline::Check<L>>>,
    call_epoch: usize,
    aot: bool,
    syms: Vec<Sym>,
    /// While a spliced callee's body is translated (see `splice`): the caller's frame and the
    /// byte offset of the callee's registers in the caller's.
    outer: Option<(V, i64)>,
    /// Where that body's code leaves with its exit word, in place of returning it.
    ret_to: Option<Block>,
    /// The prototypes spliced in (alive while the translator borrows them) and their code words.
    kept: Vec<Rc<Proto<L>>>,
    spliced: usize,
    /// Why a spliced body could not be translated.
    failed: Option<String>,
}

/// The analysis of `p` under `h`, and the sorted pcs it widens, runs on integers and runs on
/// numbers.
#[allow(clippy::type_complexity)]
fn assumed<L: Lang>(p: &Proto<L>, spec: &JitSpec, h: &Hints<'_, L::Value>) -> Result<(Analysis, Vec<u32>, Vec<u32>, Vec<u32>), String> {
    let mut widen = h.widen_pcs.clone();
    widen.sort_unstable();
    let mut ints = h.int_pcs.clone();
    ints.extend(analyze::int_seeds::<L>(p, spec, h.regs));
    ints.sort_unstable();
    ints.dedup();
    let mut nums = h.num_pcs.clone();
    nums.sort_unstable();
    let assume = Assume {
        regs: h.regs,
        header: h.header,
        widen_pcs: &widen,
        int_pcs: &ints,
        num_pcs: &nums,
        num_regs: RegSet::from_bits(h.num_regs),
        widen_regs: RegSet::from_bits(h.widen_regs),
        hole_regs: RegSet::from_bits(h.hole_regs),
        speculate: h.speculate,
    };
    let an = analyze::analyze(p, spec, &assume)?;
    Ok((an, widen, ints, nums))
}

/// Per register, a variable for each unboxed kind `an` gives it.
fn declare_vars(fb: &mut FunctionBuilder<'_>, an: &Analysis, spec: &JitSpec, n: usize) -> Vec<[Option<Variable>; 3]> {
    (0..n)
        .map(|r| {
            let mut v = [None; 3];
            for (i, ty) in [Type::F64, Type::I64, Type::I32].into_iter().enumerate() {
                // An integer that is a number also has a number variable, for the instructions
                // that read it as one.
                if an.var_kinds[i].contains(r) || (i == 0 && spec.num_ints && an.var_kinds[1].contains(r)) {
                    v[i] = Some(fb.declare_var(ty));
                }
            }
            v
        })
        .collect()
}

pub(crate) fn build<L: Lang>(p: &Proto<L>, h: &Hints<'_, L::Value>) -> Result<(Function, Rest), String> {
    build_region(p, h, None)
}

pub(super) fn build_region<L: Lang>(
    p: &Proto<L>, h: &Hints<'_, L::Value>, region: Option<&Region>,
) -> Result<(Function, Rest), String> {
    let spec = L::JIT.ok_or("no JIT spec")?;
    if L::HAS_INT && spec.int_tag.is_none() {
        return Err("no integer tag".into());
    }
    if p.max_stack > 256 {
        return Err(format!("{} registers", p.max_stack));
    }
    let h_exit_pcs = h.exit_pcs.clone();
    let (an, widen, ints, nums) = assumed(p, &spec, h)?;
    let mut func = Function::new(format!("vm:{}", p.name), Signature::new(vec![PTR], vec![Type::I64]));
    func.reserve(p.code.len() * INSTS_PER_WORD);
    let mut fb = FunctionBuilder::new(&mut func);
    let entry = fb.create_entry_block();
    let frame = fb.block_params(entry)[0];
    // The JIT frame and its interpreter context are always valid while the code runs.
    let ro = MemFlags::new(AliasClass::FRAME).readonly().notrap();
    let consts = fb.load_with(PTR_MEM, frame, off::CONSTS, ro);
    let upvals = fb.load_with(PTR_MEM, frame, off::UPVALS, ro);
    let lay = layout::<L>();
    let interp = fb.load_with(PTR_MEM, frame, lay.jf_interp, ro);
    let th = fb.load_with(PTR_MEM, interp, lay.ctx_th, ro);
    let lang = fb.load_with(PTR_MEM, interp, lay.ctx_lang, ro);
    let slots = fb.declare_var(PTR);
    let budget = L::SAFEPOINTS.then(|| {
        let v = fb.declare_var(Type::I64);
        let full = fb.iconst(Type::I64, SAFEPOINT_BUDGET);
        fb.def_var(v, full);
        v
    });
    let n = p.max_stack as usize;
    let vars = declare_vars(&mut fb, &an, &spec, n);
    let nblocks = an.insns.len();
    let back = Tr::back_targets(p, &an);
    let mut tr = Tr {
        p,
        spec,
        an,
        widen,
        ints: ints.clone(),
        nums,
        fb,
        frame,
        consts,
        upvals,
        interp,
        th,
        budget,
        lang,
        lay,
        slots,
        vars,
        cur: 0,
        facts: facts::Facts::new(n),
        plain: h.plain.clone(),
        incoming: vec![None; nblocks],
        back,
        keep_tags: false,
        fixed: h.slots.clone(),
        kv: vec![Kind::Boxed; n],
        blocks: vec![None; nblocks],
        tails: Vec::new(),
        status_tails: Vec::new(),
        externs: Vec::new(),
        funcs: Vec::new(),
        guarded: Vec::new(),
        read_guards: Vec::new(),
        fact_exits: Vec::new(),
        loose: h.loose_pcs.clone(),
        typed: None,
        speculate: h.speculate,
        cells: Vec::new(),
        inlined: Vec::new(),
        pins: Vec::new(),
        inline_checks: Vec::new(),
        call_epoch: h.call_epoch,
        aot: h.aot,
        syms: Vec::new(),
        outer: None,
        ret_to: None,
        kept: Vec::new(),
        spliced: 0,
        failed: None,
    };
    tr.reload();
    // A loop that leaves native code on every iteration (a generator's `yield`) would pay an
    // entry and an exit per iteration: it gets no entry and stays interpreted when resumed.
    // So does a loop whose code kept leaving it at a pc that nothing can widen.
    let mut loops = Vec::new();
    let (osr, entries) = if let Some(region) = region {
        // This payload has a single OSR entry. Use the original header index
        // for dataflow facts and guard bounds, but publish it as entry 1.
        let h = region.header;
        let e = tr.an.headers.binary_search(&h).map_err(|_| "missing trace header")? + 1;
        loops.push((h as u32, region.back as u32));
        (vec![h as u32], vec![Vec::new(), tr.entry_at(e, h)])
    } else {
        let osr: Vec<u32> = tr
            .an
            .headers
            .iter()
            .map(|&h| {
                let back = analyze::loop_back(&tr.an, h).unwrap_or(h);
                let exits = h_exit_pcs.iter().any(|&x| (h..=back).contains(&(x as usize)));
                if exits || analyze::exits_each_iteration(p, &tr.an, h) {
                    return u32::MAX;
                }
                loops.push((h as u32, back as u32));
                h as u32
            })
            .collect();
        let enter: Vec<bool> = osr.iter().map(|&h| h != u32::MAX).collect();
        let entries = tr.entries(&enter);
        (osr, entries)
    };
    tr.body(region)?;
    if let Some(e) = tr.failed.take() {
        return Err(e);
    }
    tr.finish_tail();
    let Tr {
        externs,
        mut guarded,
        mut read_guards,
        mut fact_exits,
        lay,
        fb,
        cells,
        inlined,
        pins,
        inline_checks,
        syms,
        ..
    } = tr;
    fb.finish();
    classify(&mut func, &lay);
    guarded.sort_unstable();
    guarded.dedup();
    read_guards.sort_unstable();
    read_guards.dedup();
    fact_exits.sort_unstable();
    fact_exits.dedup();
    Ok((
        func,
        Rest {
            externs,
            syms,
            sites: cells.len() as u32,
            trace: region.is_some(),
            osr,
            loops,
            guarded,
            read_guards,
            fact_exits,
            entries,
            cells: Box::new((cells, inlined, pins, inline_checks)),
        },
    ))
}

/// Reference counts of shared handles.
const RC_CLASS: AliasClass = AliasClass(6);

/// Alias classes by address origin: the unit's registers, constants and upvalues, its context
/// and thread, everything else object memory (see `exec::mem_class`).
fn classify(func: &mut Function, lay: &Layout) {
    use crate::exec::mem_class::{Field, Origins};
    let fields = [
        Field { offset: off::SLOTS, class: AliasClass(10), notrap: true },
        Field { offset: off::CONSTS, class: AliasClass(5), notrap: true },
        Field { offset: off::UPVALS, class: AliasClass(12), notrap: true },
        Field { offset: lay.jf_interp, class: AliasClass(9), notrap: true },
        Field { offset: i32::MIN, class: AliasClass(13), notrap: true },
    ];
    crate::exec::mem_class::classify(
        func,
        &Origins {
            header: AliasClass::FRAME,
            fields: &fields,
            derived: &[(3, lay.ctx_th, 4)],
            marked: &[],
            inward: 0,
        },
    );
    // A register is a tag over a payload.
    func.set_cell(AliasClass(10), VS as u8);
}

impl<L: Lang> Tr<'_, '_, L> {
    /// The offset of a `bool`'s byte in the language's values.
    const BOOL: i32 = <L::Value as VmValue>::BOOL_OFFSET as i32;

    // ---- constants, memory --------------------------------------------------------------

    fn i32c(&mut self, v: i64) -> V {
        self.fb.iconst(Type::I32, v)
    }
    fn i64c(&mut self, v: i64) -> V {
        self.fb.iconst(Type::I64, v)
    }
    fn slots(&mut self) -> V {
        self.fb.use_var(self.slots)
    }
    fn reload(&mut self) {
        let flags = MemFlags::new(AliasClass::FRAME);
        let s = match self.outer {
            None => self.fb.load_with(PTR_MEM, self.frame, off::SLOTS, flags),
            // A spliced callee's registers are a window of the caller's: addressed through the
            // caller's frame, so that both reach them as one kind of memory.
            Some((frame, win)) => {
                let own = self.fb.load(PTR_MEM, self.frame, self.lay.jf_slots);
                let w = self.ptrc(win);
                let base = self.fb.binary(BinaryOp::Isub, own, w);
                self.fb.store_with(PTR_MEM, frame, base, off::SLOTS, flags);
                let s = self.fb.load_with(PTR_MEM, frame, off::SLOTS, flags);
                self.fb.binary(BinaryOp::Iadd, s, w)
            }
        };
        self.fb.def_var(self.slots, s);
    }
    /// Leave the code with exit word `w`.
    fn ret_word(&mut self, w: V) {
        match self.ret_to {
            Some(b) => self.fb.jump(b, &[w]),
            None => self.fb.ret(&[w]),
        }
    }
    fn roff(r: usize) -> i32 {
        r as i32 * VS
    }
    fn src_addr(&mut self, s: Src) -> (V, i32) {
        match s {
            Src::Reg(r) => (self.slots(), Self::roff(r)),
            Src::Const(k) => (self.consts, k as i32 * VS),
            Src::Upval(u) => (self.upvals, u as i32 * VS),
            Src::Mem(p, o) => (p, o),
        }
    }
    fn tag_at(&mut self, s: Src) -> V {
        if let (Src::Reg(r), true) = (s, L::JIT_FACTS) {
            if let Some(tag) = self.facts.tags[r] {
                return self.i32c(tag as i64);
            }
        }
        let (b, o) = self.src_addr(s);
        self.fb.load(MemKind::I32U8, b, o)
    }
    fn tag(&mut self, r: usize) -> V {
        self.tag_at(Src::Reg(r))
    }
    fn payload_f64(&mut self, r: usize) -> V {
        let s = self.slots();
        self.fb.load(MemKind::F64, s, Self::roff(r) + PAYLOAD)
    }
    fn store_tag(&mut self, r: usize, tag: u8) {
        let t = self.i32c(tag as i64);
        let s = self.slots();
        self.fb.store(MemKind::I32U8, s, t, Self::roff(r));
    }
    fn raw_num(&mut self, r: usize, v: V) {
        let s = self.slots();
        self.fb.store(MemKind::F64, s, v, Self::roff(r) + PAYLOAD);
        let tag = self.spec.num_tag;
        self.store_tag(r, tag);
    }
    fn payload_i64(&mut self, r: usize) -> V {
        let s = self.slots();
        self.fb.load(MemKind::I64, s, Self::roff(r) + PAYLOAD)
    }
    /// The tag a slot holding an integer has.
    fn int_tag(&self) -> u8 {
        if self.spec.num_ints {
            return self.spec.num_tag;
        }
        self.spec.int_tag.expect("int tag")
    }
    fn raw_int(&mut self, r: usize, v: V) {
        if self.spec.num_ints {
            let f = self.fb.convert(ConvOp::FromSint, Type::F64, v);
            return self.raw_num(r, f);
        }
        let s = self.slots();
        self.fb.store(MemKind::I64, s, v, Self::roff(r) + PAYLOAD);
        let tag = self.int_tag();
        self.store_tag(r, tag);
    }
    fn raw_bool(&mut self, r: usize, v: V) {
        let s = self.slots();
        self.fb.store(MemKind::I32U8, s, v, Self::roff(r) + Self::BOOL);
        self.store_tag(r, <L::Value as VmValue>::BOOL_TAG);
    }
    fn is_tag(&mut self, tag: V, want: u8) -> V {
        let w = self.i32c(want as i64);
        self.fb.icmp(IntCC::Eq, tag, w)
    }
    /// Whether bit `tag` of `mask` is set.
    fn in_mask(&mut self, mask: u64, tag: V) -> V {
        // The lowest tags, or one tag: a compare.
        if mask != 0 && mask & (mask + 1) == 0 {
            let k = self.i32c(mask.trailing_ones() as i64);
            return self.fb.icmp(IntCC::Ult, tag, k);
        }
        if mask.count_ones() == 1 {
            let k = self.i32c(mask.trailing_zeros() as i64);
            return self.fb.icmp(IntCC::Eq, tag, k);
        }
        let t = self.fb.convert(ConvOp::Uext, Type::I64, tag);
        let m = self.i64c(mask as i64);
        let sh = self.fb.binary(BinaryOp::Ushr, m, t);
        let one = self.i64c(1);
        let bit = self.fb.binary(BinaryOp::Band, sh, one);
        let zero = self.i64c(0);
        self.fb.icmp(IntCC::Ne, bit, zero)
    }

    // ---- helpers ------------------------------------------------------------------------

    fn helper(&mut self, addr: usize, params: &[Type], ret: Option<Type>) -> FuncRef {
        if let Some(&(_, f)) = self.funcs.iter().find(|(a, _)| *a == addr) {
            return f;
        }
        let id = self.externs.len() as u32;
        self.externs.push(addr as u64);
        if self.aot {
            self.syms.push(Sym::Code(addr));
        }
        let sig = Signature::new(params.to_vec(), ret.into_iter().collect());
        let f = self.fb.func.import_function(sig, id);
        self.funcs.push((addr, f));
        f
    }
    /// `helper(frame, pc[, x]) -> u32`, reloading the slots after it.
    fn call_pc(&mut self, addr: usize, pc: usize, extra: Option<u32>) -> V {
        let mut params = vec![PTR, Type::I32];
        let pcv = self.i32c(pc as i64);
        let mut args = vec![self.frame, pcv];
        if let Some(x) = extra {
            params.push(Type::I32);
            let xv = self.i32c(x as i64);
            args.push(xv);
        }
        let f = self.helper(addr, &params, Some(Type::I32));
        let r = self.fb.call_fn(f, &args)[0];
        self.reload();
        r
    }

    // ---- exits --------------------------------------------------------------------------

    /// The exit block writing back the unboxed registers `sig`.
    fn exit_tail(&mut self, sig: Vec<(u8, Kind)>) -> Block {
        if let Some((_, b)) = self.tails.iter().find(|(s, _)| *s == sig) {
            return *b;
        }
        let b = self.fb.create_block();
        self.fb.append_block_param(b, Type::I64);
        self.tails.push((sig, b));
        b
    }
    /// Exit at `pc`: the current instruction's, or the next one's after it completed.
    fn exit(&mut self, pc: usize, kind: u64) {
        let w = self.i64c(exit(pc, kind) as i64);
        let here = self.an.insns[self.cur].0;
        let sig = if pc == here { self.an.sig_in(self.cur) } else { self.an.sig_after(self.cur, pc) };
        let t = self.exit_tail(sig);
        self.fb.jump(t, &[w]);
    }
    /// The shared status exit writing back the unboxed registers `sig`.
    fn status_tail(&mut self, sig: Vec<(u8, Kind)>) -> Block {
        if let Some((_, b)) = self.status_tails.iter().find(|(s, _)| *s == sig) {
            return *b;
        }
        let b = self.fb.create_block();
        self.fb.append_block_param(b, Type::I32);
        self.fb.append_block_param(b, Type::I64);
        self.status_tails.push((sig, b));
        b
    }
    /// The exit blocks: write their registers back, return the word.
    fn finish_tail(&mut self) {
        for (sig, t) in std::mem::take(&mut self.status_tails) {
            self.fb.switch_to_block(t);
            self.fb.mark_cold();
            let st = self.fb.block_params(t)[0];
            let at = self.fb.block_params(t)[1];
            let one = self.i32c(1);
            let thrown = self.fb.icmp(IntCC::Eq, st, one);
            let tk = self.i64c(EXIT_THROW as i64);
            let rk = self.i64c(EXIT_RESUME as i64);
            let kind = self.fb.select(thrown, tk, rk);
            let three = self.i32c(STATUS_SUSPEND as i64);
            let suspended = self.fb.icmp(IntCC::Eq, st, three);
            let sk = self.i64c(EXIT_SUSPEND as i64);
            let kind = self.fb.select(suspended, sk, kind);
            let w = self.fb.binary(BinaryOp::Bor, at, kind);
            let tail = self.exit_tail(sig);
            self.fb.jump(tail, &[w]);
        }
        for (sig, t) in std::mem::take(&mut self.tails) {
            self.fb.switch_to_block(t);
            self.fb.mark_cold();
            let w = self.fb.block_params(t)[0];
            for (r, k) in sig {
                self.sync_as(r as usize, k);
            }
            self.ret_word(w);
        }
    }
    /// Continue only when `ok`; else exit to the interpreter at `pc` (a speculation guard).
    fn deopt_unless(&mut self, ok: V, pc: usize) {
        let cont = self.fb.create_block();
        let bad = self.fb.create_block();
        self.fb.brif(ok, cont, &[], bad, &[]);
        self.fb.switch_to_block(bad);
        self.fb.mark_cold();
        self.exit(pc, EXIT_RESUME);
        self.guarded.push(pc as u32);
        self.fb.switch_to_block(cont);
    }
    /// Whether `op` into its own left operand (`R(a) = R(a) +/- R(c) / K(c)` on unboxed integers)
    /// can restore that operand from the result: `Some(true)` for an add.
    fn undoable(&self, op: Op, a: usize, b: usize, c: usize) -> Option<bool> {
        let add = match op {
            Op::Add | Op::AddK => true,
            Op::Sub | Op::SubK => false,
            _ => return None,
        };
        let unboxed = a == b && self.kind(b) == Kind::Int && self.def_kind(a) == Kind::Int;
        (unboxed && (analyze::is_k(op) || c != b)).then_some(add)
    }
    /// [`Self::deopt_unless`] for `z = R(r) +/- y` (`add`: a sum) that overwrites `R(r)`: the exit
    /// recomputes the old `R(r)` from `z` on the cold path, so the old value is dead once the
    /// operation has run and `z` can take its register.
    fn deopt_unless_undo(&mut self, ok: V, pc: usize, r: usize, z: V, y: V, add: bool) {
        let cont = self.fb.create_block();
        let bad = self.fb.create_block();
        self.fb.brif(ok, cont, &[], bad, &[]);
        self.fb.switch_to_block(bad);
        self.fb.mark_cold();
        if let Some(var) = self.var(r) {
            let old = self.fb.binary(if add { BinaryOp::Isub } else { BinaryOp::Iadd }, z, y);
            self.fb.def_var(var, old);
        }
        self.exit(pc, EXIT_RESUME);
        self.guarded.push(pc as u32);
        self.fb.switch_to_block(cont);
    }
    /// A helper status: continue on `STATUS_OK`, throw on `STATUS_THROW`, resume otherwise.
    fn status(&mut self, st: V, pc: usize) {
        let zero = self.i32c(0);
        let ok = self.fb.icmp(IntCC::Eq, st, zero);
        let cont = self.fb.create_block();
        let bad = self.fb.create_block();
        self.fb.brif(ok, cont, &[], bad, &[]);
        self.fb.switch_to_block(bad);
        self.fb.mark_cold();
        let sig = self.an.sig_in(self.cur);
        let tail = self.status_tail(sig);
        let at = self.i64c(exit(pc, EXIT_RESUME) as i64);
        self.fb.jump(tail, &[st, at]);
        self.fb.switch_to_block(cont);
    }
    /// Throw when `st == 2` (the condition helpers).
    fn throw_if_two(&mut self, st: V, pc: usize) {
        let two = self.i32c(2);
        let thrown = self.fb.icmp(IntCC::Eq, st, two);
        let cont = self.fb.create_block();
        let bad = self.fb.create_block();
        self.fb.brif(thrown, bad, &[], cont, &[]);
        self.fb.switch_to_block(bad);
        self.fb.mark_cold();
        self.exit(pc, EXIT_THROW);
        self.fb.switch_to_block(cont);
    }

    // ---- registers ----------------------------------------------------------------------

    /// The kind of register `r` before the current instruction.
    fn kind(&self, r: usize) -> Kind {
        self.kv[r]
    }
    fn n(&self) -> usize {
        self.vars.len()
    }
    fn var_of(&self, r: usize, k: Kind) -> Option<Variable> {
        let i = match k {
            Kind::Num => 0,
            Kind::Int => 1,
            Kind::Bool => 2,
            _ => return None,
        };
        self.vars[r][i]
    }
    /// The variable holding register `r` before the current instruction, if unboxed.
    fn var(&self, r: usize) -> Option<Variable> {
        self.var_of(r, self.kv[r])
    }
    /// The kind the current instruction writes register `r` as.
    fn def_kind(&self, r: usize) -> Kind {
        self.an.kind_def(self.cur, r)
    }
    /// Define unboxed register `r` of kind `k`: a slot that may still own a value releases it
    /// first (the slot of a live unboxed register stays trivial).
    fn def_unboxed(&mut self, r: usize, k: Kind, v: V) -> Result<(), String> {
        let var = self.var_of(r, k).ok_or_else(|| format!("register {r}: no {k:?} variable"))?;
        if self.an.dirty[self.cur].contains(r) {
            self.drop_reg(r);
            let nil = self.spec.nil_tag;
            self.store_tag(r, nil);
        }
        self.fb.def_var(var, v);
        Ok(())
    }
    fn begin(&mut self, k: usize) {
        self.cur = k;
        for r in 0..self.kv.len() {
            self.kv[r] = self.an.kind_in(k, r);
        }
    }
    fn widened(&self, pc: usize) -> bool {
        self.widen.binary_search(&(pc as u32)).is_ok()
    }
    /// Whether the index register `r` of the numeric `for` at `pc` holds an integer: unboxed,
    /// or boxed and guarded (integer feedback).
    fn int_index(&self, r: usize, pc: usize) -> bool {
        self.kind(r) == Kind::Int || (self.kind(r) == Kind::Boxed && self.int_fb(pc))
    }
    /// Whether `pc` speculates on integers (`Hints::int_pcs`).
    fn int_fb(&self, pc: usize) -> bool {
        self.ints.binary_search(&(pc as u32)).is_ok()
    }
    /// Write an unboxed register to its slot (which holds a trivially droppable value).
    fn sync(&mut self, r: usize) {
        // The kind it has, not the one this instruction reads it as (`ints_as_nums`): the
        // conversion of an integer belongs where it is written back, off the hot path.
        let k = self.an.kind_in(self.cur, r);
        self.sync_as(r, k);
    }
    fn sync_as(&mut self, r: usize, k: Kind) {
        let Some(var) = self.var_of(r, k) else { return };
        let v = self.fb.use_var(var);
        match k {
            Kind::Num => self.raw_num(r, v),
            Kind::Int => self.raw_int(r, v),
            _ => self.raw_bool(r, v),
        }
    }
    fn sync_set(&mut self, s: &RegSet) {
        for r in 0..self.n() {
            if s.contains(r) {
                self.sync(r);
            }
        }
    }
    /// Unboxed integer register `r` (variable `var`): the value the analysis knows it holds,
    /// else the variable.
    fn int_val(&mut self, r: usize, var: Variable) -> V {
        match self.an.int_consts[self.cur].iter().find(|&&(c, _)| c as usize == r) {
            Some(&(_, k)) => self.i64c(k),
            None => self.fb.use_var(var),
        }
    }
    /// A numeric operand: the unboxed value (an integer converted), or a boxed slot guarded to
    /// hold a number.
    fn num_in(&mut self, r: usize, pc: usize) -> V {
        match self.var(r) {
            Some(var) if self.kind(r) == Kind::Int => {
                let i = self.int_val(r, var);
                self.fb.convert(ConvOp::FromSint, Type::F64, i)
            }
            Some(var) => self.fb.use_var(var),
            None => {
                let t = self.tag(r);
                let ok = self.is_tag(t, self.spec.num_tag);
                self.deopt_unless(ok, pc);
                self.payload_f64(r)
            }
        }
    }
    /// An integer operand: the unboxed value, or a boxed slot guarded to hold an integer.
    fn int_in(&mut self, r: usize, pc: usize) -> V {
        match self.var(r) {
            Some(var) => self.int_val(r, var),
            None => {
                let t = self.tag(r);
                let ok = self.is_tag(t, self.int_tag());
                self.deopt_unless(ok, pc);
                self.payload_i64(r)
            }
        }
    }
    fn store_int(&mut self, r: usize, v: V) -> Result<(), String> {
        self.store_as(r, Kind::Int, v)
    }
    /// Store unboxed value `v` of kind `k` into register `r`.
    fn store_kind(&mut self, r: usize, k: Kind, v: V) -> Result<(), String> {
        self.store_as(r, k, v)
    }
    fn store_num(&mut self, r: usize, v: V) -> Result<(), String> {
        self.store_as(r, Kind::Num, v)
    }
    fn store_bool(&mut self, r: usize, v: V) -> Result<(), String> {
        self.store_as(r, Kind::Bool, v)
    }
    fn store_as(&mut self, r: usize, k: Kind, v: V) -> Result<(), String> {
        match self.def_kind(r) {
            Kind::Boxed => {
                self.drop_reg(r);
                match k {
                    Kind::Num => self.raw_num(r, v),
                    Kind::Int => self.raw_int(r, v),
                    _ => self.raw_bool(r, v),
                }
                Ok(())
            }
            d if d == k => self.def_unboxed(r, k, v),
            Kind::Num if k == Kind::Int && self.spec.num_ints => {
                let f = self.fb.convert(ConvOp::FromSint, Type::F64, v);
                self.def_unboxed(r, Kind::Num, f)
            }
            d => Err(format!("register {r}: a {k:?} into {d:?}")),
        }
    }
    fn boxed(&self, r: usize) -> Result<(), String> {
        if self.typed.is_some_and(|(t, _)| t == r) {
            return Ok(());
        }
        match self.def_kind(r) {
            Kind::Boxed => Ok(()),
            _ => Err(format!("register {r}: a boxed value into an unboxed register")),
        }
    }

    /// Add one reference to the handle at `base + o` (an rc tag's payload).
    fn rc_inc(&mut self, base: V, o: i32) {
        let ptr = self.fb.load(PTR_MEM, base, o + PAYLOAD);
        self.rc_inc_ptr(ptr);
    }

    /// Add one reference to the counted handle `ptr`.
    fn rc_inc_ptr(&mut self, ptr: V) {
        let rc = self.spec.rc.expect("rc spec");
        let (mk, ty) = if rc.wide { (MemKind::I64, Type::I64) } else { (MemKind::I32, Type::I32) };
        let n = self.fb.load_with(mk, ptr, rc.offset, MemFlags::new(RC_CLASS));
        let one = self.fb.iconst(ty, 1);
        let mut n1 = self.fb.binary(BinaryOp::Iadd, n, one);
        if rc.sticky {
            let zero = self.fb.iconst(ty, 0);
            let wrapped = self.fb.icmp(IntCC::Eq, n1, zero);
            n1 = self.fb.select(wrapped, n, n1);
        }
        self.fb.store_with(mk, ptr, n1, rc.offset, MemFlags::new(RC_CLASS));
    }

    /// Release the value a boxed register holds before it is overwritten with raw stores:
    /// nothing for a trivial tag, an inline decrement of a shared handle, else a helper.
    fn drop_reg(&mut self, r: usize) {
        self.drop_slot(r as i32);
    }

    /// [`Tr::drop_reg`] for slot `idx` of the frame (signed: -1 is the callee slot).
    fn drop_slot(&mut self, idx: i32) {
        if usize::try_from(idx).is_ok_and(|r| self.plain.get(r) == Some(&true)) {
            return;
        }
        let known = usize::try_from(idx).ok().and_then(|r| self.facts.tags.get(r).copied().flatten()).filter(|_| L::JIT_FACTS);
        if known.is_some_and(|t| t < 64 && self.spec.trivial >> t & 1 != 0) {
            return;
        }
        let s = self.slots();
        let t = match known {
            Some(t) => self.i32c(t as i64),
            None => self.fb.load(MemKind::I32U8, s, idx * VS),
        };
        let triv = self.in_mask(self.spec.trivial, t);
        let cont = self.fb.create_block();
        let not_triv = self.fb.create_block();
        let call = self.fb.create_block();
        self.fb.brif(triv, cont, &[], not_triv, &[]);
        self.fb.switch_to_block(not_triv);
        // On wasm the rare drop helper is cheaper than duplicating a full reference-counting
        // slow path at every scalar write, unless the slot is known to hold a handle.
        let handle = |tags: u64| known.is_some_and(|t| t < 64 && tags >> t & 1 != 0);
        if let Some(rc) = self.spec.rc.filter(|rc| !cfg!(target_family = "wasm") || handle(rc.tags)) {
            let is_rc = self.in_mask(rc.tags, t);
            let rcb = self.fb.create_block();
            let dec = self.fb.create_block();
            self.fb.brif(is_rc, rcb, &[], call, &[]);
            self.fb.switch_to_block(rcb);
            let s = self.slots();
            let ptr = self.fb.load(PTR_MEM, s, idx * VS + PAYLOAD);
            let (mk, ty) = if rc.wide { (MemKind::I64, Type::I64) } else { (MemKind::I32, Type::I32) };
            let n = self.fb.load_with(mk, ptr, rc.offset, MemFlags::new(RC_CLASS));
            let one = self.fb.iconst(ty, 1);
            let last = if rc.sticky {
                // Not the last reference and not stuck: 2 <= n < max, one unsigned compare.
                let two = self.fb.iconst(ty, 2);
                let m = self.fb.binary(BinaryOp::Isub, n, two);
                let span = self.fb.iconst(ty, -3);
                self.fb.icmp(IntCC::Uge, m, span)
            } else {
                self.fb.icmp(IntCC::Ule, n, one)
            };
            self.fb.brif(last, call, &[], dec, &[]);
            self.fb.switch_to_block(dec);
            let n1 = self.fb.binary(BinaryOp::Isub, n, one);
            self.fb.store_with(mk, ptr, n1, rc.offset, MemFlags::new(RC_CLASS));
            self.fb.jump(cont, &[]);
        } else {
            self.fb.jump(call, &[]);
        }
        self.fb.switch_to_block(call);
        self.fb.mark_cold();
        let f = self.helper(helpers::h_drop::<L> as helpers::HDrop<L> as usize, &[PTR, Type::I32], None);
        let rv = self.i32c(idx as i64);
        // h_drop writes a single slot. It cannot reenter the VM or move
        // the stack, so the fast and slow arms retain the same slots base.
        self.fb.call_fn(f, &[self.frame, rv]);
        self.fb.jump(cont, &[]);
        self.fb.switch_to_block(cont);
    }

    /// Release what the slots of `regs` hold and make them nil, one helper call per 64
    /// registers (an entry runs once per resume: no inline release per register).
    fn drop_slots_at_entry(&mut self, regs: &[usize]) {
        self.call_drop_mask(regs);
        let nil = self.spec.nil_tag;
        for &r in regs {
            self.store_tag(r, nil);
        }
    }

    /// One `h_drop_mask` call per 64 registers of `regs`.
    fn call_drop_mask(&mut self, regs: &[usize]) {
        let f = self.helper(
            helpers::h_drop_mask::<L> as helpers::HDropMask<L> as usize,
            &[PTR, Type::I32, Type::I64],
            None,
        );
        let words = regs.iter().max().map_or(0, |m| m / 64 + 1);
        for w in 0..words {
            let mask = regs.iter().filter(|&&r| r / 64 == w).fold(0u64, |m, &r| m | 1u64 << (r % 64));
            if mask != 0 {
                let base = self.i32c((w * 64) as i64);
                let bits = self.i64c(mask as i64);
                self.fb.call_fn(f, &[self.frame, base, bits]);
            }
        }
    }

    /// Release what the registers `regs` hold (and make them nil when `nil`): inline for one or
    /// two, else one test of all their tags against the trivial ones and a single masked helper
    /// call when any holds a counted value.
    fn drop_regs(&mut self, regs: &[usize], nil: bool) {
        let nil_tag = self.spec.nil_tag;
        let held: Vec<usize> = regs.iter().copied().filter(|&r| !L::JIT_FACTS || !self.known_trivial(r)).collect();
        if held.len() < regs.len() {
            self.drop_regs(&held, false);
            if nil {
                for &r in regs {
                    self.store_tag(r, nil_tag);
                }
            }
            return;
        }
        if regs.len() < 3 {
            for &r in regs {
                self.drop_reg(r);
                if nil {
                    self.store_tag(r, nil_tag);
                }
            }
            return;
        }
        let s = self.slots();
        let one = self.i64c(1);
        let mut seen: Option<V> = None;
        for &r in regs {
            let t = self.fb.load(MemKind::I32U8, s, Self::roff(r));
            let t = self.fb.convert(ConvOp::Uext, Type::I64, t);
            let bit = self.fb.binary(BinaryOp::Ishl, one, t);
            seen = Some(match seen {
                Some(acc) => self.fb.binary(BinaryOp::Bor, acc, bit),
                None => bit,
            });
        }
        let counted = self.i64c(!self.spec.trivial as i64);
        let hit = self.fb.binary(BinaryOp::Band, seen.expect("registers"), counted);
        let zero = self.i64c(0);
        let any = self.fb.icmp(IntCC::Ne, hit, zero);
        let call = self.fb.create_block();
        let cont = self.fb.create_block();
        self.fb.brif(any, call, &[], cont, &[]);
        self.fb.switch_to_block(call);
        self.fb.mark_cold();
        self.call_drop_mask(regs);
        self.fb.jump(cont, &[]);
        self.fb.switch_to_block(cont);
        if nil {
            for &r in regs {
                self.store_tag(r, nil_tag);
            }
        }
    }

    fn known_trivial(&self, reg: usize) -> bool {
        self.plain.get(reg) == Some(&true) || self.facts.tags[reg].is_some_and(|tag| tag < 64 && self.spec.trivial & (1 << tag) != 0)
    }

    /// The source is either trivial or has already had its reference count incremented.
    fn copy_boxed(&mut self, dst: usize, src: Src) {
        self.drop_reg(dst);
        let (b, o) = self.src_addr(src);
        let w0 = self.fb.load(MemKind::I64, b, o);
        let w1 = self.fb.load(MemKind::I64, b, o + 8);
        let s = self.slots();
        self.fb.store(MemKind::I64, s, w0, Self::roff(dst));
        self.fb.store(MemKind::I64, s, w1, Self::roff(dst) + 8);
    }

    /// Copy the value at `src` into boxed register `dst` (a clone): inline for trivial values
    /// and shared handles, else `fallback` (a helper running the op at `pc`).
    fn move_boxed(&mut self, dst: usize, src: Src, pc: usize, fallback: Fallback) {
        if let Src::Reg(s) = src {
            if s == dst {
                return;
            }
        }
        if let (false, Src::Const(k), Some(rc)) = (self.aot, src, self.spec.rc) {
            // SAFETY: immutable constant, VmValue tag at byte zero. Known
            // counted constants (including functions) need no type dispatch.
            let tag = unsafe { *std::ptr::from_ref(&self.p.consts[k]).cast::<u8>() };
            if tag < 64 && rc.tags & (1 << tag) != 0 {
                let (b, off) = self.src_addr(src);
                self.rc_inc(b, off);
                self.copy_boxed(dst, src);
                return;
            }
        }
        let t = self.tag_at(src);
        let triv = self.in_mask(self.spec.trivial, t);
        let copy = self.fb.create_block();
        let other = self.fb.create_block();
        let cont = self.fb.create_block();
        let slow = self.fb.create_block();
        self.fb.brif(triv, copy, &[], other, &[]);
        self.fb.switch_to_block(other);
        if self.spec.rc.is_some() {
            let rc = self.spec.rc.unwrap();
            let is_rc = self.in_mask(rc.tags, t);
            let inc = self.fb.create_block();
            self.fb.brif(is_rc, inc, &[], slow, &[]);
            self.fb.switch_to_block(inc);
            let (b, o) = self.src_addr(src);
            self.rc_inc(b, o);
            self.fb.jump(copy, &[]);
        } else {
            self.fb.jump(slow, &[]);
        }
        self.fb.switch_to_block(copy);
        self.copy_boxed(dst, src);
        self.fb.jump(cont, &[]);
        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        let st = match fallback {
            Fallback::Op => self.call_pc(helpers::h_op::<L> as helpers::H1<L> as usize, pc, None),
            Fallback::Move(d, s) => {
                let f = self.helper(helpers::h_move::<L> as helpers::H2<L> as usize, &[PTR, Type::I32, Type::I32], Some(Type::I32));
                let dv = self.i32c(d as i64);
                let sv = self.i32c(s as i64);
                let r = self.fb.call_fn(f, &[self.frame, dv, sv])[0];
                self.reload();
                r
            }
        };
        let _ = st;
        self.fb.jump(cont, &[]);
        self.fb.switch_to_block(cont);
    }

    /// Run the op at `pc` through `h_op` (its operands synced first).
    fn generic(&mut self, pc: usize, insn: &Insn) -> Result<(), String> {
        let op = insn.op().ok_or("extension op")?;
        if !L::jit_helper(op) {
            self.exit(pc, EXIT_RESUME);
            return Ok(());
        }
        if let Some(d) = dest_of(op, insn) {
            self.boxed(d)?;
            if op == Op::Method {
                self.boxed(d + 1)?;
            }
        }
        let n = self.n();
        let join = match fast_hook::<L>(op) {
            Some(h) => {
                let operands = analyze::op_uses(self.p, insn, n);
                self.sync_set(&operands);
                let miss = self.call_pc(h, pc, None);
                let join = self.fb.create_block();
                let slow = self.fb.create_block();
                self.fb.brif(miss, slow, &[], join, &[]);
                self.fb.switch_to_block(slow);
                self.fb.mark_cold();
                Some(join)
            }
            None => None,
        };
        let used = uses_of::<L>(self.p, insn, n);
        self.sync_set(&used);
        let st = self.call_pc(op_helper::<L>(op), pc, None);
        self.status(st, pc);
        if let Some(join) = join {
            self.fb.jump(join, &[]);
            self.fb.switch_to_block(join);
        }
        Ok(())
    }

    /// Truthiness of register `r` as I32 0 / 1.
    fn truth(&mut self, r: usize, pc: usize) -> V {
        match (self.var(r), self.kind(r)) {
            (Some(v), Kind::Bool) => return self.fb.use_var(v),
            (Some(v), Kind::Int) => {
                let x = self.int_val(r, v);
                return self.int_truth(x);
            }
            (Some(v), _) => {
                let x = self.fb.use_var(v);
                if let Some(t) = self.num_truth(x) {
                    return t;
                }
                self.sync(r);
                let st = self.call_pc(helpers::h_truthy::<L> as helpers::H2<L> as usize, pc, Some(r as u32));
                self.throw_if_two(st, pc);
                return st;
            }
            _ => {}
        }
        let spec = self.spec;
        let mut tmask = 0u64;
        let mut fmask = 0u64;
        for (t, rule) in spec.truth.iter().enumerate().take(64) {
            match rule {
                Truth::True => tmask |= 1 << t,
                Truth::False => fmask |= 1 << t,
                _ => {}
            }
        }
        let bool_tag = <L::Value as VmValue>::BOOL_TAG;
        let join = self.fb.create_block();
        let res = self.fb.append_block_param(join, Type::I32);
        let t = self.tag(r);
        if spec.truth_of(bool_tag) == Truth::Bool {
            let is_b = self.is_tag(t, bool_tag);
            let bb = self.fb.create_block();
            let next = self.fb.create_block();
            self.fb.brif(is_b, bb, &[], next, &[]);
            self.fb.switch_to_block(bb);
            let s = self.slots();
            let byte = self.fb.load(MemKind::I32U8, s, Self::roff(r) + Self::BOOL);
            self.fb.jump(join, &[byte]);
            self.fb.switch_to_block(next);
        }
        for (mask, val) in [(tmask, 1), (fmask, 0)] {
            if mask != 0 {
                let hit = self.in_mask(mask, t);
                let next = self.fb.create_block();
                let v = self.i32c(val);
                self.fb.brif(hit, join, &[v], next, &[]);
                self.fb.switch_to_block(next);
            }
        }
        if matches!(spec.truth_of(spec.num_tag), Truth::Nonzero | Truth::NonzeroNotNan) {
            let is_n = self.is_tag(t, spec.num_tag);
            let nb = self.fb.create_block();
            let next = self.fb.create_block();
            self.fb.brif(is_n, nb, &[], next, &[]);
            self.fb.switch_to_block(nb);
            let x = self.payload_f64(r);
            let v = self.num_truth(x).expect("numeric truth");
            self.fb.jump(join, &[v]);
            self.fb.switch_to_block(next);
        }
        if let Some(it) = spec.int_tag.filter(|&t| spec.truth_of(t) == Truth::Nonzero) {
            let is_i = self.is_tag(t, it);
            let ib = self.fb.create_block();
            let next = self.fb.create_block();
            self.fb.brif(is_i, ib, &[], next, &[]);
            self.fb.switch_to_block(ib);
            let x = self.payload_i64(r);
            let v = self.int_truth(x);
            self.fb.jump(join, &[v]);
            self.fb.switch_to_block(next);
        }
        if let Some(it) = L::JIT_I32 {
            let is_i = self.is_tag(t, it);
            let ib = self.fb.create_block();
            let next = self.fb.create_block();
            self.fb.brif(is_i, ib, &[], next, &[]);
            self.fb.switch_to_block(ib);
            let x = self.payload_i32(r);
            let z = self.i32c(0);
            let v = self.fb.icmp(IntCC::Ne, x, z);
            self.fb.jump(join, &[v]);
            self.fb.switch_to_block(next);
        }
        let st = self.call_pc(helpers::h_truthy::<L> as helpers::H2<L> as usize, pc, Some(r as u32));
        self.throw_if_two(st, pc);
        self.fb.jump(join, &[st]);
        self.fb.switch_to_block(join);
        res
    }
    /// Truthiness of an unboxed integer as I32 0 / 1.
    fn int_truth(&mut self, x: V) -> V {
        match self.spec.truth_of(self.int_tag()) {
            Truth::Nonzero | Truth::NonzeroNotNan => {
                let z = self.i64c(0);
                self.fb.icmp(IntCC::Ne, x, z)
            }
            Truth::False => self.i32c(0),
            _ => self.i32c(1),
        }
    }
    fn num_truth(&mut self, x: V) -> Option<V> {
        Some(match self.spec.truth_of(self.spec.num_tag) {
            Truth::True => self.i32c(1),
            Truth::False => self.i32c(0),
            Truth::Nonzero => {
                let z = self.fb.f64const(0.0);
                self.fb.fcmp(FloatCC::Ne, x, z)
            }
            Truth::NonzeroNotNan => {
                let z = self.fb.f64const(0.0);
                let nz = self.fb.fcmp(FloatCC::Ne, x, z);
                let ord = self.fb.fcmp(FloatCC::Eq, x, x);
                self.fb.binary(BinaryOp::Band, nz, ord)
            }
            _ => return None,
        })
    }

    // ---- blocks -------------------------------------------------------------------------

    fn block_at(&mut self, pc: usize) -> Block {
        let k = self.an.index(pc);
        match self.blocks[k] {
            Some(b) => b,
            None => {
                let b = self.fb.create_block();
                self.blocks[k] = Some(b);
                b
            }
        }
    }
    /// The block at `pc`, to continue there with what is known now.
    fn to(&mut self, pc: usize) -> Block {
        let k = self.an.index(pc);
        self.edge(k);
        self.block_at(pc)
    }
    fn goto(&mut self, pc: usize) {
        let b = self.to(pc);
        self.fb.jump(b, &[]);
    }
    fn branch(&mut self, cond: V, then_pc: usize, else_pc: usize) {
        let t = self.to(then_pc);
        let e = self.to(else_pc);
        self.fb.brif(cond, t, &[], e, &[]);
    }

    /// The entry dispatch on `frame.resume` and one entry block per entry: guard the unboxed
    /// registers live there, release whatever non-trivial value the slots of the others hold.
    ///
    /// `enter[i]` is whether loop header `i` gets an entry; the others dispatch to one block
    /// that fails the entry.
    fn entries(&mut self, enter: &[bool]) -> Vec<Vec<(u8, Kind)>> {
        let pcs: Vec<usize> = std::iter::once(0).chain(self.an.headers.iter().copied()).collect();
        let has_entry: Vec<bool> = std::iter::once(true).chain(enter.iter().copied()).collect();
        let nope = if has_entry.iter().all(|&l| l) { None } else { Some(self.fb.create_block()) };
        let mut blocks: Vec<Block> = Vec::with_capacity(pcs.len());
        for &l in &has_entry {
            blocks.push(match nope {
                Some(n) if !l => n,
                _ => self.fb.create_block(),
            });
        }
        let resume = self.fb.load(MemKind::I64, self.frame, off::RESUME);
        let idx = self.fb.convert(ConvOp::Wrap, Type::I32, resume);
        let targets: Vec<(Block, Vec<V>)> = blocks.iter().map(|&b| (b, Vec::new())).collect();
        self.fb.br_table(idx, &targets, (blocks[0], &[]));
        let mut info = Vec::new();
        for (e, (&pc, &b)) in pcs.iter().zip(&blocks).enumerate() {
            if !has_entry[e] {
                info.push(Vec::new());
                continue;
            }
            self.fb.switch_to_block(b);
            info.push(self.entry_at(e, pc));
        }
        if let Some(n) = nope {
            self.fb.switch_to_block(n);
            self.fb.mark_cold();
            let w = self.i64c(exit(0, EXIT_ENTRY_FAIL) as i64);
            self.fb.ret(&[w]);
        }
        info
    }

    /// Entry `e` (at `pc`) from the current block: its guards, then the jump to `pc`. Returns
    /// the unboxed registers it guards.
    fn entry_at(&mut self, e: usize, pc: usize) -> Vec<(u8, Kind)> {
        if e == 0 {
            self.param_guards();
        }
        let k = self.an.index(pc);
        let live = self.an.live_in[k];
        let mut regs = Vec::new();
        let fail = self.fb.create_block();
        for r in 0..self.n() {
            let kind = self.an.kind_in(k, r);
            if let (Some(var), true) = (self.var_of(r, kind), live.contains(r)) {
                regs.push((r as u8, kind));
                let t = self.tag(r);
                let want = match kind {
                    Kind::Num => self.spec.num_tag,
                    Kind::Int => self.int_tag(),
                    _ => <L::Value as VmValue>::BOOL_TAG,
                };
                let ok = self.is_tag(t, want);
                let cont = self.fb.create_block();
                self.fb.brif(ok, cont, &[], fail, &[]);
                self.fb.switch_to_block(cont);
                let v = match kind {
                    Kind::Num => self.payload_f64(r),
                    Kind::Int if self.spec.num_ints => {
                        let f = self.payload_f64(r);
                        let bounds = self.an.entry_ints[e].iter().find(|&&(er, _)| er as usize == r).map(|&(_, b)| b);
                        let i = self.num_int(f, bounds.unwrap_or((-(1 << 53), 1 << 53)), fail);
                        // Negative zero is no integer.
                        let bits = self.payload_i64(r);
                        let nz = self.i64c(i64::MIN);
                        let ok = self.fb.icmp(IntCC::Ne, bits, nz);
                        self.guard_or(ok, fail);
                        i
                    }
                    Kind::Int => self.payload_i64(r),
                    _ => {
                        let s = self.slots();
                        self.fb.load(MemKind::I32U8, s, Self::roff(r) + Self::BOOL)
                    }
                };
                self.fb.def_var(var, v);
            }
        }
        let drops: Vec<usize> = self.an.entry_drop[e].iter().filter(|&r| r < self.n()).collect();
        if e == 0 {
            self.drop_regs(&drops, true);
        } else if !drops.is_empty() {
            self.drop_slots_at_entry(&drops);
        }
        for (r, deny) in self.an.entry_holes[e].clone() {
            let t = self.tag(r as usize);
            let bad = self.in_mask(deny, t);
            let cont = self.fb.create_block();
            self.fb.brif(bad, fail, &[], cont, &[]);
            self.fb.switch_to_block(cont);
        }
        if e == 0 {
            self.entry_poll();
        }
        self.goto(pc);
        self.fb.switch_to_block(fail);
        self.fb.mark_cold();
        let w = self.i64c(exit(pc, EXIT_ENTRY_FAIL) as i64);
        self.ret_word(w);
        regs
    }

    /// The safepoint of loop header `pc`, while the thread's attention word is nonzero or
    /// (`Lang::SAFEPOINTS`) every `SAFEPOINT_BUDGET` turns: write the live unboxed registers back
    /// and call `h_poll` with the frame at the header.
    fn poll_check(&mut self, pc: usize) {
        let bits = self.fb.load(MemKind::I32, self.th, layout::<L>().t_attention);
        let zero = self.i32c(0);
        let mut due = self.fb.icmp(IntCC::Ne, bits, zero);
        if let Some(bv) = self.budget {
            let b = self.fb.use_var(bv);
            let one = self.i64c(1);
            let b1 = self.fb.binary(BinaryOp::Isub, b, one);
            self.fb.def_var(bv, b1);
            let z = self.i64c(0);
            let out = self.fb.icmp(IntCC::Sle, b1, z);
            due = self.fb.binary(BinaryOp::Bor, due, out);
        }
        let slow = self.fb.create_block();
        let cont = self.fb.create_block();
        self.fb.brif(due, slow, &[], cont, &[]);
        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        if let Some(bv) = self.budget {
            let full = self.i64c(SAFEPOINT_BUDGET);
            self.fb.def_var(bv, full);
        }
        for (r, k) in self.an.sig_in(self.cur) {
            self.sync_as(r as usize, k);
        }
        let st = self.call_pc(helpers::h_poll::<L> as helpers::H1<L> as usize, pc, None);
        self.status(st, pc);
        self.fb.jump(cont, &[]);
        self.fb.switch_to_block(cont);
    }

    /// The function entry's safepoint, while the thread's attention word is nonzero or
    /// (`Lang::SAFEPOINTS`) every `ENTRY_BUDGET` entries of the thread: recursion without loops
    /// polls too. The registers are still in their slots, so nothing is written back.
    fn entry_poll(&mut self) {
        let lay = layout::<L>();
        let bits = self.fb.load(MemKind::I32, self.th, lay.t_attention);
        let zero = self.i32c(0);
        let mut due = self.fb.icmp(IntCC::Ne, bits, zero);
        if L::SAFEPOINTS {
            let b = self.fb.load(MemKind::I32, self.th, lay.t_entry_budget);
            let one = self.i32c(1);
            let b1 = self.fb.binary(BinaryOp::Isub, b, one);
            self.fb.store(MemKind::I32, self.th, b1, lay.t_entry_budget);
            let out = self.fb.icmp(IntCC::Sle, b1, zero);
            due = self.fb.binary(BinaryOp::Bor, due, out);
        }
        let slow = self.fb.create_block();
        let cont = self.fb.create_block();
        self.fb.brif(due, slow, &[], cont, &[]);
        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        if L::SAFEPOINTS {
            let full = self.i32c(ENTRY_BUDGET as i64);
            self.fb.store(MemKind::I32, self.th, full, lay.t_entry_budget);
        }
        let st = self.call_pc(helpers::h_poll::<L> as helpers::H1<L> as usize, 0, None);
        self.status(st, 0);
        self.fb.jump(cont, &[]);
        self.fb.switch_to_block(cont);
    }

    fn body(&mut self, region: Option<&Region>) -> Result<(), String> {
        let mut emitted = 0;
        for k in 0..self.an.insns.len() {
            if k < emitted || !self.an.reachable[k] {
                continue;
            }
            let (pc, insn) = self.an.insns[k];
            let action = region.map_or(Action::Emit, |r| r.actions[pc]);
            if action == Action::Skip {
                continue;
            }
            if self.an.leader[k] {
                let b = self.block_at(pc);
                if !self.fb.is_filled() {
                    self.edge(k);
                    self.fb.jump(b, &[]);
                }
                self.fb.switch_to_block(b);
                self.enter(k);
            } else if self.fb.is_filled() {
                continue;
            }
            if self.may_jump(k) {
                self.forget_writes(k);
            }
            self.keep_tags = false;
            self.begin(k);
            if action == Action::Exit {
                // No part of this instruction has executed. Sync the live-in
                // values before the interpreter resumes at the target itself.
                self.exit(pc, EXIT_RESUME);
                continue;
            }
            if self.an.leader[k] && self.an.headers.binary_search(&pc).is_ok() {
                self.poll_check(pc);
            }
            if self.spec.num_ints {
                self.ints_as_nums(&insn);
            }
            if !(insn.is_ext() && self.ext_run(k, region)) {
                self.op(pc, &insn, region).map_err(|e| format!("{e} (pc {pc}, {:?})", insn.op()))?;
            }
            // An extension run or a call with a fused adoption can consume
            // more than one instruction, never crossing a region boundary.
            emitted = self.cur + 1;
            if !self.keep_tags {
                (k..emitted).for_each(|k| self.forget_writes(k));
            }
            let (last, i) = self.an.insns[self.cur];
            let next = last + i.len as usize;
            if !self.fb.is_filled() && next < self.p.code.len() {
                let nk = self.an.at[next];
                if nk != u32::MAX && self.an.leader[nk as usize] && !self.an.reachable[nk as usize] {
                    // Falls into code native flow never reaches otherwise: leave there.
                    self.exit(next, EXIT_RESUME);
                }
            }
        }
        Ok(())
    }

    /// Integer operands the instruction does not read as integers become numbers for it
    /// (`JitSpec::num_ints`).
    fn ints_as_nums(&mut self, insn: &Insn) {
        let keep = self.int_operands(insn);
        for r in analyze::op_uses(self.p, insn, self.n()).iter() {
            if r >= self.n() || self.kv[r] != Kind::Int || keep.contains(r) {
                continue;
            }
            let (Some(iv), Some(nv)) = (self.vars[r][1], self.vars[r][0]) else { continue };
            let i = self.int_val(r, iv);
            let f = self.fb.convert(ConvOp::FromSint, Type::F64, i);
            self.fb.def_var(nv, f);
            self.kv[r] = Kind::Num;
        }
    }

    /// The operands `insn` reads as integers when they are unboxed ones.
    fn int_operands(&self, insn: &Insn) -> RegSet {
        let mut s = RegSet::default();
        let (a, b, c) = (insn.a(), insn.b(), insn.c());
        match insn.op() {
            Some(Op::Move | Op::Not | Op::Neg | Op::AddK | Op::SubK | Op::MulK | Op::DivK | Op::IDivK | Op::ModK | Op::PowK) => s.insert(b),
            Some(
                Op::Add | Op::Sub | Op::Mul | Op::Div | Op::IDiv | Op::Mod | Op::Pow | Op::Eq | Op::Ne | Op::Lt | Op::Le | Op::Gt
                | Op::Ge,
            ) => {
                s.insert(b);
                s.insert(c);
            }
            Some(Op::JumpIf | Op::JumpIfNot) => s.insert(a),
            Some(Op::JumpIfEq | Op::JumpIfNe | Op::JumpIfLt | Op::JumpIfLe | Op::JumpIfGt | Op::JumpIfGe) => {
                s.insert(a);
                s.insert((insn.aux & 0xff) as usize);
            }
            Some(Op::GetIndex | Op::SetIndex) if self.index_takes_int() => s.insert(c),
            Some(_) => {}
            None => match L::jit_ext(insn) {
                ExtJit::Int32 { x, y, .. } => {
                    s.insert(x as usize);
                    s.insert(y as usize);
                }
                // A checked move copies its source's kind (`analyze::writes`), as `Op::Move` does.
                ExtJit::Move { src, .. } => s.insert(src as usize),
                // The registers it leaves as they are keep their kinds.
                ExtJit::Pass { reg, writes, .. } => {
                    s.insert(reg as usize);
                    if let Some((first, count)) = writes {
                        for r in first as usize..first as usize + count as usize {
                            s.insert(r);
                        }
                    }
                }
                _ => {}
            },
        }
        s
    }

    /// The integer within `bounds` the number `f` is (else to `miss`). Negative zero passes as
    /// zero.
    fn num_int(&mut self, f: V, bounds: (i64, i64), miss: Block) -> V {
        let i = self.fb.convert(ConvOp::ToSintSat, Type::I64, f);
        let back = self.fb.convert(ConvOp::FromSint, Type::F64, i);
        let exact = self.fb.fcmp(FloatCC::Eq, back, f);
        self.guard_or(exact, miss);
        let lo = self.i64c(bounds.0);
        let t = self.fb.binary(BinaryOp::Isub, i, lo);
        let span = self.i64c(bounds.1 - bounds.0);
        let ok = self.fb.icmp(IntCC::Ule, t, span);
        self.guard_or(ok, miss);
        i
    }

    /// Whether integer `i` is within the magnitude a number keeps exact (2^53).
    fn num_int_range(&mut self, i: V) -> V {
        let lim = self.i64c(1 << 53);
        let t = self.fb.binary(BinaryOp::Iadd, i, lim);
        let top = self.i64c(1 << 54);
        self.fb.icmp(IntCC::Ule, t, top)
    }

    fn op(&mut self, pc: usize, insn: &Insn, region: Option<&Region>) -> Result<(), String> {
        let Some(op) = insn.op() else {
            return self.ext(pc, insn);
        };
        let (a, b, c) = (insn.a(), insn.b(), insn.c());
        let next = pc + insn.len as usize;
        match op {
            Op::AddI32 | Op::SubI32 | Op::MulI32 | Op::DivI32 | Op::RemI32 if L::TYPED_ARITH => {
                let int_op = match op {
                    Op::AddI32 => I32Op::Add,
                    Op::SubI32 => I32Op::Sub,
                    Op::MulI32 => I32Op::Mul,
                    Op::DivI32 => I32Op::Div,
                    _ => I32Op::Rem,
                };
                self.i32_op(pc, insn, int_op, a, b, c, None)?;
            }
            Op::AddF32 | Op::SubF32 | Op::MulF32 | Op::DivF32 | Op::RemF32 if L::TYPED_ARITH => {
                self.f32_op(pc, insn, op)?;
            }
            Op::AddI32 | Op::SubI32 | Op::MulI32 | Op::DivI32 | Op::RemI32
            | Op::AddF32 | Op::SubF32 | Op::MulF32 | Op::DivF32 | Op::RemF32 => self.generic(pc, insn)?,
            Op::AddI64 | Op::SubI64 | Op::MulI64 | Op::DivI64 | Op::RemI64
            | Op::AddF64 | Op::SubF64 | Op::MulF64 | Op::DivF64 | Op::RemF64 => {
                unreachable!("64-bit arithmetic normalized during analysis")
            }
            Op::Nop | Op::Capture => {}
            Op::Move => match (self.def_kind(a), self.var(b)) {
                (_, Some(vb)) => {
                    let v = self.fb.use_var(vb);
                    self.store_kind(a, self.kind(b), v)?;
                }
                (Kind::Boxed, None) => {
                    if self.known_trivial(b) {
                        self.move_trivial(a, b);
                    } else {
                        self.move_boxed(a, Src::Reg(b), pc, Fallback::Move(a, b));
                    }
                    if !self.known_trivial(b) {
                        (self.facts.tags[a], self.facts.held[a]) = (self.facts.tags[b], self.facts.held[b]);
                    }
                    self.keep_tags = true;
                }
                (_, None) => return Err(format!("move of boxed {b} into unboxed {a}")),
            },
            Op::LoadNil => {
                for r in a..=a + b {
                    self.boxed(r)?;
                }
                let regs: Vec<usize> = (a..=a + b).collect();
                self.drop_regs(&regs, true);
                for r in regs {
                    self.facts.forget(r);
                    self.facts.tags[r] = Some(self.spec.nil_tag);
                }
                self.keep_tags = true;
            }
            Op::LoadBool => {
                let v = self.i32c((b != 0) as i64);
                self.store_bool(a, v)?;
                if c != 0 {
                    self.goto(insn.target(pc).ok_or("LoadBool target")?);
                }
            }
            Op::LoadInt => {
                let k = L::from_int(insn.d() as i64);
                let as_num = self.spec.num_ints && self.def_kind(a) != Kind::Int;
                if let Some(i) = analyze::int_const::<L>(&self.spec, &k).filter(|_| !as_num) {
                    let v = self.i64c(i);
                    self.store_int(a, v)?;
                } else {
                    let x = L::num(&k).ok_or("LoadInt makes no number")?;
                    let v = self.fb.f64const(x);
                    self.store_num(a, v)?;
                }
            }
            Op::LoadK | Op::LoadKX => {
                let k = if op == Op::LoadK { insn.du() } else { insn.aux as usize };
                let as_int = self.spec.num_ints && self.def_kind(a) == Kind::Int;
                match L::num(&self.p.consts[k]).filter(|_| !as_int) {
                    Some(x) => {
                        let v = self.fb.f64const(x);
                        self.store_num(a, v)?;
                    }
                    None => match analyze::int_const::<L>(&self.spec, &self.p.consts[k]) {
                        Some(i) => {
                            let v = self.i64c(i);
                            self.store_int(a, v)?;
                        }
                        None => {
                            self.boxed(a)?;
                            // Constant tags are fixed. A bit-copy constant needs neither a
                            // source tag test nor a clone helper in the generated code.
                            if L::trivial(&self.p.consts[k]) {
                                self.load_trivial(a, k);
                            } else {
                                self.move_boxed(a, Src::Const(k), pc, Fallback::Op);
                                self.facts.forget(a);
                                if !self.aot {
                                    // SAFETY: a `VmValue` has its tag at byte zero.
                                    self.facts.tags[a] = Some(unsafe { *std::ptr::from_ref(&self.p.consts[k]).cast::<u8>() });
                                }
                                self.keep_tags = true;
                            }
                        }
                    },
                }
            }
            Op::GetUpval => {
                self.boxed(a)?;
                self.move_boxed(a, Src::Upval(b), pc, Fallback::Op);
            }
            Op::GetUpvalCell | Op::GetCell if self.spec.cell.is_some() && !(op == Op::GetCell && a == b) => {
                self.boxed(a)?;
                let cell = self.spec.cell.unwrap();
                let src = if op == Op::GetCell { Src::Reg(b) } else { Src::Upval(b) };
                let t = self.tag_at(src);
                let is_cell = self.is_tag(t, cell.tag);
                let fast = self.fb.create_block();
                let slow = self.fb.create_block();
                let join = self.fb.create_block();
                self.fb.brif(is_cell, fast, &[], slow, &[]);
                self.fb.switch_to_block(fast);
                let (base, o) = self.src_addr(src);
                let ptr = self.fb.load(PTR_MEM, base, o + PAYLOAD);
                self.move_boxed(a, Src::Mem(ptr, (cell.offset)()), pc, Fallback::Op);
                self.fb.jump(join, &[]);
                self.fb.switch_to_block(slow);
                self.fb.mark_cold();
                self.generic(pc, insn)?;
                if !self.fb.is_filled() {
                    self.fb.jump(join, &[]);
                }
                self.fb.switch_to_block(join);
            }
            Op::GetIndex | Op::GetField if self.def_kind(a) == Kind::Num => self.typed_read(pc, insn, next)?,
            Op::GetIndex if self.get_index_inlines(insn) => self.get_index_inline(pc, insn)?,
            Op::SetIndex if self.set_index_inlines(insn) => self.set_index_inline(pc, insn)?,
            Op::GetIndex if self.get_index_elem_inlines(insn) => self.get_index_elem(pc, insn)?,
            Op::SetIndex if self.set_index_elem_inlines(insn) => self.set_index_elem(pc, insn)?,
            Op::Len if self.len_inlines(insn) => self.len_inline(pc, insn)?,
            Op::GetField if self.num_field_inlines(insn) => self.num_field_get(pc, insn, next)?,
            Op::GetField if self.get_field_inlines(insn) => self.get_field_inline(pc, insn)?,
            Op::GetField if self.ic_field_inlines(insn) => self.ic_field_get(pc, insn)?,
            Op::SetField if self.set_field_inlines(insn) => self.set_field_inline(pc, insn)?,
            Op::SetField if self.ic_field_set_inlines(insn) => self.ic_field_set(pc, insn)?,
            Op::GetField if self.slot_field_inlines(insn) => self.slot_field_get(pc, insn)?,
            Op::SetField if self.slot_field_set_inlines(insn) => self.slot_field_set(pc, insn)?,
            Op::GetGlobal if self.slot_global_inlines() => self.slot_global_get(pc, insn)?,
            Op::GetUpvalCell | Op::SetUpvalCell | Op::NewCell | Op::GetCell | Op::SetCell | Op::NewClosure
            | Op::GetGlobal | Op::SetGlobal | Op::GetIndex | Op::SetIndex | Op::GetField | Op::SetField
            | Op::Method | Op::Len | Op::Concat | Op::PushHandler | Op::PopHandler => {
                self.generic(pc, insn)?;
                if op == Op::NewClosure && !self.fb.is_filled() {
                    let skip = self.p.protos[insn.du()].nupvals as usize;
                    if skip > 0 {
                        self.goto(next + skip);
                    }
                }
            }
            Op::Add | Op::Sub | Op::Mul | Op::Div | Op::IDiv | Op::Mod | Op::Pow | Op::AddK | Op::SubK
            | Op::MulK | Op::DivK | Op::IDivK | Op::ModK | Op::PowK | Op::Neg => {
                let widened = self.widened(pc);
                let ints = self.ints.binary_search(&(pc as u32)).is_ok();
                let nums = self.nums.binary_search(&(pc as u32)).is_ok();
                if analyze::arith_int(self.p, &self.spec, insn, &self.kv, widened, ints, nums) {
                    return self.int_arith(pc, op, a, b, c);
                }
                if !analyze::arith_numeric(self.p, &self.spec, insn, &self.kv, widened, self.speculate, ints) {
                    if (widened || !self.speculate) && self.int_dispatch_ok(op, a, b, c) {
                        return self.int_arith_dispatch(pc, insn, op, a, b, c);
                    }
                    if self.vec_arith_ok(op, b, c) {
                        return self.vec_arith(pc, insn, op, a, b, c);
                    }
                    return self.generic(pc, insn);
                }
                let x = self.num_in(b, pc);
                if op == Op::Neg {
                    let z = self.fb.unary(UnaryOp::Fneg, x);
                    return self.store_num(a, z);
                }
                let y = if analyze::is_k(op) {
                    let k = L::num(&self.p.consts[c]).ok_or("constant operand")?;
                    self.fb.f64const(k)
                } else {
                    self.num_in(c, pc)
                };
                let aop = ArithOp::of(op).ok_or("arith")?;
                let z = if self.spec.is_ieee(aop) {
                    let bop = match aop {
                        ArithOp::Add => BinaryOp::Fadd,
                        ArithOp::Sub => BinaryOp::Fsub,
                        ArithOp::Mul => BinaryOp::Fmul,
                        ArithOp::Div => BinaryOp::Fdiv,
                        _ => return Err(format!("{aop:?} is not an IEEE operation")),
                    };
                    self.fb.binary(bop, x, y)
                } else if let (ArithOp::Mod, Some(fm)) = (aop, self.spec.float_mod) {
                    self.float_mod(pc, fm, x, y)
                } else {
                    self.num_helper(pc, aop, x, y)
                };
                self.store_num(a, z)?;
            }
            Op::Not => {
                let t = self.truth(b, pc);
                let one = self.i32c(1);
                let n = self.fb.binary(BinaryOp::Bxor, t, one);
                self.store_bool(a, n)?;
            }
            Op::Eq | Op::Ne | Op::Lt | Op::Le | Op::Gt | Op::Ge => {
                let cc = fcc(CmpOp::of(op).ok_or("cmp")?);
                let widened = self.widened(pc);
                if !widened && analyze::cmp_unboxed(&self.spec, insn, &self.kv) && self.kind(b) == Kind::Int && self.kind(c) == Kind::Int {
                    let (x, y) = (self.int_in(b, pc), self.int_in(c, pc));
                    let z = self.fb.icmp(icc(CmpOp::of(op).ok_or("cmp")?), x, y);
                    return self.store_bool(a, z);
                }
                if !widened && analyze::cmp_unboxed(&self.spec, insn, &self.kv) {
                    let x = self.num_in(b, pc);
                    let y = self.num_in(c, pc);
                    let z = self.fb.fcmp(cc, x, y);
                    return self.store_bool(a, z);
                }
                if !widened && self.int_mix(b, c) {
                    self.boxed(a)?;
                    let icc = icc(CmpOp::of(op).ok_or("cmp")?);
                    let (fast, slow) = self.int_pair_split(b, c);
                    let join = self.fb.create_block();
                    self.fb.switch_to_block(fast);
                    let (x, y) = (self.int_unguarded(b), self.int_unguarded(c));
                    let z = self.fb.icmp(icc, x, y);
                    self.store_bool(a, z)?;
                    self.fb.jump(join, &[]);
                    self.fb.switch_to_block(slow);
                    if self.kind(b) == Kind::Boxed && self.kind(c) == Kind::Boxed {
                        let (fast, slow) = self.num_pair_split(b, c);
                        self.fb.switch_to_block(fast);
                        let (x, y) = (self.num_unguarded(b), self.num_unguarded(c));
                        let z = self.fb.fcmp(cc, x, y);
                        self.store_bool(a, z)?;
                        self.fb.jump(join, &[]);
                        self.fb.switch_to_block(slow);
                    }
                    self.generic(pc, insn)?;
                    if !self.fb.is_filled() {
                        self.fb.jump(join, &[]);
                    }
                    self.fb.switch_to_block(join);
                    return Ok(());
                }
                if widened || self.unboxed_other(b) || self.unboxed_other(c) {
                    return self.generic(pc, insn);
                }
                self.boxed(a)?;
                let (fast, slow) = self.num_pair_split(b, c);
                let join = self.fb.create_block();
                self.fb.switch_to_block(fast);
                let (x, y) = (self.num_unguarded(b), self.num_unguarded(c));
                let z = self.fb.fcmp(cc, x, y);
                self.store_bool(a, z)?;
                self.fb.jump(join, &[]);
                self.fb.switch_to_block(slow);
                self.generic(pc, insn)?;
                if !self.fb.is_filled() {
                    self.fb.jump(join, &[]);
                }
                self.fb.switch_to_block(join);
            }
            Op::Jump | Op::JumpBack | Op::JumpX => self.goto(insn.target(pc).ok_or("jump target")?),
            Op::JumpIf | Op::JumpIfNot => {
                let t = self.truth(a, pc);
                let target = insn.target(pc).ok_or("jump target")?;
                if op == Op::JumpIf {
                    self.branch(t, target, next);
                } else {
                    self.branch(t, next, target);
                }
            }
            Op::JumpIfEq | Op::JumpIfNe | Op::JumpIfLt | Op::JumpIfLe | Op::JumpIfGt | Op::JumpIfGe => {
                let cc = fcc(CmpOp::of(op).ok_or("cmp")?);
                let y = (insn.aux & 0xff) as usize;
                let negate = insn.aux & CMP_NEGATE != 0;
                let target = insn.target(pc).ok_or("jump target")?;
                let t = if self.kind(a) == Kind::Num && self.kind(y) == Kind::Num {
                    let (xv, yv) = (self.num_in(a, pc), self.num_in(y, pc));
                    self.fb.fcmp(cc, xv, yv)
                } else if self.kind(a) == Kind::Int && self.kind(y) == Kind::Int {
                    let (xv, yv) = (self.int_in(a, pc), self.int_in(y, pc));
                    self.fb.icmp(icc(CmpOp::of(op).ok_or("cmp")?), xv, yv)
                } else if self.int_mix(a, y) {
                    let icc = icc(CmpOp::of(op).ok_or("cmp")?);
                    let join = self.fb.create_block();
                    let res = self.fb.append_block_param(join, Type::I32);
                    self.i32_compare_split(a, y, icc, join);
                    self.f32_compare_split(a, y, cc, join);
                    let (fast, other) = self.int_pair_split(a, y);
                    self.fb.switch_to_block(fast);
                    let (xv, yv) = (self.int_unguarded(a), self.int_unguarded(y));
                    let z = self.fb.icmp(icc, xv, yv);
                    self.fb.jump(join, &[z]);
                    self.fb.switch_to_block(other);
                    if self.kind(a) == Kind::Boxed && self.kind(y) == Kind::Boxed {
                        let (fast, slow) = self.num_pair_split(a, y);
                        self.fb.switch_to_block(fast);
                        let (xv, yv) = (self.num_unguarded(a), self.num_unguarded(y));
                        let z = self.fb.fcmp(cc, xv, yv);
                        self.fb.jump(join, &[z]);
                        self.fb.switch_to_block(slow);
                        self.eq_by_tags_split(a, y, op, join);
                    }
                    let st = self.cmp_helper(pc, a, y);
                    self.fb.jump(join, &[st]);
                    self.fb.switch_to_block(join);
                    res
                } else if !self.unboxed_other(a) && !self.unboxed_other(y) {
                    let join = self.fb.create_block();
                    let res = self.fb.append_block_param(join, Type::I32);
                    self.i32_compare_split(a, y, icc(CmpOp::of(op).ok_or("cmp")?), join);
                    self.f32_compare_split(a, y, cc, join);
                    let (fast, slow) = self.num_pair_split(a, y);
                    self.fb.switch_to_block(fast);
                    let (xv, yv) = (self.num_unguarded(a), self.num_unguarded(y));
                    let z = self.fb.fcmp(cc, xv, yv);
                    self.fb.jump(join, &[z]);
                    self.fb.switch_to_block(slow);
                    self.eq_by_tags_split(a, y, op, join);
                    let st = self.cmp_helper(pc, a, y);
                    self.fb.jump(join, &[st]);
                    self.fb.switch_to_block(join);
                    res
                } else {
                    self.cmp_helper(pc, a, y)
                };
                if negate {
                    self.branch(t, next, target);
                } else {
                    self.branch(t, target, next);
                }
            }
            Op::Call => {
                let used = uses_of::<L>(self.p, insn, self.n());
                if c == 2 && L::jit_helper(op) && b.checked_sub(1).is_some_and(|n| self.math_call(pc, a, n, &used)) {
                    return Ok(());
                }
                self.sync_set(&used);
                if !L::jit_helper(op) {
                    self.exit(pc, EXIT_RESUME);
                    return Ok(());
                }
                if self.spec.call.is_some() {
                    if b == 0 || !self.inline_memory_call(pc, a, b - 1, c, region)? {
                        self.direct_call(pc, a, b.checked_sub(1), c);
                    }
                } else {
                    let st = self.call_pc(helpers::h_call::<L> as helpers::H1<L> as usize, pc, None);
                    self.status(st, pc);
                }
            }
            Op::Return => {
                let counted = (0..self.n()).filter(|&r| self.plain.get(r) != Some(&true)).count();
                if b != 0 && b - 1 <= MAX_FAST_RETS && !self.p.vararg && counted <= MAX_FAST_CLEAR {
                    self.fast_return(pc, a, b - 1);
                } else {
                    self.exit(pc, EXIT_RETURN);
                }
            }
            Op::TailCall | Op::Varargs | Op::Yield => self.exit(pc, EXIT_RESUME),
            Op::MoveFrom | Op::MoveTo => return Err("wide register".into()),
            Op::ForNPrep if analyze::int_loop(&self.kv, a, !self.widened(pc), self.int_fb(pc)) && self.int_index(a + 2, pc) => {
                let lim = self.int_in(a, pc);
                let step = self.int_in(a + 1, pc);
                let i = self.int_in(a + 2, pc);
                let go = self.int_in_range(step, i, lim);
                self.branch(go, next, insn.target(pc).ok_or("for target")?);
            }
            Op::ForNLoop if analyze::int_loop(&self.kv, a, !self.widened(pc), self.int_fb(pc)) && self.int_index(a + 2, pc) => {
                let lim = self.int_in(a, pc);
                let step = self.int_in(a + 1, pc);
                let i = self.int_in(a + 2, pc);
                let (n, ov) = self.checked_i64(CheckedOp::IaddOv, i, step);
                let out = self.to(next);
                let no = self.fb.create_block();
                self.fb.brif(ov, out, &[], no, &[]);
                self.fb.switch_to_block(no);
                let go = self.int_in_range(step, n, lim);
                let cont = self.fb.create_block();
                self.fb.brif(go, cont, &[], out, &[]);
                self.fb.switch_to_block(cont);
                self.store_int(a + 2, n)?;
                self.goto(insn.target(pc).ok_or("for target")?);
            }
            Op::ForNPrep => {
                let lim = self.num_in(a, pc);
                let step = self.num_in(a + 1, pc);
                let i = self.num_in(a + 2, pc);
                let go = self.in_range(step, i, lim);
                self.branch(go, next, insn.target(pc).ok_or("for target")?);
            }
            Op::ForNLoop => {

                let lim = self.num_in(a, pc);
                let step = self.num_in(a + 1, pc);
                let i = self.num_in(a + 2, pc);
                let n = self.fb.binary(BinaryOp::Fadd, i, step);
                let go = self.in_range(step, n, lim);
                let cont = self.fb.create_block();
                let out = self.to(next);
                self.fb.brif(go, cont, &[], out, &[]);
                self.fb.switch_to_block(cont);
                self.store_num(a + 2, n)?;
                self.goto(insn.target(pc).ok_or("for target")?);
            }
            Op::ForGenPrep => {
                for r in a..a + 3 {
                    self.boxed(r)?;
                }
                let n = self.n();
                let used = uses_of::<L>(self.p, insn, n);
                self.sync_set(&used);
                let st = self.call_pc(helpers::h_op::<L> as helpers::H1<L> as usize, pc, None);
                self.status(st, pc);
                self.goto(insn.target(pc).ok_or("for target")?);
            }
            Op::ForGenCall => {
                let n = self.n();
                let mut s = RegSet::default();
                for r in a..n {
                    s.insert(r);
                }
                self.sync_set(&s);
                let st = self.call_pc(helpers::h_forgen::<L> as helpers::H1<L> as usize, pc, None);
                self.status(st, pc);
            }
            Op::ForGenLoop => {
                self.boxed(a + 2)?;
                self.boxed(a + 3)?;
                let t = self.tag(a + 3);
                let nil = self.i32c(self.spec.nil_tag as i64);
                let more = self.fb.icmp(IntCC::Ne, t, nil);
                let mv = self.fb.create_block();
                let out = self.to(next);
                self.fb.brif(more, mv, &[], out, &[]);
                self.fb.switch_to_block(mv);
                self.move_boxed(a + 2, Src::Reg(a + 3), pc, Fallback::Move(a + 2, a + 3));
                self.goto(insn.target(pc).ok_or("for target")?);
            }
        }
        Ok(())
    }

    /// `l op r` on I64, wrapping, and whether it overflowed (I32 0 / 1). A product counts as
    /// overflowing unless both operands fit in 32 bits.
    fn checked_i64(&mut self, op: CheckedOp, l: V, r: V) -> (V, V) {
        match op {
            CheckedOp::IaddOv | CheckedOp::IsubOv => self.fb.checked_binary(op, l, r),
            CheckedOp::ImulOv => {
                let z = self.fb.binary(BinaryOp::Imul, l, r);
                let bias = self.i64c(1 << 31);
                let max = self.i64c(u32::MAX as i64);
                let mut wide = None;
                for v in [l, r] {
                    let biased = self.fb.binary(BinaryOp::Iadd, v, bias);
                    let ne = self.fb.icmp(IntCC::Ugt, biased, max);
                    wide = Some(match wide {
                        None => ne,
                        Some(w) => self.fb.binary(BinaryOp::Bor, w, ne),
                    });
                }
                (z, wide.expect("operands"))
            }
        }
    }

    /// [`Tr::in_range`] on integers.
    fn int_in_range(&mut self, step: V, i: V, lim: V) -> V {
        let z = self.i64c(0);
        let up = self.fb.icmp(IntCC::Sgt, step, z);
        let le = self.fb.icmp(IntCC::Sle, i, lim);
        let ge = self.fb.icmp(IntCC::Sge, i, lim);
        self.fb.select(up, le, ge)
    }

    /// An unboxed register that is not a number (a bool or an integer): no inline float path.
    fn unboxed_other(&self, r: usize) -> bool {
        match self.kind(r) {
            Kind::Bool => true,
            Kind::Int => !self.spec.num_ints,
            _ => false,
        }
    }

    /// `R(a) = R(b) op R(c) / K(c)` (`Add`, `Sub`, `Mul`, their constant forms, `Neg`) on
    /// integers; an overflow resumes the interpreter at the op, which takes the slow path.
    fn int_arith(&mut self, pc: usize, op: Op, a: usize, b: usize, c: usize) -> Result<(), String> {
        if let Some(d) = self.spec.int_div.filter(|d| d.covers(op)) {
            return self.int_divide(pc, op, d, a, b, c);
        }
        if self.spec.num_ints {
            return self.num_int_arith(pc, op, a, b, c);
        }
        let x = self.int_in(b, pc);
        let (cop, y) = match op {
            Op::Neg => {
                let z = self.i64c(0);
                (CheckedOp::IsubOv, Some((z, x)))
            }
            _ => {
                let y = if analyze::is_k(op) {
                    let k = analyze::int_const::<L>(&self.spec, &self.p.consts[c]).ok_or("constant operand")?;
                    self.i64c(k)
                } else {
                    self.int_in(c, pc)
                };
                let cop = match op {
                    Op::Add | Op::AddK => CheckedOp::IaddOv,
                    Op::Sub | Op::SubK => CheckedOp::IsubOv,
                    _ => CheckedOp::ImulOv,
                };
                (cop, Some((x, y)))
            }
        };
        let (l, r) = y.expect("operands");
        let (z, ov) = self.checked_i64(cop, l, r);
        let one = self.i32c(1);
        let ok = self.fb.binary(BinaryOp::Bxor, ov, one);
        match self.undoable(op, a, b, c) {
            Some(add) => self.deopt_unless_undo(ok, pc, a, z, r, add),
            None => self.deopt_unless(ok, pc),
        }
        self.store_int(a, z)
    }

    /// [`Self::int_arith`] on numbers kept as integers (`JitSpec::num_ints`): a result that is
    /// no such integer (out of range, a negative zero) resumes the interpreter at the op.
    fn num_int_arith(&mut self, pc: usize, op: Op, a: usize, b: usize, c: usize) -> Result<(), String> {
        let safe = self.an.int_safe[self.cur];
        let (in_range, no_neg_zero) = (safe & analyze::INT_IN_RANGE != 0, safe & analyze::INT_NO_NEG_ZERO != 0);
        let x = self.int_in(b, pc);
        let zero = self.i64c(0);
        if op == Op::Neg {
            if !no_neg_zero {
                let ok = self.fb.icmp(IntCC::Ne, x, zero);
                self.deopt_unless(ok, pc);
            }
            let z = self.fb.binary(BinaryOp::Isub, zero, x);
            return self.store_int(a, z);
        }
        let y = if analyze::is_k(op) {
            let k = analyze::int_const::<L>(&self.spec, &self.p.consts[c]).ok_or("constant operand")?;
            self.i64c(k)
        } else {
            self.int_in(c, pc)
        };
        let mut ok = None;
        let z = match op {
            Op::Add | Op::AddK => self.fb.binary(BinaryOp::Iadd, x, y),
            Op::Sub | Op::SubK => self.fb.binary(BinaryOp::Isub, x, y),
            _ => {
                let z = if in_range {
                    self.fb.binary(BinaryOp::Imul, x, y)
                } else {
                    let (z, ov) = self.checked_i64(CheckedOp::ImulOv, x, y);
                    let one = self.i32c(1);
                    ok = Some(self.fb.binary(BinaryOp::Bxor, ov, one));
                    z
                };
                if !no_neg_zero {
                    // Zero with a negative factor is negative zero.
                    let nz = self.fb.icmp(IntCC::Ne, z, zero);
                    let signs = self.fb.binary(BinaryOp::Bor, x, y);
                    let pos = self.fb.icmp(IntCC::Sge, signs, zero);
                    let sign_ok = self.fb.binary(BinaryOp::Bor, nz, pos);
                    ok = Some(match ok {
                        Some(o) => self.fb.binary(BinaryOp::Band, o, sign_ok),
                        None => sign_ok,
                    });
                }
                z
            }
        };
        if !in_range {
            let inr = self.num_int_range(z);
            ok = Some(match ok {
                Some(o) => self.fb.binary(BinaryOp::Band, o, inr),
                None => inr,
            });
        }
        if let Some(ok) = ok {
            match self.undoable(op, a, b, c) {
                Some(add) => self.deopt_unless_undo(ok, pc, a, z, y, add),
                None => self.deopt_unless(ok, pc),
            }
        }
        self.store_int(a, z)
    }

    /// `Lang::arith_num(aop, x, y)` through the helper; a `None` resumes the interpreter at `pc`.
    fn num_helper(&mut self, pc: usize, aop: ArithOp, x: V, y: V) -> V {
        let flags = MemFlags::new(AliasClass::FRAME);
        self.fb.store_with(MemKind::F64, self.frame, x, off::SCRATCH, flags);
        self.fb.store_with(MemKind::F64, self.frame, y, off::SCRATCH + 8, flags);
        let f = self.helper(helpers::h_num::<L> as helpers::H1<L> as usize, &[PTR, Type::I32], Some(Type::I32));
        let opv = self.i32c(arith_index(aop) as i64);
        let ok = self.fb.call_fn(f, &[self.frame, opv])[0];
        self.deopt_unless(ok, pc);
        self.fb.load_with(MemKind::F64, self.frame, off::SCRATCH, flags)
    }

    /// `x % y` on floats per [`FloatMod`] (`JitSpec::float_mod`), as F64.
    fn float_mod(&mut self, pc: usize, fm: FloatMod, x: V, y: V) -> V {
        if fm == FloatMod::Floored {
            let q = self.fb.binary(BinaryOp::Fdiv, x, y);
            let f = self.fb.unary(UnaryOp::Floor, q);
            let p = self.fb.binary(BinaryOp::Fmul, f, y);
            return self.fb.binary(BinaryOp::Fsub, x, p);
        }
        // Operands that are integers of magnitude at most 2^53 (so `Srem` is `fmod` exactly) take
        // the integer remainder; a zero result has the dividend's sign. Everything else (fractions,
        // NaN, infinities, a zero divisor) is the helper's.
        let xi = self.fb.convert(ConvOp::ToSintSat, Type::I64, x);
        let yi = self.fb.convert(ConvOp::ToSintSat, Type::I64, y);
        let xb = self.fb.convert(ConvOp::FromSint, Type::F64, xi);
        let yb = self.fb.convert(ConvOp::FromSint, Type::F64, yi);
        let zero = self.i64c(0);
        let mut ok = self.fb.fcmp(FloatCC::Eq, xb, x);
        let yexact = self.fb.fcmp(FloatCC::Eq, yb, y);
        let xr = self.num_int_range(xi);
        let yr = self.num_int_range(yi);
        let ynz = self.fb.icmp(IntCC::Ne, yi, zero);
        for c in [yexact, xr, yr, ynz] {
            ok = self.fb.binary(BinaryOp::Band, ok, c);
        }
        let fast = self.fb.create_block();
        let slow = self.fb.create_block();
        let join = self.fb.create_block();
        let res = self.fb.append_block_param(join, Type::F64);
        self.fb.brif(ok, fast, &[], slow, &[]);
        self.fb.switch_to_block(fast);
        let r = self.fb.binary(BinaryOp::Srem, xi, yi);
        let rf = self.fb.convert(ConvOp::FromSint, Type::F64, r);
        let z0 = self.fb.f64const(0.0);
        let signed_zero = self.fb.binary(BinaryOp::Fcopysign, z0, x);
        let is_zero = self.fb.icmp(IntCC::Eq, r, zero);
        let z = self.fb.select(is_zero, signed_zero, rf);
        self.fb.jump(join, &[z]);
        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        let z = self.num_helper(pc, ArithOp::Mod, x, y);
        self.fb.jump(join, &[z]);
        self.fb.switch_to_block(join);
        res
    }

    /// Integer `Mod` or quotient (`JitSpec::int_div`); a zero divisor or an overflow deopts.
    fn int_divide(&mut self, pc: usize, op: Op, d: IntDivSpec, a: usize, b: usize, c: usize) -> Result<(), String> {
        let x = self.int_in(b, pc);
        let y = if analyze::is_k(op) {
            let k = analyze::int_const::<L>(&self.spec, &self.p.consts[c]).ok_or("constant operand")?;
            self.i64c(k)
        } else {
            self.int_in(c, pc)
        };
        let zero = self.i64c(0);
        let nonzero = self.fb.icmp(IntCC::Ne, y, zero);
        self.deopt_unless(nonzero, pc);
        let rem = ArithOp::of(op) == Some(ArithOp::Mod);
        if !rem || d.checked_rem {
            let min = self.i64c(i64::MIN);
            let minus1 = self.i64c(-1);
            let xm = self.fb.icmp(IntCC::Eq, x, min);
            let ym = self.fb.icmp(IntCC::Eq, y, minus1);
            let ov = self.fb.binary(BinaryOp::Band, xm, ym);
            let one = self.i32c(1);
            let ok = self.fb.binary(BinaryOp::Bxor, ov, one);
            self.deopt_unless(ok, pc);
        }
        let r = self.fb.binary(BinaryOp::Srem, x, y);
        let q = (!rem).then(|| self.fb.binary(BinaryOp::Sdiv, x, y));
        let z = match d.round {
            IntRound::Trunc => q.unwrap_or(r),
            IntRound::Floor => {
                // The remainder is nonzero with the divisor's opposite sign: round down.
                let rz = self.fb.icmp(IntCC::Ne, r, zero);
                let sx = self.fb.binary(BinaryOp::Bxor, r, y);
                let neg = self.fb.icmp(IntCC::Slt, sx, zero);
                let adj = self.fb.binary(BinaryOp::Band, rz, neg);
                let adj = self.fb.convert(ConvOp::Uext, Type::I64, adj);
                match q {
                    Some(q) => self.fb.binary(BinaryOp::Isub, q, adj),
                    None => {
                        let m = self.fb.binary(BinaryOp::Imul, adj, y);
                        self.fb.binary(BinaryOp::Iadd, r, m)
                    }
                }
            }
        };
        self.store_int(a, z)
    }

    /// Whether `Add`/`Sub`/`Mul` into a boxed register can test its operands' tags inline
    /// instead of always calling the generic op: code that does not speculate (or a widened pc)
    /// still adds integers without a call, and anything else takes the generic op, never a deopt.
    fn int_dispatch_ok(&self, op: Op, a: usize, b: usize, c: usize) -> bool {
        let int_or_boxed = |k: Kind| matches!(k, Kind::Int | Kind::Boxed);
        if self.spec.int_tag.is_none() || self.def_kind(a) != Kind::Boxed || !int_or_boxed(self.kind(b)) {
            return false;
        }
        match op {
            Op::Add | Op::Sub | Op::Mul => int_or_boxed(self.kind(c)),
            Op::AddK | Op::SubK | Op::MulK => analyze::int_const::<L>(&self.spec, &self.p.consts[c]).is_some(),
            _ => false,
        }
    }

    /// See [`Self::int_dispatch_ok`]: integers (no overflow) inline, the rest generic.
    fn int_arith_dispatch(&mut self, pc: usize, insn: &Insn, op: Op, a: usize, b: usize, c: usize) -> Result<(), String> {
        let k = analyze::is_k(op);
        let (fast, slow) = if k { self.int_pair_split(b, b) } else { self.int_pair_split(b, c) };
        let join = self.fb.create_block();
        self.fb.switch_to_block(fast);
        let x = self.int_unguarded(b);
        let y = if k {
            let v = analyze::int_const::<L>(&self.spec, &self.p.consts[c]).ok_or("constant operand")?;
            self.i64c(v)
        } else {
            self.int_unguarded(c)
        };
        let cop = match op {
            Op::Add | Op::AddK => CheckedOp::IaddOv,
            Op::Sub | Op::SubK => CheckedOp::IsubOv,
            _ => CheckedOp::ImulOv,
        };
        let (z, ov) = self.checked_i64(cop, x, y);
        let done = self.fb.create_block();
        self.fb.brif(ov, slow, &[], done, &[]);
        self.fb.switch_to_block(done);
        self.store_as(a, Kind::Int, z)?;
        self.fb.jump(join, &[]);
        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        self.generic(pc, insn)?;
        if !self.fb.is_filled() {
            self.fb.jump(join, &[]);
        }
        self.fb.switch_to_block(join);
        Ok(())
    }

    /// `step > 0 ? i <= lim : i >= lim` as I32.
    fn in_range(&mut self, step: V, i: V, lim: V) -> V {
        let z = self.fb.f64const(0.0);
        let up = self.fb.fcmp(FloatCC::Gt, step, z);
        let le = self.fb.fcmp(FloatCC::Le, i, lim);
        let ge = self.fb.fcmp(FloatCC::Ge, i, lim);
        self.fb.select(up, le, ge)
    }

    /// Split on whether registers `x` and `y` (each a number or boxed) both hold numbers:
    /// `(fast, slow)`; the current block ends.
    fn num_pair_split(&mut self, x: usize, y: usize) -> (Block, Block) {
        let mut ok = None;
        for r in [x, y] {
            if self.var(r).is_none() {
                let t = self.tag(r);
                let is = self.is_tag(t, self.spec.num_tag);
                ok = Some(match ok {
                    None => is,
                    Some(o) => self.fb.binary(BinaryOp::Band, o, is),
                });
            }
        }
        let fast = self.fb.create_block();
        let slow = self.fb.create_block();
        match ok {
            Some(ok) => self.fb.brif(ok, fast, &[], slow, &[]),
            None => self.fb.jump(fast, &[]),
        }
        // Operands that are not numbers are the rare case: off the hot path, so a loop of
        // numbers keeps its invariant guards hoistable.
        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        (fast, slow)
    }

    /// Registers compared as integers when the boxed ones hold integers (a language with an
    /// integer tag; integers or boxed values, not both unboxed).
    fn int_mix(&self, x: usize, y: usize) -> bool {
        let ok = |k: Kind| matches!(k, Kind::Int | Kind::Boxed);
        self.spec.int_tag.is_some() && ok(self.kind(x)) && ok(self.kind(y)) && !(self.kind(x) == Kind::Int && self.kind(y) == Kind::Int)
    }

    /// Blocks for "every boxed one of `x`, `y` holds an integer" and the rest.
    fn int_pair_split(&mut self, x: usize, y: usize) -> (Block, Block) {
        let mut ok = None;
        for r in [x, y] {
            if self.var(r).is_none() {
                let t = self.tag(r);
                let is = self.is_tag(t, self.int_tag());
                ok = Some(match ok {
                    None => is,
                    Some(o) => self.fb.binary(BinaryOp::Band, o, is),
                });
            }
        }
        let fast = self.fb.create_block();
        let slow = self.fb.create_block();
        match ok {
            Some(ok) => self.fb.brif(ok, fast, &[], slow, &[]),
            None => self.fb.jump(fast, &[]),
        }
        (fast, slow)
    }

    fn int_unguarded(&mut self, r: usize) -> V {
        match self.var(r) {
            Some(v) => self.fb.use_var(v),
            None => self.payload_i64(r),
        }
    }

    // ---- inline vectors ([`JitSpec::vector`]) -------------------------------------------------

    /// Whether arithmetic `op` on `b`, `c` may take the inline vector path: the language has
    /// vectors doing `op`, and some operand may hold one.
    fn vec_arith_ok(&self, op: Op, b: usize, c: usize) -> bool {
        let Some(vs) = self.spec.vector else { return false };
        let maybe_num = |k: Kind| matches!(k, Kind::Boxed | Kind::Num);
        if op == Op::Neg {
            return vs.neg && self.kind(b) == Kind::Boxed;
        }
        let Some(aop) = ArithOp::of(op) else { return false };
        if !vs.lanewise.contains(&aop) && !vs.scaled.contains(&aop) {
            return false;
        }
        if analyze::is_k(op) {
            return self.kind(b) == Kind::Boxed
                && vs.scaled.contains(&aop)
                && L::num(&self.p.consts[c]).is_some();
        }
        maybe_num(self.kind(b))
            && maybe_num(self.kind(c))
            && (self.kind(b) == Kind::Boxed || self.kind(c) == Kind::Boxed)
    }

    /// A vector constant with `bits` in every component lane (zero elsewhere).
    fn vec_lanes(&mut self, bits: u32) -> V {
        let lanes = self.spec.vector.expect("vector spec").lanes;
        let v = (0..4).filter(|k| lanes >> k & 1 != 0).fold(0u128, |v, k| v | (bits as u128) << (32 * k));
        self.fb.vconst(v)
    }

    /// Vector register `r`'s components (the tag word zeroed, so it cannot slow the float unit).
    fn vec_in(&mut self, r: usize) -> V {
        let s = self.slots();
        let v = self.fb.load(MemKind::V128, s, Self::roff(r));
        let mask = self.vec_lanes(u32::MAX);
        self.fb.vector_binary(VectorOp::And, v, mask)
    }

    /// A number operand rounded to `f32` in every lane.
    fn vec_splat(&mut self, x: V) -> V {
        let x = self.fb.convert(ConvOp::Demote, Type::F32, x);
        self.fb.vsplat(Lane::F32, x)
    }

    /// Store vector components `v` (other lanes ignored) into boxed register `a`.
    fn vec_out(&mut self, a: usize, v: V) {
        let vs = self.spec.vector.expect("vector spec");
        let mask = self.vec_lanes(u32::MAX);
        let v = self.fb.vector_binary(VectorOp::And, v, mask);
        let tag = self.fb.vconst(vs.tag as u128);
        let v = self.fb.vector_binary(VectorOp::Or, v, tag);
        self.drop_reg(a);
        let s = self.slots();
        self.fb.store(MemKind::V128, s, v, Self::roff(a));
    }

    fn vec_op(&mut self, aop: ArithOp, x: V, y: V) -> V {
        let op = match aop {
            ArithOp::Add => VectorOp::F32x4Add,
            ArithOp::Sub => VectorOp::F32x4Sub,
            ArithOp::Mul => VectorOp::F32x4Mul,
            _ => VectorOp::F32x4Div,
        };
        self.fb.vector_binary(op, x, y)
    }

    /// Branch on register `r`'s tag being `tag`.
    fn split_tag(&mut self, r: usize, tag: u8, yes: Block, no: Block) {
        let t = self.tag(r);
        let ok = self.is_tag(t, tag);
        self.fb.brif(ok, yes, &[], no, &[]);
    }

    /// Arithmetic `op` on inline vectors as SIMD, everything else through [`Tr::generic`].
    fn vec_arith(&mut self, pc: usize, insn: &Insn, op: Op, a: usize, b: usize, c: usize) -> Result<(), String> {
        let vs = self.spec.vector.expect("vector spec");
        let num = self.spec.num_tag;
        self.boxed(a)?;
        let join = self.fb.create_block();
        let slow = self.fb.create_block();
        if op == Op::Neg {
            let neg = self.fb.create_block();
            self.split_tag(b, vs.tag, neg, slow);
            self.fb.switch_to_block(neg);
            let x = self.vec_in(b);
            let sign = self.vec_lanes(0x8000_0000);
            let z = self.fb.vector_binary(VectorOp::Xor, x, sign);
            self.vec_out(a, z);
            self.fb.jump(join, &[]);
        } else {
            let aop = ArithOp::of(op).ok_or("arith")?;
            let lanewise = vs.lanewise.contains(&aop);
            let scaled = vs.scaled.contains(&aop);
            if analyze::is_k(op) {
                let k = L::num(&self.p.consts[c]).ok_or("constant operand")?;
                let vn = self.fb.create_block();
                self.split_tag(b, vs.tag, vn, slow);
                self.fb.switch_to_block(vn);
                let x = self.vec_in(b);
                let kv = self.fb.f64const(k);
                let y = self.vec_splat(kv);
                let z = self.vec_op(aop, x, y);
                self.vec_out(a, z);
                self.fb.jump(join, &[]);
            } else {
                // `b` a vector: `c` a vector or a number.
                let b_vec = self.fb.create_block();
                let b_other = self.fb.create_block();
                if self.kind(b) == Kind::Boxed {
                    self.split_tag(b, vs.tag, b_vec, b_other);
                } else {
                    self.fb.jump(b_other, &[]);
                }
                self.fb.switch_to_block(b_vec);
                let vn = self.fb.create_block();
                if self.kind(c) == Kind::Boxed {
                    let vv = self.fb.create_block();
                    let c_other = self.fb.create_block();
                    if lanewise {
                        self.split_tag(c, vs.tag, vv, c_other);
                    } else {
                        self.fb.jump(c_other, &[]);
                    }
                    self.fb.switch_to_block(vv);
                    if lanewise {
                        let (x, y) = (self.vec_in(b), self.vec_in(c));
                        let z = self.vec_op(aop, x, y);
                        self.vec_out(a, z);
                        self.fb.jump(join, &[]);
                    } else {
                        self.fb.jump(slow, &[]);
                    }
                    self.fb.switch_to_block(c_other);
                    if scaled {
                        self.split_tag(c, num, vn, slow);
                    } else {
                        self.fb.jump(slow, &[]);
                    }
                } else if scaled {
                    self.fb.jump(vn, &[]);
                } else {
                    self.fb.jump(slow, &[]);
                }
                self.fb.switch_to_block(vn);
                if scaled {
                    let x = self.vec_in(b);
                    let n = self.num_unguarded(c);
                    let y = self.vec_splat(n);
                    let z = self.vec_op(aop, x, y);
                    self.vec_out(a, z);
                    self.fb.jump(join, &[]);
                } else {
                    self.fb.jump(slow, &[]);
                }
                // `b` a number, `c` a vector.
                self.fb.switch_to_block(b_other);
                if scaled && self.kind(c) == Kind::Boxed {
                    let b_num = self.fb.create_block();
                    let nv = self.fb.create_block();
                    if self.kind(b) == Kind::Boxed {
                        self.split_tag(b, num, b_num, slow);
                    } else {
                        self.fb.jump(b_num, &[]);
                    }
                    self.fb.switch_to_block(b_num);
                    self.split_tag(c, vs.tag, nv, slow);
                    self.fb.switch_to_block(nv);
                    let n = self.num_unguarded(b);
                    let x = self.vec_splat(n);
                    let y = self.vec_in(c);
                    let z = self.vec_op(aop, x, y);
                    self.vec_out(a, z);
                    self.fb.jump(join, &[]);
                } else {
                    self.fb.jump(slow, &[]);
                }
            }
        }
        self.fb.switch_to_block(slow);
        self.generic(pc, insn)?;
        if !self.fb.is_filled() {
            self.fb.jump(join, &[]);
        }
        self.fb.switch_to_block(join);
        Ok(())
    }

    /// A register known (on this path) to hold a number.
    fn num_unguarded(&mut self, r: usize) -> V {
        match self.var(r) {
            Some(v) if self.kind(r) == Kind::Int => {
                let i = self.int_val(r, v);
                self.fb.convert(ConvOp::FromSint, Type::F64, i)
            }
            Some(v) => self.fb.use_var(v),
            None => self.payload_f64(r),
        }
    }

    fn cmp_helper(&mut self, pc: usize, x: usize, y: usize) -> V {
        self.sync(x);
        self.sync(y);
        let st = self.call_pc(helpers::h_cmp::<L> as helpers::H1<L> as usize, pc, None);
        self.throw_if_two(st, pc);
        st
    }

    /// Share a native call and register synchronization across straight-line
    /// extensions with the same unboxed live-ins. Every possible throw can
    /// then use one exit tail without overwriting an earlier result.
    fn ext_run(&mut self, first: usize, region: Option<&Region>) -> bool {
        if self.spec.num_ints || L::JIT_FRAME_VISIBLE {
            return false;
        }
        let start = self.an.insns[first].0;
        let mut end = start;
        let mut last = first;
        let mut used = RegSet::default();
        for k in first..self.an.insns.len() {
            let (pc, i) = self.an.insns[k];
            if pc != end || !i.is_ext() || !self.an.reachable[k]
                || (k != first && self.an.leader[k])
                || region.is_some_and(|r| r.actions[pc] != Action::Emit)
                || self.an.kin[k] != self.an.kin[first]
                || self.an.kdef[k] != [RegSet::default(); 3]
                || !L::jit_ext_fast(&i)
                || L::jit_memory(&i).is_some()
                || L::jit_scalar(&i).is_some()
                || self.fixed_slot(pc).is_some()
                || !matches!(L::jit_ext(&i), ExtJit::Leaf { .. } | ExtJit::Call { branch: None, .. })
            {
                break;
            }
            used = used.union(&uses_of::<L>(self.p, &i, self.n()));
            end += i.len as usize;
            last = k;
        }
        if last == first {
            return false;
        }
        self.sync_set(&used);
        let addr = helpers::h_ext_run::<L> as helpers::H2<L> as usize;
        let at = self.call_pc(addr, start, Some(end as u32));
        let done = self.i32c(end as i64);
        let ok = self.fb.icmp(IntCC::Eq, at, done);
        let cont = self.fb.create_block();
        let bad = self.fb.create_block();
        self.fb.brif(ok, cont, &[], bad, &[]);
        self.fb.switch_to_block(bad);
        self.fb.mark_cold();
        let at = self.fb.convert(ConvOp::Uext, Type::I64, at);
        let shift = self.i64c(8);
        let at = self.fb.binary(BinaryOp::Ishl, at, shift);
        let thrown = self.i64c(EXIT_THROW as i64);
        let word = self.fb.binary(BinaryOp::Bor, at, thrown);
        let tail = self.exit_tail(self.an.sig_in(first));
        self.fb.jump(tail, &[word]);
        self.fb.switch_to_block(cont);
        self.begin(last);
        true
    }

    fn ext(&mut self, pc: usize, insn: &Insn) -> Result<(), String> {
        if let Some(slot) = self.fixed_slot(pc) {
            if self.fixed_copy(pc, insn, slot)? {
                return Ok(());
            }
        }
        if let Some(op) = L::jit_memory(insn) {
            if self.memory(pc, insn, op)? {
                return Ok(());
            }
        }
        match L::jit_ext(insn) {
            ExtJit::Deopt => self.exit(pc, EXIT_RESUME),
            ExtJit::Int32 { op, dst, x, y } => self.int32(pc, insn, op, dst, x as usize, y as usize)?,
            ExtJit::Equal { dst, x, y, negate, identity, alike } => {
                self.equal(pc, insn, dst, x as usize, y as usize, negate, identity, alike)?
            }
            ExtJit::Pass { reg, tags, writes } => self.pass(pc, insn, reg as usize, tags, writes)?,
            ExtJit::Clear { reg, poll } => self.clear(pc, insn, reg as usize, poll)?,
            ExtJit::Call { writes, branch } => self.ext_call(pc, insn, writes, branch)?,
            ExtJit::Store { reg, store } => self.ext_store(pc, insn, reg as usize, store)?,
            ExtJit::Leaf { writes, leaf } => self.ext_leaf(pc, insn, writes, leaf)?,
            ExtJit::State { writes } => self.ext_state(pc, insn, writes)?,
            ExtJit::LeafBranch { idle, writes, .. } if analyze::idles(idle, &self.kv) => {
                // A register whose value goes on as a boxed one must be in its slot.
                let (first, count) = writes.unwrap_or_default();
                for r in first as usize..(first as usize + count as usize).min(self.n()) {
                    if self.def_kind(r) == Kind::Boxed {
                        self.boxed(r)?;
                    }
                }
                self.keep_tags = true;
            }
            ExtJit::LeafBranch { writes, leaf, branch, idle: None } => self.ext_leaf_branch(pc, insn, writes, leaf, branch)?,
            ExtJit::LeafBranch { writes, leaf, branch, idle: Some((x, y)) } => {
                let (run, join) = (self.fb.create_block(), self.fb.create_block());
                self.before_leaf(insn, writes)?;
                let (x, y) = (self.tag(x as usize), self.tag(y as usize));
                let (x, y) = (self.is_tag(x, self.spec.num_tag), self.is_tag(y, self.spec.num_tag));
                let any = self.fb.binary(BinaryOp::Bor, x, y);
                self.fb.brif(any, join, &[], run, &[]);
                self.fb.switch_to_block(run);
                self.ext_leaf_branch(pc, insn, writes, leaf, branch)?;
                if !self.fb.is_filled() {
                    self.fb.jump(join, &[]);
                }
                self.fb.switch_to_block(join);
            }
            ExtJit::LeafRead { writes, leaf, read } => self.ext_leaf_read(pc, insn, writes, leaf, read)?,
            ExtJit::Int64 { op, dst, x, y } => self.int64(pc, insn, op, dst as usize, x as usize, y as usize)?,
            ExtJit::ToNum { dst, src } => self.to_num(pc, insn, dst as usize, src as usize)?,
            ExtJit::Move { dst, src, deny } => self.ext_move(pc, insn, dst as usize, src as usize, deny)?,
            ExtJit::I32 { op, dst, x, y, leaf } => self.i32_op(pc, insn, op, dst as usize, x as usize, y as usize, leaf)?,
        }
        Ok(())
    }

    /// Single precision throughout, including division. Mismatched tags and
    /// unboxed operands still use the language's full arithmetic semantics.
    fn f32_op(&mut self, pc: usize, insn: &Insn, op: Op) -> Result<(), String> {
        let Some(tag) = L::JIT_F32 else { return self.generic(pc, insn) };
        let (dst, x, y) = (insn.a(), insn.b(), insn.c());
        if self.var(x).is_some() || self.var(y).is_some() {
            return self.generic(pc, insn);
        }
        self.boxed(dst)?;
        let before = self.facts.clone();
        let miss = self.fb.create_block();
        let a = self.source(x, tag, MemKind::F32, miss);
        let b = self.source(y, tag, MemKind::F32, miss);
        let bop = match op {
            Op::AddF32 => BinaryOp::Fadd,
            Op::SubF32 => BinaryOp::Fsub,
            Op::MulF32 => BinaryOp::Fmul,
            Op::DivF32 => BinaryOp::Fdiv,
            _ => {
                // A dividend smaller than the divisor is the remainder.
                let (m, n) = (self.fb.unary(UnaryOp::Fabs, a), self.fb.unary(UnaryOp::Fabs, b));
                let smaller = self.fb.fcmp(FloatCC::Lt, m, n);
                self.guard_or(smaller, miss);
                self.memory_result(dst as u8, tag, MemKind::F32, a);
                let next = pc + insn.len as usize;
                self.memory_join(miss, next, before, |t| t.generic(pc, insn))?;
                self.keep_tags = true;
                return Ok(());
            }
        };
        let z = self.fb.binary(bop, a, b);
        self.memory_result(dst as u8, tag, MemKind::F32, z);
        self.memory_join(miss, pc + insn.len as usize, before, |t| t.generic(pc, insn))?;
        self.keep_tags = true;
        Ok(())
    }

    /// The `i32` payload of boxed register `r`.
    fn payload_i32(&mut self, r: usize) -> V {
        if let Some(v) = self.held(r, MemKind::I32) {
            return v;
        }
        let s = self.slots();
        self.fb.load(MemKind::I32, s, Self::roff(r) + PAYLOAD)
    }

    /// An [`ExtJit::I32`]: inline when both registers hold 32-bit integers, else the leaf, else
    /// the extension op's helper.
    #[allow(clippy::too_many_arguments)]
    fn i32_op(&mut self, pc: usize, insn: &Insn, op: I32Op, dst: usize, x: usize, y: usize, leaf: Option<super::ExtLeaf>) -> Result<(), String> {
        let Some(tag) = L::JIT_I32 else {
            return self.i32_slow(pc, insn, dst, leaf);
        };
        if self.var(x).is_some() || self.var(y).is_some() {
            return self.i32_slow(pc, insn, dst, leaf);
        }
        self.boxed(dst)?;
        let before = self.facts.clone();
        let miss = self.fb.create_block();
        let a = self.source(x, tag, MemKind::I32, miss);
        let b = self.source(y, tag, MemKind::I32, miss);
        let z = match op {
            I32Op::Div | I32Op::Rem | I32Op::DivUn | I32Op::RemUn => {
                let zero = self.i32c(0);
                let mut ok = self.fb.icmp(IntCC::Ne, b, zero);
                if matches!(op, I32Op::Div | I32Op::Rem) {
                    let min = self.i32c(i32::MIN as i64);
                    let m1 = self.i32c(-1);
                    let is_min = self.fb.icmp(IntCC::Eq, a, min);
                    let is_m1 = self.fb.icmp(IntCC::Eq, b, m1);
                    let both = self.fb.binary(BinaryOp::Band, is_min, is_m1);
                    let one = self.i32c(1);
                    let fine = self.fb.binary(BinaryOp::Bxor, both, one);
                    ok = self.fb.binary(BinaryOp::Band, ok, fine);
                }
                self.guard_or(ok, miss);
                let bop = match op {
                    I32Op::Div => BinaryOp::Sdiv,
                    I32Op::Rem => BinaryOp::Srem,
                    I32Op::DivUn => BinaryOp::Udiv,
                    _ => BinaryOp::Urem,
                };
                self.fb.binary(bop, a, b)
            }
            I32Op::Shl | I32Op::Shr | I32Op::ShrUn => {
                let mask = self.i32c(31);
                let n = self.fb.binary(BinaryOp::Band, b, mask);
                let bop = match op {
                    I32Op::Shl => BinaryOp::Ishl,
                    I32Op::Shr => BinaryOp::Sshr,
                    _ => BinaryOp::Ushr,
                };
                self.fb.binary(bop, a, n)
            }
            I32Op::Add | I32Op::Sub | I32Op::Mul | I32Op::And | I32Op::Or | I32Op::Xor => {
                let bop = match op {
                    I32Op::Add => BinaryOp::Iadd,
                    I32Op::Sub => BinaryOp::Isub,
                    I32Op::Mul => BinaryOp::Imul,
                    I32Op::And => BinaryOp::Band,
                    I32Op::Or => BinaryOp::Bor,
                    _ => BinaryOp::Bxor,
                };
                self.fb.binary(bop, a, b)
            }
            _ => {
                let cc = int_cc(op);
                self.fb.icmp(cc, a, b)
            }
        };
        self.memory_result(dst as u8, tag, MemKind::I32, z);
        self.memory_join(miss, pc + insn.len as usize, before, |t| t.i32_slow(pc, insn, dst, leaf))?;
        self.keep_tags = true;
        Ok(())
    }

    /// The slow path of an [`ExtJit::I32`]: its leaf, else the helper.
    fn i32_slow(&mut self, pc: usize, insn: &Insn, dst: usize, leaf: Option<super::ExtLeaf>) -> Result<(), String> {
        if !insn.is_ext() {
            return self.generic(pc, insn);
        }
        match leaf {
            Some(l) => self.ext_slow(pc, insn, Some((dst as u8, 1)), l),
            None => self.ext_call(pc, insn, Some((dst as u8, 1)), None),
        }
    }

    /// With `Lang::JIT_I32` and both `x` and `y` boxed: jump to `join` with `x cc y` (I32 0 / 1)
    /// when both hold 32-bit integers; the current block continues with every other case.
    fn i32_compare_split(&mut self, x: usize, y: usize, cc: IntCC, join: Block) {
        let Some(tag) = L::JIT_I32 else { return };
        if self.var(x).is_some() || self.var(y).is_some() {
            return;
        }
        let tx = self.tag(x);
        let ok_x = self.is_tag(tx, tag);
        let ty = self.tag(y);
        let ok_y = self.is_tag(ty, tag);
        let ok = self.fb.binary(BinaryOp::Band, ok_x, ok_y);
        let fast = self.fb.create_block();
        let other = self.fb.create_block();
        self.fb.brif(ok, fast, &[], other, &[]);
        self.fb.switch_to_block(fast);
        let (a, b) = (self.payload_i32(x), self.payload_i32(y));
        let z = self.fb.icmp(cc, a, b);
        self.fb.jump(join, &[z]);
        self.fb.switch_to_block(other);
    }

    /// [`Tr::i32_compare_split`] for two single-precision values.
    fn f32_compare_split(&mut self, x: usize, y: usize, cc: FloatCC, join: Block) {
        let Some(tag) = L::JIT_F32 else { return };
        if self.var(x).is_some() || self.var(y).is_some() {
            return;
        }
        let tx = self.tag(x);
        let ok_x = self.is_tag(tx, tag);
        let ty = self.tag(y);
        let ok_y = self.is_tag(ty, tag);
        let ok = self.fb.binary(BinaryOp::Band, ok_x, ok_y);
        let fast = self.fb.create_block();
        let other = self.fb.create_block();
        self.fb.brif(ok, fast, &[], other, &[]);
        self.fb.switch_to_block(fast);
        let s = self.slots();
        let [a, b] = [x, y].map(|r| match self.held(r, MemKind::F32) {
            Some(v) => v,
            None => self.fb.load(MemKind::F32, s, Self::roff(r) + PAYLOAD),
        });
        let z = self.fb.fcmp(cc, a, b);
        self.fb.jump(join, &[z]);
        self.fb.switch_to_block(other);
    }

    /// With `Lang::JIT_EQ`, for a `JumpIfEq` / `JumpIfNe` (`op`) of two boxed registers: jump to
    /// `join` with the condition (I32 0 / 1) when the tags decide it; the current block continues
    /// with the pairs they do not.
    fn eq_by_tags_split(&mut self, x: usize, y: usize, op: Op, join: Block) {
        let both_boxed = self.kind(x) == Kind::Boxed && self.kind(y) == Kind::Boxed;
        let (Some(eq), true, Op::JumpIfEq | Op::JumpIfNe) = (L::JIT_EQ, both_boxed, op) else { return };
        let decided = self.fb.create_block();
        let e = self.fb.append_block_param(decided, Type::I32);
        let helper = self.fb.create_block();
        self.equal_by_tags(x, y, eq, decided, helper);
        self.fb.switch_to_block(decided);
        let t = if op == Op::JumpIfNe {
            let one = self.i32c(1);
            self.fb.binary(BinaryOp::Bxor, e, one)
        } else {
            e
        };
        self.fb.jump(join, &[t]);
        self.fb.switch_to_block(helper);
    }

    /// An [`ExtJit::Int64`]: inline for two unboxed integers, else the extension op's helper.
    fn int64(&mut self, pc: usize, insn: &Insn, op: super::Int64Op, dst: usize, x: usize, y: usize) -> Result<(), String> {
        use super::Int64Op;
        if !(self.kind(x) == Kind::Int && self.kind(y) == Kind::Int) {
            return self.ext_call_into(pc, insn, dst);
        }
        let (xv, yv) = (self.int_in(x, pc), self.int_in(y, pc));
        let bop = match op {
            Int64Op::And => BinaryOp::Band,
            Int64Op::Or => BinaryOp::Bor,
            Int64Op::Xor => BinaryOp::Bxor,
            Int64Op::Shl => BinaryOp::Ishl,
            Int64Op::Shr => BinaryOp::Sshr,
            Int64Op::Narrow(w) => {
                let z = self.narrow64(xv, w);
                return self.store_int(dst, z);
            }
        };
        if !matches!(op, Int64Op::Shl | Int64Op::Shr) {
            let z = self.fb.binary(bop, xv, yv);
            return self.store_int(dst, z);
        }
        let max = self.i64c(63);
        let ok = self.fb.icmp(IntCC::Ule, yv, max);
        let fast = self.fb.create_block();
        let slow = self.fb.create_block();
        let join = self.fb.create_block();
        self.fb.brif(ok, fast, &[], slow, &[]);
        self.fb.switch_to_block(fast);
        let z = self.fb.binary(bop, xv, yv);
        self.store_int(dst, z)?;
        self.fb.jump(join, &[]);
        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        self.ext_call_into(pc, insn, dst)?;
        if !self.fb.is_filled() {
            self.fb.jump(join, &[]);
        }
        self.fb.switch_to_block(join);
        Ok(())
    }

    /// An [`ExtJit::Move`]: a move unless the source's tag is denied, else the extension op's helper.
    fn ext_move(&mut self, pc: usize, insn: &Insn, dst: usize, src: usize, deny: u64) -> Result<(), String> {
        if let Some(var) = self.var(src) {
            let k = self.kind(src);
            let t = match k {
                Kind::Num => self.spec.num_tag,
                Kind::Int => self.int_tag(),
                _ => <L::Value as VmValue>::BOOL_TAG,
            };
            if deny >> t & 1 != 0 {
                self.sync(src);
                return self.ext_call_into(pc, insn, dst);
            }
            let v = self.fb.use_var(var);
            return self.store_kind(dst, k, v);
        }
        self.boxed(dst)?;
        if self.an.move_init[self.cur] {
            self.move_boxed(dst, Src::Reg(src), pc, Fallback::Move(dst, src));
            return Ok(());
        }
        let fast = self.fb.create_block();
        let slow = self.fb.create_block();
        let join = self.fb.create_block();
        let t = self.tag(src);
        let bad = self.in_mask(deny, t);
        self.fb.brif(bad, slow, &[], fast, &[]);
        self.fb.switch_to_block(fast);
        self.move_boxed(dst, Src::Reg(src), pc, Fallback::Move(dst, src));
        if !self.fb.is_filled() {
            self.fb.jump(join, &[]);
        }
        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        self.ext_call_into(pc, insn, dst)?;
        if !self.fb.is_filled() {
            self.fb.jump(join, &[]);
        }
        self.fb.switch_to_block(join);
        Ok(())
    }

    /// An [`ExtJit::ToNum`]: inline for a number or an integer, else the extension op's helper.
    fn to_num(&mut self, pc: usize, insn: &Insn, dst: usize, src: usize) -> Result<(), String> {
        match self.kind(src) {
            Kind::Num | Kind::Int => {
                let v = self.num_in(src, pc);
                return self.store_num(dst, v);
            }
            Kind::Bool => return self.ext_call_into(pc, insn, dst),
            _ => {}
        }
        let t = self.tag(src);
        let is_num = self.is_tag(t, self.spec.num_tag);
        let is_int = self.is_tag(t, self.int_tag());
        let num = self.fb.create_block();
        let other = self.fb.create_block();
        let int = self.fb.create_block();
        let slow = self.fb.create_block();
        let join = self.fb.create_block();
        self.fb.brif(is_num, num, &[], other, &[]);
        self.fb.switch_to_block(num);
        let v = self.payload_f64(src);
        self.store_num(dst, v)?;
        self.fb.jump(join, &[]);
        self.fb.switch_to_block(other);
        let not_int = match L::JIT_I32 {
            Some(_) => self.fb.create_block(),
            None => slow,
        };
        self.fb.brif(is_int, int, &[], not_int, &[]);
        self.fb.switch_to_block(int);
        let i = self.payload_i64(src);
        let v = self.fb.convert(ConvOp::FromSint, Type::F64, i);
        self.store_num(dst, v)?;
        self.fb.jump(join, &[]);
        if let Some(it) = L::JIT_I32 {
            self.fb.switch_to_block(not_int);
            let is_i32 = self.is_tag(t, it);
            let i32b = self.fb.create_block();
            self.fb.brif(is_i32, i32b, &[], slow, &[]);
            self.fb.switch_to_block(i32b);
            let i = self.payload_i32(src);
            let v = self.fb.convert(ConvOp::FromSint, Type::F64, i);
            self.store_num(dst, v)?;
            self.fb.jump(join, &[]);
        }
        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        self.ext_call_into(pc, insn, dst)?;
        if !self.fb.is_filled() {
            self.fb.jump(join, &[]);
        }
        self.fb.switch_to_block(join);
        Ok(())
    }

    /// An [`ExtJit::Equal`] of two boxed registers inline (see there), else the helper.
    #[allow(clippy::too_many_arguments)]
    fn equal(&mut self, pc: usize, insn: &Insn, dst: u8, x: usize, y: usize, negate: bool, identity: u64, alike: u64) -> Result<(), String> {
        let unboxed = |t: &Self, r: usize| match (t.var(r), t.kind(r)) {
            (Some(v), k @ (Kind::Num | Kind::Bool)) => Ok(Some((k, v))),
            (Some(_), _) => Err(()),
            (None, _) => Ok(None),
        };
        let (Ok(ux), Ok(uy)) = (unboxed(self, x), unboxed(self, y)) else {
            return self.ext_call_into(pc, insn, dst as usize);
        };
        let num_ok = identity >> self.spec.num_tag & 1 != 0;
        if !num_ok && [ux, uy].iter().any(|u| matches!(u, Some((Kind::Num, _)))) {
            return self.ext_call_into(pc, insn, dst as usize);
        }
        let done = self.fb.create_block();
        let e = self.fb.append_block_param(done, Type::I32);
        let slow = self.fb.create_block();
        let join = self.fb.create_block();
        let bool_tag = <L::Value as VmValue>::BOOL_TAG;
        match (ux, uy) {
            (None, None) => self.equal_boxed(x, y, identity, alike, done, slow),
            (Some((kx, vx)), Some((ky, vy))) if kx == ky => {
                let (a, b) = (self.fb.use_var(vx), self.fb.use_var(vy));
                let r = if kx == Kind::Num { self.fb.fcmp(FloatCC::Eq, a, b) } else { self.fb.icmp(IntCC::Eq, a, b) };
                self.fb.jump(done, &[r]);
            }
            (Some((k, v)), None) | (None, Some((k, v))) => {
                // An unboxed operand against a boxed one: the same kind compares here, a
                // value of the `alike` set differs, anything else is the helper's.
                let o = if ux.is_some() { y } else { x };
                let want = if k == Kind::Num { self.spec.num_tag } else { bool_tag };
                if alike >> want & 1 != 0 || identity >> want & 1 == 0 {
                    return self.ext_call_into(pc, insn, dst as usize);
                }
                let t = self.tag(o);
                let same = self.is_tag(t, want);
                let cmp = self.fb.create_block();
                let other = self.fb.create_block();
                self.fb.brif(same, cmp, &[], other, &[]);
                self.fb.switch_to_block(cmp);
                let a = self.fb.use_var(v);
                let r = if k == Kind::Num {
                    let b = self.payload_f64(o);
                    self.fb.fcmp(FloatCC::Eq, a, b)
                } else {
                    let s = self.slots();
                    let b = self.fb.load(MemKind::I32U8, s, Self::roff(o) + Self::BOOL);
                    self.fb.icmp(IntCC::Eq, a, b)
                };
                self.fb.jump(done, &[r]);
                self.fb.switch_to_block(other);
                let al = self.in_mask(alike, t);
                let zero = self.i32c(0);
                self.fb.brif(al, done, &[zero], slow, &[]);
            }
            _ => self.fb.jump(slow, &[]),
        }

        self.fb.switch_to_block(done);
        let v = if negate {
            let one = self.i32c(1);
            self.fb.binary(BinaryOp::Bxor, e, one)
        } else {
            e
        };
        self.store_bool(dst as usize, v)?;
        self.fb.jump(join, &[]);

        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        self.ext_call_into(pc, insn, dst as usize)?;
        if !self.fb.is_filled() {
            self.fb.jump(join, &[]);
        }
        self.fb.switch_to_block(join);
        Ok(())
    }

    /// [`Tr::equal`] of two boxed registers: the result to `done`, undecided pairs to `slow`.
    fn equal_boxed(&mut self, x: usize, y: usize, identity: u64, alike: u64, done: Block, slow: Block) {
        let alike_b = self.fb.create_block();
        let rest = self.fb.create_block();
        let cmp = self.fb.create_block();
        let tx = self.tag(x);
        let ty = self.tag(y);
        let ax = self.in_mask(alike, tx);
        let ay = self.in_mask(alike, ty);
        let any = self.fb.binary(BinaryOp::Bor, ax, ay);
        self.fb.brif(any, alike_b, &[], rest, &[]);

        self.fb.switch_to_block(alike_b);
        let both = self.fb.binary(BinaryOp::Band, ax, ay);
        self.fb.jump(done, &[both]);

        self.fb.switch_to_block(rest);
        let same = self.fb.icmp(IntCC::Eq, tx, ty);
        let idt = self.in_mask(identity, tx);
        let ok = self.fb.binary(BinaryOp::Band, same, idt);
        self.fb.brif(ok, cmp, &[], slow, &[]);

        self.fb.switch_to_block(cmp);
        self.equal_payloads(x, y, tx, done);
    }

    /// `Lang::equals` of two boxed registers where their tags decide it ([`EqSpec`]): the
    /// result to `done`, every other pair to `slow`.
    fn equal_by_tags(&mut self, x: usize, y: usize, eq: super::EqSpec, done: Block, slow: Block) {
        let same_b = self.fb.create_block();
        let differ = self.fb.create_block();
        let unit_b = self.fb.create_block();
        let rest = self.fb.create_block();
        let cmp = self.fb.create_block();
        let never = self.fb.create_block();
        let tx = self.tag(x);
        let ty = self.tag(y);
        let same = self.fb.icmp(IntCC::Eq, tx, ty);
        self.fb.brif(same, same_b, &[], differ, &[]);

        self.fb.switch_to_block(differ);
        let dx = self.in_mask(eq.distinct, tx);
        let dy = self.in_mask(eq.distinct, ty);
        let any = self.fb.binary(BinaryOp::Bor, dx, dy);
        self.fb.brif(any, never, &[], slow, &[]);
        self.fb.switch_to_block(never);
        let no = self.i32c(0);
        self.fb.jump(done, &[no]);

        self.fb.switch_to_block(same_b);
        let unit = self.in_mask(eq.unit, tx);
        self.fb.brif(unit, unit_b, &[], rest, &[]);
        self.fb.switch_to_block(unit_b);
        let yes = self.i32c(1);
        self.fb.jump(done, &[yes]);

        self.fb.switch_to_block(rest);
        let idt = self.in_mask(eq.identity, tx);
        self.fb.brif(idt, cmp, &[], slow, &[]);
        self.fb.switch_to_block(cmp);
        self.equal_payloads(x, y, tx, done);
    }

    /// Whether boxed registers `x` and `y`, both of tag `tx` (one compared by payload), hold
    /// equal payloads: to `done`.
    fn equal_payloads(&mut self, x: usize, y: usize, tx: V, done: Block) {
        let num_b = self.fb.create_block();
        let other = self.fb.create_block();
        let bool_b = self.fb.create_block();
        let word_b = self.fb.create_block();
        let isn = self.is_tag(tx, self.spec.num_tag);
        self.fb.brif(isn, num_b, &[], other, &[]);
        self.fb.switch_to_block(num_b);
        let (fx, fy) = (self.payload_f64(x), self.payload_f64(y));
        let r = self.fb.fcmp(FloatCC::Eq, fx, fy);
        self.fb.jump(done, &[r]);

        self.fb.switch_to_block(other);
        let isb = self.is_tag(tx, <L::Value as VmValue>::BOOL_TAG);
        self.fb.brif(isb, bool_b, &[], word_b, &[]);
        self.fb.switch_to_block(bool_b);
        let s = self.slots();
        let bx = self.fb.load(MemKind::I32U8, s, Self::roff(x) + Self::BOOL);
        let by = self.fb.load(MemKind::I32U8, s, Self::roff(y) + Self::BOOL);
        let r = self.fb.icmp(IntCC::Eq, bx, by);
        self.fb.jump(done, &[r]);
        self.fb.switch_to_block(word_b);
        // On 32-bit hosts a handle's payload is pointer-wide (the rest is padding); integers
        // keep all 64 bits.
        if HANDLE_AS_I64 != MemKind::I64 {
            if let Some(it) = self.spec.int_tag {
                let int_b = self.fb.create_block();
                let handle_b = self.fb.create_block();
                let isi = self.is_tag(tx, it);
                self.fb.brif(isi, int_b, &[], handle_b, &[]);
                self.fb.switch_to_block(int_b);
                self.payload_eq(x, y, MemKind::I64, done);
                self.fb.switch_to_block(handle_b);
            }
        }
        self.payload_eq(x, y, HANDLE_AS_I64, done);
    }

    fn payload_eq(&mut self, x: usize, y: usize, mk: MemKind, done: Block) {
        let s = self.slots();
        let wx = self.fb.load(mk, s, Self::roff(x) + PAYLOAD);
        let wy = self.fb.load(mk, s, Self::roff(y) + PAYLOAD);
        let r = self.fb.icmp(IntCC::Eq, wx, wy);
        self.fb.jump(done, &[r]);
    }

    /// An [`ExtJit::Pass`]: nothing when `R(reg)`'s tag is in `tags`, else the helper.
    fn pass(&mut self, pc: usize, insn: &Insn, reg: usize, tags: u64, writes: Option<(u8, u8)>) -> Result<(), String> {
        let written = writes.map_or(0..0, |(f, c)| f as usize..(f as usize + c as usize).min(self.n()));
        match self.var(reg) {
            Some(_) => {
                let t = match self.kind(reg) {
                    Kind::Num => self.spec.num_tag,
                    Kind::Int => self.int_tag(),
                    _ => <L::Value as VmValue>::BOOL_TAG,
                };
                if tags >> t & 1 != 0 {
                    // Nothing happens: the written registers keep their values.
                    for r in written {
                        if let Some(var) = self.var(r) {
                            let v = self.fb.use_var(var);
                            let k = self.kind(r);
                            self.store_as(r, k, v)?;
                        }
                    }
                    return Ok(());
                }
                self.ext_call(pc, insn, writes, None)
            }
            None => {
                for r in written {
                    self.sync(r);
                }
                let slow = self.fb.create_block();
                let join = self.fb.create_block();
                let t = self.tag(reg);
                let ok = self.in_mask(tags, t);
                self.fb.brif(ok, join, &[], slow, &[]);
                self.fb.switch_to_block(slow);
                self.fb.mark_cold();
                self.ext_call(pc, insn, writes, None)?;
                if !self.fb.is_filled() {
                    self.fb.jump(join, &[]);
                }
                self.fb.switch_to_block(join);
                Ok(())
            }
        }
    }

    /// An [`ExtJit::Clear`]: nil stored over a trivial value or a counted handle with a
    /// reference left (released inline), else the helper.
    fn clear(&mut self, pc: usize, insn: &Insn, reg: usize, poll: Option<unsafe extern "C-unwind" fn() -> u32>) -> Result<(), String> {
        self.boxed(reg)?;
        let join = self.fb.create_block();
        let slow = self.fb.create_block();
        let done = self.fb.create_block();
        if self.var(reg).is_some() && !self.an.dirty[self.cur].contains(reg) {
            self.fb.jump(done, &[]);
            return self.clear_tail(pc, insn, reg, poll, join, slow, done);
        }
        let t = self.tag(reg);
        let triv = self.in_mask(self.spec.trivial, t);
        match self.spec.rc {
            Some(rc) => {
                let other = self.fb.create_block();
                self.fb.brif(triv, done, &[], other, &[]);
                self.fb.switch_to_block(other);
                let is_rc = self.in_mask(rc.tags, t);
                self.guard_or(is_rc, slow);
                let s = self.slots();
                let ptr = self.fb.load(PTR_MEM, s, Self::roff(reg) + PAYLOAD);
                let (mk, ty) = if rc.wide { (MemKind::I64, Type::I64) } else { (MemKind::I32, Type::I32) };
                let n = self.fb.load_with(mk, ptr, rc.offset, MemFlags::new(RC_CLASS));
                let one = self.fb.iconst(ty, 1);
                let last = if rc.sticky {
                    let two = self.fb.iconst(ty, 2);
                    let m = self.fb.binary(BinaryOp::Isub, n, two);
                    let span = self.fb.iconst(ty, -3);
                    self.fb.icmp(IntCC::Uge, m, span)
                } else {
                    self.fb.icmp(IntCC::Ule, n, one)
                };
                let dec = self.fb.create_block();
                self.fb.brif(last, slow, &[], dec, &[]);
                self.fb.switch_to_block(dec);
                let n1 = self.fb.binary(BinaryOp::Isub, n, one);
                self.fb.store_with(mk, ptr, n1, rc.offset, MemFlags::new(RC_CLASS));
                self.fb.jump(done, &[]);
            }
            None => self.fb.brif(triv, done, &[], slow, &[]),
        }
        self.clear_tail(pc, insn, reg, poll, join, slow, done)
    }

    #[allow(clippy::too_many_arguments)]
    fn clear_tail(
        &mut self,
        pc: usize,
        insn: &Insn,
        reg: usize,
        poll: Option<unsafe extern "C-unwind" fn() -> u32>,
        join: Block,
        slow: Block,
        done: Block,
    ) -> Result<(), String> {
        self.fb.switch_to_block(done);
        self.store_tag(reg, self.spec.nil_tag);
        match poll {
            Some(f) => {
                let f = self.helper(f as usize, &[], Some(Type::I32));
                let st = self.fb.call_fn(f, &[])[0];
                let zero = self.i32c(0);
                let quiet = self.fb.icmp(IntCC::Eq, st, zero);
                self.fb.brif(quiet, join, &[], slow, &[]);
            }
            None => self.fb.jump(join, &[]),
        }
        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        self.ext_call(pc, insn, Some((reg as u8, 1)), None)?;
        if !self.fb.is_filled() {
            self.fb.jump(join, &[]);
        }
        self.fb.switch_to_block(join);
        Ok(())
    }

    /// An [`ExtJit::Int32`]: inline for two numbers, else the extension op's helper.
    fn int32(&mut self, pc: usize, insn: &Insn, op: Int32Op, dst: u8, x: usize, y: usize) -> Result<(), String> {
        if self.unboxed_other(x) || self.unboxed_other(y) {
            return self.ext_call_into(pc, insn, dst as usize);
        }
        let (fast, slow) = self.num_pair_split(x, y);
        let join = self.fb.create_block();
        self.fb.switch_to_block(fast);
        let (xi, yi) = (self.int32_unguarded(x), self.int32_unguarded(y));
        let bop = match op {
            Int32Op::And => BinaryOp::Band,
            Int32Op::Or => BinaryOp::Bor,
            Int32Op::Xor => BinaryOp::Bxor,
            Int32Op::Shl => BinaryOp::Ishl,
            Int32Op::Shr => BinaryOp::Sshr,
            Int32Op::UShr => BinaryOp::Ushr,
        };
        let zi = self.fb.binary(bop, xi, yi);
        if self.spec.num_ints {
            let ext = if op == Int32Op::UShr { ConvOp::Uext } else { ConvOp::Sext };
            let z = self.fb.convert(ext, Type::I64, zi);
            self.store_int(dst as usize, z)?;
        } else {
            let conv = if op == Int32Op::UShr { ConvOp::FromUint } else { ConvOp::FromSint };
            let z = self.fb.convert(conv, Type::F64, zi);
            self.store_num(dst as usize, z)?;
        }
        self.fb.jump(join, &[]);
        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        self.ext_call_into(pc, insn, dst as usize)?;
        if !self.fb.is_filled() {
            self.fb.jump(join, &[]);
        }
        self.fb.switch_to_block(join);
        Ok(())
    }

    /// ToInt32 of a register known (on this path) to hold a number.
    fn int32_unguarded(&mut self, r: usize) -> V {
        match self.var(r) {
            Some(v) if self.kind(r) == Kind::Int => {
                let i = self.int_val(r, v);
                self.fb.convert(ConvOp::Wrap, Type::I32, i)
            }
            _ => {
                // The low bits of the truncated number when its magnitude is below 2^63 (one
                // compare, then the plain truncation, which is exact there); anything else,
                // NaN included, takes the modular reduction off the hot path.
                let f = self.num_unguarded(r);
                let mag = self.fb.unary(UnaryOp::Fabs, f);
                let lim = self.fb.f64const(9223372036854775808.0);
                let ok = self.fb.fcmp(FloatCC::Lt, mag, lim);
                let (fast, slow, join) = (self.fb.create_block(), self.fb.create_block(), self.fb.create_block());
                let res = self.fb.append_block_param(join, Type::I32);
                self.fb.brif(ok, fast, &[], slow, &[]);
                self.fb.switch_to_block(fast);
                let i = self.fb.convert(ConvOp::ToSint, Type::I64, f);
                let low = self.fb.convert(ConvOp::Wrap, Type::I32, i);
                self.fb.jump(join, &[low]);
                self.fb.switch_to_block(slow);
                self.fb.mark_cold();
                let wrapped = self.fb.convert(ConvOp::ToJsInt32, Type::I32, f);
                self.fb.jump(join, &[wrapped]);
                self.fb.switch_to_block(join);
                res
            }
        }
    }

    /// [`Tr::ext_call`] of an op writing only `R(dst)`, which may be unboxed: the op's contract
    /// makes its result a value of the register's kind, read back into its variable.
    fn ext_call_into(&mut self, pc: usize, insn: &Insn, dst: usize) -> Result<(), String> {
        let kind = self.def_kind(dst);
        let Some(var) = self.var_of(dst, kind) else {
            return self.ext_call(pc, insn, Some((dst as u8, 1)), None);
        };
        self.ext_call(pc, insn, None, None)?;
        let v = match kind {
            Kind::Num => self.payload_f64(dst),
            Kind::Int if self.spec.num_ints => {
                let f = self.payload_f64(dst);
                self.fb.convert(ConvOp::ToSintSat, Type::I64, f)
            }
            Kind::Int => self.payload_i64(dst),
            Kind::Bool => {
                let s = self.slots();
                self.fb.load(MemKind::I32U8, s, Self::roff(dst) + Self::BOOL)
            }
            k => return Err(format!("register {dst}: an extension result into {k:?}")),
        };
        self.fb.def_var(var, v);
        Ok(())
    }

    /// An [`ExtJit::Leaf`]: the language's leaf, else the op's helper.
    fn ext_leaf(&mut self, pc: usize, insn: &Insn, writes: Option<(u8, u8)>, leaf: super::ExtLeaf) -> Result<(), String> {
        if let Some(op) = L::jit_scalar(insn) {
            return self.scalar_leaf(pc, insn, writes, leaf, op);
        }
        self.ext_leaf_branch(pc, insn, writes, leaf, None)
    }

    /// An [`ExtJit::LeafRead`]: the inline read, else the leaf, else the helper.
    fn ext_leaf_read(&mut self, pc: usize, insn: &Insn, writes: Option<(u8, u8)>, leaf: super::ExtLeaf, read: super::ExtRead) -> Result<(), String> {
        if self.aot {
            return self.ext_leaf_branch(pc, insn, writes, leaf, None);
        }
        let slow = self.fb.create_block();
        let proto = self.p as *const Proto<L> as *const u8;
        let at = read.slot.and_then(|f| f(&mut self.fb, self.lang, proto, pc, slow));
        let w = match at {
            Some(_) => None,
            None => match (read.get)(&mut self.fb, self.lang, proto, pc, slow) {
                Some(w) => Some(w),
                None => return self.ext_leaf_branch(pc, insn, writes, leaf, None),
            },
        };
        let join = self.fb.create_block();
        if let Some((first, count)) = writes {
            let mut regs = Vec::new();
            for r in first as usize..(first as usize + count as usize).min(self.n()) {
                self.boxed(r)?;
                if r != read.reg as usize {
                    regs.push(r);
                }
            }
            self.drop_regs(&regs, true);
        }
        match (at, w) {
            (Some(at), _) => self.value_to(read.reg as usize, at, read.slot_flags, slow, join),
            (None, Some(w)) => self.word_to(read.reg as usize, w, read.words, slow, join)?,
            (None, None) => unreachable!("an inline read has an address or a word"),
        }
        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        self.ext_leaf_branch(pc, insn, writes, leaf, None)?;
        if !self.fb.is_filled() {
            self.fb.jump(join, &[]);
        }
        self.fb.switch_to_block(join);
        Ok(())
    }

    /// An [`ExtJit::Store`]: `R(a)` moved over the value the language addresses
    /// ([`Tr::value_store`], then the register released); else the store's leaf, else the helper.
    fn ext_store(&mut self, pc: usize, insn: &Insn, a: usize, store: super::ExtStore) -> Result<(), String> {
        let writes = Some((a as u8, 1));
        if a >= self.n() || self.aot {
            return self.ext_store_slow(pc, insn, writes, store);
        }
        self.boxed(a)?;
        self.sync(a);
        let slow = self.fb.create_block();
        let proto = self.p as *const Proto<L> as *const u8;
        let Some(at) = (store.slot)(&mut self.fb, self.lang, proto, pc, slow) else {
            return self.ext_store_slow(pc, insn, writes, store);
        };
        let join = self.fb.create_block();
        self.value_store(a, at, store.flags, slow)?;
        self.drop_reg(a);
        self.store_tag(a, self.spec.nil_tag);
        self.fb.jump(join, &[]);
        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        self.ext_store_slow(pc, insn, writes, store)?;
        if !self.fb.is_filled() {
            self.fb.jump(join, &[]);
        }
        self.fb.switch_to_block(join);
        Ok(())
    }

    fn ext_store_slow(&mut self, pc: usize, insn: &Insn, writes: Option<(u8, u8)>, store: super::ExtStore) -> Result<(), String> {
        match store.leaf {
            Some(leaf) => self.ext_leaf_branch(pc, insn, writes, leaf, None),
            None => self.ext_call(pc, insn, writes, None),
        }
    }

    /// A clone of the VM value at `at` (loaded with flags `fl`, borrowed) into boxed `R(a)`,
    /// then to `join`: trivial values and counted handles; anything else to `slow`.
    pub(super) fn value_to(&mut self, a: usize, at: V, fl: MemFlags, slow: Block, join: Block) {
        let t = self.fb.load_with(MemKind::I32U8, at, 0, fl);
        let triv = self.in_mask(self.spec.trivial, t);
        let copy = self.fb.create_block();
        let other = self.fb.create_block();
        self.fb.brif(triv, copy, &[], other, &[]);
        self.fb.switch_to_block(other);
        match self.spec.rc {
            Some(rc) => {
                let is_rc = self.in_mask(rc.tags, t);
                let inc = self.fb.create_block();
                self.fb.brif(is_rc, inc, &[], slow, &[]);
                self.fb.switch_to_block(inc);
                let ptr = self.fb.load_with(PTR_MEM, at, PAYLOAD, fl);
                self.rc_inc_ptr(ptr);
                self.fb.jump(copy, &[]);
            }
            None => self.fb.jump(slow, &[]),
        }
        self.fb.switch_to_block(copy);
        // Read before the release, which may free what holds the value.
        let w0 = self.fb.load_with(MemKind::I64, at, 0, fl);
        let w1 = self.fb.load_with(MemKind::I64, at, 8, fl);
        self.drop_reg(a);
        let s = self.slots();
        self.fb.store(MemKind::I64, s, w0, Self::roff(a));
        self.fb.store(MemKind::I64, s, w1, Self::roff(a) + 8);
        self.fb.jump(join, &[]);
    }
    /// An [`ExtJit::LeafBranch`] (`branch` set) or [`ExtJit::Leaf`]: the leaf, else the helper.
    fn ext_leaf_branch(&mut self, pc: usize, insn: &Insn, writes: Option<(u8, u8)>, leaf: super::ExtLeaf, branch: impl Into<Option<usize>>) -> Result<(), String> {
        let branch = branch.into();
        self.before_leaf(insn, writes)?;
        let f = self.helper(leaf as usize, &[PTR, PTR, Type::I32, PTR], Some(Type::I32));
        let proto = self.sym(Sym::Proto, self.p as *const Proto<L> as i64);
        let pcv = self.i32c(pc as i64);
        let s = self.slots();
        let r = self.fb.call_fn(f, &[self.lang, proto, pcv, s])[0];
        self.after_leaf(pc, insn, writes, r, branch)
    }

    /// An [`ExtJit::State`].
    fn ext_state(&mut self, pc: usize, insn: &Insn, writes: Option<(u8, u8)>) -> Result<(), String> {
        self.before_leaf(insn, writes)?;
        let f = self.helper(helpers::h_state::<L> as helpers::HState<L> as usize, &[PTR, PTR, Type::I32, Type::I32, PTR], Some(Type::I32));
        let (word, aux) = (self.i32c(insn.word as i32 as i64), self.i32c(insn.aux as i32 as i64));
        let s = self.slots();
        let r = self.fb.call_fn(f, &[self.lang, self.th, word, aux, s])[0];
        self.after_leaf(pc, insn, writes, r, None)
    }

    /// The registers a leaf for `insn` reads and writes are in their slots.
    fn before_leaf(&mut self, insn: &Insn, writes: Option<(u8, u8)>) -> Result<(), String> {
        if let Some((first, count)) = writes {
            for r in first as usize..(first as usize + count as usize).min(self.n()) {
                self.boxed(r)?;
            }
        }
        let used = uses_of::<L>(self.p, insn, self.n());
        self.sync_set(&used);
        Ok(())
    }

    /// Go on after a leaf that returned `r`, through the op's helper if it declined.
    fn after_leaf(&mut self, pc: usize, insn: &Insn, writes: Option<(u8, u8)>, r: V, branch: Option<usize>) -> Result<(), String> {
        let zero = self.i32c(0);
        let done = self.fb.icmp(IntCC::Eq, r, zero);
        let slow = self.fb.create_block();
        let join = self.fb.create_block();
        match branch {
            Some(t) => {
                let other = self.fb.create_block();
                self.fb.brif(done, join, &[], other, &[]);
                self.fb.switch_to_block(other);
                let two = self.i32c(2);
                let taken = self.fb.icmp(IntCC::Eq, r, two);
                let to = self.to(t);
                self.fb.brif(taken, to, &[], slow, &[]);
            }
            None => self.fb.brif(done, join, &[], slow, &[]),
        }
        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        self.ext_call(pc, insn, writes, branch)?;
        if !self.fb.is_filled() {
            self.fb.jump(join, &[]);
        }
        self.fb.switch_to_block(join);
        Ok(())
    }

    /// Run the leaf op `insn` whose inline form did not apply: in one call, unless that keeps
    /// happening.
    fn ext_slow(&mut self, pc: usize, insn: &Insn, writes: Option<(u8, u8)>, leaf: super::ExtLeaf) -> Result<(), String> {
        if self.loose.contains(&((pc + insn.len as usize) as u32)) {
            return self.ext_leaf_branch(pc, insn, writes, leaf, None);
        }
        self.ext_call(pc, insn, writes, None)
    }

    fn ext_call(&mut self, pc: usize, insn: &Insn, writes: Option<(u8, u8)>, branch: Option<usize>) -> Result<(), String> {
        if let Some((first, count)) = writes {
            for r in first as usize..first as usize + count as usize {
                if r < self.n() {
                    self.boxed(r)?;
                }
            }
        }
        let used = uses_of::<L>(self.p, insn, self.n());
        self.sync_set(&used);
        let st = self.call_pc(helpers::h_ext::<L> as helpers::H1<L> as usize, pc, None);
        let one = self.i32c(1);
        let thrown = self.fb.icmp(IntCC::Eq, st, one);
        let cont = self.fb.create_block();
        let bad = self.fb.create_block();
        self.fb.brif(thrown, bad, &[], cont, &[]);
        self.fb.switch_to_block(bad);
        self.fb.mark_cold();
        self.exit(pc, EXIT_THROW);
        self.fb.switch_to_block(cont);
        let next = pc + insn.len as usize;
        if let Some(t) = branch {
            let three = self.i32c(3);
            let jump = self.fb.icmp(IntCC::Eq, st, three);
            self.branch(jump, t, next);
        }
        Ok(())
    }
}

/// The helper running core op `op`: a small one of its own for the common table, global and
/// length ops, else `h_op`.
fn op_helper<L: Lang>(op: Op) -> usize {
    macro_rules! one {
        ($($o:ident),*) => {
            match op {
                $(Op::$o => helpers::h_one::<L, { Op::$o as u8 }> as helpers::H1<L> as usize,)*
                _ => helpers::h_op::<L> as helpers::H1<L> as usize,
            }
        };
    }
    one!(GetIndex, SetIndex, GetField, SetField, Method, GetGlobal, SetGlobal, Len, Concat, GetUpvalCell, SetUpvalCell)
}

/// The fast-hook leaf of `op` ([`Lang::JIT_FAST_HOOKS`]).
fn fast_hook<L: Lang>(op: Op) -> Option<usize> {
    if !L::JIT_FAST_HOOKS {
        return None;
    }
    macro_rules! one {
        ($($o:ident),*) => {
            match op {
                $(Op::$o => Some(helpers::h_fast::<L, { Op::$o as u8 }> as helpers::H1<L> as usize),)*
                _ => None,
            }
        };
    }
    one!(GetIndex, SetIndex, GetField, SetField, Method, GetGlobal)
}

/// How [`Tr::move_boxed`] copies a value it does not handle inline.
#[derive(Clone, Copy)]
enum Fallback {
    /// Run the op at the pc (`LoadK`, `GetUpval`).
    Op,
    /// `R(dst) = R(src)`.
    Move(usize, usize),
}

fn int_cc(op: I32Op) -> IntCC {
    match op {
        I32Op::Eq => IntCC::Eq,
        I32Op::Ne => IntCC::Ne,
        I32Op::Lt => IntCC::Slt,
        I32Op::Le => IntCC::Sle,
        I32Op::Gt => IntCC::Sgt,
        I32Op::Ge => IntCC::Sge,
        I32Op::LtUn => IntCC::Ult,
        I32Op::LeUn => IntCC::Ule,
        I32Op::GtUn => IntCC::Ugt,
        _ => IntCC::Uge,
    }
}

fn icc(c: CmpOp) -> IntCC {
    match c {
        CmpOp::Eq => IntCC::Eq,
        CmpOp::Ne => IntCC::Ne,
        CmpOp::Lt => IntCC::Slt,
        CmpOp::Le => IntCC::Sle,
        CmpOp::Gt => IntCC::Sgt,
        CmpOp::Ge => IntCC::Sge,
    }
}

fn fcc(c: CmpOp) -> FloatCC {
    match c {
        CmpOp::Eq => FloatCC::Eq,
        CmpOp::Ne => FloatCC::Ne,
        CmpOp::Lt => FloatCC::Lt,
        CmpOp::Le => FloatCC::Le,
        CmpOp::Gt => FloatCC::Gt,
        CmpOp::Ge => FloatCC::Ge,
    }
}

/// The register an op that `h_op` runs writes (its first, for `Method`).
fn dest_of(op: Op, insn: &Insn) -> Option<usize> {
    match op {
        Op::SetUpvalCell | Op::SetCell | Op::SetGlobal | Op::SetIndex | Op::SetField | Op::PushHandler
        | Op::PopHandler | Op::ForGenPrep => None,
        _ => Some(insn.a()),
    }
}

/// Registers the op reads.
fn uses_of<L: Lang>(p: &Proto<L>, insn: &Insn, n: usize) -> RegSet {
    analyze::uses(p, insn, n)
}

impl<L: Lang> Tr<'_, '_, L> {
    // ---- direct calls and returns -------------------------------------------------------

    fn ptrc(&mut self, v: i64) -> V {
        self.fb.iconst(PTR, v)
    }

    /// A pointer-sized integer truncated to I32.
    fn ptr_to_i32(&mut self, v: V) -> V {
        if PTR == Type::I32 { v } else { self.fb.convert(ConvOp::Wrap, Type::I32, v) }
    }

    /// An I32 zero-extended to a pointer-sized integer.
    fn i32_to_ptr(&mut self, v: V) -> V {
        if PTR == Type::I32 { v } else { self.fb.convert(ConvOp::Uext, PTR, v) }
    }

    /// An I64 truncated to a pointer-sized integer.
    fn i64_to_ptr(&mut self, v: V) -> V {
        if PTR == Type::I64 { v } else { self.fb.convert(ConvOp::Wrap, PTR, v) }
    }

    /// The address `live` that `s` names: a constant, or in an AOT compile its symbol.
    fn sym(&mut self, s: Sym, live: i64) -> V {
        if !self.aot {
            return self.ptrc(live);
        }
        let id = match self.syms.iter().position(|&x| x == s) {
            Some(i) => i as u32,
            None => {
                self.externs.push(live as u64);
                self.syms.push(s);
                self.externs.len() as u32 - 1
            }
        };
        self.fb.symbol_addr(id)
    }

    /// The address of static data of this binary (pointer-sized).
    fn static_addr(&mut self, addr: usize) -> V {
        if self.aot {
            self.sym(Sym::Code(addr), addr as i64)
        } else {
            self.ptrc(addr as i64)
        }
    }

    /// Continue in a fresh block when `ok`, else jump to `bad`.
    fn guard_or(&mut self, ok: V, bad: Block) {
        let cont = self.fb.create_block();
        self.fb.brif(ok, cont, &[], bad, &[]);
        self.fb.switch_to_block(cont);
    }

    /// Write the unboxed registers below `a` back to their slots.
    fn sync_below(&mut self, a: usize) {
        for r in 0..a.min(self.n()) {
            self.sync(r);
        }
    }

    /// `Call a, nargs + 1, c` where the callee is a closure whose prototype has native code:
    /// push its frame inline and call its code on a slab frame, without the interpreter. A
    /// callee that returns the values wanted finishes the return itself (`EXIT_DONE`); another
    /// return is finished by `h_finish`. Any other exit leaves the callee innermost: this frame
    /// exits too (its pc already past the call), the interpreter continues the callee and then
    /// this frame. Everything unusual (another callee, no code, too few arguments, the depth
    /// limit, a full frame or slab buffer, too short a register stack) takes `h_call`. `nargs` is
    /// `None` for `B == 0` (the arguments up to the top).
    fn direct_call(&mut self, pc: usize, a: usize, nargs: Option<usize>, c: usize) {
        if c == 2 && nargs.is_some_and(|n| self.inline_constant_call(pc, a, n) || self.forward_call(pc, a, n)) {
            return;
        }
        if self.compact_call(pc, a) {
            let st = self.call_pc(helpers::h_call::<L> as helpers::H1<L> as usize, pc, None);
            self.status(st, pc);
            return;
        }
        let cs = self.spec.call.expect("call spec");
        let lay = &self.lay;
        let (fs, f_closure, f_func, f_base, f_extent, f_pc, f_nvarargs, f_handlers, f_want) = (
            lay.frame_size,
            lay.f_closure,
            lay.f_func,
            lay.f_base,
            lay.f_extent,
            lay.f_pc,
            lay.f_nvarargs,
            lay.f_handlers,
            lay.f_want,
        );
        let (t_fptr, t_flen, t_fcap, t_hlen, t_slen, t_limit, t_jtop, t_jend) = (
            lay.t_fptr, lay.t_flen, lay.t_fcap, lay.t_hlen, lay.t_slen, lay.t_limit, lay.t_jtop, lay.t_jend,
        );
        let (cl_proto, cl_upvals, rc_value, p_nparams, p_max_stack, p_dentry, p_dconsts) = (
            lay.cl_proto,
            lay.cl_upvals,
            lay.rc_value,
            lay.p_nparams,
            lay.p_max_stack,
            lay.p_dentry,
            lay.p_dconsts,
        );
        let (jfs, jf_exception, jf_slots, jf_consts, jf_interp, jf_resume, jf_chunk, jf_upvals, jf_raised) = (
            lay.jf_size,
            lay.jf_exception,
            lay.jf_slots,
            lay.jf_consts,
            lay.jf_interp,
            lay.jf_resume,
            lay.jf_chunk,
            lay.jf_upvals,
            lay.jf_raised,
        );
        let th = self.th;
        let slow = self.fb.create_block();
        let join = self.fb.create_block();

        // The callee: a closure with a direct entry and enough arguments.
        let t = self.tag(a);
        let is_fn = self.is_tag(t, cs.tag);
        self.guard_or(is_fn, slow);
        // With frame leaves the site caches its callees: `cell` is the way holding this one
        // (null when the site resolved it without binding).
        let site = L::JIT_FRAME.map(|_| {
            let c = super::CallCell::<L>::site();
            let addr = c.as_ptr() as i64;
            self.cells.push(c);
            (self.cells.len() as u32 - 1, addr)
        });
        let (cl, cell) = match (site, L::JIT_RESOLVE) {
            (Some((site_n, site)), _) => {
                let (c_key, c_closure, c_epoch) = (self.lay.c_key, self.lay.c_closure, self.lay.c_epoch);
                let s = self.slots();
                let word = self.fb.load(HANDLE_AS_I64, s, Self::roff(a) + PAYLOAD);
                let now = (self.call_epoch != 0).then(|| {
                    let ea = self.sym(Sym::Epoch, self.call_epoch as i64);
                    self.fb.load(MemKind::I32, ea, 0)
                });
                let have = self.fb.create_block();
                let cl = self.fb.append_block_param(have, PTR);
                let cell = self.fb.append_block_param(have, PTR);
                for way in 0..super::CALL_WAYS {
                    let sitep = self.sym(Sym::Site(site_n), site);
                    let wo = self.ptrc((way * std::mem::size_of::<super::CallCell<L>>()) as i64);
                    let cellp = self.fb.binary(BinaryOp::Iadd, sitep, wo);
                    let key = self.fb.load(MemKind::I64, cellp, c_key);
                    let mut hit = self.fb.icmp(IntCC::Eq, word, key);
                    if let Some(now) = now {
                        let then = self.fb.load(MemKind::I32, cellp, c_epoch);
                        let same = self.fb.icmp(IntCC::Eq, now, then);
                        hit = self.fb.binary(BinaryOp::Band, hit, same);
                    }
                    let cached = self.fb.create_block();
                    let next = self.fb.create_block();
                    self.fb.brif(hit, cached, &[], next, &[]);
                    self.fb.switch_to_block(cached);
                    let c = self.fb.load(PTR_MEM, cellp, c_closure);
                    self.fb.jump(have, &[c, cellp]);
                    self.fb.switch_to_block(next);
                }
                self.fb.mark_cold();
                let f = self.helper(
                    helpers::h_bind::<L> as helpers::HBind<L> as usize,
                    &[PTR, PTR, Type::I32, Type::I32],
                    Some(PTR),
                );
                let (rv, pcv) = (self.i32c(a as i64), self.i32c(pc as i64));
                let sitep = self.sym(Sym::Site(site_n), site);
                let c = self.fb.call_fn(f, &[self.frame, sitep, rv, pcv])[0];
                let z = self.ptrc(0);
                let some = self.fb.icmp(IntCC::Ne, c, z);
                let bound_b = self.fb.create_block();
                self.fb.brif(some, bound_b, &[], slow, &[]);
                self.fb.switch_to_block(bound_b);
                let bound = self.fb.load(PTR_MEM, self.frame, off::SCRATCH);
                self.fb.jump(have, &[c, bound]);
                self.fb.switch_to_block(have);
                (cl, Some(cell))
            }
            (None, Some(resolve)) => {
                let sa = self.slot_addr(a);
                let f = self.helper(resolve as usize, &[PTR], Some(PTR));
                let cl = self.fb.call_fn(f, &[sa])[0];
                let z = self.ptrc(0);
                let some = self.fb.icmp(IntCC::Ne, cl, z);
                self.guard_or(some, slow);
                (cl, None)
            }
            (None, None) => {
                let s = self.slots();
                let h = self.fb.load(PTR_MEM, s, Self::roff(a) + PAYLOAD);
                if let Some((koff, kv)) = cs.kind {
                    let k = self.fb.load(MemKind::I32U8, h, koff());
                    let ok = self.is_tag(k, kv);
                    self.guard_or(ok, slow);
                }
                let co = self.ptrc((cs.closure)() as i64);
                (self.fb.binary(BinaryOp::Iadd, h, co), None)
            }
        };
        let rcw = self.fb.load(PTR_MEM, cl, cl_proto);
        let ro = self.ptrc(rc_value as i64);
        let p = self.fb.binary(BinaryOp::Iadd, rcw, ro);
        let leaf = self.inline_target(pc, c);
        let splice = if leaf.is_none() { self.splice_target(pc) } else { None };
        if let (Some(q), Some(cellp), Some(n), Some((word, mask))) = (leaf, cell, nargs, L::JIT_FRAME.and_then(|f| f.inline)) {
            // The site's bound way names the prototype the interpreter saw, and the language
            // allows running it in place.
            let call = self.fb.create_block();
            let z = self.ptrc(0);
            let bound = self.fb.icmp(IntCC::Ne, cellp, z);
            let checks = self.fb.create_block();
            self.fb.brif(bound, checks, &[], call, &[]);
            self.fb.switch_to_block(checks);
            let want = self.ptrc(Rc::as_ptr(&q) as i64);
            let same = self.fb.icmp(IntCC::Eq, p, want);
            let w = self.fb.load(MemKind::I64, cellp, self.lay.c_words + 8 * word as i32);
            let m = self.i64c(mask as i64);
            let bits = self.fb.binary(BinaryOp::Band, w, m);
            let z64 = self.i64c(0);
            let allowed = self.fb.icmp(IntCC::Ne, bits, z64);
            let ok = self.fb.binary(BinaryOp::Band, same, allowed);
            let body = self.fb.create_block();
            self.fb.brif(ok, body, &[], call, &[]);
            self.fb.switch_to_block(body);
            self.inlined.push(Rc::downgrade(&q));
            self.inline_leaf(pc, &q, a, n, call, join);
            self.fb.switch_to_block(call);
        }
        let entry = self.fb.load(PTR_MEM, p, p_dentry);
        let z = self.ptrc(0);
        let has = self.fb.icmp(IntCC::Ne, entry, z);
        self.guard_or(has, slow);
        // The spliced body stands for the callee's code as it was compiled last.
        let splice = splice.map(|s| {
            let want = self.ptrc(Rc::as_ptr(&s.q) as i64);
            let same = self.fb.icmp(IntCC::Eq, p, want);
            let code = self.ptrc(s.entry as i64);
            let fresh = self.fb.icmp(IntCC::Eq, entry, code);
            (s, self.fb.binary(BinaryOp::Band, same, fresh))
        });

        // Room: depth, frame buffer, slab, register stack.
        let flen = self.fb.load(PTR_MEM, th, t_flen);
        let one = self.ptrc(1);
        let depth = self.fb.binary(BinaryOp::Iadd, flen, one);
        let limit = self.fb.load(U32_AS_PTR, th, t_limit);
        let under = self.fb.icmp(IntCC::Ult, depth, limit);
        self.guard_or(under, slow);
        let fcap = self.fb.load(PTR_MEM, th, t_fcap);
        let room = self.fb.icmp(IntCC::Ult, flen, fcap);
        self.guard_or(room, slow);
        let jf = self.fb.load(PTR_MEM, th, t_jtop);
        let jend = self.fb.load(PTR_MEM, th, t_jend);
        let free = self.fb.icmp(IntCC::Ne, jf, jend);
        self.guard_or(free, slow);
        let fptr = self.fb.load(PTR_MEM, th, t_fptr);
        let fsz = self.ptrc(fs as i64);
        let off = self.fb.binary(BinaryOp::Imul, flen, fsz);
        let nf = self.fb.binary(BinaryOp::Iadd, fptr, off);
        let caller = self.fb.binary(BinaryOp::Isub, nf, fsz);
        let cbase = self.fb.load(MemKind::I32, caller, f_base);
        let delta = self.i32c(a as i64 + 1);
        let nb = self.fb.binary(BinaryOp::Iadd, cbase, delta);
        // A frame hook's entry helper fills missing parameters of a known-count call, and so
        // does the defaults leaf.
        let check_params = !((L::FRAME_HOOKS || (L::BIND_ARGS && L::DEFAULTS)) && nargs.is_some());
        let np = self.fb.load(MemKind::I32U8, p, p_nparams);
        let enough = match nargs {
            Some(n) => {
                let na = self.i32c(n as i64);
                self.fb.icmp(IntCC::Ule, np, na)
            }
            None => {
                // `B == 0`: the arguments run up to the top a multi-result op left.
                let top = self.fb.load(PTR_MEM, th, self.lay.t_top);
                let top32 = self.ptr_to_i32(top);
                let na = self.fb.binary(BinaryOp::Isub, top32, nb);
                self.fb.icmp(IntCC::Sge, na, np)
            }
        };
        if check_params {
            self.guard_or(enough, slow);
        }
        // With `Lang::DEFAULTS`, a known-count call passing fewer arguments than the parameters:
        // whether it passed them all (else the defaults leaf fills the rest).
        let mut fill = None;
        if L::BIND_ARGS {
            // The interpreter binds the arguments of a prototype that asks for it, or of a call
            // with another count than its parameters: `h_call` does, unless defaults fill them.
            let bind = self.fb.load(MemKind::I32U8, p, self.lay.p_bind);
            let z8 = self.i32c(0);
            let plain = self.fb.icmp(IntCC::Eq, bind, z8);
            self.guard_or(plain, slow);
            match nargs {
                Some(n) => {
                    let na = self.i32c(n as i64);
                    let exact = self.fb.icmp(IntCC::Eq, np, na);
                    if L::DEFAULTS {
                        let fewer = self.fb.icmp(IntCC::Ugt, np, na);
                        let ok = self.fb.binary(BinaryOp::Bor, exact, fewer);
                        self.guard_or(ok, slow);
                        fill = Some((exact, n));
                    } else {
                        self.guard_or(exact, slow);
                    }
                }
                None => {
                    let top = self.fb.load(PTR_MEM, th, self.lay.t_top);
                    let top32 = self.ptr_to_i32(top);
                    let na = self.fb.binary(BinaryOp::Isub, top32, nb);
                    let exact = self.fb.icmp(IntCC::Eq, na, np);
                    self.guard_or(exact, slow);
                }
            }
        }
        let ms = self.fb.load(MemKind::I32U16, p, p_max_stack);
        let ext = self.fb.binary(BinaryOp::Iadd, nb, ms);
        let extp = self.i32_to_ptr(ext);
        let slen = self.fb.load(PTR_MEM, th, t_slen);
        let fits = self.fb.icmp(IntCC::Ule, extp, slen);
        self.guard_or(fits, slow);
        if let Some((exact, n)) = fill {
            let filled = self.fb.create_block();
            let leaf = self.fb.create_block();
            self.fb.brif(exact, filled, &[], leaf, &[]);
            self.fb.switch_to_block(leaf);
            let f = self.helper(
                helpers::h_defaults::<L> as helpers::HDefaults<L> as usize,
                &[PTR, Type::I32, Type::I32],
                Some(Type::I32),
            );
            let sa = self.slot_addr(a);
            let na = self.i32c(n as i64);
            let st = self.fb.call_fn(f, &[sa, na, np])[0];
            let zero = self.i32c(0);
            let ok = self.fb.icmp(IntCC::Eq, st, zero);
            self.fb.brif(ok, filled, &[], slow, &[]);
            self.fb.switch_to_block(filled);
        }

        // Commit: this frame's pc past the call, the callee's frame, a slab frame.
        let npc = self.i32c(pc as i64 + 1);
        self.fb.store(MemKind::I32, caller, npc, f_pc);
        self.fb.store(PTR_MEM, nf, cl, f_closure);
        let one32 = self.i32c(1);
        let func = self.fb.binary(BinaryOp::Isub, nb, one32);
        self.fb.store(MemKind::I32, nf, func, f_func);
        self.fb.store(MemKind::I32, nf, nb, f_base);
        self.fb.store(MemKind::I32, nf, ext, f_extent);
        let z32 = self.i32c(0);
        self.fb.store(MemKind::I32, nf, z32, f_pc);
        self.fb.store(MemKind::I32, nf, z32, f_nvarargs);
        let hlen = self.fb.load(PTR_MEM, th, t_hlen);
        let hlen32 = self.ptr_to_i32(hlen);
        self.fb.store(MemKind::I32, nf, hlen32, f_handlers);
        let want = self.i32c(c as i64 - 1);
        self.fb.store(MemKind::I32, nf, want, f_want);
        self.fb.store(PTR_MEM, th, depth, t_flen);
        let jsz = self.ptrc(jfs as i64);
        let jnext = self.fb.binary(BinaryOp::Iadd, jf, jsz);
        self.fb.store(PTR_MEM, th, jnext, t_jtop);
        let s = self.slots();
        let win = self.ptrc((a as i64 + 1) * VS as i64);
        let cslots = self.fb.binary(BinaryOp::Iadd, s, win);
        self.fb.store(PTR_MEM, jf, cslots, jf_slots);
        let dc = self.fb.load(PTR_MEM, p, p_dconsts);
        self.fb.store(PTR_MEM, jf, dc, jf_consts);
        self.fb.store(PTR_MEM, jf, self.interp, jf_interp);
        let z64 = self.i64c(0);
        self.fb.store(MemKind::I64, jf, z64, jf_resume);
        self.fb.store(PTR_MEM, jf, p, jf_chunk);
        let up = self.fb.load(PTR_MEM, cl, cl_upvals);
        self.fb.store(PTR_MEM, jf, up, jf_upvals);
        let one64 = self.i64c(1);
        self.fb.store(MemKind::I64, jf, one64, jf_raised);
        if L::FRAME_HOOKS {
            let na = match nargs {
                Some(n) => self.i32c(n as i64),
                None => {
                    let top = self.fb.load(PTR_MEM, th, self.lay.t_top);
                    let top32 = self.ptr_to_i32(top);
                    self.fb.binary(BinaryOp::Isub, top32, nb)
                }
            };
            let entered = self.fb.create_block();
            let hook = self.fb.create_block();
            match (L::JIT_FRAME, cell) {
                (Some(leaves), Some(cellp)) => {
                    let leaf = self.fb.create_block();
                    let z = self.ptrc(0);
                    let bound = self.fb.icmp(IntCC::Ne, cellp, z);
                    self.fb.brif(bound, leaf, &[], hook, &[]);
                    self.fb.switch_to_block(leaf);
                    let f = self.helper(leaves.enter as usize, &[PTR, PTR, PTR, Type::I32], Some(Type::I32));
                    let wo = self.ptrc(self.lay.c_words as i64);
                    let words = self.fb.binary(BinaryOp::Iadd, cellp, wo);
                    let st = self.fb.call_fn(f, &[self.lang, words, cslots, na])[0];
                    let zero = self.i32c(0);
                    let ok = self.fb.icmp(IntCC::Eq, st, zero);
                    self.fb.brif(ok, entered, &[], hook, &[]);
                }
                _ => self.fb.jump(hook, &[]),
            }
            self.fb.switch_to_block(hook);
            let f = self.helper(
                helpers::h_enter::<L> as helpers::HEnter<L> as usize,
                &[PTR, PTR, Type::I32],
                Some(Type::I32),
            );
            let st = self.fb.call_fn(f, &[self.frame, jf, na])[0];
            let zero = self.i32c(0);
            let ok = self.fb.icmp(IntCC::Eq, st, zero);
            let refused = self.fb.create_block();
            self.fb.brif(ok, entered, &[], refused, &[]);
            self.fb.switch_to_block(refused);
            self.fb.mark_cold();
            self.fb.store(PTR_MEM, th, jf, t_jtop);
            self.reload();
            self.status(st, pc);
            self.fb.jump(join, &[]);
            self.fb.switch_to_block(entered);
        }

        let after = self.fb.create_block();
        let word = self.fb.append_block_param(after, Type::I64);
        let sig = self.fb.func.import_signature(Signature::new(vec![PTR], vec![Type::I64]));
        if let Some((s, ok)) = splice {
            let body = self.fb.create_block();
            let call = self.fb.create_block();
            self.fb.brif(ok, body, &[], call, &[]);
            self.fb.switch_to_block(body);
            self.splice(s, jf, dc, up, a, after);
            self.fb.switch_to_block(call);
        }
        let w = self.fb.call_indirect(sig, entry, &[jf])[0];
        self.fb.jump(after, &[w]);
        self.fb.switch_to_block(after);
        self.fb.store(PTR_MEM, th, jf, t_jtop);
        // The callee's helpers keep its slots current; ours are just below.
        let js = self.fb.load(PTR_MEM, jf, jf_slots);
        let ns = self.fb.binary(BinaryOp::Isub, js, win);
        if self.outer.is_some() {
            // A spliced body's frame is not this code's own: the reload reads it as other memory.
            self.fb.store(PTR_MEM, self.frame, ns, off::SLOTS);
        } else {
            self.fb.store_with(PTR_MEM, self.frame, ns, off::SLOTS, MemFlags::new(AliasClass::FRAME));
        }
        // Read back from the frame, so accesses through it keep the slots' alias class.
        self.reload();
        let mask = self.i64c(0xff);
        let kind = self.fb.binary(BinaryOp::Band, word, mask);
        let done = self.i64c(EXIT_DONE as i64);
        let is_done = self.fb.icmp(IntCC::Eq, kind, done);
        let not_done = self.fb.create_block();
        self.fb.brif(is_done, join, &[], not_done, &[]);

        self.fb.switch_to_block(not_done);
        let ret = self.i64c(EXIT_RETURN as i64);
        let is_ret = self.fb.icmp(IntCC::Eq, kind, ret);
        let finish = self.fb.create_block();
        let nested = self.fb.create_block();
        self.fb.brif(is_ret, finish, &[], nested, &[]);
        self.fb.switch_to_block(finish);
        let f = self.helper(
            helpers::h_finish::<L> as helpers::HFinish<L> as usize,
            &[PTR, Type::I64],
            None,
        );
        self.fb.call_fn(f, &[jf, word]);
        self.reload();
        self.fb.jump(join, &[]);

        // The callee did not return: hand its exception (if any) up and leave.
        self.fb.switch_to_block(nested);
        self.fb.mark_cold();
        let e0 = self.fb.load(MemKind::I64, jf, jf_exception);
        let e1 = self.fb.load(MemKind::I64, jf, jf_exception + 8);
        self.fb.store(MemKind::I64, self.frame, e0, off::EXCEPTION);
        self.fb.store(MemKind::I64, self.frame, e1, off::EXCEPTION + 8);
        let nil = self.i32c(self.spec.nil_tag as i64);
        self.fb.store(MemKind::I32U8, jf, nil, jf_exception);
        let raised = self.fb.load(MemKind::I64, jf, jf_raised);
        self.fb.store(MemKind::I64, self.frame, raised, off::RAISED);
        self.sync_below(a);
        self.ret_word(word);

        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        let st = self.call_pc(helpers::h_call::<L> as helpers::H1<L> as usize, pc, None);
        self.status(st, pc);
        self.fb.jump(join, &[]);
        self.fb.switch_to_block(join);
    }

    /// `Return a, n + 1` when the frame's caller wants exactly `n` values, no handler of the
    /// frame is left and nothing lies above it: the results move to the callee slot and up, the
    /// frame's registers are cleared, the frame is popped, the top is left above the results
    /// (as the interpreter's return leaves it, so that the caller's own return finds nothing
    /// above its frame), and the code returns `EXIT_DONE` (without writing unboxed registers
    /// back). Otherwise the interpreter returns (`EXIT_RETURN`).
    fn fast_return(&mut self, pc: usize, a: usize, n: usize) {
        let lay = &self.lay;
        let (fs, f_extent, f_handlers, f_want, t_fptr, t_flen, t_hlen, t_top) = (
            lay.frame_size,
            lay.f_extent,
            lay.f_handlers,
            lay.f_want,
            lay.t_fptr,
            lay.t_flen,
            lay.t_hlen,
            lay.t_top,
        );
        let th = self.th;
        let flen = self.fb.load(PTR_MEM, th, t_flen);
        let fptr = self.fb.load(PTR_MEM, th, t_fptr);
        let fsz = self.ptrc(fs as i64);
        let end = self.fb.binary(BinaryOp::Imul, flen, fsz);
        let end = self.fb.binary(BinaryOp::Iadd, fptr, end);
        let fr = self.fb.binary(BinaryOp::Isub, end, fsz);
        let want = self.fb.load(MemKind::I32, fr, f_want);
        let f_func = self.lay.f_func;
        let func = self.fb.load(U32_AS_PTR, fr, f_func);
        let nn = self.i32c(n as i64);
        let ok_want = self.fb.icmp(IntCC::Eq, want, nn);
        let hl = self.fb.load(PTR_MEM, th, t_hlen);
        let fh = self.fb.load(U32_AS_PTR, fr, f_handlers);
        let ok_h = self.fb.icmp(IntCC::Eq, hl, fh);
        let top = self.fb.load(PTR_MEM, th, t_top);
        let ext = self.fb.load(U32_AS_PTR, fr, f_extent);
        let ok_top = self.fb.icmp(IntCC::Ule, top, ext);
        let ok = self.fb.binary(BinaryOp::Band, ok_want, ok_h);
        let ok = self.fb.binary(BinaryOp::Band, ok, ok_top);
        let fast = self.fb.create_block();
        let slow = self.fb.create_block();
        self.fb.brif(ok, fast, &[], slow, &[]);
        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        self.exit(pc, EXIT_RETURN);

        self.fb.switch_to_block(fast);
        if L::FRAME_HOOKS {
            // The hook sees the results in their slots (and may replace them).
            for r in a..a + n {
                self.sync(r);
            }
            let cont = self.fb.create_block();
            if let Some(leaves) = L::JIT_FRAME {
                let f = self.helper(leaves.leave as usize, &[PTR, PTR, PTR], Some(Type::I32));
                let regs = self.slots();
                let ret = if n >= 1 { self.slot_addr(a) } else { self.ptrc(0) };
                let st = self.fb.call_fn(f, &[self.lang, regs, ret])[0];
                let zero = self.i32c(0);
                let left = self.fb.icmp(IntCC::Eq, st, zero);
                let hooked = self.fb.create_block();
                self.fb.brif(left, cont, &[], hooked, &[]);
                self.fb.switch_to_block(hooked);
                self.fb.mark_cold();
            }
            let f = self.helper(helpers::h_leave::<L> as helpers::HLeave<L> as usize, &[PTR, Type::I32, Type::I32], None);
            let (ra, rn) = (self.i32c(a as i64), self.i32c(n as i64));
            self.fb.call_fn(f, &[self.frame, ra, rn]);
            self.reload();
            self.fb.jump(cont, &[]);
            self.fb.switch_to_block(cont);
        }
        let nil = self.spec.nil_tag;
        let mut moved = RegSet::default();
        for i in 0..n {
            let src = a + i;
            let dst = i as i32 - 1;
            self.drop_slot(dst);
            let s = self.slots();
            let var = if L::FRAME_HOOKS { None } else { self.var(src) };
            match var {
                Some(var) => {
                    let v = self.fb.use_var(var);
                    if matches!(self.kind(src), Kind::Num | Kind::Int) {
                        let (mk, tag) = match self.kind(src) {
                            Kind::Num => (MemKind::F64, self.spec.num_tag),
                            _ => (MemKind::I64, self.int_tag()),
                        };
                        self.fb.store(mk, s, v, dst * VS + PAYLOAD);
                        let t = self.i32c(tag as i64);
                        self.fb.store(MemKind::I32U8, s, t, dst * VS);
                    } else {
                        self.fb.store(MemKind::I32U8, s, v, dst * VS + Self::BOOL);
                        let t = self.i32c(<L::Value as VmValue>::BOOL_TAG as i64);
                        self.fb.store(MemKind::I32U8, s, t, dst * VS);
                    }
                }
                None => {
                    let w0 = self.fb.load(MemKind::I64, s, Self::roff(src));
                    let w1 = self.fb.load(MemKind::I64, s, Self::roff(src) + 8);
                    self.fb.store(MemKind::I64, s, w0, dst * VS);
                    self.fb.store(MemKind::I64, s, w1, dst * VS + 8);
                    self.store_tag(src, nil);
                    moved.insert(src);
                }
            }
        }
        if n == 0 {
            self.drop_slot(-1);
            let s = self.slots();
            let t = self.i32c(nil as i64);
            self.fb.store(MemKind::I32U8, s, t, -VS);
        }
        let clear: Vec<usize> =
            (n.saturating_sub(1)..self.p.max_stack as usize).filter(|&r| !moved.contains(r)).collect();
        let held: Vec<usize> = clear.iter().copied().filter(|&r| self.an.dirty[self.cur].contains(r)).collect();
        self.drop_regs(&held, false);
        for &r in &clear {
            self.store_tag(r, nil);
        }
        let flen = self.fb.load(PTR_MEM, th, t_flen);
        let one = self.ptrc(1);
        let below = self.fb.binary(BinaryOp::Isub, flen, one);
        self.fb.store(PTR_MEM, th, below, t_flen);
        let count = self.ptrc(n as i64);
        let top = self.fb.binary(BinaryOp::Iadd, func, count);
        self.fb.store(PTR_MEM, th, top, t_top);
        let w = self.i64c(exit(pc, EXIT_DONE) as i64);
        self.ret_word(w);
    }
}
