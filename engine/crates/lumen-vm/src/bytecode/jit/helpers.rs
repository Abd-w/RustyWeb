//! The helpers native code calls: `extern "C"` functions monomorphized per language, each taking
//! the frame first. They run the interpreter's semantics for one op through the language's
//! hooks (the same fast-then-slow sequence as the dispatch loop), write results to the frame's
//! slots, refresh `frame.slots` (a hook may grow the stack) and return a status.

use std::rc::Rc;

use super::{Frame, STATUS_DEOPT, STATUS_SUSPEND};
use crate::bytecode::insn::{a_of, b_of, c_of, Insn};
use crate::bytecode::step;
use crate::bytecode::lang::{Callee, ExtCtx, ExtFlow, IterStep, NativeRet, VmError};
use crate::bytecode::op::{ArithOp, Aux, CmpOp, Op};
use crate::bytecode::run::{finish_native, math, native, pop_return, suspend_values};
use crate::bytecode::thread::{call_at, Thread};
use crate::bytecode::{Closure, Lang, Proto};
use crate::exec::{STATUS_OK, STATUS_THROW};
use crate::value::VALUE_LAYOUT;

/// Native-stack headroom below which calls from native code deopt (the interpreter then makes
/// them in its own loop, without recursing).
const CALL_HEADROOM: usize = 256 << 10;

/// The language and thread of a frame.
///
/// # Safety
/// `f` is a live frame of [`super::run`].
#[inline(always)]
unsafe fn parts<'a, L: Lang>(f: *mut Frame<L>) -> (&'a mut L, &'a mut Thread<L>) {
    let c = &*(*f).interp;
    (&mut *c.lang, &mut *c.th)
}

#[inline(always)]
unsafe fn proto<'a, L: Lang>(f: *mut Frame<L>) -> &'a Proto<L> {
    &*(*f).chunk
}

/// The running frame's register 0 and extent.
#[inline(always)]
fn window<L: Lang>(th: &Thread<L>) -> (usize, usize) {
    // SAFETY: helpers run with the native frame innermost.
    let fr = unsafe { th.frames.last().unwrap_unchecked() };
    (fr.base as usize, fr.extent as usize)
}

#[inline(always)]
unsafe fn refresh<L: Lang>(f: *mut Frame<L>, th: &mut Thread<L>) {
    let (base, _) = window(th);
    (*f).slots = th.stack.as_mut_ptr().add(base);
}

#[cold]
unsafe fn fail<L: Lang>(f: *mut Frame<L>, th: &mut Thread<L>, e: L::Value) -> u32 {
    refresh(f, th);
    (*f).exception = e;
    (*f).tail.raised = 1;
    STATUS_THROW
}

fn calls_may_nest<L: Lang>(th: &Thread<L>) -> bool {
    // Wasm has no native stack headroom probe. Beyond a bounded number
    // of nested calls the interpreter can continue without host recursion.
    !th.yieldable
        && (!cfg!(target_arch = "wasm32") || th.nest < 16)
        && lumen_common::stack::headroom().is_some_and(|r| r > CALL_HEADROOM)
}

fn arith_of(op: Op) -> ArithOp {
    ArithOp::of(op).expect("arithmetic op")
}

const ARITH: [ArithOp; 7] = [
    ArithOp::Add,
    ArithOp::Sub,
    ArithOp::Mul,
    ArithOp::Div,
    ArithOp::IDiv,
    ArithOp::Mod,
    ArithOp::Pow,
];

/// The index `h_num` takes for `op`.
pub(super) fn arith_index(op: ArithOp) -> u32 {
    ARITH.iter().position(|&o| o == op).expect("arithmetic op") as u32
}

/// `Lang::arith_num` on `frame.tail.scratch[0..2]`, the result in `scratch[0]`: 1, or 0 when
/// the language defers to its slow path.
pub(super) unsafe extern "C-unwind" fn h_num<L: Lang>(f: *mut Frame<L>, op: u32) -> u32 {
    let s = &mut (*f).tail.scratch;
    match L::arith_num(ARITH[op as usize], s[0], s[1]) {
        Some(z) => {
            s[0] = z;
            1
        }
        None => 0,
    }
}

/// Reset `v` to the empty value; a trivial value only gets the nil tag (no drop glue call).
#[inline(always)]
fn clear_slot<L: Lang>(v: &mut L::Value) {
    if let Some(s) = L::JIT {
        // SAFETY: the tag byte lies inside the value.
        let tag = unsafe { (v as *mut L::Value as *mut u8).add(VALUE_LAYOUT.tag_offset) };
        // SAFETY: as above.
        if s.trivial >> (unsafe { *tag } & 63) & 1 != 0 {
            unsafe { *tag = s.nil_tag };
            return;
        }
    }
    *v = Default::default();
}

/// Overwrite slot `r` of the frame (signed: -1 is the callee slot) with the empty value,
/// dropping what it held.
pub(super) unsafe extern "C-unwind" fn h_drop<L: Lang>(f: *mut Frame<L>, r: u32) {
    *(*f).slots.offset(r as i32 as isize) = Default::default();
}

/// [`h_drop`] for the slots `base + i` of each bit `i` set in `mask`. As native code releases
/// inline: a trivial value only gets the nil tag, and a counted handle that is neither the last
/// reference nor sticky a decrement; only the rest run the value's drop.
pub(super) unsafe extern "C-unwind" fn h_drop_mask<L: Lang>(f: *mut Frame<L>, base: u32, mask: u64) {
    let (trivial, rc, nil) = match L::JIT {
        Some(s) => (s.trivial, s.rc, s.nil_tag),
        None => (0, None, 0),
    };
    let slots = (*f).slots.add(base as usize);
    let mut m = mask;
    while m != 0 {
        let i = m.trailing_zeros();
        m &= m - 1;
        let v = slots.add(i as usize);
        let tag = (v as *mut u8).add(VALUE_LAYOUT.tag_offset);
        let t = *tag & 63;
        if trivial >> t & 1 != 0 {
            *tag = nil;
            continue;
        }
        if let Some(rc) = rc {
            if rc.tags >> t & 1 != 0 && release_shared(v as *const u8, rc) {
                *tag = nil;
                continue;
            }
        }
        *v = Default::default();
    }
}

/// Drop one reference of the counted handle in value `v` when that leaves it alive and not
/// sticky (the inline release of `Tr::drop_slot`); false, changing nothing, otherwise.
#[inline(always)]
unsafe fn release_shared(v: *const u8, rc: super::RcSpec) -> bool {
    let at = (*(v.add(VALUE_LAYOUT.payload_offset) as *const *mut u8)).offset(rc.offset as isize);
    if rc.wide {
        let n = *(at as *const u64);
        if n <= 1 || (rc.sticky && n == u64::MAX) {
            return false;
        }
        *(at as *mut u64) = n - 1;
    } else {
        let n = *(at as *const u32);
        if n <= 1 || (rc.sticky && n == u32::MAX) {
            return false;
        }
        *(at as *mut u32) = n - 1;
    }
    true
}

/// Finish the return of the innermost frame, which exited with `word` (`EXIT_RETURN`) after a
/// direct call from native code: its results placed as the caller wants them, the frame popped.
pub(super) unsafe extern "C-unwind" fn h_finish<L: Lang>(f: *mut Frame<L>, word: u64) {
    let (lang, th) = parts(f);
    let fr = *th.frames.last().unwrap_unchecked();
    let p = fr.proto();
    let w = p.code[crate::exec::tier::exit_pc(word)];
    let src = fr.base as usize + a_of(w);
    let b = b_of(w);
    let n = if b != 0 { b - 1 } else { th.top.saturating_sub(src) };
    let (fr, count) = pop_return(lang, th, src, n);
    if fr.want < 0 {
        th.top = fr.func as usize + count;
    }
}

/// `Lang::frame_leave` of the innermost frame returning `n` values from its register `src`
/// (written to their slots), before native code pops it (a fast return).
pub(super) unsafe extern "C-unwind" fn h_leave<L: Lang>(f: *mut Frame<L>, src: u32, n: u32) {
    let (lang, th) = parts(f);
    let (base, _) = window(th);
    lang.frame_leave(th, Some((base + src as usize, n as usize)));
    refresh(f, th);
}

pub(super) type HLeave<L> = unsafe extern "C-unwind" fn(*mut Frame<L>, u32, u32);

/// A direct call from native code pushed the callee's frame (innermost) with `nargs`
/// arguments: fill its missing parameters and run `Lang::frame_enter`, pointing the callee's
/// native frame `jf` at its registers. On an error the callee's frame is popped and the error
/// is the caller's (`STATUS_THROW`).
pub(super) unsafe extern "C-unwind" fn h_enter<L: Lang>(f: *mut Frame<L>, jf: *mut Frame<L>, nargs: u32) -> u32 {
    let (lang, th) = parts(f);
    let fr = th.frames.last().unwrap_unchecked();
    let (base, func, nargs) = (fr.base as usize, fr.func as usize, nargs as usize);
    let np = fr.proto().nparams as usize;
    if nargs < np {
        for v in th.window_mut(base + nargs, base + np) {
            clear_slot::<L>(v);
        }
    }
    match crate::bytecode::run::frame_enter(lang, th, func, base, nargs) {
        Ok(()) => {
            (*jf).slots = th.stack.as_mut_ptr().add(base);
            STATUS_OK
        }
        Err(e) => fail(f, th, e),
    }
}

/// `Lang::fill_defaults` for a direct call from native code: the function value at `func`,
/// `nargs` arguments after it, `np` parameters. 0 when the defaults filled the rest, 1 when
/// the call takes `h_call` (nothing written).
pub(super) unsafe extern "C-unwind" fn h_defaults<L: Lang>(func: *mut L::Value, nargs: u32, np: u32) -> u32 {
    let params = std::slice::from_raw_parts_mut(func.add(1 + nargs as usize), (np - nargs) as usize);
    !L::fill_defaults(&*func, params) as u32
}

pub(super) type HDefaults<L> = unsafe extern "C-unwind" fn(*mut <L as Lang>::Value, u32, u32) -> u32;

/// Bind a way of the call site cache `site` to the callee in register `reg` (the `Call` at
/// `pc`): the closure native code calls directly for it, or null when the call takes the
/// generic path. The bound way's address is left in the frame's scratch word, 0 when the site
/// has stopped rebinding (the call only resolves).
pub(super) unsafe extern "C-unwind" fn h_bind<L: Lang>(f: *mut Frame<L>, site: *mut super::CallCell<L>, reg: u32, pc: u32) -> *const u8 {
    let (lang, _) = parts(f);
    let v = &*(*f).slots.add(reg as usize);
    let cl = match lang.callee_in(v) {
        Callee::Closure(c) => c as *const Closure<L>,
        _ => return std::ptr::null(),
    };
    let scratch = &mut (*f).tail.scratch as *mut [f64; 2] as *mut usize;
    let ways = std::slice::from_raw_parts_mut(site, super::CALL_WAYS);
    let e = lang.jit_call_epoch();
    let epoch = if e.is_null() { 0 } else { *e };
    let binds = ways[0].rebinds;
    let first = ways[1].rebinds as usize;
    // SAFETY: a bound way pins its callee, which holds the closure.
    let twin = (0..super::CALL_WAYS).map(|k| (first + k) % super::CALL_WAYS).find(|&k| {
        ways[k].key != 0 && ways[k].epoch == epoch && Rc::ptr_eq(&(*ways[k].closure).proto, &(*cl).proto)
    });
    // Pointer-wide: on 32-bit hosts the payload's upper half is padding.
    let word = *((v as *const L::Value as *const u8).add(crate::value::VALUE_LAYOUT.payload_offset) as *const usize) as u64;
    // This callee, bound under an older epoch: it takes its way back, which is no new callee.
    let own = ways.iter().position(|w| w.key == word && w.epoch != epoch);
    let way = match twin {
        _ if own.is_some() => {
            let k = own.unwrap_unchecked();
            ways[k].words = lang.jit_bind(v, proto(f), pc as usize);
            k
        }
        Some(k) if binds as usize >= super::CALL_WAYS => {
            ways[1].rebinds = (k as u32 + 1) % super::CALL_WAYS as u32;
            lang.jit_rebind(v, &mut ways[k].words, proto(f), pc as usize);
            k
        }
        _ if binds >= super::CALL_REBINDS => {
            *scratch = 0;
            return cl as *const u8;
        }
        _ => {
            ways[0].rebinds = binds + 1;
            let k = binds as usize % super::CALL_WAYS;
            ways[k].words = lang.jit_bind(v, proto(f), pc as usize);
            k
        }
    };
    let c = &mut ways[way];
    *scratch = c as *mut super::CallCell<L> as usize;
    c.key = 0;
    c.pin = v.clone();
    c.closure = cl;
    c.epoch = epoch;
    c.key = word;
    cl as *const u8
}

/// A loop header's poll (the thread's attention word nonzero, or the safepoint budget spent),
/// the frame's pc at the header. A debugger's pause or step-into exits to the interpreter at the
/// header (status 2: `EXIT_RESUME`), its next backedge moving the frames onto their twins;
/// otherwise `Lang::safepoint` runs when the language polls or `attn::POLL` is raised.
pub(super) unsafe extern "C-unwind" fn h_poll<L: Lang>(f: *mut Frame<L>, pc: u32) -> u32 {
    let (lang, th) = parts(f);
    step::slow_entry(th, pc as usize);
    if super::super::debug::wanted(lang, th) {
        th.attention |= super::super::debug::attn::DEBUG;
        return 2;
    }
    if !L::SAFEPOINTS && th.attention & super::super::debug::attn::POLL == 0 {
        return STATUS_OK;
    }
    th.attention &= !super::super::debug::attn::POLL;
    match lang.safepoint(th) {
        Ok(()) => {
            refresh(f, th);
            STATUS_OK
        }
        Err(e) => fail(f, th, e),
    }
}

/// `R(dst) = R(src)` for values native code does not copy inline.
pub(super) unsafe extern "C-unwind" fn h_move<L: Lang>(f: *mut Frame<L>, dst: u32, src: u32) -> u32 {
    let s = (*f).slots;
    *s.add(dst as usize) = (*s.add(src as usize)).clone();
    STATUS_OK
}

/// Run the op at `pc` with the interpreter's semantics (ops native code leaves to the language:
/// tables, globals, cells, closures, generic arithmetic and comparisons, handlers, boxed moves).
pub(super) unsafe extern "C-unwind" fn h_op<L: Lang>(f: *mut Frame<L>, pc: u32) -> u32 {
    let i = super::insn_at(proto(f), pc as usize);
    run_op(f, pc as usize, i.op().expect("core op").untyped(), i)
}

/// [`h_op`] for one op, `OP` (the hot ones get their own small helper).
pub(super) unsafe extern "C-unwind" fn h_one<L: Lang, const OP: u8>(f: *mut Frame<L>, pc: u32) -> u32 {
    let op = Op::from_u8(OP).expect("core op");
    let i = insn_of(proto(f), pc as usize, op);
    run_op(f, pc as usize, op, i)
}

#[inline(always)]
unsafe fn insn_of<L: Lang>(p: &Proto<L>, pc: usize, op: Op) -> Insn {
    let len = match op.info().aux {
        Aux::None => 1,
        Aux::One => 2,
        Aux::KeyIc => 2 + (c_of(p.code[pc]) != 0) as usize,
    };
    let code = p.code.as_ptr().add(pc);
    Insn {
        word: *code,
        aux: if len > 1 { *code.add(1) } else { 0 },
        aux2: if len > 2 { *code.add(2) } else { 0 },
        len: len as u8,
    }
}

/// The fast hook of op `OP` at `pc` alone ([`Lang::JIT_FAST_HOOKS`]): 0 when it did the op,
/// 1 when the op needs its helper (nothing changed). Only the op's operands are in their slots.
pub(super) unsafe extern "C-unwind" fn h_fast<L: Lang, const OP: u8>(f: *mut Frame<L>, pc: u32) -> u32 {
    let (lang, th) = parts(f);
    let p = proto(f);
    let op = Op::from_u8(OP).expect("core op");
    let i = insn_of(p, pc as usize, op);
    let regs = step::regs_of(th);
    let (a, b, c) = (i.a(), i.b(), i.c());
    let r = |x: usize| &*regs.add(x);
    let v = match op {
        Op::GetField => lang.get_field_fast(r(b), &p.consts[i.k()], p.ic(i.ic())),
        Op::GetIndex => lang.get_index_fast(r(b), r(c)),
        Op::GetGlobal => {
            let cl: &Closure<L> = &*th.frames.last().unwrap_unchecked().closure;
            lang.get_global_fast_in(cl, &p.consts[i.k()], p.ic(i.ic()))
        }
        Op::SetField => return !lang.set_field_fast(r(b), &p.consts[i.k()], r(a), p.ic(i.ic())) as u32,
        Op::SetIndex => return !lang.set_index_fast(r(b), r(c), r(a)) as u32,
        Op::Method => {
            let Some((m, recv)) = lang.method_pair_fast(r(b), &p.consts[i.k()], p.ic(i.ic())) else { return 1 };
            step::put::<L>(regs.add(a + 1), recv);
            step::put::<L>(regs.add(a), m);
            return 0;
        }
        _ => None,
    };
    match v {
        Some(v) => {
            step::put::<L>(regs.add(a), v);
            0
        }
        None => 1,
    }
}

#[inline(always)]
unsafe fn run_op<L: Lang>(f: *mut Frame<L>, pc: usize, op: Op, i: Insn) -> u32 {
    let (lang, th) = parts(f);
    let p = proto(f);
    let next = pc + i.len as usize;
    let at = || next;
    // SAFETY: helpers run with the native frame innermost; its closure lives while it does.
    let cl: &Closure<L> = &*th.frames.last().unwrap_unchecked().closure;
    let mut regs = step::regs_of(th);
    let (a, b, c) = (i.a(), i.b(), i.c());
    macro_rules! tri {
        ($e:expr) => {
            match $e {
                Ok(v) => v,
                Err(e) => return fail(f, th, e),
            }
        };
    }
    macro_rules! set {
        ($r:expr, $v:expr) => {{
            let v = $v;
            *regs.add($r) = v;
        }};
    }
    match op {
        Op::Move => set!(a, (*regs.add(b)).clone()),
        Op::LoadK => set!(a, p.consts[i.du()].clone()),
        Op::LoadKX => set!(a, p.consts[i.aux as usize].clone()),
        Op::GetUpval => set!(a, cl.upvals[b].clone()),
        Op::GetUpvalCell => set!(a, L::cell_get(&cl.upvals[b])),
        Op::SetUpvalCell => L::cell_set(&cl.upvals[b], (*regs.add(a)).clone()),
        Op::NewCell => {
            let v = (*regs.add(b)).clone();
            set!(a, lang.new_cell(v));
        }
        Op::GetCell => set!(a, L::cell_get(&*regs.add(b))),
        Op::SetCell => L::cell_set(&*regs.add(a), (*regs.add(b)).clone()),
        Op::NewClosure => {
            let v = step::new_closure(lang, regs, cl, &p.protos[i.du()], p.code.as_ptr().add(pc + 1));
            set!(a, v);
            lang.gc_step();
        }
        Op::GetGlobal => {
            tri!(step::get_global(lang, th, &mut regs, a, cl, &p.consts[i.k()], p.ic(i.ic()), at));
        }
        Op::SetGlobal => tri!(step::set_global(lang, th, &mut regs, cl, &p.consts[i.k()], p.ic(i.ic()), a, at)),
        Op::GetIndex => {
            tri!(step::get_index(lang, th, &mut regs, a, b, c, at));
        }
        Op::SetIndex => tri!(step::set_index(lang, th, &mut regs, a, b, c, at)),
        Op::GetField => {
            tri!(step::get_field(lang, th, &mut regs, a, b, &p.consts[i.k()], p.ic(i.ic()), at));
        }
        Op::Method => {
            tri!(step::method(lang, th, &mut regs, a, b, &p.consts[i.k()], p.ic(i.ic()), at));
        }
        Op::SetField => tri!(step::set_field(lang, th, &mut regs, a, b, &p.consts[i.k()], p.ic(i.ic()), at)),
        Op::Add | Op::Sub | Op::Mul | Op::Div | Op::IDiv | Op::Mod | Op::Pow | Op::AddK | Op::SubK
        | Op::MulK | Op::DivK | Op::IDivK | Op::ModK | Op::PowK => {
            let x = regs.add(b);
            let y = if super::analyze::is_k(op) { p.consts.as_ptr().add(c) } else { regs.add(c) };
            tri!(step::arith(lang, th, &mut regs, a, arith_of(op), x, y, at));
        }
        Op::Neg => {
            tri!(step::neg(lang, th, &mut regs, a, b, at));
        }
        Op::Not => {
            let t = tri!(step::truthy(lang, th, &mut regs, b, at));
            set!(a, L::from_bool(!t));
        }
        Op::Len => {
            tri!(step::len(lang, th, &mut regs, a, b, at));
        }
        Op::Concat => {
            tri!(step::concat(lang, th, &mut regs, a, b, c, at));
            lang.gc_step();
        }
        Op::Eq | Op::Ne | Op::Lt | Op::Le | Op::Gt | Op::Ge => {
            let cop = CmpOp::of(op).expect("comparison");
            tri!(step::compare(lang, th, &mut regs, a, cop, b, c, at));
        }
        Op::ForGenPrep => tri!(step::for_gen_prep(lang, th, &mut regs, a, next)),
        Op::PushHandler => {
            let (base, _) = window(th);
            step::push_handler(th, i.target(pc).expect("handler target"), base + a);
        }
        Op::PopHandler => step::pop_handler(th),
        _ => {
            let e = lang.vm_error(VmError::BadOp(op as u8));
            return fail(f, th, e);
        }
    }
    refresh(f, th);
    STATUS_OK
}

/// A compare-and-jump's condition without the inline number path: 0 / 1, or 2 when it threw.
pub(super) unsafe extern "C-unwind" fn h_cmp<L: Lang>(f: *mut Frame<L>, pc: u32) -> u32 {
    let (lang, th) = parts(f);
    let p = proto(f);
    let i = super::insn_at(p, pc as usize);
    let cop = CmpOp::of(i.op().expect("core op")).expect("comparison");
    let mut regs = step::regs_of(th);
    let next = pc as usize + i.len as usize;
    match step::compare_truth(lang, th, &mut regs, cop, i.a(), (i.aux & 0xff) as usize, || next) {
        Ok(t) => {
            refresh(f, th);
            t as u32
        }
        Err(e) => {
            fail(f, th, e);
            2
        }
    }
}

/// Truthiness of register `r` for the op at `pc`: 0 / 1, or 2 when it threw.
pub(super) unsafe extern "C-unwind" fn h_truthy<L: Lang>(f: *mut Frame<L>, pc: u32, r: u32) -> u32 {
    let (lang, th) = parts(f);
    let next = pc as usize + super::insn_at(proto(f), pc as usize).len as usize;
    let mut regs = step::regs_of(th);
    match step::truthy(lang, th, &mut regs, r as usize, || next) {
        Ok(t) => {
            refresh(f, th);
            t as u32
        }
        Err(e) => {
            fail(f, th, e);
            2
        }
    }
}

/// The `Call` at `pc`: the callee runs to completion (a bytecode callee in a nested dispatch
/// loop, its native code if it has some), results placed as the interpreter places them. On a
/// coroutine thread only natives run here, and only from the coroutine's own loop: a native
/// that yields suspends the thread ([`STATUS_SUSPEND`], the first value in `frame.exception`).
pub(super) unsafe extern "C-unwind" fn h_call<L: Lang>(f: *mut Frame<L>, pc: u32) -> u32 {
    let (lang, th) = parts(f);
    let p = proto(f);
    let w = p.code[pc as usize];
    let (base, _) = window(th);
    let (a, b, c) = (a_of(w), b_of(w), crate::bytecode::insn::c_of(w));
    let func = base + a;
    let nargs = if b != 0 { b - 1 } else { th.top.saturating_sub(func + 1) };
    let want = c as i32 - 1;
    if L::INLINE_CALLS {
        p.note_call(pc as usize, (nargs != 0).then(|| &th.stack[func + 1]));
    }
    if L::MATH
        && !matches!(L::callee(&th.stack[func]), Callee::Closure(_))
        && math(lang, th, p, pc as usize, func, nargs, want)
    {
        return STATUS_OK;
    }
    if !calls_may_nest(th) {
        let native_here = th.yieldable
            && th.nest == 1
            && matches!(L::callee(&th.stack[func]), Callee::Native)
            && lumen_common::stack::headroom().is_some_and(|r| r > CALL_HEADROOM);
        if !native_here {
            return STATUS_DEOPT;
        }
        th.frames.last_mut().unwrap_unchecked().pc = pc + 1;
        let mark = super::hint::mark(th);
        let r = native(lang, th, func, nargs);
        super::hint::unmark(th, mark);
        return match r {
            Ok(NativeRet::Return(n)) => {
                finish_native(th, func, n, want);
                refresh(f, th);
                STATUS_OK
            }
            Ok(NativeRet::Yield(n)) => {
                let top = th.top;
                let n = n.min(top - func);
                let v = suspend_values(th, top - n, n, func, want);
                th.clear(func, top);
                refresh(f, th);
                (*f).exception = v;
                STATUS_SUSPEND
            }
            Err(e) => fail(f, th, e),
        };
    }
    th.frames.last_mut().unwrap_unchecked().pc = pc + 1;
    let mark = super::hint::mark(th);
    let r = call_at(lang, th, func, nargs, want);
    super::hint::unmark(th, mark);
    match r {
        Ok(()) => {
            refresh(f, th);
            STATUS_OK
        }
        Err((e, raised)) => {
            let s = fail(f, th, e);
            (*f).tail.raised = raised as u64;
            s
        }
    }
}

/// The `ForGenCall` at `pc`: the language's iteration step, or a call of the generator.
pub(super) unsafe extern "C-unwind" fn h_forgen<L: Lang>(f: *mut Frame<L>, pc: u32) -> u32 {
    let (lang, th) = parts(f);
    let p = proto(f);
    let i = super::insn_at(p, pc as usize);
    let (base, _) = window(th);
    let (a, nv) = (i.a(), i.c());
    let mut regs = step::regs_of(th);
    match step::for_gen_next(lang, th, &mut regs, a, nv, pc as usize + 1) {
        Err(e) => return fail(f, th, e),
        Ok(IterStep::Call) => {
            if !calls_may_nest(th) {
                refresh(f, th);
                return STATUS_DEOPT;
            }
            if let Err((e, raised)) = call_at(lang, th, base + a + 3, 2, nv as i32) {
                let s = fail(f, th, e);
                (*f).tail.raised = raised as u64;
                return s;
            }
        }
        Ok(_) => {}
    }
    refresh(f, th);
    STATUS_OK
}

/// Run a straight-line group of verified extension operations. Return the
/// end pc or the exact pc which threw. A slow operation can grow the stack,
/// so every subsequent operation uses the refreshed frame slots.
pub(super) unsafe extern "C-unwind" fn h_ext_run<L: Lang>(f: *mut Frame<L>, start: u32, end: u32) -> u32 {
    let p = proto(f);
    let mut pc = start as usize;
    while pc < end as usize {
        let word = p.code[pc];
        let op = word as u8;
        // A newly installed breakpoint keeps the original opcode and length
        // in debug metadata. Native frames finish the block on original code.
        let i = if op == crate::bytecode::debug::BREAK {
            super::insn_at(p, pc)
        } else {
            let len = L::ext_len(op, word).max(1);
            Insn {
                word,
                aux: if len > 1 { p.code[pc + 1] } else { 0 },
                aux2: if len > 2 { p.code[pc + 2] } else { 0 },
                len: len as u8,
            }
        };
        let lang = (*(*f).interp).lang;
        if !(L::EXT_FAST && ((*lang).ext_fast_for(&i, (*f).slots, p.consts.as_ptr())
            || (*lang).ext_fast_state((*(*f).interp).th as usize, &i, (*f).slots)))
            && run_ext(f, p, pc, i) == STATUS_THROW
        {
            return pc as u32;
        }
        pc += i.len as usize;
    }
    end
}

/// An [`ExtJit::State`](super::ExtJit::State) op of these words: 0 when `Lang::ext_fast_state` did it.
pub(super) unsafe extern "C-unwind" fn h_state<L: Lang>(lang: *mut L, th: *mut Thread<L>, word: u32, aux: u32, regs: *mut L::Value) -> u32 {
    let i = Insn { word, aux, aux2: 0, len: 2 };
    !(*lang).ext_fast_state(th as usize, &i, regs) as u32
}

pub(super) type HState<L> = unsafe extern "C-unwind" fn(*mut L, *mut Thread<L>, u32, u32, *mut <L as Lang>::Value) -> u32;

/// An extension op lowered to a call (`ExtJit::Call`): 0 next, 3 its branch, or a throw.
pub(super) unsafe extern "C-unwind" fn h_ext<L: Lang>(f: *mut Frame<L>, pc: u32) -> u32 {
    let p = proto(f);
    let pc = pc as usize;
    let insn = super::insn_at(p, pc);
    let ctx = &*(*f).interp;
    if L::EXT_FAST && (*ctx.lang).ext_fast_state(ctx.th as usize, &insn, (*f).slots) {
        return STATUS_OK;
    }
    run_ext(f, p, pc, insn)
}

unsafe fn run_ext<L: Lang>(f: *mut Frame<L>, p: &Proto<L>, pc: usize, insn: Insn) -> u32 {
    let (lang, th) = parts(f);
    let (base, _) = window(th);
    let fr = th.frames.last_mut().unwrap_unchecked();
    fr.pc = (pc + insn.len as usize) as u32;
    let cl: &Closure<L> = &*fr.closure;
    step::frame_entry(th);
    let cx = ExtCtx {
        proto: p,
        closure: cl,
        base,
        pc,
        insn,
    };
    let mark = super::hint::mark(th);
    let flow = lang.ext(th, cx);
    super::hint::unmark(th, mark);
    let branch = || match L::jit_ext(&insn) {
        super::ExtJit::Call { branch, .. } => branch,
        super::ExtJit::LeafBranch { branch, .. } => Some(branch),
        _ => None,
    };
    let r = match flow {
        Ok(ExtFlow::Next) => 0,
        Ok(ExtFlow::Jump(t)) if Some(t) == branch() => 3,
        Ok(ExtFlow::Call { func, nargs, dst }) => match call_at(lang, th, func, nargs, 1) {
            Ok(()) => {
                let v = std::mem::take(&mut th.stack[func]);
                th.stack[base + dst as usize] = v;
                0
            }
            Err((e, _)) => return fail(f, th, e),
        },
        Ok(_) => {
            let e = lang.vm_error(VmError::BadOp(insn.opcode()));
            return fail(f, th, e);
        }
        Err(e) => return fail(f, th, e),
    };
    refresh(f, th);
    r
}

/// `helper(frame, x) -> status`.
pub(super) type H1<L> = unsafe extern "C-unwind" fn(*mut Frame<L>, u32) -> u32;
/// `helper(frame, x, y) -> status`.
pub(super) type H2<L> = unsafe extern "C-unwind" fn(*mut Frame<L>, u32, u32) -> u32;
/// `h_drop`.
pub(super) type HDrop<L> = unsafe extern "C-unwind" fn(*mut Frame<L>, u32);
/// `h_drop_mask`.
pub(super) type HDropMask<L> = unsafe extern "C-unwind" fn(*mut Frame<L>, u32, u64);
/// `h_finish`.
pub(super) type HFinish<L> = unsafe extern "C-unwind" fn(*mut Frame<L>, u64);

/// Drop the value whose two words native code moved out of memory it overwrote.
pub(super) unsafe extern "C-unwind" fn h_drop_words<L: Lang>(w0: u64, w1: u64) {
    drop(std::mem::transmute_copy::<[u64; 2], L::Value>(&[w0, w1]));
}

/// `h_drop_words`.
pub(super) type HDropWords = unsafe extern "C-unwind" fn(u64, u64);

/// `h_enter`.
pub(super) type HBind<L> = unsafe extern "C-unwind" fn(*mut Frame<L>, *mut super::CallCell<L>, u32, u32) -> *const u8;
pub(super) type HEnter<L> = unsafe extern "C-unwind" fn(*mut Frame<L>, *mut Frame<L>, u32) -> u32;

