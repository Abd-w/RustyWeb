//! The dispatch loop, monomorphized per language.
//!
//! The working state of the innermost frame (pc, register pointer, code and constant pointers)
//! lives in locals, written back to the frame only when control leaves it (calls, throws,
//! suspensions). Bytecode-to-bytecode calls and returns switch frames inside the loop: no native
//! recursion. Fast paths (number arithmetic and compares, the language's fast hooks) are
//! inline; every slow path goes through a `#[cold]` wrapper, after which the register pointer is
//! reloaded (a slow path may run code that grows the stack).

use std::ptr;

use super::insn::{a_of, b_of, c_of, d_of, e_of, op_of, Insn};
use super::jit::{self, JitMode, Outcome};
use super::lang::{CallOther, Callee, ExtCtx, ExtFlow, IterStep, NativeCall, NativeRet, Site, VmError};
use super::op::{ArithOp, CmpOp, Op, RegType, CMP_NEGATE, EXT_BASE};
use super::debug::{attn, on_break, poll, BreakFlow, BREAK};
use super::chain::{self, Cur, Left};
use super::step::{self, FieldFlow};
use super::thread::{Frame, Thread};
use super::{Closure, Lang, Proto};
use crate::exec::{over_depth, unwind, FrameOps, Handler, Suspend};

/// How a run of the loop ended (errors are the `Err` side).
pub enum Exit<V> {
    /// The base frame returned `n` values: the top `n` slots of the thread.
    Return(usize),
    /// The thread suspended (`Yield`, a yielding native, or an extension op's `Await`).
    Suspend(Suspend<V>),
}

/// Push a frame for closure `c` whose window starts at slot `func` with `nargs` arguments.
/// Returns whether to run the callee's native code (see [`jit`]).
///
/// # Safety
/// `c` is the closure held by the value in slot `func`; the window is inside the stack.
#[inline(always)]
pub(super) unsafe fn enter<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    c: *const Closure<L>,
    func: usize,
    nargs: usize,
    want: i32,
) -> Result<bool, L::Value> {
    let p: &Proto<L> = &(*c).proto;
    let depth = th.frames.len() as u32 + 1;
    if over_depth(depth, th.max_depth, &mut th.limit) {
        return Err(overflow(lang));
    }
    if L::SAFEPOINTS {
        th.entry_budget -= 1;
        if th.entry_budget <= 0 || th.attention & attn::POLL != 0 {
            entry_safepoint(lang, th)?;
        }
    } else if th.attention & attn::POLL != 0 {
        entry_safepoint(lang, th)?;
    }
    let np = p.nparams as usize;
    let nargs = if L::BIND_ARGS && (p.bind || nargs != np) {
        if L::DEFAULTS && !p.bind && !p.vararg && nargs < np && fill_defaults(th, func, nargs, np, p.max_stack as usize) {
            np
        } else {
            bind_args(lang, th, &*c, func, nargs)?
        }
    } else {
        nargs
    };
    let (base, nvar) = if p.vararg {
        vararg_shift(th, func, nargs, np, p.max_stack as usize)
    } else {
        (func + 1, 0)
    };
    let extent = base + p.max_stack as usize;
    th.ensure(extent);
    if !p.vararg && nargs < np {
        // A function's locals can be among its parameters, so this is often more than a few.
        step::clear_frame::<L>(std::slice::from_raw_parts_mut(th.regs_from(base + nargs), np - nargs));
    }
    th.frames.push(Frame {
        closure: c,
        func: func as u32,
        base: base as u32,
        extent: extent as u32,
        pc: 0,
        nvarargs: nvar as u32,
        handlers: th.handlers.len() as u32,
        want,
    });
    if L::FRAME_HOOKS {
        frame_enter(lang, th, func, base, nargs)?;
    }
    if p.tier.entry_due(|| eager(lang)) {
        return Ok(entry_hook(lang, th, p));
    }
    Ok(false)
}

/// [`Lang::frame_enter`] for the frame just pushed; on an error the frame is popped again.
#[inline]
pub(super) fn frame_enter<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    func: usize,
    base: usize,
    nargs: usize,
) -> Result<(), L::Value> {
    let r = lang.frame_enter(th, super::lang::FrameEntry { func, base, nargs });
    if r.is_err() {
        th.frames.pop();
    }
    r
}

/// [`Lang::fill_defaults`] for the call at slot `func` (a prototype of `np` parameters and
/// `max_stack` registers whose frame starts at `func + 1`).
#[inline]
fn fill_defaults<L: Lang>(th: &mut Thread<L>, func: usize, nargs: usize, np: usize, max_stack: usize) -> bool {
    th.ensure(func + 1 + max_stack);
    let (f, rest) = th.stack[func..func + 1 + np].split_at_mut(1);
    L::fill_defaults(&f[0], &mut rest[nargs..])
}

#[cold]
#[inline(never)]
fn bind_args<L: Lang>(lang: &mut L, th: &mut Thread<L>, c: &Closure<L>, func: usize, nargs: usize) -> Result<usize, L::Value> {
    let floor = th.floor;
    th.floor = func + 1;
    th.top = func + 1 + nargs;
    let r = lang.bind_args(th, c, NativeCall { func, nargs });
    th.floor = floor;
    r?;
    Ok(c.proto.nparams as usize)
}

/// Whether prototypes compile at their first entry or backedge.
#[inline(always)]
fn eager<L: Lang>(lang: &L) -> bool {
    L::JIT.is_some() && lang.jit_eager()
}

/// Code words up to which an outermost frame without loop entries stays interpreted (not in
/// `JitMode::Eager`).
pub(super) const SHORT_ENTRY: usize = 32;

#[inline(always)]
fn entry_hook<L: Lang>(lang: &mut L, th: &mut Thread<L>, p: &Proto<L>) -> bool {
    if p.debug.trapped() {
        super::debug::enter_twin(lang, th);
        return false;
    }
    if L::JIT.is_some() && p.tier.fstate.get() == crate::exec::tier::FS_CODE {
        // The outermost frame of a thread (a call from native code) running a short function
        // without loop entries returns before native code would pay for its entry and exit;
        // calls it makes enter native code as usual. Eager (tests) always enters.
        let mode = lang.jit_mode();
        return mode != JitMode::Off
            && (th.frames.len() > 1 || p.tier.has_code.get() || p.code.len() > SHORT_ENTRY || mode == JitMode::Eager);
    }
    if L::JIT.is_none() {
        hot_entry(lang, p);
        false
    } else {
        jit::on_entry(lang, th, p)
    }
}

/// The native entry to take at loop header `pc` (0: none).
#[inline(always)]
fn backedge_hook<L: Lang>(lang: &mut L, th: &mut Thread<L>, p: &Proto<L>, pc: usize) -> u32 {
    if L::JIT.is_none() {
        hot_backedge(lang, p, pc);
        0
    } else {
        jit::on_backedge(lang, th, p, pc)
    }
}

/// A vararg callee's frame starts above all its arguments; the fixed parameters move up and the
/// varargs stay below the new base.
#[cold]
#[inline(never)]
fn vararg_shift<L: Lang>(th: &mut Thread<L>, func: usize, nargs: usize, np: usize, max: usize) -> (usize, usize) {
    let base = func + 1 + nargs;
    th.ensure(base + max.max(np));
    for i in 0..np {
        th.stack[base + i] = if i < nargs {
            std::mem::take(&mut th.stack[func + 1 + i])
        } else {
            Default::default()
        };
    }
    (base, nargs.saturating_sub(np))
}

#[cold]
#[inline(never)]
fn overflow<L: Lang>(lang: &mut L) -> L::Value {
    lang.vm_error(VmError::StackOverflow)
}

#[cold]
#[inline(never)]
fn safepoint<L: Lang>(lang: &mut L, th: &mut Thread<L>, pc: usize) -> Result<(), L::Value> {
    step::slow_entry(th, pc);
    th.attention &= !attn::POLL;
    lang.safepoint(th)
}

/// The safepoint of a call about to enter a frame (the caller's pc saved past the call, its
/// arguments in place): recursion without loops polls here.
#[cold]
#[inline(never)]
fn entry_safepoint<L: Lang>(lang: &mut L, th: &mut Thread<L>) -> Result<(), L::Value> {
    th.entry_budget = crate::exec::tier::ENTRY_BUDGET;
    th.attention &= !attn::POLL;
    lang.safepoint(th)
}

#[cold]
#[inline(never)]
fn hot_entry<L: Lang>(lang: &mut L, p: &Proto<L>) {
    lang.hot_entry(p);
}

#[cold]
#[inline(never)]
fn hot_backedge<L: Lang>(lang: &mut L, p: &Proto<L>, pc: usize) {
    lang.hot_backedge(p, pc);
}

/// Move `n` results from slot `src` to `dst` as a caller wanting `want` of them sees them
/// (padding with `Default`), then clear `dst + count..clear_to`. Returns the count placed.
///
/// # Safety
/// `src..src + n`, `dst..dst + count` and `..clear_to` are in the stack; `dst <= src`.
#[inline(always)]
pub(super) unsafe fn ret_move<L: Lang>(
    th: &mut Thread<L>,
    src: usize,
    n: usize,
    dst: usize,
    want: i32,
    clear_to: usize,
) -> usize {
    let s = th.stack.as_mut_ptr();
    let count = if want < 0 { n } else { want as usize };
    if count == 1 && n != 0 {
        // The usual single result needs neither a move loop nor padding.
        if src != dst {
            let v = ptr::replace(s.add(src), Default::default());
            step::put::<L>(s.add(dst), v);
        }
    } else if count != 0 {
        let moved = n.min(count);
        if src != dst {
            for i in 0..moved {
                let v = ptr::replace(s.add(src + i), Default::default());
                step::put::<L>(s.add(dst + i), v);
            }
        }
        for i in moved..count {
            step::put::<L>(s.add(dst + i), Default::default());
        }
    }
    if dst + count < clear_to {
        step::clear_frame::<L>(std::slice::from_raw_parts_mut(s.add(dst + count), clear_to - dst - count));
    }
    count
}

/// [`Frame::want`] of a call made for register `r` of the caller (an operation that turned out to
/// run a function: [`Lang::get_field_call`], [`ExtFlow::Call`]) is `WANT_REG - r`: its first
/// result goes there and none stays at the callee's slot.
pub(super) const WANT_REG: i32 = -2;

/// The return of a call made for a register ([`WANT_REG`]), its frame `f` popped: `n` values from
/// slot `src`, everything from the callee's slot to `hi` cleared.
///
/// # Safety
/// The caller's frame is innermost; `src..src + n` and `..hi` are in the stack.
#[inline(never)]
unsafe fn ret_to_reg<L: Lang>(th: &mut Thread<L>, func: usize, want: i32, src: usize, n: usize, hi: usize) {
    let s = th.stack.as_mut_ptr();
    let v = if n != 0 { ptr::replace(s.add(src), Default::default()) } else { Default::default() };
    let dst = th.frames.last().unwrap_unchecked().base as usize + (WANT_REG - want) as usize;
    step::put::<L>(s.add(dst), v);
    step::clear_frame::<L>(std::slice::from_raw_parts_mut(s.add(func), hi - func));
}

/// Pop the innermost frame returning `n` values from slot `src`: the frame and the count placed
/// for its caller. `top` ends after the results: everything above is cleared, and a stale `top`
/// would make every later return clear up to it again.
///
/// # Safety
/// A frame is on the stack; `src..src + n` are in the stack.
#[inline(always)]
pub(super) unsafe fn pop_return<L: Lang>(lang: &mut L, th: &mut Thread<L>, src: usize, n: usize) -> (Frame<L>, usize) {
    if L::FRAME_HOOKS {
        lang.frame_leave(th, Some((src, n)));
    }
    let f = th.frames.pop().unwrap_unchecked();
    th.handlers.truncate(f.handlers as usize);
    let hi = (f.extent as usize).max(th.top.min(th.stack.len()));
    if f.want <= WANT_REG {
        ret_to_reg(th, f.func as usize, f.want, src, n, hi);
        th.top = f.func as usize;
        return (f, 0);
    }
    let count = ret_move(th, src, n, f.func as usize, f.want, hi);
    th.top = f.func as usize + count;
    (f, count)
}

#[cold]
#[inline(never)]
pub(super) fn native<L: Lang>(lang: &mut L, th: &mut Thread<L>, func: usize, nargs: usize) -> Result<NativeRet, L::Value> {
    th.floor = func + 1;
    th.top = func + 1 + nargs;
    lang.call_native(th, NativeCall { func, nargs })
}

#[cold]
#[inline(never)]
pub(super) fn other<L: Lang>(lang: &mut L, th: &mut Thread<L>, func: usize, nargs: usize) -> Result<CallOther, L::Value> {
    th.floor = func + 1;
    th.top = func + 1 + nargs;
    lang.call_other(th, NativeCall { func, nargs })
}

/// Run the call of the value at `func` with `nargs` arguments, made by the instruction of `p` whose
/// last word is at `last`, when it is a math function on plain numbers ([`Lang::math_call`]).
///
/// # Safety
/// The call window is in the stack of `th`, and nothing lies above it.
#[inline]
pub(super) unsafe fn math<L: Lang>(
    lang: &L,
    th: &mut Thread<L>,
    p: &Proto<L>,
    last: usize,
    func: usize,
    nargs: usize,
    want: i32,
) -> bool {
    if want != 1 {
        return false;
    }
    let w = th.stack.as_mut_ptr().add(func);
    let args = std::slice::from_raw_parts(w.add(1), nargs);
    let Some(m) = lang.math_call(&*w, args) else { return false };
    let Some(v) = args.get(m.at as usize..).and_then(|a| m.f.eval::<L>(a)) else { return false };
    p.jit.note_math::<L>(last, &m, &*w, args);
    step::put::<L>(w, v);
    for i in 1..=nargs {
        step::put::<L>(w.add(i), Default::default());
    }
    true
}

/// A native's results (the top `n` slots) placed at `func` for a caller wanting `want`.
#[inline]
pub(super) unsafe fn finish_native<L: Lang>(th: &mut Thread<L>, func: usize, n: usize, want: i32) {
    let top = th.top;
    let n = n.min(top - func);
    if want <= WANT_REG {
        return ret_to_reg(th, func, want, top - n, n, top);
    }
    let count = ret_move(th, top - n, n, func, want, top);
    if want < 0 {
        th.top = func + count;
    }
}

/// Park the thread at a suspension: the first value is the suspension's, the rest go to `out`.
#[cold]
#[inline(never)]
pub(super) fn suspend_values<L: Lang>(th: &mut Thread<L>, first: usize, n: usize, dst: usize, want: i32) -> L::Value {
    th.out.clear();
    let mut v = L::Value::default();
    for i in 0..n {
        let x = std::mem::take(&mut th.stack[first + i]);
        if i == 0 {
            v = x;
        } else {
            th.out.push(x);
        }
    }
    th.resume = Some((dst, want));
    v
}

/// Report a throw passing instruction `pc` of frame `f` ([`Lang::throw_at`]), in every function
/// whose code runs there.
fn passes<L: Lang>(lang: &mut L, exc: &mut L::Value, f: &Frame<L>, pc: usize, raised: bool) {
    // SAFETY: the closure lives while its frame does.
    let closure = unsafe { &*f.closure };
    let p = &closure.proto;
    let Some(inlined) = &p.inlined else {
        lang.throw_at(exc, Site { proto: p, closure, pc, raised });
        return;
    };
    for (k, (func, pc)) in inlined.at(pc).enumerate() {
        let closure = match func.map(|k| L::callee(&p.consts[k])) {
            Some(Callee::Closure(c)) => c,
            _ => closure,
        };
        lang.throw_at(exc, Site { proto: &closure.proto.base(), closure, pc, raised: raised && k == 0 });
    }
}

/// The frame stack during an unwind; the exception rides along so each caller frame left can
/// be shown it ([`Lang::throw_at`]).
struct Unwinder<'a, L: Lang> {
    lang: &'a mut L,
    th: &'a mut Thread<L>,
    stop: usize,
    exc: Option<L::Value>,
}

impl<L: Lang> FrameOps<()> for Unwinder<'_, L> {
    fn pop_handler(&mut self) -> Option<Handler> {
        let f = self.th.frames.last()?;
        if self.th.handlers.len() > f.handlers as usize {
            self.th.handlers.pop()
        } else if L::FRAME_CATCH {
            let (catch_pc, reg) = L::frame_catch(f.proto())?;
            Some(Handler { catch_pc, stack_depth: f.base as usize + reg as usize })
        } else {
            None
        }
    }

    fn deliver(&mut self, h: Handler, _: ()) {
        let exc = self.exc.take().unwrap_or_default();
        self.th.stack[h.stack_depth] = exc;
        if let Some(f) = self.th.frames.last_mut() {
            f.pc = h.catch_pc as u32;
        }
    }

    fn leave_frame(&mut self) -> bool {
        if self.th.frames.len() <= self.stop + 1 {
            return false;
        }
        if L::UNWIND_HOOK {
            if let Some(exc) = self.exc.as_ref() {
                self.lang.frame_unwind(self.th, exc);
            }
        }
        self.th.pop_frame(self.lang);
        let f = *self.th.frames.last().expect("caller frame");
        if let Some(exc) = self.exc.as_mut() {
            passes(self.lang, exc, &f, (f.pc as usize).saturating_sub(1), false);
        }
        true
    }
}

/// A throw at instruction `pc` of the innermost frame: `Ok` once a handler of this run caught
/// it (the catching frame is innermost, its pc at the handler), `Err` with the stop frame
/// popped when none did. `raised`: the instruction raised it (else it came out of a callee
/// run outside this loop: native code's calls).
#[cold]
#[inline(never)]
fn throw<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    stop: usize,
    mut exc: L::Value,
    pc: usize,
    raised: bool,
) -> Result<(), L::Value> {
    if raised {
        super::debug::on_throw(lang, th, &exc, pc);
    }
    let f = *th.frames.last().expect("frame");
    passes(lang, &mut exc, &f, pc, raised);
    if !lang.catchable(&exc) {
        while th.frames.len() > stop {
            if L::UNWIND_HOOK {
                lang.frame_unwind(th, &exc);
            }
            th.pop_frame(lang);
        }
        return Err(exc);
    }
    let mut u = Unwinder {
        lang: &mut *lang,
        th: &mut *th,
        stop,
        exc: Some(exc),
    };
    match unwind(&mut u, ()) {
        Ok(_) => Ok(()),
        Err(()) => {
            let exc = u.exc.take().unwrap_or_default();
            if L::UNWIND_HOOK {
                lang.frame_unwind(th, &exc);
            }
            th.pop_frame(lang);
            Err(exc)
        }
    }
}

/// Run the innermost frame of `th` until frame `stop` returns or the thread suspends, first
/// throwing `pending` `(exception, pc, raised)` there (see [`throw`]). `jit_entry`:
/// the frame was just entered and its native code is to run (see [`enter`]).
#[inline]
pub(super) fn dispatch<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    stop: usize,
    pending: Option<(L::Value, usize, bool)>,
    jit_entry: bool,
) -> Result<Exit<L::Value>, L::Value> {
    let outer = std::mem::replace(&mut th.loop_stop, stop as u32);
    let cur = th.cur;
    let r = dispatch_loop(lang, th, stop, pending, jit_entry);
    th.loop_stop = outer;
    th.cur = cur;
    r
}

#[inline(never)]
fn dispatch_loop<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    stop: usize,
    mut pending: Option<(L::Value, usize, bool)>,
    jit_entry: bool,
) -> Result<Exit<L::Value>, L::Value> {
    let mut start_native = jit_entry;
    // Only the instruction pointer, registers, constants and closure live in locals (they stay
    // in machine registers); everything else is re-derived from the frame on slower paths.
    let mut cl: *const Closure<L>;
    let mut consts: *const L::Value;
    let mut ip: *const u32;
    let mut regs: *mut L::Value;

    macro_rules! proto {
        () => {
            (std::rc::Rc::as_ptr(&(&*cl).proto))
        };
    }
    macro_rules! ups {
        () => {
            (&*cl).upvals
        };
    }
    macro_rules! code {
        () => {
            (*proto!()).code.as_ptr()
        };
    }
    macro_rules! pc {
        () => {
            ip.offset_from(code!()) as usize
        };
    }
    macro_rules! frame {
        () => {
            th.frames.last().unwrap_unchecked()
        };
    }
    macro_rules! base {
        () => {
            frame!().base as usize
        };
    }
    macro_rules! load {
        () => {{
            let f = frame!();
            cl = f.closure;
            consts = (*proto!()).consts.as_ptr();
            ip = code!().add(f.pc as usize);
            regs = th.stack.as_mut_ptr().add(f.base as usize);
            if L::CHAIN {
                th.cur = Cur::of(cl);
            }
        }};
    }
    macro_rules! reload {
        () => {
            regs = th.stack.as_mut_ptr().add(base!())
        };
    }
    macro_rules! save {
        ($pc:expr) => {
            th.frames.last_mut().unwrap_unchecked().pc = $pc as u32
        };
    }
    macro_rules! r {
        ($i:expr) => {
            (*regs.add($i))
        };
    }
    macro_rules! set {
        ($i:expr, $v:expr) => {
            step::put::<L>(regs.add($i), $v)
        };
    }
    macro_rules! dup {
        ($e:expr) => {
            step::copy_val::<L>($e)
        };
    }
    macro_rules! k {
        ($i:expr) => {
            (*consts.add($i))
        };
    }
    macro_rules! jump {
        ($w:expr) => {
            ip = ip.offset(d_of($w))
        };
    }
    // SAFETY (whole loop): `Builder::finish` verified every register operand against
    // `max_stack`, every constant / upvalue / prototype / IC index, every branch target, and
    // that code cannot run past its end; `enter` sized the stack to the frame's extent, and
    // `regs` is reloaded after anything that may grow the stack. The closure of the innermost
    // frame is alive while its `func` slot holds it, which only the frame's own return, tail
    // call or unwind changes.
    unsafe {
        'outer: loop {
            // Return `$n` values from slot `$src` out of the innermost frame.
            macro_rules! ret {
                ($src:expr, $n:expr) => {{
                    let (_, count) = pop_return(lang, th, $src, $n);
                    if th.frames.len() == stop {
                        return Ok(Exit::Return(count));
                    }
                    load!();
                }};
            }
            // Run the innermost frame's native code from entry `$k` (its pc saved).
            macro_rules! native {
                ($k:expr) => {{
                    match jit::run(lang, th, $k) {
                        Outcome::Resume => load!(),
                        Outcome::Return(src, n) => ret!(src, n),
                        Outcome::Returned(func, count) => {
                            if th.frames.len() == stop {
                                th.top = func + count;
                                return Ok(Exit::Return(count));
                            }
                            load!();
                        }
                        Outcome::Throw(e, at, raised) => {
                            pending = Some((e, at, raised));
                            continue 'outer;
                        }
                        Outcome::Suspend(v) => return Ok(Exit::Suspend(Suspend::Yield(v))),
                    }
                }};
            }
            macro_rules! backedge {
                () => {
                    if (*proto!()).tier.backedge_due(|| eager(lang)) {
                        backedge_due!();
                    } else if th.attention != 0 {
                        backedge_poll!();
                    }
                };
            }
            macro_rules! backedge_due {
                () => {{
                        save!(pc!());
                        if poll(lang, th) {
                            load!();
                            continue;
                        }
                        if L::SAFEPOINTS || th.attention & attn::POLL != 0 {
                            // Already at the loop header, which may be pc 0: blame the header, not the
                            // instruction before the pc as `tri!` does.
                            if let Err(e) = safepoint(lang, th, pc!()) {
                                pending = Some((e, (*proto!()).insn_start(pc!()), true));
                                continue 'outer;
                            }
                        }
                        let k = backedge_hook(lang, th, &*proto!(), pc!());
                        if k != 0 {
                            native!(k);
                        } else {
                            reload!();
                        }
                }};
            }
            macro_rules! backedge_poll {
                () => {{
                        save!(pc!());
                        if poll(lang, th) {
                            load!();
                            continue;
                        }
                        if th.attention & attn::POLL != 0 {
                            if let Err(e) = safepoint(lang, th, pc!()) {
                                pending = Some((e, (*proto!()).insn_start(pc!()), true));
                                continue 'outer;
                            }
                        }
                        reload!();
                }};
            }
            if let Some((e, at, raised)) = pending.take() {
                throw(lang, th, stop, e, at, raised)?;
            }
            load!();
            if start_native {
                start_native = false;
                native!(0);
            }
            loop {
                let mut flow = None;
                if L::CHAIN {
                    ip = chain::go(ip, regs, consts, th, lang);
                    if ip.is_null() {
                        let left = th.left.take().unwrap_unchecked();
                        load!();
                        match left {
                            Left::Throw(e, at) => {
                                pending = Some((e, at, true));
                                continue 'outer;
                            }
                            Left::Ext(f) => flow = Some(f),
                            Left::Native => native!(0),
                            Left::Backedge => backedge_due!(),
                            Left::Poll => backedge_poll!(),
                        }
                        if flow.is_none() {
                            continue;
                        }
                    } else {
                        reload!();
                        cl = frame!().closure;
                        consts = (*proto!()).consts.as_ptr();
                    }
                }
                let mut w = *ip;
                ip = ip.add(1);
                macro_rules! tri {
                    ($e:expr) => {
                        match $e {
                            Ok(v) => v,
                            Err(e) => {
                                let at = (*proto!()).insn_start(pc!() - 1);
                                // Past the instruction, as for calls: `throw_at` may walk the frames.
                                save!(pc!());
                                pending = Some((e, at, true));
                                continue 'outer;
                            }
                        }
                    };
                }
                // The pc a slow path saves: past the instruction (and its auxiliary words).
                macro_rules! at {
                    () => {
                        move || pc!()
                    };
                }
                macro_rules! truthy {
                    ($i:expr) => {
                        tri!(step::truthy(lang, th, &mut regs, $i, at!()))
                    };
                }
                macro_rules! arith {
                    ($aop:expr, $y:expr) => {{
                        let (x, y) = (regs.add(b_of(w)) as *const L::Value, $y);
                        // The fast path leaves the arm directly: merging it with the slow path's
                        // exit costs the whole loop (worse register allocation).
                        if step::arith_to::<L>(regs.add(a_of(w)), $aop, x, y) {
                            continue;
                        }
                        tri!(step::arith_miss(lang, th, &mut regs, a_of(w), $aop, x, y, at!()));
                    }};
                }
                // Select the scalar representation in the opcode switch. Keep
                // the uncommon dynamic fallback separate from successful runs.
                macro_rules! typed {
                    ($kind:ident, $read:ident, $wrap:ident, $eval:path) => {{
                        if (RegType::$kind != RegType::I64 || L::HAS_INT)
                            && step::typed_run::<L, _>(w, &mut ip, regs, RegType::$kind, L::$read, L::$wrap, $eval)
                        {
                            continue;
                        }
                        let generic = ArithOp::of(Op::from_u8(op_of(w)).unwrap()).unwrap();
                        arith!(generic, regs.add(c_of(w)));
                    }};
                }
                macro_rules! cmp_val {
                    ($cop:expr) => {{
                        tri!(step::compare(lang, th, &mut regs, a_of(w), $cop, b_of(w), c_of(w), at!()));
                    }};
                }
                macro_rules! cmp_jump {
                    ($cop:expr) => {{
                        let aux = *ip;
                        ip = ip.add(1);
                        let y = (aux & 0xff) as usize;
                        let t = match step::cmp_fast::<L>($cop, &r!(a_of(w)), &r!(y)) {
                            Some(t) => t,
                            None => tri!(step::compare_truth_miss(lang, th, &mut regs, $cop, a_of(w), y, at!())),
                        };
                        if t != (aux & CMP_NEGATE != 0) {
                            jump!(w);
                        }
                    }};
                }
                macro_rules! keyic {
                    () => {{
                        if c_of(w) == 0 {
                            let x = *ip;
                            ip = ip.add(1);
                            ((x & 0xffff) as usize, (x >> 16) as usize)
                        } else {
                            let (x, y) = (*ip, *ip.add(1));
                            ip = ip.add(2);
                            (x as usize, y as usize)
                        }
                    }};
                }
                // A call of the value in slot `$func` with `$nargs` arguments, `$want` results.
                macro_rules! call {
                    ($func:expr, $nargs:expr, $want:expr) => {{
                        let func: usize = $func;
                        let mut nargs: usize = $nargs;
                        let want: i32 = $want;
                        save!(pc!());
                        loop {
                            match lang.callee_in(&*th.stack.as_ptr().add(func)) {
                                Callee::Closure(c) => {
                                    let c = c as *const Closure<L>;
                                    if L::CALL_FEEDBACK {
                                        (*proto!()).jit.note_callee::<L>(pc!() - 1, &(*c).proto);
                                    }
                                    if L::INLINE_CALLS {
                                        let receiver = (nargs != 0).then(|| &*th.stack.as_ptr().add(func + 1));
                                        (*proto!()).note_call(pc!() - 1, receiver);
                                    }
                                    let nat = tri!(enter(lang, th, c, func, nargs, want));
                                    load!();
                                    if nat {
                                        native!(0);
                                    }
                                    break;
                                }
                                Callee::Native | Callee::Other
                                    if L::MATH && math(lang, th, &*proto!(), pc!() - 1, func, nargs, want) =>
                                {
                                    break;
                                }
                                Callee::Native => match tri!(native(lang, th, func, nargs)) {
                                    NativeRet::Return(n) => {
                                        finish_native(th, func, n, want);
                                        reload!();
                                        break;
                                    }
                                    NativeRet::Yield(n) => {
                                        if !(th.yieldable && th.nest == 1) {
                                            tri!(Err(lang.vm_error(VmError::YieldOutside)));
                                        }
                                        let top = th.top;
                                        let n = n.min(top - func);
                                        let v = suspend_values(th, top - n, n, func, want);
                                        th.clear(func, top);
                                        return Ok(Exit::Suspend(Suspend::Yield(v)));
                                    }
                                },
                                Callee::Other => match tri!(other(lang, th, func, nargs)) {
                                    CallOther::Return(n) => {
                                        finish_native(th, func, n, want);
                                        reload!();
                                        break;
                                    }
                                    CallOther::Retry { nargs: n } => nargs = n,
                                },
                            }
                        }
                    }};
                }
                // Go on as an extension instruction said, which `$after` follows.
                macro_rules! ext_flow {
                    ($flow:expr, $after:expr) => {
                        match $flow {
                            ExtFlow::Next => ip = code!().add($after),
                            ExtFlow::Jump(t) => {
                                if !(*proto!()).is_start(t) {
                                    tri!(Err(lang.vm_error(VmError::BadOp(op_of(w)))));
                                }
                                ip = code!().add(t);
                            }
                            ExtFlow::Call { func, nargs, dst } => {
                                ip = code!().add($after);
                                call!(func, nargs, WANT_REG - dst as i32);
                                continue;
                            }
                            ExtFlow::Suspend { s, dst, want } => {
                                if !(th.yieldable && th.nest == 1) {
                                    tri!(Err(lang.vm_error(VmError::YieldOutside)));
                                }
                                th.resume = Some((base!() + dst as usize, want));
                                return Ok(Exit::Suspend(s));
                            }
                        }
                    };
                }
                if let Some(flow) = flow {
                    // `load!` found the instruction after it.
                    let after = pc!() - 1;
                    ip = code!().add(after);
                    ext_flow!(flow, after);
                    reload!();
                    continue;
                }
                let mut op = op_of(w);
                if op >= EXT_BASE {
                    if op == BREAK {
                        let at = pc!() - 1;
                        save!(at);
                        match on_break(lang, th, at) {
                            Ok(BreakFlow::Run(o)) => {
                                w = o;
                                op = op_of(w);
                                reload!();
                            }
                            Ok(BreakFlow::Reload) => {
                                load!();
                                continue;
                            }
                            Ok(BreakFlow::Suspend) => return Ok(Exit::Suspend(Suspend::Yield(Default::default()))),
                            Err(e) => {
                                pending = Some((e, at, true));
                                continue 'outer;
                            }
                        }
                    }
                    if op >= EXT_BASE {
                        if L::EXT_QUICK && lang.ext_quick(&*cl, op, [a_of(w), b_of(w), c_of(w)], regs) {
                            ip = ip.add(1);
                            continue;
                        }
                        let start = pc!() - 1;
                        let len = L::ext_len(op, w).max(1);
                        let insn = Insn {
                            word: w,
                            aux: if len > 1 { *ip } else { 0 },
                            aux2: if len > 2 { *ip.add(1) } else { 0 },
                            len: len as u8,
                        };
                        if (!L::EXT_FAST
                            || (!lang.ext_fast_for(&insn, regs, consts)
                                && !lang.ext_fast_state(th as *mut _ as usize, &insn, regs)))
                            && (!L::EXT_LEAF || !lang.ext_leaf(&*proto!(), start, &insn, regs))
                        {
                            save!(start + len);
                            step::frame_entry(th);
                            let cx = ExtCtx {
                                proto: &*proto!(),
                                closure: &*cl,
                                base: base!(),
                                pc: start,
                                insn,
                            };
                            ext_flow!(tri!(lang.ext(th, cx)), start + len);
                            reload!();
                            continue;
                        }
                        ip = ip.add(len - 1);
                        continue;
                    }
                }

                match std::mem::transmute::<u8, Op>(op) {
                    Op::Nop | Op::Capture => {}
                    Op::LoadNil => {
                        let a = a_of(w);
                        for i in a..=a + b_of(w) {
                            set!(i, Default::default());
                        }
                    }
                    Op::LoadBool => {
                        L::put_bool(regs.add(a_of(w)), b_of(w) != 0);
                        ip = ip.add(c_of(w));
                    }
                    Op::LoadInt => set!(a_of(w), L::from_int(d_of(w) as i64)),
                    Op::LoadKX => {
                        let x = *ip as usize;
                        ip = ip.add(1);
                        set!(a_of(w), dup!(&k!(x)));
                    }
                    Op::MoveFrom => {
                        let x = *ip as usize;
                        ip = ip.add(1);
                        set!(a_of(w), dup!(&r!(x)));
                    }
                    Op::MoveTo => {
                        let x = *ip as usize;
                        ip = ip.add(1);
                        set!(x, dup!(&r!(a_of(w))));
                    }
                    Op::GetUpval => set!(a_of(w), dup!(ups!().get_unchecked(b_of(w)))),
                    Op::GetUpvalCell => set!(a_of(w), L::cell_get(ups!().get_unchecked(b_of(w)))),
                    Op::SetUpvalCell => {
                        let v = dup!(&r!(a_of(w)));
                        L::cell_set(ups!().get_unchecked(b_of(w)), v);
                    }
                    Op::NewCell => {
                        let v = dup!(&r!(b_of(w)));
                        set!(a_of(w), lang.new_cell(v));
                    }
                    Op::GetCell => set!(a_of(w), L::cell_get(&r!(b_of(w)))),
                    Op::SetCell => {
                        let v = dup!(&r!(b_of(w)));
                        L::cell_set(&r!(a_of(w)), v);
                    }
                    Op::NewClosure => {
                        let child = (&*proto!()).protos.get_unchecked((w >> 16) as usize);
                        let v = step::new_closure(lang, regs, &*cl, child, ip);
                        ip = ip.add(child.nupvals as usize);
                        set!(a_of(w), v);
                        lang.gc_step();
                    }
                    Op::GetGlobal => {
                        let (ki, ic) = keyic!();
                        let (name, icc) = (&k!(ki), (*proto!()).ic(ic));
                        tri!(step::get_global(lang, th, &mut regs, a_of(w), &*cl, name, icc, at!()));
                    }
                    Op::SetGlobal => {
                        let (ki, ic) = keyic!();
                        let (name, icc) = (&k!(ki), (*proto!()).ic(ic));
                        tri!(step::set_global(lang, th, &mut regs, &*cl, name, icc, a_of(w), at!()));
                    }
                    Op::GetIndex => {
                        tri!(step::get_index(lang, th, &mut regs, a_of(w), b_of(w), c_of(w), at!()));
                        if L::KIND_FEEDBACK {
                            (*proto!()).jit.note_kind::<L>(pc!() - 1, &*regs.add(a_of(w)));
                        }
                    }
                    Op::SetIndex => tri!(step::set_index(lang, th, &mut regs, a_of(w), b_of(w), c_of(w), at!())),
                    Op::GetField => {
                        let (ki, ic) = keyic!();
                        let (name, icc) = (&k!(ki), (*proto!()).ic(ic));
                        match tri!(step::get_field_or_call(lang, th, &mut regs, a_of(w), b_of(w), name, icc, at!())) {
                            FieldFlow::Done => {}
                            FieldFlow::Entered(nat) => {
                                load!();
                                if nat {
                                    native!(0);
                                }
                                continue;
                            }
                        }
                        if L::KIND_FEEDBACK {
                            (*proto!()).jit.note_kind::<L>(pc!() - 1, &*regs.add(a_of(w)));
                        }
                    }
                    Op::SetField => {
                        let (ki, ic) = keyic!();
                        let (name, icc) = (&k!(ki), (*proto!()).ic(ic));
                        match tri!(step::set_field_or_call(lang, th, &mut regs, a_of(w), b_of(w), name, icc, at!())) {
                            FieldFlow::Done => {}
                            FieldFlow::Entered(nat) => {
                                load!();
                                if nat {
                                    native!(0);
                                }
                            }
                        }
                    }
                    Op::Method => {
                        let (ki, ic) = keyic!();
                        let (name, icc) = (&k!(ki), (*proto!()).ic(ic));
                        tri!(step::method(lang, th, &mut regs, a_of(w), b_of(w), name, icc, at!()));
                    }
                    Op::AddI32 | Op::SubI32 | Op::MulI32 | Op::DivI32 | Op::RemI32 => {
                        typed!(I32, int32, from_int32, step::arith_i32);
                    }
                    Op::AddI64 | Op::SubI64 | Op::MulI64 | Op::DivI64 | Op::RemI64 => {
                        typed!(I64, int, from_int, step::arith_i64);
                    }
                    Op::AddF32 | Op::SubF32 | Op::MulF32 | Op::DivF32 | Op::RemF32 => {
                        typed!(F32, float32, from_float32, step::arith_f32);
                    }
                    Op::AddF64 | Op::SubF64 | Op::MulF64 | Op::DivF64 | Op::RemF64 => {
                        typed!(F64, num, from_num, L::arith_num);
                    }
                    Op::Add => arith!(ArithOp::Add, regs.add(c_of(w))),
                    Op::Sub => arith!(ArithOp::Sub, regs.add(c_of(w))),
                    Op::Mul => arith!(ArithOp::Mul, regs.add(c_of(w))),
                    Op::Div => arith!(ArithOp::Div, regs.add(c_of(w))),
                    Op::IDiv => arith!(ArithOp::IDiv, regs.add(c_of(w))),
                    Op::Mod => arith!(ArithOp::Mod, regs.add(c_of(w))),
                    Op::Pow => arith!(ArithOp::Pow, regs.add(c_of(w))),
                    Op::AddK => arith!(ArithOp::Add, consts.add(c_of(w))),
                    Op::SubK => arith!(ArithOp::Sub, consts.add(c_of(w))),
                    Op::MulK => arith!(ArithOp::Mul, consts.add(c_of(w))),
                    Op::DivK => arith!(ArithOp::Div, consts.add(c_of(w))),
                    Op::IDivK => arith!(ArithOp::IDiv, consts.add(c_of(w))),
                    Op::ModK => arith!(ArithOp::Mod, consts.add(c_of(w))),
                    Op::PowK => arith!(ArithOp::Pow, consts.add(c_of(w))),
                    Op::Neg => {
                        tri!(step::neg(lang, th, &mut regs, a_of(w), b_of(w), at!()));
                    }
                    Op::Not => {
                        let t = truthy!(b_of(w));
                        L::put_bool(regs.add(a_of(w)), !t);
                    }
                    Op::Len => {
                        tri!(step::len(lang, th, &mut regs, a_of(w), b_of(w), at!()));
                    }
                    Op::Concat => {
                        tri!(step::concat(lang, th, &mut regs, a_of(w), b_of(w), c_of(w), at!()));
                        lang.gc_step();
                    }
                    Op::Eq => cmp_val!(CmpOp::Eq),
                    Op::Ne => cmp_val!(CmpOp::Ne),
                    Op::Lt => cmp_val!(CmpOp::Lt),
                    Op::Le => cmp_val!(CmpOp::Le),
                    Op::Gt => cmp_val!(CmpOp::Gt),
                    Op::Ge => cmp_val!(CmpOp::Ge),
                    Op::Jump => jump!(w),
                    Op::JumpBack => {
                        jump!(w);
                        backedge!();
                    }
                    Op::JumpX => ip = ip.offset(e_of(w)),
                    Op::JumpIf => {
                        if truthy!(a_of(w)) {
                            jump!(w);
                        }
                    }
                    Op::JumpIfNot => {
                        if !truthy!(a_of(w)) {
                            jump!(w);
                        }
                    }
                    Op::JumpIfEq => cmp_jump!(CmpOp::Eq),
                    Op::JumpIfNe => cmp_jump!(CmpOp::Ne),
                    Op::JumpIfLt => cmp_jump!(CmpOp::Lt),
                    Op::JumpIfLe => cmp_jump!(CmpOp::Le),
                    Op::JumpIfGt => cmp_jump!(CmpOp::Gt),
                    Op::JumpIfGe => cmp_jump!(CmpOp::Ge),
                    Op::Move => L::copy(regs.add(a_of(w)), regs.add(b_of(w))),
                    Op::LoadK => L::copy(regs.add(a_of(w)), consts.add((w >> 16) as usize)),
                    Op::Call => {
                        let (a, b) = (a_of(w), b_of(w));
                        let func = base!() + a;
                        let nargs = if b != 0 { b - 1 } else { th.top.saturating_sub(func + 1) };
                        call!(func, nargs, c_of(w) as i32 - 1);
                    }
                    Op::TailCall => {
                        debug_assert!(!L::FRAME_HOOKS, "frame-hook languages do not emit TailCall");
                        let (a, b) = (a_of(w), b_of(w));
                        let func = base!() + a;
                        let mut nargs = if b != 0 { b - 1 } else { th.top.saturating_sub(func + 1) };
                        save!(pc!());
                        loop {
                            match L::callee(&r!(a)) {
                                Callee::Closure(c) => {
                                    let c = c as *const Closure<L>;
                                    let f = th.frames.pop().unwrap_unchecked();
                                    th.handlers.truncate(f.handlers as usize);
                                    let dst = f.func as usize;
                                    let s = th.stack.as_mut_ptr();
                                    if dst != func {
                                        for i in 0..=nargs {
                                            let v = ptr::replace(s.add(func + i), Default::default());
                                            *s.add(dst + i) = v;
                                        }
                                    }
                                    let hi = (f.extent as usize).max(func + 1 + nargs);
                                    th.clear(dst + 1 + nargs, hi);
                                    match enter(lang, th, c, dst, nargs, f.want) {
                                        Ok(nat) => {
                                            load!();
                                            if nat {
                                                native!(0);
                                            }
                                        }
                                        Err(e) => {
                                            th.frames.push(f);
                                            tri!(Err::<(), _>(e));
                                        }
                                    }
                                    break;
                                }
                                Callee::Native => match tri!(native(lang, th, func, nargs)) {
                                    NativeRet::Return(n) => {
                                        let top = th.top;
                                        let n = n.min(top - func);
                                        ret!(top - n, n);
                                        break;
                                    }
                                    NativeRet::Yield(_) => {
                                        tri!(Err(lang.vm_error(VmError::YieldOutside)));
                                    }
                                },
                                Callee::Other => match tri!(other(lang, th, func, nargs)) {
                                    CallOther::Return(n) => {
                                        let top = th.top;
                                        let n = n.min(top - func);
                                        ret!(top - n, n);
                                        break;
                                    }
                                    CallOther::Retry { nargs: n } => {
                                        nargs = n;
                                        reload!();
                                    }
                                },
                            }
                        }
                    }
                    Op::Return => {
                        let (a, b) = (a_of(w), b_of(w));
                        let src = base!() + a;
                        let n = if b != 0 { b - 1 } else { th.top.saturating_sub(src) };
                        ret!(src, n);
                    }
                    Op::Varargs => {
                        let (a, b) = (a_of(w), b_of(w));
                        let nvar = th.frames.last().unwrap_unchecked().nvarargs as usize;
                        let n = if b == 0 { nvar } else { b - 1 };
                        if b == 0 {
                            th.ensure(base!() + a + n);
                            reload!();
                            th.top = base!() + a + n;
                        }
                        let s = th.stack.as_mut_ptr();
                        for i in 0..n {
                            *s.add(base!() + a + i) = if i < nvar {
                                (*s.add(base!() - nvar + i)).clone()
                            } else {
                                Default::default()
                            };
                        }
                    }
                    Op::ForNPrep => {
                        let a = a_of(w);
                        if L::HAS_INT {
                            if let (Some(lim), Some(step), Some(i)) =
                                (L::int(&r!(a)), L::int(&r!(a + 1)), L::int(&r!(a + 2)))
                            {
                                if !(if step > 0 { i <= lim } else { i >= lim }) {
                                    jump!(w);
                                }
                                continue;
                            }
                        }
                        let ops = std::slice::from_raw_parts_mut(regs.add(a), 3);
                        let (lim, step, i) = match step::for_nums::<L>(ops) {
                            Some(t) => t,
                            None => tri!(step::for_coerce(lang, ops)),
                        };
                        if !(if step > 0.0 { i <= lim } else { i >= lim }) {
                            jump!(w);
                        }
                    }
                    Op::ForNLoop => {
                        // Run a header Add after taking the backedge. Tiering, polling
                        // and frame reloads happen first, and a patched BREAK still
                        // returns to dispatch with the header unconsumed.
                        macro_rules! advance {
                            () => {{
                                jump!(w);
                                backedge!();
                                if op_of(*ip) == Op::Add as u8 {
                                    w = *ip;
                                    ip = ip.add(1);
                                    arith!(ArithOp::Add, regs.add(c_of(w)));
                                }
                            }};
                        }
                        let a = a_of(w);
                        if L::HAS_INT {
                            if let (Some(lim), Some(step), Some(i)) =
                                (L::int(&r!(a)), L::int(&r!(a + 1)), L::int(&r!(a + 2)))
                            {
                                if let Some(n) = i.checked_add(step) {
                                    if if step > 0 { n <= lim } else { n >= lim } {
                                        set!(a + 2, L::from_int(n));
                                        advance!();
                                    }
                                }
                                continue;
                            }
                        }
                        // The prologue checked the operands; one the body replaced ends the loop.
                        let Some((lim, step, i)) = step::for_nums::<L>(std::slice::from_raw_parts(regs.add(a), 3)) else {
                            continue;
                        };
                        let n = i + step;
                        if if step > 0.0 { n <= lim } else { n >= lim } {
                            L::put_num(regs.add(a + 2), n);
                            advance!();
                        }
                    }
                    Op::ForGenPrep => {
                        tri!(step::for_gen_prep(lang, th, &mut regs, a_of(w), pc!()));
                        jump!(w);
                    }
                    Op::ForGenCall => {
                        let (a, nv) = (a_of(w), c_of(w));
                        if tri!(step::for_gen_next(lang, th, &mut regs, a, nv, pc!())) == IterStep::Call {
                            call!(base!() + a + 3, 2, nv as i32);
                        }
                    }
                    Op::ForGenLoop => {
                        let a = a_of(w);
                        if !L::is_nil(&r!(a + 3)) {
                            set!(a + 2, dup!(&r!(a + 3)));
                            jump!(w);
                            backedge!();
                        }
                    }
                    Op::PushHandler => {
                        let target = (pc!() as isize + d_of(w)) as usize;
                        step::push_handler(th, target, base!() + a_of(w));
                    }
                    Op::PopHandler => step::pop_handler(th),
                    Op::Yield => {
                        if !(th.yieldable && th.nest == 1) {
                            tri!(Err(lang.vm_error(VmError::YieldOutside)));
                        }
                        let (a, b) = (a_of(w), b_of(w));
                        let n = if b != 0 { b - 1 } else { th.top.saturating_sub(base!() + a) };
                        save!(pc!());
                        let v = suspend_values(th, base!() + a, n, base!() + a, c_of(w) as i32 - 1);
                        return Ok(Exit::Suspend(Suspend::Yield(v)));
                    }
                }
            }
        }
    }
}
