//! The semantics of one op, shared by the dispatch loop and the JIT's helpers: each function
//! tries the language's fast hook and, when it declines, runs the slow hook with the frame's pc
//! saved and everything above the frame free for reentrant calls. A slow path may grow the
//! stack, so the caller's register pointer (`regs`, the innermost frame's register 0) is reloaded
//! after it. `at` gives the pc a slow path saves (the next instruction); it is only evaluated on
//! slow paths. Results are stored into their register here (as [`put`]), so the fast paths never
//! move a value through a `Result`.
//!
//! Operand pointers point into the innermost frame's registers or the prototype's constants.

use std::cell::Cell;
use std::ptr;
use std::rc::Rc;

use super::insn::{a_of, b_of, c_of, op_of};
use super::lang::{IterStep, VmError};
use super::op::{ArithOp, CmpOp, RegType, CAPTURE_REG};
use super::thread::Thread;
use super::{Closure, Lang, Proto};
use crate::exec::Handler;

type Done<V> = Result<(), V>;

/// Clone `v`, as a bit copy when it is trivial.
#[inline(always)]
pub(super) fn copy_val<L: Lang>(v: &L::Value) -> L::Value {
    if L::trivial(v) {
        // SAFETY: a trivial value has no drop glue and clones by copying its bits.
        unsafe { ptr::read(v) }
    } else {
        v.clone()
    }
}

/// Overwrite `*slot`, skipping drop glue for a trivial old value.
#[inline(always)]
pub(super) unsafe fn put<L: Lang>(slot: *mut L::Value, v: L::Value) {
    if L::trivial(&*slot) {
        ptr::write(slot, v);
    } else {
        *slot = v;
    }
}

/// Release a frame in increasing slot order. Most temporaries are trivial,
/// so test a group of four tags before entering per-value drop glue.
#[inline(always)]
pub(super) fn clear_frame<L: Lang>(mut slots: &mut [L::Value]) {
    while let [a, b, c, d, rest @ ..] = slots {
        // SAFETY: the four slots are disjoint, initialized, and values for
        // which trivial succeeds have no drop glue.
        unsafe {
            if L::trivial(a) & L::trivial(b) & L::trivial(c) & L::trivial(d) {
                ptr::write(a, Default::default());
                ptr::write(b, Default::default());
                ptr::write(c, Default::default());
                ptr::write(d, Default::default());
            } else {
                put::<L>(a, Default::default());
                put::<L>(b, Default::default());
                put::<L>(c, Default::default());
                put::<L>(d, Default::default());
            }
        }
        slots = rest;
    }
    clear_values::<L>(slots);
}

/// Short ranges on stack adjustment and the tail of a frame.
#[inline(always)]
pub(super) fn clear_values<L: Lang>(slots: &mut [L::Value]) {
    for slot in slots {
        // SAFETY: every slot in the slice is initialized.
        unsafe { put::<L>(slot, Default::default()) };
    }
}

/// Copy one register or constant. Keep the common case as a single bit copy
/// without constructing an owned temporary or entering per-variant drop glue.
/// The slots are valid and may be the same (self-move).
#[inline(always)]
pub(super) unsafe fn copy_slot<L: Lang>(dst: *mut L::Value, src: *const L::Value) {
    if L::trivial(&*src) {
        if L::trivial(&*dst) {
            ptr::copy(src, dst, 1);
        } else {
            *dst = ptr::read(src);
        }
    } else {
        put::<L>(dst, (*src).clone());
    }
}

/// Before a slow hook: the frame's pc names the next instruction (stack walkers, positions) and
/// everything above the frame is free for reentrant calls.
#[inline(always)]
pub(super) fn slow_entry<L: Lang>(th: &mut Thread<L>, pc: usize) {
    // SAFETY: ops run with their frame innermost.
    let f = unsafe { th.frames.last_mut().unwrap_unchecked() };
    f.pc = pc as u32;
    let e = f.extent as usize;
    th.top = e;
    th.floor = e;
}

/// Before an extension op or iteration hook: it owns the frame's registers too. The top stays
/// where a multi-result op left it (an extension op may consume `B == 0` / `C == 0` windows);
/// one below the frame is stale and moves to its extent.
#[inline(always)]
pub(super) fn frame_entry<L: Lang>(th: &mut Thread<L>) {
    // SAFETY: called with a frame on the stack.
    let f = unsafe { th.frames.last().unwrap_unchecked() };
    if th.top < f.base as usize {
        th.top = f.extent as usize;
    }
    th.floor = f.base as usize;
}

/// The innermost frame's register 0.
#[inline(always)]
pub(super) unsafe fn regs_of<L: Lang>(th: &mut Thread<L>) -> *mut L::Value {
    let base = th.frames.last().unwrap_unchecked().base as usize;
    th.stack.as_mut_ptr().add(base)
}

#[inline(always)]
fn num_or_int<L: Lang>(v: &L::Value) -> Option<f64> {
    match L::num(v) {
        Some(n) => Some(n),
        None if L::HAS_INT => L::int(v).map(|i| i as f64),
        None => None,
    }
}

/// A comparison without calling back: numbers, integers, then the language's fast hook.
#[inline(always)]
pub(super) fn cmp_fast<L: Lang>(op: CmpOp, x: &L::Value, y: &L::Value) -> Option<bool> {
    if let (Some(p), Some(q)) = (L::num(x), L::num(y)) {
        return Some(op.num(p, q));
    }
    if L::HAS_INT {
        if let (Some(p), Some(q)) = (L::int(x), L::int(y)) {
            return Some(op.int(p, q));
        }
    }
    L::compare_fast(op, x, y)
}

#[cold]
#[inline(never)]
fn arith_slow<L: Lang>(lang: &mut L, th: &mut Thread<L>, pc: usize, op: ArithOp, x: L::Value, y: L::Value) -> Result<L::Value, L::Value> {
    slow_entry(th, pc);
    lang.arith_slow(th, op, x, y)
}

#[cold]
#[inline(never)]
fn cmp_slow<L: Lang>(lang: &mut L, th: &mut Thread<L>, pc: usize, op: CmpOp, x: L::Value, y: L::Value) -> Result<L::Value, L::Value> {
    slow_entry(th, pc);
    lang.compare_slow(th, op, x, y)
}

#[cold]
#[inline(never)]
fn cmp_truth_slow<L: Lang>(lang: &mut L, th: &mut Thread<L>, pc: usize, op: CmpOp, x: L::Value, y: L::Value) -> Result<bool, L::Value> {
    slow_entry(th, pc);
    lang.compare_truth_slow(th, op, x, y)
}

#[cold]
#[inline(never)]
fn truthy_slow<L: Lang>(lang: &mut L, th: &mut Thread<L>, pc: usize, v: L::Value) -> Result<bool, L::Value> {
    slow_entry(th, pc);
    lang.truthy_slow(th, v)
}

/// After a slow path: reload the registers and store its result into `R(a)`.
#[inline(always)]
unsafe fn settle<L: Lang>(th: &mut Thread<L>, regs: &mut *mut L::Value, a: usize, v: Result<L::Value, L::Value>) -> Done<L::Value> {
    *regs = regs_of(th);
    put::<L>((*regs).add(a), v?);
    Ok(())
}

/// `*dst = x op y` for operands [`arith_fast`] takes; `false` when it declines.
///
/// # Safety
/// `dst` points to an initialized register; it may be an operand.
#[inline(always)]
pub(super) unsafe fn arith_to<L: Lang>(dst: *mut L::Value, op: ArithOp, x: *const L::Value, y: *const L::Value) -> bool {
    if let (Some(p), Some(q)) = (L::num(&*x), L::num(&*y)) {
        if let Some(z) = L::arith_num(op, p, q) {
            L::put_num(dst, z);
            return true;
        }
    }
    if L::HAS_INT {
        if let (Some(p), Some(q)) = (L::int(&*x), L::int(&*y)) {
            if let Some(z) = L::arith_int(op, p, q) {
                put::<L>(dst, z);
                return true;
            }
        }
    }
    false
}

/// `x op y` on numbers (then integers) without calling back.
#[inline(always)]
pub(super) fn arith_fast<L: Lang>(op: ArithOp, x: &L::Value, y: &L::Value) -> Option<L::Value> {
    if let (Some(p), Some(q)) = (L::num(x), L::num(y)) {
        if let Some(z) = L::arith_num(op, p, q) {
            return Some(L::from_num(z));
        }
    }
    if L::HAS_INT {
        if let (Some(p), Some(q)) = (L::int(x), L::int(y)) {
            return L::arith_int(op, p, q);
        }
    }
    None
}

/// Keep the latest typed register in a native scalar across adjacent operations.
/// Every result is also written to the frame, so breaks, branches into a run and
/// exceptions observe ordinary register state. A miss leaves the failed word for
/// normal dispatch. No register type is trusted just because it was in the code.
///
/// SAFETY: the current ABC and every subsequent typed ABC are verified, including
/// their register operands and fallthrough. No callback occurs within a run.
#[inline(always)]
pub(super) unsafe fn typed_run<L: Lang, T: Copy>(
    mut w: u32,
    ip: &mut *const u32,
    regs: *mut L::Value,
    kind: RegType,
    read: impl Fn(&L::Value) -> Option<T>,
    wrap: impl Fn(T) -> L::Value,
    eval: impl Fn(ArithOp, T, T) -> Option<T>,
) -> bool {
    if !L::TYPED_ARITH {
        return false;
    }
    let mut dst = usize::MAX;
    let mut result = None;
    loop {
        let op = match op_of(w).wrapping_sub(kind.first()) {
            0 => ArithOp::Add,
            1 => ArithOp::Sub,
            2 => ArithOp::Mul,
            3 => ArithOp::Div,
            4 => ArithOp::Mod,
            _ => break, // includes patched breakpoint words
        };
        let get = |r| if r == dst { result } else { read(&*regs.add(r)) };
        let (Some(x), Some(y)) = (get(b_of(w)), get(c_of(w))) else { break };
        let Some(z) = eval(op, x, y) else { break };
        if result.is_some() {
            *ip = ip.add(1);
        }
        dst = a_of(w);
        result = Some(z);
        put::<L>(regs.add(dst), wrap(z));
        w = **ip;
    }
    result.is_some()
}

macro_rules! signed_arith {
    ($name:ident, $ty:ty) => {
        #[inline(always)]
        pub(super) fn $name(op: ArithOp, x: $ty, y: $ty) -> Option<$ty> {
            Some(match op {
                ArithOp::Add => x.wrapping_add(y),
                ArithOp::Sub => x.wrapping_sub(y),
                ArithOp::Mul => x.wrapping_mul(y),
                ArithOp::Div => x.checked_div(y)?,
                ArithOp::Mod => x.checked_rem(y)?,
                _ => return None,
            })
        }
    };
}

signed_arith!(arith_i32, i32);
signed_arith!(arith_i64, i64);

#[inline(always)]
pub(super) fn arith_f32(op: ArithOp, x: f32, y: f32) -> Option<f32> {
    Some(match op {
        ArithOp::Add => x + y,
        ArithOp::Sub => x - y,
        ArithOp::Mul => x * y,
        ArithOp::Div => x / y,
        ArithOp::Mod => x % y,
        _ => return None,
    })
}

/// `R(a) = x op y` (an arithmetic op; `y` a register or a constant).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) unsafe fn arith<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    regs: &mut *mut L::Value,
    a: usize,
    op: ArithOp,
    x: *const L::Value,
    y: *const L::Value,
    at: impl FnOnce() -> usize,
) -> Done<L::Value> {
    match arith_fast::<L>(op, &*x, &*y) {
        Some(v) => {
            put::<L>((*regs).add(a), v);
            Ok(())
        }
        None => arith_miss(lang, th, regs, a, op, x, y, at),
    }
}

/// [`arith`] after [`arith_fast`] declined: the language's slow path.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) unsafe fn arith_miss<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    regs: &mut *mut L::Value,
    a: usize,
    op: ArithOp,
    x: *const L::Value,
    y: *const L::Value,
    at: impl FnOnce() -> usize,
) -> Done<L::Value> {
    let v = arith_slow(lang, th, at(), op, (*x).clone(), (*y).clone());
    settle(th, regs, a, v)
}

/// `R(a) = -R(b)`.
#[inline(always)]
pub(super) unsafe fn neg<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    regs: &mut *mut L::Value,
    a: usize,
    b: usize,
    at: impl FnOnce() -> usize,
) -> Done<L::Value> {
    let x = &*(*regs).add(b);
    if let Some(n) = L::num(x) {
        L::put_num((*regs).add(a), -n);
        return Ok(());
    }
    let x = x.clone();
    slow_entry(th, at());
    let v = lang.neg_slow(th, x);
    *regs = regs_of(th);
    put::<L>((*regs).add(a), v?);
    Ok(())
}

/// The truthiness of `R(r)`.
#[inline(always)]
pub(super) unsafe fn truthy<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    regs: &mut *mut L::Value,
    r: usize,
    at: impl FnOnce() -> usize,
) -> Result<bool, L::Value> {
    let v = &*(*regs).add(r);
    if let Some(t) = L::truthy(v) {
        return Ok(t);
    }
    let t = truthy_slow(lang, th, at(), copy_val::<L>(v));
    *regs = regs_of(th);
    t
}

/// `R(a) = R(b) op R(c)` as a value.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) unsafe fn compare<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    regs: &mut *mut L::Value,
    a: usize,
    op: CmpOp,
    b: usize,
    c: usize,
    at: impl FnOnce() -> usize,
) -> Done<L::Value> {
    let (x, y) = (&*(*regs).add(b), &*(*regs).add(c));
    if let Some(t) = cmp_fast::<L>(op, x, y) {
        L::put_bool((*regs).add(a), t);
        return Ok(());
    }
    let v = cmp_slow(lang, th, at(), op, x.clone(), y.clone());
    settle(th, regs, a, v)
}

/// `R(x) op R(y)` as a branch condition.
#[inline(always)]
pub(super) unsafe fn compare_truth<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    regs: &mut *mut L::Value,
    op: CmpOp,
    x: usize,
    y: usize,
    at: impl FnOnce() -> usize,
) -> Result<bool, L::Value> {
    match cmp_fast::<L>(op, &*(*regs).add(x), &*(*regs).add(y)) {
        Some(t) => Ok(t),
        None => compare_truth_miss(lang, th, regs, op, x, y, at),
    }
}

/// [`compare_truth`] after [`cmp_fast`] declined: the language's slow path.
#[inline(always)]
pub(super) unsafe fn compare_truth_miss<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    regs: &mut *mut L::Value,
    op: CmpOp,
    x: usize,
    y: usize,
    at: impl FnOnce() -> usize,
) -> Result<bool, L::Value> {
    let (x, y) = ((*(*regs).add(x)).clone(), (*(*regs).add(y)).clone());
    let t = cmp_truth_slow(lang, th, at(), op, x, y);
    *regs = regs_of(th);
    t
}

/// A fast hook's result into `R(a)`, or the slow hook `slow` (run after [`slow_entry`]).
#[inline(always)]
unsafe fn store_or<L: Lang>(
    th: &mut Thread<L>,
    regs: &mut *mut L::Value,
    a: usize,
    fast: Option<L::Value>,
    at: impl FnOnce() -> usize,
    slow: impl FnOnce(&mut Thread<L>) -> Result<L::Value, L::Value>,
) -> Done<L::Value> {
    if let Some(v) = fast {
        put::<L>((*regs).add(a), v);
        return Ok(());
    }
    slow_entry(th, at());
    let v = slow(th);
    *regs = regs_of(th);
    put::<L>((*regs).add(a), v?);
    Ok(())
}

/// A fast hook's success, or the slow hook `slow` (run after [`slow_entry`]).
#[inline(always)]
unsafe fn done_or<L: Lang>(
    th: &mut Thread<L>,
    regs: &mut *mut L::Value,
    fast: bool,
    at: impl FnOnce() -> usize,
    slow: impl FnOnce(&mut Thread<L>) -> Done<L::Value>,
) -> Done<L::Value> {
    if fast {
        return Ok(());
    }
    slow_entry(th, at());
    let r = slow(th);
    *regs = regs_of(th);
    r
}

/// `R(a) = #R(b)`.
#[inline(always)]
pub(super) unsafe fn len<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    regs: &mut *mut L::Value,
    a: usize,
    b: usize,
    at: impl FnOnce() -> usize,
) -> Done<L::Value> {
    let x = &*(*regs).add(b);
    let fast = lang.len_fast(x);
    store_or(th, regs, a, fast, at, |th| {
        let x = x.clone();
        lang.len_slow(th, x)
    })
}

/// `R(a) = R(b) .. ... .. R(c)`. The caller then runs `Lang::gc_step`.
#[inline(always)]
pub(super) unsafe fn concat<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    regs: &mut *mut L::Value,
    a: usize,
    b: usize,
    c: usize,
    at: impl FnOnce() -> usize,
) -> Done<L::Value> {
    store_or(th, regs, a, None, at, |th| {
        let base = th.frames.last().unwrap_unchecked().base as usize;
        lang.concat(th, base + b, c - b + 1)
    })
}

/// `R(a) = ` the global `name` of closure `cl`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) unsafe fn get_global<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    regs: &mut *mut L::Value,
    a: usize,
    cl: &Closure<L>,
    name: &L::Value,
    ic: &Cell<L::Ic>,
    at: impl FnOnce() -> usize,
) -> Done<L::Value> {
    let fast = lang.get_global_fast_in(cl, name, ic);
    store_or(th, regs, a, fast, at, |th| lang.get_global_slow_in(th, cl, name, ic))
}

/// The global `name` of closure `cl` `= R(a)`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) unsafe fn set_global<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    regs: &mut *mut L::Value,
    cl: &Closure<L>,
    name: &L::Value,
    ic: &Cell<L::Ic>,
    a: usize,
    at: impl FnOnce() -> usize,
) -> Done<L::Value> {
    let v = &*(*regs).add(a);
    let fast = lang.set_global_fast_in(cl, name, v, ic);
    done_or(th, regs, fast, at, |th| {
        let v = copy_val::<L>(v);
        lang.set_global_slow_in(th, cl, name, v, ic)
    })
}

/// `R(a) = R(b)[R(c)]`.
#[inline(always)]
pub(super) unsafe fn get_index<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    regs: &mut *mut L::Value,
    a: usize,
    b: usize,
    c: usize,
    at: impl FnOnce() -> usize,
) -> Done<L::Value> {
    let (x, y) = (&*(*regs).add(b), &*(*regs).add(c));
    let fast = lang.get_index_fast(x, y);
    store_or(th, regs, a, fast, at, |th| {
        let (x, y) = (x.clone(), y.clone());
        lang.get_index_slow(th, x, y)
    })
}

/// `R(b)[R(c)] = R(a)`.
#[inline(always)]
pub(super) unsafe fn set_index<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    regs: &mut *mut L::Value,
    a: usize,
    b: usize,
    c: usize,
    at: impl FnOnce() -> usize,
) -> Done<L::Value> {
    let (o, key, v) = (&*(*regs).add(b), &*(*regs).add(c), &*(*regs).add(a));
    let fast = lang.set_index_fast(o, key, v);
    done_or(th, regs, fast, at, |th| {
        let (o, key, v) = (o.clone(), key.clone(), v.clone());
        lang.set_index_slow(th, o, key, v)
    })
}

/// `R(a) = R(b).name`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) unsafe fn get_field<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    regs: &mut *mut L::Value,
    a: usize,
    b: usize,
    name: &L::Value,
    ic: &Cell<L::Ic>,
    at: impl FnOnce() -> usize,
) -> Done<L::Value> {
    let o = &*(*regs).add(b);
    let fast = lang.get_field_fast(o, name, ic);
    store_or(th, regs, a, fast, at, |th| {
        let o = o.clone();
        lang.get_field_slow(th, o, name, ic)
    })
}

/// [`get_field`] in the dispatch loop, which can enter a getter's or setter's frame itself.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) unsafe fn get_field_or_call<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    regs: &mut *mut L::Value,
    a: usize,
    b: usize,
    name: &L::Value,
    ic: &Cell<L::Ic>,
    at: impl FnOnce() -> usize,
) -> Result<FieldFlow, L::Value> {
    let o = &*(*regs).add(b);
    if let Some(v) = lang.get_field_fast(o, name, ic) {
        put::<L>((*regs).add(a), v);
        return Ok(FieldFlow::Done);
    }
    slow_entry(th, at());
    if L::FIELD_CALLS {
        // `o` is read before the hook can grow the stack.
        if let Some((func, nargs)) = lang.get_field_call(th, o, name, ic) {
            return enter_field_call(lang, th, func, nargs, super::run::WANT_REG - a as i32);
        }
    }
    let o = (*(*regs).add(b)).clone();
    let v = lang.get_field_slow(th, o, name, ic);
    *regs = regs_of(th);
    put::<L>((*regs).add(a), v?);
    Ok(FieldFlow::Done)
}

/// How a field access ended.
pub(super) enum FieldFlow {
    Done,
    /// It runs a function, whose frame was pushed (with whether to run its native code).
    Entered(bool),
}

/// Push the frame of the call a field hook set up ([`Lang::get_field_call`]).
#[inline]
unsafe fn enter_field_call<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    func: usize,
    nargs: usize,
    want: i32,
) -> Result<FieldFlow, L::Value> {
    let c = match lang.callee_in(&*th.stack.as_ptr().add(func)) {
        super::Callee::Closure(c) => c as *const Closure<L>,
        _ => unreachable!("a field call of something else than a closure"),
    };
    match super::run::enter(lang, th, c, func, nargs, want) {
        Ok(nat) => Ok(FieldFlow::Entered(nat)),
        Err(e) => {
            let end = (func + 1 + nargs).max(th.top);
            th.clear(th.frames.last().unwrap_unchecked().extent as usize, end);
            Err(e)
        }
    }
}

/// `R(b).name = R(a)`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) unsafe fn set_field<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    regs: &mut *mut L::Value,
    a: usize,
    b: usize,
    name: &L::Value,
    ic: &Cell<L::Ic>,
    at: impl FnOnce() -> usize,
) -> Done<L::Value> {
    let (o, v) = (&*(*regs).add(b), &*(*regs).add(a));
    let fast = lang.set_field_fast(o, name, v, ic);
    done_or(th, regs, fast, at, |th| {
        let (o, v) = (o.clone(), v.clone());
        lang.set_field_slow(th, o, name, v, ic)
    })
}

/// [`set_field`] in the dispatch loop, which can enter a getter's or setter's frame itself.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) unsafe fn set_field_or_call<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    regs: &mut *mut L::Value,
    a: usize,
    b: usize,
    name: &L::Value,
    ic: &Cell<L::Ic>,
    at: impl FnOnce() -> usize,
) -> Result<FieldFlow, L::Value> {
    let (o, v) = (&*(*regs).add(b), &*(*regs).add(a));
    if lang.set_field_fast(o, name, v, ic) {
        return Ok(FieldFlow::Done);
    }
    slow_entry(th, at());
    if L::FIELD_CALLS {
        if let Some((func, nargs)) = lang.set_field_call(th, o, name, v, ic) {
            return enter_field_call(lang, th, func, nargs, 0);
        }
    }
    let (o, v) = ((*(*regs).add(b)).clone(), (*(*regs).add(a)).clone());
    let r = lang.set_field_slow(th, o, name, v, ic);
    *regs = regs_of(th);
    r.map(|()| FieldFlow::Done)
}

/// `R(a + 1) = R(b); R(a) = R(b):name` (the method of an `obj:name(...)` call).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) unsafe fn method<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    regs: &mut *mut L::Value,
    a: usize,
    b: usize,
    name: &L::Value,
    ic: &Cell<L::Ic>,
    at: impl FnOnce() -> usize,
) -> Done<L::Value> {
    let o = &*(*regs).add(b);
    let (m, recv) = match lang.method_pair_fast(o, name, ic) {
        Some(p) => p,
        None => {
            let o = o.clone();
            slow_entry(th, at());
            let p = lang.method_pair_slow(th, o, name, ic);
            *regs = regs_of(th);
            p?
        }
    };
    let r = *regs;
    put::<L>(r.add(a + 1), recv);
    put::<L>(r.add(a), m);
    Ok(())
}

/// The closure of child prototype `child` made by closure `parent`; `caps` are its `Capture`
/// words. The caller stores it, then runs `Lang::gc_step`.
#[inline(always)]
pub(super) unsafe fn new_closure<L: Lang>(
    lang: &mut L,
    regs: *mut L::Value,
    parent: &Closure<L>,
    child: &Rc<Proto<L>>,
    caps: *const u32,
) -> L::Value {
    let n = child.nupvals as usize;
    let mut ups = Vec::with_capacity(n);
    for j in 0..n {
        let cw = *caps.add(j);
        let i = super::insn::b_of(cw);
        ups.push(if super::insn::a_of(cw) as u8 == CAPTURE_REG {
            copy_val::<L>(&*regs.add(i))
        } else {
            copy_val::<L>(parent.upvals.get_unchecked(i))
        });
    }
    lang.new_closure_in(
        parent,
        Closure {
            proto: child.clone(),
            upvals: ups.into_boxed_slice(),
        },
    )
}

/// `PushHandler`: a throw continues at `catch_pc` with the exception in slot `slot`.
#[inline(always)]
pub(super) fn push_handler<L: Lang>(th: &mut Thread<L>, catch_pc: usize, slot: usize) {
    th.handlers.push(Handler {
        catch_pc,
        stack_depth: slot,
    });
}

/// `PopHandler`: drop the frame's innermost handler (none left: nothing).
#[inline(always)]
pub(super) fn pop_handler<L: Lang>(th: &mut Thread<L>) {
    // SAFETY: ops run with their frame innermost.
    let own = unsafe { th.frames.last().unwrap_unchecked().handlers } as usize;
    if th.handlers.len() > own {
        th.handlers.pop();
    }
}

/// The generic `for` prologue on registers `a..a + 3`.
#[inline(always)]
pub(super) unsafe fn for_gen_prep<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    regs: &mut *mut L::Value,
    a: usize,
    pc: usize,
) -> Result<(), L::Value> {
    th.frames.last_mut().unwrap_unchecked().pc = pc as u32;
    frame_entry(th);
    let base = th.frames.last().unwrap_unchecked().base as usize;
    let r = lang.iter_prep(th, base + a);
    *regs = regs_of(th);
    r
}

/// One generic `for` step writing `nv` variables at `a + 3..`. On [`IterStep::Call`] the call
/// window `R(a + 3) = R(a)(R(a + 1), R(a + 2))` is set up (with the top) for the caller to call.
#[inline(always)]
pub(super) unsafe fn for_gen_next<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    regs: &mut *mut L::Value,
    a: usize,
    nv: usize,
    pc: usize,
) -> Result<IterStep, L::Value> {
    th.frames.last_mut().unwrap_unchecked().pc = pc as u32;
    frame_entry(th);
    let base = th.frames.last().unwrap_unchecked().base as usize;
    let step = lang.iter_next(th, base + a, nv);
    *regs = regs_of(th);
    let r = *regs;
    let step = step?;
    match step {
        IterStep::Values => {}
        IterStep::Done => *r.add(a + 3) = Default::default(),
        IterStep::Call => {
            *r.add(a + 3) = copy_val::<L>(&*r.add(a));
            *r.add(a + 4) = copy_val::<L>(&*r.add(a + 1));
            *r.add(a + 5) = copy_val::<L>(&*r.add(a + 2));
            th.top = base + a + 6;
        }
    }
    Ok(step)
}

/// Numeric `for` operands that are not all numbers: each converted through
/// [`Lang::for_coerce`] (and written back), in the order initial value, limit, step; the first
/// that does not convert raises [`VmError::ForLoop`].
#[cold]
#[inline(never)]
pub(super) fn for_coerce<L: Lang>(lang: &mut L, regs: &mut [L::Value]) -> Result<(f64, f64, f64), L::Value> {
    use super::lang::ForPart;
    let mut out = [0.0; 3];
    for (i, part) in [(2, ForPart::Initial), (0, ForPart::Limit), (1, ForPart::Step)] {
        out[i] = match num_or_int::<L>(&regs[i]) {
            Some(n) => n,
            None => match lang.for_coerce(&regs[i]) {
                Some(n) => {
                    regs[i] = L::from_num(n);
                    n
                }
                None => {
                    let v = regs[i].clone();
                    return Err(lang.vm_error(VmError::ForLoop(part, &v)));
                }
            },
        };
    }
    Ok((out[0], out[1], out[2]))
}

/// The numeric `for` operands `(limit, step, index)` as floats, without coercion.
#[inline(always)]
pub(super) fn for_nums<L: Lang>(r: &[L::Value]) -> Option<(f64, f64, f64)> {
    match (num_or_int::<L>(&r[0]), num_or_int::<L>(&r[1]), num_or_int::<L>(&r[2])) {
        (Some(l), Some(s), Some(i)) => Some((l, s, i)),
        _ => None,
    }
}
