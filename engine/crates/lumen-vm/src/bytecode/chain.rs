//! The frequent ops as functions that jump from one to the next, in front of the dispatch loop.
//!
//! In one large `match` the compiler has to keep the loop's state in the same places over every
//! arm, so that even a register move pays for spills the slow arms need. Here every op is a
//! function of its own with the state in its argument registers, and it ends in a call of the next
//! op's function, which the compiler turns into a jump: nothing is saved, and nothing returns.
//!
//! A handler does its op only when that takes a few instructions. Otherwise it returns having
//! changed nothing (or nothing that doing the op again would not do), and the loop in `run` does
//! the op in full. The loop also has every op of its own, so the semantics are those of its arms.
//!
//! The jumps are an optimization of calls in tail position. Where the compiler may not make it
//! (without optimization, on a target without such jumps), and with debug assertions on, a handler
//! returns to the loop after one op instead; tests then run both versions of every op.

use std::cell::Cell;
use std::ptr;

use super::insn::{a_of, b_of, c_of, d_of, e_of, op_of};
use super::jit::{self, FB_NUM, FB_OTHER};
use super::op::{ArithOp, CmpOp, Op, CMP_NEGATE, EXT_BASE};
use super::run::{enter, math, pop_return};
use super::lang::{ExtCtx, ExtFlow, IcFront, VmError};
use super::step::{self, clear_frame, clear_values};
use super::thread::Thread;
use super::{Callee, Closure, Insn, Lang, NativeCall, Proto};
use crate::exec::IcSlot;

/// The instruction of the innermost frame that a handler left to the loop. Null when something else
/// is due, which [`Thread::left`] says. One word, and not a pair with the registers: the compiler
/// makes jumps of the calls only then.
type Next = *const u32;

/// What the loop has to do after a handler that left without a place.
pub(super) enum Left<V> {
    /// Throw at instruction `.1`, the frame's pc saved.
    Throw(V, usize),
    /// Run the native code of the frame just entered.
    Native,
    /// The backward jump just taken (the frame's pc saved) is due a look by the tiers.
    Backedge,
    /// It is due a poll only.
    Poll,
    /// Go on as an extension instruction said, the frame's pc saved past it. Neither `Next` nor
    /// `Jump`.
    Ext(ExtFlow<V>),
}

/// The innermost frame's code, in the thread while its loop runs.
pub(super) struct Cur<L: Lang> {
    closure: *const Closure<L>,
    code: *const u32,
    /// What the caches of its fields hold (see [`IcPages::fronts`](crate::exec::IcPages)).
    fronts: *const Cell<IcFront<L>>,
    /// The kind feedback of each code word ([`Lang::KIND_FEEDBACK`]); null while the code is far
    /// from being compiled, which is when nothing is recorded.
    kinds: *const Cell<u8>,
}

impl<L: Lang> Clone for Cur<L> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<L: Lang> Copy for Cur<L> {}

impl<L: Lang> Default for Cur<L> {
    fn default() -> Self {
        Cur { closure: ptr::null(), code: ptr::null(), fronts: ptr::null(), kinds: ptr::null() }
    }
}

impl<L: Lang> Cur<L> {
    /// # Safety
    /// `closure` is alive.
    #[inline(always)]
    pub(super) unsafe fn of(closure: *const Closure<L>) -> Cur<L> {
        let p: &Proto<L> = &(*closure).proto;
        let from = jit::feedback_from();
        let kinds = if (p.tier.calls.get() >= from) | (p.tier.ticks.get() >= from) {
            p.jit.kinds().as_ptr()
        } else {
            ptr::null()
        };
        Cur { closure, code: p.code.as_ptr(), fronts: p.ics.fronts().as_ptr(), kinds }
    }

    #[inline(always)]
    unsafe fn proto<'a>(&self) -> &'a Proto<L> {
        &(*self.closure).proto
    }
}

/// Of the Rust ABI, as `extern "C-unwind"` functions guard against unwinding where panics abort, and
/// a call with such a guard is no jump.
type Handler<L> = unsafe fn(
    ip: *const u32,
    regs: *mut <L as Lang>::Value,
    w: u32,
    consts: *const <L as Lang>::Value,
    th: *mut Thread<L>,
    lang: *mut L,
) -> Next;

/// Whether handlers jump on.
const JUMPS: bool = cfg!(all(not(debug_assertions), any(target_arch = "x86_64", target_arch = "aarch64")));

/// Run handlers from the instruction at `ip` on, as far as they get.
///
/// # Safety
/// As in the loop, whose state this is; [`Thread::cur`] is that of the innermost frame.
#[inline(always)]
pub(super) unsafe fn go<L: Lang>(
    ip: *const u32,
    regs: *mut L::Value,
    consts: *const L::Value,
    th: &mut Thread<L>,
    lang: &mut L,
) -> Next {
    let w = *ip;
    Table::<L>::OPS[op_of(w) as usize](ip, regs, w, consts, th, lang)
}

/// The handlers. SAFETY (all of them): as for the loop's arms, see `run::dispatch_loop`.
macro_rules! handlers {
    ($($(#[$m:meta])* fn $name:ident $(<$(const $c:ident: $t:ty),+>)? ($ip:ident, $regs:ident, $w:ident, $k:ident, $th:ident, $lang:ident) $body:block)*) => {$(
        $(#[$m])*
        #[allow(unused_variables)]
        unsafe fn $name<L: Lang $($(, const $c: $t)+)?>(
            $ip: *const u32,
            $regs: *mut L::Value,
            $w: u32,
            $k: *const L::Value,
            $th: *mut Thread<L>,
            $lang: *mut L,
        ) -> Next $body
    )*};
}

/// Go on with the instruction at `$ip`.
macro_rules! next {
    ($ip:expr, $regs:expr, $k:expr, $th:expr, $lang:expr) => {{
        let (ip, regs) = ($ip, $regs);
        if JUMPS {
            let w = *ip;
            return Table::<L>::OPS[op_of(w) as usize](ip, regs, w, $k, $th, $lang);
        }
        return ip;
    }};
}

/// Leave the instruction at `$ip` to the loop.
macro_rules! leave {
    ($ip:expr) => {
        return $ip
    };
}

/// Leave with something due.
macro_rules! due {
    ($th:expr, $what:expr) => {{
        (*$th).left = Some($what);
        return ptr::null();
    }};
}

const EQ: u8 = CmpOp::Eq as u8;
const NE: u8 = CmpOp::Ne as u8;
const LT: u8 = CmpOp::Lt as u8;
const LE: u8 = CmpOp::Le as u8;
const GT: u8 = CmpOp::Gt as u8;
const GE: u8 = CmpOp::Ge as u8;

const fn cmp(op: u8) -> CmpOp {
    match op {
        EQ => CmpOp::Eq,
        NE => CmpOp::Ne,
        LT => CmpOp::Lt,
        LE => CmpOp::Le,
        GT => CmpOp::Gt,
        _ => CmpOp::Ge,
    }
}

const ADD: u8 = ArithOp::Add as u8;
const SUB: u8 = ArithOp::Sub as u8;
const MUL: u8 = ArithOp::Mul as u8;
const DIV: u8 = ArithOp::Div as u8;

const fn arith(op: u8) -> ArithOp {
    match op {
        ADD => ArithOp::Add,
        SUB => ArithOp::Sub,
        MUL => ArithOp::Mul,
        _ => ArithOp::Div,
    }
}

/// `x op y` in a few instructions.
#[inline(always)]
fn compare<L: Lang>(op: CmpOp, x: &L::Value, y: &L::Value) -> Option<bool> {
    if let (Some(p), Some(q)) = (L::num(x), L::num(y)) {
        return Some(op.num(p, q));
    }
    match op {
        CmpOp::Eq => L::eq_quick(x, y),
        CmpOp::Ne => L::eq_quick(x, y).map(|t| !t),
        _ => None,
    }
}

/// The name cache's index and the length of the field instruction `w` at `ip` (see `keyic!` in
/// `run`).
#[inline(always)]
unsafe fn field_site(ip: *const u32, w: u32) -> (usize, usize) {
    if c_of(w) == 0 {
        ((*ip.add(1) >> 16) as usize, 2)
    } else {
        (*ip.add(2) as usize, 3)
    }
}

/// Record that the instruction whose last word is at `last` produced `v`.
#[inline(always)]
unsafe fn note_kind<L: Lang>(th: *mut Thread<L>, last: *const u32, v: *const L::Value) {
    if let (true, Some(spec), false) = (L::KIND_FEEDBACK, L::JIT, (*th).cur.kinds.is_null()) {
        let c = &*(*th).cur.kinds.add(last.offset_from((*th).cur.code) as usize);
        let bit = if *(v as *const u8) == spec.num_tag { FB_NUM } else { FB_OTHER };
        // Mostly known already, and a load alone is cheaper than the update.
        if c.get() & bit == 0 {
            c.set(c.get() | bit);
        }
    }
}

// The parts of handlers that keep something in memory of their own, which would stand in the way of a
// jump.

/// `R(A) = R(B)[R(C)]`, or `false` having changed nothing.
#[inline(never)]
unsafe fn read_index<L: Lang>(lang: *mut L, regs: *mut L::Value, w: u32) -> bool {
    let Some(v) = (*lang).get_index_fast(&*regs.add(b_of(w)), &*regs.add(c_of(w))) else { return false };
    L::put(regs.add(a_of(w)), v);
    true
}

/// `R(B)[R(C)] = R(A)`, or `false` having changed nothing.
#[inline(never)]
unsafe fn write_index<L: Lang>(lang: *mut L, regs: *mut L::Value, w: u32) -> bool {
    (*lang).set_index_fast(&*regs.add(b_of(w)), &*regs.add(c_of(w)), &*regs.add(a_of(w)))
}

enum Entered {
    /// The callee's frame is the innermost: [`Thread::cur`] and [`Thread::regs`] are its.
    Yes,
    /// The callee is not code of the loop's.
    NoClosure,
    /// [`Thread::left`] says what is due.
    Due,
}

/// [`enter`] in few steps for the call at `at` of the closure `c` in `*callee`, or `false` having
/// changed nothing.
#[inline(always)]
unsafe fn push_quick<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    c: *const Closure<L>,
    callee: *mut L::Value,
    nargs: usize,
    want: i32,
    at: usize,
) -> bool {
    let p: &Proto<L> = &(*c).proto;
    let (np, size) = (p.nparams as usize, p.max_stack as usize);
    let (regs, stack) = (callee.add(1), th.stack.ptr);
    let base = regs.offset_from(stack) as usize;
    if p.vararg
        || L::BIND_ARGS && (p.bind || nargs != np)
        || base + size > th.stack.len
        || th.frames.len == th.frames.cap
        || th.entry_budget <= 1
        || th.attention != 0
        || p.tier.entry_is_due(|| lang.jit_eager())
    {
        return false;
    }
    if nargs < np {
        // A function's locals can be among its parameters, so this is often more than a few.
        clear_frame::<L>(std::slice::from_raw_parts_mut(regs.add(nargs), np - nargs));
    }
    if !lang.enter_quick(callee, &*c, nargs, th.cur.proto(), at) {
        return false;
    }
    th.entry_budget -= 1;
    p.tier.count_entry();
    let f = th.frames.ptr.add(th.frames.len);
    (&raw mut (*f).closure).write(c);
    (&raw mut (*f).func).write(base as u32 - 1);
    (&raw mut (*f).base).write(base as u32);
    (&raw mut (*f).extent).write((base + size) as u32);
    (&raw mut (*f).pc).write(0);
    (&raw mut (*f).nvarargs).write(0);
    (&raw mut (*f).handlers).write(th.handlers.len as u32);
    (&raw mut (*f).want).write(want);
    th.frames.len += 1;
    th.cur = Cur::of(c);
    th.regs = regs;
    true
}

/// [`pop_return`] in few steps for the usual return of one value, the register `v`, to a caller
/// wanting one, or `false` having changed nothing.
#[inline(always)]
unsafe fn pop_quick<L: Lang>(lang: &mut L, th: &mut Thread<L>, regs: *mut L::Value, v: *mut L::Value) -> bool {
    let f = &*th.frames.ptr.add(th.frames.len - 1);
    if f.want != 1
        || f.func + 1 != f.base
        || f.handlers as usize != th.handlers.len
        || th.top > f.extent as usize
        || !lang.leave_quick()
    {
        return false;
    }
    let size = (f.extent - f.base) as usize;
    th.top = f.base as usize;
    th.frames.len -= 1;
    L::put(regs.sub(1), ptr::replace(v, Default::default()));
    clear_frame::<L>(std::slice::from_raw_parts_mut(regs, size));
    true
}

/// Enter the function that the call `w` at `ip` calls.
#[inline(never)]
unsafe fn enter_call<L: Lang>(ip: *const u32, regs: *mut L::Value, w: u32, th: *mut Thread<L>, lang: *mut L) -> Entered {
    let (th, lang) = (&mut *th, &mut *lang);
    let callee = regs.add(a_of(w));
    let Callee::Closure(c) = lang.callee_in(&*callee) else { return Entered::NoClosure };
    let c = c as *const Closure<L>;
    let func = callee.offset_from(th.stack.as_ptr()) as usize;
    let nargs = match b_of(w) {
        0 => th.top.saturating_sub(func + 1),
        b => b - 1,
    };
    let (p, at) = (th.cur.proto(), ip.offset_from(th.cur.code) as usize);
    th.frames.last_mut().unwrap_unchecked().pc = at as u32 + 1;
    if L::CALL_FEEDBACK && !(L::KIND_FEEDBACK && th.cur.kinds.is_null()) {
        p.jit.note_callee::<L>(at, &(*c).proto);
    }
    if L::INLINE_CALLS {
        p.note_call(at, (nargs != 0).then(|| &*callee.add(1)));
    }
    if push_quick(lang, th, c, callee, nargs, c_of(w) as i32 - 1, at) {
        return Entered::Yes;
    }
    th.left = Some(match enter(lang, th, c, func, nargs, c_of(w) as i32 - 1) {
        Ok(false) => {
            th.cur = Cur::of(c);
            th.regs = th.stack.as_mut_ptr().add(th.frames.last().unwrap_unchecked().base as usize);
            return Entered::Yes;
        }
        Ok(true) => Left::Native,
        Err(e) => Left::Throw(e, at),
    });
    Entered::Due
}

/// Make the call `w` at `ip` of a function of the language's own, or `false` having changed nothing.
#[inline(never)]
unsafe fn make_native_call<L: Lang>(ip: *const u32, regs: *mut L::Value, w: u32, th: *mut Thread<L>, lang: *mut L) -> bool {
    let (th, lang) = (&mut *th, &mut *lang);
    if b_of(w) == 0 || c_of(w) != 2 {
        return false;
    }
    let callee = regs.add(a_of(w));
    let (func, nargs) = (callee.offset_from(th.stack.as_ptr()) as usize, b_of(w) - 1);
    let at = ip.offset_from(th.cur.code) as usize;
    th.frames.last_mut().unwrap_unchecked().pc = at as u32 + 1;
    if L::MATH && math(lang, th, th.cur.proto(), at, func, nargs, 1) {
        return true;
    }
    (th.floor, th.top) = (func + 1, func + 1 + nargs);
    if !lang.call_quick(th, NativeCall { func, nargs }) {
        return false;
    }
    th.top = func + 1;
    // `call_quick` runs no code of the language, so the stack is where it was.
    clear_values::<L>(std::slice::from_raw_parts_mut(callee.add(1), nargs));
    true
}

/// Leave the innermost frame by the return `w`: [`Thread::cur`] and [`Thread::regs`] become its
/// caller's, which goes on at the instruction given.
#[inline(never)]
unsafe fn return_to_caller<L: Lang>(regs: *mut L::Value, w: u32, th: *mut Thread<L>, lang: *mut L) -> *const u32 {
    let (th, lang) = (&mut *th, &mut *lang);
    if b_of(w) != 2 || !pop_quick(lang, th, regs, regs.add(a_of(w))) {
        let src = regs.add(a_of(w)).offset_from(th.stack.as_ptr()) as usize;
        let n = match b_of(w) {
            0 => th.top.saturating_sub(src),
            b => b - 1,
        };
        pop_return(lang, th, src, n);
    }
    let f = th.frames.last().unwrap_unchecked();
    th.cur = Cur::of(f.closure);
    th.regs = th.stack.as_mut_ptr().add(f.base as usize);
    th.cur.code.add(f.pc as usize)
}

/// Go on in the frame that a field instruction or a call pushed, or run its native code (`native`).
#[inline(always)]
unsafe fn entered<L: Lang>(th: &mut Thread<L>, native: bool) -> *const u32 {
    if native {
        th.left = Some(Left::Native);
        return ptr::null();
    }
    let f = th.frames.last().unwrap_unchecked();
    th.cur = Cur::of(f.closure);
    th.regs = th.stack.as_mut_ptr().add(f.base as usize);
    th.cur.code
}

/// Leave with an exception that the instruction at `at` threw.
#[cold]
unsafe fn thrown<L: Lang>(th: &mut Thread<L>, e: L::Value, at: usize) -> *const u32 {
    th.frames.last_mut().unwrap_unchecked().pc = at as u32 + 1;
    th.left = Some(Left::Throw(e, at));
    ptr::null()
}

/// The field read `w` at `ip` in full: where to go on, with [`Thread::cur`] and [`Thread::regs`] up
/// to date, or null when something is due.
#[inline(never)]
unsafe fn read_field<L: Lang>(ip: *const u32, mut regs: *mut L::Value, w: u32, th: *mut Thread<L>, lang: *mut L) -> *const u32 {
    let (th, lang) = (&mut *th, &mut *lang);
    let (site, len) = field_site(ip, w);
    let name = if len == 2 { *ip.add(1) & 0xffff } else { *ip.add(1) };
    let p = th.cur.proto();
    let (name, ic) = (p.consts.get_unchecked(name as usize), p.ic(site));
    let front = th.cur.fronts.add(site);
    let at = ip.offset_from(th.cur.code) as usize;
    if !lang.field_ways(regs.add(b_of(w)), name, ic, regs.add(a_of(w))) {
        match step::get_field_or_call(lang, th, &mut regs, a_of(w), b_of(w), name, ic, || at + len) {
            Ok(step::FieldFlow::Done) => {}
            Ok(step::FieldFlow::Entered(native)) => return entered(th, native),
            Err(e) => return thrown(th, e, at),
        }
    }
    (*front).set(ic.get().front());
    note_kind::<L>(th, ip.add(len - 1), regs.add(a_of(w)));
    th.regs = regs;
    ip.add(len)
}

/// The extension instruction `w` at `ip` in full, as [`read_field`].
#[inline(never)]
unsafe fn run_ext<L: Lang>(ip: *const u32, w: u32, th: *mut Thread<L>, lang: *mut L) -> *const u32 {
    let (th, lang) = (&mut *th, &mut *lang);
    // The closure stays where it is while its frame is on the stack.
    let (closure, code) = (&*th.cur.closure, th.cur.code);
    let at = ip.offset_from(code) as usize;
    let insn = ext_insn::<L>(ip, w);
    let after = at + insn.len as usize;
    let f = th.frames.last_mut().unwrap_unchecked();
    f.pc = after as u32;
    let base = f.base as usize;
    step::frame_entry(th);
    let to = match lang.ext(th, ExtCtx { proto: &closure.proto, closure, base, pc: at, insn }) {
        Ok(ExtFlow::Next) => after,
        Ok(ExtFlow::Jump(to)) if closure.proto.is_start(to) => to,
        Ok(ExtFlow::Jump(_)) => {
            let e = lang.vm_error(VmError::BadOp(op_of(w)));
            return thrown(th, e, at);
        }
        Ok(flow) => {
            th.left = Some(Left::Ext(flow));
            return ptr::null();
        }
        Err(e) => return thrown(th, e, at),
    };
    th.regs = th.stack.as_mut_ptr().add(base);
    code.add(to)
}

/// The extension instruction `w` at `ip`.
#[inline(always)]
unsafe fn ext_insn<L: Lang>(ip: *const u32, w: u32) -> Insn {
    let len = L::ext_len(op_of(w), w).max(1);
    Insn {
        word: w,
        aux: if len > 1 { *ip.add(1) } else { 0 },
        aux2: if len > 2 { *ip.add(2) } else { 0 },
        len: len as u8,
    }
}

handlers! {
    fn exit(ip, regs, w, k, th, lang) {
        leave!(ip)
    }

    fn mov(ip, regs, w, k, th, lang) {
        if !L::copy_quick(regs.add(a_of(w)), regs.add(b_of(w))) {
            leave!(ip);
        }
        next!(ip.add(1), regs, k, th, lang)
    }

    fn load_k(ip, regs, w, k, th, lang) {
        if !L::copy_quick(regs.add(a_of(w)), k.add((w >> 16) as usize)) {
            leave!(ip);
        }
        next!(ip.add(1), regs, k, th, lang)
    }

    fn load_nil(ip, regs, w, k, th, lang) {
        for i in a_of(w)..=a_of(w) + b_of(w) {
            if !L::release_quick(regs.add(i)) {
                leave!(ip);
            }
            ptr::write(regs.add(i), L::Value::default());
        }
        next!(ip.add(1), regs, k, th, lang)
    }

    fn load_bool(ip, regs, w, k, th, lang) {
        let dst = regs.add(a_of(w));
        if !L::release_quick(dst) {
            leave!(ip);
        }
        L::write_bool(dst, b_of(w) != 0);
        next!(ip.add(1 + c_of(w)), regs, k, th, lang)
    }

    fn load_int(ip, regs, w, k, th, lang) {
        let dst = regs.add(a_of(w));
        if L::HAS_INT || !L::release_quick(dst) {
            leave!(ip);
        }
        L::write_num(dst, d_of(w) as f64);
        next!(ip.add(1), regs, k, th, lang)
    }

    fn jump(ip, regs, w, k, th, lang) {
        next!(ip.offset(1 + d_of(w)), regs, k, th, lang)
    }

    fn jump_x(ip, regs, w, k, th, lang) {
        next!(ip.offset(1 + e_of(w)), regs, k, th, lang)
    }

    fn jump_back(ip, regs, w, k, th, lang) {
        let to = ip.offset(1 + d_of(w));
        let cur = &(*th).cur;
        let due = cur.proto().tier.backedge_due(|| L::JIT.is_some() && (*lang).jit_eager());
        if due || (*th).attention != 0 {
            (*th).frames.last_mut().unwrap_unchecked().pc = to.offset_from(cur.code) as u32;
            due!(th, if due { Left::Backedge } else { Left::Poll });
        }
        next!(to, regs, k, th, lang)
    }

    fn jump_if<const WHEN: bool>(ip, regs, w, k, th, lang) {
        let Some(t) = L::truthy_quick(&*regs.add(a_of(w))) else { leave!(ip) };
        next!(ip.offset(1 + if t == WHEN { d_of(w) } else { 0 }), regs, k, th, lang)
    }

    fn not(ip, regs, w, k, th, lang) {
        let Some(t) = L::truthy_quick(&*regs.add(b_of(w))) else { leave!(ip) };
        let dst = regs.add(a_of(w));
        if !L::release_quick(dst) {
            leave!(ip);
        }
        L::write_bool(dst, !t);
        next!(ip.add(1), regs, k, th, lang)
    }

    fn jump_cmp<const OP: u8>(ip, regs, w, k, th, lang) {
        let aux = *ip.add(1);
        let Some(t) = compare::<L>(cmp(OP), &*regs.add(a_of(w)), &*regs.add((aux & 0xff) as usize)) else {
            return jump_cmp_full::<L, OP>(ip, regs, w, k, th, lang);
        };
        next!(ip.offset(2 + if t != (aux & CMP_NEGATE != 0) { d_of(w) } else { 0 }), regs, k, th, lang)
    }

    /// [`jump_cmp`] of what takes a call to compare, such as strings.
    #[inline(never)]
    fn jump_cmp_full<const OP: u8>(ip, regs, w, k, th, lang) {
        let aux = *ip.add(1);
        let Some(t) = L::compare_fast(cmp(OP), &*regs.add(a_of(w)), &*regs.add((aux & 0xff) as usize)) else {
            leave!(ip)
        };
        next!(ip.offset(2 + if t != (aux & CMP_NEGATE != 0) { d_of(w) } else { 0 }), regs, k, th, lang)
    }

    fn compare_to<const OP: u8>(ip, regs, w, k, th, lang) {
        let Some(t) = compare::<L>(cmp(OP), &*regs.add(b_of(w)), &*regs.add(c_of(w))) else {
            return compare_to_full::<L, OP>(ip, regs, w, k, th, lang);
        };
        let dst = regs.add(a_of(w));
        if !L::release_quick(dst) {
            leave!(ip);
        }
        L::write_bool(dst, t);
        next!(ip.add(1), regs, k, th, lang)
    }

    #[inline(never)]
    fn compare_to_full<const OP: u8>(ip, regs, w, k, th, lang) {
        let Some(t) = L::compare_fast(cmp(OP), &*regs.add(b_of(w)), &*regs.add(c_of(w))) else { leave!(ip) };
        L::put_bool(regs.add(a_of(w)), t);
        next!(ip.add(1), regs, k, th, lang)
    }

    fn arith_on<const OP: u8, const K: bool>(ip, regs, w, k, th, lang) {
        let y = if K { k.add(c_of(w)) } else { regs.add(c_of(w)) as *const L::Value };
        let (Some(x), Some(y)) = (L::num(&*regs.add(b_of(w))), L::num(&*y)) else { leave!(ip) };
        let Some(z) = L::arith_num(arith(OP), x, y) else { leave!(ip) };
        let dst = regs.add(a_of(w));
        if !L::release_quick(dst) {
            leave!(ip);
        }
        L::write_num(dst, z);
        next!(ip.add(1), regs, k, th, lang)
    }

    fn get_field(ip, regs, w, k, th, lang) {
        let (site, len) = field_site(ip, w);
        let dst = regs.add(a_of(w));
        if !L::field_quick(regs.add(b_of(w)), (*(*th).cur.fronts.add(site)).get(), dst) {
            return get_field_full::<L>(ip, regs, w, k, th, lang);
        }
        note_kind::<L>(th, ip.add(len - 1), dst);
        next!(ip.add(len), regs, k, th, lang)
    }

    #[inline(never)]
    fn get_field_full(ip, regs, w, k, th, lang) {
        let to = read_field(ip, regs, w, th, lang);
        if to.is_null() {
            return to;
        }
        next!(to, (*th).regs, (*th).cur.proto().consts.as_ptr(), th, lang)
    }

    fn set_field(ip, regs, w, k, th, lang) {
        let (site, len) = field_site(ip, w);
        if !L::set_field_quick(&*regs.add(b_of(w)), regs.add(a_of(w)), (*(*th).cur.fronts.add(site)).get()) {
            return set_field_full::<L>(ip, regs, w, k, th, lang);
        }
        next!(ip.add(len), regs, k, th, lang)
    }

    #[inline(never)]
    fn set_field_full(ip, regs, w, k, th, lang) {
        let (site, len) = field_site(ip, w);
        let ic = (*th).cur.proto().ic(site);
        let name = if len == 2 { *ip.add(1) & 0xffff } else { *ip.add(1) };
        if !(*lang).set_field_fast(&*regs.add(b_of(w)), &*k.add(name as usize), &*regs.add(a_of(w)), ic) {
            leave!(ip);
        }
        (*(*th).cur.fronts.add(site)).set(ic.get().front());
        next!(ip.add(len), regs, k, th, lang)
    }

    fn get_index(ip, regs, w, k, th, lang) {
        if !read_index(lang, regs, w) {
            leave!(ip);
        }
        note_kind::<L>(th, ip, regs.add(a_of(w)));
        next!(ip.add(1), regs, k, th, lang)
    }

    fn set_index(ip, regs, w, k, th, lang) {
        if !write_index(lang, regs, w) {
            leave!(ip);
        }
        next!(ip.add(1), regs, k, th, lang)
    }

    fn call(ip, regs, w, k, th, lang) {
        match enter_call(ip, regs, w, th, lang) {
            Entered::Yes => next!((*th).cur.code, (*th).regs, (*th).cur.proto().consts.as_ptr(), th, lang),
            Entered::NoClosure => return call_native::<L>(ip, regs, w, k, th, lang),
            Entered::Due => return ptr::null(),
        }
    }

    /// [`call`] of a function of the language's own, for one result.
    #[inline(never)]
    fn call_native(ip, regs, w, k, th, lang) {
        if !make_native_call(ip, regs, w, th, lang) {
            leave!(ip);
        }
        next!(ip.add(1), regs, k, th, lang)
    }

    fn ret(ip, regs, w, k, th, lang) {
        let t = &*th;
        if t.frames.len() == t.loop_stop as usize + 1 {
            leave!(ip);
        }
        let to = return_to_caller(regs, w, th, lang);
        next!(to, (*th).regs, (*th).cur.proto().consts.as_ptr(), th, lang)
    }

    /// An extension instruction [`Lang::ext_quick`] may take.
    fn ext_quick<const OP: u8>(ip, regs, w, k, th, lang) {
        if !(*lang).ext_quick(&*(*th).cur.closure, OP, [a_of(w), b_of(w), c_of(w)], regs) {
            return ext_leaf::<L, OP>(ip, regs, w, k, th, lang);
        }
        next!(ip.add(2), regs, k, th, lang)
    }

    /// An extension instruction [`Lang::ext_leaf`] may take.
    #[inline(never)]
    fn ext_leaf<const OP: u8>(ip, regs, w, k, th, lang) {
        let insn = ext_insn::<L>(ip, w);
        let cur = &(*th).cur;
        if !(*lang).ext_leaf(cur.proto(), ip.offset_from(cur.code) as usize, &insn, regs) {
            return ext_full::<L>(ip, regs, w, k, th, lang);
        }
        next!(ip.add(insn.len as usize), regs, k, th, lang)
    }

    /// Any extension instruction.
    #[inline(never)]
    fn ext_full(ip, regs, w, k, th, lang) {
        let to = run_ext(ip, w, th, lang);
        if to.is_null() {
            return to;
        }
        next!(to, (*th).regs, k, th, lang)
    }
}

struct Table<L>(std::marker::PhantomData<L>);

impl<L: Lang> Table<L> {
    /// The handler of every opcode.
    const OPS: &'static [Handler<L>; 256] = &Self::build();

    const fn build() -> [Handler<L>; 256] {
        let mut t: [Handler<L>; 256] = [exit::<L>; 256];
        if !L::CHAIN {
            return t;
        }
        t[Op::Move as usize] = mov::<L>;
        t[Op::LoadK as usize] = load_k::<L>;
        t[Op::LoadNil as usize] = load_nil::<L>;
        t[Op::LoadBool as usize] = load_bool::<L>;
        t[Op::LoadInt as usize] = load_int::<L>;
        t[Op::Jump as usize] = jump::<L>;
        t[Op::JumpX as usize] = jump_x::<L>;
        t[Op::JumpBack as usize] = jump_back::<L>;
        t[Op::JumpIf as usize] = jump_if::<L, true>;
        t[Op::JumpIfNot as usize] = jump_if::<L, false>;
        t[Op::Not as usize] = not::<L>;
        t[Op::JumpIfEq as usize] = jump_cmp::<L, EQ>;
        t[Op::JumpIfNe as usize] = jump_cmp::<L, NE>;
        t[Op::JumpIfLt as usize] = jump_cmp::<L, LT>;
        t[Op::JumpIfLe as usize] = jump_cmp::<L, LE>;
        t[Op::JumpIfGt as usize] = jump_cmp::<L, GT>;
        t[Op::JumpIfGe as usize] = jump_cmp::<L, GE>;
        t[Op::Eq as usize] = compare_to::<L, EQ>;
        t[Op::Ne as usize] = compare_to::<L, NE>;
        t[Op::Lt as usize] = compare_to::<L, LT>;
        t[Op::Le as usize] = compare_to::<L, LE>;
        t[Op::Gt as usize] = compare_to::<L, GT>;
        t[Op::Ge as usize] = compare_to::<L, GE>;
        t[Op::Add as usize] = arith_on::<L, ADD, false>;
        t[Op::Sub as usize] = arith_on::<L, SUB, false>;
        t[Op::Mul as usize] = arith_on::<L, MUL, false>;
        t[Op::Div as usize] = arith_on::<L, DIV, false>;
        t[Op::AddK as usize] = arith_on::<L, ADD, true>;
        t[Op::SubK as usize] = arith_on::<L, SUB, true>;
        t[Op::MulK as usize] = arith_on::<L, MUL, true>;
        t[Op::DivK as usize] = arith_on::<L, DIV, true>;
        t[Op::GetField as usize] = get_field::<L>;
        t[Op::SetField as usize] = set_field::<L>;
        t[Op::GetIndex as usize] = get_index::<L>;
        t[Op::SetIndex as usize] = set_index::<L>;
        t[Op::Call as usize] = call::<L>;
        t[Op::Return as usize] = ret::<L>;
        macro_rules! ext {
            ($($n:literal)*) => {$(
                if L::CHAIN_QUICK >> $n & 1 != 0 {
                    t[(EXT_BASE + $n) as usize] = ext_quick::<L, { EXT_BASE + $n }>;
                } else if L::CHAIN_LEAF >> $n & 1 != 0 {
                    t[(EXT_BASE + $n) as usize] = ext_leaf::<L, { EXT_BASE + $n }>;
                } else if L::CHAIN_EXT >> $n & 1 != 0 {
                    t[(EXT_BASE + $n) as usize] = ext_full::<L>;
                }
            )*};
        }
        ext!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23);
        t
    }
}
