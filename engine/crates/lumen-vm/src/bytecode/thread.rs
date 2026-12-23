//! A thread of execution: one register stack shared by all its frames (a callee's registers
//! start right after its arguments, so a call copies nothing), the call-frame stack, the handler
//! stack, and the coroutine transfer state. A coroutine is a whole parked `Thread`.

use std::ptr;

use super::jit::{self, Outcome};
use super::run::{dispatch, enter, finish_native, native, other, pop_return, ret_move, Exit};
use super::{Closure, Lang, NativeCall, NativeRet, CallOther, Callee, Proto, VmError};
use super::stack::Stack;
use super::step;
use crate::exec::{depth_ceiling, Body, Coroutine, Delivery, FramePool, Handler, Resume, Suspend};

/// Frame depth limit of a new thread.
pub const DEFAULT_MAX_DEPTH: u32 = 200_000;

/// One active call of a bytecode function.
pub struct Frame<L: Lang> {
    /// Kept alive by the value in slot `func` (or, for a tail call, the value moved there).
    pub(super) closure: *const Closure<L>,
    /// The callee's slot: results go here.
    pub(super) func: u32,
    /// Register 0.
    pub(super) base: u32,
    /// `base + max_stack`.
    pub(super) extent: u32,
    /// The next instruction while the frame is not innermost (or suspended).
    pub(super) pc: u32,
    pub(super) nvarargs: u32,
    /// The handler stack's length at entry.
    pub(super) handlers: u32,
    /// Results the caller wants (`-1`: all).
    pub(super) want: i32,
}

impl<L: Lang> Clone for Frame<L> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<L: Lang> Copy for Frame<L> {}

impl<L: Lang> Frame<L> {
    #[inline(always)]
    pub(super) fn proto<'a>(&self) -> &'a Proto<L> {
        // SAFETY: the closure lives while the frame does (see `closure`).
        unsafe { &(*self.closure).proto }
    }
}

/// A frame as stack walkers see it.
pub struct FrameInfo<'a, L: Lang> {
    pub proto: &'a Proto<L>,
    /// The function the frame runs.
    pub closure: &'a Closure<L>,
    /// The slot holding the function value.
    pub func: usize,
    /// The frame's register 0 (absolute slot).
    pub base: usize,
    /// The instruction it runs (for callers: their call instruction).
    pub pc: usize,
    /// The length of [`Thread::handler_stack`] when the frame was entered: the frame owns the
    /// handlers from this index up to the next inner frame's.
    pub handlers: usize,
}

impl<L: Lang> FrameInfo<'_, L> {
    pub fn line(&self) -> u32 {
        self.proto.line_at(self.pc)
    }
}

/// The results of a [`call`]: `n` values at slots `start..start + n`, until
/// [`Thread::pop_rets`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rets {
    pub start: usize,
    pub n: usize,
}

/// See the module docs. Every slot below `stack.len()` holds a valid value; dead slots hold
/// `Default` (cleared when a frame returns or unwinds, so refcounted objects die on time).
pub struct Thread<L: Lang> {
    pub(super) stack: Stack<L::Value>,
    /// End of the values of a multi-result op (`B == 0` / `C == 0`), and the push point of a
    /// native's results. Always `<= stack.len()`.
    pub(super) top: usize,
    /// Natives and slow hooks may not lower `top` or write below this.
    pub(super) floor: usize,
    pub(super) frames: Stack<Frame<L>>,
    pub(super) handlers: Stack<Handler>,
    /// The yielded / returned values after the first, of the last suspension or completion.
    pub(super) out: Vec<L::Value>,
    /// Extra resume values after the one in `Resume::Next`.
    pub(super) extra: Vec<L::Value>,
    /// Where resume values land: `(slot, want)`.
    pub(super) resume: Option<(usize, i32)>,
    /// Dispatch loops running on this thread.
    pub(super) nest: u32,
    pub(super) limit: u32,
    pub(super) max_depth: u32,
    pub(super) yieldable: bool,
    /// Frames of native code called directly from native code.
    pub(super) jit: jit::Slab<L>,
    /// `frames.len()` while the innermost frame's native code makes a call (0: none; see
    /// `Thread::native_caller`).
    pub(super) native_caller: u32,
    /// Poll requests (`debug::attn` bits), shared with the JIT's backedge poll.
    pub(super) attention: u32,
    /// Function entries left before the next entry safepoint (see `exec::tier::ENTRY_BUDGET`).
    pub(super) entry_budget: i32,
    /// The first frame the innermost running dispatch loop owns (frames below belong to outer
    /// loops, which hold their instruction pointers).
    pub(super) loop_stop: u32,
    /// The innermost frame's code, for the innermost running loop's handlers.
    pub(super) cur: super::chain::Cur<L>,
    /// That frame's register 0, just after a handler entered or left a frame.
    pub(super) regs: *mut L::Value,
    /// What a handler left to that loop.
    pub(super) left: Option<super::chain::Left<L::Value>>,
    pub(super) debug: super::debug::ThreadDebug,
}

impl<L: Lang> Default for Thread<L> {
    fn default() -> Self {
        Self::from_buffers(Vec::new(), Vec::new())
    }
}

impl<L: Lang> Thread<L> {
    pub fn new() -> Self {
        Self::default()
    }

    /// A thread on buffers recycled from `pool`.
    pub fn with_pool(pool: &mut FramePool<L::Value>) -> Self {
        let (stack, out) = pool.take();
        Self::from_buffers(stack, out)
    }

    fn from_buffers(stack: Vec<L::Value>, out: Vec<L::Value>) -> Self {
        Thread {
            stack: Stack::from_vec(stack),
            top: 0,
            floor: 0,
            frames: Stack::new(),
            handlers: Stack::new(),
            out,
            extra: Vec::new(),
            resume: None,
            nest: 0,
            limit: 0,
            max_depth: DEFAULT_MAX_DEPTH,
            yieldable: false,
            jit: jit::Slab::default(),
            native_caller: 0,
            attention: 0,
            entry_budget: crate::exec::tier::ENTRY_BUDGET,
            loop_stop: 0,
            cur: Default::default(),
            regs: ptr::null_mut(),
            left: None,
            debug: Default::default(),
        }
    }

    /// Give the buffers back to `pool`.
    pub fn release(self, pool: &mut FramePool<L::Value>) {
        let Thread { stack, out, .. } = self;
        pool.give(stack.into_vec(), out);
    }

    pub fn set_max_depth(&mut self, max: u32) {
        self.max_depth = max;
        self.limit = 0;
    }

    /// Whether `Yield` may suspend this thread (coroutine threads).
    pub fn set_yieldable(&mut self, on: bool) {
        self.yieldable = on;
    }

    /// Whether `Yield` may suspend this thread.
    pub fn yieldable(&self) -> bool {
        self.yieldable
    }

    /// Dispatch loops running on this thread (a yield only suspends from the outermost).
    pub fn nest(&self) -> u32 {
        self.nest
    }

    /// Active frames.
    #[inline]
    pub fn depth(&self) -> usize {
        self.frames.len()
    }

    /// Whether a dispatch loop runs on the thread.
    pub fn running(&self) -> bool {
        self.nest != 0
    }

    /// The frames, innermost first.
    pub fn frames(&self) -> impl Iterator<Item = FrameInfo<'_, L>> + '_ {
        self.frames.iter().rev().enumerate().map(move |(i, f)| FrameInfo {
            proto: f.proto(),
            // SAFETY: the closure lives while the frame does.
            closure: unsafe { &*f.closure },
            func: f.func as usize,
            base: f.base as usize,
            pc: if i == 0 && self.nest != 0 {
                f.pc as usize
            } else {
                (f.pc as usize).saturating_sub(1)
            },
            handlers: f.handlers as usize,
        })
    }

    /// The innermost frame and its caller, as [`frames`](Self::frames) gives them.
    #[inline(always)]
    pub fn top_frames(&self) -> (FrameInfo<'_, L>, Option<FrameInfo<'_, L>>) {
        let mut f = self.frames();
        (f.next().expect("a frame runs"), f.next())
    }

    /// The register stack from slot `at` on, valid until the stack grows.
    ///
    /// # Safety
    /// `at` is a slot of the stack.
    #[inline(always)]
    pub unsafe fn regs_from(&mut self, at: usize) -> *mut L::Value {
        debug_assert!(at < self.stack.len());
        self.stack.as_mut_ptr().add(at)
    }

    /// Every active handler of the thread, outermost first (each frame's are above the
    /// previous frame's; [`FrameInfo::handlers`] says where a frame's start).
    pub fn handler_stack(&self) -> &[Handler] {
        &self.handlers
    }

    /// The handler a throw would reach first: the frame owning it (0 = innermost, as in
    /// [`frames`](Self::frames)) and its index among that frame's handlers (0 = outermost).
    pub fn catcher(&self) -> Option<(usize, usize)> {
        let h = self.handlers.len().checked_sub(1)?;
        let (i, f) = self.frames.iter().rev().enumerate().find(|(_, f)| (f.handlers as usize) <= h)?;
        Some((i, h - f.handlers as usize))
    }

    #[inline(always)]
    pub(super) fn ensure(&mut self, len: usize) {
        if self.stack.len() < len {
            self.grow(len);
        }
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self, len: usize) {
        let n = len.max(self.stack.len() * 2).max(64);
        self.stack.resize_with(n, Default::default);
    }

    /// Reset the slots above the top to the default value. Called from a native, they are dead
    /// (the caller's temporaries past the call window); a collector run then no longer sees
    /// the objects they held.
    pub fn clear_above_top(&mut self) {
        self.clear(self.top, self.stack.len());
    }

    /// Slot `i` (any slot below the stack length).
    pub fn slot(&self, i: usize) -> &L::Value {
        &self.stack[i]
    }

    /// The arguments of a native call.
    pub fn args(&self, call: &NativeCall) -> &[L::Value] {
        &self.stack[call.first()..call.first() + call.nargs]
    }

    /// Argument `i` of a native call.
    pub fn arg(&self, call: &NativeCall, i: usize) -> Option<&L::Value> {
        self.args(call).get(i)
    }

    #[inline]
    pub fn top(&self) -> usize {
        self.top
    }

    /// Push a value (a native's result).
    #[inline]
    pub fn push(&mut self, v: L::Value) {
        self.ensure(self.top + 1);
        self.stack[self.top] = v;
        self.top += 1;
    }

    /// Lower (clearing the dropped slots) or raise the top. Panics below the current floor
    /// (the native's arguments or the running frame's registers).
    pub fn set_top(&mut self, n: usize) {
        assert!(n >= self.floor, "set_top below the frame floor");
        if n < self.top {
            self.clear(n, self.top);
        } else {
            self.ensure(n);
        }
        self.top = n;
    }

    /// Retarget the call in progress ([`Lang::call_other`] returning [`CallOther::Retry`]).
    pub fn set_callee(&mut self, call: &NativeCall, v: L::Value) {
        assert_eq!(call.first(), self.floor, "set_callee outside its call");
        self.stack[call.func] = v;
    }

    /// Overwrite slot `i` at or above the floor.
    pub fn set_slot(&mut self, i: usize, v: L::Value) {
        assert!(i >= self.floor, "set_slot below the frame floor");
        self.ensure(i + 1);
        self.stack[i] = v;
    }

    /// Slots `lo..hi` whatever the floor: the registers of a frame a frame hook
    /// ([`Lang::frame_enter`] / [`Lang::frame_leave`]) works on.
    pub fn window_mut(&mut self, lo: usize, hi: usize) -> &mut [L::Value] {
        self.ensure(hi);
        &mut self.stack[lo..hi]
    }

    /// The function value of the innermost frame's call and its register 0.
    pub fn frame_func_base(&self) -> Option<(usize, usize)> {
        self.frames.last().map(|f| (f.func as usize, f.base as usize))
    }

    /// Take the value of register `r` of the innermost frame, leaving the empty value: a slow
    /// hook releasing the frame's own reference to an operand it holds a copy of, so that copy
    /// is the only one (Python's `s += x` growing a string in place).
    pub fn take_reg(&mut self, r: usize) -> L::Value {
        let base = self.frames.last().expect("a frame").base as usize;
        std::mem::take(&mut self.stack[base + r])
    }

    /// The number of exception handlers the innermost frame has pushed and not popped.
    pub fn top_handlers(&self) -> usize {
        let own = self.frames.last().map_or(0, |f| f.handlers as usize);
        self.handlers.len().saturating_sub(own)
    }

    /// Re-roots the innermost frame's handler stack: keeps its `keep` outermost handlers and
    /// pushes `push` (catch pc, exception register) after them, outermost first. For a
    /// debugger moving a frame into or out of `try` blocks (Python's `f_lineno` jumps).
    pub fn reset_top_handlers(&mut self, keep: usize, push: &[(usize, usize)]) {
        let Some(f) = self.frames.last() else { return };
        let (own, base) = (f.handlers as usize, f.base as usize);
        self.handlers.truncate(own + keep.min(self.handlers.len() - own));
        for &(catch_pc, reg) in push {
            self.handlers.push(Handler { catch_pc, stack_depth: base + reg });
        }
    }

    /// Slots `i..i + n` at or above the floor, in place (an extension op working on its
    /// frame's registers). Grows the stack to cover them.
    pub fn slots_mut(&mut self, i: usize, n: usize) -> &mut [L::Value] {
        assert!(i >= self.floor, "slots_mut below the frame floor");
        self.ensure(i + n);
        &mut self.stack[i..i + n]
    }

    /// The values of a [`call`].
    pub fn rets(&self, r: Rets) -> &[L::Value] {
        &self.stack[r.start..r.start + r.n]
    }

    /// Drop the values of a [`call`].
    pub fn pop_rets(&mut self, r: Rets) {
        self.set_top(r.start);
    }

    /// The yielded or returned values after the first, of the last suspension or completion.
    pub fn out(&self) -> &[L::Value] {
        &self.out
    }

    pub fn take_out(&mut self) -> Vec<L::Value> {
        std::mem::take(&mut self.out)
    }

    /// Resume values after the first, delivered with the next `Resume::Next`.
    pub fn extra_mut(&mut self) -> &mut Vec<L::Value> {
        &mut self.extra
    }

    /// Where a reentrant call puts its window: above everything live.
    pub(super) fn call_base(&self) -> usize {
        let ext = self.frames.last().map_or(0, |f| f.extent as usize);
        self.top.max(self.floor).max(ext)
    }

    /// Set up a call of `f` as the thread's base frame without running it (a coroutine body).
    pub fn prepare(&mut self, lang: &mut L, f: L::Value, args: &[L::Value]) -> Result<(), L::Value> {
        assert!(self.frames.is_empty() && self.nest == 0, "prepare on a busy thread");
        self.ensure(1 + args.len());
        self.stack[0] = f;
        for (i, a) in args.iter().enumerate() {
            self.stack[1 + i] = a.clone();
        }
        self.top = 1 + args.len();
        let c = match L::callee(&self.stack[0]) {
            Callee::Closure(c) => c as *const Closure<L>,
            _ => {
                let f = self.stack[0].clone();
                self.set_top(0);
                return Err(lang.vm_error(VmError::NotCallable(&f)));
            }
        };
        // SAFETY: `c` is the closure in slot 0, which the frame keeps. A coroutine body starts
        // interpreted.
        unsafe { enter(lang, self, c, 0, args.len(), -1) }.map(|_| ())
    }

    /// Drop frames, handlers and values (a coroutine that will not run again).
    pub fn reset(&mut self) {
        self.frames.clear();
        self.handlers.clear();
        self.clear(0, self.stack.len());
        self.top = 0;
        self.floor = 0;
        self.resume = None;
        self.out.clear();
        self.extra.clear();
    }

    /// Clear slots `lo..hi`.
    #[inline(always)]
    pub(super) fn clear(&mut self, lo: usize, hi: usize) {
        if lo < hi {
            step::clear_values::<L>(&mut self.stack[lo..hi]);
        }
    }

    /// Pop the innermost frame, clearing its window and handlers (unwinding), after the
    /// language's [`Lang::frame_leave`].
    pub(super) fn pop_frame(&mut self, lang: &mut L) -> Frame<L> {
        if L::FRAME_HOOKS {
            lang.frame_leave(self, None);
        }
        let f = self.frames.pop().expect("frame");
        self.handlers.truncate(f.handlers as usize);
        let hi = (f.extent as usize).max(self.top.min(self.stack.len()));
        self.clear(f.func as usize, hi);
        self.top = f.func as usize;
        f
    }

    /// Write exactly `vals` (none included) at the parked suspension point, as a caller wanting
    /// the suspension's result count sees them; for [`run`] after a `Yield`. (`Resume::Next`
    /// always delivers at least one value.)
    pub fn deliver_resume(&mut self, vals: &[L::Value]) {
        let Some((dst, want)) = self.resume.take() else {
            return;
        };
        self.extra.clear();
        let n = vals.len();
        let count = if want < 0 { n } else { want as usize };
        self.ensure(dst + count.max(n));
        for i in 0..count {
            self.stack[dst + i] = vals.get(i).cloned().unwrap_or_default();
        }
        if want < 0 {
            self.top = dst + n;
        }
    }

    /// Write resume values at the parked suspension point.
    fn deliver_values(&mut self, first: L::Value) {
        let Some((dst, want)) = self.resume.take() else {
            return;
        };
        let extra = std::mem::take(&mut self.extra);
        let n = 1 + extra.len();
        let count = if want < 0 { n } else { want as usize };
        self.ensure(dst + count.max(n));
        let mut vals = std::iter::once(first).chain(extra);
        for i in 0..count {
            self.stack[dst + i] = vals.next().unwrap_or_default();
        }
        if want < 0 {
            self.top = dst + n;
        }
    }
}

/// Call `f` with `args` on `th` (from a native, a slow hook, or the embedder), running
/// bytecode callees to completion. The results stay on the thread until [`Thread::pop_rets`].
pub fn call<L: Lang>(lang: &mut L, th: &mut Thread<L>, f: L::Value, args: &[L::Value]) -> Result<Rets, L::Value> {
    let at = th.call_base();
    th.ensure(at + 1 + args.len());
    th.stack[at] = f;
    for (i, a) in args.iter().enumerate() {
        th.stack[at + 1 + i] = step::copy_val::<L>(a);
    }
    th.top = at + 1 + args.len();
    let floor = th.floor;
    let r = invoke(lang, th, at, args.len());
    th.floor = floor;
    r
}

/// [`call`] of closure `c` itself, its arguments moved in from `args`: for a language whose
/// function values do not hold a `Closure` the loop can find ([`Lang::callee`]). The callee's
/// slot holds the default value.
///
/// # Safety
/// `c` stays alive and unmoved until the call returns.
pub unsafe fn call_closure<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    c: *const Closure<L>,
    args: impl ExactSizeIterator<Item = L::Value>,
) -> Result<Rets, L::Value> {
    let nargs = args.len();
    call_closure_with(lang, th, c, nargs, |win| {
        for (w, a) in win.iter_mut().zip(args) {
            *w = a;
        }
    })
}

/// [`call_closure`] with the `nargs` arguments written in place: `fill` gets the argument
/// window, every element of which holds the default value.
///
/// # Safety
/// `c` stays alive and unmoved until the call returns.
pub unsafe fn call_closure_with<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    c: *const Closure<L>,
    nargs: usize,
    fill: impl FnOnce(&mut [L::Value]),
) -> Result<Rets, L::Value> {
    let at = th.call_base();
    th.ensure(at + 1 + nargs);
    th.stack[at] = Default::default();
    fill(&mut th.stack[at + 1..at + 1 + nargs]);
    th.top = at + 1 + nargs;
    let floor = th.floor;
    let r = (|| {
        if depth_ceiling(th.frames.len() as u32, th.max_depth).is_none() {
            return Err(lang.vm_error(VmError::StackOverflow));
        }
        let nat = enter(lang, th, c, at, nargs, -1)?;
        let stop = th.frames.len() - 1;
        th.nest += 1;
        let r = dispatch(lang, th, stop, None, nat);
        th.nest -= 1;
        match r? {
            Exit::Return(n) => Ok(Rets { start: at, n }),
            Exit::Suspend(_) => unreachable!("nested loops do not suspend"),
        }
    })();
    if r.is_err() {
        let hi = th.top.max(at + 1).min(th.stack.len());
        th.clear(at, hi);
        th.top = at;
    }
    th.floor = floor;
    r
}

/// Where the arguments of a [`call_resolved`] go on the idle thread `th`: `nargs` slots holding
/// default values, which need no drop.
///
/// # Safety
/// No frame is on `th`; the call follows, with these `nargs`.
#[inline(always)]
pub unsafe fn resolved_args<L: Lang>(th: &mut Thread<L>, nargs: usize) -> *mut L::Value {
    debug_assert!(th.frames.is_empty() && th.top == 0 && th.floor == 0);
    th.ensure(2 + nargs);
    th.stack.as_mut_ptr().add(2)
}

/// Call closure `c`, the one function value `f` holds, on an idle thread, with the receiver
/// `this` below the function value ([`Lang::CALL_RECEIVER`]) and the `nargs` arguments written
/// at [`resolved_args`]; its first result goes to `out`. The cheapest way in for a native that
/// resolved its callee: nothing is looked up and no result stays on the thread. (Arguments and
/// result go straight from slot to slot: a value passed inside a closure or a `Result` is taken
/// apart and put together again, and each reload then waits for the partial stores.)
///
/// # Safety
/// `c` is the closure [`Lang::callee`] finds in `f`; the arguments were written.
#[inline(always)]
pub unsafe fn call_resolved<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    c: *const Closure<L>,
    this: L::Value,
    f: L::Value,
    nargs: usize,
    out: &mut L::Value,
) -> Result<(), L::Value> {
    let s = th.stack.as_mut_ptr();
    s.write(this);
    s.add(1).write(f);
    th.top = 2 + nargs;
    let error = match enter(lang, th, c, 1, nargs, 1) {
        Ok(nat) => {
            th.nest += 1;
            match dispatch(lang, th, 0, None, nat) {
                Ok(_) => {
                    th.nest -= 1;
                    th.top = 0;
                    th.floor = 0;
                    *out = ptr::replace(th.stack.as_mut_ptr().add(1), Default::default());
                    return Ok(());
                }
                Err(e) => {
                    th.nest -= 1;
                    e
                }
            }
        }
        Err(e) => e,
    };
    th.clear(0, (2 + nargs).min(th.stack.len()));
    th.top = 0;
    th.floor = 0;
    Err(error)
}

/// [`call`] keeping only the first result.
pub fn call1<L: Lang>(lang: &mut L, th: &mut Thread<L>, f: L::Value, args: &[L::Value]) -> Result<L::Value, L::Value> {
    let r = call(lang, th, f, args)?;
    // Transfer the first result before releasing the rest. A counted value
    // keeps its single reference across the call boundary.
    let v = if r.n == 0 { Default::default() } else { std::mem::take(&mut th.stack[r.start]) };
    th.pop_rets(r);
    Ok(v)
}

fn invoke<L: Lang>(lang: &mut L, th: &mut Thread<L>, func: usize, mut nargs: usize) -> Result<Rets, L::Value> {
    let fail = |th: &mut Thread<L>, e: L::Value| {
        let hi = th.top.max(func + 1).min(th.stack.len());
        th.clear(func, hi);
        th.top = func;
        Err(e)
    };
    loop {
        match lang.callee_in(&th.stack[func]) {
            Callee::Closure(c) => {
                let c = c as *const Closure<L>;
                if depth_ceiling(th.frames.len() as u32, th.max_depth).is_none() {
                    let e = lang.vm_error(VmError::StackOverflow);
                    return fail(th, e);
                }
                // SAFETY: slot `func` holds the closure.
                let nat = match unsafe { enter(lang, th, c, func, nargs, -1) } {
                    Ok(nat) => nat,
                    Err(e) => return fail(th, e),
                };
                let stop = th.frames.len() - 1;
                th.nest += 1;
                let r = dispatch(lang, th, stop, None, nat);
                th.nest -= 1;
                return match r? {
                    Exit::Return(n) => Ok(Rets { start: func, n }),
                    Exit::Suspend(_) => unreachable!("nested loops do not suspend"),
                };
            }
            Callee::Native => {
                th.floor = func + 1;
                th.top = func + 1 + nargs;
                match lang.call_native(th, NativeCall { func, nargs }) {
                    Ok(NativeRet::Return(n)) => return Ok(native_rets(th, func, n)),
                    Ok(NativeRet::Yield(_)) => {
                        let e = lang.vm_error(VmError::YieldOutside);
                        return fail(th, e);
                    }
                    Err(e) => return fail(th, e),
                }
            }
            Callee::Other => {
                th.floor = func + 1;
                th.top = func + 1 + nargs;
                match lang.call_other(th, NativeCall { func, nargs }) {
                    Ok(CallOther::Return(n)) => return Ok(native_rets(th, func, n)),
                    Ok(CallOther::Retry { nargs: n }) => nargs = n,
                    Err(e) => return fail(th, e),
                }
            }
        }
    }
}

/// The call of the value in slot `func` with `nargs` arguments as the dispatch loop's `Call`
/// makes it (`want` results placed at `func`, `-1`: all, setting the top), but running a
/// bytecode callee in a nested loop: native code's calls. The error says whether the call
/// itself raised it (a native, an uncallable value, overflow) rather than a bytecode callee.
pub(super) fn call_at<L: Lang>(
    lang: &mut L,
    th: &mut Thread<L>,
    func: usize,
    mut nargs: usize,
    want: i32,
) -> Result<(), (L::Value, bool)> {
    loop {
        match lang.callee_in(&th.stack[func]) {
            Callee::Closure(c) => {
                let c = c as *const Closure<L>;
                // SAFETY: slot `func` holds the closure.
                let nat = unsafe { enter(lang, th, c, func, nargs, want) }.map_err(|e| (e, true))?;
                let stop = th.frames.len() - 1;
                let mut pending = None;
                if nat {
                    // Run the callee's native code here; the dispatch loop only finishes what it
                    // leaves (a resume exit or a throw). It runs as a nested loop: natives it calls
                    // may not suspend the thread.
                    th.nest += 1;
                    let out = jit::run(lang, th, 0);
                    th.nest -= 1;
                    match out {
                        Outcome::Return(src, n) => {
                            // SAFETY: the callee frame is innermost; its results are in the stack.
                            let (f, count) = unsafe { pop_return(lang, th, src, n) };
                            th.top = f.func as usize + count;
                            return Ok(());
                        }
                        Outcome::Returned(func, count) => {
                            th.top = func + count;
                            return Ok(());
                        }
                        Outcome::Resume => {}
                        Outcome::Throw(e, at, raised) => pending = Some((e, at, raised)),
                        Outcome::Suspend(_) => unreachable!("nested native code does not suspend"),
                    }
                }
                th.nest += 1;
                let r = dispatch(lang, th, stop, pending, false);
                th.nest -= 1;
                return match r {
                    Ok(Exit::Return(_)) => Ok(()),
                    Ok(Exit::Suspend(_)) => unreachable!("nested loops do not suspend"),
                    Err(e) => Err((e, false)),
                };
            }
            Callee::Native => match native(lang, th, func, nargs) {
                Ok(NativeRet::Return(n)) => {
                    // SAFETY: the native's results are the top `n` slots.
                    unsafe { finish_native(th, func, n, want) };
                    return Ok(());
                }
                Ok(NativeRet::Yield(_)) => return Err((lang.vm_error(VmError::YieldOutside), true)),
                Err(e) => return Err((e, true)),
            },
            Callee::Other => match other(lang, th, func, nargs) {
                Ok(CallOther::Return(n)) => {
                    // SAFETY: as above.
                    unsafe { finish_native(th, func, n, want) };
                    return Ok(());
                }
                Ok(CallOther::Retry { nargs: n }) => nargs = n,
                Err(e) => return Err((e, true)),
            },
        }
    }
}

fn native_rets<L: Lang>(th: &mut Thread<L>, func: usize, n: usize) -> Rets {
    let top = th.top;
    let n = n.min(top - func);
    // SAFETY: `top - n..top` and `func..` are in the stack.
    unsafe { ret_move(th, top - n, n, func, -1, top) };
    th.top = func + n;
    Rets { start: func, n }
}

/// Run a parked thread (a coroutine resume) until its base frame returns or it suspends.
/// `pending` is raised at the suspension point first. Panics if a loop already runs on it.
pub fn run<L: Lang>(lang: &mut L, th: &mut Thread<L>, pending: Option<L::Value>) -> Result<Exit<L::Value>, L::Value> {
    assert!(th.nest == 0 && !th.frames.is_empty(), "run on a busy or empty thread");
    th.out.clear();
    th.nest = 1;
    let pending = pending.map(|e| {
        let pc = th.frames.last().map_or(0, |f| (f.pc as usize).saturating_sub(1));
        (e, pc, true)
    });
    let r = dispatch(lang, th, 0, pending, false);
    th.nest = 0;
    r
}

/// A coroutine over `f(args...)`: a yieldable thread from the language's frame pool.
pub fn coroutine<L: Lang>(lang: &mut L, f: L::Value, args: &[L::Value]) -> Result<Coroutine<Thread<L>>, L::Value> {
    let mut th = match lang.frame_pool() {
        Some(p) => Thread::with_pool(p),
        None => Thread::new(),
    };
    th.yieldable = true;
    th.prepare(lang, f, args)?;
    Ok(Coroutine::new(th))
}

impl<L: Lang> Body<L, L::Value> for Thread<L> {
    fn deliver(&mut self, signal: Resume<L::Value>) -> Delivery<L::Value> {
        match signal {
            Resume::Next(v) => {
                self.deliver_values(v);
                Delivery::Run {
                    pending_throw: None,
                }
            }
            Resume::Throw(e) => {
                self.resume = None;
                self.extra.clear();
                Delivery::Run {
                    pending_throw: Some(e),
                }
            }
            Resume::Return(v) => Delivery::Finish(Suspend::Done(v)),
        }
    }

    fn run(&mut self, host: &mut L, pending_throw: Option<L::Value>) -> Suspend<L::Value> {
        match run(host, self, pending_throw) {
            Ok(Exit::Return(n)) => {
                let start = self.top - n;
                let mut vals = self.stack[start..self.top].iter_mut().map(std::mem::take);
                let first = vals.next().unwrap_or_default();
                self.out.extend(vals);
                self.top = start;
                Suspend::Done(first)
            }
            Ok(Exit::Suspend(s)) => s,
            Err(e) => Suspend::Throw(e),
        }
    }

    fn release(mut self, host: &mut L) {
        self.reset();
        if let Some(p) = host.frame_pool() {
            self.release(p);
        }
    }
}
