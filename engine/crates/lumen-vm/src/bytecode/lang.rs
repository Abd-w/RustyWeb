//! The `Lang` trait: everything the shared dispatch loop asks of a language.
//!
//! Hooks come in two kinds. **Fast hooks** (`*_fast`, the number accessors, `truthy`) take
//! borrowed operands and no thread: they cannot call back into the VM, and the loop calls them
//! inline (implement them `#[inline]`). **Slow hooks** (`*_slow`, `concat`, the call and
//! iteration hooks) take the thread and owned operands: they may run language code
//! (metamethods, dunders) through [`call`](super::call). The loop calls slow hooks from
//! `#[cold]` paths and reloads its register view after each.
//!
//! A hook that gets the thread may push values and make reentrant calls above the running frame.
//! Extension ops and the iteration hooks may also write the frame's registers
//! ([`Thread::set_slot`] at or above `base`); nothing may write below them.

use std::cell::Cell;

use super::jit::{ElemSpec, EntryReg, EqSpec, ExtJit, FrameLeaves, IcFieldSpec, JitMode, JitSpec, SlotSpec, TableSpec, CALL_WORDS};
use super::op::{ArithOp, CmpOp, Op};
use super::{Closure, FoldUses, Insn, MathCall, Moved, Operand, Proto, Storage, Thread};
use crate::exec::{IcSlot, Suspend};
use crate::value::VmValue;

/// What the interpreter keeps of a site's first way.
pub type IcFront<L> = <<L as Lang>::Ic as IcSlot>::Front;

/// A call into a native (or a not-directly-callable value): the callee is at slot `func` of the
/// thread, its `nargs` arguments follow it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeCall {
    pub func: usize,
    pub nargs: usize,
}

impl NativeCall {
    /// The slot of argument 0.
    #[inline]
    pub fn first(&self) -> usize {
        self.func + 1
    }
}

/// How a native call ended. Its values are the top `n` slots of the thread (pushed with
/// [`Thread::push`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeRet {
    /// Returned `n` values.
    Return(usize),
    /// Suspend the coroutine yielding `n` values (Luau's `coroutine.yield`). The resume values
    /// become the call's results.
    Yield(usize),
}

/// [`Lang::call_other`]: how a call to a value that is neither a closure nor a native went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallOther {
    /// Handled like a native: `n` values on top of the thread.
    Return(usize),
    /// The language rewrote the call window (e.g. `__call`: the metamethod into `func`, the
    /// object inserted as argument 0); call again with `nargs` arguments.
    Retry { nargs: usize },
}

/// [`Lang::frame_enter`]: the call a frame was pushed for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameEntry {
    /// The slot of the function value.
    pub func: usize,
    /// The frame's register 0.
    pub base: usize,
    /// Arguments passed (at `base..`; missing parameters already hold the empty value).
    pub nargs: usize,
}

/// [`Lang::callee`]: what kind of function a value is.
pub enum Callee<'a, L: Lang> {
    /// A bytecode function: the loop pushes a frame and keeps running in it.
    Closure(&'a Closure<L>),
    /// A native: [`Lang::call_native`].
    Native,
    /// Anything else: [`Lang::call_other`].
    Other,
}

/// [`Lang::iter_next`]: one step of a generic `for`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IterStep {
    /// The loop variables were written.
    Values,
    /// The iteration is over.
    Done,
    /// No fast path: call the generator `R(A)(R(A+1), R(A+2))`.
    Call,
}

/// [`Lang::ext`]: how an extension op continues.
pub enum ExtFlow<V> {
    /// The next instruction.
    Next,
    /// The instruction at this pc of the same prototype (must start an instruction).
    Jump(usize),
    /// Call the value in slot `func` (at or above the frame's extent, or the frame's own
    /// registers from there up) with the `nargs` arguments after it, its first result going to
    /// register `dst`, then the next instruction.
    Call { func: usize, nargs: usize, dst: u8 },
    /// Suspend the coroutine (`Yield` / `Await`); the resume values land in registers
    /// `dst..` (`want` of them, or all with `want < 0`).
    Suspend { s: Suspend<V>, dst: u8, want: i32 },
}

/// Where an extension op runs.
pub struct ExtCtx<'a, L: Lang> {
    pub proto: &'a Proto<L>,
    pub closure: &'a Closure<L>,
    /// The frame's register 0 (absolute slot).
    pub base: usize,
    /// The instruction's pc.
    pub pc: usize,
    pub insn: Insn,
}

/// Which numeric `for` operand was not a number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForPart {
    Initial,
    Limit,
    Step,
}

/// An error the loop itself raises; [`Lang::vm_error`] turns it into a thrown value.
pub enum VmError<'a, V> {
    /// Past the depth limit, or the native stack is exhausted.
    StackOverflow,
    /// Calling a value that is not callable ([`Lang::call_other`]'s default).
    NotCallable(&'a V),
    /// A numeric `for` operand is not a number.
    ForLoop(ForPart, &'a V),
    /// A yield outside a coroutine, or across a native call.
    YieldOutside,
    /// An extension opcode the language does not handle, or one that jumped out of its code.
    BadOp(u8),
}

/// Where a thrown value passes ([`Lang::throw_at`]).
pub struct Site<'a, L: Lang> {
    pub proto: &'a Proto<L>,
    /// The function the frame runs.
    pub closure: &'a Closure<L>,
    /// The instruction (for a caller: its call instruction).
    pub pc: usize,
    /// The frame's own instruction raised it (as opposed to a callee frame it passed up from).
    pub raised: bool,
}

impl<L: Lang> Site<'_, L> {
    pub fn line(&self) -> u32 {
        self.proto.line_at(self.pc)
    }
}

/// A language running on the shared loop. See the module docs for fast and slow hooks.
pub trait Lang: Sized + 'static {
    /// The value type. `Default` is the empty value (nil / None / undefined) the loop fills
    /// fresh registers and missing arguments with.
    type Value: VmValue + Clone + Default;
    /// Per-site inline-cache state.
    type Ic: IcSlot;
    /// Language data on each prototype.
    type ProtoData;

    /// Integers are a number kind of their own (Python): arithmetic and compares try
    /// [`Lang::int`] after [`Lang::num`].
    const HAS_INT: bool = false;

    // ---- numbers and truthiness ---------------------------------------------------------

    /// The float a value holds, if it is one.
    fn num(v: &Self::Value) -> Option<f64>;
    fn from_num(n: f64) -> Self::Value;
    /// The integer a value holds, if it is one (only read when [`Lang::HAS_INT`]).
    #[inline]
    fn int(v: &Self::Value) -> Option<i64> {
        let _ = v;
        None
    }
    /// `LoadInt` and integer results.
    #[inline]
    fn from_int(i: i64) -> Self::Value {
        Self::from_num(i as f64)
    }
    /// Enable specialized numeric instructions. The integer hooks must represent
    /// signed wrapping add/sub/mul and truncating division/remainder. Division by
    /// zero and MIN / -1 still go through normal arithmetic. Float32 operations
    /// round at each instruction. A boxed result must round-trip through its
    /// corresponding accessor. Unused 32-bit representations can return None.
    const TYPED_ARITH: bool = false;

    #[inline]
    fn int32(_v: &Self::Value) -> Option<i32> {
        None
    }
    #[inline]
    fn from_int32(i: i32) -> Self::Value {
        Self::from_int(i as i64)
    }
    #[inline]
    fn float32(_v: &Self::Value) -> Option<f32> {
        None
    }
    #[inline]
    fn from_float32(f: f32) -> Self::Value {
        Self::from_num(f as f64)
    }

    fn from_bool(b: bool) -> Self::Value;
    /// `*slot = Lang::from_num(n)`. A language whose value is a tag and a payload stores both at
    /// once here: the next whole read of the register waits for parts stored on their own, and
    /// the compiler takes a value apart that was built before the store.
    ///
    /// # Safety
    /// `slot` points to an initialized register.
    #[inline(always)]
    unsafe fn put_num(slot: *mut Self::Value, n: f64) {
        super::step::put::<Self>(slot, Self::from_num(n));
    }
    /// `*slot = Lang::from_bool(b)`, see [`Lang::put_num`].
    ///
    /// # Safety
    /// `slot` points to an initialized register.
    #[inline(always)]
    unsafe fn put_bool(slot: *mut Self::Value, b: bool) {
        super::step::put::<Self>(slot, Self::from_bool(b));
    }
    /// `*slot = v`. A language that counts references gives one up here without calling its drop
    /// glue when other owners remain.
    ///
    /// # Safety
    /// `slot` points to an initialized register.
    #[inline(always)]
    unsafe fn put(slot: *mut Self::Value, v: Self::Value) {
        if Self::trivial(&*slot) {
            std::ptr::write(slot, v);
        } else {
            *slot = v;
        }
    }
    /// `*dst = (*src).clone()`, for registers or constants that may be the same one.
    ///
    /// # Safety
    /// Both point to initialized values.
    #[inline(always)]
    unsafe fn copy(dst: *mut Self::Value, src: *const Self::Value) {
        let v = if Self::trivial(&*src) {
            // A trivial value clones by copying its bits.
            std::ptr::read(src)
        } else {
            (*src).clone()
        };
        Self::put(dst, v);
    }
    /// `v` has no drop glue and clones as a bit copy (nil, booleans, numbers): the loop then
    /// overwrites and copies it without the per-tag drop and clone code.
    #[inline(always)]
    fn trivial(v: &Self::Value) -> bool {
        let _ = v;
        false
    }
    /// The value that ends a generic `for`.
    fn is_nil(v: &Self::Value) -> bool;

    /// Float arithmetic; `None` defers to [`Lang::arith_slow`]. The default is Lua's (floor
    /// division and floored modulo).
    #[inline(always)]
    fn arith_num(op: ArithOp, a: f64, b: f64) -> Option<f64> {
        Some(match op {
            ArithOp::Add => a + b,
            ArithOp::Sub => a - b,
            ArithOp::Mul => a * b,
            ArithOp::Div => a / b,
            ArithOp::IDiv => (a / b).floor(),
            ArithOp::Mod => {
                if b.is_infinite() && a.is_finite() {
                    if (a >= 0.0) == (b > 0.0) {
                        a
                    } else {
                        b
                    }
                } else {
                    a - (a / b).floor() * b
                }
            }
            ArithOp::Pow => a.powf(b),
        })
    }
    /// Integer arithmetic (only with [`Lang::HAS_INT`]); `None` defers to the slow path.
    #[inline(always)]
    fn arith_int(op: ArithOp, a: i64, b: i64) -> Option<Self::Value> {
        let _ = (op, a, b);
        None
    }
    /// Arithmetic on anything else (coercion, metamethods, dunders, errors).
    fn arith_slow(
        &mut self,
        th: &mut Thread<Self>,
        op: ArithOp,
        a: Self::Value,
        b: Self::Value,
    ) -> Result<Self::Value, Self::Value>;
    /// Unary minus on a non-number.
    fn neg_slow(&mut self, th: &mut Thread<Self>, a: Self::Value) -> Result<Self::Value, Self::Value>;

    /// A comparison of two non-numbers without calling back (e.g. identity, nil == nil);
    /// `None` defers to the slow path.
    #[inline]
    fn compare_fast(op: CmpOp, a: &Self::Value, b: &Self::Value) -> Option<bool> {
        let _ = (op, a, b);
        None
    }
    /// A comparison producing a value (Python's rich compare may return any object).
    fn compare_slow(
        &mut self,
        th: &mut Thread<Self>,
        op: CmpOp,
        a: Self::Value,
        b: Self::Value,
    ) -> Result<Self::Value, Self::Value>;
    /// A comparison as a branch condition.
    fn compare_truth_slow(
        &mut self,
        th: &mut Thread<Self>,
        op: CmpOp,
        a: Self::Value,
        b: Self::Value,
    ) -> Result<bool, Self::Value> {
        let v = self.compare_slow(th, op, a, b)?;
        match Self::truthy(&v) {
            Some(t) => Ok(t),
            None => self.truthy_slow(th, v),
        }
    }

    /// Truthiness without calling back; `None` defers to [`Lang::truthy_slow`] (`__bool__`).
    fn truthy(v: &Self::Value) -> Option<bool>;
    fn truthy_slow(&mut self, th: &mut Thread<Self>, v: Self::Value) -> Result<bool, Self::Value> {
        let _ = th;
        Ok(Self::truthy(&v).unwrap_or(true))
    }

    /// `#v` without calling back.
    #[inline]
    fn len_fast(&mut self, v: &Self::Value) -> Option<Self::Value> {
        let _ = v;
        None
    }
    fn len_slow(&mut self, th: &mut Thread<Self>, v: Self::Value) -> Result<Self::Value, Self::Value>;
    /// Concatenate the `n` values at slots `first..first + n` of the thread.
    fn concat(&mut self, th: &mut Thread<Self>, first: usize, n: usize) -> Result<Self::Value, Self::Value>;

    /// A collection point, after `Concat` and `NewClosure` have stored their result (so a
    /// collector the language runs here sees the overwritten register, as Lua's
    /// `luaC_checkGC` does). Must not touch the thread.
    #[inline(always)]
    fn gc_step(&mut self) {}

    /// A numeric `for` operand that is not a number, as the number the language converts it to
    /// (Lua and Luau read numeric strings); `None` raises [`VmError::ForLoop`].
    fn for_coerce(&mut self, v: &Self::Value) -> Option<f64> {
        let _ = v;
        None
    }

    // ---- tables -------------------------------------------------------------------------

    #[inline]
    fn get_index_fast(&mut self, obj: &Self::Value, key: &Self::Value) -> Option<Self::Value> {
        let _ = (obj, key);
        None
    }
    fn get_index_slow(
        &mut self,
        th: &mut Thread<Self>,
        obj: Self::Value,
        key: Self::Value,
    ) -> Result<Self::Value, Self::Value>;
    /// Whether the store was done.
    #[inline]
    fn set_index_fast(&mut self, obj: &Self::Value, key: &Self::Value, val: &Self::Value) -> bool {
        let _ = (obj, key, val);
        false
    }
    fn set_index_slow(
        &mut self,
        th: &mut Thread<Self>,
        obj: Self::Value,
        key: Self::Value,
        val: Self::Value,
    ) -> Result<(), Self::Value>;

    /// Whether [`get_field_call`](Self::get_field_call) and [`set_field_call`](Self::set_field_call)
    /// may answer.
    const FIELD_CALLS: bool = false;
    /// `obj.name`, which missed [`get_field_fast`](Self::get_field_fast), runs a function (a
    /// getter the site knows): its call is set up from slot `th.top()` on (function value and
    /// arguments, after whatever the language keeps below them). Returns the function's slot and
    /// the argument count; `None`, having changed nothing, leaves it to
    /// [`get_field_slow`](Self::get_field_slow). The interpreter then enters the frame on its own
    /// loop, so only for a value that [`callee_in`](Self::callee_in) finds a closure in.
    fn get_field_call(&mut self, _: &mut Thread<Self>, _obj: &Self::Value, _name: &Self::Value, _: &Cell<Self::Ic>) -> Option<(usize, usize)> {
        None
    }
    /// [`get_field_call`](Self::get_field_call) for `obj.name = val` and a setter.
    fn set_field_call(&mut self, _: &mut Thread<Self>, _obj: &Self::Value, _name: &Self::Value, _val: &Self::Value, _: &Cell<Self::Ic>) -> Option<(usize, usize)> {
        None
    }

    /// `obj.name` with the site's IC (its first way; see [`IcPages::way`](crate::exec::IcPages::way)).
    #[inline]
    fn get_field_fast(&mut self, obj: &Self::Value, name: &Self::Value, ic: &Cell<Self::Ic>) -> Option<Self::Value> {
        let _ = (obj, name, ic);
        None
    }
    /// `*dst = obj.name`, when [`Lang::get_field_fast`] answers: whether it did. A language whose
    /// property storage differs from its values writes the register in one store here.
    ///
    /// # Safety
    /// `dst` points to an initialized register; it may be `obj` itself.
    #[inline(always)]
    unsafe fn get_field_to(&mut self, obj: *const Self::Value, name: &Self::Value, ic: &Cell<Self::Ic>, dst: *mut Self::Value) -> bool {
        match self.get_field_fast(&*obj, name, ic) {
            Some(v) => {
                super::step::put::<Self>(dst, v);
                true
            }
            None => false,
        }
    }
    fn get_field_slow(
        &mut self,
        th: &mut Thread<Self>,
        obj: Self::Value,
        name: &Self::Value,
        ic: &Cell<Self::Ic>,
    ) -> Result<Self::Value, Self::Value>;
    #[inline]
    fn set_field_fast(&mut self, obj: &Self::Value, name: &Self::Value, val: &Self::Value, ic: &Cell<Self::Ic>) -> bool {
        let _ = (obj, name, val, ic);
        false
    }
    fn set_field_slow(
        &mut self,
        th: &mut Thread<Self>,
        obj: Self::Value,
        name: &Self::Value,
        val: Self::Value,
        ic: &Cell<Self::Ic>,
    ) -> Result<(), Self::Value>;
    /// The method of an `obj:name(...)` call (Luau `NAMECALL`, Python `LOAD_METHOD`).
    #[inline]
    fn get_method_fast(&mut self, obj: &Self::Value, name: &Self::Value, ic: &Cell<Self::Ic>) -> Option<Self::Value> {
        self.get_field_fast(obj, name, ic)
    }
    fn get_method_slow(
        &mut self,
        th: &mut Thread<Self>,
        obj: Self::Value,
        name: &Self::Value,
        ic: &Cell<Self::Ic>,
    ) -> Result<Self::Value, Self::Value> {
        self.get_field_slow(th, obj, name, ic)
    }
    /// The pair a `Method` instruction stores in `R(a)` and `R(a + 1)`; by default the method and
    /// the receiver. A language whose lookup can find a plain attribute instead (Python's
    /// method form of `LOAD_ATTR`) returns its own pair, such as a marker that its
    /// [`Lang::call_other`] drops before calling the attribute in `R(a + 1)`.
    #[inline]
    fn method_pair_fast(
        &mut self,
        obj: &Self::Value,
        name: &Self::Value,
        ic: &Cell<Self::Ic>,
    ) -> Option<(Self::Value, Self::Value)> {
        self.get_method_fast(obj, name, ic).map(|m| (m, obj.clone()))
    }
    fn method_pair_slow(
        &mut self,
        th: &mut Thread<Self>,
        obj: Self::Value,
        name: &Self::Value,
        ic: &Cell<Self::Ic>,
    ) -> Result<(Self::Value, Self::Value), Self::Value> {
        let recv = obj.clone();
        self.get_method_slow(th, obj, name, ic).map(|m| (m, recv))
    }
    #[inline]
    fn get_global_fast(&mut self, name: &Self::Value, ic: &Cell<Self::Ic>) -> Option<Self::Value> {
        let _ = (name, ic);
        None
    }
    fn get_global_slow(
        &mut self,
        th: &mut Thread<Self>,
        name: &Self::Value,
        ic: &Cell<Self::Ic>,
    ) -> Result<Self::Value, Self::Value>;
    #[inline]
    fn set_global_fast(&mut self, name: &Self::Value, val: &Self::Value, ic: &Cell<Self::Ic>) -> bool {
        let _ = (name, val, ic);
        false
    }
    fn set_global_slow(
        &mut self,
        th: &mut Thread<Self>,
        name: &Self::Value,
        val: Self::Value,
        ic: &Cell<Self::Ic>,
    ) -> Result<(), Self::Value>;

    /// `GetGlobal` run by closure `cl`, for languages whose globals depend on the function
    /// (Luau `getfenv` / `setfenv`). Defaults to [`Lang::get_global_fast`].
    #[inline(always)]
    fn get_global_fast_in(&mut self, cl: &Closure<Self>, name: &Self::Value, ic: &Cell<Self::Ic>) -> Option<Self::Value> {
        let _ = cl;
        self.get_global_fast(name, ic)
    }
    /// [`Lang::get_global_slow`] run by closure `cl`.
    fn get_global_slow_in(
        &mut self,
        th: &mut Thread<Self>,
        cl: &Closure<Self>,
        name: &Self::Value,
        ic: &Cell<Self::Ic>,
    ) -> Result<Self::Value, Self::Value> {
        let _ = cl;
        self.get_global_slow(th, name, ic)
    }
    /// `SetGlobal` run by closure `cl`. Defaults to [`Lang::set_global_fast`].
    #[inline(always)]
    fn set_global_fast_in(&mut self, cl: &Closure<Self>, name: &Self::Value, val: &Self::Value, ic: &Cell<Self::Ic>) -> bool {
        let _ = cl;
        self.set_global_fast(name, val, ic)
    }
    /// [`Lang::set_global_slow`] run by closure `cl`.
    fn set_global_slow_in(
        &mut self,
        th: &mut Thread<Self>,
        cl: &Closure<Self>,
        name: &Self::Value,
        val: Self::Value,
        ic: &Cell<Self::Ic>,
    ) -> Result<(), Self::Value> {
        let _ = cl;
        self.set_global_slow(th, name, val, ic)
    }

    // ---- cells and closures -------------------------------------------------------------

    fn new_cell(&mut self, v: Self::Value) -> Self::Value;
    fn cell_get(cell: &Self::Value) -> Self::Value;
    fn cell_set(cell: &Self::Value, v: Self::Value);
    fn new_closure(&mut self, c: Closure<Self>) -> Self::Value;
    /// `NewClosure` run by closure `parent` (a language whose functions inherit state from their
    /// creator, such as Luau's environment). Defaults to [`Lang::new_closure`].
    #[inline(always)]
    fn new_closure_in(&mut self, parent: &Closure<Self>, c: Closure<Self>) -> Self::Value {
        let _ = parent;
        self.new_closure(c)
    }

    // ---- calls --------------------------------------------------------------------------

    /// What kind of function `v` is. The closure must live in a heap object `v` keeps alive (the
    /// loop holds the reference while the value sits in a stack slot that may move).
    fn callee(v: &Self::Value) -> Callee<'_, Self>;
    /// [`Lang::callee`] for a value about to be called. A language whose answer depends on its
    /// state overrides this one; `callee` may then only answer with a closure this would too.
    #[inline(always)]
    fn callee_in<'a>(&self, v: &'a Self::Value) -> Callee<'a, Self> {
        Self::callee(v)
    }
    /// Call the native at `call.func`: read the arguments with [`Thread::args`], push the
    /// results with [`Thread::push`].
    fn call_native(&mut self, th: &mut Thread<Self>, call: NativeCall) -> Result<NativeRet, Self::Value>;
    /// Call a value of kind [`Callee::Other`] (`__call`, `__call__`); the default throws
    /// [`VmError::NotCallable`].
    fn call_other(&mut self, th: &mut Thread<Self>, call: NativeCall) -> Result<CallOther, Self::Value> {
        let f = th.slot(call.func).clone();
        Err(self.vm_error(VmError::NotCallable(&f)))
    }

    /// Make the call of the function of the language's own at `call.func` when that runs no
    /// bytecode and cannot fail: its result replaces the function. `false` having changed nothing
    /// otherwise.
    #[inline(always)]
    fn call_quick(&mut self, _: &mut Thread<Self>, _: NativeCall) -> bool {
        false
    }

    /// The language keeps state per frame ([`Lang::frame_enter`] / [`Lang::frame_leave`]: a
    /// receiver, an activation environment, the engine's own call bookkeeping). Such a
    /// language does not emit `TailCall`.
    const FRAME_HOOKS: bool = false;
    /// A frame was pushed for a call of a closure (only with [`Lang::FRAME_HOOKS`]), before
    /// its first instruction runs. The hook may write the frame's registers
    /// ([`Thread::window_mut`]). On an error the frame is popped without
    /// [`Lang::frame_leave`] and the error is thrown at the call.
    fn frame_enter(&mut self, th: &mut Thread<Self>, at: FrameEntry) -> Result<(), Self::Value> {
        let _ = (th, at);
        Ok(())
    }
    /// The innermost frame is about to be popped (only with [`Lang::FRAME_HOOKS`]): it
    /// returns the `n` values at slot `src` (`ret`, which the hook may rewrite in place), or it
    /// is unwound (`None`).
    fn frame_leave(&mut self, th: &mut Thread<Self>, ret: Option<(usize, usize)>) {
        let _ = (th, ret);
    }
    /// What the loop does to call `callee` when that takes few steps: enter `closure`, the
    /// [`Lang::callee_in`] of `*callee`, whose frame's register 0 follows it, with `nargs`
    /// arguments there and the registers after them up to its parameters cleared, from
    /// instruction `at` of `caller`. This is all of [`Lang::frame_enter`], [`Lang::safepoint`]'s
    /// turn and [`Thread::set_max_depth`]'s check included, before the frame is pushed; `false`
    /// having changed nothing otherwise.
    ///
    /// # Safety
    /// As said, and the registers of the frame are in the stack.
    #[inline(always)]
    unsafe fn enter_quick(
        &mut self,
        callee: *mut Self::Value,
        closure: &Closure<Self>,
        nargs: usize,
        caller: &Proto<Self>,
        at: usize,
    ) -> bool {
        let _ = (callee, closure, nargs, caller, at);
        false
    }
    /// [`Lang::frame_leave`] of a frame that returns, when that takes few steps and leaves the
    /// values it returns alone; `false` having changed nothing otherwise.
    #[inline(always)]
    fn leave_quick(&mut self) -> bool {
        !Self::FRAME_HOOKS
    }
    /// The language observes frames left by an exception ([`Lang::frame_unwind`]): tracers'
    /// "return on unwind" events, debuggers' exception stops.
    const UNWIND_HOOK: bool = false;
    /// The innermost frame is about to be popped by the throw of `exc` (only with
    /// [`Lang::UNWIND_HOOK`]); its registers are still intact.
    fn frame_unwind(&mut self, th: &mut Thread<Self>, exc: &Self::Value) {
        let _ = (th, exc);
    }
    /// Calls of bytecode functions may need their arguments bound ([`Lang::bind_args`]).
    const BIND_ARGS: bool = false;
    /// Bind the `call.nargs` arguments of a call of closure `c` (at slots `call.first()..`, the
    /// top just past them) to exactly `c.proto.nparams` parameter values in the same slots:
    /// defaults, packed rest arguments, arity errors (Python). Only called with
    /// [`Lang::BIND_ARGS`], when the prototype asks for it ([`Proto::bind`]) or the argument
    /// count is not `nparams`; the frame is not pushed yet.
    fn bind_args(&mut self, th: &mut Thread<Self>, c: &Closure<Self>, call: NativeCall) -> Result<(), Self::Value> {
        let _ = (th, c, call);
        Ok(())
    }
    /// Callees may fill missing positional parameters from defaults the function value carries
    /// ([`Lang::fill_defaults`]).
    const DEFAULTS: bool = false;
    /// A fast hook (no code runs) for a call of function value `f` passing fewer arguments than
    /// the parameters of a prototype without [`Proto::bind`]: write the values of the missing
    /// parameters to `params` (the slots after the arguments, holding the empty value) and
    /// return `true`, or return `false` having written nothing ([`Lang::bind_args`] runs). Only
    /// called with [`Lang::DEFAULTS`]; the interpreter and native code's direct calls use it.
    #[inline(always)]
    fn fill_defaults(f: &Self::Value, params: &mut [Self::Value]) -> bool {
        let _ = (f, params);
        false
    }

    // ---- generic for --------------------------------------------------------------------

    /// The generic `for` prologue on slots `a..a + 3` (Python: `iter()`, Luau: `__iter` and
    /// table iteration).
    fn iter_prep(&mut self, th: &mut Thread<Self>, a: usize) -> Result<(), Self::Value> {
        let _ = (th, a);
        Ok(())
    }
    /// One iteration step writing slots `a + 3..a + 3 + nvars`, or [`IterStep::Call`].
    #[inline]
    fn iter_next(&mut self, th: &mut Thread<Self>, a: usize, nvars: usize) -> Result<IterStep, Self::Value> {
        let _ = (th, a, nvars);
        Ok(IterStep::Call)
    }

    // ---- extension ops ------------------------------------------------------------------

    /// Words of the extension instruction whose first word is `word` (for the decoder).
    fn ext_len(op: u8, word: u32) -> usize {
        let _ = (op, word);
        1
    }
    /// The registers extension instruction `insn` uses, for constant folding
    /// ([`Builder::fold`](super::Builder::fold)): only those from [`Fold::temps`](super::Fold::temps)
    /// on matter. `None` when it may use any of them, or continue anywhere but at the next
    /// instruction and [`Lang::ext_target_aux`].
    fn fold_uses(insn: &Insn) -> Option<FoldUses> {
        let _ = insn;
        None
    }
    /// The value extension instruction `insn` leaves in `R(A)` when that is all it does and the
    /// registers it reads ([`Lang::fold_uses`], known through `reg`) hold constants.
    fn fold_ext<'a>(insn: &Insn, reg: &dyn Fn(usize) -> Option<&'a Self::Value>) -> Option<Self::Value> {
        let _ = (insn, reg);
        None
    }
    /// What [`Fold::forward`](super::Fold::forward) may change in extension instruction `insn`:
    /// whether `B` and `C` are registers it only reads and any others do as well, and whether all
    /// it writes is its result, to `R(A)`, as the last thing it does.
    fn forward_ext(insn: &Insn) -> (bool, bool) {
        let _ = insn;
        (false, false)
    }
    /// Folding moved the instructions of the prototype being built: correct the pcs in `data`.
    fn fold_moved(data: &mut Self::ProtoData, moved: &Moved) {
        let _ = (data, moved);
    }
    /// The auxiliary word (1 or 2) of extension instruction `insn` that holds an absolute pc it
    /// may continue at (`ExtFlow::Jump`), for [`instrument`](super::instrument) to relocate.
    fn ext_target_aux(insn: &Insn) -> Option<usize> {
        let _ = insn;
        None
    }
    /// The language's one-word trap instruction (an extension op whose [`Lang::ext`] arm calls
    /// [`debug::trap_op`](super::debug::trap_op)): debugging twins carry it before line starts.
    /// `None`: no stepping or tracing (breakpoints and inspection still work).
    const DEBUG_TRAP: Option<u32> = None;
    /// The language data of a debugging twin of `p` (only with [`Lang::DEBUG_TRAP`]); `map` takes
    /// `p`'s pcs to the twin's (see [`instrument`](super::instrument::instrument)).
    fn twin_data(p: &Proto<Self>, map: &[usize]) -> Self::ProtoData {
        let _ = (p, map);
        unreachable!("twin_data without DEBUG_TRAP")
    }
    /// More instructions of `p` to trap in its debugging twin, besides line starts and returns
    /// (a language's own tracer reporting per-instruction events).
    fn debug_trap_at(p: &Proto<Self>, pc: usize) -> bool {
        let _ = (p, pc);
        false
    }
    /// Where the language keeps its debugger (see [`debug`](super::debug)); `None`: never debugged.
    #[inline(always)]
    fn debug_slot(&mut self) -> Option<&mut super::debug::DebugSlot<Self>> {
        None
    }
    /// A value as the language displays it to a debugger.
    fn debug_repr(&mut self, v: &Self::Value) -> String {
        let _ = v;
        String::from("?")
    }
    /// The children of a value a debugger's variables view expands (fields, elements).
    fn debug_children(&mut self, v: &Self::Value) -> Vec<(String, Self::Value)> {
        let _ = v;
        Vec::new()
    }
    /// Run an extension instruction.
    fn ext(&mut self, th: &mut Thread<Self>, cx: ExtCtx<'_, Self>) -> Result<ExtFlow<Self::Value>, Self::Value> {
        let _ = th;
        Err(self.vm_error(VmError::BadOp(cx.insn.opcode())))
    }

    // ---- errors -------------------------------------------------------------------------

    fn vm_error(&mut self, e: VmError<'_, Self::Value>) -> Self::Value;
    /// A thrown value passes a frame: once where it was raised, then once per caller frame it
    /// propagates into (attach a position, extend a traceback).
    #[inline]
    fn throw_at(&mut self, exc: &mut Self::Value, at: Site<'_, Self>) {
        let _ = (exc, at);
    }
    /// The debugger's exception event for a throw raised by an instruction: `Some(uncaught)`
    /// reports it (the default asks whether any handler is active), `None` stays silent (a
    /// language that continues an unwind it already reported).
    fn throw_event(&mut self, th: &Thread<Self>, exc: &Self::Value) -> Option<bool> {
        let _ = exc;
        Some(th.catcher().is_none())
    }
    /// Whether handlers may catch `exc` (an engine termination may not).
    #[inline]
    fn catchable(&self, exc: &Self::Value) -> bool {
        let _ = exc;
        true
    }

    /// The interpreter offers extension instructions to [`Lang::ext_fast_for`] first.
    const EXT_FAST: bool = false;
    /// Run extension instruction `insn` on the frame's registers without the frame bookkeeping
    /// `Lang::ext` gets: `true` when it did the op (writing only registers, continuing at the
    /// next instruction), `false` to decline having changed nothing (`Lang::ext` runs).
    ///
    /// # Safety
    /// `regs` is the frame's register 0 and `consts` its prototype's constants; the operands
    /// of `insn` index them in bounds only as far as the language's own encoding guarantees.
    #[inline(always)]
    unsafe fn ext_fast(insn: &Insn, regs: *mut Self::Value, consts: *const Self::Value) -> bool {
        let _ = (insn, regs, consts);
        false
    }

    /// Like [`Lang::ext_fast`], with access to runtime state such as a virtual
    /// dispatch cache. A hit may also update runtime-owned storage through
    /// interior mutability. A miss must leave registers and storage unchanged.
    ///
    /// # Safety
    /// The register and constant bounds are the same as for [`Lang::ext_fast`].
    /// Do not reenter the VM or move the stack while the raw registers are live.
    #[inline(always)]
    unsafe fn ext_fast_for(&self, insn: &Insn, regs: *mut Self::Value, consts: *const Self::Value) -> bool {
        Self::ext_fast(insn, regs, consts)
    }

    /// `x == y` when a few machine instructions tell; `None` asks [`Lang::compare_fast`]. Never
    /// called with two numbers.
    #[inline(always)]
    fn eq_quick(x: &Self::Value, y: &Self::Value) -> Option<bool> {
        let _ = (x, y);
        None
    }

    /// The truthiness of `v` when a few machine instructions tell; `None` asks [`Lang::truthy`].
    #[inline(always)]
    fn truthy_quick(v: &Self::Value) -> Option<bool> {
        let _ = v;
        None
    }

    /// The frequent ops run in the handlers of [`chain`](super::chain), which the hooks below
    /// serve. They do their op in a few instructions without calling anything, or decline having
    /// changed nothing.
    const CHAIN: bool = false;
    /// The extension opcodes [`Lang::ext_quick`] and [`Lang::ext_leaf`] may take, by their
    /// distance from `EXT_BASE`.
    const CHAIN_QUICK: u32 = 0;
    const CHAIN_LEAF: u32 = 0;
    /// Those that go to [`Lang::ext`] at once. What the two hooks decline goes there too.
    const CHAIN_EXT: u32 = 0;

    /// Give up the value in `*slot`, which is overwritten next when this answers `true`.
    ///
    /// # Safety
    /// `slot` points to an initialized register.
    #[inline(always)]
    unsafe fn release_quick(slot: *mut Self::Value) -> bool {
        Self::trivial(&*slot)
    }
    /// [`Lang::copy`].
    ///
    /// # Safety
    /// As for `copy`.
    #[inline(always)]
    unsafe fn copy_quick(dst: *mut Self::Value, src: *const Self::Value) -> bool {
        let _ = (dst, src);
        false
    }
    /// Overwrite `*slot` with a number or a boolean, without dropping what it held.
    ///
    /// # Safety
    /// `slot` points to a register.
    #[inline(always)]
    unsafe fn write_num(slot: *mut Self::Value, n: f64) {
        std::ptr::write(slot, Self::from_num(n));
    }
    /// # Safety
    /// As for [`Lang::write_num`].
    #[inline(always)]
    unsafe fn write_bool(slot: *mut Self::Value, b: bool) {
        std::ptr::write(slot, Self::from_bool(b));
    }
    /// `*dst = obj.name` by what the interpreter keeps of the first way of the site's cache (see
    /// [`IcSlot::front`](crate::exec::IcSlot::front)).
    ///
    /// # Safety
    /// Both point to initialized registers, perhaps the same one.
    #[inline(always)]
    unsafe fn field_quick(obj: *const Self::Value, front: IcFront<Self>, dst: *mut Self::Value) -> bool {
        let _ = (obj, front, dst);
        false
    }
    /// `*dst = obj.name` by any way of the site's cache, when that runs nothing.
    ///
    /// # Safety
    /// As for [`Lang::field_quick`].
    #[inline(always)]
    unsafe fn field_ways(
        &mut self,
        obj: *const Self::Value,
        name: &Self::Value,
        ic: &Cell<Self::Ic>,
        dst: *mut Self::Value,
    ) -> bool {
        let _ = (obj, name, ic, dst);
        false
    }
    /// `obj.name = *val`, as [`Lang::field_quick`].
    ///
    /// # Safety
    /// `val` points to an initialized register.
    #[inline(always)]
    unsafe fn set_field_quick(obj: &Self::Value, val: *const Self::Value, front: IcFront<Self>) -> bool {
        let _ = (obj, val, front);
        false
    }
    /// Whether code compiles at its first run.
    #[inline(always)]
    fn jit_eager(&self) -> bool {
        self.jit_mode() == JitMode::Eager
    }

    /// The interpreter offers extension instructions to [`Lang::ext_quick`] first.
    const EXT_QUICK: bool = false;
    /// Run extension instruction `op` of the running closure `cl` when it is two words long and
    /// needs only its operands `a`, `b`, `c` and the registers: `true` when it did the op, `false`
    /// to decline having changed nothing. The hooks below get the same instruction next.
    ///
    /// # Safety
    /// As for [`Lang::ext_leaf`].
    #[inline(always)]
    unsafe fn ext_quick(&mut self, cl: &super::Closure<Self>, op: u8, [a, b, c]: [usize; 3], regs: *mut Self::Value) -> bool {
        let _ = (cl, op, a, b, c, regs);
        false
    }

    /// The interpreter offers extension instructions to [`Lang::ext_leaf`] after the fast hooks
    /// above and before [`Lang::ext`].
    const EXT_LEAF: bool = false;
    /// Run extension instruction `insn` (at `pc` of `p`) when that needs no frame bookkeeping:
    /// `true` when it did the op and continues at the next instruction, `false` to decline having
    /// changed nothing (`Lang::ext` runs). It may write registers and language state, but never
    /// throws, runs guest code, moves the stack or suspends.
    ///
    /// # Safety
    /// `regs` is the innermost frame's register 0; the operands of `insn` index it in bounds
    /// only as far as the language's own encoding guarantees.
    #[inline(always)]
    unsafe fn ext_leaf(&mut self, p: &Proto<Self>, pc: usize, insn: &Insn, regs: *mut Self::Value) -> bool {
        let _ = (p, pc, insn, regs);
        false
    }

    /// A non-reentrant extension needing mutable language state, e.g. a
    /// thread-local temporary arena. Called on a fast-path miss before the
    /// interpreter or JIT saves the frame for a full extension call.
    ///
    /// # Safety
    /// Same register contract as [`Lang::ext_fast`]. The thread key is
    /// opaque. Do not follow it, reenter the VM, or relocate the stack.
    /// On decline, leave the language state and frame unchanged.
    #[inline(always)]
    unsafe fn ext_fast_state(&mut self, _thread_key: usize, _insn: &Insn, _regs: *mut Self::Value) -> bool {
        false
    }

    /// Frames of some prototypes catch every exception their own handlers leave
    /// ([`Lang::frame_catch`]), with no `PushHandler` run at each entry.
    const FRAME_CATCH: bool = false;
    /// The catch of a frame of `p` that has no handler left (only with [`Lang::FRAME_CATCH`]):
    /// `(catch pc, register)` continues the frame at the pc with the exception in the register,
    /// as a `PushHandler` at entry would; `None` lets the exception leave the frame.
    fn frame_catch(p: &Proto<Self>) -> Option<(usize, u8)> {
        let _ = p;
        None
    }

    // ---- tiering ------------------------------------------------------------------------

    /// Hot prototypes run the functions they call in place ([`Lang::can_inline`] says which).
    const INLINE_CALLS: bool = false;
    /// Whether `callee`'s code may run in its caller's frame: nothing the language does looks
    /// for that frame. Throws still report it ([`Proto::inlined`]).
    fn can_inline(&self, callee: &Proto<Self>) -> bool {
        let _ = callee;
        false
    }
    /// The register operands of extension instruction `insn`; `None` when it uses registers
    /// beyond them or belongs to its own frame.
    fn ext_operands(insn: &Insn) -> Option<[Operand; 3]> {
        let _ = insn;
        None
    }
    /// What extension instruction `insn` of `p` writes to its `A` from now on, when that can no longer
    /// change and the instruction does nothing else: a hot prototype loads it as a constant.
    fn fixed_result(&self, p: &Proto<Self>, insn: &Insn) -> Option<Self::Value> {
        let _ = (p, insn);
        None
    }
    /// What extension instruction `insn` does with the storage of its frame.
    fn storage(&self, insn: &Insn) -> Option<Storage> {
        let _ = insn;
        None
    }
    /// Instead of `open` ([`Storage::Open`]): put the address of byte `at` of the block at
    /// `R(anchor)` in `R(a)`, then clear the bytes there as `open` would have, releasing the
    /// references they hold.
    fn open_part(&self, open: &Insn, a: u8, anchor: u8, at: u32) -> [Insn; 2] {
        let _ = (open, a, anchor, at);
        unreachable!("open_part without storage")
    }
    /// A block of `bytes` with those of the `Open` instructions at their offsets in it.
    fn grown_block(&mut self, bytes: u32, parts: &[(u32, Insn)]) -> u32 {
        let _ = (bytes, parts);
        unreachable!("grown_block without storage")
    }
    /// `insn`, which opens or closes a block, for a block [`Lang::grown_block`] made.
    fn with_block(&self, insn: &Insn, block: u32) -> Insn {
        let _ = (insn, block);
        unreachable!("with_block without storage")
    }
    /// Whether extension instruction `insn` only finds the function to call for the receiver in
    /// `R(B)`, writing it to its `A`.
    fn finds_callee(insn: &Insn) -> bool {
        let _ = insn;
        false
    }
    /// The class of `v` for [`Lang::callee_for`], never 0; `usize::MAX` when it has none.
    fn receiver_class(v: &Self::Value) -> usize {
        let _ = v;
        usize::MAX
    }
    /// The function that `insn` ([`Lang::finds_callee`]) finds for every receiver of `class`, and
    /// an instruction that writes to `R(A)` whether `R(B)` is of that class (the caller fills in
    /// the registers).
    fn callee_for(&self, insn: &Insn, class: usize) -> Option<(Self::Value, Insn)> {
        let _ = (insn, class);
        None
    }
    /// The language data of `p` for a version with its instructions moved: `map[old] = new` for
    /// every instruction start, `map[p.code.len()]` the new length. `None` keeps `p` as it is.
    fn moved_data(&self, p: &Proto<Self>, map: &[usize]) -> Option<Self::ProtoData> {
        let _ = (p, map);
        None
    }
    /// Calls of function value `f` run `better` from now on.
    fn set_better(&mut self, f: &Self::Value, better: Closure<Self>) {
        let _ = (f, better);
    }

    /// A prototype's entry counter asks for a look ([`TierCounters::entry_due`](crate::exec::tier::TierCounters::entry_due)).
    fn hot_entry(&mut self, proto: &Proto<Self>) {
        let _ = proto;
    }
    /// A loop backedge counter asks for a look; `pc` is the loop head.
    fn hot_backedge(&mut self, proto: &Proto<Self>, pc: usize) {
        let _ = (proto, pc);
    }

    /// The language polls at loop backedges ([`Lang::safepoint`]): periodically, in the
    /// interpreter and in native code.
    const SAFEPOINTS: bool = false;
    /// A loop backedge whose tier counter is due (about every thousand turns of a loop the
    /// interpreter runs, every `SAFEPOINT_BUDGET` turns of a native loop) with
    /// [`Lang::SAFEPOINTS`], or any backedge while `attn::POLL` is raised in
    /// [`Thread::attention`] (consumed before the call): collect, poll interrupts. The frame's
    /// pc is the loop header, native code has written its registers back, and everything above
    /// the frame is free.
    fn safepoint(&mut self, th: &mut Thread<Self>) -> Result<(), Self::Value> {
        let _ = th;
        Ok(())
    }

    /// Where finished threads give their buffers back.
    fn frame_pool(&mut self) -> Option<&mut crate::exec::FramePool<Self::Value>> {
        None
    }

    // ---- JIT ----------------------------------------------------------------------------

    /// How the shared JIT front end reads this language's values (see [`JitSpec`]); `None`
    /// keeps every prototype interpreted (the tier hooks still run).
    const JIT: Option<JitSpec> = None;
    /// Equality tests native code decides inline (see [`EqSpec`]); `None` leaves every test of
    /// values that are not both numbers to the helper.
    const JIT_EQ: Option<EqSpec> = None;
    /// The tag of the language's 32-bit integers, if it has one besides `JitSpec::int_tag`:
    /// values of it are trivial, with an `i32` at the payload offset (the other payload bytes
    /// mean nothing); `Lang::truthy` of one is whether it is nonzero, and `Lang::compare_fast`
    /// of two compares them as signed integers. Native code then tests and compares such boxed
    /// values inline, converts them in `ExtJit::ToNum`, and runs `ExtJit::I32`.
    const JIT_I32: Option<u8> = None;
    /// Trivial single-precision values with an f32 at the shared payload
    /// offset. Other payload bytes have no meaning.
    const JIT_F32: Option<u8> = None;
    /// Only the instruction itself writes to the registers of a frame while native code runs it,
    /// and only those it names as written: native code keeps what it learned about the others.
    const JIT_FACTS: bool = false;
    /// With [`Lang::JIT_FACTS`]: whatever `insn` writes to its registers needs no count.
    fn jit_plain(&self, insn: &Insn) -> bool {
        let _ = insn;
        false
    }
    /// With [`Lang::JIT_FACTS`]: the registers of `p` the language itself writes to, as it does
    /// when it enters an exception handler.
    fn jit_outside_writes(&self, p: &Proto<Self>) -> Vec<u8> {
        let _ = p;
        Vec::new()
    }
    /// The tables native code indexes inline (see [`TableSpec`]); `None` runs every table op
    /// through its helper.
    const JIT_TABLE: Option<TableSpec> = None;
    /// Element access the language emits as IR (see [`ElemSpec`]); `None` leaves element ops
    /// to `JIT_TABLE` or their helpers.
    const JIT_ELEM: Option<ElemSpec> = None;
    /// Code a call or helper runs may read the calling frame's registers (Python's `locals()`,
    /// `sys._getframe().f_locals`): native code writes the unboxed registers such code can see
    /// ([`Lang::jit_visible`]) back before it, not only the operands.
    const JIT_FRAME_VISIBLE: bool = false;
    /// With [`Lang::JIT_FRAME_VISIBLE`]: frame introspection reads registers `0..n` of `p` (a
    /// language's named locals; the default, every register). The others hold temporaries
    /// only the instructions themselves read.
    fn jit_visible(p: &Proto<Self>) -> usize {
        p.max_stack as usize
    }
    /// Native code runs the fast hook of a `GetField`, `SetField`, `Method`, `GetIndex`,
    /// `SetIndex` or `GetGlobal` it does not inline in a leaf first, with only the op's operands
    /// written back (fast hooks run no code), and its helper only when the hook declines: for
    /// languages whose helpers need every register written back ([`Lang::JIT_FRAME_VISIBLE`]).
    const JIT_FAST_HOOKS: bool = false;
    /// Field reads the language emits as IR from the site cache (see [`IcFieldSpec`]).
    const JIT_FIELD: Option<IcFieldSpec<Self::Ic>> = None;
    /// Field reads and stores over memory the language finds from the site cache (see
    /// [`SlotSpec`]): reads tried after `JIT_TABLE` and `JIT_FIELD`, stores of any value over an
    /// existing field after `JIT_TABLE` and `FieldSet::num`.
    const JIT_SLOT_FIELD: Option<SlotSpec<Self::Ic>> = None;
    /// `GetGlobal` reads of memory the language finds from the site cache (see [`SlotSpec`];
    /// the emitter's `obj` is the running closure's upvalue array), tried before the fast-hook
    /// leaf.
    const JIT_SLOT_GLOBAL: Option<SlotSpec<Self::Ic>> = None;
    /// The closure native code calls directly for the value at the address (a function value
    /// of `JitSpec::call`'s tag), or null for "make the call through the interpreter's
    /// semantics": for languages whose closures sit at no fixed offset from the handle. It
    /// must agree with [`Lang::callee`]. `None` uses `CallSpec::closure`.
    const JIT_RESOLVE: Option<unsafe extern "C-unwind" fn(*const u8) -> *const u8> = None;
    /// The interpreter records, per `GetIndex` / `GetField`, whether the values read were
    /// numbers; native code then keeps the result of a read that only produced numbers
    /// unboxed, behind a guard that exits to the interpreter (needs [`Lang::JIT`]).
    const KIND_FEEDBACK: bool = false;
    /// The fast forms of the frame hooks native code calls at direct calls and returns (see
    /// [`FrameLeaves`]); `None` runs `frame_enter` / `frame_leave` through helpers.
    const JIT_FRAME: Option<FrameLeaves> = None;
    /// A direct call site at `pc` of `caller` binds its cache to `callee` (a value
    /// [`Lang::callee`] resolved to a closure): the words `FrameLeaves::enter` gets for calls
    /// of it from this site.
    fn jit_bind(&mut self, callee: &Self::Value, caller: &Proto<Self>, pc: usize) -> [u64; CALL_WORDS] {
        let _ = (callee, caller, pc);
        [0; CALL_WORDS]
    }
    /// [`Lang::jit_bind`] for a `callee` whose closure shares its prototype with the one `words`
    /// were bound to at this site.
    #[inline]
    fn jit_rebind(&mut self, callee: &Self::Value, words: &mut [u64; CALL_WORDS], caller: &Proto<Self>, pc: usize) {
        *words = self.jit_bind(callee, caller, pc);
    }
    /// The address of a counter the language bumps whenever a value [`Lang::callee`] resolved
    /// to a closure may no longer do so (or to another one); null when that never happens.
    /// Call-site caches bound under an older count are rebound.
    fn jit_call_epoch(&self) -> *const u32 {
        std::ptr::null()
    }
    /// The language names pure math functions ([`Lang::math_call`]).
    const MATH: bool = false;
    /// The pure math function a call of `f` with `args` runs. The answer depends only on `f`, and
    /// on the argument [`MathCall::at`] names, for as long as those values live. Called for every
    /// call of a value that is no closure, so it must be quick to decline.
    fn math_call(&self, f: &Self::Value, args: &[Self::Value]) -> Option<MathCall> {
        let _ = (f, args);
        None
    }
    /// The interpreter records the closure each call instruction entered; native code runs a
    /// short straight-line callee in place of such a call (needs [`Lang::JIT_FRAME`] with
    /// `FrameLeaves::inline` and [`Lang::jit_entry_reg`]).
    const CALL_FEEDBACK: bool = false;
    /// What register `r` of `p` holds when a call with `nargs` arguments enters it (for a
    /// callee run in place of its call).
    fn jit_entry_reg(p: &Proto<Self>, r: usize, nargs: usize) -> EntryReg {
        let _ = (p, r, nargs);
        EntryReg::Unknown
    }
    /// Whether and when prototypes compile; read at frame entries, so keep it cheap.
    #[inline(always)]
    fn jit_mode(&self) -> JitMode {
        JitMode::from_env()
    }
    /// The registers extension instruction `insn` of `p` reads, as up to two `(first, count)`
    /// ranges; `None` (the default): every register. Native code takes registers outside them
    /// as dead at the instruction.
    fn jit_ext_reads(p: &Proto<Self>, insn: &Insn) -> Option<[(u8, u8); 2]> {
        let _ = (p, insn);
        None
    }
    /// A call also reads the register below its function (a receiver the language passes there).
    const CALL_RECEIVER: bool = false;
    /// Describe a memory operation only when tag and header checks suffice
    /// to guarantee valid access, trivial scalar tags and no write barrier.
    fn jit_memory(_insn: &Insn) -> Option<super::jit::MemoryOp> {
        None
    }
    /// The variable an extension instruction copies to or from its `A`, when its address never
    /// changes. Asked once per compile.
    fn jit_slot(&self, _insn: &Insn) -> Option<super::jit::FixedSlot> {
        None
    }
    /// A nonthrowing extension that transfers one owner into language state
    /// immediately before returning an interior pointer. The JIT may elide the
    /// callee frame only when the pointer derives from this same argument.
    fn jit_pin_operand(_insn: &Insn) -> Option<u8> {
        None
    }
    /// Perform the transfer identified by `jit_pin_operand` before dropping the
    /// argument. Must not re-enter the VM, collect, or modify the register file.
    fn jit_transfer_pin(&mut self, _owner: &Self::Value) {
        unreachable!("jit_pin_operand requires a transfer implementation")
    }
    /// Return the destination of a fall-through extension consuming the pins
    /// handed off by a returning method. Only usable with jit_can_adopt_pin.
    fn jit_adopt_dst(_insn: &Insn) -> Option<u8> {
        None
    }
    /// True if transferring this single owner followed by adoption is exactly
    /// a move into the destination, without throwing or other observable effects.
    /// Must be false if there are already pending pins.
    fn jit_can_adopt_pin(&self, _owner: &Self::Value) -> bool {
        false
    }
    /// A boxed scalar operation that can replace an extension leaf when
    /// operand tags match. Other inputs still reach the original leaf.
    fn jit_scalar(_insn: &Insn) -> Option<super::jit::ScalarOp> {
        None
    }
    /// How native code runs extension instruction `insn`; the default exits to the
    /// interpreter at its pc.
    fn jit_ext(insn: &Insn) -> ExtJit {
        let _ = insn;
        ExtJit::Deopt
    }
    /// Allow a run of non-branching `Call` or `Leaf` extensions to share a
    /// native helper. [`Lang::ext_fast_for`] followed on decline by [`Lang::ext`]
    /// must implement the same operation as the JIT lowering, including all
    /// reads, writes and exceptions. No fast path is required for a slow op.
    fn jit_ext_fast(_insn: &Insn) -> bool {
        false
    }
    /// Whether the slow paths of core op `op` run as helper calls from native code (the
    /// default) or exit to the interpreter.
    fn jit_helper(op: Op) -> bool {
        let _ = op;
        true
    }
}
