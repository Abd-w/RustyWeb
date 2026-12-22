//! JS on the shared register loop and JIT of `lumen_vm::bytecode`. See `docs/lumen-vm.md`
//! ("JS on the shared loop").
//!
//! A compiled [`Chunk`] is translated to a shared prototype on its first run ([`closure`]); a
//! chunk that does not translate (a generator or async body, a derived constructor, a frame
//! too large for the register file) runs on the parent module's stack interpreter, which also
//! carries out the ops the translation leaves to it (`ext::OP`). Calls between JS functions go
//! through the engine's call path (`Interp::call`), which enters the callee's prototype on a
//! thread of its own ([`run_frame`]), or enter it directly on the caller's thread
//! ([`enter_direct`]).

#[cfg(feature = "jit")]
mod emit;
mod ext;
pub(crate) mod image;
mod lang;
mod translate;

use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

use lumen_vm::bytecode::{call_closure, call_resolved, resolved_args, Closure, FrameEntry};

pub use lang::JsLang;
use lang::JsThread;

use super::Chunk;
use crate::interpreter::{Abrupt, Env, Interp};
use crate::value::Value;

fn log_bails() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LUMEN_JS_LOOP_LOG").is_some())
}

/// A JS frame running on the shared loop: what its extension ops need besides registers,
/// and for a frame entered by a direct call (see [`enter_direct`]) the engine state it saved.
pub(crate) struct Frame {
    chunk: *const Chunk,
    /// Owned when `F_OWNED`; else the callee's own environment, which the function object in
    /// the frame's callee slot keeps alive for the call.
    env: std::mem::ManuallyDrop<Env>,
    /// `F_*`.
    bits: u16,
    saved_nt: Option<Value>,
}

/// [`Frame::bits`]: the environment is owned, the frame was entered by a direct call, it is a
/// `[[Construct]]`, and the engine flags the entry saved (`constructing`, `strict`, `tco_ok`,
/// `in_field_init_code`, `in_async_gen_body`).
const F_OWNED: u16 = 1 << 0;
const F_DIRECT: u16 = 1 << 1;
const F_CONSTRUCT: u16 = 1 << 2;
const F_CTOR: u16 = 1 << 3;
const F_STRICT: u16 = 1 << 4;
const F_TCO: u16 = 1 << 5;
const F_FIELD_INIT: u16 = 1 << 6;
const F_AGB: u16 = 1 << 7;
/// A direct frame native code entered ([`NestedCall`]): its caller runs a parked tail call.
const F_NESTED: u16 = 1 << 8;
/// `Frame::saved_nt` holds the caller's `new.target`; rare, so that calls test only this bit.
const F_NT: u16 = 1 << 9;

#[inline(always)]
fn bit(on: bool, b: u16) -> u16 {
    if on {
        b
    } else {
        0
    }
}

impl Frame {
    fn root(chunk: &Chunk, env: Env) -> Frame {
        Frame {
            chunk: chunk as *const Chunk,
            env: std::mem::ManuallyDrop::new(env),
            bits: F_OWNED,
            saved_nt: None,
        }
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        if self.bits & F_OWNED != 0 {
            // SAFETY: an owned environment is dropped once, here.
            unsafe { std::mem::ManuallyDrop::drop(&mut self.env) };
        }
    }
}

/// Some interpreter of the process has had a second realm: [`Lang::callee`], which cannot see
/// which realm is active, then resolves nothing (see `JsLang::callee_in`).
///
/// [`Lang::callee`]: lumen_vm::bytecode::Lang::callee
static MULTI_REALM: AtomicBool = AtomicBool::new(false);

pub(super) fn any_multi_realm() -> bool {
    MULTI_REALM.load(Relaxed)
}

/// The next call epoch. Every epoch is new, so call sites bound under another one rebind.
static NEXT_EPOCH: AtomicU32 = AtomicU32::new(1);
/// Bumped by [`invalidate_direct`]: the epochs interpreters keep for their realms are then stale.
static EPOCH_GENERATION: AtomicU32 = AtomicU32::new(0);
/// The epoch counter of every interpreter. Native code holds their addresses, so they are never freed.
static EPOCHS: std::sync::Mutex<Vec<&'static AtomicU32>> = std::sync::Mutex::new(Vec::new());

fn new_epoch() -> u32 {
    NEXT_EPOCH.fetch_add(1, Relaxed)
}

/// [`direct_closure`] may answer differently for a function it resolved: native call sites
/// resolve again.
pub(crate) fn invalidate_direct() {
    EPOCH_GENERATION.fetch_add(1, Relaxed);
    for e in EPOCHS.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        e.store(new_epoch(), Relaxed);
    }
}

/// An interpreter's call epoch (`Lang::jit_call_epoch`), which names its active realm: a call
/// site bound while one realm was active holds again whenever that realm is.
///
/// Realms are told apart by the address of their global scope. A site only binds functions whose
/// scope chain ends in the active realm's global scope, and keeps them alive, so while a site is
/// bound under an epoch the address cannot come to name another realm.
struct CallEpoch {
    now: &'static AtomicU32,
    /// The epochs of the realms that were active since `generation`.
    realms: std::collections::HashMap<usize, u32>,
    generation: u32,
}

impl Default for CallEpoch {
    fn default() -> CallEpoch {
        let now: &'static AtomicU32 = Box::leak(Box::new(AtomicU32::new(new_epoch())));
        EPOCHS.lock().unwrap_or_else(|e| e.into_inner()).push(now);
        CallEpoch {
            now,
            realms: Default::default(),
            generation: EPOCH_GENERATION.load(Relaxed),
        }
    }
}

impl CallEpoch {
    fn switch(&mut self, from: usize, to: usize) {
        if from == to {
            return;
        }
        let generation = EPOCH_GENERATION.load(Relaxed);
        if self.generation != generation {
            self.generation = generation;
            self.realms.clear();
        }
        self.realms.insert(from, self.now.load(Relaxed));
        self.now.store(*self.realms.entry(to).or_insert_with(new_epoch), Relaxed);
    }

    fn renew(&mut self) {
        self.realms.clear();
        self.now.store(new_epoch(), Relaxed);
    }
}

/// The interpreter's shared-loop state.
#[derive(Default)]
pub(crate) struct State {
    /// Idle threads (one per nested run), boxed: a run takes one and puts it back.
    #[allow(clippy::vec_box)]
    threads: Vec<Box<JsThread>>,
    frames: Vec<Frame>,
    /// The innermost frame's environment (an `Env`'s bits, 0 with no frame), which native code
    /// reads names under (see `lang::name_read`).
    pub(crate) cur_env: usize,
    /// A non-throw completion travelling as the uncatchable `Empty` (see `JsLang::abrupt`).
    abrupt: Option<Abrupt>,
    /// The operand buffer of generic ops.
    scratch: Vec<Value>,
    /// The next direct frame is a `[[Construct]]` (set by `ext::NEW_PREP`).
    construct_next: bool,
    /// The debugger attached to JS on the shared loop (`debugger;` stops in it).
    pub(crate) debug: lumen_vm::bytecode::debug::DebugSlot<JsLang>,
    epoch: CallEpoch,
}

impl State {
    /// A realm was registered (`live` realms now). With the second one, functions of another
    /// realm than the active one stop being entered directly, so what is bound is dropped.
    pub(crate) fn realms_changed(&mut self, live: usize) {
        if live > 1 {
            MULTI_REALM.store(true, Relaxed);
        }
        if live == 2 {
            self.epoch.renew();
        }
    }

    /// The active realm's global scope changes from `from` to `to`.
    pub(crate) fn realm_switched(&mut self, from: &Env, to: &Env) {
        self.epoch.switch(Rc::as_ptr(from) as usize, Rc::as_ptr(to) as usize);
    }

    pub(super) fn call_epoch(&self) -> *const u32 {
        self.epoch.now.as_ptr()
    }

    #[inline]
    fn push_frame(&mut self, f: Frame) {
        self.cur_env = env_bits(&f.env);
        self.frames.push(f);
    }

    /// [`push_frame`](Self::push_frame) of a direct frame, written field by field: read back
    /// whole, a frame put together on the stack would wait for its parts to be stored.
    #[inline(always)]
    fn push_direct(&mut self, chunk: *const Chunk, env: std::mem::ManuallyDrop<Env>, bits: u16, saved_nt: Option<Value>) {
        self.cur_env = env_bits(&env);
        let n = self.frames.len();
        if n == self.frames.capacity() {
            self.frames.reserve(1);
        }
        // SAFETY: there is room for one more frame, whose every field is written.
        unsafe {
            let f = self.frames.as_mut_ptr().add(n);
            (&raw mut (*f).chunk).write(chunk);
            (&raw mut (*f).env).write(env);
            match saved_nt {
                None => {
                    (&raw mut (*f).bits).write(bits);
                    (&raw mut (*f).saved_nt).write(None);
                }
                nt => {
                    (&raw mut (*f).bits).write(bits | F_NT);
                    (&raw mut (*f).saved_nt).write(nt);
                }
            }
            self.frames.set_len(n + 1);
        }
    }

    #[inline]
    fn pop_frame(&mut self) -> Option<Frame> {
        let f = self.frames.pop();
        self.cur_env = self.frames.last().map_or(0, |f| env_bits(&f.env));
        f
    }

    /// [`pop_frame`](Self::pop_frame) of the innermost frame, handing out what the exit needs
    /// (bits, chunk) so a frame that owns nothing is discarded without running its drop glue.
    /// The saved `new.target` was restored before (see [`leave_state`]).
    #[inline(always)]
    fn pop_direct(&mut self) -> Option<(u16, *const Chunk)> {
        let n = self.frames.len();
        let top = self.frames.last_mut()?;
        let (bits, chunk) = (top.bits, top.chunk);
        if bits & (F_OWNED | F_NT) == 0 {
            // SAFETY: the frame's environment is borrowed (never dropped) and it saved no
            // `new.target`, so nothing is left to drop.
            unsafe { self.frames.set_len(n - 1) };
        } else {
            self.frames.pop();
        }
        self.cur_env = self.frames.last().map_or(0, |f| env_bits(&f.env));
        Some((bits, chunk))
    }
}

/// Drop `v`, running its drop glue only when it holds a count.
#[inline(always)]
fn discard(v: Value) {
    if matches!(v, Value::Undefined | Value::Empty | Value::Null | Value::Bool(_) | Value::Num(_)) {
        std::mem::forget(v);
    } else {
        drop(v);
    }
}

/// `*slot = v` without the drop glue call when the old value holds no count.
#[inline(always)]
fn store(slot: &mut Value, v: Value) {
    // SAFETY: `slot` is a valid, initialised value; `put` drops the old one only when counted.
    unsafe { put(slot, v) }
}

fn env_bits(e: &Env) -> usize {
    const _: () = assert!(std::mem::size_of::<Env>() == std::mem::size_of::<usize>());
    // SAFETY: an `Env` is one pointer; its bits are copied, not the count.
    unsafe { std::mem::transmute_copy::<Env, usize>(e) }
}

/// The chunk's shared-loop function, translating it on first use.
#[inline]
pub(crate) fn closure(chunk: &Chunk) -> Option<&Closure<JsLang>> {
    chunk.shared.get_or_init(|| make(chunk)).as_deref()
}

#[cold]
#[inline(never)]
fn make(chunk: &Chunk) -> Option<Box<Closure<JsLang>>> {
    match translate::translate(chunk) {
        Ok(p) => Some(Box::new(Closure {
            proto: Rc::new(p),
            upvals: Box::new([]),
        })),
        Err(why) => {
            if log_bails() {
                eprintln!("[js-loop] bail {}: {why}", chunk.debug_name);
            }
            None
        }
    }
}

/// Run `chunk`'s function `c` with its slots already seeded (`slots`, drained) and `this`
/// bound, in run environment `env`.
#[inline(never)]
pub(crate) fn run_frame(
    i: &mut Interp,
    chunk: &Chunk,
    c: &Closure<JsLang>,
    env: &Env,
    slots: &mut Vec<Value>,
    this_val: Value,
) -> Result<Value, Abrupt> {
    let mut th = i.vm_shared.threads.pop().unwrap_or_default();
    i.vm_shared.push_frame(Frame::root(chunk, env.clone()));
    let args = slots.drain(..).chain(std::iter::once(this_val));
    let lang = JsLang::of(i);
    // SAFETY: the chunk owns `c` and outlives this call.
    let r = unsafe { call_closure(lang, &mut th, c, ExactLen(args, chunk.n_slots + 1)) };
    let out = match r {
        Ok(rets) => {
            let v = th.rets(rets).first().cloned().unwrap_or_default();
            th.pop_rets(rets);
            Ok(v)
        }
        Err(Value::Empty) => Err(i
            .vm_shared
            .abrupt
            .take()
            .unwrap_or_else(|| Abrupt::Throw(Value::Undefined))),
        Err(e) => Err(Abrupt::Throw(e)),
    };
    i.vm_shared.pop_frame();
    i.vm_shared.threads.push(th);
    out
}

/// A call from native code of a compiled function of the active realm that a call on the loop
/// would enter directly: its frame is the same ([`enter_direct`]), at the base of an idle thread.
pub(crate) struct NestedCall {
    c: *const Closure<JsLang>,
    th: Box<JsThread>,
    nargs: usize,
}

impl NestedCall {
    /// Set up a call of `callee` with `nargs` arguments, to be written to [`args`](Self::args);
    /// `None` when it takes the ordinary path.
    #[inline(always)]
    pub(crate) fn new(i: &mut Interp, callee: &Value, nargs: usize) -> Option<NestedCall> {
        let c = match callee {
            Value::Obj(o) if !i.multi_realm() || !i.foreign_function(o) => direct_closure(o)?,
            _ => return None,
        };
        let th = i.vm_shared.threads.pop().unwrap_or_default();
        Some(NestedCall { c, th, nargs })
    }

    /// The `nargs` argument slots, holding `undefined`.
    #[inline(always)]
    pub(crate) fn args(&mut self) -> *mut Value {
        // SAFETY: the thread is idle, and `run` makes the call.
        unsafe { resolved_args(&mut self.th, self.nargs) }
    }

    /// Make the call: what `Interp::call` does, the result going to `out`.
    ///
    /// # Safety
    /// `callee` is the value the call was set up with, and nothing ran since.
    #[inline(always)]
    pub(crate) unsafe fn run(mut self, i: &mut Interp, callee: Value, this: Value, out: &mut Value) -> Result<(), Abrupt> {
        if i.depth >= i.max_depth || i.stack_guard() {
            return Err(self.overflow(i));
        }
        let r = call_resolved(JsLang::of(i), &mut self.th, self.c, this, callee, self.nargs, out);
        i.vm_shared.threads.push(self.th);
        if let Err(e) = r {
            return Err(nested_error(i, e));
        }
        if i.pending_tail.is_some() {
            i.finish_tail(out)?;
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn overflow(mut self, i: &mut Interp) -> Abrupt {
        let args = self.args();
        for k in 0..self.nargs {
            // SAFETY: the argument slots are initialized.
            unsafe { *args.add(k) = Value::Undefined };
        }
        i.vm_shared.threads.push(self.th);
        i.throw("RangeError", "Maximum call stack size exceeded")
    }
}

/// The completion behind the error `e` of a run (see [`JsLang::abrupt`]).
#[cold]
#[inline(never)]
fn nested_error(i: &mut Interp, e: Value) -> Abrupt {
    match e {
        Value::Empty => i.vm_shared.abrupt.take().unwrap_or(Abrupt::Throw(Value::Undefined)),
        e => Abrupt::Throw(e),
    }
}

/// An iterator of a known length.
struct ExactLen<I>(I, usize);

impl<I: Iterator> Iterator for ExactLen<I> {
    type Item = I::Item;
    fn next(&mut self) -> Option<I::Item> {
        self.0.next()
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.1, Some(self.1))
    }
}

impl<I: Iterator> ExactSizeIterator for ExactLen<I> {}

/// The prototype a JS call of function object `o` enters directly on the shared loop (a new
/// frame on the caller's thread, see [`enter_direct`]): an ordinary compiled function whose
/// chunk translated. `None`: the call takes the engine's call path (`Interp::call`). The caller
/// checks that `o` belongs to the active realm ([`Interp::foreign_env`]).
#[inline]
pub(crate) fn direct_closure(o: &crate::value::Gc) -> Option<&Closure<JsLang>> {
    let b = o.try_borrow().ok()?;
    let crate::value::Callable::User(u) = &b.call else {
        return None;
    };
    let w = u.direct.get() as usize;
    let c = if w != 0 {
        // Bit 0: the chunk may be read through `f.arguments` (direct only while nothing can).
        if w & 1 != 0 && super::reflect::enabled() {
            return None;
        }
        (w & !1) as *const Closure<JsLang>
    } else {
        resolve_direct_slow(u)?
    };
    // SAFETY: the closure lives in the chunk the function object holds, alive while `o` is.
    Some(unsafe { &*c })
}

/// [`direct_closure`] without the cache; caches a closure that stays valid for the function
/// object (its chunk never changes), tagged when `f.arguments` reflection could reach it.
#[cold]
#[inline(never)]
fn resolve_direct_slow(u: &crate::value::UserCallable) -> Option<*const Closure<JsLang>> {
    let Some(Some(chunk)) = u.func.code.get() else {
        return None;
    };
    if chunk.reflect_args && super::reflect::enabled() {
        return None;
    }
    let c = chunk.shared.get()?.as_deref()? as *const Closure<JsLang>;
    if u.env.try_borrow().map_or(true, |e| e.under_with()) {
        return None;
    }
    u.direct.set((c as usize | chunk.reflect_args as usize) as *const u8);
    Some(c)
}

/// [`Lang::frame_enter`](lumen_vm::bytecode::Lang::frame_enter) for JS: a frame pushed by a
/// direct call gets what `bytecode::enter_frame` gives an inline frame (recursion depth,
/// collector poll, `constructing` / `new.target`, the reflection frame, the bound `this`,
/// strictness flags, the activation environment, `arguments` and the rest parameter). The
/// receiver is the register below the callee. A root frame ([`run_frame`], whose callee slot
/// is empty) was set up by its caller.
pub(crate) fn enter_direct(i: &mut Interp, th: &mut JsThread, at: FrameEntry) -> Result<(), Abrupt> {
    use crate::interpreter::frames::{NO_SITE, SITE_PC};
    use translate::{FN_ARROW, FN_PLAIN, FN_STRICT};
    let fo = match th.slot(at.func) {
        Value::Obj(o) => o as *const crate::value::Gc,
        _ => return Ok(()),
    };
    // SAFETY: the callee slot holds the function for the whole call; nothing below writes it.
    let fo = unsafe { &*fo };
    let fn_ptr = crate::value::Gc::as_ptr(fo) as usize;
    let (data, caller_site, nested) = {
        let mut fr = th.frames();
        let me = fr.next().expect("the entered frame");
        let (site, nested) = match fr.next() {
            // Other ops that call (a getter, a spread call) leave their site in `cur_site`.
            Some(c) => (c.proto.data.call_site(c.pc).map_or(i.cur_site, |p| SITE_PC | p as u32), 0),
            // Entered by native code ([`NestedCall`]), which was called from this site.
            None => (i.cur_site, F_NESTED),
        };
        (&me.proto.data as *const translate::Data, site, nested)
    };
    // SAFETY: the chunk owns the callee's prototype, alive while its frame is.
    let data = unsafe { &*data };
    // A bitwise copy of the callee's environment, owning no count: the function object keeps it.
    let env0 = {
        let b = fo.borrow();
        let crate::value::Callable::User(u) = &b.call else {
            unreachable!("a direct callee is a compiled function")
        };
        if data.fn_flags.get() == 0 {
            data.fn_flags.set(fn_flags_of(u, data.chunk()));
        }
        // SAFETY: see above; never dropped.
        std::mem::ManuallyDrop::new(unsafe { std::ptr::read(&u.env) })
    };
    let flags = data.fn_flags.get();
    let (strict, arrow) = (flags & FN_STRICT != 0, flags & FN_ARROW != 0);
    #[cfg(feature = "profiler")]
    let traced = i.call_trace.is_some();
    #[cfg(not(feature = "profiler"))]
    let traced = false;
    if flags & FN_PLAIN != 0
        && !i.vm_shared.construct_next
        && !traced
        && (i.class_info.is_empty() || !i.class_info.contains_key(&fn_ptr))
    {
        return enter_plain(i, th, at, data.chunk(), env0, fn_ptr, caller_site, nested, strict, arrow);
    }
    let env0: Env = (*env0).clone();
    let construct = std::mem::take(&mut i.vm_shared.construct_next);
    if !construct && !i.class_info.is_empty() && i.class_info.contains_key(&fn_ptr) {
        let name = match &fo.borrow().call {
            crate::value::Callable::User(u) => u.func.name.clone().unwrap_or_default(),
            _ => String::new(),
        };
        let msg = format!("Class constructor {name} cannot be invoked without 'new'");
        return Err(i.throw("TypeError", &msg));
    }
    i.depth += 1;
    if lumen_vm::exec::over_depth(i.depth, i.max_depth, &mut i.depth_limit) {
        i.depth -= 1;
        return Err(i.throw("RangeError", "Maximum call stack size exceeded"));
    }
    if let Err(e) = i.gc_check_amortized() {
        i.depth -= 1;
        return Err(e);
    }
    let chunk = data.chunk();
    let this_in = std::mem::take(&mut th.window_mut(at.func - 1, at.func)[0]);
    let saved_ctor;
    let mut saved_nt = None;
    if construct {
        saved_ctor = i.constructing;
        saved_nt = Some(std::mem::replace(&mut i.new_target, Value::Obj(fo.clone())));
        drop(std::mem::take(&mut i.pending_new_target));
    } else {
        saved_ctor = std::mem::replace(&mut i.constructing, false);
        if !arrow && !matches!(i.new_target, Value::Undefined) {
            saved_nt = Some(std::mem::replace(&mut i.new_target, Value::Undefined));
        }
    }
    i.fn_frames.push(crate::interpreter::FnFrame {
        fn_ptr,
        coro: i.cur_coro,
        caller_site,
        strict,
        construct,
        extra: None,
    });
    i.cur_site = NO_SITE;
    #[cfg(feature = "profiler")]
    if i.call_trace.is_some() {
        i.trace_enter();
    }
    // An instance is kept even when the body never reads it: `leave_direct` returns it.
    let this_val = if construct {
        this_in
    } else if chunk.uses_this() {
        i.bind_compiled_this_flags(strict, chunk, this_in, false)
    } else {
        drop(this_in);
        Value::Undefined
    };
    let saved_strict = std::mem::replace(&mut i.strict, strict);
    let saved_tco = std::mem::replace(&mut i.tco_ok, strict && !construct);
    let saved_field_init = i.in_field_init_code;
    let saved_agb = i.in_async_gen_body;
    if !arrow {
        i.in_field_init_code = false;
        i.in_async_gen_body = false;
    }
    let (base, nargs, np, ns) = (at.base, at.nargs, chunk.n_params, chunk.n_slots);
    let args = th.window_mut(base, base + nargs.max(ns + 1));
    let env = match &chunk.activation_layout {
        Some(layout) => layout.make_env(chunk, i, &env0, &this_val, &args[..nargs]),
        None => env0,
    };
    let args_obj = match chunk.arguments_slot {
        Some(_) if chunk.virt_base.is_none() => Some(i.make_compiled_arguments_object(&args[..nargs], &env)),
        _ => None,
    };
    let rest = chunk.rest_slot.is_some() || chunk.virt_base.is_some();
    let argv: Vec<Value> = if rest { args[..nargs].to_vec() } else { Vec::new() };
    for v in &mut args[np.min(nargs)..nargs] {
        *v = Value::Undefined;
    }
    let slots = &mut args[..ns];
    if let (Some(s), Some(ao)) = (chunk.arguments_slot, args_obj) {
        slots[s as usize] = Value::Obj(ao);
    }
    if rest {
        chunk.seed_rest(i, slots, &argv);
    }
    for &s in &chunk.var_force_resets {
        slots[s as usize] = Value::Undefined;
    }
    args[ns] = this_val;
    let bits = F_OWNED
        | F_DIRECT
        | nested
        | bit(construct, F_CONSTRUCT)
        | bit(saved_ctor, F_CTOR)
        | bit(saved_strict, F_STRICT)
        | bit(saved_tco, F_TCO)
        | bit(saved_field_init, F_FIELD_INIT)
        | bit(saved_agb, F_AGB);
    i.vm_shared.push_direct(chunk, std::mem::ManuallyDrop::new(env), bits, saved_nt);
    Ok(())
}

/// [`translate::Data::fn_flags`] of a function's chunk.
fn fn_flags_of(u: &crate::value::UserCallable, chunk: &Chunk) -> u8 {
    use translate::{FN_ARROW, FN_KNOWN, FN_PLAIN, FN_STRICT};
    let plain = chunk.activation_layout.is_none()
        && chunk.arguments_slot.is_none()
        && chunk.rest_slot.is_none()
        && chunk.virt_base.is_none()
        && chunk.var_force_resets.is_empty();
    FN_KNOWN
        | if u.func.is_strict { FN_STRICT } else { 0 }
        | if u.func.is_arrow { FN_ARROW } else { 0 }
        | if plain { FN_PLAIN } else { 0 }
}

/// [`enter_direct`] of a call (not a construct) of a function that builds no environment,
/// `arguments` or rest parameter and resets no slots.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn enter_plain(
    i: &mut Interp,
    th: &mut JsThread,
    at: FrameEntry,
    chunk: &Chunk,
    env: std::mem::ManuallyDrop<Env>,
    fn_ptr: usize,
    caller_site: u32,
    nested: u16,
    strict: bool,
    arrow: bool,
) -> Result<(), Abrupt> {
    i.depth += 1;
    if lumen_vm::exec::over_depth(i.depth, i.max_depth, &mut i.depth_limit) {
        i.depth -= 1;
        return Err(i.throw("RangeError", "Maximum call stack size exceeded"));
    }
    if let Err(e) = i.gc_check_amortized() {
        i.depth -= 1;
        return Err(e);
    }
    let this_slot = &mut th.window_mut(at.func - 1, at.func)[0];
    let uses_this = chunk.uses_this();
    // A receiver that needs no conversion moves to its register below.
    let moved = uses_this && (strict || matches!(this_slot, Value::Obj(_)));
    if !moved {
        let this_in = std::mem::take(this_slot);
        if uses_this {
            *this_slot = i.bind_compiled_this_flags(strict, chunk, this_in, false);
        } else {
            discard(this_in);
        }
    }
    let saved_ctor = std::mem::replace(&mut i.constructing, false);
    let saved_nt = if !arrow && !matches!(i.new_target, Value::Undefined) {
        Some(std::mem::replace(&mut i.new_target, Value::Undefined))
    } else {
        None
    };
    i.fn_frames.push(crate::interpreter::FnFrame {
        fn_ptr,
        coro: i.cur_coro,
        caller_site,
        strict,
        construct: false,
        extra: None,
    });
    i.cur_site = crate::interpreter::frames::NO_SITE;
    let saved_strict = std::mem::replace(&mut i.strict, strict);
    let saved_tco = std::mem::replace(&mut i.tco_ok, strict);
    let saved_field_init = i.in_field_init_code;
    let saved_agb = i.in_async_gen_body;
    if !arrow {
        i.in_field_init_code = false;
        i.in_async_gen_body = false;
    }
    let (base, nargs, np, ns) = (at.base, at.nargs, chunk.n_params, chunk.n_slots);
    let this_val = std::mem::take(&mut th.window_mut(at.func - 1, at.func)[0]);
    let args = th.window_mut(base, base + nargs.max(ns + 1));
    for v in &mut args[np.min(nargs)..nargs] {
        store(v, Value::Undefined);
    }
    store(&mut args[ns], this_val);
    let bits = F_DIRECT
        | nested
        | bit(saved_ctor, F_CTOR)
        | bit(saved_strict, F_STRICT)
        | bit(saved_tco, F_TCO)
        | bit(saved_field_init, F_FIELD_INIT)
        | bit(saved_agb, F_AGB);
    i.vm_shared.push_direct(chunk, env, bits, saved_nt);
    Ok(())
}

/// [`Lang::frame_leave`](lumen_vm::bytecode::Lang::frame_leave) for JS: the exit half of
/// [`enter_direct`] (`bytecode::leave_frame`'s); a `[[Construct]]` frame returning a
/// non-object returns its instance.
pub(crate) fn leave_direct(i: &mut Interp, th: &mut JsThread, ret: Option<(usize, usize)>) {
    if !in_direct_frame(i) {
        return;
    }
    restore_new_target(i);
    let (bits, chunk) = i.vm_shared.pop_direct().expect("a direct frame");
    if bits & F_CONSTRUCT != 0 {
        if let (Some((src, n)), Some((func, base))) = (ret, th.frame_func_base()) {
            // SAFETY: the frame's chunk outlives it.
            let ns = unsafe { (*chunk).n_slots };
            let inst = th.slot(base + ns).clone();
            if let (Value::Obj(ctor), Value::Obj(o)) = (th.slot(func), &inst) {
                i.observe_construct_capacity(ctor, o);
            }
            if n >= 1 && !matches!(th.slot(src), Value::Obj(_)) {
                th.window_mut(src, src + 1)[0] = inst;
            }
        }
    }
    #[cfg(feature = "profiler")]
    if i.call_trace.is_some() {
        i.trace_exit(i.fn_frames.len());
    }
    leave_state(i, bits);
}

#[inline]
pub(crate) fn in_direct_frame(i: &Interp) -> bool {
    i.vm_shared.frames.last().is_some_and(|f| f.bits & F_DIRECT != 0)
}

/// Whether the innermost frame returns to the loop, so that a tail call it parked would not run.
#[inline]
pub(crate) fn returns_to_loop(i: &Interp) -> bool {
    i.vm_shared.frames.last().is_some_and(|f| f.bits & (F_DIRECT | F_NESTED) == F_DIRECT)
}

/// Put back the `new.target` the innermost frame saved, if it did.
#[inline(always)]
fn restore_new_target(i: &mut Interp) {
    if i.vm_shared.frames.last().is_some_and(|f| f.bits & F_NT != 0) {
        if let Some(nt) = i.vm_shared.frames.last_mut().and_then(|f| f.saved_nt.take()) {
            discard(std::mem::replace(&mut i.new_target, nt));
        }
    }
}

/// Put back the engine state a direct frame (popped) saved in its `bits` when it was entered.
#[inline(always)]
fn leave_state(i: &mut Interp, b: u16) {
    i.strict = b & F_STRICT != 0;
    i.tco_ok = b & F_TCO != 0;
    i.in_field_init_code = b & F_FIELD_INIT != 0;
    i.in_async_gen_body = b & F_AGB != 0;
    let top = i.fn_frames.pop().expect("the frame's call record");
    i.cur_site = top.caller_site;
    i.constructing = b & F_CTOR != 0;
    i.depth -= 1;
}

/// Site-word flags of [`bind_site`] (the high half of word 2; the low half is the caller's
/// site).
const SITE_FAST: u64 = 1 << 32;
const SITE_STRICT: u64 = 1 << 33;
const SITE_ARROW: u64 = 1 << 34;
/// An ordinary call (not a construct) of a callee whose entry builds nothing: its body may run
/// in place of the call (`FrameLeaves::inline`).
pub(super) const SITE_INLINE: u64 = 1 << 35;
/// The site is a `new`: only there can a `[[Construct]]` be pending.
const SITE_NEW: u64 = 1 << 36;
/// The callee reads `this`.
const SITE_THIS: u64 = 1 << 37;
/// The callee's `arguments` / rest parameter is virtual (`Chunk::virt_base`).
const SITE_VIRT: u64 = 1 << 38;
/// Where a `SITE_FAST` word holds the callee's parameter and slot counts (each below
/// `1 << SITE_COUNT_BITS`).
const SITE_PARAMS_SHIFT: u32 = 40;
const SITE_SLOTS_SHIFT: u32 = 52;
const SITE_COUNT_BITS: u32 = 12;

/// `Lang::jit_bind`: what [`enter_fast`] needs for calls of function `callee` from the `Call`
/// at `pc` of `caller`: `[environment, function, site | flags, chunk]`. Without `SITE_FAST`
/// (a class constructor, or a chunk whose entry builds an activation, `arguments`, a rest
/// array or resets slots) the leaf declines every call.
pub(super) fn bind_site(i: &Interp, callee: &Value, caller: &lumen_vm::bytecode::Proto<JsLang>, pc: usize) -> [u64; 4] {
    use crate::interpreter::frames::{NO_SITE, SITE_PC};
    let Value::Obj(o) = callee else { return [0; 4] };
    let fn_ptr = crate::value::Gc::as_ptr(o) as usize;
    let b = o.borrow();
    let crate::value::Callable::User(u) = &b.call else { return [0; 4] };
    let Some(Some(chunk)) = u.func.code.get() else { return [0; 4] };
    let site = caller.data.call_site(pc).map_or(NO_SITE, |p| SITE_PC | p as u32);
    let simple = chunk.activation_layout.is_none()
        && (chunk.virt_base.is_some() || (chunk.arguments_slot.is_none() && chunk.rest_slot.is_none()))
        && chunk.var_force_resets.is_empty()
        && !i.class_info.contains_key(&fn_ptr)
        && chunk.n_params < (1 << SITE_COUNT_BITS)
        && chunk.n_slots < (1 << SITE_COUNT_BITS);
    let mut w = site as u64;
    if simple {
        w |= SITE_FAST | (chunk.n_params as u64) << SITE_PARAMS_SHIFT | (chunk.n_slots as u64) << SITE_SLOTS_SHIFT;
    }
    let plain_call = caller.data.call_site(pc).is_some_and(|p| !matches!(caller.data.chunk().ops[p], super::Op::New(_)));
    if !plain_call {
        w |= SITE_NEW;
    }
    if chunk.uses_this() || !plain_call {
        w |= SITE_THIS;
    }
    if chunk.virt_base.is_some() {
        w |= SITE_VIRT;
    }
    if simple && plain_call && chunk.virt_base.is_none() {
        w |= SITE_INLINE;
    }
    if u.func.is_strict {
        w |= SITE_STRICT;
    }
    if u.func.is_arrow {
        w |= SITE_ARROW;
    }
    [Rc::as_ptr(&u.env) as u64, fn_ptr as u64, w, Rc::as_ptr(chunk) as u64]
}

/// Move `words` ([`bind_site`]) on to another function of the same code.
#[inline]
pub(super) fn rebind_site(callee: &Value, words: &mut [u64; 4]) {
    let Value::Obj(o) = callee else { return };
    if let crate::value::Callable::User(u) = &o.borrow().call {
        words[0] = Rc::as_ptr(&u.env) as u64;
        words[1] = crate::value::Gc::as_ptr(o) as u64;
    }
}

/// `FrameLeaves::enter`: [`enter_direct`] for an ordinary call of a function bound by
/// [`bind_site`], when nothing unusual is due (a construct, the depth limit, a collector
/// poll, a call trace); it declines otherwise, having changed nothing.
///
/// # Safety
/// `lang` is the running interpreter, `words` a bound site's words, `regs` the callee
/// frame's register 0 with the function value one register below and the receiver two.
pub(super) unsafe extern "C" fn enter_fast(lang: *mut u8, words: *const u64, regs: *mut u8, nargs: u32) -> u32 {
    use crate::interpreter::frames::NO_SITE;
    let i = &mut *(lang as *mut Interp);
    let [envp, fn_ptr, w, chunkp] = *(words as *const [u64; 4]);
    if w & SITE_FAST == 0 {
        return 1;
    }
    let chunk = chunkp as *const Chunk;
    let nargs = nargs as usize;
    let count = (1usize << SITE_COUNT_BITS) - 1;
    let (np, ns) = ((w >> SITE_PARAMS_SHIFT) as usize & count, (w >> SITE_SLOTS_SHIFT) as usize & count);
    // Virtual `arguments` / rest: the count when every argument is in its slot.
    if w & SITE_VIRT != 0 && nargs > np {
        return 1;
    }
    let construct = w & SITE_NEW != 0 && i.vm_shared.construct_next;
    #[cfg(feature = "profiler")]
    if i.call_trace.is_some() {
        return 1;
    }
    let tick = i.gc_tick.wrapping_add(1);
    if i.depth + 1 >= i.depth_limit || tick & crate::interpreter::GC_CALL_POLL_MASK == 0 || i.terminating {
        return 1;
    }
    i.gc_tick = tick;
    i.depth += 1;
    let (strict, arrow) = (w & SITE_STRICT != 0, w & SITE_ARROW != 0);
    let regs = regs as *mut Value;
    let saved_ctor;
    let mut saved_nt = None;
    if construct {
        i.vm_shared.construct_next = false;
        saved_ctor = i.constructing;
        saved_nt = Some(std::mem::replace(&mut i.new_target, (*regs.sub(1)).clone()));
        drop(std::mem::take(&mut i.pending_new_target));
    } else {
        saved_ctor = std::mem::replace(&mut i.constructing, false);
        if !arrow && !matches!(i.new_target, Value::Undefined) {
            saved_nt = Some(std::mem::replace(&mut i.new_target, Value::Undefined));
        }
    }
    i.fn_frames.push(crate::interpreter::FnFrame {
        fn_ptr: fn_ptr as usize,
        coro: i.cur_coro,
        caller_site: w as u32,
        strict,
        construct,
        extra: None,
    });
    i.cur_site = NO_SITE;
    let this_in = std::mem::take(&mut *regs.sub(2));
    let this_val = if w & SITE_THIS == 0 {
        discard(this_in);
        Value::Undefined
    } else if strict || construct || matches!(this_in, Value::Obj(_)) {
        this_in
    } else {
        i.bind_compiled_this_flags(false, &*chunk, this_in, false)
    };
    let bits = F_DIRECT
        | bit(construct, F_CONSTRUCT)
        | bit(saved_ctor, F_CTOR)
        | bit(i.strict, F_STRICT)
        | bit(i.tco_ok, F_TCO)
        | bit(i.in_field_init_code, F_FIELD_INIT)
        | bit(i.in_async_gen_body, F_AGB);
    i.strict = strict;
    i.tco_ok = strict && !construct;
    if !arrow {
        i.in_field_init_code = false;
        i.in_async_gen_body = false;
    }
    for k in np.min(nargs)..nargs.max(ns) {
        put(regs.add(k), Value::Undefined);
    }
    if w & SITE_VIRT != 0 {
        let chunk = &*chunk;
        let base = chunk.virt_base.expect("a virtual site");
        let s = chunk.arguments_slot.or(chunk.rest_slot).expect("virtual object slot");
        put(regs.add(s as usize), Value::Num(nargs.saturating_sub(base as usize) as f64));
    }
    put(regs.add(ns), this_val);
    // SAFETY: the function in the callee slot owns the environment for the whole call; the
    // frame borrows it (no `F_OWNED`).
    let env = std::mem::ManuallyDrop::new(Env::from_raw(envp as *const std::cell::RefCell<crate::interpreter::Scope>));
    i.vm_shared.push_direct(chunk, env, bits, saved_nt);
    0
}

/// Write `v` over register `p`, running the old value's drop glue only when it holds a count
/// (the glue dispatches on the tag through an indirect jump; registers mostly hold trivial
/// values here).
#[inline(always)]
unsafe fn put(p: *mut Value, v: Value) {
    if !matches!(*p, Value::Undefined | Value::Empty | Value::Null | Value::Bool(_) | Value::Num(_)) {
        std::ptr::drop_in_place(p);
    }
    std::ptr::write(p, v);
}

/// `FrameLeaves::leave`: [`leave_direct`] for a returning frame (a construct only when its
/// result is in a register).
///
/// # Safety
/// `lang` is the running interpreter, whose innermost shared-loop frame returns; `regs` is
/// that frame's register 0 and `ret` its result register or null.
pub(super) unsafe extern "C" fn leave_fast(lang: *mut u8, regs: *mut u8, ret: *mut u8) -> u32 {
    let i = &mut *(lang as *mut Interp);
    #[cfg(feature = "profiler")]
    if i.call_trace.is_some() {
        return 1;
    }
    let (construct, chunk) = match i.vm_shared.frames.last() {
        Some(f) if f.bits & F_DIRECT == 0 => return 0,
        Some(f) => (f.bits & F_CONSTRUCT != 0, f.chunk),
        None => return 1,
    };
    if construct {
        if ret.is_null() {
            return 1;
        }
        let (regs, ret) = (regs as *mut Value, ret as *mut Value);
        let inst = &*regs.add((*chunk).n_slots);
        if let (Value::Obj(ctor), Value::Obj(o)) = (&*regs.sub(1), inst) {
            i.observe_construct_capacity(ctor, o);
        }
        if !matches!(*ret, Value::Obj(_)) {
            *ret = inst.clone();
        }
    }
    restore_new_target(i);
    let (bits, _) = i.vm_shared.pop_direct().expect("a direct frame");
    leave_state(i, bits);
    0
}

/// `ext::NEW_PREP` on a direct construct: the instance (`OrdinaryCreateFromConstructor` with
/// `new.target` the callee), when `callee` is entered directly as a constructor. That of a base
/// class has its fields already, which are initialized before the constructor's body.
pub(crate) fn direct_instance(i: &mut Interp, callee: &Value) -> Result<Option<crate::value::Gc>, Abrupt> {
    let Value::Obj(o) = callee else { return Ok(None) };
    if direct_closure(o).is_none() {
        return Ok(None);
    }
    let class = !super::is_inline_ctor(i, callee);
    if class && super::class_fields::inline_class_ctor(i, callee).is_none() {
        return Ok(None);
    }
    i.materialize_fn(o);
    let own = super::class_fields::own_prototype(o);
    let proto = own.map_or_else(|| i.get_member(callee, "prototype"), Ok)?;
    let inst = instance(i, o, proto);
    if class {
        i.depth += 1;
        let r = i.init_instance_fields(callee, &Value::Obj(inst.clone()));
        i.depth -= 1;
        r?;
    }
    Ok(Some(inst))
}

/// [`direct_instance`] when the constructor's `prototype` is an own data property (nothing
/// runs and nothing throws).
pub(super) fn direct_instance_plain(i: &mut Interp, callee: &Value) -> Option<crate::value::Gc> {
    let Value::Obj(o) = callee else { return None };
    if direct_closure(o).is_none() || !super::is_inline_ctor(i, callee) {
        return None;
    }
    i.materialize_fn(o);
    let proto = super::class_fields::own_prototype(o)?;
    Some(instance(i, o, proto))
}

fn instance(i: &mut Interp, ctor: &crate::value::Gc, proto: Value) -> crate::value::Gc {
    let proto = match proto {
        Value::Obj(p) => p,
        _ => i.object_proto.clone(),
    };
    let capacity = i.learned_construct_capacity(ctor);
    crate::value::Object::new_with_capacity(Some(proto), capacity)
}

#[cfg(test)]
mod tests {
    use lumen_vm::bytecode::{Callee, Lang};

    use super::*;
    use crate::Engine;

    #[test]
    fn realms_keep_their_direct_calls_and_epochs() {
        let mut e = Engine::new();
        let i = &mut e.interp;
        let other = i.create_realm();
        // A function is entered directly once it has run compiled, hence the threshold.
        i.tier_threshold = 0;
        // Strict, because `f.arguments` in any other test turns direct calls of sloppy functions
        // off for the whole process.
        let src = "function f(x) { 'use strict'; return x } function run() { for (let i = 0; i < 100; i++) f(i) } run(); run(); f";
        let Ok(own) = i.eval_in_realm(&Value::Obj(i.global.clone()), src) else { panic!("own realm") };
        let Ok(foreign) = i.eval_in_realm(&other, src) else { panic!("other realm") };

        let lang = JsLang::of(i);
        assert!(matches!(lang.callee_in(&own), Callee::Closure(_)));
        assert!(matches!(lang.callee_in(&foreign), Callee::Other));

        // SAFETY: epoch counters are never freed.
        let epoch = |i: &Interp| unsafe { *i.vm_shared.call_epoch() };
        let home = i.snapshot_realm();
        let Value::Obj(global) = &other else { panic!("a realm's global") };
        let away = i.realms[&(crate::value::Gc::as_ptr(global) as usize)].snapshot_clone();
        // Another test can invalidate every epoch at any moment; then these say nothing.
        loop {
            let generation = EPOCH_GENERATION.load(Relaxed);
            let first = epoch(i);
            i.restore_realm(&away);
            let second = epoch(i);
            assert!(matches!(JsLang::of(i).callee_in(&foreign), Callee::Closure(_)));
            i.restore_realm(&home);
            let third = epoch(i);
            if EPOCH_GENERATION.load(Relaxed) == generation {
                assert_ne!(second, first);
                assert_eq!(third, first);
                break;
            }
        }
        let first = epoch(i);
        invalidate_direct();
        assert_ne!(epoch(i), first);
    }
}
