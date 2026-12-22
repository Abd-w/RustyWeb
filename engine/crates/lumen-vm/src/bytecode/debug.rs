//! Debugging on the shared loop: breakpoints, stepping, pause, exception and trace events, and
//! frame inspection, for every language on it. See `docs/lumen-vm.md` ("Debugging").
//!
//! - **Breakpoints** patch the instruction at a pc to [`BREAK`] in place (the original word stays
//!   in [`DebugInfo`]); the loop calls the debugger when it reaches one and then runs the
//!   original. In place, because an activation of the function may be running in a dispatch
//!   loop that holds its instruction pointer in machine registers (a breakpoint set from a
//!   metamethod or a native callback into the function that called it), which no frame swap
//!   reaches. A prototype with breakpoints has no native code.
//! - **Stepping, pause and tracing** run on twins ([`instrument`](super::instrument)): every
//!   prototype the language registered ([`loaded`]) gets a twin with the language's trap op
//!   ([`Lang::DEBUG_TRAP`]) before each line start and each `Return`, and frame entries of the
//!   plain prototype switch to the twin. Frames already running are moved onto their twins
//!   when the debugger stops, at a due backedge after a pause request, or on
//!   [`ATTN_DEBUG`]. Nothing is instrumented until a debugger asks to step or pause.
//! - **Hook.** A [`Debugger`] installed in the language's [`DebugSlot`] gets an [`Event`] with
//!   the stopped thread and answers with an [`Action`]. Inspection goes through the thread
//!   ([`Thread::debug_frames`], [`Thread::frame_locals`], ...) and [`upvalues`].

use std::cell::{Cell, RefCell};
use std::ops::Deref;
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use super::insn::op_of;
use super::lang::{Callee, ExtCtx, ExtFlow, VmError};
use super::op::Op;
use super::thread::Thread;
use super::{Closure, Lang, Proto};
use crate::exec::Suspend;

/// The extension opcode a breakpoint patches in. Reserved: languages define no op 255.
pub const BREAK: u8 = 255;

/// [`Thread::attention`] bits: requests a loop poll serves. Shared with the JIT's backedge
/// safepoint poll, which checks the word for nonzero.
pub mod attn {
    /// Run the language's safepoint at the next poll.
    pub const POLL: u32 = 1;
    /// Move the thread's frames onto their debugging twins at the next poll (step into running
    /// code).
    pub const DEBUG: u32 = 2;
}
pub use attn::DEBUG as ATTN_DEBUG;

/// [`DebugSlot::trace`] bits: the events delivered besides stops.
pub mod trace {
    /// A frame starts (its first trap at pc 0).
    pub const CALL: u32 = 1;
    /// A line starts (and after a backward jump to one).
    pub const LINE: u32 = 2;
    /// A `Return` is about to run.
    pub const RETURN: u32 = 4;
    /// A throw, where it is raised.
    pub const EXCEPTION: u32 = 8;
    /// The events that need twins.
    pub const NEEDS_TWINS: u32 = CALL | LINE | RETURN;
}

// ---- code ---------------------------------------------------------------------------------------

/// A prototype's instruction words: an owned slice a breakpoint may patch.
pub struct Code {
    ptr: NonNull<u32>,
    len: usize,
}

impl Code {
    pub(super) fn new(v: Vec<u32>) -> Code {
        let b = v.into_boxed_slice();
        let len = b.len();
        // SAFETY: `Box::into_raw` never returns null.
        let ptr = unsafe { NonNull::new_unchecked(Box::into_raw(b) as *mut u32) };
        Code { ptr, len }
    }

    /// The first word. Reads through it see patches (it carries the allocation's provenance).
    #[inline(always)]
    pub fn as_ptr(&self) -> *const u32 {
        self.ptr.as_ptr()
    }

    fn patch(&self, pc: usize, w: u32) {
        assert!(pc < self.len);
        // SAFETY: in bounds; no reference into the words is held across a patch (readers take
        // short-lived slices or this raw pointer), and prototypes are single-threaded.
        unsafe { self.ptr.as_ptr().add(pc).write(w) }
    }
}

impl Deref for Code {
    type Target = [u32];
    #[inline(always)]
    fn deref(&self) -> &[u32] {
        // SAFETY: `ptr` / `len` are the boxed slice's.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for Code {
    fn drop(&mut self) {
        // SAFETY: made by `Box::into_raw` of a slice of this length.
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(self.ptr.as_ptr(), self.len)) });
    }
}

// ---- debug info ---------------------------------------------------------------------------------

/// A local variable ([`Builder::local`](super::Builder::local)).
#[derive(Clone, Debug)]
pub struct LocalVar {
    pub name: Rc<str>,
    pub reg: u16,
    /// Active while the pc is in `start..end`.
    pub start: u32,
    pub end: u32,
    /// The register holds a cell ([`Lang::new_cell`]).
    pub cell: bool,
}

/// An upvalue's name ([`Builder::upval_names`](super::Builder::upval_names)).
#[derive(Clone, Debug)]
pub struct UpvalName {
    pub name: Rc<str>,
    /// The upvalue is a cell (a captured-and-assigned local).
    pub cell: bool,
}

/// A prototype's debugging twin and the map from its pcs to the twin's (a trapped instruction
/// maps to its trap).
pub struct Twin<L: Lang> {
    pub proto: Rc<Proto<L>>,
    pub map: Box<[u32]>,
}

/// Per-prototype debug state ([`Proto::debug`]).
pub struct DebugInfo<L: Lang> {
    pub locals: Box<[LocalVar]>,
    pub upvals: Box<[UpvalName]>,
    /// Patched instructions: `(pc, original word)`.
    patched: RefCell<Vec<(u32, u32)>>,
    twin: RefCell<Option<Rc<Twin<L>>>>,
    /// Frame entries switch to the twin.
    trapped: Cell<bool>,
}

impl<L: Lang> Default for DebugInfo<L> {
    fn default() -> Self {
        DebugInfo::new(Vec::new(), Vec::new())
    }
}

impl<L: Lang> DebugInfo<L> {
    pub(super) fn new(locals: Vec<LocalVar>, upvals: Vec<UpvalName>) -> Self {
        DebugInfo {
            locals: locals.into(),
            upvals: upvals.into(),
            patched: RefCell::new(Vec::new()),
            twin: RefCell::new(None),
            trapped: Cell::new(false),
        }
    }

    /// The names of a twin built with pc map `map`.
    pub(super) fn remapped(&self, map: &[usize]) -> Self {
        let at = |pc: u32| map.get(pc as usize).copied().filter(|&m| m != usize::MAX).unwrap_or(pc as usize) as u32;
        let locals = self
            .locals
            .iter()
            .map(|l| LocalVar {
                start: at(l.start),
                end: at(l.end),
                ..l.clone()
            })
            .collect();
        DebugInfo::new(locals, self.upvals.to_vec())
    }

    /// The original word of a patched instruction at `pc`.
    #[inline]
    pub fn original(&self, pc: usize) -> Option<u32> {
        let p = self.patched.borrow();
        if p.is_empty() {
            return None;
        }
        p.iter().find(|&&(at, _)| at as usize == pc).map(|&(_, w)| w)
    }

    /// Whether the JIT must leave the prototype alone (breakpoints, or frame entries switch to
    /// the twin).
    #[inline]
    pub fn locked(&self) -> bool {
        self.trapped.get() || !self.patched.borrow().is_empty()
    }

    #[inline(always)]
    pub(super) fn trapped(&self) -> bool {
        self.trapped.get()
    }

    /// The twin, once built.
    pub fn twin(&self) -> Option<Rc<Twin<L>>> {
        self.twin.borrow().clone()
    }
}

impl<L: Lang> Proto<L> {
    /// The local variables active at `pc`, in declaration order.
    pub fn locals_at(&self, pc: usize) -> impl Iterator<Item = &LocalVar> {
        let pc = pc as u32;
        self.debug.locals.iter().filter(move |l| l.start <= pc && pc < l.end)
    }

    /// The first instruction attributed to `line` (by pc), as upstream Lua's breakpoints pick.
    pub fn line_pc(&self, line: u32) -> Option<usize> {
        self.insns().map(|(pc, _)| pc).find(|&pc| self.line_at(pc) == line)
    }

    /// Whether `pc` starts a line (a line table entry at an instruction start).
    pub fn is_line_start(&self, pc: usize) -> bool {
        self.lines.binary_search_by_key(&(pc as u32), |&(p, _)| p).is_ok() && self.is_start(pc)
    }
}

// ---- breakpoints --------------------------------------------------------------------------------

fn patch_break<L: Lang>(p: &Proto<L>, pc: usize) -> bool {
    if !p.is_start(pc) || p.debug.original(pc).is_some() {
        return false;
    }
    let lock = !p.debug.locked();
    p.debug.patched.borrow_mut().push((pc as u32, p.code[pc]));
    p.code.patch(pc, (p.code[pc] & !0xff) | BREAK as u32);
    if lock {
        super::jit::debug_lock(p);
    }
    true
}

fn unpatch_break<L: Lang>(p: &Proto<L>, pc: usize) -> bool {
    let w = {
        let mut v = p.debug.patched.borrow_mut();
        let Some(i) = v.iter().position(|&(at, _)| at as usize == pc) else { return false };
        v.swap_remove(i).1
    };
    p.code.patch(pc, w);
    if !p.debug.locked() {
        super::jit::debug_unlock(p);
    }
    true
}

/// The twin pc of plain instruction `pc` (past its trap when it has one).
fn twin_insn<L: Lang>(t: &Twin<L>, pc: usize) -> usize {
    let m = t.map[pc] as usize;
    match L::DEBUG_TRAP {
        Some(w) if t.proto.code.get(m) == Some(&w) => m + 1,
        _ => m,
    }
}

/// Set a breakpoint at instruction `pc` of `p` (and of its twin). False when `pc` starts no
/// instruction or one is set there already.
pub fn set_breakpoint<L: Lang>(p: &Proto<L>, pc: usize) -> bool {
    if !patch_break(p, pc) {
        return false;
    }
    if let Some(t) = p.debug.twin() {
        patch_break(&t.proto, twin_insn(&t, pc));
    }
    true
}

/// Remove the breakpoint at `pc` of `p`.
pub fn clear_breakpoint<L: Lang>(p: &Proto<L>, pc: usize) -> bool {
    if !unpatch_break(p, pc) {
        return false;
    }
    if let Some(t) = p.debug.twin() {
        unpatch_break(&t.proto, twin_insn(&t, pc));
    }
    true
}

/// The pcs of `p`'s breakpoints.
pub fn breakpoints<L: Lang>(p: &Proto<L>) -> Vec<usize> {
    let mut v: Vec<usize> = p.debug.patched.borrow().iter().map(|&(pc, _)| pc as usize).collect();
    v.sort_unstable();
    v
}

/// Remove every breakpoint of `p`.
pub fn clear_breakpoints<L: Lang>(p: &Proto<L>) {
    for pc in breakpoints(p) {
        clear_breakpoint(p, pc);
    }
}

/// Set (`on`) or clear the breakpoint at the first instruction of `line` in `p` and every
/// prototype nested in it (`lua_breakpoint`). Returns the prototypes and pcs it applied to.
pub fn line_breakpoint<L: Lang>(p: &Rc<Proto<L>>, line: u32, on: bool) -> Vec<(Rc<Proto<L>>, usize)> {
    let mut out = Vec::new();
    walk(p, &mut |q| {
        if let Some(pc) = q.line_pc(line) {
            let done = if on { set_breakpoint(q, pc) || q.debug.original(pc).is_some() } else { clear_breakpoint(q, pc) };
            if done {
                out.push((q.clone(), pc));
            }
        }
    });
    out
}

/// `f` on `p` and every prototype nested in it, parents first.
pub fn walk<L: Lang>(p: &Rc<Proto<L>>, f: &mut impl FnMut(&Rc<Proto<L>>)) {
    f(p);
    for c in p.protos.iter() {
        walk(c, f);
    }
}

// ---- the hook -----------------------------------------------------------------------------------

/// Why the debugger is called.
pub enum Event<'a, V> {
    /// A breakpoint ([`set_breakpoint`]) at the innermost frame's pc.
    Breakpoint,
    /// A step ([`Action::StepIn`] / `StepOver` / `StepOut`) reached a new line.
    Step,
    /// A pause request ([`PauseHandle`]) was honoured.
    Pause,
    /// The language stopped on its own (JS `debugger;`, [`stop`]).
    Trap,
    /// Trace events ([`DebugSlot::trace`]): a frame starts, a line starts, a `Return` runs.
    Call,
    Line,
    Return,
    /// A value is thrown at the innermost frame's pc; `uncaught` when no handler of the thread
    /// will catch it.
    Exception { value: &'a V, uncaught: bool },
}

impl<V> Event<'_, V> {
    /// Whether the event is a stop (as opposed to a trace event).
    pub fn is_stop(&self) -> bool {
        !matches!(self, Event::Call | Event::Line | Event::Return)
    }
}

/// How execution continues after an event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// Run on (a trace event: keep any step in progress).
    Continue,
    /// Stop at the next line anywhere.
    StepIn,
    /// Stop at the next line of this frame or a caller.
    StepOver,
    /// Stop at the next line of a caller.
    StepOut,
    /// Suspend the thread here (Luau's `lua_break`); when resumed, the same breakpoint or trap
    /// reports again. Only on a coroutine thread's outermost loop.
    Suspend,
}

/// A debugger: installed in the language's [`DebugSlot`].
pub trait Debugger<L: Lang> {
    /// An event on thread `th`; the innermost frame is where it happened.
    fn event(&mut self, lang: &mut L, th: &mut Thread<L>, ev: Event<'_, L::Value>) -> Action;
    /// The language loaded a chunk ([`loaded`]): set its breakpoints.
    fn loaded(&mut self, lang: &mut L, proto: &Rc<Proto<L>>) {
        let _ = (lang, proto);
    }
}

/// Asks a running program to stop at its next line (from any OS thread).
#[derive(Clone, Default)]
pub struct PauseHandle(Arc<AtomicBool>);

impl PauseHandle {
    pub fn pause(&self) {
        self.0.store(true, Ordering::Relaxed);
    }
    fn take(&self) -> bool {
        self.0.load(Ordering::Relaxed) && self.0.swap(false, Ordering::Relaxed)
    }
    fn pending(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

/// Where a language keeps its debugger ([`Lang::debug_slot`]).
pub struct DebugSlot<L: Lang> {
    hook: Option<Box<dyn Debugger<L>>>,
    pause: PauseHandle,
    /// [`trace`] bits.
    pub trace: u32,
    /// Registered prototypes are instrumented.
    twins: bool,
    roots: Vec<Rc<Proto<L>>>,
}

impl<L: Lang> Default for DebugSlot<L> {
    fn default() -> Self {
        DebugSlot {
            hook: None,
            pause: PauseHandle::default(),
            trace: 0,
            twins: false,
            roots: Vec::new(),
        }
    }
}

impl<L: Lang> DebugSlot<L> {
    /// Install the debugger.
    pub fn attach(&mut self, d: Box<dyn Debugger<L>>) {
        self.hook = Some(d);
    }

    /// Whether a debugger is installed.
    pub fn attached(&self) -> bool {
        self.hook.is_some()
    }

    pub fn pause_handle(&self) -> PauseHandle {
        self.pause.clone()
    }

    /// The chunks registered with [`loaded`] while a debugger was attached.
    pub fn roots(&self) -> &[Rc<Proto<L>>] {
        &self.roots
    }
}

/// Remove the debugger: frame entries run the plain prototypes again (breakpoints stay).
pub fn detach<L: Lang>(lang: &mut L) -> Option<Box<dyn Debugger<L>>> {
    let slot = lang.debug_slot()?;
    let roots = std::mem::take(&mut slot.roots);
    slot.twins = false;
    slot.trace = 0;
    let hook = slot.hook.take();
    for r in &roots {
        walk(r, &mut |p| untrap(p));
    }
    hook
}

/// The language loaded chunk `p`: with a debugger attached it is registered (instrumented
/// when stepping or tracing is on) and the debugger is told.
pub fn loaded<L: Lang>(lang: &mut L, p: &Rc<Proto<L>>) {
    let Some(slot) = lang.debug_slot() else { return };
    if slot.hook.is_none() {
        return;
    }
    slot.roots.push(p.clone());
    if slot.twins {
        walk(p, &mut |q| trap(q));
    }
    with_hook(lang, |d, lang| d.loaded(lang, p));
}

/// Instrument every registered prototype (stepping, pause or tracing begins).
pub fn enable_twins<L: Lang>(lang: &mut L) {
    let Some(slot) = lang.debug_slot() else { return };
    if slot.twins || L::DEBUG_TRAP.is_none() {
        return;
    }
    slot.twins = true;
    for r in slot.roots.clone() {
        walk(&r, &mut |q| trap(q));
    }
}

fn with_hook<L: Lang, R>(lang: &mut L, f: impl FnOnce(&mut dyn Debugger<L>, &mut L) -> R) -> Option<R> {
    let mut hook = lang.debug_slot()?.hook.take()?;
    let r = f(&mut *hook, lang);
    if let Some(slot) = lang.debug_slot() {
        if slot.hook.is_none() {
            slot.hook = Some(hook);
        }
    }
    Some(r)
}

// ---- twins --------------------------------------------------------------------------------------

/// Build `p`'s twin (traps before line starts and `Return`s) if the language supports it.
fn twin_of<L: Lang>(p: &Proto<L>) -> Option<Rc<Twin<L>>> {
    if let Some(t) = p.debug.twin() {
        return Some(t);
    }
    let trap_word = L::DEBUG_TRAP?;
    let mut map_out = Vec::new();
    let built = super::instrument::instrument(
        p,
        trap_word,
        |pc, i| p.is_line_start(pc) || matches!(i.op(), Some(Op::Return | Op::TailCall)) || L::debug_trap_at(p, pc),
        |map| {
            map_out = map.to_vec();
            L::twin_data(p, map)
        },
    );
    let tp = built.ok()?;
    tp.tier.fstate.set(crate::exec::tier::FS_DEAD);
    let t = Rc::new(Twin {
        proto: Rc::new(tp),
        map: map_out.iter().map(|&m| m as u32).collect(),
    });
    for pc in breakpoints(p) {
        patch_break(&t.proto, twin_insn(&t, pc));
    }
    *p.debug.twin.borrow_mut() = Some(t.clone());
    Some(t)
}

/// `p`'s debugging twin, built on first use (a language running its own tracer on it).
pub fn twin<L: Lang>(p: &Proto<L>) -> Option<Rc<Twin<L>>> {
    twin_of(p)
}

/// Frame entries of `p` switch to its twin.
fn trap<L: Lang>(p: &Proto<L>) {
    if p.debug.trapped() || twin_of(p).is_none() {
        return;
    }
    let lock = !p.debug.locked();
    p.debug.trapped.set(true);
    if lock {
        super::jit::debug_lock(p);
    }
}

fn untrap<L: Lang>(p: &Proto<L>) {
    if !p.debug.trapped() {
        return;
    }
    p.debug.trapped.set(false);
    if !p.debug.locked() {
        super::jit::debug_unlock(p);
    }
}

/// Switch frame `i` of `th` (running a trapped prototype) to its twin; `pc` maps when `remap`
/// (a frame that already ran). False when it cannot.
fn to_twin<L: Lang>(lang: &mut L, th: &mut Thread<L>, i: usize, remap: bool) -> bool {
    let f = th.frames[i];
    // SAFETY: the closure lives while its frame does.
    let c: &Closure<L> = unsafe { &*f.closure };
    let p = &c.proto;
    if !p.debug.trapped() {
        return false;
    }
    let Some(t) = p.debug.twin() else { return false };
    let pc = f.pc as usize;
    let npc = if remap {
        match t.map.get(pc) {
            Some(&m) if m != u32::MAX && (pc == 0 || p.is_start(pc)) => m,
            _ => return false,
        }
    } else {
        0
    };
    let tc = Closure {
        proto: t.proto.clone(),
        upvals: c.upvals.clone(),
    };
    let v = lang.new_closure_in(c, tc);
    let ptr = match L::callee(&v) {
        Callee::Closure(cl) => cl as *const Closure<L>,
        _ => return false,
    };
    let extent = f.base as usize + t.proto.max_stack as usize;
    th.ensure(extent);
    th.stack[f.func as usize] = v;
    let fr = &mut th.frames[i];
    fr.closure = ptr;
    fr.pc = npc;
    fr.extent = fr.extent.max(extent as u32);
    true
}

/// A frame of a trapped prototype was just pushed: run its twin instead.
#[cold]
#[inline(never)]
pub(super) fn enter_twin<L: Lang>(lang: &mut L, th: &mut Thread<L>) {
    let i = th.frames.len() - 1;
    // A spliced prototype's twin is its original, which can have a twin of its own.
    while to_twin(lang, th, i, false) {}
}

/// A function whose code `p` runs in place was patched or trapped: calls of `p` run the
/// prototype it was made from, which calls that function.
pub(super) fn leave_spliced<L: Lang>(p: &Proto<L>) {
    let Some(proto) = p.splice.origin() else { return };
    *p.debug.twin.borrow_mut() = Some(Rc::new(Twin { proto, map: Box::default() }));
    trap(p);
}

/// Undo [`leave_spliced`] once none of `p`'s functions is locked.
pub(super) fn resume_spliced<L: Lang>(p: &Proto<L>) {
    if p.debug.trapped() && p.functions().all(|f| !f.debug.locked()) {
        untrap(p);
    }
}

/// Move the frames this loop owns (from its stop frame; the innermost only when `inner`, the
/// loop reloading it) onto their twins. Whether the innermost moved.
fn rebase<L: Lang>(lang: &mut L, th: &mut Thread<L>, inner: bool) -> bool {
    let n = th.frames.len();
    let from = (th.loop_stop as usize).min(n);
    let mut moved = false;
    for i in from..n {
        if i + 1 == n && !inner {
            break;
        }
        let done = to_twin(lang, th, i, true);
        if i + 1 == n {
            moved = done;
        }
    }
    moved
}

// ---- per-thread state ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StepKind {
    In,
    Over,
    Out,
}

#[derive(Clone, Copy, Debug)]
struct Step {
    kind: StepKind,
    depth: u32,
}

/// A thread's debugging state.
#[derive(Default)]
pub(super) struct ThreadDebug {
    step: Option<Step>,
    /// The frame (depth, base) of the last trap: a trap at pc 0 of another frame is a call.
    last: (u32, u32),
    /// The next `BREAK` at `(depth, pc)` runs without reporting.
    skip: Option<(u32, u32)>,
    /// Suspended at a breakpoint or trap (the innermost frame's pc is that instruction).
    pub(super) broken: bool,
}

impl<L: Lang> Thread<L> {
    /// Requests for the next loop poll ([`attn`] bits). The word sits at a fixed offset native
    /// code may poll.
    pub fn attention(&self) -> u32 {
        self.attention
    }

    pub fn request_attention(&mut self, bits: u32) {
        self.attention |= bits;
    }

    pub fn clear_attention(&mut self, bits: u32) {
        self.attention &= !bits;
    }

    /// The attention word's address, for raising [`attn::POLL`] from code that cannot reach the
    /// thread (an allocator crossing a collection threshold inside a native call). Valid while
    /// the thread neither moves nor drops; write it only while the thread runs on this OS
    /// thread and no native code is executing (from hooks and helpers).
    pub fn attention_ptr(&mut self) -> *mut u32 {
        &mut self.attention
    }

    /// Whether the thread is suspended at a breakpoint or trap ([`Action::Suspend`]).
    pub fn suspended_in_debugger(&self) -> bool {
        self.debug.broken
    }
}

/// Apply a stop's action; true to suspend.
fn apply<L: Lang>(lang: &mut L, th: &mut Thread<L>, a: Action, stop: bool) -> bool {
    let kind = match a {
        Action::Suspend => return true,
        Action::Continue => {
            if stop {
                th.debug.step = None;
            }
            return false;
        }
        Action::StepIn => StepKind::In,
        Action::StepOver => StepKind::Over,
        Action::StepOut => StepKind::Out,
    };
    th.debug.step = Some(Step {
        kind,
        depth: th.frames.len() as u32,
    });
    enable_twins(lang);
    false
}

fn deliver<L: Lang>(lang: &mut L, th: &mut Thread<L>, ev: Event<'_, L::Value>) -> Action {
    with_hook(lang, |d, lang| d.event(lang, th, ev)).unwrap_or(Action::Continue)
}

fn suspendable<L: Lang>(th: &Thread<L>) -> bool {
    th.yieldable && th.nest == 1
}

// ---- loop entry points --------------------------------------------------------------------------

/// What the loop does after a `BREAK`.
pub(super) enum BreakFlow {
    /// Run this original word.
    Run(u32),
    /// The innermost frame moved onto its twin: reload it.
    Reload,
    /// Suspend the thread with the frame's pc at the `BREAK`.
    Suspend,
}

/// The loop reached a `BREAK` at `pc` of the innermost frame (its pc saved there).
#[cold]
#[inline(never)]
pub(super) fn on_break<L: Lang>(lang: &mut L, th: &mut Thread<L>, pc: usize) -> Result<BreakFlow, L::Value> {
    let f = *th.frames.last().expect("frame");
    let p = f.proto();
    let orig = p.debug.original(pc).unwrap_or(Op::Nop as u32);
    let depth = th.frames.len() as u32;
    th.debug.broken = false;
    if th.debug.skip.take() == Some((depth, pc as u32)) {
        return Ok(BreakFlow::Run(orig));
    }
    let a = deliver(lang, th, Event::Breakpoint);
    if apply(lang, th, a, true) {
        if !suspendable(th) {
            return Err(lang.vm_error(VmError::YieldOutside));
        }
        th.debug.broken = true;
        return Ok(BreakFlow::Suspend);
    }
    if th.debug.step.is_some() && rebase(lang, th, true) {
        let nf = *th.frames.last().expect("frame");
        let np = nf.proto();
        // Run the twin's copy of this instruction (past its trap) without reporting again.
        let t = p.debug.twin().expect("twin");
        let at = twin_insn(&t, pc);
        th.frames.last_mut().expect("frame").pc = at as u32;
        if np.debug.original(at).is_some() {
            th.debug.skip = Some((depth, at as u32));
        }
        return Ok(BreakFlow::Reload);
    }
    Ok(BreakFlow::Run(orig))
}

/// Whether a loop poll would move frames onto their twins (a debugger is installed and a pause
/// or [`ATTN_DEBUG`] is pending): native code polling at a loop header exits to the
/// interpreter, whose next backedge serves it.
pub(super) fn wanted<L: Lang>(lang: &mut L, th: &Thread<L>) -> bool {
    lang.debug_slot()
        .is_some_and(|slot| slot.hook.is_some() && (slot.pause.pending() || th.attention & ATTN_DEBUG != 0))
}

/// A due backedge (the frame's pc saved): honour a pause request or [`ATTN_DEBUG`]. True when
/// the innermost frame moved onto its twin (the loop reloads it).
#[cold]
#[inline(never)]
pub(super) fn poll<L: Lang>(lang: &mut L, th: &mut Thread<L>) -> bool {
    let Some(slot) = lang.debug_slot() else { return false };
    if slot.hook.is_none() || !(slot.pause.pending() || th.attention & ATTN_DEBUG != 0) {
        return false;
    }
    th.attention &= !ATTN_DEBUG;
    enable_twins(lang);
    rebase(lang, th, true)
}

/// The language's trap op ([`Lang::DEBUG_TRAP`]) in a twin: call it from [`Lang::ext`].
pub fn trap_op<L: Lang>(lang: &mut L, th: &mut Thread<L>, cx: &ExtCtx<'_, L>) -> Result<ExtFlow<L::Value>, L::Value> {
    let Some(slot) = lang.debug_slot() else { return Ok(ExtFlow::Next) };
    if slot.hook.is_none() {
        return Ok(ExtFlow::Next);
    }
    let tr = slot.trace;
    let pause = slot.pause.clone();
    th.debug.broken = false;
    let p = cx.proto;
    let pc = cx.pc;
    let depth = th.frames.len() as u32;
    let base = cx.base as u32;
    let call = pc == 0 && th.debug.last != (depth, base);
    th.debug.last = (depth, base);
    let line = p.is_line_start(pc);
    let next = p.code.get(pc + 1).copied().unwrap_or(0);
    let at_break = op_of(next) == super::debug::BREAK;
    let ret = !at_break && matches!(super::op::Op::from_u8(op_of(next)), Some(Op::Return | Op::TailCall));
    rebase(lang, th, false);
    let saved = th.frames.last().expect("frame").pc;
    th.frames.last_mut().expect("frame").pc = pc as u32;
    let mut evs: [Option<(Event<'_, L::Value>, bool)>; 4] = [None, None, None, None];
    if tr & trace::CALL != 0 && call {
        evs[0] = Some((Event::Call, false));
    }
    if tr & trace::LINE != 0 && line {
        evs[1] = Some((Event::Line, false));
    }
    if tr & trace::RETURN != 0 && ret {
        evs[2] = Some((Event::Return, false));
    }
    if !at_break {
        if pause.take() {
            evs[3] = Some((Event::Pause, true));
        } else if let (Some(s), true) = (th.debug.step, line) {
            let stop = match s.kind {
                StepKind::In => true,
                StepKind::Over => depth <= s.depth,
                StepKind::Out => depth < s.depth,
            };
            if stop {
                evs[3] = Some((Event::Step, true));
            }
        }
    }
    for (ev, stop) in evs.into_iter().flatten() {
        let a = deliver(lang, th, ev);
        if apply(lang, th, a, stop) {
            th.debug.broken = true;
            return Ok(ExtFlow::Suspend {
                s: Suspend::Yield(L::Value::default()),
                dst: 0,
                want: 0,
            });
        }
    }
    if let Some(f) = th.frames.last_mut() {
        f.pc = saved;
    }
    Ok(ExtFlow::Next)
}

/// Stop in the debugger from an extension op at `pc` (JS `debugger;`): [`Event::Trap`]. A step
/// asked for takes effect at the next line of an instrumented prototype.
pub fn stop<L: Lang>(lang: &mut L, th: &mut Thread<L>, pc: usize) {
    if !lang.debug_slot().is_some_and(|s| s.hook.is_some()) {
        return;
    }
    let saved = th.frames.last().map(|f| f.pc);
    if let Some(f) = th.frames.last_mut() {
        f.pc = pc as u32;
    }
    let a = deliver(lang, th, Event::Trap);
    apply(lang, th, a, true);
    rebase(lang, th, false);
    if let (Some(f), Some(s)) = (th.frames.last_mut(), saved) {
        f.pc = s;
    }
}

/// A throw raised at `pc` of the innermost frame.
#[cold]
#[inline(never)]
pub(super) fn on_throw<L: Lang>(lang: &mut L, th: &mut Thread<L>, exc: &L::Value, pc: usize) {
    if !lang.debug_slot().is_some_and(|s| s.hook.is_some() && s.trace & trace::EXCEPTION != 0) {
        return;
    }
    let Some(uncaught) = lang.throw_event(th, exc) else { return };
    let saved = th.frames.last().map(|f| f.pc);
    if let Some(f) = th.frames.last_mut() {
        f.pc = pc as u32;
    }
    let a = deliver(lang, th, Event::Exception { value: exc, uncaught });
    let a = if a == Action::Suspend { Action::Continue } else { a };
    apply(lang, th, a, true);
    if let (Some(f), Some(s)) = (th.frames.last_mut(), saved) {
        f.pc = s;
    }
}

// ---- inspection ---------------------------------------------------------------------------------

/// A frame as a debugger sees it.
pub struct DebugFrame<'a, L: Lang> {
    /// 0 is the innermost.
    pub level: usize,
    pub proto: &'a Proto<L>,
    pub closure: &'a Closure<L>,
    /// The slot of the function value and the frame's register 0.
    pub func: usize,
    pub base: usize,
    /// The instruction it runs (a caller: its call).
    pub pc: usize,
    pub line: u32,
    /// Arguments past the parameters (vararg functions).
    pub nvarargs: usize,
}

/// A local variable of a frame.
#[derive(Clone)]
pub struct Local<V> {
    pub name: Rc<str>,
    /// Its absolute slot.
    pub slot: usize,
    pub cell: bool,
    pub value: V,
}

impl<L: Lang> Thread<L> {
    /// The frames, innermost first, with the pc each runs.
    pub fn debug_frames(&self) -> Vec<DebugFrame<'_, L>> {
        let n = self.frames.len();
        self.frames
            .iter()
            .rev()
            .enumerate()
            .map(|(level, f)| {
                let p = f.proto();
                let pc = if level == 0 && (self.nest != 0 || self.debug.broken) {
                    f.pc as usize
                } else {
                    p.insn_start((f.pc as usize).saturating_sub(1))
                };
                let _ = n;
                DebugFrame {
                    level,
                    proto: p,
                    // SAFETY: the closure lives while its frame does.
                    closure: unsafe { &*f.closure },
                    func: f.func as usize,
                    base: f.base as usize,
                    pc,
                    line: p.line_at(pc),
                    nvarargs: f.nvarargs as usize,
                }
            })
            .collect()
    }

    fn read(&self, slot: usize, cell: bool) -> L::Value {
        let v = self.stack.get(slot).cloned().unwrap_or_default();
        if cell {
            L::cell_get(&v)
        } else {
            v
        }
    }

    /// The local variables active in frame `level`, in declaration order.
    pub fn frame_locals(&self, level: usize) -> Vec<Local<L::Value>> {
        let frames = self.debug_frames();
        let Some(f) = frames.get(level) else { return Vec::new() };
        f.proto
            .locals_at(f.pc)
            .map(|l| Local {
                name: l.name.clone(),
                slot: f.base + l.reg as usize,
                cell: l.cell,
                value: self.read(f.base + l.reg as usize, l.cell),
            })
            .collect()
    }

    /// Local `n` (1-based) active in frame `level` (`lua_getlocal`).
    pub fn getlocal(&self, level: usize, n: usize) -> Option<(Rc<str>, L::Value)> {
        let l = self.frame_locals(level).into_iter().nth(n.checked_sub(1)?)?;
        Some((l.name, l.value))
    }

    /// Write local `n` (1-based) of frame `level` (`lua_setlocal`); its name.
    pub fn setlocal(&mut self, level: usize, n: usize, v: L::Value) -> Option<Rc<str>> {
        let l = self.frame_locals(level).into_iter().nth(n.checked_sub(1)?)?;
        self.write_local(&l, v);
        Some(l.name)
    }

    /// Write a local found by [`Thread::frame_locals`].
    pub fn write_local(&mut self, l: &Local<L::Value>, v: L::Value) {
        if l.cell {
            L::cell_set(&self.stack[l.slot], v);
        } else {
            self.stack[l.slot] = v;
        }
    }

    /// Argument `n` (1-based) of frame `level`, varargs included (`lua_getargument`).
    pub fn getargument(&self, level: usize, n: usize) -> Option<L::Value> {
        let frames = self.debug_frames();
        let f = frames.get(level)?;
        let np = f.proto.nparams as usize;
        if n == 0 {
            return None;
        }
        if n <= np {
            return Some(self.read(f.base + n - 1, false));
        }
        if f.proto.vararg && n < f.base - f.func {
            return Some(self.read(f.func + n, false));
        }
        None
    }
}

/// The upvalues of `c` with their names (empty names when the compiler gave none); cells read
/// through.
pub fn upvalues<L: Lang>(c: &Closure<L>) -> Vec<(Rc<str>, L::Value)> {
    (0..c.upvals.len()).filter_map(|i| upvalue(c, i)).collect()
}

/// Upvalue `i` (0-based) of `c`.
pub fn upvalue<L: Lang>(c: &Closure<L>, i: usize) -> Option<(Rc<str>, L::Value)> {
    let v = c.upvals.get(i)?;
    let info = c.proto.debug.upvals.get(i);
    let name = info.map_or_else(|| Rc::from(""), |u| u.name.clone());
    let v = if info.is_some_and(|u| u.cell) { L::cell_get(v) } else { v.clone() };
    Some((name, v))
}

/// Write upvalue `i` of `c` (only cells can change). Whether it did.
pub fn set_upvalue<L: Lang>(c: &Closure<L>, i: usize, v: L::Value) -> bool {
    match (c.upvals.get(i), c.proto.debug.upvals.get(i)) {
        (Some(cell), Some(u)) if u.cell => {
            L::cell_set(cell, v);
            true
        }
        _ => false,
    }
}
