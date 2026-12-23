//! The VM side of the JIT contract: the tier state machine (call and backedge counters,
//! thresholds, function-tier states, compile budgets, starvation backoff, background compile
//! results, code eviction epochs), the exit word native code returns, helper statuses, the
//! frame header native code runs against, and the safepoint budget.
//!
//! A language's JIT front end (bytecode → `lumen-codegen` IR) and what its frame tail holds
//! stay with the language.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

// ---- exit word and helper status -------------------------------------------------------------

/// Resume the interpreter at the exit pc with the materialized stack.
pub const EXIT_RESUME: u64 = 0;
/// Throw the frame's pending exception at the exit pc (after pushing the materialized stack).
pub const EXIT_THROW: u64 = 1;
/// Return `stack[0]` from the function (`exit_depth == 1`).
pub const EXIT_RETURN: u64 = 2;
/// An entry guard failed; nothing ran. The interpreter continues where it entered.
pub const EXIT_ENTRY_FAIL: u64 = 3;

/// The exit word native code returns: `(pc << 8) | kind`, `kind` one of the `EXIT_*` values.
#[inline(always)]
pub const fn exit(pc: usize, kind: u64) -> u64 {
    ((pc as u64) << 8) | kind
}

/// The `EXIT_*` kind of an exit word.
#[inline(always)]
pub const fn exit_kind(word: u64) -> u64 {
    word & 0xff
}

/// The pc of an exit word.
#[inline(always)]
pub const fn exit_pc(word: u64) -> usize {
    (word >> 8) as usize
}

/// A helper returned normally.
pub const STATUS_OK: u32 = 0;
/// A helper threw: the exception is in the frame's `exception`.
pub const STATUS_THROW: u32 = 1;

/// Loop turns between safepoints: [`JitFrame::budget`]'s start and reset value. Its low byte is
/// 0 (see the header invariant on [`JitFrame`]).
pub const SAFEPOINT_BUDGET: i64 = 1 << 12;

/// Function entries between safepoints ([`Lang::SAFEPOINTS`](crate::bytecode::Lang::SAFEPOINTS)):
/// a thread's entry budget, counted down by the interpreter's calls and native code's prologues,
/// so recursion without loops still polls.
pub const ENTRY_BUDGET: i32 = 1 << 10;

// ---- the frame header ------------------------------------------------------------------------

/// The frame native code runs against: a fixed header, then the language's tail `T`. Field
/// offsets are part of the code generator's contract (each language exports them as constants
/// computed with `offset_of!`).
///
/// `V` is the language's 16-byte value, `H` its interpreter state, `C` its code unit. With a
/// 16-byte `V` on a 64-bit host every 16-byte-aligned header word is either `exception`, a
/// counter whose first byte stays small on the returning path, or padding: a language whose
/// value tags 0..=4 are trivially droppable can keep frames on a shadow stack without clearing
/// them (JS does).
#[repr(C)]
pub struct JitFrame<V, H, C, T> {
    /// The pending exception after a helper returned [`STATUS_THROW`].
    pub exception: V,
    /// Loop turns left before the next safepoint: native code decrements it at every backedge
    /// and calls the language's safepoint helper when it drops to zero or below (GC and
    /// interrupts). The helper resets it.
    pub budget: i64,
    /// The frame's slots.
    pub slots: *mut V,
    /// Live entries of `stack` at exit (written by native code).
    pub exit_depth: u64,
    /// The code unit's constants.
    pub consts: *const V,
    /// At a resume exit inside handlers the native code pushed itself: 1 + the index of their
    /// handler set (0 = none).
    pub exit_hset: u64,
    /// The operand-stack area native code materializes into.
    pub stack: *mut V,
    /// A language-defined word (JS: the running activation's canonical call flags).
    pub canon: u64,
    pub interp: *mut H,
    /// Which entry to take: 0 = the start, `k` = the `k`-th resume point.
    pub resume: u64,
    pub chunk: *const C,
    pub pad2: u64,
    /// The language's part of the frame.
    pub tail: T,
}

// ---- tier thresholds and states --------------------------------------------------------------

/// Backward jumps a code unit takes between looks at its loops (a power of two, minus one).
pub const TICK_MASK: u32 = (1 << 10) - 1;
/// Loop turns and calls of a unit before its first loop compiles. More in the browser, where a
/// compile is a WebAssembly module round trip through the embedder (about 0.15 ms against tens of
/// microseconds natively).
pub const LOOP_HEAT: u32 = if cfg!(target_family = "wasm") { 1 << 12 } else { TICK_MASK + 1 };
/// Loop turns and calls before the first compile of a program, in the browser.
pub const FIRST_LOOP_HEAT: u32 = 4 * LOOP_HEAT;
/// Entry-guard failures (a local changed kind) before a unit is recompiled for the new kinds.
pub const MAX_ENTRY_FAILS: u32 = 16;
/// Compilations a unit gets before it stays interpreted.
pub const MAX_COMPILES: u32 = 3;
/// Backedges per call below which a hot loop leaves its function to the whole-function tier.
pub const FEW_TRIPS: u32 = 8;
/// Calls between looks at a whole function (a power of two, minus one). Fewer in the browser,
/// where code that runs once a frame takes seconds to make a thousand calls: a look can put its
/// callees in place, which is cheap; when to compile it is up to the counter's value.
pub const CALL_MASK: u32 = if cfg!(target_family = "wasm") { (1 << 7) - 1 } else { (1 << 10) - 1 };
/// Calls per bytecode op a function makes before its first compile: compiling costs tens of
/// microseconds per op while interpreting one costs tens of nanoseconds, so a large function,
/// which runs only part of its ops per call, needs proportionally more calls.
/// Four times as many in the browser (see [`LOOP_HEAT`]).
pub const FN_CALLS_PER_OP: u32 = if cfg!(target_family = "wasm") { 64 } else { 16 };
/// Resume exits at one pc before its speculation there is widened.
pub const DEOPT_LIMIT: u32 = 32;
/// Eviction rounds after a failed executable allocation (each frees twice the bytes asked).
pub const EVICT_ROUNDS: usize = 3;
/// Retries of a compile that found no executable memory back off by this many calls (or loop
/// ticks), doubling per failure up to `1 << STARVED_MAX_SHIFT` times.
pub const STARVED_BACKOFF: u32 = 1 << 10;
pub const STARVED_MAX_SHIFT: u32 = 6;
/// Calls between looks at whether a background compile finished (a power of two, minus one).
pub const POLL_MASK: u32 = (1 << 6) - 1;

/// Function-tier states ([`TierCounters::fstate`]): not compiled.
pub const FS_COLD: u8 = 0;
/// Native code exists: every entry runs it.
pub const FS_CODE: u8 = 1;
/// Compile at the next entry (after a widening, or asked for by a hot loop).
pub const FS_PENDING: u8 = 2;
/// Never compile (unsupported, or out of compiles).
pub const FS_DEAD: u8 = 3;
/// A background compile is in flight: entries only poll it and keep interpreting.
pub const FS_COMPILING: u8 = 4;

/// A code unit's hotness counters and function-tier state, read inline by the interpreter at
/// entries and backward jumps.
#[derive(Default)]
pub struct TierCounters {
    /// Backward jumps taken.
    pub ticks: Cell<u32>,
    /// Some loop of the unit has native code: backward jumps then look the loop up every time.
    pub has_code: Cell<bool>,
    /// Entries (the whole-function tier's hotness counter).
    pub calls: Cell<u32>,
    /// `FS_*`.
    pub fstate: Cell<u8>,
    /// Bumped whenever native code of the unit is discarded or its tiers are reset: a
    /// background compile built before that is dropped instead of installed.
    pub generation: Cell<u32>,
}

impl TierCounters {
    /// The inline check at a frame's entry: count the call and report whether the entry hook
    /// has anything to do (function code to run, or a look at compiling one: every
    /// `CALL_MASK + 1` calls, when pending, every `POLL_MASK + 1` calls while compiling, once a
    /// loop of the unit has code, or always when `eager`).
    #[inline(always)]
    pub fn entry_due(&self, eager: impl FnOnce() -> bool) -> bool {
        let st = self.fstate.get();
        if st == FS_CODE {
            return true;
        }
        let c = self.calls.get().wrapping_add(1);
        self.calls.set(c);
        st != FS_DEAD
            && (c & CALL_MASK == 0
                || st == FS_PENDING
                || (st == FS_COMPILING && c & POLL_MASK == 0)
                || self.has_code.get()
                || eager())
    }

    /// What [`entry_due`](Self::entry_due) would answer, without counting the entry.
    #[inline(always)]
    pub fn entry_is_due(&self, eager: impl FnOnce() -> bool) -> bool {
        // Any state but [`FS_COLD`] is left to `entry_due`.
        (self.fstate.get() != FS_COLD) | self.has_code.get()
            || self.calls.get().wrapping_add(1) & CALL_MASK == 0
            || eager()
    }

    /// Count an entry that [`entry_is_due`](Self::entry_is_due) found nothing due at.
    #[inline(always)]
    pub fn count_entry(&self) {
        self.calls.set(self.calls.get().wrapping_add(1));
    }

    /// The inline check at a backward jump: count the tick and report whether the backedge
    /// hook has anything to do (a tick boundary, loop code exists, or `eager`).
    #[inline(always)]
    pub fn backedge_due(&self, eager: impl FnOnce() -> bool) -> bool {
        let t = self.ticks.get().wrapping_add(1);
        self.ticks.set(t);
        t & TICK_MASK == 0 || self.has_code.get() || eager()
    }

    /// Whether `ticks` is on a tick boundary (a look at compiling is due).
    #[inline(always)]
    pub const fn tick_boundary(ticks: u32) -> bool {
        ticks & TICK_MASK == 0
    }

    /// Discard background compiles built before now.
    #[inline]
    pub fn invalidate(&self) {
        self.generation.set(self.generation.get().wrapping_add(1));
    }

    /// The function code was retired after `compiles` compiles: recompile at the next entry, or
    /// stay interpreted when out of compiles. An in-flight compile (`compiling`) settles the
    /// state itself when it is polled.
    #[inline]
    pub fn retired(&self, compiles: u32, compiling: bool) {
        self.invalidate();
        if !compiling {
            self.fstate.set(if compiles >= MAX_COMPILES {
                FS_DEAD
            } else {
                FS_PENDING
            });
        }
    }

    /// Back to cold, counters cleared (all native code of the unit was released).
    pub fn reset(&self) {
        self.has_code.set(false);
        self.fstate.set(FS_COLD);
        self.ticks.set(0);
        self.calls.set(0);
    }
}

/// Count a resume exit at `pc` in `deopts` (`(pc, count)`, at most 64 pcs tracked): true once
/// it has happened [`DEOPT_LIMIT`] times.
pub fn note_deopt(deopts: &mut Vec<(u32, u32)>, pc: usize) -> bool {
    let count = match deopts.iter_mut().find(|d| d.0 as usize == pc) {
        Some(d) => {
            d.1 = d.1.saturating_add(1);
            d.1
        }
        None => {
            if deopts.len() >= 64 {
                return false;
            }
            deopts.push((pc as u32, 1));
            1
        }
    };
    count == DEOPT_LIMIT
}

/// The backoff of a unit whose compiles found no executable memory. Times are in the unit's own
/// clock (calls or backedge ticks); `freed` generations come from the executable allocator
/// (`lumen_os::jitmem::exec_freed_generation`).
#[derive(Clone, Copy, Default, Debug)]
pub struct Starvation {
    /// `(soon, at, freed)`: retry at `at`, or already at `soon` once memory was freed since the
    /// failure (`freed` is the generation it failed at).
    window: Option<(u32, u32, u64)>,
    failures: u32,
}

impl Starvation {
    /// Whether a retry still waits at `now`. `freed` is read only when it decides.
    pub fn waits(&self, now: u32, freed: impl FnOnce() -> u64) -> bool {
        let Some((soon, at, failed_at)) = self.window else {
            return false;
        };
        let before = |t: u32| (now.wrapping_sub(t) as i32) < 0;
        before(at) && (before(soon) || freed() == failed_at)
    }

    /// Whether a compile has failed for memory since the last success.
    pub fn is_starved(&self) -> bool {
        self.window.is_some()
    }

    /// A compile failed for memory at `now`: back off by `unit << (failures - 1)` (capped),
    /// or `unit / 8` once memory is freed (`freed` is the current generation).
    pub fn fail(&mut self, now: u32, unit: u32, freed: u64) {
        self.failures = self.failures.saturating_add(1);
        let wait = unit << (self.failures - 1).min(STARVED_MAX_SHIFT);
        self.window = Some((now.wrapping_add(unit / 8), now.wrapping_add(wait), freed));
    }

    /// A compile succeeded, or the unit's code was reset.
    pub fn clear(&mut self) {
        *self = Starvation::default();
    }
}

/// The result of a compile running on a background thread, published once.
pub struct CompileSlot<T> {
    done: AtomicBool,
    result: Mutex<Option<T>>,
}

impl<T> Default for CompileSlot<T> {
    fn default() -> Self {
        CompileSlot {
            done: AtomicBool::new(false),
            result: Mutex::new(None),
        }
    }
}

impl<T> CompileSlot<T> {
    /// Publish the result (the compile thread).
    pub fn publish(&self, result: T) {
        *self.result.lock().unwrap_or_else(PoisonError::into_inner) = Some(result);
        self.done.store(true, Ordering::Release);
    }

    /// Whether the result was published.
    #[inline]
    pub fn is_done(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }

    /// Take the published result.
    pub fn take(&self) -> Option<T> {
        self.result
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }
}

/// Per-engine state of native-code eviction: the epoch native entries stamp their code with
/// (least recently run code goes first), a pin count holding off releases while native call
/// sequences hold entry addresses, and the executable-memory trim generation last acted on.
pub struct Eviction {
    /// Unique per engine: code is released only by the engine that owns it.
    pub id: u64,
    /// Bumped by every native entry.
    pub epoch: Cell<u64>,
    /// Nonzero while native code holds entry addresses across code that may reach a safe point.
    pub pin: Cell<u32>,
    /// The trim generation last acted on.
    pub trim_seen: Cell<u64>,
    /// The epoch at the engine's last trim: code not run since is cold.
    pub trim_stamp: Cell<u64>,
}

impl Eviction {
    /// `trim_generation`: the executable allocator's current trim generation.
    pub fn new(trim_generation: u64) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Eviction {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            epoch: Cell::new(0),
            pin: Cell::new(0),
            trim_seen: Cell::new(trim_generation),
            trim_stamp: Cell::new(0),
        }
    }

    /// Stamp a native entry: the new epoch.
    #[inline]
    pub fn bump_epoch(&self) -> u64 {
        let e = self.epoch.get() + 1;
        self.epoch.set(e);
        e
    }

    /// Whether releases are held off.
    #[inline]
    pub fn pinned(&self) -> bool {
        self.pin.get() != 0
    }

    /// Hold off releases until the guard drops.
    ///
    /// # Safety
    /// `self` outlives the guard and does not move while it lives.
    #[inline]
    pub unsafe fn pin(&self) -> Pin {
        self.pin.set(self.pin.get() + 1);
        Pin(&self.pin)
    }
}

/// See [`Eviction::pin`].
pub struct Pin(*const Cell<u32>);

impl Drop for Pin {
    fn drop(&mut self) {
        // SAFETY: the caller of `Eviction::pin` keeps the counter alive and in place.
        let pin = unsafe { &*self.0 };
        pin.set(pin.get() - 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exit_word_round_trips() {
        for &(pc, kind) in &[
            (0, EXIT_RESUME),
            (1, EXIT_THROW),
            (12345, EXIT_RETURN),
            ((1usize << 40) + 7, EXIT_ENTRY_FAIL),
        ] {
            let w = exit(pc, kind);
            assert_eq!((exit_pc(w), exit_kind(w)), (pc, kind));
        }
        assert_eq!(exit(3, EXIT_THROW), 0x301);
    }

    #[test]
    fn entry_counter_looks_every_call_mask_calls() {
        let t = TierCounters::default();
        let due = (0..=CALL_MASK).filter(|_| t.entry_due(|| false)).count();
        assert_eq!(due, 1);
        assert_eq!(t.calls.get(), CALL_MASK + 1);
        assert!(t.entry_due(|| true));
        t.fstate.set(FS_PENDING);
        assert!(t.entry_due(|| false));
        t.fstate.set(FS_DEAD);
        assert!(!t.entry_due(|| true));
        t.fstate.set(FS_CODE);
        let calls = t.calls.get();
        assert!(t.entry_due(|| false));
        // Code runs without counting.
        assert_eq!(t.calls.get(), calls);
    }

    #[test]
    fn compiling_state_polls() {
        let t = TierCounters::default();
        t.fstate.set(FS_COMPILING);
        t.calls.set(1);
        let due = (0..=POLL_MASK).filter(|_| t.entry_due(|| false)).count();
        assert_eq!(due, 1);
    }

    #[test]
    fn backedge_counter_and_code() {
        let t = TierCounters::default();
        let due = (0..=TICK_MASK).filter(|_| t.backedge_due(|| false)).count();
        assert_eq!(due, 1);
        assert!(TierCounters::tick_boundary(t.ticks.get()));
        t.has_code.set(true);
        assert!(t.backedge_due(|| false));
        t.reset();
        assert!(!t.has_code.get() && t.ticks.get() == 0 && t.fstate.get() == FS_COLD);
    }

    #[test]
    fn retiring_runs_out_of_compiles() {
        let t = TierCounters::default();
        t.retired(1, false);
        assert_eq!((t.fstate.get(), t.generation.get()), (FS_PENDING, 1));
        t.retired(MAX_COMPILES, false);
        assert_eq!(t.fstate.get(), FS_DEAD);
        t.fstate.set(FS_COMPILING);
        t.retired(1, true);
        assert_eq!((t.fstate.get(), t.generation.get()), (FS_COMPILING, 3));
    }

    #[test]
    fn deopts_count_to_the_limit() {
        let mut d = Vec::new();
        let hits: Vec<bool> = (0..DEOPT_LIMIT + 1).map(|_| note_deopt(&mut d, 9)).collect();
        assert_eq!(hits.iter().filter(|&&h| h).count(), 1);
        assert!(hits[DEOPT_LIMIT as usize - 1]);
        for pc in 0..100 {
            note_deopt(&mut d, 1000 + pc);
        }
        assert_eq!(d.len(), 64);
    }

    #[test]
    fn starvation_backs_off_and_retries_early_after_frees() {
        let mut s = Starvation::default();
        assert!(!s.waits(0, || 0));
        s.fail(100, 64, 5);
        assert!(s.is_starved());
        assert!(s.waits(101, || 5));
        // Memory was freed: retry after `unit / 8`.
        assert!(s.waits(107, || 6) && !s.waits(108, || 6));
        assert!(!s.waits(164, || 5));
        // A second failure doubles the wait.
        s.fail(200, 64, 5);
        assert!(s.waits(327, || 5) && !s.waits(328, || 5));
        s.clear();
        assert!(!s.is_starved() && !s.waits(201, || 5));
    }

    #[test]
    fn compile_slot_publishes_once() {
        let slot = std::sync::Arc::new(CompileSlot::<u32>::default());
        assert!(!slot.is_done());
        let s2 = slot.clone();
        std::thread::spawn(move || s2.publish(7)).join().unwrap();
        assert!(slot.is_done());
        assert_eq!((slot.take(), slot.take()), (Some(7), None));
    }

    #[test]
    fn eviction_pins_and_epochs() {
        let a = Eviction::new(3);
        let b = Eviction::new(3);
        assert_ne!(a.id, b.id);
        assert_eq!(a.trim_seen.get(), 3);
        assert_eq!((a.bump_epoch(), a.bump_epoch()), (1, 2));
        {
            let _p = unsafe { a.pin() };
            let _q = unsafe { a.pin() };
            assert!(a.pinned());
        }
        assert!(!a.pinned());
    }

    #[test]
    fn frame_header_layout() {
        #[repr(C, align(8))]
        struct V16([u8; 16]);
        #[repr(C)]
        struct Tail {
            a: u64,
        }
        type F = JitFrame<V16, (), (), Tail>;
        use std::mem::offset_of as o;
        assert_eq!(o!(F, budget), 16);
        assert_eq!(o!(F, slots), 24);
        assert_eq!(o!(F, exit_depth), 32);
        assert_eq!(o!(F, exit_hset), 48);
        assert_eq!(o!(F, canon), 64);
        assert_eq!(o!(F, resume), 80);
        assert_eq!(o!(F, pad2), 96);
        assert_eq!(o!(F, tail), 104);
        assert_eq!(size_of::<F>(), 112);
        const { assert!(SAFEPOINT_BUDGET & 0xff == 0) };
    }
}
