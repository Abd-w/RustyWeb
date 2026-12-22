//! A JS-level sampling CPU profiler.
//!
//! ## Design
//! A sampler thread ticks at the configured rate. A tick either lands in a *phase* the engine
//! marked with [`phase`] (`(gc)`, `(parse)`, `(compile)`, `(jit-compile)`, `(idle)`, `(lazy-parse)`), where the
//! engine thread cannot sample itself, and is counted there directly, or bumps the thread's
//! pending tick count. The
//! engine thread polls that counter at the safepoints that exist in every tier
//! (`Interp::gc_check_amortized`: function entry and bytecode backedges; `Interp::gc_check`:
//! tree-walker loop turns and the shared loop's safepoints) and, when it is non-zero, records the
//! current JS stack (`Interp::fn_frames`, as stack traces read them) into a per-engine
//! [`Profile`]. Nothing is read from another thread.
//!
//! The sampler thread runs while at least one profile exists in the process and sleeps
//! otherwise ([`crate::Engine::stop_cpu_profile`]); it ticks at the rate of the latest profile
//! started. Disabled cost (no profile anywhere): one relaxed load of a global flag at those
//! safepoints.
//!
//! An embedder can take the samples out as they come ([`crate::Engine::take_cpu_samples`]):
//! interned frames plus the stacks recorded since the previous take, so it can split a profile
//! by whatever brackets it runs JS in ([`crate::Engine::sample_cpu_now`] and
//! [`crate::Engine::discard_cpu_ticks`] at the boundaries).
//!
//! ## Limits
//! Samples land at safepoints, so time is credited to the stack of the next safepoint. A callee
//! without loops that JIT code calls directly, or a callee the JIT inlined, has no safepoint of
//! its own: its time shows under the nearest enclosing function that has one. A gap of more
//! than [`MAX_WEIGHT`] ticks (a long native call, a blocking wait) is credited as `MAX_WEIGHT`.
//! Ticks and phases are per thread: engines profiled on different threads do not mix.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, Weak};

/// What the engine thread is doing when it cannot take a sample itself.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Phase {
    Gc = 1,
    Parse = 2,
    Compile = 3,
    JitCompile = 4,
    Idle = 5,
    LazyParse = 6,
}

const PHASE_NAMES: [&str; 7] = [
    "",
    "(gc)",
    "(parse)",
    "(compile)",
    "(jit-compile)",
    "(idle)",
    "(lazy-parse)",
];

const MAX_WEIGHT: u32 = 16;

/// Some profile exists in the process (the sampler ticks).
static ENABLED: AtomicBool = AtomicBool::new(false);
static SAMPLER: std::sync::Once = std::sync::Once::new();
static SLOTS: Mutex<Vec<Weak<Slot>>> = Mutex::new(Vec::new());
/// Profiles alive in the process; guarded by `WAKE`'s mutex for the 0 <-> 1 transitions.
static ACTIVE: AtomicUsize = AtomicUsize::new(0);
static PERIOD_NS: AtomicU64 = AtomicU64::new(1_000_000);
static WAKE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());
/// Periods the sampler's latest wake counted (more than 1 when the OS timer is coarser than the rate).
static WAKE_TICKS: AtomicU32 = AtomicU32::new(1);

/// The sampler's view of one profiled engine thread.
#[derive(Default)]
pub(crate) struct Slot {
    ticks: AtomicU32,
    phase: AtomicU8,
    phase_ticks: [AtomicU64; 7],
    /// Profiles alive on the thread; the sampler skips a thread with none.
    profiles: AtomicU32,
}

thread_local! {
    static SLOT: RefCell<Option<Arc<Slot>>> = const { RefCell::new(None) };
}

fn with_slot<R>(f: impl FnOnce(&Slot) -> R) -> Option<R> {
    SLOT.try_with(|s| s.borrow().as_deref().map(f)).ok().flatten()
}

/// The current thread's slot, registered with the sampler on first use.
fn thread_slot() -> Arc<Slot> {
    SLOT.with(|s| {
        s.borrow_mut()
            .get_or_insert_with(|| {
                let slot = Arc::new(Slot::default());
                let mut slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
                slots.retain(|w| w.strong_count() > 0);
                slots.push(Arc::downgrade(&slot));
                slot
            })
            .clone()
    })
}

/// Whether a profile is running anywhere in the process.
#[inline(always)]
pub(crate) fn enabled() -> bool {
    ENABLED.load(Relaxed)
}

/// Whether the sampler asked this thread for a sample.
#[inline(always)]
pub(crate) fn pending() -> bool {
    enabled() && slot_pending()
}

// Out of line so the thread-local lookup stays behind the `enabled` test on call hot paths.
#[inline(never)]
fn slot_pending() -> bool {
    with_slot(|s| s.ticks.load(Relaxed) != 0).unwrap_or(false)
}

pub(crate) fn take_ticks() -> u32 {
    // When the OS wakes the sampler less often than the rate asks, each wake counts the periods
    // that passed: allow a sample at least two wakes' worth.
    let cap = MAX_WEIGHT.max(2 * WAKE_TICKS.load(Relaxed));
    with_slot(|s| s.ticks.swap(0, Relaxed))
        .unwrap_or(0)
        .min(cap)
}

/// The rate the sampler ticks at now.
pub fn sampling_hz() -> u32 {
    (1_000_000_000 / PERIOD_NS.load(Relaxed).max(1)) as u32
}

/// Marks the engine thread as busy in `phase` until dropped; its ticks are counted under the
/// phase's pseudo-frame. A no-op unless a profiler is running on this thread.
pub struct PhaseGuard(Option<u8>);

pub fn phase(phase: Phase) -> PhaseGuard {
    if !enabled() {
        return PhaseGuard(None);
    }
    PhaseGuard(with_slot(|s| s.phase.swap(phase as u8, Relaxed)))
}

impl Drop for PhaseGuard {
    fn drop(&mut self) {
        if let Some(prev) = self.0 {
            with_slot(|s| s.phase.store(prev, Relaxed));
        }
    }
}

/// Counts a new profile: sets the rate, wakes (or starts) the sampler.
fn profile_started(hz: u32) {
    PERIOD_NS.store(1_000_000_000 / hz.clamp(1, 20_000) as u64, Relaxed);
    {
        let _g = WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
        ACTIVE.fetch_add(1, Relaxed);
        ENABLED.store(true, Relaxed);
    }
    WAKE.1.notify_all();
    SAMPLER.call_once(|| {
        let spawned = std::thread::Builder::new()
            .name("lumen-cpuprof".into())
            .spawn(sampler_loop);
        if spawned.is_err() {
            let _g = WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
            ENABLED.store(false, Relaxed);
        }
    });
}

fn profile_stopped() {
    let _g = WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
    if ACTIVE.fetch_sub(1, Relaxed) == 1 {
        ENABLED.store(false, Relaxed);
    }
}

/// Ticks once a period; a tick is a period of wall time, so a wake that came late (the OS
/// timer is coarser than the period) counts every period that passed since the previous one.
fn sampler_loop() {
    let mut last = std::time::Instant::now();
    let mut carry: u64 = 0;
    loop {
        if ACTIVE.load(Relaxed) == 0 {
            let mut g = WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
            while ACTIVE.load(Relaxed) == 0 {
                g = WAKE.1.wait(g).unwrap_or_else(|e| e.into_inner());
            }
            last = std::time::Instant::now();
            carry = 0;
        }
        let period = PERIOD_NS.load(Relaxed).max(1);
        let due = last + std::time::Duration::from_nanos(period.saturating_sub(carry));
        let now = std::time::Instant::now();
        if due > now {
            std::thread::sleep(due - now);
        }
        let now = std::time::Instant::now();
        carry += now.saturating_duration_since(last).as_nanos() as u64;
        last = now;
        let n = (carry / period).min(u32::MAX as u64 / 4) as u32;
        if n == 0 {
            continue;
        }
        carry -= n as u64 * period;
        // A wake after a long stall (a suspended process) is not hours of samples.
        let n = n.min(1_000);
        WAKE_TICKS.store(n, Relaxed);
        let slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        for slot in slots.iter().filter_map(Weak::upgrade) {
            if slot.profiles.load(Relaxed) == 0 {
                continue;
            }
            match slot.phase.load(Relaxed) {
                0 => {
                    slot.ticks.fetch_add(n, Relaxed);
                }
                p => {
                    slot.phase_ticks[p as usize].fetch_add(n as u64, Relaxed);
                }
            }
        }
    }
}

/// One interned function (or script) frame.
pub(crate) struct Frame {
    pub name: String,
    pub file: String,
    pub line: u32,
    pub col: u32,
}

impl Frame {
    fn label(&self) -> String {
        let name: String = self
            .name
            .chars()
            .map(|c| if c == ';' || c.is_control() { ' ' } else { c })
            .collect();
        match (self.file.is_empty(), self.line) {
            (true, _) => name,
            (false, 0) => format!("{name} ({})", self.file),
            (false, l) => format!("{name} ({}:{l}:{})", self.file, self.col),
        }
    }

    pub(crate) fn info(&self) -> FrameInfo {
        FrameInfo {
            name: self.name.clone(),
            file: self.file.clone(),
            line: self.line,
            column: self.col,
        }
    }
}

/// A function (or script, or pseudo-frame such as `(gc)`) as the profilers report it: the name
/// (`(anonymous)` when it has none), the file and the 1-based line and column where its text
/// starts (empty and 0 when unknown).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct FrameInfo {
    pub name: String,
    pub file: String,
    pub line: u32,
    pub column: u32,
}

/// Frames interned by a key (a function's address), numbered from 0 in interning order.
pub(crate) struct FrameTable {
    frames: Vec<Frame>,
    by_key: HashMap<usize, u32>,
    pins: Vec<Rc<dyn std::any::Any>>,
    /// Frames already handed to the embedder by a take.
    reported: usize,
}

impl FrameTable {
    pub(crate) fn new() -> FrameTable {
        FrameTable {
            frames: Vec::new(),
            by_key: HashMap::new(),
            pins: Vec::new(),
            reported: 0,
        }
    }

    pub(crate) fn lookup(&self, key: usize) -> Option<u32> {
        self.by_key.get(&key).copied()
    }

    /// Intern `frame` under `key`; `pin` keeps whatever `key` is the address of alive, so the
    /// address cannot be reused by another function while the table exists.
    pub(crate) fn intern(&mut self, key: usize, frame: Frame, pin: Option<Rc<dyn std::any::Any>>) -> u32 {
        let id = self.frames.len() as u32;
        self.frames.push(frame);
        self.by_key.insert(key, id);
        self.pins.extend(pin);
        id
    }

    fn push_plain(&mut self, name: &str) -> u32 {
        let id = self.frames.len() as u32;
        self.frames.push(Frame {
            name: name.into(),
            file: String::new(),
            line: 0,
            col: 0,
        });
        id
    }

    fn get(&self, id: u32) -> &Frame {
        &self.frames[id as usize]
    }

    /// The frames interned since the previous call: `(id of the first, their infos)`.
    pub(crate) fn take_new(&mut self, out: &mut Vec<FrameInfo>) -> u32 {
        let first = self.reported;
        out.extend(self.frames[first..].iter().map(Frame::info));
        self.reported = self.frames.len();
        first as u32
    }
}

/// Samples taken out of a profile by [`crate::Engine::take_cpu_samples`].
#[derive(Clone, Debug, Default)]
pub struct CpuSamples {
    /// The sampling rate while they were taken (a sample stands for `1 / hz` seconds).
    pub hz: u32,
    /// The id of `frames[0]`: frames are numbered per profile, and each take reports only the
    /// frames interned since the previous one.
    pub first_frame: u32,
    pub frames: Vec<FrameInfo>,
    /// The frame ids of every stack, back to back.
    pub ids: Vec<u32>,
    pub stacks: Vec<CpuStack>,
}

impl CpuSamples {
    pub fn clear(&mut self) {
        self.hz = 0;
        self.first_frame = 0;
        self.frames.clear();
        self.ids.clear();
        self.stacks.clear();
    }

    /// The frame ids of `stack`, outermost first.
    pub fn stack(&self, stack: &CpuStack) -> &[u32] {
        &self.ids[stack.start as usize..(stack.start + stack.len) as usize]
    }
}

/// One distinct stack: `ids[start..start + len]` of [`CpuSamples`], outermost frame first,
/// sampled `ticks` times. An empty stack is time with no JS frame on the stack (in natives the
/// host called directly, or between the host's calls); a stack of one pseudo-frame (`(gc)`, …)
/// is time the engine spent in that phase.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuStack {
    pub start: u32,
    pub len: u32,
    pub ticks: u64,
}

/// The samples of one engine.
pub(crate) struct Profile {
    pub(crate) path: Option<PathBuf>,
    pub(crate) auto_write: bool,
    hz: u32,
    slot: Arc<Slot>,
    pub(crate) table: FrameTable,
    phase_frames: [u32; 7],
    pub(crate) stack: Vec<u32>,
    folded: HashMap<Vec<u32>, u64>,
    lines: HashMap<(u32, u32), u64>,
    samples: u64,
}

impl Profile {
    pub(crate) fn new(path: Option<PathBuf>, hz: u32) -> Profile {
        let slot = thread_slot();
        slot.ticks.store(0, Relaxed);
        for t in &slot.phase_ticks {
            t.store(0, Relaxed);
        }
        slot.profiles.fetch_add(1, Relaxed);
        profile_started(hz);
        let mut table = FrameTable::new();
        table.push_plain("(root)");
        table.push_plain("(unknown)");
        Profile {
            path,
            auto_write: false,
            hz,
            slot,
            table,
            phase_frames: [0; 7],
            stack: Vec::new(),
            folded: HashMap::new(),
            lines: HashMap::new(),
            samples: 0,
        }
    }

    pub(crate) fn unknown(&self) -> u32 {
        1
    }

    /// Record `ticks` samples of the stack in `self.stack` (outermost first).
    pub(crate) fn record(&mut self, ticks: u32, leaf_line: Option<u32>) {
        let ticks = ticks as u64;
        self.samples += ticks;
        if self.stack.is_empty() {
            self.stack.push(0);
        }
        match self.folded.get_mut(self.stack.as_slice()) {
            Some(c) => *c += ticks,
            None => {
                self.folded.insert(self.stack.clone(), ticks);
            }
        }
        if let (Some(line), Some(&leaf)) = (leaf_line, self.stack.last()) {
            *self.lines.entry((leaf, line)).or_default() += ticks;
        }
    }

    pub(crate) fn has_samples(&self) -> bool {
        self.samples > 0 || self.slot.phase_ticks.iter().any(|t| t.load(Relaxed) > 0)
    }

    /// Drop the ticks counted but not yet recorded, and the phase ticks not yet taken.
    pub(crate) fn discard_ticks(&mut self) {
        self.slot.ticks.store(0, Relaxed);
        for t in &self.slot.phase_ticks {
            t.store(0, Relaxed);
        }
    }

    /// Move the stacks recorded so far (and the phase ticks) into `out`; the profile keeps its
    /// frames and goes on recording from empty.
    pub(crate) fn take(&mut self, out: &mut CpuSamples) {
        out.clear();
        out.hz = sampling_hz();
        for (p, t) in self.slot.phase_ticks.iter().enumerate().skip(1) {
            let n = t.swap(0, Relaxed);
            if n == 0 {
                continue;
            }
            if self.phase_frames[p] == 0 {
                self.phase_frames[p] = self.table.push_plain(PHASE_NAMES[p]);
            }
            out.stacks.push(CpuStack {
                start: out.ids.len() as u32,
                len: 1,
                ticks: n,
            });
            out.ids.push(self.phase_frames[p]);
        }
        for (stack, n) in self.folded.drain() {
            let ids: &[u32] = if stack.as_slice() == [0] { &[] } else { &stack };
            out.stacks.push(CpuStack {
                start: out.ids.len() as u32,
                len: ids.len() as u32,
                ticks: n,
            });
            out.ids.extend_from_slice(ids);
        }
        self.lines.clear();
        out.first_frame = self.table.take_new(&mut out.frames);
    }

    fn label_stacks(&self) -> Vec<(Vec<String>, u64)> {
        let mut out: Vec<(Vec<String>, u64)> = self
            .folded
            .iter()
            .map(|(s, &n)| {
                (
                    s.iter().map(|&id| self.table.get(id).label()).collect(),
                    n,
                )
            })
            .collect();
        for (p, t) in self.slot.phase_ticks.iter().enumerate().skip(1) {
            let n = t.load(Relaxed);
            if n > 0 {
                out.push((vec![PHASE_NAMES[p].to_string()], n));
            }
        }
        out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out
    }

    /// Folded stacks, `frame;frame;frame count`, outermost frame first.
    pub(crate) fn folded_text(&self) -> String {
        let mut s = String::new();
        for (stack, n) in self.label_stacks() {
            s.push_str(&stack.join(";"));
            s.push(' ');
            s.push_str(&n.to_string());
            s.push('\n');
        }
        s
    }

    /// `count<TAB>function<TAB>line` for the innermost frame's last known line.
    pub(crate) fn lines_text(&self) -> String {
        let mut rows: Vec<(String, u32, u64)> = self
            .lines
            .iter()
            .map(|(&(f, l), &n)| (self.table.get(f).label(), l, n))
            .collect();
        rows.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
        let mut s = String::new();
        for (label, line, n) in rows {
            s.push_str(&format!("{n}\t{label}\t{line}\n"));
        }
        s
    }

    /// The top `limit` functions by self and by total samples.
    pub(crate) fn report(&self, limit: usize) -> String {
        let stacks = self.label_stacks();
        let all: u64 = stacks.iter().map(|s| s.1).sum();
        let mut own: HashMap<&str, u64> = HashMap::new();
        let mut total: HashMap<&str, u64> = HashMap::new();
        for (stack, n) in &stacks {
            if let Some(leaf) = stack.last() {
                *own.entry(leaf.as_str()).or_default() += n;
            }
            let mut seen: Vec<&str> = Vec::new();
            for f in stack {
                if !seen.contains(&f.as_str()) {
                    seen.push(f.as_str());
                    *total.entry(f.as_str()).or_default() += n;
                }
            }
        }
        let table = |title: &str, m: &HashMap<&str, u64>| {
            let mut rows: Vec<(&str, u64)> = m.iter().map(|(k, v)| (*k, *v)).collect();
            rows.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
            let mut s = format!("[cpuprof] top {limit} by {title}\n");
            for (label, n) in rows.into_iter().take(limit) {
                let pct = if all == 0 { 0.0 } else { n as f64 * 100.0 / all as f64 };
                s.push_str(&format!("  {pct:5.1}% {n:8}  {label}\n"));
            }
            s
        };
        format!(
            "[cpuprof] {all} samples at {} Hz\n{}{}",
            self.hz,
            table("self", &own),
            table("total", &total)
        )
    }

    /// Write the folded stacks to the profile's path (and the line table to `<path>.lines`),
    /// then print the report to stderr.
    pub(crate) fn write(&self) -> Option<PathBuf> {
        let path = self.path.clone()?;
        let mut lines_path = path.clone().into_os_string();
        lines_path.push(".lines");
        let ok = std::fs::write(&path, self.folded_text()).is_ok()
            && std::fs::write(&lines_path, self.lines_text()).is_ok();
        eprint!("{}", self.report(30));
        if ok {
            eprintln!("[cpuprof] wrote {}", path.display());
            Some(path)
        } else {
            eprintln!("[cpuprof] could not write {}", path.display());
            None
        }
    }
}

impl Drop for Profile {
    fn drop(&mut self) {
        self.slot.profiles.fetch_sub(1, Relaxed);
        profile_stopped();
    }
}
