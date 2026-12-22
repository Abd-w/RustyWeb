//! The engine side of the sampling profiler (see [`crate::cpuprof`]): turning the live call
//! stack into interned frames at a safepoint.

use super::frames::{site_pos, FnFrame, NO_SITE, SITE_PC};
use super::stack_trace::source_of;
use super::Interp;
use crate::ast::{FnSource, Function, NO_POS};
use crate::cpuprof::{CpuSamples, Frame, FrameInfo, FrameTable, Profile};
use crate::srctext::Src;
use crate::value::{Callable, Gc, Value};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

const DEFAULT_HZ: u32 = 1000;

/// Where the function's own text starts.
fn start_of(func: &Function) -> Option<(Src, u32)> {
    if let FnSource::Range { src, start, .. } = &func.source {
        return Some((src.clone(), *start));
    }
    func.lazy
        .try_borrow()
        .ok()?
        .as_ref()
        .map(|l| (l.src.clone(), l.start))
}

impl Interp {
    /// Start sampling this engine's JS stack at about `hz` samples a second. `path` is where
    /// [`Interp::write_cpu_profile`] writes the folded stacks. A profile already running is
    /// replaced. The sampler thread is shared by the process and ticks at the rate of the latest
    /// profile started.
    pub fn start_cpu_profile(&mut self, path: Option<PathBuf>, hz: u32) {
        self.cpu_prof = None;
        self.cpu_prof = Some(Box::new(Profile::new(path, hz)));
    }

    /// Stop sampling this engine and drop its samples (nothing is written). When no profile is
    /// left in the process the sampler thread sleeps. `false` when none was running.
    pub fn stop_cpu_profile(&mut self) -> bool {
        self.cpu_prof.take().is_some()
    }

    /// Whether a profile is running on this engine (started here or by `LUMEN_CPU_PROF`).
    pub fn cpu_profile_running(&self) -> bool {
        self.cpu_prof.is_some()
    }

    /// Record the ticks counted since the last safepoint against the stack as it is now: call it
    /// at a boundary the host cares about (from a native, or between calls) so the time before
    /// the boundary is not credited to the stack after it.
    pub fn sample_cpu_now(&mut self) {
        if self.cpu_prof.is_some() {
            self.cpuprof_sample();
        }
    }

    /// Drop the ticks counted but not yet recorded (time the host spent outside JS).
    pub fn discard_cpu_ticks(&mut self) {
        if let Some(prof) = self.cpu_prof.as_mut() {
            prof.discard_ticks();
        }
    }

    /// Frames on the JS stack now, as a sample would record them (outermost first): a stack
    /// sampled later while these frames are still there starts with them.
    pub fn cpu_stack_depth(&self) -> usize {
        self.fn_frames.len()
    }

    /// Move the stacks recorded since the previous take into `out` (see [`CpuSamples`]).
    /// `false` (and `out` cleared) when no profile is running.
    pub fn take_cpu_samples(&mut self, out: &mut CpuSamples) -> bool {
        match self.cpu_prof.as_mut() {
            Some(prof) => {
                prof.take(out);
                true
            }
            None => {
                out.clear();
                false
            }
        }
    }

    /// How the profilers name `f`: a function's name and where its text starts. `None` for a
    /// value that is not a function.
    pub fn function_info(&self, f: &Value) -> Option<FrameInfo> {
        let Value::Obj(g) = f else { return None };
        if !f.is_callable() {
            return None;
        }
        Some(self.describe_function(g).0.info())
    }

    /// `LUMEN_CPU_PROF=<path>` (`LUMEN_CPU_PROF_HZ`, default 1000) profiles the first engine
    /// created in the process and writes the result when that engine is dropped.
    pub(crate) fn cpuprof_auto_start(&mut self) {
        static CLAIMED: AtomicBool = AtomicBool::new(false);
        let Some(path) = std::env::var_os("LUMEN_CPU_PROF").filter(|p| !p.is_empty()) else {
            return;
        };
        if CLAIMED.swap(true, Relaxed) {
            return;
        }
        let hz = std::env::var("LUMEN_CPU_PROF_HZ")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&h| h > 0)
            .unwrap_or(DEFAULT_HZ);
        let mut prof = Profile::new(Some(PathBuf::from(path)), hz);
        prof.auto_write = true;
        self.cpu_prof = Some(Box::new(prof));
    }

    /// Write the folded stacks and print the top-30 tables to stderr. `None` when profiling is
    /// off or no path was given.
    pub fn write_cpu_profile(&mut self) -> Option<PathBuf> {
        let prof = self.cpu_prof.as_mut()?;
        prof.auto_write = false;
        prof.write()
    }

    /// The folded stacks recorded so far (`frame;frame;frame count`, outermost first).
    pub fn cpu_profile_folded(&self) -> Option<String> {
        self.cpu_prof.as_ref().map(|p| p.folded_text())
    }

    pub(crate) fn cpuprof_flush_on_drop(&mut self) {
        if self
            .cpu_prof
            .as_ref()
            .is_some_and(|p| p.auto_write && p.has_samples())
        {
            self.write_cpu_profile();
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn cpuprof_sample(&mut self) {
        let Some(mut prof) = self.cpu_prof.take() else {
            return;
        };
        let ticks = crate::cpuprof::take_ticks();
        if ticks != 0 {
            self.cpuprof_record(&mut prof, ticks);
        }
        self.cpu_prof = Some(prof);
    }

    fn cpuprof_record(&self, prof: &mut Profile, ticks: u32) {
        let total = self.fn_frames.len();
        let mut stack = std::mem::take(&mut prof.stack);
        stack.clear();
        let mut leaf = None;
        for (k, fr) in self.fn_frames.iter().enumerate() {
            let id = self.cpuprof_frame(&mut prof.table, fr).unwrap_or(prof.unknown());
            stack.push(id);
            if k + 1 == total {
                leaf = Some(fr);
            }
        }
        prof.stack = stack;
        let line = leaf.and_then(|fr| self.cpuprof_site_line(fr, self.cur_site));
        prof.record(ticks, line);
    }

    fn cpuprof_describe(&self, src: &Src, pos: u32) -> (String, Option<(u32, u32)>) {
        let Ok(mut sources) = self.sources.try_borrow_mut() else {
            return (String::new(), None);
        };
        let (file, lc, _) = sources.describe(src, pos);
        let file = match file {
            Value::Str(f) => f.to_string(),
            _ => String::new(),
        };
        (file, lc)
    }

    /// The frame for the function object `callee`, the key it is interned under (its code, so
    /// every closure of one function shares a frame) and what keeps that key's address alive.
    pub(crate) fn describe_function(&self, callee: &Gc) -> (Frame, usize, Option<Rc<dyn std::any::Any>>) {
        let unknown = || Frame {
            name: "(unknown)".into(),
            file: String::new(),
            line: 0,
            col: 0,
        };
        let Ok(b) = callee.try_borrow() else {
            return (unknown(), 1, None);
        };
        let prop_name = match b
            .props
            .get("name")
            .filter(|p| !p.accessor())
            .map(|p| p.value())
        {
            Some(Value::Str(s)) if !s.is_empty() => Some(s.to_string()),
            _ => None,
        };
        let Callable::User(u) = &b.call else {
            let frame = Frame {
                name: prop_name.unwrap_or_else(|| "(native)".into()),
                file: String::new(),
                line: 0,
                col: 0,
            };
            return (frame, Gc::as_ptr(callee) as usize | 1, None);
        };
        let func = u.func.clone();
        let name = prop_name
            .or_else(|| func.name.clone().filter(|n| !n.is_empty()))
            .unwrap_or_else(|| "(anonymous)".into());
        let (file, line, col) = match start_of(&func) {
            Some((src, start)) => {
                let (file, lc) = self.cpuprof_describe(&src, start);
                let (line, col) = lc.unwrap_or((0, 0));
                (file, line, col)
            }
            None => (String::new(), 0, 0),
        };
        let key = Rc::as_ptr(&func) as usize;
        (Frame { name, file, line, col }, key, Some(func as Rc<dyn std::any::Any>))
    }

    /// The interned id of `fr`'s frame; `None` when it cannot be read (an unknown frame).
    pub(crate) fn cpuprof_frame(&self, table: &mut FrameTable, fr: &FnFrame) -> Option<u32> {
        if fr.fn_ptr == 0 {
            let sf = fr.extra.as_ref().and_then(|x| x.script.as_ref())?;
            let key = Rc::as_ptr(sf) as usize;
            if let Some(id) = table.lookup(key) {
                return Some(id);
            }
            let (file, _) = self.cpuprof_describe(&sf.src, NO_POS);
            let name = if sf.eval { "(eval)" } else { "(script)" };
            let frame = Frame {
                name: name.into(),
                file,
                line: 0,
                col: 0,
            };
            return Some(table.intern(key, frame, Some(sf.clone() as Rc<dyn std::any::Any>)));
        }
        let callee = fr.callee();
        // A native's frame is keyed by its object; a user function's by its code (below).
        if let Some(id) = table.lookup(fr.fn_ptr | 1) {
            return Some(id);
        }
        if let Ok(b) = callee.try_borrow() {
            if let Callable::User(u) = &b.call {
                if let Some(id) = table.lookup(Rc::as_ptr(&u.func) as usize) {
                    return Some(id);
                }
            }
        }
        let (frame, key, pin) = self.describe_function(&callee);
        if key == 1 {
            return None;
        }
        Some(table.intern(key, frame, pin))
    }

    /// The line of the call `fr` last made (what a stack trace shows for it).
    fn cpuprof_site_line(&self, fr: &FnFrame, site: u32) -> Option<u32> {
        let site = site_pos(site);
        if site == NO_SITE {
            return None;
        }
        if fr.fn_ptr == 0 {
            let sf = fr.extra.as_ref()?.script.as_ref()?;
            if site & SITE_PC != 0 {
                return None;
            }
            return self.cpuprof_describe(&sf.src, site).1.map(|lc| lc.0);
        }
        let callee = fr.callee();
        let b = callee.try_borrow().ok()?;
        let Callable::User(u) = &b.call else {
            return None;
        };
        let src = source_of(&u.func)?;
        let pos = if site & SITE_PC != 0 {
            match u.func.code.get() {
                Some(Some(chunk)) => chunk.call_site_pos((site & !SITE_PC) as usize),
                _ => NO_POS,
            }
        } else {
            site
        };
        if pos == NO_POS {
            return None;
        }
        self.cpuprof_describe(&src, pos).1.map(|lc| lc.0)
    }
}
