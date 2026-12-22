//! The engine side of call tracing (see [`crate::calltrace`]).

use super::Interp;
use crate::calltrace::{CallTrace, CallTraceTake};
use std::time::Instant;

impl Interp {
    /// Start measuring every call of a JS function (see [`crate::calltrace`]). The engine runs
    /// without JIT code until [`Interp::stop_call_trace`]. A trace already running is replaced.
    pub fn start_call_trace(&mut self) {
        let saved = match self.call_trace.take() {
            Some(old) => old.saved_jit,
            None => self.jit_mode,
        };
        self.jit_mode = crate::JitMode::Disabled;
        let mut trace = CallTrace::new(saved);
        let now = Instant::now();
        // Calls already running (a trace started from a native) are entered as of now.
        for depth in 1..=self.fn_frames.len() {
            if self.fn_frames[depth - 1].fn_ptr == 0 {
                continue;
            }
            if let Some(frame) = self.cpuprof_frame(&mut trace.table, &self.fn_frames[depth - 1]) {
                trace.enter(depth, frame, now);
            }
        }
        self.call_trace = Some(Box::new(trace));
    }

    /// Stop tracing, drop what was not taken and give the JIT mode back. `false` when no trace
    /// was running.
    pub fn stop_call_trace(&mut self) -> bool {
        match self.call_trace.take() {
            Some(trace) => {
                self.jit_mode = trace.saved_jit;
                true
            }
            None => false,
        }
    }

    pub fn call_trace_running(&self) -> bool {
        self.call_trace.is_some()
    }

    /// Move the call paths measured since the previous take into `out` (see
    /// [`CallTraceTake`]). `false` (and `out` cleared) when no trace is running.
    pub fn take_call_trace(&mut self, out: &mut CallTraceTake) -> bool {
        match self.call_trace.as_mut() {
            Some(trace) => {
                trace.take(out, self.fn_frames.len(), Instant::now());
                true
            }
            None => {
                out.clear();
                false
            }
        }
    }

    /// The hook after a JS function's frame was pushed on `fn_frames`.
    #[cold]
    #[inline(never)]
    pub(crate) fn trace_enter(&mut self) {
        let now = Instant::now();
        let Some(mut trace) = self.call_trace.take() else { return };
        let depth = self.fn_frames.len();
        if let Some(frame) = self.fn_frames.last().and_then(|fr| self.cpuprof_frame(&mut trace.table, fr)) {
            trace.enter(depth, frame, now);
        }
        self.call_trace = Some(trace);
    }

    /// The hook before the frame at `depth` (`fn_frames.len()` with it) is popped.
    #[cold]
    #[inline(never)]
    pub(crate) fn trace_exit(&mut self, depth: usize) {
        let now = Instant::now();
        if let Some(trace) = self.call_trace.as_mut() {
            trace.close_from(depth, now);
        }
    }
}
