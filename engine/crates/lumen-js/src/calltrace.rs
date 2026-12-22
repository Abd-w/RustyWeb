//! Call tracing: every call and return of a JS function measured with the monotonic clock and
//! merged per call path (a call tree with call counts and total times).
//!
//! ## Design
//! Each place the engine pushes or pops a JS function's frame (`Interp::fn_frames`) outside JIT
//! code asks `Interp::call_trace.is_some()` and, only then, calls the cold hooks
//! [`crate::interpreter::Interp::trace_enter`] / `trace_exit`. While a trace runs the engine
//! keeps out of JIT code (the JIT mode is `Disabled` until the trace stops), so every call goes
//! through those places. Frames left without a return hook (a throw unwinding several frames, a
//! generator suspending) are closed by depth at the next hook or take.
//!
//! Disabled cost: one load and branch on the interpreter's own field per call and per return.
//!
//! ## Limits
//! Times include the hooks' own clock reads and the interpreter's speed (no JIT): use them to
//! rank functions and count calls, the sampling profiler ([`crate::cpuprof`]) for absolute
//! speed. Natives are not traced (their time is their caller's own). At most [`MAX_NODES`]
//! distinct call paths are kept between takes; calls past that are counted in
//! [`CallTraceTake::dropped`] and their time stays in their caller.

use std::collections::HashMap;
use std::time::Instant;

use crate::cpuprof::{FrameInfo, FrameTable};

/// The parent of a root node.
pub const NO_PARENT: u32 = u32::MAX;

/// Distinct call paths kept between takes.
pub const MAX_NODES: usize = 1 << 20;

/// One call path, as [`crate::Engine::take_call_trace`] reports it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TraceNode {
    /// Index of the caller's node in [`CallTraceTake::nodes`] (always earlier), or [`NO_PARENT`].
    pub parent: u32,
    /// The function, as [`CallTraceTake::frames`] numbers them.
    pub frame: u32,
    /// Calls that started since the previous take.
    pub calls: u64,
    /// Time spent in those calls since the previous take, callees included.
    pub total_ns: u64,
    /// When the first of them started (`None` for a context node).
    pub first: Option<Instant>,
    /// A call that was already running at the previous take (see [`CallTraceTake::context`]).
    pub context: bool,
}

/// What [`crate::Engine::take_call_trace`] moves out of a trace.
#[derive(Clone, Debug, Default)]
pub struct CallTraceTake {
    /// The id of `frames[0]`: frames are numbered per trace, and each take reports only the
    /// frames interned since the previous one.
    pub first_frame: u32,
    pub frames: Vec<FrameInfo>,
    /// Call paths in the order they were first entered (a caller before its callees). The
    /// first [`Self::context`] nodes are the calls that were still running at the previous take,
    /// outermost first, each the parent of the next: their `calls` is 0 and their time is what
    /// they spent since that take.
    pub nodes: Vec<TraceNode>,
    pub context: u32,
    /// Calls still running now: the next take starts with them as its context.
    pub open: u32,
    /// Calls not kept because [`MAX_NODES`] call paths were reached.
    pub dropped: u64,
}

impl CallTraceTake {
    pub fn clear(&mut self) {
        self.first_frame = 0;
        self.frames.clear();
        self.nodes.clear();
        self.context = 0;
        self.open = 0;
        self.dropped = 0;
    }
}

struct OpenCall {
    /// `fn_frames.len()` with the call's frame pushed.
    depth: usize,
    node: u32,
    frame: u32,
    start: Instant,
}

/// The trace of one engine.
pub(crate) struct CallTrace {
    pub(crate) table: FrameTable,
    nodes: Vec<TraceNode>,
    index: HashMap<(u32, u32), u32>,
    open: Vec<OpenCall>,
    context: u32,
    dropped: u64,
    pub(crate) saved_jit: crate::JitMode,
}

const UNTRACKED: u32 = u32::MAX - 1;

impl CallTrace {
    pub(crate) fn new(saved_jit: crate::JitMode) -> CallTrace {
        CallTrace {
            table: FrameTable::new(),
            nodes: Vec::new(),
            index: HashMap::new(),
            open: Vec::new(),
            context: 0,
            dropped: 0,
            saved_jit,
        }
    }

    fn node(&mut self, parent: u32, frame: u32) -> u32 {
        if let Some(&id) = self.index.get(&(parent, frame)) {
            return id;
        }
        if self.nodes.len() >= MAX_NODES {
            return UNTRACKED;
        }
        let id = self.nodes.len() as u32;
        self.nodes.push(TraceNode {
            parent,
            frame,
            ..TraceNode::default()
        });
        self.index.insert((parent, frame), id);
        id
    }

    /// Closes the calls at `depth` or deeper.
    pub(crate) fn close_from(&mut self, depth: usize, now: Instant) {
        while let Some(top) = self.open.last() {
            if top.depth < depth {
                break;
            }
            let call = self.open.pop().expect("checked");
            if call.node != UNTRACKED {
                let n = &mut self.nodes[call.node as usize];
                n.total_ns += now.saturating_duration_since(call.start).as_nanos() as u64;
            }
        }
    }

    /// A call of `frame` whose frame is now at `depth`.
    pub(crate) fn enter(&mut self, depth: usize, frame: u32, now: Instant) {
        self.close_from(depth, now);
        let parent = self.open.last().map_or(NO_PARENT, |c| c.node);
        let node = if parent == UNTRACKED { UNTRACKED } else { self.node(parent, frame) };
        if node == UNTRACKED {
            self.dropped += 1;
        } else {
            let n = &mut self.nodes[node as usize];
            n.calls += 1;
            n.first.get_or_insert(now);
        }
        self.open.push(OpenCall { depth, node, frame, start: now });
    }

    pub(crate) fn take(&mut self, out: &mut CallTraceTake, depth: usize, now: Instant) {
        out.clear();
        self.close_from(depth + 1, now);
        for call in &mut self.open {
            if call.node != UNTRACKED {
                let n = &mut self.nodes[call.node as usize];
                n.total_ns += now.saturating_duration_since(call.start).as_nanos() as u64;
            }
            call.start = now;
        }
        std::mem::swap(&mut out.nodes, &mut self.nodes);
        self.index.clear();
        out.context = self.context;
        out.open = self.open.len() as u32;
        out.dropped = std::mem::take(&mut self.dropped);
        out.first_frame = self.table.take_new(&mut out.frames);
        let mut parent = NO_PARENT;
        for call in &mut self.open {
            let id = self.nodes.len() as u32;
            self.nodes.push(TraceNode {
                parent,
                frame: call.frame,
                context: true,
                ..TraceNode::default()
            });
            self.index.insert((parent, call.frame), id);
            call.node = id;
            parent = id;
        }
        self.context = self.open.len() as u32;
    }
}
