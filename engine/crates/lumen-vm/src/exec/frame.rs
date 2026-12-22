//! Pooled frame buffers and the `try` handler stack.
//!
//! A stack VM (JS, Python blocks) records each active `try` region as a [`Handler`]: where its
//! catch code starts and how deep the operand stack was when it was entered. A register VM
//! (Luau) uses the same record for a protected call: `catch_pc` is where the protected call
//! continues and `stack_depth` the register / call-info level to cut back to. [`unwind`] walks
//! the innermost frame's handlers and leaves frames that have none, through a small
//! [`FrameOps`] view the language implements over its own frame stack.

/// An active `try` region (or protected call) on a frame's handler stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Handler {
    /// Where to continue on a throw (the catch entry).
    pub catch_pc: usize,
    /// The operand-stack depth to unwind to before pushing the exception.
    pub stack_depth: usize,
}

/// A frame's handlers, innermost last.
pub type HandlerStack = Vec<Handler>;

impl Handler {
    /// Catch `exc` on a stack VM's operand stack: drop the entries above the handler's depth,
    /// push the exception, and return the pc to continue at.
    #[inline]
    pub fn land<V>(self, stack: &mut Vec<V>, exc: V) -> usize {
        stack.truncate(self.stack_depth);
        stack.push(exc);
        self.catch_pc
    }
}

/// The frame stack as [`unwind`] sees it. "Innermost" is the frame a throw surfaced in.
pub trait FrameOps<E> {
    /// Pop the innermost frame's innermost handler.
    fn pop_handler(&mut self) -> Option<Handler>;
    /// Continue the innermost frame at `h` with `exc` caught (for a stack VM,
    /// [`Handler::land`] on its operand stack, then set its pc).
    fn deliver(&mut self, h: Handler, exc: E);
    /// Leave the innermost frame, which has no handler left. `false` when it is the base frame
    /// of this run: the exception then propagates out of it.
    fn leave_frame(&mut self) -> bool;
}

/// Unwind `exc` to the nearest handler: `Ok(catch_pc)` once a frame caught it (that frame is
/// now innermost and continues at `catch_pc`), `Err(exc)` when no frame of the run has one.
#[inline]
pub fn unwind<E, F: FrameOps<E> + ?Sized>(frames: &mut F, exc: E) -> Result<usize, E> {
    loop {
        if let Some(h) = frames.pop_handler() {
            let pc = h.catch_pc;
            frames.deliver(h, exc);
            return Ok(pc);
        }
        if !frames.leave_frame() {
            return Err(exc);
        }
    }
}

/// A run of one stack-VM frame: its operand stack, pc and handlers.
pub struct SingleFrame<'a, V> {
    pub stack: &'a mut Vec<V>,
    pub pc: &'a mut usize,
    pub handlers: &'a mut HandlerStack,
}

impl<V> FrameOps<V> for SingleFrame<'_, V> {
    #[inline]
    fn pop_handler(&mut self) -> Option<Handler> {
        self.handlers.pop()
    }

    #[inline]
    fn deliver(&mut self, h: Handler, exc: V) {
        *self.pc = h.land(self.stack, exc);
    }

    #[inline]
    fn leave_frame(&mut self) -> bool {
        false
    }
}

/// A bounded free list: at most `CAP` recycled values are kept, the rest are dropped.
pub struct Pool<T, const CAP: usize> {
    free: Vec<T>,
}

impl<T, const CAP: usize> Default for Pool<T, CAP> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T, const CAP: usize> Pool<T, CAP> {
    pub const fn new() -> Self {
        Pool { free: Vec::new() }
    }

    /// A recycled value, if any.
    #[inline]
    pub fn take(&mut self) -> Option<T> {
        self.free.pop()
    }

    /// Keep `t` for reuse unless the pool is full (it is dropped then). Whether it was kept.
    #[inline]
    pub fn put(&mut self, t: T) -> bool {
        if self.free.len() < CAP {
            self.free.push(t);
            true
        } else {
            false
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.free.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.free.is_empty()
    }

    /// Drop every pooled value.
    pub fn clear(&mut self) {
        self.free.clear();
    }

    /// The pooled values (memory accounting).
    pub fn iter(&self) -> std::slice::Iter<'_, T> {
        self.free.iter()
    }
}

/// Recycled `(slots, operand stack)` buffer pairs of VM activations, so a hot call tree does
/// not allocate two `Vec`s per call. Pooled buffers are empty and keep their capacity.
pub struct FramePool<V> {
    pool: Pool<(Vec<V>, Vec<V>), 64>,
}

impl<V> Default for FramePool<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V> FramePool<V> {
    pub const fn new() -> Self {
        FramePool { pool: Pool::new() }
    }

    /// An empty slot buffer and operand stack (recycled ones when available).
    #[inline]
    pub fn take(&mut self) -> (Vec<V>, Vec<V>) {
        self.pool.take().unwrap_or_default()
    }

    /// Empty both buffers and keep them for reuse (dropped when the pool is full).
    #[inline]
    pub fn give(&mut self, mut slots: Vec<V>, mut stack: Vec<V>) {
        slots.clear();
        stack.clear();
        self.pool.put((slots, stack));
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.pool.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.pool.is_empty()
    }

    /// Drop every pooled buffer.
    pub fn clear(&mut self) {
        self.pool.clear();
    }

    /// The pooled pairs (memory accounting).
    pub fn iter(&self) -> std::slice::Iter<'_, (Vec<V>, Vec<V>)> {
        self.pool.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A toy call stack: each frame has an operand stack, a pc and handlers.
    struct Toy {
        frames: Vec<(Vec<i32>, usize, HandlerStack)>,
        left: usize,
    }

    impl FrameOps<i32> for Toy {
        fn pop_handler(&mut self) -> Option<Handler> {
            self.frames.last_mut()?.2.pop()
        }
        fn deliver(&mut self, h: Handler, exc: i32) {
            let f = self.frames.last_mut().unwrap();
            f.1 = h.land(&mut f.0, exc);
        }
        fn leave_frame(&mut self) -> bool {
            if self.frames.len() == 1 {
                return false;
            }
            self.frames.pop();
            self.left += 1;
            true
        }
    }

    #[test]
    fn unwind_crosses_frames_without_handlers() {
        let h = Handler {
            catch_pc: 40,
            stack_depth: 1,
        };
        let mut toy = Toy {
            frames: vec![
                (vec![1, 2, 3], 7, vec![h]),
                (vec![9], 3, Vec::new()),
                (vec![5, 5], 1, Vec::new()),
            ],
            left: 0,
        };
        assert_eq!(unwind(&mut toy, -1), Ok(40));
        assert_eq!(toy.left, 2);
        assert_eq!(toy.frames.len(), 1);
        assert_eq!(toy.frames[0], (vec![1, -1], 40, Vec::new()));
        // No handler anywhere: the exception propagates out of the base frame.
        assert_eq!(unwind(&mut toy, -2), Err(-2));
        assert_eq!(toy.frames.len(), 1);
    }

    #[test]
    fn innermost_handler_wins() {
        let outer = Handler {
            catch_pc: 10,
            stack_depth: 0,
        };
        let inner = Handler {
            catch_pc: 20,
            stack_depth: 2,
        };
        let (mut stack, mut pc, mut handlers) = (vec![1, 2, 3, 4], 30, vec![outer, inner]);
        let mut f = SingleFrame {
            stack: &mut stack,
            pc: &mut pc,
            handlers: &mut handlers,
        };
        assert_eq!(unwind(&mut f, 99), Ok(20));
        assert_eq!(unwind(&mut f, 98), Ok(10));
        assert_eq!(unwind(&mut f, 97), Err(97));
        assert_eq!((stack, pc), (vec![98], 10));
        assert!(handlers.is_empty());
    }

    #[test]
    fn pools_are_bounded_and_hand_back_empty_buffers() {
        let mut p: Pool<u8, 2> = Pool::new();
        assert!(p.put(1) && p.put(2) && !p.put(3));
        assert_eq!((p.take(), p.len()), (Some(2), 1));
        let mut fp: FramePool<u32> = FramePool::new();
        let (mut s, mut k) = fp.take();
        s.extend([1, 2, 3]);
        k.push(4);
        fp.give(s, k);
        let (s, k) = fp.take();
        assert!(s.is_empty() && k.is_empty() && s.capacity() >= 3);
        for _ in 0..70 {
            fp.give(Vec::new(), Vec::new());
        }
        assert_eq!(fp.len(), 64);
    }
}
