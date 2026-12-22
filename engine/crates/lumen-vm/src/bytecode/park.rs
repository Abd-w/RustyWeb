//! Parked threads as a language's generator driver sees them: set up a coroutine body over a
//! closure the language holds itself, read and move the suspension point of the parked
//! innermost frame, and enumerate every value the thread holds (for a collector).

use super::run::enter;
use super::thread::Thread;
use super::{Closure, Lang, VmError};
use crate::exec::depth_ceiling;

impl<L: Lang> Thread<L> {
    /// [`Thread::prepare`] of closure `c` itself, its arguments moved in from `args` (the
    /// function slot holds the default value): for a language whose function values do not hold
    /// a `Closure` the loop can find, or whose calls of the function must not run it (a
    /// generator function's call builds the generator).
    ///
    /// # Safety
    /// `c` stays alive and unmoved while the thread has frames.
    pub unsafe fn prepare_closure(
        &mut self,
        lang: &mut L,
        c: *const Closure<L>,
        args: impl ExactSizeIterator<Item = L::Value>,
    ) -> Result<(), L::Value> {
        assert!(self.frames.is_empty() && self.nest == 0, "prepare on a busy thread");
        let nargs = args.len();
        self.ensure(1 + nargs);
        self.stack[0] = Default::default();
        for (i, a) in args.enumerate().take(nargs) {
            self.stack[1 + i] = a;
        }
        self.top = 1 + nargs;
        if depth_ceiling(0, self.max_depth).is_none() {
            self.set_top(0);
            return Err(lang.vm_error(VmError::StackOverflow));
        }
        match enter(lang, self, c, 0, nargs, -1) {
            Ok(_) => Ok(()),
            Err(e) => {
                self.set_top(0);
                Err(e)
            }
        }
    }

    /// The pc the parked innermost frame continues at (`None`: no frame, or a loop runs).
    pub fn parked_pc(&self) -> Option<usize> {
        if self.nest != 0 {
            return None;
        }
        self.frames.last().map(|f| f.pc as usize)
    }

    /// Move the continuation point of the parked innermost frame to `pc` (an instruction start
    /// of its prototype): a driver that completed the suspension itself (a delegated `yield
    /// from` finishing during a throw) skips the code that would resume it.
    pub fn set_parked_pc(&mut self, pc: usize) {
        assert!(self.nest == 0, "set_parked_pc on a running thread");
        let f = self.frames.last_mut().expect("a parked frame");
        assert!(f.proto().is_start(pc), "set_parked_pc to the middle of an instruction");
        f.pc = pc as u32;
        self.resume = None;
    }

    /// Every slot of the register stack (dead slots hold the default value).
    pub fn values(&self) -> &[L::Value] {
        &self.stack
    }

    /// Register `r` of frame `k` (0 = innermost, as in [`Thread::frames`]), mutably: a live
    /// view of a frame's locals (debuggers, Python's `frame.f_locals`).
    pub fn frame_reg_mut(&mut self, k: usize, r: usize) -> Option<&mut L::Value> {
        let n = self.frames.len();
        let f = *self.frames.get(n.checked_sub(k + 1)?)?;
        let at = f.base as usize + r;
        if at >= f.extent as usize {
            return None;
        }
        self.stack.get_mut(at)
    }

    /// Record `pc` as the innermost frame's saved pc and return the previous one: an extension
    /// op that exposes the frame (a tracer reading its line) saves its position first, as
    /// `debug::trap_op` does. Restore the previous value before returning to the loop.
    pub fn swap_top_pc(&mut self, pc: usize) -> usize {
        let f = self.frames.last_mut().expect("a frame");
        std::mem::replace(&mut f.pc, pc as u32) as usize
    }
}
