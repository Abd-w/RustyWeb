//! Frame-based coroutines: a suspended body is its parked frame (or, for a stackful language,
//! its whole parked frame stack), resumed by re-entering the dispatch loop on it. No OS thread
//! and no native stack is kept across a suspension.
//!
//! [`Coroutine<F>`] is the state machine around the language's frame type `F`: Created (built,
//! never resumed), Suspended (parked at a yield / await), Running, Done. A driver that owns the
//! coroutine exclusively calls [`Coroutine::resume`] with a [`Body`] frame; a driver that must
//! see re-entrant resumes (Python's "generator already executing") moves the frame out with
//! [`Coroutine::begin`] and back with [`Coroutine::park`] / [`Coroutine::finish`].

/// Driver → body: how a suspended body continues.
pub enum Resume<V> {
    /// `next(v)` / `send(v)`: the suspension point evaluates to `v`.
    Next(V),
    /// `return(v)`: complete with `v` from the suspension point (running `finally` blocks).
    Return(V),
    /// `throw(e)`: raise `e` at the suspension point.
    Throw(V),
}

/// Body → driver: how a run of the body ended.
pub enum Suspend<V> {
    /// Parked at a `yield`, producing `v`.
    Yield(V),
    /// Parked at an `await` of `v`.
    Await(V),
    /// Ran to completion (`return v`).
    Done(V),
    /// An exception escaped the body.
    Throw(V),
}

impl<V> Suspend<V> {
    /// Whether the body finished (no further resume runs it).
    #[inline]
    pub fn is_final(&self) -> bool {
        matches!(self, Suspend::Done(_) | Suspend::Throw(_))
    }
}

/// What a parked frame does with a resume signal (see [`Body::deliver`]).
pub enum Delivery<V> {
    /// Re-enter the frame. `pending_throw` is raised at the suspension point before the first
    /// instruction runs, so an enclosing handler of the body can catch it.
    Run { pending_throw: Option<V> },
    /// The body completes with this result without running.
    Finish(Suspend<V>),
}

/// A language's parked frame, as [`Coroutine::resume`] drives it.
pub trait Body<H: ?Sized, V>: Sized {
    /// Deliver `signal` to a frame that has run before: push the sent value where the
    /// suspension point expects it, or turn the signal into a pending throw or a completion.
    /// (The first resume never comes here: a first `Next` runs the frame from its start with
    /// the value dropped, a first `Return` / `Throw` finishes it unrun.)
    fn deliver(&mut self, signal: Resume<V>) -> Delivery<V>;
    /// Run the frame to its next suspension or to completion.
    fn run(&mut self, host: &mut H, pending_throw: Option<V>) -> Suspend<V>;
    /// The body finished: give the frame's buffers back.
    fn release(self, host: &mut H) {
        let _ = host;
    }
}

/// The driver-facing contract every coroutine kind of a language implements (frame-based ones
/// through [`Coroutine`], and any fallback kind such as JS's thread-backed coroutines), so its
/// generator and async drivers treat all kinds alike.
pub trait Resumable<H: ?Sized, V> {
    /// Run the body to its next suspension.
    fn resume(&mut self, host: &mut H, signal: Resume<V>) -> Suspend<V>;
    /// The body finished; further resumes answer `Done` without running.
    fn done(&self) -> bool;
    /// A resume has run the body (distinguishes a fresh body from one parked at a yield).
    fn started(&self) -> bool;
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    Created,
    Suspended,
    Running,
    Done,
}

/// [`Coroutine::state`]: where the body is.
#[derive(Debug)]
pub enum State<'a, F> {
    /// Built, never resumed.
    Created(&'a F),
    /// Parked at a suspension point.
    Suspended(&'a F),
    /// A resume is running it.
    Running,
    /// Finished; the frame is gone.
    Done,
}

/// A frame-based coroutine over the language's frame type `F`.
///
/// The frame stays in place while it runs (no move per resume); the phase records the state.
pub struct Coroutine<F> {
    frame: Option<F>,
    phase: Phase,
    started: bool,
}

impl<F> Coroutine<F> {
    /// A coroutine parked before its first resume.
    pub fn new(frame: F) -> Self {
        Coroutine {
            frame: Some(frame),
            phase: Phase::Created,
            started: false,
        }
    }

    pub fn state(&self) -> State<'_, F> {
        match (self.phase, &self.frame) {
            (Phase::Created, Some(f)) => State::Created(f),
            (Phase::Suspended, Some(f)) => State::Suspended(f),
            (Phase::Running, _) => State::Running,
            _ => State::Done,
        }
    }

    #[inline]
    pub fn done(&self) -> bool {
        self.phase == Phase::Done
    }

    #[inline]
    pub fn started(&self) -> bool {
        self.started
    }

    #[inline]
    pub fn running(&self) -> bool {
        self.phase == Phase::Running
    }

    /// The parked frame (Created or Suspended), e.g. to run a generator's prologue in place.
    #[inline]
    pub fn frame_mut(&mut self) -> Option<&mut F> {
        match self.phase {
            Phase::Created | Phase::Suspended => self.frame.as_mut(),
            _ => None,
        }
    }

    /// The parked frame, read only.
    #[inline]
    pub fn frame(&self) -> Option<&F> {
        match self.phase {
            Phase::Created | Phase::Suspended => self.frame.as_ref(),
            _ => None,
        }
    }

    /// Move the parked frame out to run it: `Some((frame, first))` with the coroutine now
    /// Running (`first`: it was Created). `None` when it is Running or Done (unchanged).
    pub fn begin(&mut self) -> Option<(F, bool)> {
        let first = match self.phase {
            Phase::Created => true,
            Phase::Suspended => false,
            _ => return None,
        };
        let f = self.frame.take()?;
        self.phase = Phase::Running;
        self.started = true;
        Some((f, first))
    }

    /// Put back a frame that suspended (after [`Coroutine::begin`]).
    pub fn park(&mut self, frame: F) {
        self.frame = Some(frame);
        self.phase = Phase::Suspended;
    }

    /// Mark the body finished, handing back a parked frame if there is one.
    pub fn finish(&mut self) -> Option<F> {
        self.phase = Phase::Done;
        self.frame.take()
    }

    /// Run the body to its next suspension: the shared resume protocol over a [`Body`] frame.
    ///
    /// Done answers `Done(V::default())`. Created takes a `Next` as the start (its value is
    /// unobservable and dropped) and a `Return` / `Throw` as completing the body unrun. A
    /// suspended frame gets the signal through [`Body::deliver`]. A final result releases the
    /// frame. (A resume found Running — only possible after a panic unwound out of a run —
    /// answers like Done.)
    pub fn resume<H: ?Sized, V: Default>(&mut self, host: &mut H, signal: Resume<V>) -> Suspend<V>
    where
        F: Body<H, V>,
    {
        let first = match self.phase {
            Phase::Created => true,
            Phase::Suspended => false,
            Phase::Running | Phase::Done => {
                self.phase = Phase::Done;
                return Suspend::Done(V::default());
            }
        };
        let Some(frame) = self.frame.as_mut() else {
            self.phase = Phase::Done;
            return Suspend::Done(V::default());
        };
        let delivery = if first {
            match signal {
                Resume::Next(_) => Delivery::Run {
                    pending_throw: None,
                },
                Resume::Return(v) => Delivery::Finish(Suspend::Done(v)),
                Resume::Throw(e) => Delivery::Finish(Suspend::Throw(e)),
            }
        } else {
            frame.deliver(signal)
        };
        let s = match delivery {
            Delivery::Run { pending_throw } => {
                self.started = true;
                self.phase = Phase::Running;
                frame.run(host, pending_throw)
            }
            Delivery::Finish(s) => s,
        };
        if s.is_final() {
            if let Some(f) = self.finish() {
                f.release(host);
            }
        } else {
            self.phase = Phase::Suspended;
        }
        s
    }
}

impl<H: ?Sized, V: Default, F: Body<H, V>> Resumable<H, V> for Coroutine<F> {
    #[inline]
    fn resume(&mut self, host: &mut H, signal: Resume<V>) -> Suspend<V> {
        Coroutine::resume(self, host, signal)
    }

    #[inline]
    fn done(&self) -> bool {
        Coroutine::done(self)
    }

    #[inline]
    fn started(&self) -> bool {
        Coroutine::started(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A toy generator body: yields `count` times; parked values arrive on `stack`.
    #[derive(Default)]
    struct Toy {
        stack: Vec<i32>,
        left: i32,
        /// A `try` around the body catches a pending throw once.
        catches: bool,
        trace: Vec<String>,
    }

    #[derive(Default)]
    struct Host {
        released: u32,
    }

    impl Body<Host, i32> for Toy {
        fn deliver(&mut self, signal: Resume<i32>) -> Delivery<i32> {
            match signal {
                Resume::Next(v) => {
                    self.stack.push(v);
                    Delivery::Run {
                        pending_throw: None,
                    }
                }
                Resume::Throw(e) => Delivery::Run {
                    pending_throw: Some(e),
                },
                Resume::Return(v) => Delivery::Finish(Suspend::Done(v)),
            }
        }

        fn run(&mut self, _: &mut Host, pending_throw: Option<i32>) -> Suspend<i32> {
            if let Some(e) = pending_throw {
                if !std::mem::take(&mut self.catches) {
                    return Suspend::Throw(e);
                }
                self.trace.push(format!("caught {e}"));
            }
            if let Some(v) = self.stack.pop() {
                self.trace.push(format!("got {v}"));
            }
            if self.left == 0 {
                return Suspend::Done(100);
            }
            self.left -= 1;
            Suspend::Yield(self.left)
        }

        fn release(self, host: &mut Host) {
            host.released += 1;
        }
    }

    fn toy(left: i32, catches: bool) -> Coroutine<Toy> {
        Coroutine::new(Toy {
            left,
            catches,
            ..Toy::default()
        })
    }

    #[test]
    fn runs_through_its_states() {
        let mut h = Host::default();
        let mut c = toy(2, false);
        assert!(matches!(c.state(), State::Created(_)) && !c.started());
        // The first `Next` starts the body; its value is dropped.
        assert!(matches!(c.resume(&mut h, Resume::Next(7)), Suspend::Yield(1)));
        assert!(matches!(c.state(), State::Suspended(_)) && c.started());
        assert!(matches!(c.resume(&mut h, Resume::Next(8)), Suspend::Yield(0)));
        assert!(matches!(c.resume(&mut h, Resume::Next(9)), Suspend::Done(100)));
        assert!(c.done() && matches!(c.state(), State::Done) && h.released == 1);
        assert!(matches!(c.resume(&mut h, Resume::Next(1)), Suspend::Done(0)));
        assert_eq!(h.released, 1);
    }

    #[test]
    fn first_return_or_throw_finishes_unrun() {
        let mut h = Host::default();
        let mut c = toy(2, true);
        assert!(matches!(c.resume(&mut h, Resume::Return(5)), Suspend::Done(5)));
        assert!(c.done() && !c.started() && h.released == 1);
        let mut c = toy(2, true);
        assert!(matches!(c.resume(&mut h, Resume::Throw(6)), Suspend::Throw(6)));
        assert!(c.done() && !c.started() && h.released == 2);
    }

    #[test]
    fn pending_throw_is_raised_at_the_suspension() {
        let mut h = Host::default();
        let mut c = toy(3, true);
        assert!(matches!(c.resume(&mut h, Resume::Next(0)), Suspend::Yield(2)));
        // Caught by the body's handler: it keeps going.
        assert!(matches!(c.resume(&mut h, Resume::Throw(41)), Suspend::Yield(1)));
        assert_eq!(c.frame().unwrap().trace, ["caught 41"]);
        // Uncaught: the throw escapes and finishes the body.
        assert!(matches!(c.resume(&mut h, Resume::Throw(42)), Suspend::Throw(42)));
        assert!(c.done() && h.released == 1);
    }

    #[test]
    fn return_at_a_suspension_completes() {
        let mut h = Host::default();
        let mut c = toy(3, false);
        c.resume(&mut h, Resume::Next(0));
        assert!(matches!(c.resume(&mut h, Resume::Return(9)), Suspend::Done(9)));
        assert!(c.done() && h.released == 1);
    }

    #[test]
    fn moving_the_frame_out_marks_it_running() {
        let mut c = toy(1, false);
        let (mut f, first) = c.begin().unwrap();
        assert!(first && c.running() && c.begin().is_none());
        assert!(matches!(c.state(), State::Running));
        f.left = 7;
        c.park(f);
        let (f, first) = c.begin().unwrap();
        assert!(!first && f.left == 7);
        c.park(f);
        assert_eq!(c.finish().map(|f| f.left), Some(7));
        assert!(c.done() && c.begin().is_none());
    }
}
