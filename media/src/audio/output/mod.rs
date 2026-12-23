//! Plays samples on the sound system, or on nothing at all.

#[cfg(target_os = "linux")]
mod pulse;

use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use super::{AudioError, AudioOutput, FillSamples};
use crate::Micros;

/// Starts to play what `fill` gives, and fails when there is no sound system.
///
/// When the sound system goes away later, the output goes on without sound and looks for it again.
///
/// `fill` is not called while the output is paused. It must not call `flush`. The samples of a call count for `latency`
/// when `fill` returns. So inside of `fill`, `latency` is the time until the first new sample is heard, which is the
/// safest way to connect samples with a time.
#[cfg(target_os = "linux")]
pub fn open_output(
    app_name: &str,
    rate: u32,
    channels: u32,
    fill: FillSamples,
) -> Result<Box<dyn AudioOutput>, AudioError> {
    check(rate, channels)?;
    let player = pulse::Player::new(app_name, rate, channels)?;
    start(rate, channels, fill, |shared, sender, events| {
        player.run(shared, sender, events);
    })
}

/// Other systems have no sound yet, but the callers can already be the same.
#[cfg(not(target_os = "linux"))]
pub fn open_output(
    app_name: &str,
    rate: u32,
    channels: u32,
    fill: FillSamples,
) -> Result<Box<dyn AudioOutput>, AudioError> {
    log::warn!("sound output is not supported on this system yet");
    open_silent(app_name, rate, channels, fill)
}

/// Asks for samples at the right speed, and drops them. This keeps the time for videos on machines without sound.
pub fn open_silent(
    _app_name: &str,
    rate: u32,
    channels: u32,
    fill: FillSamples,
) -> Result<Box<dyn AudioOutput>, AudioError> {
    check(rate, channels)?;
    start(rate, channels, fill, |shared, _, events| {
        while shared.keep_time(events, Duration::from_secs(3600)) {}
    })
}

fn check(rate: u32, channels: u32) -> Result<(), AudioError> {
    // The limits of PulseAudio.
    if !(1000..=384_000).contains(&rate) || !(1..=32).contains(&channels) {
        return Err(AudioError(format!(
            "cannot play {channels} channels at {rate} Hz"
        )));
    }
    Ok(())
}

fn start(
    rate: u32,
    channels: u32,
    fill: FillSamples,
    run: impl FnOnce(&Shared, &Sender<Event>, &Receiver<Event>) + Send + 'static,
) -> Result<Box<dyn AudioOutput>, AudioError> {
    let shared = Arc::new(Shared {
        rate,
        channels,
        fill: Mutex::new(fill),
        state: Mutex::new(State::new()),
    });
    let (sender, events) = channel();
    let output = Output {
        shared: shared.clone(),
        events: sender.clone(),
    };
    std::thread::Builder::new()
        .name("sound output".into())
        .spawn(move || run(&shared, &sender, &events))
        .map_err(|error| AudioError(format!("cannot start the thread for sound: {error}")))?;
    Ok(Box::new(output))
}

enum Event {
    /// Something in `State` changed.
    Wake,
    /// Data from the sound server, for the connection with this number.
    #[cfg(target_os = "linux")]
    Message(u32, super::pulse::Message),
    #[cfg(target_os = "linux")]
    Closed(u32),
}

struct Output {
    shared: Arc<Shared>,
    events: Sender<Event>,
}

impl Output {
    fn wake(&self) {
        // The thread only ends when it is told to.
        let _ = self.events.send(Event::Wake);
    }
}

impl AudioOutput for Output {
    fn sample_rate(&self) -> u32 {
        self.shared.rate
    }

    fn channels(&self) -> u32 {
        self.shared.channels
    }

    fn set_paused(&self, paused: bool) {
        let mut state = self.shared.state();
        if state.paused != paused {
            // Time goes on when the sound does.
            state.stop(self.shared.rate);
            state.paused = paused;
            drop(state);
            self.wake();
        }
    }

    fn flush(&self) {
        // Waits until a running `fill` is over, so that nothing from before can follow.
        let _fill = lock(&self.shared.fill);
        let mut state = self.shared.state();
        state.heard = state.handed as f64;
        state.since = Instant::now();
        state.flush = true;
        drop(state);
        self.wake();
    }

    fn latency(&self) -> Micros {
        let state = self.shared.state();
        let heard = state.heard_at(Instant::now(), self.shared.rate);
        let frames = (state.handed as f64 - heard).max(0.0);
        (frames * 1e6 / f64::from(self.shared.rate)).round() as Micros
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        // From here on `fill` is not called, even if the thread needs a moment to end.
        *lock(&self.shared.fill) = Box::new(|samples| samples.fill(0.0));
        self.shared.state().stopped = true;
        self.wake();
    }
}

/// What the thread for sound and its owner both use. `fill` is always locked before `state`.
struct Shared {
    rate: u32,
    channels: u32,
    fill: Mutex<FillSamples>,
    state: Mutex<State>,
}

/// Counts frames since the start.
struct State {
    /// How many frames `fill` gave.
    handed: u64,
    /// How many frames had been heard at the time `since`. It may be more than `handed` when `fill` was not called in
    /// time.
    heard: f64,
    since: Instant,
    /// Whether frames are heard right now.
    running: bool,
    paused: bool,
    /// Whether everything that was handed over has to be thrown away.
    flush: bool,
    stopped: bool,
}

impl State {
    fn new() -> Self {
        Self {
            handed: 0,
            heard: 0.0,
            since: Instant::now(),
            running: false,
            paused: false,
            flush: false,
            stopped: false,
        }
    }

    fn heard_at(&self, now: Instant, rate: u32) -> f64 {
        if !self.running {
            return self.heard;
        }
        // An answer of the server may be about a time before `since`.
        let passed = if now >= self.since {
            now.duration_since(self.since).as_secs_f64()
        } else {
            -self.since.duration_since(now).as_secs_f64()
        };
        self.heard + passed * f64::from(rate)
    }

    fn set_heard(&mut self, heard: f64, at: Instant, running: bool) {
        self.heard = heard;
        self.since = at;
        self.running = running;
    }

    fn stop(&mut self, rate: u32) {
        let now = Instant::now();
        let heard = self.heard_at(now, rate).min(self.handed as f64);
        self.set_heard(heard, now, false);
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    /// Gets frames from the owner. Returns false, without any, when everything has to be thrown away first.
    fn take(&self, frames: usize, samples: &mut Vec<f32>) -> bool {
        samples.clear();
        samples.resize(frames * self.channels as usize, 0.0);
        let mut fill = lock(&self.fill);
        if self.state().flush {
            return false;
        }
        fill(samples);
        for sample in samples {
            if !sample.is_finite() {
                *sample = 0.0;
            }
        }
        self.state().handed += frames as u64;
        true
    }

    /// Plays to nobody for this time. Returns false when the output is closed.
    fn keep_time(&self, events: &Receiver<Event>, duration: Duration) -> bool {
        /// Like a real output, this one asks for samples before it needs them.
        const AHEAD: f64 = 0.04;
        const PERIOD: Duration = Duration::from_millis(10);
        /// After a longer pause of the whole machine, it goes on where it was.
        const LONGEST_GAP: f64 = 5.0;

        let rate = f64::from(self.rate);
        let end = Instant::now() + duration;
        let mut samples = Vec::new();
        loop {
            let now = Instant::now();
            let mut state = self.state();
            if state.stopped {
                return false;
            }
            state.flush = false;
            let paused = state.paused;
            let mut missing = 0;
            if !paused {
                let mut heard = state.heard_at(now, self.rate);
                if heard - state.handed as f64 > LONGEST_GAP * rate {
                    heard = state.handed as f64;
                }
                state.set_heard(heard, now, true);
                missing = (heard + AHEAD * rate - state.handed as f64).max(0.0) as usize;
            }
            drop(state);
            while missing > 0 {
                let frames = missing.min(self.rate as usize / 20);
                if !self.take(frames, &mut samples) {
                    break;
                }
                missing -= frames;
            }

            let Some(rest) = end
                .checked_duration_since(now)
                .filter(|rest| !rest.is_zero())
            else {
                return true;
            };
            let wait = if paused { rest } else { rest.min(PERIOD) };
            if let Err(RecvTimeoutError::Disconnected) = events.recv_timeout(wait) {
                return false;
            }
        }
    }
}
