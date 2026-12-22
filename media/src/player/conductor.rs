//! Shows pictures when the sound comes to them, and reports to the browser.

use std::sync::Arc;
use std::time::{Duration, Instant};

use super::{Listener, Playback, SOUND_CHANNELS, SOUND_RATE, Shared, State};
use crate::Micros;
use crate::audio::{AudioOutput, open_output, open_silent};
use crate::video::Picture;

/// How often the browser hears about the position.
const REPORT_EVERY: Duration = Duration::from_millis(50);

/// A picture this much before its time is closer to it than to the next check.
const EARLY: Micros = 2_000;

/// Sound that has to be decoded before playback starts.
const SOUND_RESERVE: Micros = 150_000;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase {
    /// Waits for the tracks.
    Opening,
    /// Waits for enough data to show and play `State::start`, or to go on where it ran out.
    Filling {
        is_seek: bool,
        reserve: Micros,
    },
    Ready,
    /// Everything was played.
    Ended,
}

pub fn run(shared: &Arc<Shared>, mut listener: impl Listener, app_name: Option<String>) {
    let mut conductor = Conductor {
        shared,
        phase: Phase::Opening,
        clock: Clock {
            app_name,
            output: None,
            has_sound: false,
            base: 0,
            since: None,
            speed: 1.0,
            last: 0,
        },
        reported: None,
        shown: 0,
        last_report: Instant::now(),
    };
    while conductor.step(&mut listener) {}
}

struct Conductor<'a> {
    shared: &'a Arc<Shared>,
    phase: Phase,
    clock: Clock,
    /// The last state that the browser was told.
    reported: Option<Playback>,
    /// The time of the picture that is seen.
    shown: Micros,
    last_report: Instant,
}

impl Conductor<'_> {
    /// Does one thing, or waits. Returns false when the player is closed.
    fn step(&mut self, listener: &mut impl Listener) -> bool {
        let shared = self.shared;
        let mut state = shared.lock();
        if state.closed {
            return false;
        }
        if let Some(message) = state.failure.clone() {
            state.now = None;
            drop(state);
            listener.failed(&message);
            return false;
        }
        if self.phase == Phase::Opening {
            let Some(info) = state.info.clone() else {
                drop(shared.wait(state));
                return true;
            };
            // A page can seek before the file is open. The seek comes next then, and its picture is the first one.
            drop(state);
            self.clock.has_sound = info.audio.is_some();
            listener.opened(&info);
            self.phase = Phase::Filling {
                is_seek: false,
                reserve: 0,
            };
            return true;
        }
        if let Some(time) = state.conductor_seek.take() {
            state.now = None;
            drop(state);
            self.clock.stop(shared);
            self.clock.jump(time);
            self.phase = Phase::Filling {
                is_seek: true,
                reserve: 0,
            };
            return true;
        }
        match self.phase {
            Phase::Filling { is_seek, reserve } => {
                if !is_filled(shared, &state, reserve) {
                    drop(shared.wait_for(state, Duration::from_millis(50)));
                    return true;
                }
                // After running out of data, the next picture may still have to wait for its time.
                let position = if is_seek {
                    state.start
                } else {
                    self.clock.last
                };
                let picture = take_due(&mut state, position);
                let picture = picture.or_else(|| {
                    // The video may begin later than the sound, or have a gap here. Something has to be seen.
                    let is_first = is_seek || self.reported.is_none();
                    is_first.then(|| state.pictures.pop_front()).flatten()
                });
                let playing = state.playing;
                drop(state);
                shared.changed.notify_all();
                self.phase = Phase::Ready;
                self.show(listener, picture);
                if is_seek {
                    listener.sought(position);
                    listener.position(position);
                }
                self.report(
                    listener,
                    if playing {
                        Playback::Playing
                    } else {
                        Playback::Paused
                    },
                );
                true
            }
            Phase::Ready => {
                let should_run = state.playing && !state.suspended && state.speed > 0.0;
                if !should_run {
                    state.now = None;
                    let playing = state.playing;
                    if self.clock.is_running() {
                        drop(state);
                        self.clock.stop(shared);
                        listener.position(self.clock.last);
                    } else if !playing && self.reported != Some(Playback::Paused) {
                        drop(state);
                    } else {
                        drop(shared.wait(state));
                        return true;
                    }
                    if !playing {
                        self.report(listener, Playback::Paused);
                    }
                    return true;
                }
                if !self.clock.is_running() || self.clock.speed != state.speed {
                    let speed = state.speed;
                    drop(state);
                    self.clock.start(shared, speed);
                    self.report(listener, Playback::Playing);
                    return true;
                }
                self.play(listener, state);
                true
            }
            Phase::Ended => {
                // A seek, or more data, starts it again.
                if state.read_all {
                    drop(shared.wait(state));
                } else {
                    self.phase = Phase::Filling {
                        is_seek: false,
                        reserve: 0,
                    };
                }
                true
            }
            Phase::Opening => true,
        }
    }

    fn play(&mut self, listener: &mut impl Listener, mut state: std::sync::MutexGuard<'_, State>) {
        let shared = self.shared;
        let now = self.clock.now(shared);
        state.now = Some(now);

        if let Some(picture) = take_due(&mut state, now + EARLY) {
            drop(state);
            shared.changed.notify_all();
            self.show(listener, Some(picture));
            self.report_position(listener, now);
            return;
        }

        let is_silent = shared.sound().queued() == 0;
        let has_ended = state.read_all
            && state.video_done
            && state.audio_done
            && state.pictures.is_empty()
            && is_silent
            && now >= state.read_end.max(state.last_picture.unwrap_or(0));
        if has_ended {
            state.now = None;
            let duration = state.info.as_ref().and_then(|info| info.duration);
            drop(state);
            self.clock.stop(shared);
            self.phase = Phase::Ended;
            // Some formats can only guess their length before all of it was read. When it is about right, the last
            // position has to reach it, because the browser compares the two to know that this is the end.
            let is_right = duration.is_some_and(|duration| (duration - now).abs() <= 100_000);
            if !is_right {
                listener.duration(now);
            }
            let end = duration
                .filter(|_| is_right)
                .map_or(now, |end| end.max(now));
            listener.position(end);
            listener.ended();
            return;
        }

        // A slow decoder is no reason to stop, only missing data is.
        let picture_is_missing = !state.video_done
            && state.pictures.is_empty()
            && state.video.packets.is_empty()
            && !state.read_all
            && now > state.last_picture.unwrap_or(0) + 100_000;
        let sound_is_missing =
            !state.audio_done && is_silent && state.audio.packets.is_empty() && !state.read_all;
        if picture_is_missing || sound_is_missing {
            state.now = None;
            drop(state);
            self.clock.stop(shared);
            self.phase = Phase::Filling {
                is_seek: false,
                reserve: shared.input.reserve(),
            };
            listener.position(self.clock.last);
            self.report(listener, Playback::Buffering);
            return;
        }

        let until_picture = state.pictures.front().map_or(Duration::MAX, |picture| {
            let time = (picture.pts - EARLY / 2 - now).max(0) as f64 / self.clock.speed;
            Duration::from_micros(time as u64)
        });
        let until_report = REPORT_EVERY.saturating_sub(self.last_report.elapsed());
        if until_report.is_zero() {
            drop(state);
            self.report_position(listener, now);
        } else {
            let wait = until_picture
                .min(until_report)
                .max(Duration::from_micros(500));
            drop(shared.wait_for(state, wait));
        }
    }

    fn show(&mut self, listener: &mut impl Listener, picture: Option<Picture>) {
        if let Some(picture) = picture {
            self.shown = picture.pts;
            listener.picture(picture);
        }
    }

    fn report(&mut self, listener: &mut impl Listener, playback: Playback) {
        if self.reported != Some(playback) {
            self.reported = Some(playback);
            listener.playback(playback);
        }
    }

    fn report_position(&mut self, listener: &mut impl Listener, now: Micros) {
        if self.last_report.elapsed() >= REPORT_EVERY {
            self.last_report = Instant::now();
            listener.position(now);
        }
    }
}

/// Takes the last picture that should be seen at `time`. Earlier ones are too late.
fn take_due(state: &mut State, time: Micros) -> Option<Picture> {
    let count = state
        .pictures
        .iter()
        .take_while(|picture| picture.pts <= time)
        .count();
    state.pictures.drain(..count).next_back()
}

fn is_filled(shared: &Shared, state: &State, reserve: Micros) -> bool {
    // A picture behind the first one shows that the first one is right for the start.
    let has_video = state.video_done
        || state
            .pictures
            .back()
            .is_some_and(|picture| picture.pts >= state.start || state.pictures.len() > 1);
    let has_audio = state.audio_done || shared.sound().queued() >= SOUND_RESERVE;
    let has_reserve = state.read_all
        || state.is_full()
        || state.video.has(reserve) && state.audio.has(reserve.saturating_sub(SOUND_RESERVE));
    has_video && has_audio && has_reserve
}

/// The time in the file. It follows the sound output, or the clock of the computer when there is no sound.
struct Clock {
    /// `None` when the sound should go nowhere.
    app_name: Option<String>,
    /// Opened when playback starts, because many videos on pages are never played.
    output: Option<Box<dyn AudioOutput>>,
    has_sound: bool,
    base: Micros,
    since: Option<Instant>,
    speed: f64,
    /// The time never goes back, except by a seek.
    last: Micros,
}

impl Clock {
    fn is_running(&self) -> bool {
        self.since.is_some()
    }

    fn start(&mut self, shared: &Arc<Shared>, speed: f64) {
        self.now(shared);
        self.speed = speed;
        self.base = self.last;
        self.since = Some(Instant::now());
        if !self.has_sound {
            return;
        }
        match &self.output {
            Some(output) => output.set_paused(false),
            None => self.output = open(shared, self.app_name.as_deref()),
        }
        if self.output.is_none() {
            // Not even a thread can be started. The video can go on.
            self.has_sound = false;
        }
    }

    fn stop(&mut self, shared: &Shared) {
        self.now(shared);
        self.since = None;
        if let Some(output) = &self.output {
            output.set_paused(true);
        }
    }

    /// The sound queue was already emptied.
    fn jump(&mut self, time: Micros) {
        self.last = time;
        self.base = time;
        if let Some(output) = &self.output {
            output.flush();
        }
    }

    fn now(&mut self, shared: &Shared) -> Micros {
        let Some(since) = self.since else {
            return self.last;
        };
        let now = match &self.output {
            Some(output) if self.has_sound => {
                let queue = shared.sound();
                queue.heard(output.latency())
            }
            _ => self.base + (since.elapsed().as_micros() as f64 * self.speed) as Micros,
        };
        self.last = self.last.max(now);
        self.last
    }
}

fn open(shared: &Arc<Shared>, app_name: Option<&str>) -> Option<Box<dyn AudioOutput>> {
    let fill = || {
        let shared = shared.clone();
        Box::new(move |samples: &mut [f32]| shared.sound().fill(samples))
    };
    if let Some(name) = app_name {
        match open_output(name, SOUND_RATE, SOUND_CHANNELS, fill()) {
            Ok(output) => return Some(output),
            Err(error) => log::warn!("playing without sound: {error}"),
        }
    }
    open_silent("", SOUND_RATE, SOUND_CHANNELS, fill())
        .inspect_err(|error| log::error!("no clock for the sound: {error}"))
        .ok()
}
