//! Plays one file or stream: keeps sound and picture together, and handles play, pause, seek, speed and volume.
//!
//! Four threads share a `State`. The reader takes packets out of the file, and is the only one that waits for the
//! network. Two threads decode. The conductor decides when to show a picture, and tells the browser what happens.
//!
//! The sound output sets the time, because the ear notices a stutter in sound sooner than the eye notices a picture that
//! comes some milliseconds late.

mod conductor;
mod decoding;
mod reader;
mod sound;

use std::collections::VecDeque;
use std::io;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::Duration;

use sound::SoundQueue;
pub use sound::Tap;

use crate::container::Demuxer;
use crate::mse::MediaSourceBuffers;
use crate::stream::Stream;
use crate::video::Picture;
use crate::{Micros, Packet, Track};

const SOUND_RATE: u32 = 48_000;
const SOUND_CHANNELS: u32 = 2;

/// How much the reader takes out of the file before it waits for the decoders.
const PACKETS_AHEAD: Micros = 1_500_000;
const MAX_PACKET_BYTES: usize = 64 << 20;

/// The speeds at which sound can be stretched.
const SPEEDS: std::ops::RangeInclusive<f64> = 0.25..=4.0;

/// Where the packets come from.
pub trait Input: Send + Sync + 'static {
    /// Waits for the start of the data and finds the tracks.
    fn open(&self) -> io::Result<Box<dyn Demuxer>>;

    /// Ends the waiting of the demuxer with `Interrupted`, now or the next time.
    fn interrupt(&self);

    /// Allows waiting again.
    fn resume(&self);

    /// Frees everything. The demuxer fails from now on.
    fn close(&self);

    /// How much has to be there before playback goes on, after it ran out of data.
    fn reserve(&self) -> Micros;
}

impl Input for Stream {
    fn open(&self) -> io::Result<Box<dyn Demuxer>> {
        crate::container::open(Box::new(self.reader()))
    }

    fn interrupt(&self) {
        self.interrupt();
    }

    fn resume(&self) {
        self.resume();
    }

    fn close(&self) {
        self.close();
    }

    fn reserve(&self) -> Micros {
        1_000_000
    }
}

impl Input for MediaSourceBuffers {
    fn open(&self) -> io::Result<Box<dyn Demuxer>> {
        Ok(Box::new(self.reader()?))
    }

    fn interrupt(&self) {
        self.interrupt();
    }

    /// A seek of the reader does this.
    fn resume(&self) {}

    fn close(&self) {
        self.close();
    }

    /// The media element has its own rule for when enough is buffered.
    fn reserve(&self) -> Micros {
        200_000
    }
}

/// What the player found in the file.
#[derive(Clone, Debug, PartialEq)]
pub struct Info {
    pub duration: Option<Micros>,
    pub video: Option<Track>,
    pub audio: Option<Track>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Playback {
    Paused,
    Playing,
    /// Playback should go on, but there is no data.
    Buffering,
}

/// Gets what happens, in order and from one thread. No lock of the player is held during a call.
pub trait Listener: Send + 'static {
    /// The tracks are known. This comes once, before all others.
    fn opened(&mut self, info: &Info);
    fn picture(&mut self, picture: Picture);
    fn position(&mut self, time: Micros);
    fn playback(&mut self, playback: Playback);
    /// The picture and the sound at the time that was asked for are ready.
    fn sought(&mut self, time: Micros);
    /// The file turned out to be shorter or longer than it said.
    fn duration(&mut self, duration: Micros);
    fn ended(&mut self);
    /// Nothing more will be played.
    fn failed(&mut self, message: &str);
}

/// Where the sound goes.
pub enum Speaker {
    /// The sound system, or nowhere if there is none.
    System {
        app_name: String,
    },
    Nowhere,
    /// Gets the samples at the speed at which they would be heard: 48000 Hz, stereo, interleaved.
    Tap(Tap),
}

pub struct Player {
    shared: Arc<Shared>,
}

struct Shared {
    state: Mutex<State>,
    changed: Condvar,
    /// Locked after `state` when both are needed, and alone by the sound output.
    sound: Mutex<SoundQueue>,
    input: Box<dyn Input>,
}

struct State {
    closed: bool,
    failure: Option<String>,
    info: Option<Info>,

    /// What the page wants.
    playing: bool,
    suspended: bool,
    muted: bool,
    tab_muted: bool,
    volume: f32,
    speed: f64,

    /// Counts the seeks. What was decoded for an earlier one is thrown away.
    generation: u32,
    /// Where playback starts, which is behind the keyframe where decoding starts.
    start: Micros,
    /// Set until the reader, or the conductor, begins with a seek.
    reader_seek: Option<Micros>,
    conductor_seek: Option<Micros>,

    video: Queue,
    audio: Queue,
    /// The reader came to the end of the file.
    read_all: bool,
    /// The end of the last packet of all.
    read_end: Micros,

    pictures: VecDeque<Picture>,
    /// The time of the newest picture that was decoded.
    last_picture: Option<Micros>,
    /// Nothing more will come from the decoders.
    video_done: bool,
    audio_done: bool,

    /// The time that is seen and heard, while playback runs.
    now: Option<Micros>,
}

/// Packets of one track that wait for the decoder.
#[derive(Default)]
struct Queue {
    exists: bool,
    packets: VecDeque<Packet>,
    bytes: usize,
}

impl Queue {
    fn push(&mut self, packet: Packet) {
        self.bytes += packet.data.len();
        self.packets.push_back(packet);
    }

    fn pop(&mut self) -> Option<Packet> {
        let packet = self.packets.pop_front()?;
        self.bytes -= packet.data.len();
        Some(packet)
    }

    fn clear(&mut self) {
        self.packets.clear();
        self.bytes = 0;
    }

    fn length(&self) -> Micros {
        match (self.packets.front(), self.packets.back()) {
            (Some(first), Some(last)) => last.dts - first.dts + last.duration,
            _ => 0,
        }
    }

    fn has(&self, length: Micros) -> bool {
        !self.exists || self.length() >= length
    }
}

impl State {
    fn is_full(&self) -> bool {
        self.video.has(PACKETS_AHEAD) && self.audio.has(PACKETS_AHEAD)
            || self.video.bytes + self.audio.bytes >= MAX_PACKET_BYTES
    }

    /// The decoders get more to do. A track that does not exist stays done.
    fn read_again(&mut self) {
        self.read_all = false;
        self.video_done = !self.video.exists;
        self.audio_done = !self.audio.exists;
    }

    fn loudness(&self) -> f32 {
        if self.muted || self.tab_muted {
            0.0
        } else {
            self.volume
        }
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn sound(&self) -> MutexGuard<'_, SoundQueue> {
        self.sound.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn wait<'a>(&self, state: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
        self.changed
            .wait(state)
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn wait_for<'a>(&self, state: MutexGuard<'a, State>, time: Duration) -> MutexGuard<'a, State> {
        self.changed
            .wait_timeout(state, time)
            .unwrap_or_else(PoisonError::into_inner)
            .0
    }

    fn change(&self, change: impl FnOnce(&mut State)) {
        change(&mut self.lock());
        self.changed.notify_all();
    }

    fn fail(&self, message: impl Into<String>) {
        self.change(|state| {
            state.failure.get_or_insert(message.into());
        });
    }

    fn spawn(self: &Arc<Self>, name: &str, work: impl FnOnce(&Shared) + Send + 'static) {
        let shared = self.clone();
        let result = thread::Builder::new()
            .name(name.into())
            .spawn(move || work(&shared));
        if let Err(error) = result {
            self.fail(format!("cannot start a thread: {error}"));
        }
    }
}

impl Player {
    /// Opens the input and shows its first picture. Playback waits for `play`.
    pub fn new(input: Box<dyn Input>, speaker: Speaker, listener: impl Listener) -> Self {
        let mut sound = SoundQueue::new(SOUND_RATE, SOUND_CHANNELS);
        let app_name = match speaker {
            Speaker::System { app_name } => Some(app_name),
            Speaker::Nowhere => None,
            Speaker::Tap(tap) => {
                sound.tap = Some(tap);
                None
            }
        };
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                closed: false,
                failure: None,
                info: None,
                playing: false,
                suspended: false,
                muted: false,
                tab_muted: false,
                volume: 1.0,
                speed: 1.0,
                generation: 0,
                start: 0,
                reader_seek: None,
                conductor_seek: None,
                video: Queue::default(),
                audio: Queue::default(),
                read_all: false,
                read_end: 0,
                pictures: VecDeque::new(),
                last_picture: None,
                video_done: false,
                audio_done: false,
                now: None,
            }),
            changed: Condvar::new(),
            sound: Mutex::new(sound),
            input,
        });
        let for_reader = shared.clone();
        shared.spawn("media reader", move |_| reader::run(&for_reader));
        let for_output = shared.clone();
        shared.spawn("media player", move |_| {
            conductor::run(&for_output, listener, app_name);
        });
        Self { shared }
    }

    pub fn play(&self) {
        self.shared.change(|state| state.playing = true);
    }

    pub fn pause(&self) {
        self.shared.change(|state| state.playing = false);
    }

    /// Whether `play` was not called, or `pause` was called since.
    pub fn is_paused(&self) -> bool {
        !self.shared.lock().playing
    }

    /// Goes to a time, also while an earlier seek is still running.
    pub fn seek(&self, time: Micros) {
        let mut state = self.shared.lock();
        let time = time.max(0);
        state.generation = state.generation.wrapping_add(1);
        state.start = time;
        state.reader_seek = Some(time);
        state.conductor_seek = Some(time);
        state.video.clear();
        state.audio.clear();
        state.pictures.clear();
        state.last_picture = None;
        // Measured by the time from before, the pictures of an earlier place would all be too late to decode.
        state.now = None;
        state.read_again();
        self.shared.sound().clear(time);
        // While the lock is held, so that the reader cannot see the interruption without its reason.
        self.shared.input.interrupt();
        drop(state);
        self.shared.changed.notify_all();
    }

    /// Between 0.25 and 4. 0 stops the time.
    pub fn set_speed(&self, speed: f64) {
        let speed = if speed > 0.0 {
            speed.clamp(*SPEEDS.start(), *SPEEDS.end())
        } else {
            0.0
        };
        self.shared.change(|state| state.speed = speed);
    }

    pub fn speed(&self) -> f64 {
        self.shared.lock().speed
    }

    /// From 0 to 1.
    pub fn set_volume(&self, volume: f64) {
        self.set_loudness(|state| state.volume = volume.clamp(0.0, 1.0) as f32);
    }

    pub fn volume(&self) -> f64 {
        f64::from(self.shared.lock().volume)
    }

    pub fn set_muted(&self, muted: bool) {
        self.set_loudness(|state| state.muted = muted);
    }

    pub fn is_muted(&self) -> bool {
        self.shared.lock().muted
    }

    /// Mutes the player for the whole tab, whatever the page wants.
    pub fn set_tab_muted(&self, muted: bool) {
        self.set_loudness(|state| state.tab_muted = muted);
    }

    fn set_loudness(&self, change: impl FnOnce(&mut State)) {
        let mut state = self.shared.lock();
        change(&mut state);
        self.shared.sound().volume = state.loudness();
    }

    /// Stops the time without a change to `is_paused`, for tabs that sleep.
    pub fn set_suspended(&self, suspended: bool) {
        self.shared.change(|state| state.suspended = suspended);
    }

    /// The input came to an end before, but has more data now.
    pub fn reopen(&self) {
        self.shared.change(|state| {
            if state.read_all {
                state.read_again();
                self.shared.sound().ended = false;
            }
        });
    }

    /// `None` until the file is open.
    pub fn info(&self) -> Option<Info> {
        self.shared.lock().info.clone()
    }

    /// Ends playback for good.
    pub fn close(&self) {
        self.shared.change(|state| {
            state.closed = true;
            state.video.clear();
            state.audio.clear();
            state.pictures.clear();
        });
        self.shared.input.close();
    }
}

impl Drop for Player {
    fn drop(&mut self) {
        self.close();
    }
}
