//! Sound that came but was not heard yet.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use super::{Listening, Piece, Track, lock};
use crate::audio::{Resampler, Sound};

pub const CHANNELS: u32 = 2;

pub struct Queue {
    samples: VecDeque<f32>,
    is_filling: bool,
    resampler: Resampler,
    /// How much waits before it is heard, in samples. Less would run out when a piece comes late.
    wanted: usize,
    /// With more than this waiting, the oldest is left out, because nobody wants to talk with a delay.
    most: usize,
}

impl Queue {
    /// The sound comes out with two channels.
    pub fn new(rate: u32) -> Self {
        let second = (rate * CHANNELS) as usize;
        Self {
            samples: VecDeque::new(),
            is_filling: true,
            resampler: Resampler::new(rate, CHANNELS),
            wanted: second / 25,
            most: second / 6,
        }
    }

    pub fn push(&mut self, sound: &Sound) {
        let sound = self.resampler.process(sound);
        self.samples.extend(sound.samples);
        if self.samples.len() > self.most {
            // Whole frames, or the channels would change places.
            let extra = (self.samples.len() - self.wanted) & !1;
            self.samples.drain(..extra);
        }
    }

    pub fn add_to(&mut self, out: &mut [f32], volume: f32) {
        if self.is_filling && self.samples.len() < self.wanted {
            return;
        }
        self.is_filling = self.samples.len() < out.len();
        let count = out.len().min(self.samples.len());
        for (out, sample) in out.iter_mut().zip(self.samples.drain(..count)) {
            *out += sample * volume;
        }
    }
}

/// Reads the sound of a track at its own pace, such as for Web Audio.
pub struct Reader {
    queue: Arc<Mutex<Queue>>,
    _listening: Listening,
    /// Keeps the device going.
    _track: Arc<Track>,
}

impl Reader {
    pub fn new(track: Arc<Track>, rate: u32) -> Self {
        let queue = Arc::new(Mutex::new(Queue::new(rate)));
        let own = queue.clone();
        let listening = track.listen(Box::new(move |piece| {
            if let Piece::Sound(sound) = piece {
                lock(&own).push(sound);
            }
        }));
        Self {
            queue,
            _listening: listening,
            _track: track,
        }
    }

    /// Fills this with frames of two samples, with silence where nothing came.
    pub fn read(&self, out: &mut [f32]) {
        out.fill(0.0);
        lock(&self.queue).add_to(out, 1.0);
    }
}
