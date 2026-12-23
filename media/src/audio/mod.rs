//! Turns compressed sound into samples, and plays samples.

mod aac;
mod decode;
#[cfg(target_os = "linux")]
mod input;
mod opus;
mod output;
mod pcm;
#[cfg(target_os = "linux")]
mod pulse;
mod remix;
mod resample;
mod symphonia;
mod transform;
mod vorbis;

pub use decode::open;
#[cfg(target_os = "linux")]
pub use input::{AudioInput, Microphone, TakeSamples, microphones, open_input};
pub use output::{open_output, open_silent};
pub use remix::remix;
pub use resample::Resampler;

use crate::{Micros, Packet};

/// Decoded sound: interleaved samples, usually between -1 and 1.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sound {
    /// The time of the first frame.
    pub pts: Micros,
    pub sample_rate: u32,
    pub channels: u32,
    pub samples: Vec<f32>,
}

impl Sound {
    /// Cuts off what lies before `start`, and what the packet has only because the encoder filled it up.
    pub fn trim(&mut self, start: Micros, packet: &Packet) {
        let channels = self.channels as usize;
        if channels == 0 || self.sample_rate == 0 {
            return;
        }
        let rate = f64::from(self.sample_rate);
        let frames_in = |time: Micros| (time.max(0) as f64 * rate / 1e6).round() as usize;
        if packet.duration > 0 {
            let frames = frames_in(packet.pts + packet.duration - self.pts);
            // Less than a millisecond is a rounding error, and cutting it off would be heard.
            if frames + frames_in(1000) < self.samples.len() / channels {
                self.samples.truncate(frames * channels);
            }
        }
        let early = frames_in(start - self.pts).min(self.samples.len() / channels);
        if early > 0 {
            self.samples.drain(..early * channels);
            self.pts += (early as f64 * 1e6 / rate).round() as Micros;
        }
    }
}

#[derive(Debug)]
pub struct AudioError(pub String);

impl std::fmt::Display for AudioError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for AudioError {}

pub trait AudioDecoder: Send {
    /// Decodes one packet. After an error the decoder can continue with the next packet.
    fn decode(&mut self, data: &[u8], pts: Micros) -> Result<Sound, AudioError>;

    /// Forgets the sound before, when playback goes on at another place.
    fn reset(&mut self);
}

/// Where sound goes. It asks for samples from its own thread, at the speed at which they are heard.
pub trait AudioOutput: Send {
    fn sample_rate(&self) -> u32;
    fn channels(&self) -> u32;
    /// A paused output keeps what it has, and is silent at once.
    fn set_paused(&self, paused: bool);
    /// Throws away what was handed over but not heard yet.
    fn flush(&self);
    /// How much of what was handed over has not been heard yet, in microseconds.
    fn latency(&self) -> Micros;
}

/// Fills the whole slice with interleaved samples, and with silence when there are none. It must not wait.
pub type FillSamples = Box<dyn FnMut(&mut [f32]) + Send>;
