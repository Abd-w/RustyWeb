//! Opens the right decoder, and keeps the rest of the player safe from it.

use std::panic::{AssertUnwindSafe, catch_unwind};

use super::aac;
use super::opus::Opus;
use super::pcm::Pcm;
use super::symphonia::{Flac, Mp3};
use super::vorbis::Vorbis;
use super::{AudioDecoder, AudioError, Sound};
use crate::{Codec, Micros, Track};

/// Opens a decoder for the track.
///
/// `Sound` says the rate and the channels of what comes out, which can differ from the track: HE-AAC has twice the
/// rate, or two channels instead of one, and that may only show in the first packets. The number of channels is 1, 2, 4
/// (front and back), 6 or 8 for all usual files, because the few other layouts are filled up with silent channels.
pub fn open(track: &Track) -> Result<Box<dyn AudioDecoder>, AudioError> {
    let decoder = contain(|| open_plain(track))?;
    Ok(Box::new(Guarded {
        track: track.clone(),
        decoder: Some(decoder),
    }))
}

fn open_plain(track: &Track) -> Result<Box<dyn AudioDecoder>, AudioError> {
    Ok(match track.codec {
        Codec::Aac => Box::new(Aac(aac::Decoder::new(&track.setup).map_err(from_aac)?)),
        Codec::Mp3 => Box::new(Mp3::default()),
        Codec::Opus => Box::new(Opus::new(&track.setup)?),
        Codec::Vorbis => Box::new(Vorbis::new(&track.setup)?),
        Codec::Flac => Box::new(Flac::new(&track.setup)?),
        Codec::Pcm(format) => Box::new(Pcm::new(format, track)?),
        Codec::H264 | Codec::Vp8 | Codec::Vp9 | Codec::Av1 => {
            return Err(AudioError("the track has no sound".into()));
        }
    })
}

/// A decoder may panic on hostile data. That must not end more than the packet.
fn contain<T>(work: impl FnOnce() -> Result<T, AudioError>) -> Result<T, AudioError> {
    catch_unwind(AssertUnwindSafe(work))
        .unwrap_or_else(|_| Err(AudioError("the decoder failed on broken data".into())))
}

/// Far above anything that a good stream has, but not so far that the sound behind a damaged packet suffers.
const LOUDEST: f32 = 16.0;

struct Guarded {
    track: Track,
    /// Missing after a panic, because nobody knows what state it is in.
    decoder: Option<Box<dyn AudioDecoder>>,
}

impl AudioDecoder for Guarded {
    fn decode(&mut self, data: &[u8], pts: Micros) -> Result<Sound, AudioError> {
        if data.is_empty() {
            return Ok(Sound {
                pts,
                sample_rate: self.track.sample_rate,
                channels: self.track.channels,
                samples: Vec::new(),
            });
        }
        let mut decoder = match self.decoder.take() {
            Some(decoder) => decoder,
            None => contain(|| open_plain(&self.track))?,
        };
        let (decoder, result) = contain(move || {
            let result = decoder.decode(data, pts);
            Ok((decoder, result))
        })?;
        self.decoder = Some(decoder);
        let mut sound = result?;
        for sample in &mut sound.samples {
            // Damaged packets can give any number.
            *sample = if sample.is_finite() {
                sample.clamp(-LOUDEST, LOUDEST)
            } else {
                0.0
            };
        }
        fill_up(&mut sound);
        Ok(sound)
    }

    fn reset(&mut self) {
        if let Some(mut decoder) = self.decoder.take() {
            self.decoder = contain(move || {
                decoder.reset();
                Ok(decoder)
            })
            .ok();
        }
    }
}

/// Puts layouts with an odd number of channels into the next one that has a place for all of them.
fn fill_up(sound: &mut Sound) {
    const HALF_POWER: f32 = std::f32::consts::FRAC_1_SQRT_2;
    let samples = &sound.samples;
    let (channels, samples) = match sound.channels {
        // Left, right, centre.
        3 => {
            let frames = samples.as_chunks().0.iter();
            let filled = frames.flat_map(|&[l, r, c]| [l, r, c, 0.0, 0.0, 0.0]);
            (6, filled.collect())
        }
        5 => {
            let frames = samples.as_chunks().0.iter();
            let filled = frames.flat_map(|&[l, r, c, bl, br]| [l, r, c, 0.0, bl, br]);
            (6, filled.collect())
        }
        // 6.1, with one speaker in the back.
        7 => {
            let frames = samples.as_chunks().0.iter();
            let filled = frames.flat_map(|&[l, r, c, lfe, b, sl, sr]| {
                [l, r, c, lfe, b * HALF_POWER, b * HALF_POWER, sl, sr]
            });
            (8, filled.collect())
        }
        _ => return,
    };
    sound.channels = channels;
    sound.samples = samples;
}

struct Aac(aac::Decoder);

fn from_aac(error: aac::Broken) -> AudioError {
    AudioError(format!("AAC: {}", error.0))
}

impl AudioDecoder for Aac {
    fn decode(&mut self, data: &[u8], pts: Micros) -> Result<Sound, AudioError> {
        let frame = self.0.decode(data).map_err(from_aac)?;
        Ok(Sound {
            pts,
            sample_rate: frame.rate,
            channels: frame.channels,
            samples: frame.samples,
        })
    }

    fn reset(&mut self) {
        self.0.reset();
    }
}
