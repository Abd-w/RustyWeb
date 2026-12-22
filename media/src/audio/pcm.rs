//! Uncompressed sound.

use super::{AudioDecoder, AudioError, Sound};
use crate::{Micros, PcmFormat, Track};

pub struct Pcm {
    format: PcmFormat,
    sample_rate: u32,
    channels: u32,
}

impl Pcm {
    pub fn new(format: PcmFormat, track: &Track) -> Result<Self, AudioError> {
        if track.sample_rate == 0 || track.channels == 0 {
            return Err(AudioError("the file does not say what sound it has".into()));
        }
        Ok(Self {
            format,
            sample_rate: track.sample_rate,
            channels: track.channels,
        })
    }
}

fn convert<const N: usize>(data: &[u8], one: impl Fn([u8; N]) -> f32) -> Vec<f32> {
    data.as_chunks().0.iter().map(|&bytes| one(bytes)).collect()
}

const FULL_16: f32 = 32768.0;
const FULL_32: f32 = 2_147_483_648.0;

impl AudioDecoder for Pcm {
    fn decode(&mut self, data: &[u8], pts: Micros) -> Result<Sound, AudioError> {
        let int_16 = |value: i16| f32::from(value) / FULL_16;
        let int_32 = |value: i32| value as f32 / FULL_32;
        let mut samples = match self.format {
            PcmFormat::U8 => convert(data, |[a]| (f32::from(a) - 128.0) / 128.0),
            PcmFormat::S16Le => convert(data, |b| int_16(i16::from_le_bytes(b))),
            PcmFormat::S16Be => convert(data, |b| int_16(i16::from_be_bytes(b))),
            PcmFormat::S24Le => convert(data, |[a, b, c]| int_32(i32::from_le_bytes([0, a, b, c]))),
            PcmFormat::S24Be => convert(data, |[a, b, c]| int_32(i32::from_be_bytes([a, b, c, 0]))),
            PcmFormat::S32Le => convert(data, |b| int_32(i32::from_le_bytes(b))),
            PcmFormat::S32Be => convert(data, |b| int_32(i32::from_be_bytes(b))),
            PcmFormat::F32Le => convert(data, f32::from_le_bytes),
            PcmFormat::F32Be => convert(data, f32::from_be_bytes),
            PcmFormat::F64Le => convert(data, |b| f64::from_le_bytes(b) as f32),
            PcmFormat::ALaw => convert(data, |[a]| int_16(a_law(a))),
            PcmFormat::MuLaw => convert(data, |[a]| int_16(mu_law(a))),
        };
        let channels = self.channels as usize;
        samples.truncate(samples.len() / channels * channels);
        Ok(Sound {
            pts,
            sample_rate: self.sample_rate,
            channels: self.channels,
            samples,
        })
    }

    fn reset(&mut self) {}
}

/// G.711: a sign, an exponent of three bits and four bits of mantissa. Every second bit is flipped.
fn a_law(byte: u8) -> i16 {
    let byte = byte ^ 0x55;
    let exponent = byte >> 4 & 7;
    let mantissa = i16::from(byte & 15);
    let value = match exponent {
        0 => mantissa << 4 | 8,
        _ => (mantissa << 4 | 0x108) << (exponent - 1),
    };
    if byte & 0x80 != 0 { value } else { -value }
}

/// The same with all bits flipped, and with an offset that makes small values linear.
fn mu_law(byte: u8) -> i16 {
    let byte = !byte;
    let exponent = byte >> 4 & 7;
    let value = ((i16::from(byte & 15) << 3 | 0x84) << exponent) - 0x84;
    if byte & 0x80 != 0 { -value } else { value }
}
