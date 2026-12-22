//! MP3 and FLAC, by way of the crates of Symphonia.

use symphonia_bundle_flac::FlacDecoder;
use symphonia_bundle_mp3::MpaDecoder;
use symphonia_core::codecs::audio::well_known::{CODEC_ID_FLAC, CODEC_ID_MP3};
use symphonia_core::codecs::audio::{
    AudioCodecParameters, AudioDecoder as Decoder, AudioDecoderOptions,
};
use symphonia_core::errors::Error;
use symphonia_core::packet::PacketRef;
use symphonia_core::units::{Duration, Timestamp};

use super::{AudioDecoder, AudioError, Sound};
use crate::Micros;

impl From<Error> for AudioError {
    fn from(error: Error) -> Self {
        Self(error.to_string())
    }
}

fn decode(decoder: &mut dyn Decoder, data: &[u8], pts: Micros) -> Result<Sound, AudioError> {
    let packet = PacketRef::new(0, Timestamp::new(0), Duration::new(0), data);
    let buffer = decoder.decode_ref(&packet)?;
    let mut samples = Vec::new();
    buffer.copy_to_vec_interleaved(&mut samples);
    Ok(Sound {
        pts,
        sample_rate: buffer.spec().rate(),
        channels: buffer.spec().channels().count() as u32,
        samples,
    })
}

pub struct Flac(FlacDecoder);

impl Flac {
    /// `stream_info` are the 34 bytes of STREAMINFO.
    pub fn new(stream_info: &[u8]) -> Result<Self, AudioError> {
        let mut parameters = AudioCodecParameters::new();
        parameters
            .for_codec(CODEC_ID_FLAC)
            .with_extra_data(stream_info.into());
        let options = AudioDecoderOptions::default();
        Ok(Self(FlacDecoder::try_new(&parameters, &options)?))
    }
}

impl AudioDecoder for Flac {
    fn decode(&mut self, data: &[u8], pts: Micros) -> Result<Sound, AudioError> {
        decode(&mut self.0, data, pts)
    }

    fn reset(&mut self) {
        self.0.reset();
    }
}

/// MP3. The decoder wants exactly one frame at a time, and all frames with the same rate and channels. Files are not
/// that strict, so this takes packets apart and starts anew when the frames change.
#[derive(Default)]
pub struct Mp3 {
    decoder: Option<(FrameKind, MpaDecoder)>,
}

/// What must stay the same from frame to frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct FrameKind {
    rate: u32,
    mono: bool,
}

/// Reads the four bytes in front of a frame of layer 3. Also returns the length of the frame, if it is known.
fn parse_header(data: &[u8]) -> Option<(FrameKind, Option<usize>)> {
    let header = u32::from_be_bytes(*data.first_chunk()?);
    let version = header >> 19 & 3;
    if header >> 21 != 0x7ff || version == 1 || header >> 17 & 3 != 1 {
        return None;
    }
    let first_version = version == 3;
    let rate = *[44100u32, 48000, 32000].get((header >> 10 & 3) as usize)?;
    let rate = match version {
        3 => rate,
        2 => rate / 2,
        _ => rate / 4,
    };
    let kilobits = if first_version {
        [
            0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0,
        ]
    } else {
        [
            0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0,
        ]
    }[(header >> 12 & 15) as usize];
    let padding = header >> 9 & 1;
    let factor = if first_version { 144_000 } else { 72_000 };
    let length = (kilobits > 0).then(|| (factor * kilobits / rate + padding) as usize);
    let mono = header >> 6 & 3 == 3;
    Some((FrameKind { rate, mono }, length))
}

impl AudioDecoder for Mp3 {
    fn decode(&mut self, data: &[u8], pts: Micros) -> Result<Sound, AudioError> {
        let mut result = Sound {
            pts,
            ..Sound::default()
        };
        let mut rest = data;
        while !rest.is_empty() {
            let Some((kind, length)) = parse_header(rest) else {
                if result.samples.is_empty() {
                    return Err(AudioError("this is not a frame of MP3".into()));
                }
                // Filling behind the last frame.
                break;
            };
            let frame;
            (frame, rest) = rest.split_at(length.unwrap_or(rest.len()).min(rest.len()));
            if self.decoder.as_ref().is_none_or(|(old, _)| *old != kind) {
                let mut parameters = AudioCodecParameters::new();
                parameters.for_codec(CODEC_ID_MP3);
                let options = AudioDecoderOptions::default();
                self.decoder = Some((kind, MpaDecoder::try_new(&parameters, &options)?));
            }
            let Some((_, decoder)) = &mut self.decoder else {
                break;
            };
            let sound = decode(decoder, frame, pts)?;
            if result.samples.is_empty() {
                result = sound;
            } else if (result.sample_rate, result.channels) == (sound.sample_rate, sound.channels) {
                result.samples.extend(sound.samples);
            }
        }
        Ok(result)
    }

    fn reset(&mut self) {
        self.decoder = None;
    }
}
