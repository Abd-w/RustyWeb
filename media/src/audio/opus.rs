//! Opus. The decoder is the crate `opuscule`; this adds the header, the gain and the order of the channels.

use opuscule::{Channels, Decoder, MsDecoder, SampleRate};

use super::{AudioDecoder, AudioError, Sound, vorbis};
use crate::Micros;

const RATE: u32 = 48000;
/// The longest packet, 120 ms, in frames.
const MAX_FRAMES: usize = 5760;

pub struct Opus {
    channels: usize,
    streams: MsDecoder,
    decoders: Vec<Decoder>,
    gain: f32,
    /// For each output channel, the channel of the decoder.
    order: Vec<usize>,
    buffer: Vec<f32>,
}

fn broken() -> AudioError {
    AudioError("the header of the Opus sound is broken".into())
}

impl Opus {
    /// `head` is the packet `OpusHead` of RFC 7845.
    pub fn new(head: &[u8]) -> Result<Self, AudioError> {
        if head.len() < 19 || !head.starts_with(b"OpusHead") || head[8] >= 16 {
            return Err(broken());
        }
        let channels = usize::from(head[9]);
        let gain = i16::from_le_bytes([head[16], head[17]]);
        let family = head[18];
        let (streams, coupled, mapping) = if family == 0 {
            if !(1..=2).contains(&channels) {
                return Err(broken());
            }
            (1, channels - 1, &[0, 1][..channels])
        } else {
            let mapping = head.get(21..21 + channels).ok_or_else(broken)?;
            (usize::from(head[19]), usize::from(head[20]), mapping)
        };
        let order = if family == 1 {
            vorbis::channel_order(channels)
        } else {
            (0..channels).collect()
        };
        let streams = MsDecoder::new(channels, streams, coupled, mapping).map_err(|_| broken())?;
        let mut opus = Self {
            channels,
            streams,
            decoders: Vec::new(),
            gain: 10f32.powf(f32::from(gain) / (20.0 * 256.0)),
            order,
            buffer: vec![0.0; MAX_FRAMES * channels],
        };
        opus.reset();
        Ok(opus)
    }
}

impl AudioDecoder for Opus {
    fn decode(&mut self, data: &[u8], pts: Micros) -> Result<Sound, AudioError> {
        let frames = self
            .streams
            .decode(&mut self.decoders, Some(data), &mut self.buffer, false)
            .map_err(|error| AudioError(format!("Opus: {error}")))?;
        let mut samples = Vec::with_capacity(frames * self.channels);
        for frame in self.buffer.chunks_exact(self.channels).take(frames) {
            samples.extend(self.order.iter().map(|&channel| frame[channel] * self.gain));
        }
        Ok(Sound {
            pts,
            sample_rate: RATE,
            channels: self.channels as u32,
            samples,
        })
    }

    fn reset(&mut self) {
        self.decoders = (0..self.streams.nb_streams())
            .map(|stream| {
                let channels: Channels = self.streams.stream_channels(stream);
                Decoder::new(SampleRate::Hz48000, channels)
            })
            .collect();
    }
}
