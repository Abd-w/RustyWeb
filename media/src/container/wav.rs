//! WAV files with uncompressed sound.

use std::io;

use super::bytes::Bytes;
use super::input::Input;
use super::{Demuxer, ParseError, Parsed, codec, scale, to_micros};
use crate::{Codec, Look, Micros, Packet, PcmFormat, Track};

pub(super) struct Wav {
    input: Input,
    tracks: [Track; 1],
    /// The bytes of one sample of all channels.
    frame: u32,
    start: u64,
    /// Where the sound ends, if that is known.
    end: Option<u64>,
    position: u64,
}

struct Format {
    codec: PcmFormat,
    channels: u32,
    sample_rate: u32,
    frame: u32,
}

fn parse_format(format: &[u8]) -> Parsed<Format> {
    let mut bytes = Bytes(format);
    let mut u16 = || bytes.array().map(u16::from_le_bytes);
    let mut kind = u16()?;
    let channels = u32::from(u16()?);
    let sample_rate = u32::from(u16()?) | u32::from(u16()?) << 16;
    u16()?;
    u16()?;
    let frame = u32::from(u16()?);
    let bits = u16()?;
    if kind == 0xfffe {
        // The real kind is the start of an identifier in the longer version of this chunk.
        for _ in 0..4 {
            u16()?;
        }
        kind = u16()?;
    }
    let codec = match (kind, bits) {
        (1, 8) => PcmFormat::U8,
        (1, 16) => PcmFormat::S16Le,
        (1, 24) => PcmFormat::S24Le,
        (1, 32) => PcmFormat::S32Le,
        (3, 32) => PcmFormat::F32Le,
        (3, 64) => PcmFormat::F64Le,
        (6, 8) => PcmFormat::ALaw,
        (7, 8) => PcmFormat::MuLaw,
        _ => {
            return Err(ParseError::unsupported(format!(
                "sound format {kind} with {bits} bits in WAV is not supported"
            )));
        }
    };
    if channels == 0 || sample_rate == 0 || frame != channels * codec::pcm_bytes(codec) {
        return Err(ParseError::invalid("broken WAV header"));
    }
    Ok(Format {
        codec,
        channels,
        sample_rate,
        frame,
    })
}

impl Wav {
    pub fn open(mut input: Input) -> io::Result<Self> {
        let mut position = 12;
        let mut format = None;
        // In files over 4 GB the size of the sound is in a chunk of its own.
        let mut long_size = None;
        let (start, size) = loop {
            let mut header = Bytes(input.get(position, 8)?);
            let name: [u8; 4] = header.array()?;
            let size = u32::from_le_bytes(header.array()?);
            let body = position + 8;
            match &name {
                b"data" => break (body, size),
                b"fmt " => {
                    let bytes = input.get(body, size.min(40) as usize)?;
                    format = Some(parse_format(bytes)?);
                }
                b"ds64" => {
                    let mut bytes = Bytes(input.get(body, 16)?);
                    bytes.take(8)?;
                    long_size = Some(u64::from_le_bytes(bytes.array()?));
                }
                _ => (),
            }
            // Chunks start at even positions.
            position = body + u64::from(size) + u64::from(size & 1);
        };
        let format = format.ok_or_else(|| ParseError::invalid("WAV without a format"))?;
        let size = match (size, long_size) {
            (u32::MAX, Some(size)) => Some(size),
            // The writer did not know the size, or could not go back to fill it in.
            (0 | u32::MAX, _) => None,
            (size, _) => Some(size.into()),
        };
        let end = match (size.map(|size| start.saturating_add(size)), input.len()) {
            (Some(end), Some(length)) => Some(end.min(length)),
            (end, length) => end.or(length),
        };
        Ok(Self {
            input,
            tracks: [Track {
                id: 1,
                codec: Codec::Pcm(format.codec),
                setup: Vec::new(),
                width: 0,
                height: 0,
                look: Look::default(),
                sample_rate: format.sample_rate,
                channels: format.channels,
            }],
            frame: format.frame,
            start,
            end,
            position: start,
        })
    }

    fn micros(&self, position: u64) -> Micros {
        let frames = position.saturating_sub(self.start) / u64::from(self.frame);
        to_micros(
            frames.try_into().unwrap_or(i64::MAX),
            self.tracks[0].sample_rate,
        )
    }

    /// How many frames go into a packet: about 20 ms.
    fn packet_frames(&self) -> u64 {
        (self.tracks[0].sample_rate / 50).clamp(64, 4096).into()
    }
}

impl Demuxer for Wav {
    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn duration(&self) -> Option<Micros> {
        self.end.map(|end| self.micros(end))
    }

    fn next_packet(&mut self) -> io::Result<Option<Packet>> {
        let frame = u64::from(self.frame);
        let left = self
            .end
            .map_or(u64::MAX, |end| end.saturating_sub(self.position));
        let size = (self.packet_frames() * frame).min(left);
        let mut data = self.input.peek(self.position, size as usize)?.to_vec();
        data.truncate(data.len() - data.len() % frame as usize);
        if data.is_empty() {
            return Ok(None);
        }
        let pts = self.micros(self.position);
        self.position += data.len() as u64;
        Ok(Some(Packet {
            track: 1,
            pts,
            dts: pts,
            duration: self.micros(self.position) - pts,
            keyframe: true,
            data,
            new_track: None,
        }))
    }

    fn seek(&mut self, time: Micros) -> io::Result<Micros> {
        let time = time.clamp(0, i64::MAX / 4);
        let rate = u64::from(self.tracks[0].sample_rate);
        let packet = self.packet_frames();
        let sample = scale(time, rate, 1_000_000) as u64;
        let last = self.end.map_or(u64::MAX, |end| {
            (end - self.start.min(end)) / u64::from(self.frame)
        });
        let sample = sample.min(last.saturating_sub(1)) / packet * packet;
        self.position = self
            .start
            .saturating_add(sample.saturating_mul(self.frame.into()));
        Ok(self.micros(self.position))
    }
}
