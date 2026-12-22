//! Takes media files apart into tracks and packets.
//!
//! Two rules hold for every demuxer here:
//! - `Packet::pts` below 0 marks sound that only warms the decoder up: encoder delay, or what an edit list cuts off.
//!   The player decodes it and throws the part before 0 away.
//! - `Packet::duration` is how much of the packet should be heard. It is shorter than the decoded sound when the
//!   encoder filled up the last packet.

use std::fmt;
use std::io::{self, Read, Seek};

use crate::{Micros, Packet, Track};

mod bytes;
mod codec;
mod flac;
mod frames;
mod input;
mod mp4;
mod ogg;
pub mod segment;
mod wav;
mod webm;

/// The bytes of a file. Reading waits for the network, and `Interrupted` means that the player wants the reader to
/// stop waiting, for example because of a seek.
#[expect(
    clippy::len_without_is_empty,
    reason = "nobody asks whether a file is empty"
)]
pub trait Source: Read + Seek + Send {
    /// The length in bytes, if it is known.
    fn len(&self) -> Option<u64>;
}

pub trait Demuxer: Send {
    fn tracks(&self) -> &[Track];

    /// `None` when the file does not say, as in a live stream.
    fn duration(&self) -> Option<Micros>;

    /// The next packet of any track, or `None` at the end of the file. After an `Interrupted` error this can be
    /// called again and no packet is lost.
    fn next_packet(&mut self) -> io::Result<Option<Packet>>;

    /// Continues at the last keyframe at or before `time`, for all tracks. Returns the time of that keyframe. After an
    /// `Interrupted` error, it is undefined where the demuxer stands until a seek succeeds.
    fn seek(&mut self, time: Micros) -> io::Result<Micros>;
}

/// The largest packet that is believed. It bounds what one wrong size field can make us read; a picture in 8K is far
/// smaller.
const MAX_PACKET: u64 = 64 << 20;

/// Decoders of sound need some packets before the wanted one until they are exact: 80 ms for Opus, one or two packets
/// for the others. A seek therefore puts sound this much earlier.
const PREROLL: Micros = 100_000;

/// Opens a file that stands at its start. The format is recognised by the content. An `Interrupted` error leaves
/// nothing behind, so opening must then start again with a new source.
///
/// Fails with `Unsupported` when the file is fine but nothing in it can be played.
pub fn open(source: Box<dyn Source>) -> io::Result<Box<dyn Demuxer>> {
    let mut input = input::Input::new(source);
    let start = input.peek(0, 16)?;
    if start.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
        return Ok(Box::new(webm::WebM::open(input)?));
    }
    if start.starts_with(b"OggS") {
        return Ok(Box::new(ogg::Ogg::open(input)?));
    }
    if matches!(start.get(..4), Some(b"RIFF" | b"RF64" | b"BW64"))
        && start.get(8..12) == Some(b"WAVE")
    {
        return Ok(Box::new(wav::Wav::open(input)?));
    }
    if mp4::looks_like_mp4(start) {
        return Ok(Box::new(mp4::Mp4::open(input)?));
    }
    let after_tags = frames::skip_id3(&mut input)?;
    if input.peek(after_tags, 4)? == b"fLaC" {
        return Ok(Box::new(flac::Flac::open(input, after_tags)?));
    }
    match frames::Frames::open(input, after_tags)? {
        Some(frames) => Ok(Box::new(frames)),
        None => Err(ParseError::unsupported("unknown file format").into()),
    }
}

/// What is wrong with a file. Unlike an `io::Error`, this never comes from the network.
#[derive(Clone, Debug, Eq, PartialEq)]
struct ParseError {
    unsupported: bool,
    message: String,
}

type Parsed<T> = Result<T, ParseError>;

impl ParseError {
    fn invalid(message: impl Into<String>) -> Self {
        Self {
            unsupported: false,
            message: message.into(),
        }
    }

    fn unsupported(message: impl Into<String>) -> Self {
        Self {
            unsupported: true,
            message: message.into(),
        }
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ParseError {}

impl From<ParseError> for io::Error {
    fn from(error: ParseError) -> Self {
        let kind = if error.unsupported {
            io::ErrorKind::Unsupported
        } else {
            io::ErrorKind::InvalidData
        };
        io::Error::new(kind, error)
    }
}

impl From<ParseError> for segment::SegmentError {
    fn from(error: ParseError) -> Self {
        Self::new(error.message)
    }
}

/// Converts `ticks` of `1 / timescale` seconds, rounded to the nearest microsecond.
fn to_micros(ticks: i64, timescale: u32) -> Micros {
    scale(ticks, 1_000_000, u64::from(timescale.max(1)))
}

/// `value * multiply / divide`, rounded to nearest, without overflow.
fn scale(value: i64, multiply: u64, divide: u64) -> i64 {
    let divide = i128::from(divide.max(1));
    let product = i128::from(value) * i128::from(multiply);
    let rounded = (product + divide / 2).div_euclid(divide);
    // A quarter of the range leaves room to add and subtract times without checks everywhere.
    rounded.clamp(i128::from(i64::MIN / 4), i128::from(i64::MAX / 4)) as i64
}

/// Keeps the promise that the decoding time never goes down, whatever the file says.
#[derive(Clone, Copy, Debug, Default)]
struct Rising(Option<Micros>);

impl Rising {
    fn next(&mut self, dts: Micros) -> Micros {
        let dts = self.0.map_or(dts, |last| dts.max(last));
        self.0 = Some(dts);
        dts
    }
}

/// Searches a file without an index for a place to start reading from, close before `goal`.
///
/// `low` and `high` are positions in the file with their times. `probe` finds the first place in a range where reading
/// can start, and its time. The search ends when no more than `enough` bytes are left between the two.
fn bisect(
    mut low: (u64, i64),
    mut high: (u64, i64),
    goal: i64,
    enough: u64,
    mut probe: impl FnMut(u64, u64) -> io::Result<Option<(u64, i64)>>,
) -> io::Result<(u64, i64)> {
    for step in 0..64 {
        let range = high.0.saturating_sub(low.0);
        if range <= enough {
            break;
        }
        // Files have a similar number of bytes per second everywhere, so a guess mostly lands close. Halving every
        // other time makes sure that this ends soon in any file.
        let guess = if step % 2 == 0 && low.1 <= goal && goal < high.1 {
            let part = i128::from(range) * (i128::from(goal) - i128::from(low.1))
                / (i128::from(high.1) - i128::from(low.1));
            (part as u64).saturating_sub(enough / 2)
        } else {
            range / 2
        };
        let middle = low.0 + guess.clamp(enough / 4, range - enough / 4);
        match probe(middle, high.0)? {
            Some((position, time)) if time <= goal => low = (position, time),
            Some((_, time)) => high = (middle, time),
            None => high.0 = middle,
        }
    }
    Ok(low)
}
