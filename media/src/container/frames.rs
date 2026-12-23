//! Files that are only frames of MP3 or AAC one after the other, perhaps with tags around them.
//!
//! Such files say little about themselves. How long they last, and where a time is in the file, is estimated from the
//! size of the first frames when no better information is in the file.

use std::io;

use super::input::Input;
use super::{Demuxer, PREROLL, codec, scale, to_micros};
use crate::{Codec, Look, Micros, Packet, Track};

/// How far from the start the first frame may be, after the tags.
const MAX_JUNK: u64 = 128 << 10;

/// A seek reads over this much rather than guess, because guesses are off by some frames.
const MAX_WALK: u64 = 512 << 10;

/// A decoder of MP3 gives its sound this many samples late.
const MP3_DECODER_DELAY: i64 = 529;

#[derive(Clone, Copy, Debug, PartialEq)]
struct FrameHeader {
    codec: Codec,
    /// The length of the frame with its header.
    size: usize,
    /// How many bytes at the front are not for the decoder.
    header: usize,
    samples: u32,
    sample_rate: u32,
    channels: u32,
    /// In bits per second. 0 for AAC, where only the size matters.
    bit_rate: u32,
    /// The object type of AAC.
    object: u8,
    rate_index: u8,
}

/// How many bytes `FrameHeader::parse` needs.
const HEADER: usize = 7;

impl FrameHeader {
    fn parse(bytes: &[u8]) -> Option<Self> {
        if *bytes.first()? != 0xff {
            return None;
        }
        Self::parse_mp3(bytes).or_else(|| Self::parse_aac(bytes))
    }

    fn parse_mp3(bytes: &[u8]) -> Option<Self> {
        let &[_, second, third, fourth, ..] = bytes else {
            return None;
        };
        // Layer 3 only. The version is 2.5, 2 or 1.
        if second & 0xe6 != 0xe2 {
            return None;
        }
        let version = second >> 3 & 3;
        let rate = *[44_100, 48_000, 32_000].get(usize::from(third >> 2 & 3))?;
        let (sample_rate, newest) = match version {
            0 => (rate / 4, false),
            2 => (rate / 2, false),
            3 => (rate, true),
            _ => return None,
        };
        const RATES: [u16; 14] = [
            32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
        ];
        const LOW_RATES: [u16; 14] = [8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160];
        let index = usize::from(third >> 4).checked_sub(1)?;
        let rates = if newest { RATES } else { LOW_RATES };
        let bit_rate = u32::from(*rates.get(index)?) * 1000;
        let samples = if newest { 1152 } else { 576 };
        let padding = u32::from(third >> 1 & 1);
        Some(Self {
            codec: Codec::Mp3,
            size: (samples / 8 * bit_rate / sample_rate + padding) as usize,
            header: 0,
            samples,
            sample_rate,
            channels: if fourth >> 6 == 3 { 1 } else { 2 },
            bit_rate,
            object: 0,
            rate_index: 0,
        })
    }

    fn parse_aac(bytes: &[u8]) -> Option<Self> {
        let &[_, second, third, fourth, fifth, sixth, seventh, ..] = bytes else {
            return None;
        };
        if second & 0xf6 != 0xf0 {
            return None;
        }
        let rate_index = third >> 2 & 15;
        let sample_rate = codec::aac_rate(rate_index.into())?;
        let header = if second & 1 == 1 { 7 } else { 9 };
        let size =
            usize::from(fourth & 3) << 11 | usize::from(fifth) << 3 | usize::from(sixth >> 5);
        if size <= header {
            return None;
        }
        Some(Self {
            codec: Codec::Aac,
            size,
            header,
            samples: 1024 * (u32::from(seventh & 3) + 1),
            sample_rate,
            channels: u32::from(third & 1) << 2 | u32::from(fourth >> 6),
            bit_rate: 0,
            object: (third >> 6) + 1,
            rate_index,
        })
    }

    /// Whether both can be from one stream.
    fn fits(&self, other: &Self) -> bool {
        self.codec == other.codec
            && self.sample_rate == other.sample_rate
            && self.object == other.object
    }
}

/// How many samples an MP3 frame holds, or 0 if it is broken.
pub(super) fn mp3_samples(frame: &[u8]) -> u32 {
    FrameHeader::parse(frame).map_or(0, |header| match header.codec {
        Codec::Mp3 => header.samples,
        _ => 0,
    })
}

/// Returns where the ID3 tags at the start of a file end.
pub(super) fn skip_id3(input: &mut Input) -> io::Result<u64> {
    let mut position = 0;
    // Broken software sometimes writes several.
    for _ in 0..16 {
        match id3_length(input.peek(position, 10)?) {
            Some(length) => position += length,
            None => break,
        }
    }
    Ok(position)
}

fn id3_length(header: &[u8]) -> Option<u64> {
    let &[b'I', b'D', b'3', _, _, flags, a, b, c, d] = header else {
        return None;
    };
    let size = [a, b, c, d]
        .iter()
        .fold(0, |size, &byte| size << 7 | u64::from(byte & 0x7f));
    let footer = if flags & 0x10 != 0 { 10 } else { 0 };
    Some(10 + size + footer)
}

/// Looks for a frame from `position` on, and moves `position` forward while it finds none. A frame counts only when
/// `followers` others come right after it, because the pattern of a header is common in other data.
fn find_frame(
    input: &mut Input,
    position: &mut u64,
    limit: u64,
    like: Option<&FrameHeader>,
    followers: usize,
) -> io::Result<Option<FrameHeader>> {
    const STEP: usize = 4096;
    while *position < limit {
        let count = input.peek(*position, STEP + HEADER)?.len();
        for offset in 0..count.min(STEP) {
            let start = *position + offset as u64;
            let Some(first) = FrameHeader::parse(input.buffered(start)) else {
                continue;
            };
            if like.is_some_and(|like| !like.fits(&first)) {
                continue;
            }
            // Everything from here on is kept, so a wrong guess costs no jump.
            input.keep_from(start);
            let mut next = start + first.size as u64;
            let mut good = true;
            for _ in 0..followers {
                let bytes = input.peek(next, HEADER)?;
                match FrameHeader::parse(bytes) {
                    Some(header) if header.fits(&first) => next += header.size as u64,
                    // The last frame, or a tag behind it.
                    _ => {
                        let tag = bytes.starts_with(b"TAG") || bytes.starts_with(b"APETAGE");
                        let end = bytes.is_empty();
                        good = tag || end && next <= start + input.buffered(start).len() as u64;
                        break;
                    }
                }
            }
            if good {
                *position = start;
                return Ok(Some(first));
            }
        }
        if count < STEP + HEADER {
            break;
        }
        *position += STEP as u64;
    }
    Ok(None)
}

/// What the first frame of an MP3 file can say about the others, in place of sound.
#[derive(Default)]
struct Summary {
    frames: Option<u32>,
    bytes: Option<u32>,
    /// Where each hundredth of the time starts, in 256ths of the bytes.
    places: Option<[u8; 100]>,
    /// Samples that the encoder added at the start and the end.
    delay: i64,
    padding: i64,
    constant_rate: bool,
}

fn parse_summary(frame: &[u8], header: &FrameHeader) -> Option<Summary> {
    use super::bytes::Bytes;
    let mut summary = Summary::default();
    if frame.get(36..40) == Some(b"VBRI") {
        let mut bytes = Bytes(&frame[40..]);
        bytes.take(6).ok()?;
        summary.bytes = Some(bytes.u32().ok()?);
        summary.frames = Some(bytes.u32().ok()?);
        return Some(summary);
    }
    let side = match (header.samples == 1152, header.channels == 1) {
        (true, false) => 32,
        (true, true) | (false, false) => 17,
        (false, true) => 9,
    };
    let mut bytes = Bytes(frame.get(4 + side..)?);
    match bytes.take(4).ok()? {
        b"Xing" => (),
        b"Info" => summary.constant_rate = true,
        _ => return None,
    }
    let flags = bytes.u32().ok()?;
    if flags & 1 != 0 {
        summary.frames = Some(bytes.u32().ok()?);
    }
    if flags & 2 != 0 {
        summary.bytes = Some(bytes.u32().ok()?);
    }
    if flags & 4 != 0 {
        summary.places = Some(bytes.array().ok()?);
    }
    if flags & 8 != 0 {
        bytes.u32().ok()?;
    }
    // What follows is an extension of LAME, which others write too.
    if let Ok(encoder) = bytes.take(9)
        && encoder[0].is_ascii_alphabetic()
        && bytes.take(12).is_ok()
        && let Ok([a, b, c]) = bytes.array()
    {
        summary.delay = i64::from(a) << 4 | i64::from(b >> 4);
        summary.padding = i64::from(b & 15) << 8 | i64::from(c);
    }
    Some(summary)
}

pub(super) struct Frames {
    input: Input,
    tracks: [Track; 1],
    first: FrameHeader,
    summary: Summary,
    /// Where the first frame with sound is.
    start: u64,
    /// The bytes that this many samples take on average.
    average: (u64, u64),
    /// The samples at the start that are not from the original sound.
    skip: i64,
    /// Where the original sound ends, if that is known.
    end: Option<i64>,
    duration: Option<Micros>,

    position: u64,
    /// How many samples come before `position`.
    samples: i64,
    /// Whether `samples` was counted, not guessed.
    exact: bool,
    /// Places that were passed, about one for each second, as pairs of samples and position.
    passed: Vec<(i64, u64)>,
}

impl Frames {
    /// Returns `None` when these are no frames.
    pub fn open(mut input: Input, tags_end: u64) -> io::Result<Option<Self>> {
        let mut position = tags_end;
        let limit = tags_end + MAX_JUNK;
        let Some(first) = find_frame(&mut input, &mut position, limit, None, 2)? else {
            return Ok(None);
        };
        let mut start = position;
        let mut summary = Summary::default();
        if first.codec == Codec::Mp3
            && let Some(found) = parse_summary(input.peek(position, first.size)?, &first)
        {
            summary = found;
            start += first.size as u64;
        }

        // Measure the frames that are in memory anyway.
        let mut bytes = 0;
        let mut samples = 0;
        let mut constant = true;
        while let Some(frame) = FrameHeader::parse(input.buffered(start + bytes))
            && frame.fits(&first)
        {
            constant &= first.bit_rate == frame.bit_rate && first.bit_rate > 0;
            bytes += frame.size as u64;
            samples += u64::from(frame.samples);
        }
        if samples == 0 {
            (bytes, samples) = (first.size as u64, first.samples.into());
        }
        summary.constant_rate = constant && (summary.constant_rate || summary.frames.is_none());
        let average = if summary.constant_rate {
            // Padding makes frames differ by a byte, and this includes it.
            (first.bit_rate.into(), 8 * u64::from(first.sample_rate))
        } else if let (Some(frames @ 1..), Some(all @ 1..)) = (summary.frames, summary.bytes) {
            (all.into(), u64::from(frames) * u64::from(first.samples))
        } else {
            (bytes, samples)
        };

        let has_delay = summary.delay > 0 || summary.padding > 0;
        let skip = if has_delay {
            summary.delay + MP3_DECODER_DELAY
        } else {
            0
        };
        let counted = summary
            .frames
            .filter(|&frames| frames > 0)
            .map(|frames| i64::from(frames) * i64::from(first.samples));
        let end = counted.map(|samples| {
            if has_delay {
                samples + MP3_DECODER_DELAY - summary.padding
            } else {
                samples
            }
        });
        let length = end.map(|end| end - skip).or_else(|| {
            let bytes = input.len()?.checked_sub(start)?;
            Some(scale(
                bytes.try_into().unwrap_or(i64::MAX),
                average.1,
                average.0,
            ))
        });

        let setup = match first.codec {
            Codec::Aac => {
                codec::write_aac_config(first.object, first.rate_index, first.channels as u8)
            }
            _ => Vec::new(),
        };
        Ok(Some(Self {
            input,
            tracks: [Track {
                id: 1,
                codec: first.codec,
                setup,
                width: 0,
                height: 0,
                look: Look::default(),
                sample_rate: first.sample_rate,
                channels: if first.channels == 7 {
                    8
                } else {
                    first.channels
                },
            }],
            duration: length
                .filter(|&length| length > 0)
                .map(|length| to_micros(length, first.sample_rate)),
            first,
            summary,
            start,
            average,
            skip,
            end,
            position: start,
            samples: 0,
            exact: true,
            passed: vec![(0, start)],
        }))
    }

    fn pts(&self) -> Micros {
        to_micros(self.samples - self.skip, self.first.sample_rate)
    }

    /// Stands at the next frame and returns its header, or `None` at the end of the file.
    fn next_header(&mut self) -> io::Result<Option<FrameHeader>> {
        loop {
            self.input.keep_from(self.position);
            let bytes = self.input.peek(self.position, 10)?;
            if let Some(header) = FrameHeader::parse(bytes)
                && header.fits(&self.first)
            {
                return Ok(Some(header));
            }
            if bytes.len() < HEADER || bytes.starts_with(b"TAG") || bytes.starts_with(b"APETAGE") {
                return Ok(None);
            }
            if let Some(length) = id3_length(bytes) {
                self.position += length;
                continue;
            }
            // Streams that were cut together have rubbish in between.
            self.position += 1;
            let first = self.first;
            if find_frame(
                &mut self.input,
                &mut self.position,
                u64::MAX,
                Some(&first),
                1,
            )?
            .is_none()
            {
                return Ok(None);
            }
        }
    }

    fn pass(&mut self, header: &FrameHeader) {
        self.position += header.size as u64;
        self.samples += i64::from(header.samples);
        let distance = i64::from(self.first.sample_rate);
        if self.exact
            && self
                .passed
                .last()
                .is_none_or(|&(samples, _)| self.samples >= samples + distance)
        {
            self.passed.push((self.samples, self.position));
        }
    }

    /// Goes to about where this sample is, without reading what is before.
    fn jump(&mut self, sample: i64) -> io::Result<()> {
        let frame = i64::from(self.first.samples);
        // The next whole frame is found from there, and that should not be behind the wanted one.
        let sample = (sample - 2 * frame).max(0);
        let all = self
            .summary
            .bytes
            .map(u64::from)
            .or_else(|| self.input.len()?.checked_sub(self.start));
        let total = self.end.unwrap_or(0);
        let offset = match (self.summary.places, all) {
            (Some(places), Some(all)) if !self.summary.constant_rate && sample < total => {
                let hundredth = (sample * 100 / total) as usize;
                let place = |index: usize| places.get(index).map_or(256, |&place| i64::from(place));
                let (low, high) = (place(hundredth), place(hundredth + 1));
                let rest = sample * 100 % total;
                let place = low * total + (high - low).max(0) * rest;
                scale(place, all, 256 * total as u64)
            }
            _ => scale(sample, self.average.0, self.average.1),
        };
        self.position = self.start + offset.max(0) as u64;
        if let Some(length) = self.input.len() {
            // The estimate can be behind the end. The last frames are then the best that there is.
            let last = length.saturating_sub(2 * self.first.size as u64);
            self.position = self.position.min(last).max(self.start);
        }
        self.input.keep_if_near(self.position);
        let first = self.first;
        let limit = self.position + MAX_WALK;
        find_frame(&mut self.input, &mut self.position, limit, Some(&first), 2)?;
        self.exact = self.summary.constant_rate;
        self.samples = if self.exact {
            let bytes = (self.position - self.start) as i64;
            scale(bytes, self.average.1, self.average.0 * frame as u64) * frame
        } else {
            sample / frame * frame
        };
        Ok(())
    }
}

impl Demuxer for Frames {
    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn duration(&self) -> Option<Micros> {
        self.duration
    }

    fn next_packet(&mut self) -> io::Result<Option<Packet>> {
        let Some(header) = self.next_header()? else {
            return Ok(None);
        };
        let data = self.input.peek(self.position, header.size)?;
        if data.len() < header.size {
            return Ok(None);
        }
        let data = data[header.header..].to_vec();
        let pts = self.pts();
        let mut samples = i64::from(header.samples);
        if let Some(end) = self.end.filter(|_| self.exact) {
            // After the stated end nothing should be heard. When much more follows, the statement is wrong.
            let left = end - self.samples;
            if left > -2 * samples {
                samples = samples.min(left).max(0);
            }
        }
        self.pass(&header);
        Ok(Some(Packet {
            track: 1,
            pts,
            dts: pts,
            duration: to_micros(samples, header.sample_rate),
            keyframe: true,
            data,
            new_track: None,
        }))
    }

    fn seek(&mut self, time: Micros) -> io::Result<Micros> {
        let time = time.clamp(0, i64::MAX / 4) - PREROLL;
        let rate = i64::from(self.first.sample_rate);
        let sample = (scale(time, rate as u64, 1_000_000) + self.skip).max(0);
        let index = self.passed.partition_point(|&(start, _)| start <= sample);
        let (samples, position) = self.passed[index.max(1) - 1];
        let distance = scale(sample - samples, self.average.0, self.average.1);
        (self.samples, self.position, self.exact) = (samples, position, true);
        if index == self.passed.len() && distance as u64 > MAX_WALK {
            self.jump(sample)?;
        }
        // Behind the end, the last frame is the closest that there is.
        let mut last = (self.samples, self.position);
        while let Some(header) = self.next_header()? {
            last = (self.samples, self.position);
            if self.samples + i64::from(header.samples) > sample {
                break;
            }
            self.pass(&header);
        }
        (self.samples, self.position) = last;
        Ok(self.pts().max(0))
    }
}
