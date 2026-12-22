//! FLAC files.
//!
//! Frames do not tell how long they are. A frame ends where another valid header follows, if that has the next number or
//! the checksum at the end of the frame fits.

use std::io;

use super::bytes::Bytes;
use super::codec::{self, FlacInfo};
use super::input::Input;
use super::{Demuxer, MAX_PACKET, PREROLL, ParseError, bisect, scale, to_micros};
use crate::{Codec, Look, Micros, Packet, Track};

const MAX_SEEK_TABLE: u64 = 16 << 20;

/// A seek reads forward from this close to the wanted place.
const SEARCH_END: u64 = 256 << 10;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct FrameHeader {
    /// The number of the first sample.
    pub start: u64,
    pub samples: u32,
    /// The length of the header.
    length: usize,
    channels: u8,
}

/// The longest header, with its checksum.
const HEADER: usize = 16;

impl FrameHeader {
    pub fn parse(bytes: &[u8], info: &FlacInfo) -> Option<Self> {
        if *bytes.first()? != 0xff || bytes.get(1)? & 0xfe != 0xf8 {
            return None;
        }
        let variable = bytes[1] & 1 == 1;
        let codes = *bytes.get(2)?;
        let channels = bytes.get(3)? >> 4;
        if channels > 10 || bytes[3] & 1 != 0 {
            return None;
        }
        let mut rest = Bytes(&bytes[4..]);
        let number = coded_number(&mut rest)?;
        let samples = match codes >> 4 {
            0 => return None,
            1 => 192,
            code @ 2..=5 => 576 << (code - 2),
            6 => u32::from(rest.u8().ok()?) + 1,
            7 => u32::from(rest.u16().ok()?) + 1,
            code => 256 << (code - 8),
        };
        match codes & 15 {
            12 => drop(rest.u8().ok()?),
            13 | 14 => drop(rest.u16().ok()?),
            15 => return None,
            _ => (),
        }
        let length = bytes.len() - rest.0.len();
        if crc8(&bytes[..length]) != rest.u8().ok()? {
            return None;
        }
        // Frames of fixed size are counted, and only the last one may be shorter.
        let start = if variable {
            number
        } else {
            number * u64::from(info.min_block.max(1))
        };
        Some(Self {
            start,
            samples,
            length: length + 1,
            channels,
        })
    }
}

/// How many samples a FLAC frame holds, or 0 if it is broken.
pub(super) fn frame_samples(frame: &[u8], info: &FlacInfo) -> u32 {
    FrameHeader::parse(frame, info).map_or(0, |header| header.samples)
}

/// Reads a number that is stored like a character in UTF-8, but with up to 36 bits.
fn coded_number(bytes: &mut Bytes) -> Option<u64> {
    let first = bytes.u8().ok()?;
    let more = match first.leading_ones() {
        0 => return Some(first.into()),
        ones @ 2..=7 => ones - 1,
        _ => return None,
    };
    let mut number = u64::from(first & (0x7f >> (more + 1)));
    for _ in 0..more {
        let byte = bytes.u8().ok()?;
        if byte & 0xc0 != 0x80 {
            return None;
        }
        number = number << 6 | u64::from(byte & 0x3f);
    }
    Some(number)
}

fn crc8(bytes: &[u8]) -> u8 {
    bytes.iter().fold(0, |crc, &byte| {
        (0..8).fold(crc ^ byte, |crc, _| {
            if crc & 0x80 != 0 {
                crc << 1 ^ 7
            } else {
                crc << 1
            }
        })
    })
}

const CRC16: [u16; 256] = {
    let mut table = [0; 256];
    let mut index = 0;
    while index < 256 {
        let mut crc = (index as u16) << 8;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 0x8000 != 0 {
                crc << 1 ^ 0x8005
            } else {
                crc << 1
            };
            bit += 1;
        }
        table[index] = crc;
        index += 1;
    }
    table
};

/// The checksum over a frame together with its own checksum at the end is 0.
fn crc16(crc: u16, bytes: &[u8]) -> u16 {
    bytes.iter().fold(crc, |crc, &byte| {
        crc << 8 ^ CRC16[usize::from((crc >> 8) as u8 ^ byte)]
    })
}

pub(super) struct Flac {
    input: Input,
    tracks: [Track; 1],
    info: FlacInfo,
    /// Pairs of a sample and a position, from the table in the file and from what was read.
    places: Vec<(u64, u64)>,
    position: u64,
}

impl Flac {
    /// `start` is where the file starts after tags.
    pub fn open(mut input: Input, start: u64) -> io::Result<Self> {
        let mut position = start + 4;
        let mut stream_info = None;
        let mut table = Vec::new();
        loop {
            let header = Bytes(input.get(position, 4)?).u32()?;
            let size = u64::from(header & 0xff_ffff);
            let body = position + 4;
            match header >> 24 & 0x7f {
                0 => {
                    let block = input.get(position, 38)?;
                    stream_info = Some(codec::flac_stream_info(block)?.to_vec());
                }
                3 if size <= MAX_SEEK_TABLE => {
                    let mut entries = Bytes(input.get(body, size as usize)?);
                    while let (Ok(sample), Ok(offset), Ok(_)) =
                        (entries.u64(), entries.u64(), entries.u16())
                    {
                        // This value marks an unused entry.
                        if sample != u64::MAX {
                            table.push((sample, offset));
                        }
                    }
                }
                _ => (),
            }
            position = body + size;
            if header >> 31 == 1 {
                break;
            }
        }
        let setup = stream_info.ok_or_else(|| ParseError::invalid("FLAC without STREAMINFO"))?;
        let info = FlacInfo::parse(&setup)?;
        let mut places = vec![(0, position)];
        for (sample, offset) in table {
            // Entries out of order would mislead every seek.
            if let Some(place) = position.checked_add(offset)
                && places
                    .last()
                    .is_some_and(|&(last, before)| sample > last && place > before)
            {
                places.push((sample, place));
            }
        }
        Ok(Self {
            input,
            tracks: [Track {
                id: 1,
                codec: Codec::Flac,
                setup,
                width: 0,
                height: 0,
                look: Look::default(),
                sample_rate: info.sample_rate,
                channels: info.channels,
            }],
            info,
            places,
            position,
        })
    }

    fn micros(&self, sample: u64) -> Micros {
        to_micros(sample.try_into().unwrap_or(i64::MAX), self.info.sample_rate)
    }

    /// The most bytes that a frame can take, when it is not compressed at all.
    fn largest_frame(&self) -> usize {
        let block = self.info.max_block as usize;
        block * self.info.channels as usize * (self.info.bits as usize + 1) / 8 + 1024
    }

    /// Moves `position` forward to the next frame and returns its header, or `None` at the end.
    fn next_header(&mut self) -> io::Result<Option<FrameHeader>> {
        loop {
            const STEP: usize = 4096;
            self.input.keep_from(self.position);
            let bytes = self.input.peek(self.position, STEP + HEADER)?;
            let count = bytes.len();
            let found = (0..count.min(STEP)).find_map(|offset| {
                let header = FrameHeader::parse(&bytes[offset..], &self.info)?;
                Some((offset, header))
            });
            if let Some((offset, header)) = found {
                self.position += offset as u64;
                return Ok(Some(header));
            }
            if count < STEP + HEADER {
                return Ok(None);
            }
            self.position += STEP as u64;
        }
    }

    /// The length of the frame at `position`.
    fn frame_size(&mut self, header: &FrameHeader) -> io::Result<usize> {
        const STEP: usize = 16 << 10;
        let largest = self.largest_frame().min(MAX_PACKET as usize);
        let next = header.start + u64::from(header.samples);
        let mut checked = 0;
        let mut crc = 0;
        // A frame has its header, a byte for each channel and a checksum at least.
        let mut offset = (self.info.min_frame as usize).max(header.length + 3);
        loop {
            let wanted = (offset + STEP).min(largest + HEADER);
            let bytes = self.input.peek(self.position, wanted + HEADER)?;
            let at_end = bytes.len() < wanted + HEADER;
            let last = if at_end { bytes.len() } else { wanted };
            while offset < last {
                if bytes[offset] == 0xff
                    && let Some(following) = FrameHeader::parse(&bytes[offset..], &self.info)
                {
                    crc = crc16(crc, &bytes[checked..offset]);
                    checked = offset;
                    // Either is proof enough. The number helps when this frame is damaged.
                    if crc == 0 || following.start == next && following.channels == header.channels
                    {
                        return Ok(offset);
                    }
                }
                offset += 1;
            }
            if at_end {
                // Behind the last frame there may be a tag of 128 bytes.
                let end = match bytes.len().checked_sub(128) {
                    Some(tag) if bytes[tag..].starts_with(b"TAG") => tag,
                    _ => bytes.len(),
                };
                return Ok(end);
            }
            if wanted >= largest + HEADER {
                return Ok(largest);
            }
        }
    }

    /// Returns the frame at or behind `position` as a pair of its first sample and its position.
    fn frame_near(&mut self, position: u64) -> io::Result<Option<(u64, u64)>> {
        self.position = position;
        self.input.keep_if_near(position);
        while let Some(header) = self.next_header()? {
            // A wrong header has a chance of 1 in 256 to have a fitting checksum, so the end must fit too.
            let size = self.frame_size(&header)?;
            let start = self.position;
            let bytes = self.input.peek(start, size + HEADER)?;
            let follows = bytes.len() <= size
                || FrameHeader::parse(&bytes[size..], &self.info).is_some_and(|following| {
                    following.start == header.start + u64::from(header.samples)
                });
            if follows {
                return Ok(Some((header.start, start)));
            }
            self.position = start + 1;
        }
        Ok(None)
    }

    fn remember(&mut self, sample: u64, position: u64) {
        let index = self.places.partition_point(|&(other, _)| other <= sample);
        let before = self.places[index.max(1) - 1];
        let distance = u64::from(self.info.sample_rate);
        let after = self.places.get(index);
        if sample >= before.0 + distance
            && position > before.1
            && after.is_none_or(|&(other, place)| other >= sample + distance && place > position)
        {
            self.places.insert(index, (sample, position));
        }
    }
}

impl Demuxer for Flac {
    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn duration(&self) -> Option<Micros> {
        (self.info.samples > 0).then(|| self.micros(self.info.samples))
    }

    fn next_packet(&mut self) -> io::Result<Option<Packet>> {
        let Some(header) = self.next_header()? else {
            return Ok(None);
        };
        let size = self.frame_size(&header)?;
        let data = self.input.peek(self.position, size)?.to_vec();
        self.remember(header.start, self.position);
        self.position += data.len() as u64;
        let pts = self.micros(header.start);
        Ok(Some(Packet {
            track: 1,
            pts,
            dts: pts,
            duration: self.micros(header.start + u64::from(header.samples)) - pts,
            keyframe: true,
            data,
            new_track: None,
        }))
    }

    fn seek(&mut self, time: Micros) -> io::Result<Micros> {
        // FLAC needs no preroll, but this is cheap and keeps all kinds of sound alike.
        let time = time.clamp(0, i64::MAX / 4) - PREROLL;
        let rate = u64::from(self.info.sample_rate);
        let mut sample = scale(time, rate, 1_000_000).max(0) as u64;
        if self.info.samples > 0 {
            sample = sample.min(self.info.samples - 1);
        }
        let index = self.places.partition_point(|&(start, _)| start <= sample);
        let low = self.places[index.max(1) - 1];
        let high = match (self.places.get(index), self.input.len()) {
            (Some(&place), _) => place,
            (None, Some(length)) => (self.info.samples, length),
            // Without a length, all that can be done is to read on.
            (None, None) => low,
        };
        let as_time = |(sample, position): (u64, u64)| (position, sample as i64);
        let (position, start) = bisect(
            as_time(low),
            as_time(high),
            sample as i64,
            SEARCH_END,
            |from, to| {
                let found = self.frame_near(from)?.map(as_time);
                Ok(found.filter(|&(position, _)| position < to))
            },
        )?;
        self.position = position;
        // Behind the end, the last frame is the closest that there is.
        let mut last = (start as u64, position);
        while let Some(header) = self.next_header()? {
            last = (header.start, self.position);
            if header.start + u64::from(header.samples) > sample {
                break;
            }
            let size = self.frame_size(&header)?;
            self.remember(header.start, self.position);
            self.position += size as u64;
        }
        self.position = last.1;
        Ok(self.micros(last.0))
    }
}
