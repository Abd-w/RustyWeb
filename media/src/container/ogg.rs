//! Ogg files with Vorbis, Opus or FLAC. Other streams in them, such as Theora video, are left out.
//!
//! Several files can follow each other in one, which internet radio does for every song. Each such link has its own
//! headers, and its times start at 0 again.

use std::collections::VecDeque;
use std::io;
use std::sync::Arc;

use super::bytes::Bytes;
use super::codec::{self, FlacInfo, VorbisTiming};
use super::input::Input;
use super::{
    Demuxer, MAX_PACKET, PREROLL, ParseError, Parsed, Rising, bisect, flac, scale, to_micros,
};
use crate::{Codec, Look, Micros, Packet, Track};

const PAGE_HEADER: usize = 27;
const MAX_PAGE: usize = PAGE_HEADER + 255 + 255 * 255;

/// How much is read from the end to find the last page.
const TAIL: u64 = 2 * MAX_PAGE as u64;

/// A seek reads forward from this close to the wanted place.
const SEARCH_END: u64 = 128 << 10;

/// Headers can hold pictures. More than this is not read to find the first sound.
const MAX_HEADERS: u64 = 64 << 20;

#[derive(Clone)]
struct Page {
    /// The length of the header with the table of segments.
    header: usize,
    size: usize,
    continued: bool,
    first: bool,
    last: bool,
    /// How many samples of the stream end on this page or before. `None` when no packet ends here.
    granule: Option<i64>,
    serial: u32,
}

impl Page {
    /// Parses the header of the page at the front. `None` means that this is no page, or not enough of one.
    fn parse(bytes: &[u8]) -> Option<Self> {
        let mut rest = Bytes(bytes);
        if rest.take(5).ok()? != b"OggS\0" {
            return None;
        }
        let flags = rest.u8().ok()?;
        let granule = i64::from_le_bytes(rest.array().ok()?);
        let serial = u32::from_le_bytes(rest.array().ok()?);
        rest.take(8).ok()?;
        let count = rest.u8().ok()?;
        let segments = rest.take(count.into()).ok()?;
        let header = PAGE_HEADER + segments.len();
        Some(Self {
            header,
            size: header
                + segments
                    .iter()
                    .map(|&size| usize::from(size))
                    .sum::<usize>(),
            continued: flags & 1 != 0,
            first: flags & 2 != 0,
            last: flags & 4 != 0,
            granule: (0..i64::MAX / 4).contains(&granule).then_some(granule),
            serial,
        })
    }
}

const CRC32: [u32; 256] = {
    let mut table = [0; 256];
    let mut index = 0;
    while index < 256 {
        let mut crc = (index as u32) << 24;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc >> 31 == 1 {
                crc << 1 ^ 0x04c1_1db7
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

/// Whether the page is what its writer made, and not other data that looks like one.
fn checksum_fits(page: &[u8]) -> bool {
    let Some(stated) = page.get(22..26) else {
        return false;
    };
    let crc = page.iter().enumerate().fold(0u32, |crc, (index, &byte)| {
        let byte = if (22..26).contains(&index) { 0 } else { byte };
        crc << 8 ^ CRC32[usize::from((crc >> 24) as u8 ^ byte)]
    });
    crc.to_le_bytes() == stated
}

#[derive(Clone)]
enum Timing {
    Vorbis(VorbisTiming),
    Opus,
    Flac(FlacInfo),
}

#[derive(Clone)]
struct Stream {
    serial: u32,
    codec: Codec,
    /// The header packets so far, until `track` can be made from them.
    headers: Vec<Vec<u8>>,
    track: Option<(Arc<Track>, Timing)>,
    /// Header packets that are not needed, but come before the sound.
    more_headers: u32,
    /// The start of a packet that goes on with the next page.
    partial: Vec<u8>,
    /// Samples at the start that are only for the decoder.
    pre_skip: i64,
    /// The first sample in the file. It is not 0 when the file was cut out of a longer stream.
    base: i64,
    at_start: bool,
    /// How many samples came before the next packet. `None` after a seek.
    sample: Option<i64>,
}

impl Stream {
    /// Looks at the first packet of a stream. `None` when it is of a kind that is not supported.
    fn new(serial: u32, packet: &[u8]) -> Option<Self> {
        let codec = if packet.starts_with(b"\x01vorbis") {
            Codec::Vorbis
        } else if packet.starts_with(b"OpusHead") {
            Codec::Opus
        } else if packet.starts_with(b"\x7fFLAC") {
            Codec::Flac
        } else {
            return None;
        };
        Some(Self {
            serial,
            codec,
            headers: Vec::new(),
            track: None,
            more_headers: 0,
            partial: Vec::new(),
            pre_skip: 0,
            base: 0,
            at_start: true,
            sample: None,
        })
    }

    /// Takes a packet before the first sound. Returns false when this is sound already.
    fn take_header(&mut self, id: u32, packet: &[u8]) -> Parsed<bool> {
        if self.track.is_some() {
            if self.codec == Codec::Flac {
                // The number of header packets may be missing, but sound always starts with a synchronisation code.
                return Ok(packet.first() != Some(&0xff));
            }
            let more = self.more_headers > 0;
            self.more_headers = self.more_headers.saturating_sub(1);
            return Ok(more);
        }
        self.headers.push(packet.to_vec());
        let mut track = Track {
            id,
            codec: self.codec,
            setup: Vec::new(),
            width: 0,
            height: 0,
            look: Look::default(),
            sample_rate: 0,
            channels: 0,
        };
        let timing = match self.codec {
            Codec::Vorbis => {
                let [identification, _, setup] = &self.headers[..] else {
                    return Ok(true);
                };
                let timing = VorbisTiming::new(identification, setup)?;
                track.setup = codec::lace_vorbis(&self.headers);
                track.sample_rate = timing.sample_rate;
                track.channels = timing.channels;
                Timing::Vorbis(timing)
            }
            Codec::Opus => {
                let (pre_skip, channels) = codec::opus_head(packet)?;
                self.pre_skip = pre_skip.into();
                self.more_headers = 1;
                track.setup = packet.to_vec();
                track.sample_rate = 48_000;
                track.channels = channels;
                Timing::Opus
            }
            _ => {
                // A name, a version, the number of headers, and then the start of a FLAC file.
                let mut bytes = Bytes(packet);
                bytes.take(9)?;
                if bytes.take(4)? != b"fLaC" {
                    return Err(ParseError::invalid("broken FLAC in Ogg"));
                }
                let stream_info = codec::flac_stream_info(bytes.0)?;
                let info = FlacInfo::parse(stream_info)?;
                track.setup = stream_info.to_vec();
                track.sample_rate = info.sample_rate;
                track.channels = info.channels;
                Timing::Flac(info)
            }
        };
        self.headers.clear();
        self.track = Some((Arc::new(track), timing));
        Ok(true)
    }

    fn restart(&mut self, at_start: bool) {
        self.partial.clear();
        self.at_start = at_start;
        self.sample = None;
        if let Some((_, Timing::Vorbis(timing))) = &mut self.track {
            timing.reset();
        }
    }

    fn micros(&self, sample: i64) -> Micros {
        let rate = self
            .track
            .as_ref()
            .map_or(1, |(track, _)| track.sample_rate);
        to_micros(sample - self.base - self.pre_skip, rate)
    }

    /// Splits a page into the packets that end on it.
    fn packets(&mut self, page: &Page, bytes: &[u8]) -> Vec<Vec<u8>> {
        // After a seek, the page may start with the end of a packet whose start was not read.
        let mut skip = page.continued && self.partial.is_empty();
        if !page.continued {
            self.partial.clear();
        }
        let (segments, mut data) = bytes[PAGE_HEADER..].split_at(page.header - PAGE_HEADER);
        let mut packets = Vec::new();
        for &size in segments {
            let (segment, rest) = data.split_at(usize::from(size).min(data.len()));
            data = rest;
            if !skip && self.partial.len() < MAX_PACKET as usize {
                self.partial.extend(segment);
            }
            if size < 255 {
                let packet = std::mem::take(&mut self.partial);
                if !skip {
                    packets.push(packet);
                }
                skip = false;
            }
        }
        packets
    }

    /// Finds when the packets of a page start and how long they are, in samples.
    fn time(&mut self, page: &Page, packets: &[Vec<u8>]) -> Vec<(i64, i64)> {
        let Some((_, timing)) = &mut self.track else {
            return Vec::new();
        };
        let lengths: Vec<i64> = packets
            .iter()
            .map(|packet| match timing {
                Timing::Vorbis(timing) => timing.samples(packet).into(),
                Timing::Opus => codec::opus_duration(packet).into(),
                Timing::Flac(info) => flac::frame_samples(packet, info).into(),
            })
            .collect();
        let total: i64 = lengths.iter().sum();
        let start = match (page.granule, self.sample) {
            // The last page may count less than it holds, because the sound ends within a packet.
            (Some(granule), Some(sample)) if page.last && granule <= sample + total => sample,
            (Some(granule), None) if self.at_start && (page.last || granule < total) => {
                // Less than what the first page holds means that the start should not be heard.
                if page.last { 0 } else { granule - total }
            }
            (Some(granule), _) => granule - total,
            (None, sample) => sample.unwrap_or(0),
        };
        if self.at_start && !packets.is_empty() {
            self.base = start.max(0);
            self.at_start = false;
        }
        let end = page.granule.filter(|_| page.last);
        let mut sample = start;
        let times = lengths
            .iter()
            .map(|&length| {
                let heard = end.map_or(length, |end| length.min(end - sample).max(0));
                let time = (sample, heard);
                sample += length;
                time
            })
            .collect();
        self.sample = Some(sample);
        times
    }
}

pub(super) struct Ogg {
    input: Input,
    tracks: Vec<Track>,
    /// What the decoder of each track was last set up with.
    current: Vec<Arc<Track>>,
    rising: Vec<Rising>,
    streams: Vec<Stream>,
    /// Whether the pages that start streams are being read. They all come before other pages.
    starting: bool,
    /// When the current link starts.
    offset: Micros,
    /// When the last packet ends.
    end: Micros,
    position: u64,
    ready: VecDeque<Packet>,
    duration: Option<Micros>,

    /// The streams of the first link, for seeks.
    first_link: Vec<Stream>,
    data_start: u64,
    /// The number of samples in the first link, if it is the only one.
    last_granule: Option<i64>,
}

impl Ogg {
    pub fn open(input: Input) -> io::Result<Self> {
        let mut this = Self {
            input,
            tracks: Vec::new(),
            current: Vec::new(),
            rising: Vec::new(),
            streams: Vec::new(),
            starting: false,
            offset: 0,
            end: 0,
            position: 0,
            ready: VecDeque::new(),
            duration: None,
            first_link: Vec::new(),
            data_start: 0,
            last_granule: None,
        };
        // The first page with sound also tells at which sample the file starts.
        while this.ready.is_empty() {
            this.data_start = this.position;
            if this.position > MAX_HEADERS || !this.read_page()? {
                break;
            }
            if this.streams.is_empty() && !this.starting {
                break;
            }
        }
        this.streams.retain(|stream| stream.track.is_some());
        if this.streams.is_empty() {
            return Err(ParseError::unsupported("Ogg without a supported sound format").into());
        }
        this.first_link = this.streams.clone();
        this.current = this
            .streams
            .iter()
            .filter_map(|stream| Some(stream.track.as_ref()?.0.clone()))
            .collect();
        this.tracks = this
            .current
            .iter()
            .map(|track| Track::clone(track))
            .collect();
        this.rising = vec![Rising::default(); this.tracks.len()];
        for packet in &this.ready {
            this.rising[packet.track as usize - 1].next(packet.dts);
        }
        match this.find_end() {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => return Err(error),
            Err(error) => log::debug!("The end of an Ogg file is broken: {error}"),
            Ok(()) => (),
        }
        Ok(this)
    }

    fn find_end(&mut self) -> io::Result<()> {
        let Some(length) = self.input.len() else {
            return Ok(());
        };
        self.input.keep_if_near(self.position);
        let mut position = length.saturating_sub(TAIL).max(self.data_start);
        let serial = self.first_link[0].serial;
        let mut last = None;
        let mut only_link = true;
        while let Some((start, page)) = self.find_page(position, length)? {
            position = start + page.size as u64;
            only_link &= !page.first;
            if page.serial == serial && page.granule.is_some() {
                last = page.granule;
            } else if self
                .first_link
                .iter()
                .all(|stream| stream.serial != page.serial)
                && page.granule.is_some_and(|granule| granule > 0)
                && page.first
            {
                only_link = false;
            }
        }
        if only_link && let Some(last) = last {
            self.last_granule = Some(last);
            self.duration = Some(self.first_link[0].micros(last)).filter(|&end| end > 0);
        }
        Ok(())
    }

    /// Looks for a whole and correct page that starts in this range.
    fn find_page(&mut self, from: u64, to: u64) -> io::Result<Option<(u64, Page)>> {
        const STEP: usize = 16 << 10;
        let mut position = from;
        while position < to {
            let bytes = self.input.peek(position, STEP)?;
            let count = bytes.len();
            let candidate = bytes.windows(4).position(|name| name == b"OggS");
            let Some(offset) = candidate else {
                if count < STEP {
                    break;
                }
                position += (STEP - 3) as u64;
                continue;
            };
            position += offset as u64;
            if position >= to {
                break;
            }
            let header = self.input.peek(position, PAGE_HEADER + 255)?;
            if let Some(page) = Page::parse(header) {
                let bytes = self.input.peek(position, page.size)?;
                if bytes.len() == page.size && checksum_fits(bytes) {
                    return Ok(Some((position, page)));
                }
            }
            position += 1;
        }
        Ok(None)
    }

    /// Reads one page and puts its packets into `ready`. Returns false at the end of the file. An error changes
    /// nothing.
    fn read_page(&mut self) -> io::Result<bool> {
        self.input.keep_from(self.position);
        let header = self.input.peek(self.position, PAGE_HEADER + 255)?;
        let Some(page) = Page::parse(header) else {
            if header.is_empty() {
                return Ok(false);
            }
            // Something is missing or broken.
            let found = self.find_page(self.position + 1, u64::MAX)?;
            return Ok(match found {
                Some((position, _)) => {
                    self.position = position;
                    true
                }
                None => false,
            });
        };
        let bytes = match self.input.get(self.position, page.size) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(false),
            Err(error) => return Err(error),
        };
        self.position += page.size as u64;

        if page.first {
            if !self.starting {
                self.starting = true;
                self.streams.clear();
                self.offset = self.end;
            }
            if self.streams.len() < 64
                && let Some(stream) = Stream::new(page.serial, &bytes[page.header..])
            {
                self.streams.push(stream);
            }
        } else {
            self.starting = false;
        }
        let index = self
            .streams
            .iter()
            .position(|stream| stream.serial == page.serial);
        let Some(index) = index else {
            return Ok(true);
        };
        let stream = &mut self.streams[index];
        let mut packets = stream.packets(&page, bytes);
        if stream.at_start {
            let mut headers = 0;
            for packet in &packets {
                match stream.take_header(index as u32 + 1, packet) {
                    Ok(true) => headers += 1,
                    Ok(false) => break,
                    Err(error) => {
                        log::warn!("Skipping an Ogg stream: {error}");
                        self.streams.remove(index);
                        return Ok(true);
                    }
                }
            }
            packets.drain(..headers);
        }
        // Empty packets are allowed and mean nothing.
        packets.retain(|packet| !packet.is_empty());
        let times = stream.time(&page, &packets);
        let Some((track, _)) = &stream.track else {
            return Ok(true);
        };
        for (data, (start, length)) in packets.into_iter().zip(times) {
            let pts = self.offset + stream.micros(start);
            let end = self.offset + stream.micros(start + length);
            self.end = self.end.max(end);
            let mut new_track = None;
            // Links after the first may have fewer or more streams. Only those that the first had are played.
            if let Some(current) = self.current.get_mut(index) {
                if *current != *track {
                    *current = track.clone();
                    new_track = Some(track.clone());
                }
            } else if !self.tracks.is_empty() {
                continue;
            }
            let rising = match self.rising.get_mut(index) {
                Some(rising) => rising,
                None => &mut Rising::default(),
            };
            self.ready.push_back(Packet {
                track: track.id,
                pts,
                dts: rising.next(pts),
                duration: end - pts,
                keyframe: true,
                data,
                new_track,
            });
        }
        Ok(true)
    }

    fn start_at(&mut self, position: u64) {
        self.position = position;
        self.streams.clone_from(&self.first_link);
        for stream in &mut self.streams {
            stream.restart(position == self.data_start);
        }
        self.starting = false;
        self.offset = 0;
        self.end = 0;
        self.ready.clear();
        self.rising.fill(Rising::default());
    }

    /// Finds a page of the first link behind which reading can start to reach this sample.
    fn search(&mut self, sample: i64) -> io::Result<u64> {
        let stream = &self.first_link[0];
        let serial = stream.serial;
        let rate = self.tracks[0].sample_rate;
        let low = (self.data_start, stream.base);
        let high = (
            self.input.len().unwrap_or(0),
            self.last_granule.unwrap_or(0),
        );
        // The last page may count less samples than it holds, so times are only right when an earlier one is read too.
        let sample = match self.last_granule {
            Some(last) => sample.min(last - 2 * i64::from(rate)),
            None => sample,
        };
        let (position, _) = bisect(low, high, sample, SEARCH_END, |from, to| {
            self.input.keep_if_near(from);
            let mut position = from;
            while let Some((start, page)) = self.find_page(position, to)? {
                // Reading starts behind the page, with the packets after those that it counts.
                position = start + page.size as u64;
                if let Some(granule) = page.granule
                    && page.serial == serial
                {
                    return Ok(Some((position, granule)));
                }
            }
            Ok(None)
        })?;
        Ok(position)
    }
}

impl Demuxer for Ogg {
    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn duration(&self) -> Option<Micros> {
        self.duration
    }

    fn next_packet(&mut self) -> io::Result<Option<Packet>> {
        loop {
            if let Some(packet) = self.ready.pop_front() {
                return Ok(Some(packet));
            }
            if !self.read_page()? {
                return Ok(None);
            }
        }
    }

    fn seek(&mut self, time: Micros) -> io::Result<Micros> {
        let goal = time.clamp(0, i64::MAX / 4) - PREROLL;
        let stream = &self.first_link[0];
        let rate = u64::from(self.tracks[0].sample_rate);
        let sample = scale(goal, rate, 1_000_000) + stream.pre_skip + stream.base;
        let start = self.search(sample)?;
        self.start_at(start);
        // When there is nothing at or behind the wanted time, the last packet is the closest.
        let mut waiting: VecDeque<Packet> = VecDeque::new();
        while let Some(packet) = self.next_packet()? {
            let reached = packet.track == 1 && packet.pts + packet.duration > goal;
            if packet.track == 1 {
                waiting.clear();
            }
            waiting.push_back(packet);
            if reached {
                break;
            }
        }
        let found = waiting.front().map_or(0, |packet| packet.pts.max(0));
        waiting.append(&mut self.ready);
        self.ready = waiting;
        Ok(found)
    }
}
