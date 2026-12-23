//! The elements of WebM and Matroska that describe tracks and blocks.

use std::sync::Arc;

use crate::container::bytes::Bytes;
use crate::container::codec::{self, Reorder, VorbisTiming};
use crate::container::{ParseError, Parsed, Rising, flac, frames, scale, to_micros};
use crate::{Codec, Look, Micros, Packet, PcmFormat, Track, Transfer};

pub mod id {
    pub const EBML: u32 = 0x1a45_dfa3;
    pub const SEGMENT: u32 = 0x1853_8067;
    pub const SEEK_HEAD: u32 = 0x114d_9b74;
    pub const INFO: u32 = 0x1549_a966;
    pub const TRACKS: u32 = 0x1654_ae6b;
    pub const CLUSTER: u32 = 0x1f43_b675;
    pub const CUES: u32 = 0x1c53_bb6b;
    pub const TAGS: u32 = 0x1254_c367;
    pub const CHAPTERS: u32 = 0x1043_a770;
    pub const ATTACHMENTS: u32 = 0x1941_a469;
    pub const TIMESTAMP: u32 = 0xe7;
    pub const SIMPLE_BLOCK: u32 = 0xa3;
    pub const BLOCK_GROUP: u32 = 0xa0;
    pub const BLOCK: u32 = 0xa1;
    pub const VOID: u32 = 0xec;
    pub const CRC: u32 = 0xbf;
}

/// Whether this element stands beside clusters, so that it ends a cluster of unknown size.
pub fn is_top_level(id: u32) -> bool {
    matches!(
        id,
        id::SEEK_HEAD
            | id::INFO
            | id::TRACKS
            | id::CLUSTER
            | id::CUES
            | id::TAGS
            | id::CHAPTERS
            | id::ATTACHMENTS
            | id::SEGMENT
            | id::EBML
    )
}

pub struct ElementHeader {
    pub id: u32,
    /// The length of this header.
    pub header: u64,
    /// The length of the body, or `None` when it is unknown.
    pub size: Option<u64>,
}

impl ElementHeader {
    /// The longest header.
    pub const MAX: usize = 12;

    /// Parses the header at the front of `bytes`. `None` means that more bytes are needed, at most `MAX`.
    pub fn parse(bytes: &[u8]) -> Parsed<Option<Self>> {
        let Some(&first) = bytes.first() else {
            return Ok(None);
        };
        let id_length = first.leading_zeros() as usize + 1;
        if id_length > 4 {
            return Err(ParseError::invalid("broken WebM element"));
        }
        let Some(id) = bytes.get(..id_length) else {
            return Ok(None);
        };
        let id = id.iter().fold(0, |id, &byte| id << 8 | u32::from(byte));
        let mut rest = Bytes(&bytes[id_length..]);
        let before = rest.0.len();
        if rest.0.first() == Some(&0) {
            return Err(ParseError::invalid("broken size of a WebM element"));
        }
        let Some(size) = variable_size(&mut rest) else {
            return Ok(None);
        };
        Ok(Some(Self {
            id,
            header: (id_length + before - rest.0.len()) as u64,
            size,
        }))
    }
}

/// Reads a number that starts with its own length. The inner `None` stands for "unknown", all bits set.
fn variable_size(bytes: &mut Bytes) -> Option<Option<u64>> {
    let first = *bytes.0.first()?;
    let length = first.leading_zeros() as usize + 1;
    if length > 8 {
        return None;
    }
    let raw = bytes.take(length).ok()?;
    let value = raw
        .iter()
        .fold(0u64, |value, &byte| value << 8 | u64::from(byte));
    let mask = (1u64 << (7 * length)) - 1;
    Some((value & mask != mask).then_some(value & mask))
}

/// Goes over the elements in `bytes`, up to the first broken one. The last one may be cut off.
fn children(mut bytes: &[u8]) -> impl Iterator<Item = (u32, &[u8])> {
    std::iter::from_fn(move || {
        let element = ElementHeader::parse(bytes).ok()??;
        let body = &bytes[element.header as usize..];
        let size = element
            .size
            .and_then(|size| usize::try_from(size).ok())
            .unwrap_or(usize::MAX)
            .min(body.len());
        let (body, rest) = body.split_at(size);
        bytes = rest;
        Some((element.id, body))
    })
}

fn child(bytes: &[u8], id: u32) -> Option<&[u8]> {
    children(bytes).find_map(|(found, body)| (found == id).then_some(body))
}

pub fn unsigned(body: &[u8]) -> u64 {
    body.iter()
        .fold(0, |value, &byte| value << 8 | u64::from(byte))
}

fn signed(body: &[u8]) -> i64 {
    let negative = body.first().is_some_and(|&first| first & 0x80 != 0);
    body.iter()
        .fold(if negative { -1 } else { 0 }, |value, &byte| {
            value << 8 | i64::from(byte)
        })
}

fn float(body: &[u8]) -> f64 {
    if let Ok(bytes) = body.try_into() {
        f32::from_be_bytes(bytes).into()
    } else if let Ok(bytes) = body.try_into() {
        f64::from_be_bytes(bytes)
    } else {
        0.0
    }
}

pub struct Info {
    /// The length of one tick in nanoseconds.
    pub timestamp_scale: u64,
    pub duration: Option<Micros>,
    /// Whether this comes from the file.
    pub found: bool,
}

impl Default for Info {
    fn default() -> Self {
        Self {
            timestamp_scale: 1_000_000,
            duration: None,
            found: false,
        }
    }
}

impl Info {
    pub fn parse(info: &[u8]) -> Self {
        let mut this = Self {
            found: true,
            ..Self::default()
        };
        let mut duration = 0.0;
        for (id, body) in children(info) {
            match id {
                0x2a_d7b1 => this.timestamp_scale = unsigned(body).clamp(1, 1 << 40),
                0x4489 => duration = float(body),
                _ => (),
            }
        }
        let micros = duration * this.timestamp_scale as f64 / 1000.0;
        this.duration = (1.0..1e17).contains(&micros).then_some(micros as Micros);
        this
    }

    pub fn micros(&self, ticks: i64) -> Micros {
        scale(ticks, self.timestamp_scale, 1000)
    }
}

/// Where a `SeekHead` says that the `Cues` are, counted from the start of the segment.
pub fn cues_position(seek_head: &[u8]) -> Option<u64> {
    children(seek_head).find_map(|(id, seek)| {
        let target = child(seek, 0x53ab)?;
        (id == 0x4dbb && unsigned(target) == id::CUES.into())
            .then(|| child(seek, 0x53ac).map(unsigned))?
    })
}

/// A place where reading can start.
#[derive(Clone, Copy, Debug)]
pub struct Cue {
    pub ticks: i64,
    pub track: u64,
    /// Where the cluster is, counted from the start of the segment.
    pub cluster: u64,
}

pub fn parse_cues(cues: &[u8]) -> Vec<Cue> {
    let mut found = Vec::new();
    for (id, point) in children(cues) {
        if id != 0xbb {
            continue;
        }
        let Some(time) = child(point, 0xb3) else {
            continue;
        };
        for (id, positions) in children(point) {
            if let (0xb7, Some(track), Some(cluster)) =
                (id, child(positions, 0xf7), child(positions, 0xf1))
            {
                found.push(Cue {
                    ticks: unsigned(time).try_into().unwrap_or(i64::MAX),
                    track: unsigned(track),
                    cluster: unsigned(cluster),
                });
            }
        }
    }
    found.sort_by_key(|cue| cue.ticks);
    found
}

/// A track with what is needed to turn its blocks into packets.
pub struct Lane {
    pub track: Arc<Track>,
    /// How much sound at the start is only for the decoder, in nanoseconds.
    delay: i64,
    /// The length of one frame in nanoseconds, or 0.
    default_duration: u64,
    /// What was removed from the front of every frame.
    prefix: Vec<u8>,
    vorbis: Option<VorbisTiming>,
    reorder: Option<Reorder>,
    rising: Rising,
}

pub fn parse_tracks(tracks: &[u8]) -> Parsed<Vec<Lane>> {
    let mut lanes: Vec<Lane> = Vec::new();
    let mut problem = None;
    for (id, entry) in children(tracks) {
        // More tracks than this only slow every packet down.
        if id != 0xae || lanes.len() >= 256 {
            continue;
        }
        match parse_track(entry) {
            Ok(Some(lane)) if lanes.iter().all(|other| other.track.id != lane.track.id) => {
                lanes.push(lane);
            }
            Ok(_) => (),
            Err(error) => {
                log::warn!("Skipping a WebM track: {error}");
                problem.get_or_insert(error);
            }
        }
    }
    if lanes.is_empty() {
        return Err(
            problem.unwrap_or_else(|| ParseError::unsupported("WebM without video or sound"))
        );
    }
    Ok(lanes)
}

/// `None` for a track that is neither video nor sound.
fn parse_track(entry: &[u8]) -> Parsed<Option<Lane>> {
    let number = |id| child(entry, id).map(unsigned);
    let video = match number(0x83) {
        Some(1) => true,
        Some(2) => false,
        _ => return Ok(None),
    };
    let track_number = number(0xd7)
        .and_then(|number| u32::try_from(number).ok())
        .filter(|&number| number > 0)
        .ok_or_else(|| ParseError::invalid("a WebM track without a number"))?;
    let codec_id = child(entry, 0x86).unwrap_or_default();
    let codec_id = String::from_utf8_lossy(codec_id);
    let codec_id = codec_id.trim_end_matches('\0');
    let private = child(entry, 0x63a2).unwrap_or_default();
    let prefix = match child(entry, 0x6d80) {
        Some(encodings) => parse_encodings(encodings)?,
        None => Vec::new(),
    };
    let details = child(entry, if video { 0xe0 } else { 0xe1 }).unwrap_or_default();
    let detail = |id| child(details, id).map(unsigned);
    let mut track = Track {
        id: track_number,
        codec: Codec::Vp9,
        setup: Vec::new(),
        width: 0,
        height: 0,
        look: Look::default(),
        sample_rate: 0,
        channels: 0,
    };
    let mut vorbis = None;
    let mut reorder = None;
    if video {
        (track.width, track.height) = display_size(details)?;
        // The transfer function, in the colour element.
        let transfer = child(details, 0x55b0).and_then(|colour| child(colour, 0x55ba));
        track.look.transfer = Transfer::from_code(transfer.map_or(0, unsigned));
    } else {
        let rate = child(details, 0x78b5).or(child(details, 0xb5)).map(float);
        // The cast saturates.
        track.sample_rate = rate.unwrap_or(8000.0) as u32;
        track.channels = detail(0x9f).unwrap_or(1).min(255) as u32;
    }
    match codec_id {
        "V_VP8" => track.codec = Codec::Vp8,
        "V_VP9" => track.codec = Codec::Vp9,
        "V_AV1" => {
            track.codec = Codec::Av1;
            track.setup = private.to_vec();
        }
        "V_MPEG4/ISO/AVC" => {
            if private.len() < 7 {
                return Err(ParseError::invalid("H.264 without avcC"));
            }
            track.codec = Codec::H264;
            track.setup = private.to_vec();
            reorder = codec::h264_reorder_depth(private)
                .filter(|&depth| depth > 0)
                .map(Reorder::new);
        }
        "A_OPUS" => {
            track.codec = Codec::Opus;
            track.channels = codec::opus_head(private)?.1;
            track.sample_rate = 48_000;
            track.setup = private.to_vec();
        }
        "A_VORBIS" => {
            let timing = VorbisTiming::from_laced(private)?;
            track.codec = Codec::Vorbis;
            track.sample_rate = timing.sample_rate;
            track.channels = timing.channels;
            track.setup = private.to_vec();
            vorbis = Some(timing);
        }
        "A_FLAC" => {
            let blocks = private.strip_prefix(b"fLaC").unwrap_or(private);
            let info = codec::flac_stream_info(blocks)?;
            let parsed = codec::FlacInfo::parse(info)?;
            track.codec = Codec::Flac;
            track.sample_rate = parsed.sample_rate;
            track.channels = parsed.channels;
            track.setup = info.to_vec();
        }
        "A_MPEG/L3" => track.codec = Codec::Mp3,
        name if name.starts_with("A_AAC") => {
            track.codec = Codec::Aac;
            track.setup = if private.is_empty() {
                old_aac_config(name, details)?
            } else {
                private.to_vec()
            };
            let (rate, channels) = codec::aac_config(&track.setup)
                .ok_or_else(|| ParseError::invalid("broken AAC config"))?;
            track.sample_rate = rate;
            if channels > 0 {
                track.channels = channels;
            }
        }
        name if name.starts_with("A_PCM/") => {
            let bits = detail(0x6264).unwrap_or(0);
            track.codec = Codec::Pcm(match (name, bits) {
                ("A_PCM/INT/LIT" | "A_PCM/INT/BIG", 8) => PcmFormat::U8,
                ("A_PCM/INT/LIT", 16) => PcmFormat::S16Le,
                ("A_PCM/INT/LIT", 24) => PcmFormat::S24Le,
                ("A_PCM/INT/LIT", 32) => PcmFormat::S32Le,
                ("A_PCM/INT/BIG", 16) => PcmFormat::S16Be,
                ("A_PCM/INT/BIG", 24) => PcmFormat::S24Be,
                ("A_PCM/INT/BIG", 32) => PcmFormat::S32Be,
                ("A_PCM/FLOAT/IEEE", 32) => PcmFormat::F32Le,
                ("A_PCM/FLOAT/IEEE", 64) => PcmFormat::F64Le,
                _ => return Err(ParseError::unsupported("unknown PCM format in WebM")),
            });
        }
        "V_MPEGH/ISO/HEVC" => {
            return Err(ParseError::unsupported("HEVC video is not supported"));
        }
        name => {
            let kind = if video { "video" } else { "sound" };
            return Err(ParseError::unsupported(format!(
                "{kind} format \"{}\" is not supported",
                name.escape_default()
            )));
        }
    }
    if !video && track.sample_rate == 0 {
        return Err(ParseError::invalid("sound without a sample rate"));
    }
    Ok(Some(Lane {
        track: Arc::new(track),
        delay: number(0x56aa).unwrap_or(0).min(1 << 40) as i64,
        default_duration: number(0x23_e383).unwrap_or(0).min(1 << 40),
        prefix,
        vorbis,
        reorder,
        rising: Rising::default(),
    }))
}

/// Early files describe AAC only by a name such as "A_AAC/MPEG4/LC/SBR".
fn old_aac_config(name: &str, details: &[u8]) -> Parsed<Vec<u8>> {
    let object = match name.split('/').nth(2) {
        Some("MAIN") => 1,
        Some("LC") => 2,
        Some("SSR") => 3,
        Some("LTP") => 4,
        _ => return Err(ParseError::invalid("AAC without a config")),
    };
    let rate = child(details, 0xb5).map_or(0, |rate| float(rate) as u32);
    let index = (0..13)
        .find(|&index| codec::aac_rate(index) == Some(rate))
        .ok_or_else(|| ParseError::invalid("AAC with an unknown sample rate"))?;
    let channels = child(details, 0x9f).map_or(1, unsigned).min(7);
    Ok(codec::write_aac_config(object, index as u8, channels as u8))
}

/// Returns what must be put before every frame again.
fn parse_encodings(encodings: &[u8]) -> Parsed<Vec<u8>> {
    let mut prefix = Vec::new();
    for (id, encoding) in children(encodings) {
        if id != 0x6240 {
            continue;
        }
        if child(encoding, 0x5033).map_or(0, unsigned) != 0 {
            return Err(ParseError::unsupported("encrypted WebM"));
        }
        let compression = child(encoding, 0x5034).unwrap_or_default();
        if child(compression, 0x4254).map_or(0, unsigned) != 3 {
            return Err(ParseError::unsupported("compressed WebM blocks"));
        }
        let removed = child(compression, 0x4255).unwrap_or_default();
        prefix.splice(..0, removed.iter().copied());
    }
    Ok(prefix)
}

fn display_size(video: &[u8]) -> Parsed<(u32, u32)> {
    let number = |id| child(video, id).map(|body| unsigned(body).min(1 << 16) as u32);
    let crop = |id| number(id).unwrap_or(0);
    let width = number(0xb0).unwrap_or(0);
    let height = number(0xba).unwrap_or(0);
    let width = width.saturating_sub(crop(0x54cc) + crop(0x54dd));
    let height = height.saturating_sub(crop(0x54aa) + crop(0x54bb));
    if width == 0 || height == 0 {
        return Err(ParseError::invalid("WebM video without a size"));
    }
    let shown = (number(0x54b0).unwrap_or(0), number(0x54ba).unwrap_or(0));
    if shown.0 == 0 || shown.1 == 0 {
        return Ok((width, height));
    }
    Ok(match number(0x54b2).unwrap_or(0) {
        0 => shown,
        // Everything else tells only the shape: centimetres, inches or a ratio.
        1..=3 => {
            let width = scale(height.into(), shown.0.into(), shown.1.into());
            (width.clamp(1, 1 << 16) as u32, height)
        }
        _ => (width, height),
    })
}

/// The start of a block, before its frames.
pub struct BlockHeader {
    pub track: u64,
    /// Relative to the cluster.
    pub ticks: i16,
    pub flags: u8,
}

impl BlockHeader {
    /// The longest header.
    pub const MAX: usize = 11;

    pub fn parse(bytes: &mut Bytes) -> Parsed<Self> {
        let track = variable_size(bytes)
            .flatten()
            .ok_or_else(|| ParseError::invalid("a WebM block without a track"))?;
        Ok(Self {
            track,
            ticks: bytes.u16()? as i16,
            flags: bytes.u8()?,
        })
    }
}

/// A block with everything that its group says.
pub struct Block<'a> {
    pub header: BlockHeader,
    pub keyframe: bool,
    /// In ticks.
    duration: Option<u64>,
    /// How much of the end should not be heard, in nanoseconds.
    padding: i64,
    /// What follows the header: the frames, perhaps laced.
    body: &'a [u8],
}

impl<'a> Block<'a> {
    /// Parses the body of a `SimpleBlock` or a `BlockGroup`.
    pub fn parse(element: u32, body: &'a [u8]) -> Parsed<Self> {
        let mut this;
        if element == id::SIMPLE_BLOCK {
            let mut bytes = Bytes(body);
            let header = BlockHeader::parse(&mut bytes)?;
            this = Self {
                keyframe: header.flags & 0x80 != 0,
                header,
                duration: None,
                padding: 0,
                body: bytes.0,
            };
        } else {
            let block = child(body, id::BLOCK)
                .ok_or_else(|| ParseError::invalid("a WebM block group without a block"))?;
            let mut bytes = Bytes(block);
            this = Self {
                header: BlockHeader::parse(&mut bytes)?,
                keyframe: true,
                duration: None,
                padding: 0,
                body: bytes.0,
            };
            for (id, value) in children(body) {
                match id {
                    0x9b => this.duration = Some(unsigned(value)),
                    0xfb => this.keyframe = false,
                    0x75a2 => this.padding = signed(value).max(0),
                    _ => (),
                }
            }
        }
        Ok(this)
    }

    /// Splits laced blocks.
    fn frames(&self) -> Parsed<Vec<&'a [u8]>> {
        let lacing = self.header.flags >> 1 & 3;
        let mut bytes = Bytes(self.body);
        if lacing == 0 {
            return Ok(vec![bytes.0]);
        }
        let count = usize::from(bytes.u8()?) + 1;
        let mut sizes = Vec::with_capacity(count);
        let broken = || ParseError::invalid("broken lacing in a WebM block");
        match lacing {
            1 => {
                for _ in 1..count {
                    let mut size = 0;
                    loop {
                        let byte = bytes.u8()?;
                        size += usize::from(byte);
                        if byte != 255 {
                            break;
                        }
                    }
                    sizes.push(size);
                }
            }
            2 => {
                if bytes.0.len() % count != 0 {
                    return Err(broken());
                }
                sizes = vec![bytes.0.len() / count; count - 1];
            }
            _ => {
                let mut size = 0i64;
                for index in 1..count {
                    let length = bytes.0.first().map_or(0, |first| first.leading_zeros() + 1);
                    let value = variable_size(&mut bytes).flatten().ok_or_else(broken)? as i64;
                    size = if index == 1 {
                        value
                    } else {
                        // Later sizes are differences, stored around the middle of the range.
                        size + value - ((1 << (7 * length - 1)) - 1)
                    };
                    sizes.push(usize::try_from(size).map_err(|_| broken())?);
                }
            }
        }
        let mut frames = Vec::with_capacity(count);
        for size in sizes {
            frames.push(bytes.take(size)?);
        }
        frames.push(bytes.0);
        Ok(frames)
    }
}

impl Lane {
    /// The time of a block. Sound that the encoder put before the start gets times below 0.
    pub fn micros(&self, info: &Info, ticks: i64) -> Micros {
        info.micros(ticks) - self.delay / 1000
    }

    /// Forgets the packets before, for a seek.
    pub fn reset(&mut self) {
        self.rising = Rising::default();
        if let Some(vorbis) = &mut self.vorbis {
            vorbis.reset();
        }
        if let Some(reorder) = &mut self.reorder {
            reorder.reset();
        }
    }

    /// Turns a block into packets. `ticks` is the time of the block.
    pub fn packets(
        &mut self,
        info: &Info,
        ticks: i64,
        block: &Block,
        packets: &mut impl Extend<Packet>,
    ) -> Parsed<()> {
        let frames = block.frames()?;
        let count = frames.len();
        let mut pts = self.micros(info, ticks);
        let stated = block
            .duration
            .map(|ticks| info.micros(ticks.try_into().unwrap_or(0)) / count as i64);
        for (index, frame) in frames.into_iter().enumerate() {
            let mut data = Vec::with_capacity(self.prefix.len() + frame.len());
            data.extend(&self.prefix);
            data.extend(frame);
            let mut duration = match self.sound_duration(&data) {
                0 => stated.unwrap_or(self.default_duration as i64 / 1000),
                exact => exact,
            };
            if index + 1 == count {
                duration = (duration - block.padding / 1000).max(0);
            }
            let dts = match &mut self.reorder {
                Some(reorder) => {
                    let usual = match self.default_duration {
                        0 => duration,
                        nanoseconds => nanoseconds as i64 / 1000,
                    };
                    reorder.next(pts, usual)
                }
                None => pts,
            };
            packets.extend([Packet {
                track: self.track.id,
                pts,
                dts: self.rising.next(dts),
                duration,
                keyframe: block.keyframe || !self.track.codec.is_video(),
                data,
                new_track: None,
            }]);
            pts += duration;
        }
        Ok(())
    }

    /// How long this packet sounds, or 0 if the packet does not tell.
    fn sound_duration(&mut self, data: &[u8]) -> Micros {
        let track = &self.track;
        let samples = match track.codec {
            Codec::Opus => codec::opus_duration(data),
            Codec::Vorbis => self
                .vorbis
                .as_mut()
                .map_or(0, |vorbis| vorbis.samples(data)),
            Codec::Mp3 => frames::mp3_samples(data),
            Codec::Pcm(format) => {
                let frame = codec::pcm_bytes(format) * track.channels.max(1);
                (data.len() / frame as usize).try_into().unwrap_or(0)
            }
            Codec::Aac => {
                // The config may announce a rate that SBR reaches by doubling the samples too, so the core rate counts.
                let samples = codec::aac_frame_length(&track.setup);
                let core = codec::aac_core_rate(&track.setup).unwrap_or(track.sample_rate);
                return to_micros(samples.into(), core);
            }
            Codec::Flac => codec::FlacInfo::parse(&track.setup)
                .map_or(0, |info| flac::frame_samples(data, &info)),
            _ => 0,
        };
        to_micros(samples.into(), track.sample_rate)
    }
}
