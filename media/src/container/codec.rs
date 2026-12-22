//! The little that containers must know about codecs: converting setup data, and how long a packet lasts.

use super::bytes::{Bits, Bytes};
use super::{ParseError, Parsed};
use crate::PcmFormat;

const AAC_RATES: [u32; 13] = [
    96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025, 8_000,
    7_350,
];

pub(super) fn aac_rate(index: u32) -> Option<u32> {
    AAC_RATES.get(index as usize).copied()
}

/// The sample rate and channel count in an AudioSpecificConfig. The channel count is 0 when it is defined elsewhere.
/// The rate includes a doubling by SBR only where the config says so; the decoder may find more.
pub(super) fn aac_config(config: &[u8]) -> Option<(u32, u32)> {
    fn object_type(bits: &mut Bits) -> Option<u32> {
        match bits.bits(5)? {
            31 => Some(32 + bits.bits(6)?),
            object => Some(object),
        }
    }
    fn rate(bits: &mut Bits) -> Option<u32> {
        match bits.bits(4)? {
            15 => bits.bits(24),
            index => aac_rate(index),
        }
    }
    let mut bits = Bits::new(config);
    let object = object_type(&mut bits)?;
    let mut sample_rate = rate(&mut bits)?;
    let channels = match bits.bits(4)? {
        7 => 8,
        11 => 7,
        12 | 14 => 8,
        few @ 1..=6 => few,
        _ => 0,
    };
    if object == 5 || object == 29 {
        sample_rate = rate(&mut bits)?;
    }
    Some((sample_rate, channels))
}

/// The rate before SBR doubles it.
pub(super) fn aac_core_rate(config: &[u8]) -> Option<u32> {
    let mut bits = Bits::new(config);
    if bits.bits(5)? == 31 {
        bits.skip(6);
    }
    match bits.bits(4)? {
        15 => bits.bits(24),
        index => aac_rate(index),
    }
}

/// Writes an AudioSpecificConfig for plain AAC.
pub(super) fn write_aac_config(object: u8, rate_index: u8, channels: u8) -> Vec<u8> {
    vec![
        object << 3 | rate_index >> 1,
        rate_index << 7 | channels << 3,
    ]
}

/// The frame length of AAC, which is 960 only in some radio broadcasts.
pub(super) fn aac_frame_length(config: &[u8]) -> u32 {
    let mut bits = Bits::new(config);
    let object = bits.bits(5);
    let index = bits.bits(4);
    bits.skip(4);
    // Other object types and explicit rates move the flag. They do not occur with short frames in practice.
    if object == Some(2) && index != Some(15) && bits.bit() == Some(true) {
        960
    } else {
        1024
    }
}

/// Turns the contents of a `dOps` box into the header packet of an Ogg file.
pub(super) fn opus_head_from_dops(dops: &[u8]) -> Parsed<Vec<u8>> {
    let mut bytes = Bytes(dops);
    if bytes.u8()? != 0 {
        return Err(ParseError::unsupported("unknown version of Opus in MP4"));
    }
    let channels = bytes.u8()?;
    let pre_skip = bytes.u16()?;
    let rate = bytes.u32()?;
    let gain = bytes.u16()?;
    let mut head = b"OpusHead\x01".to_vec();
    head.push(channels);
    head.extend(pre_skip.to_le_bytes());
    head.extend(rate.to_le_bytes());
    head.extend(gain.to_le_bytes());
    let family = bytes.u8()?;
    head.push(family);
    if family != 0 {
        head.extend(bytes.take(2 + usize::from(channels))?);
    }
    Ok(head)
}

/// Returns the pre-skip in samples of 48 kHz, and the number of channels.
pub(super) fn opus_head(head: &[u8]) -> Parsed<(u32, u32)> {
    let mut bytes = Bytes(head);
    if bytes.take(8)? != b"OpusHead" || bytes.u8()? & 0xf0 != 0 {
        return Err(ParseError::unsupported("unknown version of Opus"));
    }
    let channels = bytes.u8()?;
    if channels == 0 {
        return Err(ParseError::invalid("Opus without channels"));
    }
    let pre_skip = u16::from_le_bytes(bytes.array()?);
    Ok((pre_skip.into(), channels.into()))
}

/// The length of an Opus packet in samples of 48 kHz.
pub(super) fn opus_duration(packet: &[u8]) -> u32 {
    let Some(&first) = packet.first() else {
        return 0;
    };
    let frame = match first >> 3 {
        config @ 0..=11 => [480, 960, 1920, 2880][usize::from(config % 4)],
        config @ 12..=15 => [480, 960][usize::from(config % 2)],
        config => [120, 240, 480, 960][usize::from(config % 4)],
    };
    let count = match first & 3 {
        0 => 1,
        1 | 2 => 2,
        _ => u32::from(packet.get(1).copied().unwrap_or(0) & 0x3f),
    };
    // The format allows at most 120 ms.
    (frame * count).min(5760)
}

/// Joins the three header packets of Vorbis as Matroska does.
pub(super) fn lace_vorbis(headers: &[Vec<u8>]) -> Vec<u8> {
    let mut laced = vec![headers.len().saturating_sub(1) as u8];
    for header in headers.iter().take(headers.len().saturating_sub(1)) {
        laced.extend(std::iter::repeat_n(255, header.len() / 255));
        laced.push((header.len() % 255) as u8);
    }
    laced.extend(headers.iter().flatten());
    laced
}

fn unlace_vorbis(setup: &[u8]) -> Option<[&[u8]; 3]> {
    let (&count, mut rest) = setup.split_first()?;
    if count != 2 {
        return None;
    }
    let mut sizes = [0usize; 2];
    for size in &mut sizes {
        loop {
            let (&byte, after) = rest.split_first()?;
            rest = after;
            *size += usize::from(byte);
            if byte != 255 {
                break;
            }
        }
    }
    let (identification, rest) = rest.split_at_checked(sizes[0])?;
    let (comment, setup) = rest.split_at_checked(sizes[1])?;
    Some([identification, comment, setup])
}

/// Finds how long Vorbis packets are. Consecutive packets overlap, so that depends on the packet before.
#[derive(Clone, Debug)]
pub(super) struct VorbisTiming {
    pub sample_rate: u32,
    pub channels: u32,
    /// The lengths of short and long blocks.
    blocks: [u32; 2],
    /// Whether each mode uses long blocks.
    modes: Vec<bool>,
    previous: Option<u32>,
}

impl VorbisTiming {
    pub fn from_laced(setup: &[u8]) -> Parsed<Self> {
        let [identification, _, setup] =
            unlace_vorbis(setup).ok_or_else(|| ParseError::invalid("broken Vorbis headers"))?;
        Self::new(identification, setup)
    }

    pub fn new(identification: &[u8], setup: &[u8]) -> Parsed<Self> {
        let mut bytes = Bytes(identification);
        if bytes.take(7)? != b"\x01vorbis" || bytes.u32()? != 0 {
            return Err(ParseError::invalid("broken Vorbis header"));
        }
        let channels = bytes.u8()?;
        let sample_rate = u32::from_le_bytes(bytes.array()?);
        bytes.take(12)?;
        let sizes = bytes.u8()?;
        let blocks = [1 << (sizes & 15), 1 << (sizes >> 4)];
        if channels == 0 || sample_rate == 0 {
            return Err(ParseError::invalid(
                "Vorbis without channels or sample rate",
            ));
        }
        let modes = vorbis_modes(setup)
            .ok_or_else(|| ParseError::invalid("no modes in the Vorbis setup header"))?;
        Ok(Self {
            sample_rate,
            channels: channels.into(),
            blocks,
            modes,
            previous: None,
        })
    }

    pub fn reset(&mut self) {
        self.previous = None;
    }

    /// How many samples a decoder gives for this packet: none for the first one, which has nothing to overlap with.
    pub fn samples(&mut self, packet: &[u8]) -> u32 {
        let Some(&first) = packet.first() else {
            return 0;
        };
        if first & 1 != 0 {
            return 0;
        }
        let mode_bits = usize::BITS - (self.modes.len() - 1).leading_zeros();
        let mode = usize::from(first >> 1) & ((1 << mode_bits) - 1);
        let Some(&long) = self.modes.get(mode) else {
            return 0;
        };
        let block = self.blocks[usize::from(long)];
        let samples = self.previous.map_or(0, |previous| (previous + block) / 4);
        self.previous = Some(block);
        samples
    }
}

/// The modes stand at the end of the setup header, behind codebooks whose length only a full parse tells. So this
/// walks back from the end, as long as what it finds looks like modes: each ends in a mapping number and two 16-bit
/// zeros. The count before the modes confirms where to stop.
fn vorbis_modes(setup: &[u8]) -> Option<Vec<bool>> {
    // Vorbis fills bytes from the lowest bit, so the last bit of the stream is the highest one that is set.
    let bit = |index: usize| setup[index / 8] >> (index % 8) & 1;
    let bits = |start: usize, count: usize| {
        (0..count).fold(0u32, |value, offset| {
            value | u32::from(bit(start + offset)) << offset
        })
    };
    let last_byte = setup.iter().rposition(|&byte| byte != 0)?;
    let framing = last_byte * 8 + 7 - setup[last_byte].leading_zeros() as usize;
    let mut position = framing;
    let mut modes = Vec::new();
    let mut confirmed = 0;
    // One mode takes 41 bits: the block flag, window type, transform type and mapping. The count takes 6 bits.
    while position >= 41 + 6 + 56 && modes.len() < 64 {
        let start = position - 41;
        if bits(start + 1, 32) != 0 || bits(start + 33, 8) > 63 {
            break;
        }
        modes.push(bit(start) == 1);
        position = start;
        if bits(position - 6, 6) as usize + 1 == modes.len() {
            confirmed = modes.len();
        }
    }
    if confirmed == 0 {
        return None;
    }
    modes.truncate(confirmed);
    modes.reverse();
    Some(modes)
}

/// What the 34 bytes of a FLAC STREAMINFO block say.
#[derive(Clone, Copy, Debug)]
pub(super) struct FlacInfo {
    pub min_block: u32,
    pub max_block: u32,
    pub min_frame: u32,
    pub sample_rate: u32,
    pub channels: u32,
    pub bits: u32,
    /// 0 when it is not known.
    pub samples: u64,
}

impl FlacInfo {
    pub fn parse(stream_info: &[u8]) -> Parsed<Self> {
        let mut bytes = Bytes(stream_info);
        let min_block = bytes.u16()?.into();
        let max_block = bytes.u16()?.into();
        let min_frame = u32::from(bytes.u8()?) << 16 | u32::from(bytes.u16()?);
        bytes.take(3)?;
        let packed = bytes.u64()?;
        bytes.take(16)?;
        let info = Self {
            min_block,
            max_block,
            min_frame,
            sample_rate: (packed >> 44) as u32,
            channels: (packed >> 41 & 7) as u32 + 1,
            bits: (packed >> 36 & 31) as u32 + 1,
            samples: packed & 0xf_ffff_ffff,
        };
        if info.sample_rate == 0 || info.max_block == 0 {
            return Err(ParseError::invalid(
                "FLAC without a sample rate or block size",
            ));
        }
        Ok(info)
    }
}

/// Finds STREAMINFO in FLAC metadata blocks, which it must start.
pub(super) fn flac_stream_info(blocks: &[u8]) -> Parsed<&[u8]> {
    let mut bytes = Bytes(blocks);
    if bytes.u32()? & 0x7fff_ffff != 34 {
        return Err(ParseError::invalid("FLAC without STREAMINFO"));
    }
    bytes.take(34)
}

/// What the numbers in an H.264 stream say about the order of its pictures.
///
/// Matroska stores only when to show a picture. When to decode it follows from how many pictures can overtake others,
/// which is in the sequence parameters inside `avcC`.
pub(super) fn h264_reorder_depth(avcc: &[u8]) -> Option<usize> {
    let mut bytes = Bytes(avcc);
    bytes.take(5).ok()?;
    if bytes.u8().ok()? & 31 == 0 {
        return None;
    }
    let length = bytes.u16().ok()?;
    let sps = bytes.take(length.into()).ok()?;
    let mut plain = Vec::with_capacity(sps.len());
    let mut zeros = 0;
    for &byte in sps.get(1..)? {
        // 3 after two zeros is there only to keep start codes out of the data.
        if byte == 3 && zeros >= 2 {
            zeros = 0;
            continue;
        }
        zeros = if byte == 0 { zeros + 1 } else { 0 };
        plain.push(byte);
    }
    sps_reorder_depth(&plain)
}

fn sps_reorder_depth(sps: &[u8]) -> Option<usize> {
    let mut bits = Bits::new(sps);
    let profile = bits.bits(8)?;
    let constraints = bits.bits(8)?;
    let level = bits.bits(8)?;
    bits.golomb()?;
    if matches!(
        profile,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
    ) {
        let chroma = bits.golomb()?;
        if chroma == 3 {
            bits.skip(1);
        }
        bits.golomb()?;
        bits.golomb()?;
        bits.skip(1);
        if bits.bit()? {
            for list in 0..if chroma == 3 { 12 } else { 8 } {
                if bits.bit()? {
                    skip_scaling_list(&mut bits, if list < 6 { 16 } else { 64 })?;
                }
            }
        }
    }
    bits.golomb()?;
    match bits.golomb()? {
        0 => {
            bits.golomb()?;
        }
        1 => {
            bits.skip(1);
            bits.signed_golomb()?;
            bits.signed_golomb()?;
            for _ in 0..bits.golomb()?.min(255) {
                bits.signed_golomb()?;
            }
        }
        // In this mode pictures are stored in the order to show them.
        _ => return Some(0),
    }
    bits.golomb()?;
    bits.skip(1);
    let width = u64::from(bits.golomb()?) + 1;
    let map_height = u64::from(bits.golomb()?) + 1;
    let frames_only = bits.bit()?;
    if !frames_only {
        bits.skip(1);
    }
    bits.skip(1);
    if bits.bit()? {
        for _ in 0..4 {
            bits.golomb()?;
        }
    }
    let blocks = width * map_height * if frames_only { 1 } else { 2 };
    let depth = (|| {
        if !bits.bit()? {
            return None;
        }
        vui_reorder_depth(&mut bits)
    })();
    if let Some(depth) = depth {
        return Some(depth.min(16) as usize);
    }
    if matches!(profile, 66)
        || matches!(profile, 44 | 86 | 100 | 110 | 122 | 244) && constraints & 16 != 0
    {
        return Some(0);
    }
    // Without a statement in the stream, the picture buffer that the level allows is the limit.
    let buffer = match level {
        ..=10 => 396,
        11 if constraints & 16 != 0 => 396,
        11 => 900,
        12 | 13 | 20 => 2376,
        21 => 4752,
        22 | 30 => 8100,
        31 => 18_000,
        32 => 20_480,
        40 | 41 => 32_768,
        42 => 34_816,
        50 => 110_400,
        51 | 52 => 184_320,
        _ => 696_320,
    };
    Some((buffer / blocks.max(1)).clamp(1, 16) as usize)
}

fn skip_scaling_list(bits: &mut Bits, size: u32) -> Option<()> {
    let mut last = 8;
    let mut next = 8;
    for _ in 0..size {
        if next != 0 {
            next = (last + bits.signed_golomb()?).rem_euclid(256);
        }
        if next != 0 {
            last = next;
        }
    }
    Some(())
}

/// `max_num_reorder_frames`, almost at the end of the optional part of the sequence parameters.
fn vui_reorder_depth(bits: &mut Bits) -> Option<u32> {
    fn skip_hrd(bits: &mut Bits) -> Option<()> {
        let count = bits.golomb()?;
        bits.skip(8);
        for _ in 0..=count.min(31) {
            bits.golomb()?;
            bits.golomb()?;
            bits.skip(1);
        }
        bits.skip(20);
        Some(())
    }
    if bits.bit()? && bits.bits(8)? == 255 {
        bits.skip(32);
    }
    if bits.bit()? {
        bits.skip(1);
    }
    if bits.bit()? {
        bits.skip(4);
        if bits.bit()? {
            bits.skip(24);
        }
    }
    if bits.bit()? {
        bits.golomb()?;
        bits.golomb()?;
    }
    if bits.bit()? {
        bits.skip(65);
    }
    let nal_hrd = bits.bit()?;
    if nal_hrd {
        skip_hrd(bits)?;
    }
    let vcl_hrd = bits.bit()?;
    if vcl_hrd {
        skip_hrd(bits)?;
    }
    if nal_hrd || vcl_hrd {
        bits.skip(1);
    }
    bits.skip(1);
    if !bits.bit()? {
        return None;
    }
    bits.skip(1);
    for _ in 0..4 {
        bits.golomb()?;
    }
    bits.golomb()
}

/// Turns presentation times in decoding order into decoding times, for formats that do not store them.
#[derive(Clone, Debug)]
pub(super) struct Reorder {
    depth: usize,
    waiting: Vec<i64>,
}

impl Reorder {
    pub fn new(depth: usize) -> Self {
        Self {
            depth,
            waiting: Vec::with_capacity(depth + 1),
        }
    }

    pub fn reset(&mut self) {
        self.waiting.clear();
    }

    /// `duration` is the usual distance between pictures. It spaces the times before the first picture is shown.
    pub fn next(&mut self, pts: i64, duration: i64) -> i64 {
        if self.waiting.is_empty() {
            let depth = self.depth as i64;
            self.waiting
                .extend((1..=depth).rev().map(|step| pts - step * duration));
        }
        let place = self.waiting.partition_point(|&other| other <= pts);
        self.waiting.insert(place, pts);
        self.waiting.remove(0)
    }
}

/// The bytes of one sample of one channel.
pub(super) fn pcm_bytes(format: PcmFormat) -> u32 {
    match format {
        PcmFormat::U8 | PcmFormat::ALaw | PcmFormat::MuLaw => 1,
        PcmFormat::S16Le | PcmFormat::S16Be => 2,
        PcmFormat::S24Le | PcmFormat::S24Be => 3,
        PcmFormat::S32Le | PcmFormat::S32Be | PcmFormat::F32Le | PcmFormat::F32Be => 4,
        PcmFormat::F64Le => 8,
    }
}
