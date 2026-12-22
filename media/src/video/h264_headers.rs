//! The fields of H.264 parameter sets and slice headers that decide which decoder to use, how long pictures wait for
//! earlier ones, and which colours they have.

use super::bits::Bits;
use super::{DecodeError, check_size};

pub(super) const SLICE: u8 = 1;
pub(super) const IDR_SLICE: u8 = 5;
pub(super) const SPS: u8 = 7;
pub(super) const PPS: u8 = 8;

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(super) struct Sps {
    pub(super) id: u32,
    /// 0 is greyscale, 1 is 4:2:0, 2 is 4:2:2 and 3 is 4:4:4.
    pub(super) chroma_format: u32,
    pub(super) bit_depth: u32,
    pub(super) lossless: bool,
    pub(super) frames_only: bool,
    /// How many pictures can come before a picture in the file but after it on the screen.
    pub(super) reorder_depth: usize,
    /// As in ITU-T H.273. 2 means that the file does not say.
    pub(super) matrix: u32,
    pub(super) full_range: bool,
    separate_planes: bool,
    frame_number_bits: u32,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct Pps {
    pub(super) id: u32,
    pub(super) sps: u32,
    /// B slices carry their own weights for the two pictures they mix.
    pub(super) explicit_bipred: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Slice {
    pub(super) intra: bool,
    pub(super) pps: u32,
}

/// Which half of an interlaced picture a slice belongs to.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Field {
    pub(super) frame_number: u32,
    pub(super) bottom: bool,
}

pub(super) fn unit_type(unit: &[u8]) -> u8 {
    unit.first().map_or(0, |byte| byte & 31)
}

/// Removes the header byte, and the bytes that keep start codes out of the data. Looks at `limit` bytes at most.
fn payload(unit: &[u8], limit: usize) -> Vec<u8> {
    let unit = unit.get(1..).unwrap_or_default();
    let mut bytes = Vec::with_capacity(unit.len().min(limit));
    let mut zeros = 0;
    for &byte in unit.iter().take(limit) {
        if zeros >= 2 && byte == 3 {
            zeros = 0;
            continue;
        }
        zeros = if byte == 0 { zeros + 1 } else { 0 };
        bytes.push(byte);
    }
    bytes
}

pub(super) fn parse_slice(unit: &[u8]) -> Option<Slice> {
    let bytes = payload(unit, 32);
    let mut bits = Bits::new(&bytes);
    bits.golomb()?;
    let kind = bits.golomb()?;
    Some(Slice {
        intra: matches!(kind % 5, 2 | 4),
        pps: bits.golomb()?,
    })
}

/// `None` when the slice is part of a whole frame.
pub(super) fn parse_field(unit: &[u8], sps: &Sps) -> Option<Field> {
    if sps.frames_only {
        return None;
    }
    let bytes = payload(unit, 32);
    let mut bits = Bits::new(&bytes);
    for _ in 0..3 {
        bits.golomb()?;
    }
    if sps.separate_planes {
        bits.skip(2)?;
    }
    let frame_number = bits.bits(sps.frame_number_bits)?;
    let is_field = bits.bit()?;
    let bottom = is_field && bits.bit()?;
    is_field.then_some(Field {
        frame_number,
        bottom,
    })
}

pub(super) fn parse_pps(unit: &[u8]) -> Option<Pps> {
    let bytes = payload(unit, usize::MAX);
    let mut bits = Bits::new(&bytes);
    let mut pps = Pps {
        id: bits.golomb().filter(|&id| id < 256)?,
        sps: bits.golomb().filter(|&id| id < 32)?,
        explicit_bipred: false,
    };
    bits.skip(2)?;
    if bits.golomb()? != 0 {
        // Slice groups, which only the Baseline and Extended profiles have.
        return Some(pps);
    }
    bits.golomb()?;
    bits.golomb()?;
    bits.skip(1)?;
    pps.explicit_bipred = bits.bits(2)? == 1;
    Some(pps)
}

pub(super) fn parse_sps(unit: &[u8]) -> Result<Sps, DecodeError> {
    let bytes = payload(unit, usize::MAX);
    let mut bits = Bits::new(&bytes);
    let (sps, width, height) = read_sps(&mut bits)
        .ok_or_else(|| DecodeError("the H.264 parameter set is damaged".into()))?;
    check_size(width, height)?;
    Ok(sps)
}

/// The parameter set, and the size in pixels before cropping.
fn read_sps(bits: &mut Bits) -> Option<(Sps, u64, u64)> {
    let profile = bits.bits(8)?;
    let constraints = bits.bits(8)?;
    let level = bits.bits(8)?;
    let mut sps = Sps {
        id: bits.golomb().filter(|&id| id < 32)?,
        chroma_format: 1,
        bit_depth: 8,
        matrix: 2,
        ..Sps::default()
    };
    let has_formats = matches!(
        profile,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
    );
    if has_formats {
        sps.chroma_format = bits.golomb().filter(|&format| format < 4)?;
        if sps.chroma_format == 3 {
            sps.separate_planes = bits.bit()?;
        }
        let luma = bits.golomb()?;
        let chroma = bits.golomb()?;
        sps.bit_depth = 8 + luma.max(chroma).min(24);
        sps.lossless = bits.bit()?;
        if bits.bit()? {
            for list in 0..if sps.chroma_format == 3 { 12 } else { 8 } {
                if bits.bit()? {
                    skip_scaling_list(bits, if list < 6 { 16 } else { 64 })?;
                }
            }
        }
    }
    sps.frame_number_bits = bits.golomb().filter(|&bits| bits <= 12)? + 4;
    let order_type = bits.golomb()?;
    match order_type {
        0 => {
            bits.golomb()?;
        }
        1 => {
            bits.skip(1)?;
            bits.golomb()?;
            bits.golomb()?;
            for _ in 0..bits.golomb().filter(|&count| count < 256)? {
                bits.golomb()?;
            }
        }
        _ => {}
    }
    let references = bits.golomb()?;
    bits.skip(1)?;
    let macroblocks_across = u64::from(bits.golomb()?) + 1;
    let map_units_down = u64::from(bits.golomb()?) + 1;
    sps.frames_only = bits.bit()?;
    if !sps.frames_only {
        bits.skip(1)?;
    }
    let macroblocks_down = map_units_down * if sps.frames_only { 1 } else { 2 };
    bits.skip(1)?;
    if bits.bit()? {
        for _ in 0..4 {
            bits.golomb()?;
        }
    }
    let intra_only = matches!(profile, 44 | 100 | 110 | 122 | 244) && constraints & 0x10 != 0;
    sps.reorder_depth = if order_type == 2 || profile == 66 || intra_only {
        0
    } else {
        // Every picture the decoder can keep may be waiting, when the file does not say anything better.
        let size = (macroblocks_across * macroblocks_down).max(1);
        let level_1b = level == 11 && constraints & 0x10 != 0;
        let kept = decoded_picture_macroblocks(if level_1b { 10 } else { level }) / size;
        (kept as usize).min(16).max((references as usize).min(16))
    };
    if bits.bit()? {
        // Files exist whose extra information ends too early. All of it has a usable default.
        let _ = read_vui(bits, &mut sps);
    }
    Some((sps, macroblocks_across * 16, macroblocks_down * 16))
}

fn skip_scaling_list(bits: &mut Bits, size: usize) -> Option<()> {
    let mut last = 8;
    for _ in 0..size {
        last = (last + bits.signed_golomb()?.clamp(-128, 127) + 256) % 256;
        if last == 0 {
            break;
        }
    }
    Some(())
}

/// `MaxDpbMbs` in table A-1 of the standard.
fn decoded_picture_macroblocks(level: u32) -> u64 {
    match level {
        0..=10 => 396,
        11 => 900,
        12 | 13 | 20 => 2376,
        21 => 4752,
        22 | 30 => 8100,
        31 => 18000,
        32 => 20480,
        40 | 41 => 32768,
        42 => 34816,
        50 => 110_400,
        51 | 52 => 184_320,
        _ => 696_320,
    }
}

fn read_vui(bits: &mut Bits, sps: &mut Sps) -> Option<()> {
    if bits.bit()? && bits.bits(8)? == 255 {
        bits.skip(32)?;
    }
    if bits.bit()? {
        bits.skip(1)?;
    }
    if bits.bit()? {
        bits.skip(3)?;
        sps.full_range = bits.bit()?;
        if bits.bit()? {
            bits.skip(16)?;
            sps.matrix = bits.bits(8)?;
        }
    }
    if bits.bit()? {
        bits.golomb()?;
        bits.golomb()?;
    }
    if bits.bit()? {
        bits.skip(65)?;
    }
    let network_rates = bits.bit()?;
    if network_rates {
        skip_rates(bits)?;
    }
    let video_rates = bits.bit()?;
    if video_rates {
        skip_rates(bits)?;
    }
    if network_rates || video_rates {
        bits.skip(1)?;
    }
    bits.skip(1)?;
    if bits.bit()? {
        bits.skip(1)?;
        for _ in 0..4 {
            bits.golomb()?;
        }
        sps.reorder_depth = bits.golomb()?.min(16) as usize;
    }
    Some(())
}

fn skip_rates(bits: &mut Bits) -> Option<()> {
    let count = bits.golomb().filter(|&count| count < 32)? + 1;
    bits.skip(8)?;
    for _ in 0..count {
        bits.golomb()?;
        bits.golomb()?;
        bits.skip(1)?;
    }
    bits.skip(20)
}
