//! Copies planes out of the decoders.

use super::Plane;

/// A plane without any padding.
pub(super) fn whole_plane(data: Vec<u8>, width: usize) -> Plane {
    Plane {
        data,
        stride: width,
    }
}

/// Copies the visible part of a plane. Rows that are missing in `data` are left out.
pub(super) fn copy_plane(data: &[u8], stride: usize, width: usize, height: usize) -> Plane {
    let mut copy = Vec::with_capacity(width * height);
    for row in data.chunks(stride.max(1)).take(height) {
        copy.extend_from_slice(&row[..width.min(row.len())]);
    }
    whole_plane(copy, width)
}

/// Copies the visible part of a plane that has two bytes per sample, and reduces it to 8 bits. `stride` is in bytes.
pub(super) fn narrow_plane(
    data: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    depth: u32,
) -> Plane {
    let shift = depth.saturating_sub(8).min(8);
    let half = 1 << shift >> 1;
    let mut copy = Vec::with_capacity(width * height);
    for row in data.chunks(stride.max(2)).take(height) {
        let samples = row[..(width * 2).min(row.len())].as_chunks().0;
        copy.extend(samples.iter().map(|&sample| {
            let sample = u32::from(u16::from_le_bytes(sample));
            ((sample + half) >> shift).min(255) as u8
        }));
    }
    whole_plane(copy, width)
}
