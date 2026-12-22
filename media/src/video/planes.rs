//! Copies planes out of the decoders.

use super::Plane;
use crate::Transfer;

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

/// Thresholds that are spread evenly over a square of 4 by 4 samples, in sixteenths of a step.
const DITHER: [[u32; 4]; 4] = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];

/// Copies the visible part of a plane that has two bytes per sample, and reduces it to 8 bits. `stride` is in bytes.
///
/// 256 steps are enough for a normal screen, but not for the range of HDR, where the edges between them would be seen.
/// There some samples are rounded up and some down, so that an area keeps its value.
pub(super) fn narrow_plane(
    data: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    depth: u32,
    transfer: Transfer,
) -> Plane {
    let shift = depth.saturating_sub(8).min(8);
    let mut copy = Vec::with_capacity(width * height);
    for (y, row) in data.chunks(stride.max(2)).take(height).enumerate() {
        let rounding = if transfer == Transfer::Sdr {
            [1 << shift >> 1; 4]
        } else {
            DITHER[y % 4].map(|threshold| (threshold << shift) >> 4)
        };
        let samples = row[..(width * 2).min(row.len())].as_chunks().0;
        copy.extend(samples.iter().enumerate().map(|(x, &sample)| {
            let sample = u32::from(u16::from_le_bytes(sample));
            ((sample + rounding[x % 4]) >> shift).min(255) as u8
        }));
    }
    whole_plane(copy, width)
}
