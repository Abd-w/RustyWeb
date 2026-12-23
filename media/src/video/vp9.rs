use rusty_vp9::{DecodedFrame, Error, Vp9Decoder};

use super::bits::Bits;
use super::contain::Engine;
use super::planes::{narrow_plane, whole_plane};
use super::{DecodeError, Picture, Plane, Subsampling, check_size, matrix_from_code, threads};
use crate::{Look, Micros, Transfer, Turn};

pub(super) struct Vp9 {
    decoder: Vp9Decoder,
    colour: Colour,
    /// Only the file says this, not the video.
    transfer: Transfer,
}

impl Vp9 {
    pub(super) fn new(transfer: Transfer) -> Self {
        Self {
            decoder: Vp9Decoder::with_threads(threads()),
            colour: Colour::default(),
            transfer,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct Colour {
    /// 0 when the stream does not say.
    space: u32,
    full_range: bool,
}

#[derive(Debug, Default, Eq, PartialEq)]
struct Header {
    keyframe: bool,
    colour: Option<Colour>,
    /// `None` when the size is that of an earlier picture.
    size: Option<(u32, u32)>,
}

/// Whether the packet begins with a keyframe.
pub(super) fn starts(packet: &[u8]) -> bool {
    read_header(frames(packet)[0]).is_some_and(|header| header.keyframe)
}

/// The frames of a packet. A packet can hold hidden frames before the one it shows, with an index at the end.
///
/// This has to find every frame that the decoder finds, because it is what keeps too large pictures from the decoder.
/// That is why frames before a damaged entry of the index count.
fn frames(packet: &[u8]) -> Vec<&[u8]> {
    match split_frames(packet) {
        Some(frames) if !frames.is_empty() => frames,
        _ => vec![packet],
    }
}

fn split_frames(packet: &[u8]) -> Option<Vec<&[u8]>> {
    let marker = *packet.last()?;
    if marker & 0xe0 != 0xc0 {
        return None;
    }
    let count = usize::from(marker & 7) + 1;
    let bytes = usize::from(marker >> 3 & 3) + 1;
    let index = packet.get(packet.len().checked_sub(2 + count * bytes)?..)?;
    if index[0] != marker {
        return None;
    }
    let mut rest = packet;
    let frames = index[1..index.len() - 1].chunks(bytes).map_while(|size| {
        let size = size
            .iter()
            .rev()
            .fold(0, |size, &byte| size << 8 | usize::from(byte));
        let (frame, after) = rest.split_at_checked(size)?;
        rest = after;
        Some(frame)
    });
    Some(frames.collect())
}

/// `None` when the frame is damaged, or only shows an earlier one again.
fn read_header(frame: &[u8]) -> Option<Header> {
    let mut bits = Bits::new(frame);
    if bits.bits(2)? != 2 {
        return None;
    }
    let profile = u32::from(bits.bit()?) | u32::from(bits.bit()?) << 1;
    if profile == 3 {
        bits.skip(1)?;
    }
    if bits.bit()? {
        return None;
    }
    let mut header = Header {
        keyframe: !bits.bit()?,
        ..Header::default()
    };
    let shown = bits.bit()?;
    let resilient = bits.bit()?;
    if header.keyframe {
        bits.skip(24)?;
        header.colour = Some(read_colour(&mut bits, profile)?);
    } else {
        let intra_only = !shown && bits.bit()?;
        if !resilient {
            bits.skip(2)?;
        }
        if intra_only {
            bits.skip(24)?;
            if profile > 0 {
                header.colour = Some(read_colour(&mut bits, profile)?);
            }
            bits.skip(8)?;
        } else {
            bits.skip(8 + 3 * 4)?;
            for _ in 0..3 {
                if bits.bit()? {
                    return Some(header);
                }
            }
        }
    }
    header.size = Some((bits.bits(16)? + 1, bits.bits(16)? + 1));
    Some(header)
}

fn read_colour(bits: &mut Bits, profile: u32) -> Option<Colour> {
    if profile >= 2 {
        bits.skip(1)?;
    }
    let space = bits.bits(3)?;
    let odd_profile = profile & 1 == 1;
    if space == 7 {
        if odd_profile {
            bits.skip(1)?;
        }
        return Some(Colour {
            space,
            full_range: true,
        });
    }
    let full_range = bits.bit()?;
    if odd_profile {
        bits.skip(3)?;
    }
    Some(Colour { space, full_range })
}

impl Engine for Vp9 {
    fn decode(
        &mut self,
        data: &[u8],
        pts: Micros,
        pictures: &mut Vec<Picture>,
    ) -> Result<(), DecodeError> {
        for header in frames(data).into_iter().filter_map(read_header) {
            if let Some((width, height)) = header.size {
                check_size(width.into(), height.into())?;
            }
            if let Some(colour) = header.colour {
                self.colour = colour;
            }
        }
        let describe = |error: Error| DecodeError(error.to_string());
        let mut result = self.decoder.push(data, Some(pts)).map_err(describe);
        // Each call takes at least one frame out of the queue, also when it fails.
        loop {
            match self.decoder.next_frame() {
                Ok(frame) => pictures.push(picture(frame, pts, self.colour, self.transfer)),
                Err(Error::Again | Error::Eof) => return result,
                Err(error) => result = Err(describe(error)),
            }
        }
    }

    fn finish(&mut self, _pictures: &mut Vec<Picture>) {}
}

fn picture(frame: DecodedFrame, pts: Micros, colour: Colour, transfer: Transfer) -> Picture {
    let (width, height) = (frame.width as usize, frame.height as usize);
    let halved_down = frame.subsampling_y == 1;
    let subsampling = match (frame.subsampling_x, halved_down) {
        (1, true) => Subsampling::Yuv420,
        (1, false) => Subsampling::Yuv422,
        // This includes 4:4:0, after its rows are doubled.
        _ => Subsampling::Yuv444,
    };
    let mut planes = <[Plane; 3]>::default();
    let source = frame.planes.into_iter().zip(frame.strides);
    for (index, (plane, (data, stride))) in planes.iter_mut().zip(source).enumerate() {
        let (across, down) = match index {
            0 => (width, height),
            _ => (
                width.div_ceil(1 << frame.subsampling_x),
                height.div_ceil(1 << frame.subsampling_y),
            ),
        };
        *plane = if frame.bit_depth > 8 {
            narrow_plane(&data, stride, across, down, frame.bit_depth, transfer)
        } else {
            whole_plane(data, stride)
        };
        if index > 0 && halved_down && subsampling == Subsampling::Yuv444 {
            *plane = double_rows(plane, height);
        }
    }
    let matrix = match colour.space {
        1 | 3 => 6,
        2 | 4 => 1,
        5 => 9,
        7 => 0,
        _ => 2,
    };
    Picture {
        pts,
        width: frame.width,
        height: frame.height,
        planes,
        subsampling,
        matrix: matrix_from_code(matrix, frame.height),
        full_range: colour.full_range,
        look: Look {
            transfer,
            turn: Turn::None,
        },
    }
}

fn double_rows(plane: &Plane, height: usize) -> Plane {
    let rows = plane.data.chunks(plane.stride.max(1));
    let data = rows.flat_map(|row| [row, row]).take(height).flatten();
    whole_plane(data.copied().collect(), plane.stride)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_a_packet_with_an_index() {
        let packet = [1, 2, 3, 4, 5, 0xc1, 2, 3, 0xc1];
        assert_eq!(frames(&packet), [&packet[..2], &packet[2..5]]);
        let packet = [1, 2, 0xc1, 2, 90, 0xc1];
        assert_eq!(frames(&packet), [&packet[..2]]);
        let packet = [1, 2, 0xc1, 90, 2, 0xc1];
        assert_eq!(frames(&packet), [&packet]);
        assert_eq!(frames(&[1, 2, 3, 4, 5, 0xc0, 2, 3, 0xc1]).len(), 1);
    }

    #[test]
    fn reads_the_size_and_colours_of_a_keyframe() {
        // Profile 0, shown, BT.709, limited range, 320 by 180.
        let bits =
            "10 0 0 0 0 1 0 010010011000001101000010 010 0 0000000100111111 0000000010110011";
        let bits: Vec<_> = bits.bytes().filter(|&bit| bit != b' ').collect();
        let bytes: Vec<_> = bits
            .chunks(8)
            .map(|bits| {
                let byte = bits.iter().fold(0, |byte, bit| byte << 1 | (bit - b'0'));
                byte << (8 - bits.len())
            })
            .collect();
        let header = read_header(&bytes).unwrap();
        assert!(header.keyframe);
        assert_eq!(header.size, Some((320, 180)));
        assert_eq!(
            header.colour,
            Some(Colour {
                space: 2,
                full_range: false
            })
        );
    }
}
