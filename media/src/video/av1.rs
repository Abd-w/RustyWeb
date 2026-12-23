//! AV1 with av1oxide, a rewrite of dav1d that uses the vector instructions of the processor from Rust.

use av1oxide::{ChromaFormat, Config, Decoder, Frame, FramePlane, Packet};

use super::contain::Engine;
use super::planes::{copy_plane, narrow_plane};
use super::{DecodeError, MAX_PIXELS, Picture, Plane, Subsampling, matrix_from_code, threads};
use crate::{Look, Micros, Transfer, Turn};

/// The decoder keeps up to 8 pictures to refer to, and some more that it works on. This is enough for the largest
/// pictures with 10 bits.
const MAX_BYTES: usize = 2 << 30;

pub(super) struct Av1 {
    decoder: Decoder,
    /// Some streams for calls have the same picture in several qualities. This one waits for a better one.
    waiting: Option<Picture>,
}

impl Av1 {
    pub(super) fn new(setup: &[u8]) -> Result<Self, DecodeError> {
        let config = Config {
            n_threads: threads(),
            // The number of pictures to work on at once follows from the number of threads.
            max_frame_delay: 0,
            frame_size_limit: MAX_PIXELS,
            allocation_limit: Some(MAX_BYTES),
            ..Config::default()
        };
        let mut decoder = Decoder::new(config).map_err(describe)?;
        let header = sequence_header(setup);
        if !header.is_empty() {
            decoder
                .send_packet(&Packet::new(header))
                .map_err(describe)?;
        }
        Ok(Self {
            decoder,
            waiting: None,
        })
    }

    fn take_pictures(&mut self, pictures: &mut Vec<Picture>) -> Result<(), DecodeError> {
        let mut result = Ok(());
        // Each error stands for a picture that is missing, so there can be more behind it.
        for _ in 0..100 {
            match self.decoder.receive_frame() {
                Ok(Some(frame)) => {
                    let picture = self.picture(&frame);
                    if self.decoder.max_spatial_id() == 0 {
                        pictures.extend(self.waiting.take());
                        pictures.push(picture);
                    } else if let Some(shown) = self.waiting.replace(picture)
                        && self
                            .waiting
                            .as_ref()
                            .is_some_and(|next| next.pts != shown.pts)
                    {
                        pictures.push(shown);
                    }
                }
                Ok(None) => break,
                Err(error) => result = Err(describe(error)),
            }
        }
        result
    }

    fn picture(&self, frame: &Frame) -> Picture {
        let depth = frame.bit_depth();
        let header = self.decoder.sequence_header();
        let transfer = Transfer::from_code(header.map_or(0, |header| header.trc.into()));
        let copy = |plane: Option<&FramePlane>| {
            let Some(plane) = plane else {
                return Plane::default();
            };
            let (data, stride) = (plane.data(), plane.stride());
            let (width, height) = (plane.width(), plane.height());
            if depth.uses_u16_storage() {
                narrow_plane(data, stride, width, height, depth.bits(), transfer)
            } else {
                copy_plane(data, stride, width, height)
            }
        };
        let height = frame.height() as u32;
        let planes = frame.planes();
        Picture {
            pts: frame.metadata().timestamp.unwrap_or(0),
            width: frame.width() as u32,
            height,
            planes: [
                copy(planes.first()),
                copy(planes.get(1)),
                copy(planes.get(2)),
            ],
            subsampling: match frame.chroma_format() {
                ChromaFormat::Monochrome | ChromaFormat::C420 => Subsampling::Yuv420,
                ChromaFormat::C422 => Subsampling::Yuv422,
                ChromaFormat::C444 => Subsampling::Yuv444,
            },
            matrix: matrix_from_code(header.map_or(2, |header| header.mtrx.into()), height),
            full_range: header.is_some_and(|header| header.color_range != 0),
            look: Look {
                transfer,
                turn: Turn::None,
            },
        }
    }
}

fn describe(error: av1oxide::Error) -> DecodeError {
    DecodeError(format!("AV1: {error}"))
}

impl Engine for Av1 {
    fn decode(
        &mut self,
        data: &[u8],
        pts: Micros,
        pictures: &mut Vec<Picture>,
    ) -> Result<(), DecodeError> {
        let sent = self.decoder.send_packet(&Packet::with_timestamp(data, pts));
        self.take_pictures(pictures)?;
        sent.map_err(describe)
    }

    fn finish(&mut self, pictures: &mut Vec<Picture>) {
        self.decoder.flush();
        // An error at the end has nobody to go to.
        let _ = self.take_pictures(pictures);
        pictures.extend(self.waiting.take());
    }
}

/// The sequence header in an `av1C` record. Files may have it nowhere else.
fn sequence_header(record: &[u8]) -> &[u8] {
    match record {
        [0x81, _, _, _, units @ ..] => units,
        _ => &[],
    }
}

/// Whether the packet has a sequence header, which comes with every picture that decoding can start at.
pub(super) fn starts(mut packet: &[u8]) -> bool {
    const SEQUENCE_HEADER: u8 = 1;
    while let Some((&header, rest)) = packet.split_first() {
        if header >> 3 & 15 == SEQUENCE_HEADER {
            return true;
        }
        let has_extension = header & 4 != 0;
        let has_size = header & 2 != 0;
        let next = rest
            .get(usize::from(has_extension)..)
            .filter(|_| has_size)
            .and_then(read_size)
            .and_then(|(size, rest)| rest.get(size..));
        match next {
            Some(next) => packet = next,
            None => return false,
        }
    }
    false
}

fn read_size(bytes: &[u8]) -> Option<(usize, &[u8])> {
    let mut size = 0;
    for (index, &byte) in bytes.iter().take(8).enumerate() {
        size |= u64::from(byte & 127) << (7 * index);
        if byte & 128 == 0 {
            return Some((usize::try_from(size).ok()?, &bytes[index + 1..]));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_sequence_header() {
        assert!(starts(&[0x12, 0, 0x0a, 1, 0]));
        assert!(!starts(&[0x12, 0, 0x32, 1, 0]));
        assert!(!starts(&[0x12, 0x80]));
        assert_eq!(sequence_header(&[0x81, 0, 0, 0, 7]), [7]);
        assert!(sequence_header(&[]).is_empty());
    }
}
