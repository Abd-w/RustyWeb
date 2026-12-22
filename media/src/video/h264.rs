//! H.264 with two decoders. `rusty_h264` takes about half the time of `rust_h264`, so it decodes everything it can:
//! 8 bits with 4:2:0 colour, which is nearly every file. `rust_h264` decodes the rest: 10 bits, 4:2:2, greyscale, and
//! B slices with explicit weights.

use std::collections::VecDeque;
use std::sync::Arc;

use rust_h264::decoder::{ChromaFormat, Frame, OrderedDecoder};
use rust_h264::nal::parse_annex_b;

use super::contain::Engine;
use super::h264_headers::{
    Field, IDR_SLICE, PPS, Pps, SLICE, SPS, Sps, parse_field, parse_pps, parse_slice, parse_sps,
    unit_type,
};
use super::planes::{narrow_plane, whole_plane};
use super::{DecodeError, Picture, Plane, Subsampling, matrix_from_code};
use crate::{Look, Micros, Transfer};

/// The `avcC` record.
#[derive(Debug)]
pub(super) struct Setup {
    length_size: usize,
    units: Vec<Vec<u8>>,
}

impl Setup {
    pub(super) fn parse(record: &[u8]) -> Result<Self, DecodeError> {
        Self::read(record).ok_or_else(|| DecodeError("the avcC record is damaged".into()))
    }

    fn read(record: &[u8]) -> Option<Self> {
        let (header, mut rest) = record.split_at_checked(5)?;
        if header[0] != 1 {
            return None;
        }
        let mut units = Vec::new();
        for mask in [31, 255] {
            let (&count, after) = rest.split_first()?;
            rest = after;
            for _ in 0..count & mask {
                let (length, after) = rest.split_first_chunk::<2>()?;
                let (unit, after) =
                    after.split_at_checked(usize::from(u16::from_be_bytes(*length)))?;
                units.push(unit.to_vec());
                rest = after;
            }
        }
        Some(Self {
            length_size: usize::from(header[4] & 3) + 1,
            units,
        })
    }

    fn split<'a>(&self, mut packet: &'a [u8]) -> Vec<&'a [u8]> {
        let mut units = Vec::new();
        while let Some((length, rest)) = packet.split_at_checked(self.length_size) {
            let length = length
                .iter()
                .fold(0, |length, &byte| length << 8 | usize::from(byte));
            // A length that is too large can only be damage. What there is may still be decodable.
            let (unit, rest) = rest.split_at(length.min(rest.len()));
            if !unit.is_empty() {
                units.push(unit);
            }
            packet = rest;
        }
        units
    }

    /// Whether decoding can start at this packet.
    pub(super) fn starts(&self, packet: &[u8]) -> bool {
        self.split(packet)
            .into_iter()
            .find(|unit| matches!(unit_type(unit), SLICE | IDR_SLICE))
            .is_some_and(|unit| {
                unit_type(unit) == IDR_SLICE || parse_slice(unit).is_some_and(|slice| slice.intra)
            })
    }
}

pub(super) struct H264 {
    setup: Arc<Setup>,
    /// The parameter sets, with the units they came from.
    sps: Vec<(Sps, Vec<u8>)>,
    pps: Vec<(Pps, Vec<u8>)>,
    active: Sps,
    decoder: Decoder,
    /// Times of packets whose pictures did not come out yet. Only an interlaced picture can come out late.
    times: VecDeque<Micros>,
    last_field: Option<Field>,
    order: Order,
}

enum Decoder {
    None,
    Fast(Box<rusty_h264_decoder::Decoder>),
    Broad(Box<OrderedDecoder<Micros>>),
}

impl H264 {
    pub(super) fn new(setup: Arc<Setup>) -> Result<Self, DecodeError> {
        let mut decoder = Self {
            sps: Vec::new(),
            pps: Vec::new(),
            active: Sps::default(),
            decoder: Decoder::None,
            times: VecDeque::new(),
            last_field: None,
            order: Order::default(),
            setup: setup.clone(),
        };
        for unit in &setup.units {
            decoder.keep_parameters(unit)?;
        }
        for (sps, _) in &decoder.sps {
            check_supported(sps)?;
        }
        Ok(decoder)
    }

    fn keep_parameters(&mut self, unit: &[u8]) -> Result<(), DecodeError> {
        if unit_type(unit) == SPS {
            let sps = parse_sps(unit)?;
            self.sps.retain(|(other, _)| other.id != sps.id);
            self.sps.push((sps, unit.to_vec()));
        } else if unit_type(unit) == PPS {
            let pps = parse_pps(unit)
                .ok_or_else(|| DecodeError("the H.264 picture parameters are damaged".into()))?;
            self.pps.retain(|(other, _)| other.id != pps.id);
            self.pps.push((pps, unit.to_vec()));
        }
        Ok(())
    }

    /// Chooses the decoder for the pictures from here on.
    fn activate(&mut self, pps: u32, pictures: &mut Vec<Picture>) -> Result<(), DecodeError> {
        let missing = || DecodeError("H.264 parameters are missing".into());
        let (pps, _) = self
            .pps
            .iter()
            .find(|(other, _)| other.id == pps)
            .ok_or_else(missing)?;
        let (sps, _) = self
            .sps
            .iter()
            .find(|(other, _)| other.id == pps.sps)
            .ok_or_else(missing)?;
        check_supported(sps)?;
        let fast = sps.bit_depth == 8
            && sps.chroma_format == 1
            && !self
                .pps
                .iter()
                .any(|(other, _)| other.sps == sps.id && other.explicit_bipred);
        let sps = sps.clone();
        if !matches!(
            (&self.decoder, fast),
            (Decoder::Fast(_), true) | (Decoder::Broad(_), false)
        ) {
            self.drain(pictures);
            self.decoder = if fast {
                Decoder::Fast(Box::default())
            } else {
                // `order` sorts the pictures, so this one should not hold them back too.
                Decoder::Broad(Box::new(OrderedDecoder::with_max_depth(1)))
            };
            let units: Vec<_> = self
                .sps
                .iter()
                .map(|(_, unit)| unit.as_slice())
                .chain(self.pps.iter().map(|(_, unit)| unit.as_slice()))
                .collect();
            self.feed(&with_start_codes(&units), 0, pictures)?;
        }
        self.order.depth = sps.reorder_depth;
        self.active = sps;
        Ok(())
    }

    fn feed(
        &mut self,
        units: &[u8],
        pts: Micros,
        pictures: &mut Vec<Picture>,
    ) -> Result<(), DecodeError> {
        let mut result = Ok(());
        match &mut self.decoder {
            Decoder::None => {}
            Decoder::Fast(decoder) => match decoder.decode(units) {
                Ok(None) => {}
                Ok(Some(frame)) => {
                    let pts = self.times.pop_front().unwrap_or(pts);
                    self.order.push(
                        from_fast(
                            (frame.width, frame.height),
                            [frame.y, frame.u, frame.v],
                            pts,
                            &self.active,
                        ),
                        pictures,
                    );
                }
                Err(error) => {
                    self.times.pop_back();
                    result = Err(DecodeError(error.to_string()));
                }
            },
            Decoder::Broad(decoder) => {
                for unit in parse_annex_b(units) {
                    match decoder.decode_nal_with_meta(&unit, pts) {
                        Ok(frames) => {
                            for (frame, pts) in frames {
                                let picture = from_broad(frame, pts, &self.active);
                                self.order.push(picture, pictures);
                            }
                        }
                        Err(error) => result = Err(DecodeError(format!("{error:?}"))),
                    }
                }
            }
        }
        result
    }

    fn drain(&mut self, pictures: &mut Vec<Picture>) {
        match &mut self.decoder {
            Decoder::None => {}
            Decoder::Fast(decoder) => {
                while let Some(frame) = decoder.flush() {
                    if let Some(pts) = self.times.pop_front() {
                        self.order.push(
                            from_fast(
                                (frame.width, frame.height),
                                [frame.y, frame.u, frame.v],
                                pts,
                                &self.active,
                            ),
                            pictures,
                        );
                    }
                }
            }
            Decoder::Broad(decoder) => {
                for (frame, pts) in decoder.flush_with_meta() {
                    self.order
                        .push(from_broad(frame, pts, &self.active), pictures);
                }
            }
        }
        self.times.clear();
        self.order.drain(pictures);
    }
}

impl Engine for H264 {
    fn decode(
        &mut self,
        data: &[u8],
        pts: Micros,
        pictures: &mut Vec<Picture>,
    ) -> Result<(), DecodeError> {
        // Everything else is of no use here, and layers for 3D or scalable video would only confuse the decoders.
        let units: Vec<_> = self
            .setup
            .split(data)
            .into_iter()
            .filter(|unit| matches!(unit_type(unit), SLICE | IDR_SLICE | SPS | PPS))
            .collect();
        for unit in &units {
            self.keep_parameters(unit)?;
        }
        let first = units
            .iter()
            .find(|unit| matches!(unit_type(unit), SLICE | IDR_SLICE));
        if let Some(first) = first {
            let slice = parse_slice(first)
                .ok_or_else(|| DecodeError("the H.264 slice is damaged".into()))?;
            let field = parse_field(first, &self.active);
            let second_field = match (self.last_field, field) {
                (Some(last), Some(field)) => {
                    last.bottom != field.bottom && last.frame_number == field.frame_number
                }
                _ => false,
            };
            let is_idr = unit_type(first) == IDR_SLICE;
            if matches!(self.decoder, Decoder::None) {
                self.order.start(Some(pts));
                self.activate(slice.pps, pictures)?;
            } else if is_idr && !second_field {
                // Nothing after this picture is shown before it.
                self.drain(pictures);
                self.order.start(None);
                self.activate(slice.pps, pictures)?;
            }
            self.last_field = if second_field {
                None
            } else {
                parse_field(first, &self.active)
            };
            // Each frame of progressive video comes out at once or never.
            if self.active.frames_only {
                self.times.clear();
            }
            if !second_field {
                self.times.push_back(pts);
            }
        }
        self.feed(&with_start_codes(&units), pts, pictures)
    }

    fn finish(&mut self, pictures: &mut Vec<Picture>) {
        self.drain(pictures);
    }
}

fn check_supported(sps: &Sps) -> Result<(), DecodeError> {
    let problem = if sps.chroma_format == 3 {
        "4:4:4 colour"
    } else if sps.lossless {
        "lossless coding"
    } else if !matches!(sps.bit_depth, 8 | 10) {
        "this bit depth"
    } else {
        return Ok(());
    };
    Err(DecodeError(format!(
        "H.264 with {problem} is not supported"
    )))
}

fn with_start_codes(units: &[&[u8]]) -> Vec<u8> {
    let mut stream = Vec::with_capacity(units.iter().map(|unit| unit.len() + 4).sum());
    for unit in units {
        stream.extend_from_slice(&[0, 0, 0, 1]);
        stream.extend_from_slice(unit);
    }
    stream
}

fn from_fast(
    (width, height): (usize, usize),
    [y, u, v]: [Vec<u8>; 3],
    pts: Micros,
    sps: &Sps,
) -> Picture {
    let planes = [
        whole_plane(y, width),
        whole_plane(u, width / 2),
        whole_plane(v, width / 2),
    ];
    picture(
        width as u32,
        height as u32,
        planes,
        Subsampling::Yuv420,
        pts,
        sps,
    )
}

fn from_broad(frame: Frame, pts: Micros, sps: &Sps) -> Picture {
    let (width, height) = (frame.width as usize, frame.height as usize);
    let (across, down) = (
        frame.chroma_width() as usize,
        frame.chroma_height() as usize,
    );
    let subsampling = match frame.chroma_format {
        ChromaFormat::Yuv422 => Subsampling::Yuv422,
        _ => Subsampling::Yuv420,
    };
    let depth = u32::from(frame.bit_depth);
    let planes = if sps.chroma_format == 0 {
        // The decoder makes up colour planes, all of the same value.
        let y = if depth > 8 {
            narrow_plane(&frame.y, width * 2, width, height, depth, Transfer::Sdr)
        } else {
            whole_plane(frame.y, width)
        };
        [y, Plane::default(), Plane::default()]
    } else if depth > 8 {
        [
            narrow_plane(&frame.y, width * 2, width, height, depth, Transfer::Sdr),
            narrow_plane(&frame.u, across * 2, across, down, depth, Transfer::Sdr),
            narrow_plane(&frame.v, across * 2, across, down, depth, Transfer::Sdr),
        ]
    } else {
        [
            whole_plane(frame.y, width),
            whole_plane(frame.u, across),
            whole_plane(frame.v, across),
        ]
    };
    picture(frame.width, frame.height, planes, subsampling, pts, sps)
}

fn picture(
    width: u32,
    height: u32,
    planes: [Plane; 3],
    subsampling: Subsampling,
    pts: Micros,
    sps: &Sps,
) -> Picture {
    Picture {
        pts,
        width,
        height,
        planes,
        subsampling,
        matrix: matrix_from_code(sps.matrix, height),
        full_range: sps.full_range,
        look: Look::default(),
    }
}

/// Puts pictures in the order to show them. Pictures are decoded in another order when some are predicted from later
/// ones.
#[derive(Default)]
struct Order {
    /// How many pictures to hold back.
    depth: usize,
    /// More than `depth` for a file that needs more than it says.
    needed_depth: usize,
    waiting: Vec<Picture>,
    /// Pictures before this are predicted from a part that was not decoded.
    start: Option<Micros>,
    last_shown: Option<Micros>,
}

impl Order {
    fn start(&mut self, at: Option<Micros>) {
        self.start = at;
        self.last_shown = None;
    }

    fn push(&mut self, picture: Picture, pictures: &mut Vec<Picture>) {
        if self.start.is_some_and(|start| picture.pts < start) {
            return;
        }
        if self.last_shown.is_some_and(|last| picture.pts < last) {
            log::debug!("a picture came too late to be shown");
            self.needed_depth = (self.depth.max(self.needed_depth) + 1).min(16);
            return;
        }
        self.waiting.push(picture);
        while self.waiting.len() > self.depth.max(self.needed_depth) {
            self.show_next(pictures);
        }
    }

    fn show_next(&mut self, pictures: &mut Vec<Picture>) {
        let next = (0..self.waiting.len()).min_by_key(|&index| self.waiting[index].pts);
        if let Some(index) = next {
            let picture = self.waiting.remove(index);
            self.last_shown = Some(picture.pts);
            pictures.push(picture);
        }
    }

    fn drain(&mut self, pictures: &mut Vec<Picture>) {
        while !self.waiting.is_empty() {
            self.show_next(pictures);
        }
    }
}
