//! AV1 with rav1d, the Rust port of dav1d, without its assembly. That makes it too slow for 1080p, so `isTypeSupported`
//! does not offer AV1 to streaming sites.

use rav1d::pixel::YUVRange;
use rav1d::{Decoder, PixelLayout, PlanarImageComponent, Rav1dError, Settings};

use super::contain::Engine;
use super::planes::{copy_plane, narrow_plane};
use super::{DecodeError, MAX_PIXELS, Picture, Plane, Subsampling, av1, matrix_from_code};
use crate::Micros;

pub(super) struct Av1(Decoder);

impl Av1 {
    pub(super) fn new(setup: &[u8]) -> Result<Self, DecodeError> {
        let mut settings = Settings::new();
        settings.set_n_threads(av1::threads() as u32);
        // Decoding several pictures at once is faster, but then its threads wait for each other forever when the
        // video is damaged.
        settings.set_max_frame_delay(1);
        settings.set_frame_size_limit(MAX_PIXELS as u32);
        settings.set_all_layers(false);
        let mut decoder = Self(Decoder::with_settings(&settings).map_err(describe)?);
        let header = av1::sequence_header(setup);
        if !header.is_empty() {
            decoder.decode(header, 0, &mut Vec::new())?;
        }
        Ok(decoder)
    }

    fn take_pictures(
        &mut self,
        pts: Micros,
        pictures: &mut Vec<Picture>,
    ) -> Result<(), DecodeError> {
        loop {
            match self.0.get_picture() {
                Ok(source) => pictures.push(picture(&source, pts)),
                Err(Rav1dError::TryAgain) => return Ok(()),
                Err(error) => return Err(describe(error)),
            }
        }
    }
}

fn describe(error: Rav1dError) -> DecodeError {
    DecodeError(format!("AV1: {error}"))
}

impl Engine for Av1 {
    fn decode(
        &mut self,
        data: &[u8],
        pts: Micros,
        pictures: &mut Vec<Picture>,
    ) -> Result<(), DecodeError> {
        let mut sent = self.0.send_data(data.into(), None, Some(pts), None);
        loop {
            let before = pictures.len();
            let taken = self.take_pictures(pts, pictures);
            match sent {
                Err(Rav1dError::TryAgain) => {
                    sent = self.0.send_pending_data();
                    // The rest of a packet that gives no more pictures would be tried forever.
                    if matches!(sent, Err(Rav1dError::TryAgain)) && pictures.len() == before {
                        return taken;
                    }
                }
                Err(error) => return Err(describe(error)),
                Ok(()) => return taken,
            }
        }
    }

    fn finish(&mut self, pictures: &mut Vec<Picture>) {
        let _ = self.take_pictures(0, pictures);
    }
}

fn picture(source: &rav1d::Picture, pts: Micros) -> Picture {
    let (width, height) = (source.width(), source.height());
    let (across, down) = match source.pixel_layout() {
        PixelLayout::I400 => (0, 0),
        PixelLayout::I420 => (width.div_ceil(2), height.div_ceil(2)),
        PixelLayout::I422 => (width.div_ceil(2), height),
        PixelLayout::I444 => (width, height),
    };
    let depth = source
        .bits_per_component()
        .map_or(8, |bits| u32::from(bits.0));
    let copy = |component, width: u32, height: u32| {
        if width == 0 {
            return Plane::default();
        }
        let data = source.plane(component);
        let stride = source.stride(component) as usize;
        if source.bit_depth() == 8 {
            copy_plane(data, stride, width as usize, height as usize)
        } else {
            narrow_plane(data, stride, width as usize, height as usize, depth)
        }
    };
    Picture {
        pts: source.timestamp().unwrap_or(pts),
        width,
        height,
        planes: [
            copy(PlanarImageComponent::Y, width, height),
            copy(PlanarImageComponent::U, across, down),
            copy(PlanarImageComponent::V, across, down),
        ],
        subsampling: match source.pixel_layout() {
            PixelLayout::I400 | PixelLayout::I420 => Subsampling::Yuv420,
            PixelLayout::I422 => Subsampling::Yuv422,
            PixelLayout::I444 => Subsampling::Yuv444,
        },
        matrix: matrix_from_code(source.matrix_coefficients() as u32, height),
        full_range: source.color_range() == YUVRange::Full,
    }
}
