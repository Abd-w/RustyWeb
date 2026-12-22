use super::contain::Engine;
use super::planes::copy_plane;
use super::{DecodeError, MAX_PIXELS, Matrix, Picture, Subsampling};
use crate::{Look, Micros};

pub(super) struct Vp8(vp8_decoder::Decoder);

/// Whether the packet is a keyframe.
pub(super) fn starts(packet: &[u8]) -> bool {
    packet.first().is_some_and(|byte| byte & 1 == 0)
}

impl Vp8 {
    pub(super) fn new() -> Self {
        let mut decoder = vp8_decoder::Decoder::new();
        decoder.set_max_pixels(MAX_PIXELS);
        Self(decoder)
    }
}

impl Engine for Vp8 {
    fn decode(
        &mut self,
        data: &[u8],
        pts: Micros,
        pictures: &mut Vec<Picture>,
    ) -> Result<(), DecodeError> {
        let picture = match self.0.decode(data) {
            Ok(Some(picture)) => picture,
            // Some pictures are only there to predict others from. After an error, nothing can be shown before the
            // next keyframe.
            Ok(None) | Err(vp8_decoder::DecodeError::NeedKeyframe) => return Ok(()),
            Err(error) => return Err(DecodeError(error.to_string())),
        };
        let (width, height) = (picture.width as usize, picture.height as usize);
        let (across, down) = (width.div_ceil(2), height.div_ceil(2));
        pictures.push(Picture {
            pts,
            width: picture.width,
            height: picture.height,
            planes: [
                copy_plane(picture.y, picture.y_stride, width, height),
                copy_plane(picture.u, picture.uv_stride, across, down),
                copy_plane(picture.v, picture.uv_stride, across, down),
            ],
            subsampling: Subsampling::Yuv420,
            // VP8 has no other.
            matrix: Matrix::Bt601,
            full_range: false,
            look: Look::default(),
        });
        Ok(())
    }

    fn finish(&mut self, _pictures: &mut Vec<Picture>) {}
}
