//! Turns compressed video into pictures.

use std::fmt;
use std::sync::Arc;

use crate::{Codec, Look, Micros, Track};

mod av1;
mod bits;
mod contain;
mod convert;
mod h264;
mod h264_headers;
mod light;
mod planes;
mod vp8;
mod vp9;

pub use convert::to_bgra;

/// The largest picture to decode. All codecs allow much more, which a small file could use to fill the memory.
pub(crate) const MAX_PIXELS: u64 = 4096 * 4096;

/// A decoded picture, with full-size brightness and separate colour planes.
#[derive(Clone, Debug)]
pub struct Picture {
    pub pts: Micros,
    /// The size of the visible part, in pixels. The planes hold nothing else.
    pub width: u32,
    pub height: u32,
    /// Y, U and V. Greyscale pictures have empty U and V planes.
    pub planes: [Plane; 3],
    pub subsampling: Subsampling,
    /// Matrix and range, for the conversion to RGB.
    pub matrix: Matrix,
    pub full_range: bool,
    pub look: Look,
}

impl Picture {
    /// The size after the turn, which is that of the pixels from `to_bgra`.
    pub fn shown_size(&self) -> (u32, u32) {
        self.look.turn.apply((self.width, self.height))
    }
}

#[derive(Clone, Debug, Default)]
pub struct Plane {
    /// 8 bits per sample. Deeper video is reduced to 8 bits by the decoder.
    pub data: Vec<u8>,
    pub stride: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Subsampling {
    Yuv420,
    Yuv422,
    Yuv444,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Matrix {
    Bt601,
    Bt709,
    Bt2020,
    /// The planes are G, B and R.
    Identity,
}

#[derive(Debug)]
pub struct DecodeError(pub String);

impl fmt::Display for DecodeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for DecodeError {}

pub trait VideoDecoder: Send {
    /// Decodes one packet and adds the pictures that are ready to `pictures`, in the order to show them. After an
    /// error the decoder can continue with the next packet.
    fn decode(
        &mut self,
        data: &[u8],
        pts: Micros,
        pictures: &mut Vec<Picture>,
    ) -> Result<(), DecodeError>;

    /// Adds the pictures that the decoder still holds back, at the end of the video.
    fn finish(&mut self, pictures: &mut Vec<Picture>);

    /// Forgets everything except the setup, before decoding goes on at another keyframe.
    fn reset(&mut self);
}

/// Makes a decoder for a video track. Fails when the track says that it needs something that no decoder here can do.
pub fn open(track: &Track) -> Result<Box<dyn VideoDecoder>, DecodeError> {
    let look = track.look;
    let decoder = match track.codec {
        Codec::H264 => {
            let setup = Arc::new(h264::Setup::parse(&track.setup)?);
            let packets = setup.clone();
            contain::Contained::new(
                look,
                move || Ok(Box::new(h264::H264::new(setup.clone())?)),
                move |packet| packets.starts(packet),
            )
        }
        Codec::Vp8 => contain::Contained::new(look, || Ok(Box::new(vp8::Vp8::new())), vp8::starts),
        Codec::Vp9 => contain::Contained::new(
            look,
            move || Ok(Box::new(vp9::Vp9::new(look.transfer))),
            vp9::starts,
        ),
        Codec::Av1 => {
            let setup = track.setup.clone();
            contain::Contained::new(
                look,
                move || Ok(Box::new(av1::Av1::new(&setup)?)),
                av1::starts,
            )
        }
        codec => return Err(DecodeError(format!("{codec:?} is not a video codec"))),
    }?;
    Ok(Box::new(decoder))
}

fn check_size(width: u64, height: u64) -> Result<(), DecodeError> {
    if width.saturating_mul(height) > MAX_PIXELS {
        return Err(DecodeError(format!(
            "pictures of {width} by {height} are too large"
        )));
    }
    Ok(())
}

/// How many threads to decode with. More than this hardly help at the sizes that are watched.
fn threads() -> usize {
    std::thread::available_parallelism()
        .map_or(1, |count| count.get())
        .min(8)
}

/// The matrix for a code of ITU-T H.273, which H.264 and AV1 use.
fn matrix_from_code(code: u32, height: u32) -> Matrix {
    match code {
        0 => Matrix::Identity,
        1 => Matrix::Bt709,
        4..=6 => Matrix::Bt601,
        9 | 10 => Matrix::Bt2020,
        // Most files do not say it. Browsers then go by the size, because high definition came with BT.709.
        _ if height < 720 => Matrix::Bt601,
        _ => Matrix::Bt709,
    }
}
