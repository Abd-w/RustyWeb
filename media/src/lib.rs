//! Plays audio and video files. Everything here is Rust: no C or C++ library, and no system codec.
//!
//! This crate knows nothing about Servo, so it builds and tests in seconds. `src/media.rs` in the browser connects
//! the two.

use std::sync::Arc;

pub mod audio;
pub mod container;
pub mod mse;
pub mod player;
pub mod stream;
pub mod video;

/// A time or a length on the media timeline, in microseconds. Times can be negative before edits are applied.
pub type Micros = i64;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Codec {
    H264,
    Vp8,
    Vp9,
    Av1,
    Aac,
    Mp3,
    Opus,
    Vorbis,
    Flac,
    /// Uncompressed sound, interleaved.
    Pcm(PcmFormat),
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum PcmFormat {
    U8,
    S16Le,
    S16Be,
    S24Le,
    S24Be,
    S32Le,
    S32Be,
    F32Le,
    F32Be,
    F64Le,
    ALaw,
    MuLaw,
}

impl Codec {
    pub fn is_video(self) -> bool {
        matches!(self, Self::H264 | Self::Vp8 | Self::Vp9 | Self::Av1)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    /// The number of the track in its file. `Packet::track` refers to it.
    pub id: u32,
    pub codec: Codec,
    /// What the decoder needs before the first packet, without any box or element header around it:
    /// - H.264: the `avcC` record. Packets hold NAL units with length prefixes, as in MP4 and Matroska.
    /// - AV1: the `av1C` record, which may be empty.
    /// - AAC: the AudioSpecificConfig.
    /// - Opus: the `OpusHead` packet, in its Ogg form also when the file is an MP4.
    /// - Vorbis: the three header packets, laced as Matroska does it.
    /// - FLAC: the 34 bytes of STREAMINFO.
    /// - all others: empty.
    pub setup: Vec<u8>,
    /// The size in pixels to show the picture at, after cropping and the pixel aspect ratio. 0 for sound.
    pub width: u32,
    pub height: u32,
    /// 0 for video, or when only the decoder can tell.
    pub sample_rate: u32,
    pub channels: u32,
}

/// One compressed picture, or one compressed piece of sound.
#[derive(Clone, Debug, PartialEq)]
pub struct Packet {
    pub track: u32,
    /// When to show it. The first picture or sound that should be presented is at 0 or later.
    pub pts: Micros,
    /// When to decode it. Never goes down within a track, until a seek.
    pub dts: Micros,
    /// 0 when the file does not say.
    pub duration: Micros,
    /// Decoding can start here.
    pub keyframe: bool,
    pub data: Vec<u8>,
    /// Set when the decoder must be set up anew for this packet, because a stream switched to another quality.
    pub new_track: Option<Arc<Track>>,
}
