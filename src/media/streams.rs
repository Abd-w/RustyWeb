//! Cameras and microphones for pages.

use std::any::Any;
use std::sync::Arc;

use malloc_size_of::{MallocSizeOf, MallocSizeOfOps};
use rustyweb_media::audio::Sound;
use rustyweb_media::live::{self, CameraWish, Cleaning, Device, Feed, Kind, Piece, Track, now};
use servo_media::audio::AudioStreamReader;
use servo_media::audio::block::{Block, FRAMES_PER_BLOCK_USIZE};
use servo_media::streams::MediaSocket;
use servo_media::streams::capture::{Constrain, MediaTrackConstraintSet};
use servo_media::streams::device_monitor::{MediaDeviceInfo, MediaDeviceKind, MediaDeviceMonitor};
use servo_media::streams::live::{LiveStream, track};
use servo_media::streams::registry::MediaStreamId;

use super::APP_NAME;

/// Waits until the camera works, so it must not be called in the thread of a page.
pub fn open_camera(wanted: &MediaTrackConstraintSet) -> Option<MediaStreamId> {
    let size = |wish: &Option<_>| wish.as_ref().and_then(Constrain::target);
    let wish = CameraWish {
        id: wanted.device_id.clone(),
        width: size(&wanted.width),
        height: size(&wanted.height),
        rate: wanted.frame_rate.as_ref().and_then(Constrain::target),
    };
    remember(live::open_camera(&wish))
}

pub fn open_microphone(wanted: &MediaTrackConstraintSet) -> Option<MediaStreamId> {
    // Pages that do not say anything expect all of it.
    let wants = |wish: &Option<Constrain<bool>>| {
        let wish = wish.as_ref().and_then(Constrain::target);
        wish.unwrap_or(true)
    };
    let cleaning = Cleaning {
        removes_echo: wants(&wanted.echo_cancellation),
        removes_noise: wants(&wanted.noise_suppression),
        adjusts_gain: wants(&wanted.auto_gain_control),
    };
    let id = wanted.device_id.as_deref();
    remember(live::open_microphone(APP_NAME, id, cleaning))
}

fn remember(opened: Result<Track, live::DeviceError>) -> Option<MediaStreamId> {
    match opened {
        Ok(track) => Some(LiveStream::register(track)),
        Err(error) => {
            log::warn!("a page could not use a device: {error}");
            None
        }
    }
}

pub struct Devices;

impl MediaDeviceMonitor for Devices {
    fn enumerate_devices(&self) -> Option<Vec<MediaDeviceInfo>> {
        let describe = |kind| {
            move |device: Device| MediaDeviceInfo {
                device_id: device.id,
                kind,
                label: device.name,
            }
        };
        let microphones = live::microphones(APP_NAME).into_iter();
        let cameras = live::cameras().into_iter();
        Some(
            microphones
                .map(describe(MediaDeviceKind::AudioInput))
                .chain(cameras.map(describe(MediaDeviceKind::VideoInput)))
                .collect(),
        )
    }
}

/// Sound that Web Audio makes for a track, instead of for the speakers.
pub struct Socket(Feed);

impl Socket {
    /// The place where the sound goes in, and the track that has it.
    pub fn new() -> (Self, MediaStreamId) {
        let (feed, track) = live::feed(Kind::Sound, "");
        (Self(feed), LiveStream::register(track))
    }

    pub fn feed(&self) -> Feed {
        self.0.clone()
    }
}

impl MallocSizeOf for Socket {
    fn size_of(&self, _: &mut MallocSizeOfOps) -> usize {
        0
    }
}

impl MediaSocket for Socket {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Sends what `Sink` gets to a track.
pub fn send(feed: &Feed, sample_rate: u32, samples: Vec<f32>) {
    feed.send(Piece::Sound(Arc::new(Sound {
        pts: now(),
        sample_rate,
        channels: 2,
        samples,
    })));
}

/// The sound of a track for Web Audio.
pub struct Reader(live::Reader);

impl Reader {
    pub fn new(id: &MediaStreamId, sample_rate: f32) -> Option<Self> {
        Some(Self(live::Reader::new(track(id)?, sample_rate as u32)))
    }
}

impl AudioStreamReader for Reader {
    fn pull(&self) -> Block {
        let mut frames = [0.0; FRAMES_PER_BLOCK_USIZE * 2];
        self.0.read(&mut frames);
        let channel = |channel| frames.iter().skip(channel).step_by(2).copied();
        Block::for_vec(channel(0).chain(channel(1)).collect())
    }

    fn start(&self) {}

    fn stop(&self) {}
}
