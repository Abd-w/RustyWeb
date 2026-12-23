//! Cameras and microphones for pages.

use std::any::Any;
use std::sync::{Arc, Mutex};

use malloc_size_of::{MallocSizeOf, MallocSizeOfOps};
use rustyweb_media::audio::Sound;
use rustyweb_media::live::{self, CameraWish, Device, Feed, Kind, Piece, Track, now};
use servo_media::audio::AudioStreamReader;
use servo_media::audio::block::{Block, FRAMES_PER_BLOCK_USIZE};
use servo_media::streams::capture::{Constrain, MediaTrackConstraintSet};
use servo_media::streams::device_monitor::{MediaDeviceInfo, MediaDeviceKind, MediaDeviceMonitor};
use servo_media::streams::registry::{MediaStreamId, get_stream, register_stream};
use servo_media::streams::{MediaSocket, MediaStream, MediaStreamType, StreamSettings};

use super::{APP_NAME, lock};

/// What Servo knows a track by.
struct PageStream(Arc<Track>);

impl PageStream {
    fn register(track: Track) -> MediaStreamId {
        register_stream(Arc::new(Mutex::new(Self(Arc::new(track)))))
    }
}

/// Returns nothing for a stream that was not made here, such as one of a canvas.
pub fn track(id: &MediaStreamId) -> Option<Arc<Track>> {
    let stream = get_stream(id)?;
    let stream = lock(&stream);
    let PageStream(track) = stream.as_any().downcast_ref()?;
    Some(track.clone())
}

impl MediaStream for PageStream {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_mut_any(&mut self) -> &mut dyn Any {
        self
    }

    fn set_id(&mut self, _: MediaStreamId) {}

    fn ty(&self) -> MediaStreamType {
        match self.0.kind() {
            Kind::Picture => MediaStreamType::Video,
            Kind::Sound => MediaStreamType::Audio,
        }
    }

    fn label(&self) -> String {
        self.0.label().into()
    }

    fn is_enabled(&self) -> bool {
        self.0.is_enabled()
    }

    fn set_enabled(&mut self, enabled: bool) {
        self.0.set_enabled(enabled);
    }

    fn stop(&mut self) {
        self.0.stop();
    }

    fn has_ended(&self) -> bool {
        self.0.has_ended()
    }

    fn on_ended(&self, callback: Box<dyn FnOnce() + Send>) {
        self.0.on_end(callback);
    }

    fn split(&self) -> Option<Arc<Mutex<dyn MediaStream>>> {
        Some(Arc::new(Mutex::new(Self(Arc::new(self.0.split())))))
    }

    fn settings(&self) -> StreamSettings {
        match self.0.kind() {
            Kind::Picture => {
                let size = match self.0.newest() {
                    Some(Piece::Picture(picture)) => Some(picture.shown_size()),
                    _ => None,
                };
                StreamSettings {
                    width: size.map(|(width, _)| width),
                    height: size.map(|(_, height)| height),
                    frame_rate: self.0.rate(),
                    ..StreamSettings::default()
                }
            }
            Kind::Sound => StreamSettings {
                sample_rate: Some(live::RATE),
                channels: Some(1),
                ..StreamSettings::default()
            },
        }
    }
}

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
    remember(live::open_microphone(APP_NAME, wanted.device_id.as_deref()))
}

fn remember(opened: Result<Track, live::DeviceError>) -> Option<MediaStreamId> {
    match opened {
        Ok(track) => Some(PageStream::register(track)),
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
        (Self(feed), PageStream::register(track))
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
