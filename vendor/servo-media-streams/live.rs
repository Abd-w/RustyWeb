//! RustyWeb's addition: the streams of cameras, microphones and calls.

use std::any::Any;
use std::sync::{Arc, Mutex, PoisonError};

use rustyweb_media::live::{self, Kind, Piece, Track};

use super::registry::{MediaStreamId, get_stream, register_stream};
use super::{MediaStream, MediaStreamType, StreamSettings};

/// What Servo knows a track by.
pub struct LiveStream(Arc<Track>);

impl LiveStream {
    pub fn register(track: Track) -> MediaStreamId {
        register_stream(Arc::new(Mutex::new(Self(Arc::new(track)))))
    }
}

/// Returns nothing for a stream of another kind, such as one of a canvas.
pub fn track(id: &MediaStreamId) -> Option<Arc<Track>> {
    let stream = get_stream(id)?;
    let stream = stream.lock().unwrap_or_else(PoisonError::into_inner);
    let LiveStream(track) = stream.as_any().downcast_ref()?;
    Some(track.clone())
}

impl MediaStream for LiveStream {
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

    fn device_id(&self) -> String {
        self.0.device_id().into()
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
            Kind::Sound => {
                let cleaning = self.0.cleaning();
                StreamSettings {
                    sample_rate: Some(live::RATE),
                    channels: Some(1),
                    echo_cancellation: cleaning.map(|cleaning| cleaning.removes_echo),
                    noise_suppression: cleaning.map(|cleaning| cleaning.removes_noise),
                    auto_gain_control: cleaning.map(|cleaning| cleaning.adjusts_gain),
                    ..StreamSettings::default()
                }
            }
        }
    }
}

