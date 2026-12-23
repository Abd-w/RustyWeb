//! Connects Servo to the player in `rustyweb-media`, so that pages can play sound and video.

pub mod formats;
mod player;
mod source_buffers;
mod streams;
mod web_audio;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use servo_base::generic_channel::GenericCallback;
use servo_media::audio::context::{AudioContext, AudioContextOptions};
use servo_media::audio::decoder::AudioDecoder;
use servo_media::audio::sink::AudioSinkError;
use servo_media::audio::{AudioBackend, AudioStreamReader};
use servo_media::player::audio::AudioRenderer;
use servo_media::player::context::PlayerGLContext;
use servo_media::player::video::VideoFrameRenderer;
use servo_media::player::{Player, PlayerEvent, StreamType};
use servo_media::streams::capture::MediaTrackConstraintSet;
use servo_media::streams::device_monitor::MediaDeviceMonitor;
use servo_media::streams::registry::MediaStreamId;
use servo_media::streams::{MediaOutput, MediaSocket, MediaStreamType};
use servo_media::webrtc::{WebRtcController, WebRtcSignaller};
use servo_media::{
    Backend, BackendMsg, ClientContextId, MediaInstance, ServoMedia, SupportsMediaType,
};
use servo_media_dummy::DummyBackend;

use self::player::PagePlayer;

/// What the sound settings of the system show.
const APP_NAME: &str = "RustyWeb";

/// Makes this the player for all pages. Servo sets its own when it starts, but the first one stays.
pub fn install() {
    ServoMedia::init_with_backend(|| Box::new(RustBackend::new()));
    // Setting it happens in another thread, and this waits for it.
    ServoMedia::get();
}

struct RustBackend {
    /// Calls do not work yet.
    calls: DummyBackend,
    /// Everything that a page plays, so that it stops with its page.
    playing: Mutex<Vec<(ClientContextId, Playing)>>,
    /// Web Audio reports here when it ends. Nobody has to know, because `playing` holds weak references.
    ended: Arc<Mutex<Sender<BackendMsg>>>,
}

enum Playing {
    Element(Weak<Mutex<PagePlayer>>),
    Context(Weak<Mutex<AudioContext>>),
}

impl Playing {
    fn is_gone(&self) -> bool {
        match self {
            Self::Element(player) => player.strong_count() == 0,
            Self::Context(context) => context.strong_count() == 0,
        }
    }
}

fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl RustBackend {
    fn new() -> Self {
        Self {
            calls: DummyBackend,
            playing: Mutex::default(),
            ended: Arc::new(Mutex::new(channel().0)),
        }
    }

    fn remember(&self, id: &ClientContextId, new: Playing) {
        let mut playing = lock(&self.playing);
        playing.retain(|(_, playing)| !playing.is_gone());
        playing.push((*id, new));
    }

    fn for_page(&self, id: &ClientContextId, act: impl Fn(&dyn MediaInstance)) {
        for (_, playing) in lock(&self.playing).iter().filter(|(page, _)| page == id) {
            match playing {
                Playing::Element(player) => {
                    if let Some(player) = player.upgrade() {
                        act(&*lock(&player));
                    }
                }
                Playing::Context(context) => {
                    if let Some(context) = context.upgrade() {
                        act(&*lock(&context));
                    }
                }
            }
        }
    }
}

fn next_id() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

impl Backend for RustBackend {
    fn create_player(
        &self,
        id: &ClientContextId,
        _: StreamType,
        events: GenericCallback<PlayerEvent>,
        video: Option<Arc<Mutex<dyn VideoFrameRenderer>>>,
        audio: Option<Arc<Mutex<dyn AudioRenderer>>>,
        _: Box<dyn PlayerGLContext>,
    ) -> Arc<Mutex<dyn Player>> {
        let player = Arc::new(Mutex::new(PagePlayer::new(next_id(), events, video, audio)));
        self.remember(id, Playing::Element(Arc::downgrade(&player)));
        player
    }

    fn create_audio_context(
        &self,
        id: &ClientContextId,
        options: AudioContextOptions,
    ) -> Result<Arc<Mutex<AudioContext>>, AudioSinkError> {
        let context = AudioContext::new::<Self>(next_id(), id, self.ended.clone(), options)?;
        let context = Arc::new(Mutex::new(context));
        self.remember(id, Playing::Context(Arc::downgrade(&context)));
        Ok(context)
    }

    fn can_play_type(&self, media_type: &str) -> SupportsMediaType {
        formats::can_play(media_type)
    }

    fn mute(&self, id: &ClientContextId, muted: bool) {
        self.for_page(id, |instance| {
            let _ = instance.mute(muted);
        });
    }

    fn suspend(&self, id: &ClientContextId) {
        self.for_page(id, |instance| {
            let _ = instance.suspend();
        });
    }

    fn resume(&self, id: &ClientContextId) {
        self.for_page(id, |instance| {
            let _ = instance.resume();
        });
    }

    fn create_audiostream(&self) -> MediaStreamId {
        self.calls.create_audiostream()
    }

    fn create_videostream(&self) -> MediaStreamId {
        self.calls.create_videostream()
    }

    fn create_stream_output(&self) -> Box<dyn MediaOutput> {
        self.calls.create_stream_output()
    }

    fn create_stream_and_socket(
        &self,
        kind: MediaStreamType,
    ) -> (Box<dyn MediaSocket>, MediaStreamId) {
        if kind == MediaStreamType::Video {
            return self.calls.create_stream_and_socket(kind);
        }
        let (socket, id) = streams::Socket::new();
        (Box::new(socket), id)
    }

    fn create_audioinput_stream(&self, set: MediaTrackConstraintSet) -> Option<MediaStreamId> {
        streams::open_microphone(&set)
    }

    fn create_videoinput_stream(&self, set: MediaTrackConstraintSet) -> Option<MediaStreamId> {
        streams::open_camera(&set)
    }

    fn create_webrtc(&self, signaller: Box<dyn WebRtcSignaller>) -> WebRtcController {
        self.calls.create_webrtc(signaller)
    }

    fn get_device_monitor(&self) -> Box<dyn MediaDeviceMonitor> {
        Box::new(streams::Devices)
    }

    /// For tests.
    fn set_capture_mocking(&self, yes: bool) {
        rustyweb_media::live::use_fake_devices(yes);
    }
}

impl AudioBackend for RustBackend {
    type Sink = web_audio::Sink;

    fn make_decoder() -> Box<dyn AudioDecoder> {
        Box::new(web_audio::Decoder)
    }

    fn make_sink() -> Result<Self::Sink, AudioSinkError> {
        Ok(web_audio::Sink::default())
    }

    fn make_streamreader(
        id: MediaStreamId,
        sample_rate: f32,
    ) -> Result<Box<dyn AudioStreamReader + Send>, AudioSinkError> {
        // A track without sound here, such as one that a call would have made, is silent.
        match streams::Reader::new(&id, sample_rate) {
            Some(reader) => Ok(Box::new(reader)),
            None => DummyBackend::make_streamreader(id, sample_rate),
        }
    }
}
