//! The player of one `<video>` or `<audio>` element.

use std::ops::Range;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use malloc_size_of::{MallocSizeOf, MallocSizeOfOps};
use rustyweb_media::Micros;
use rustyweb_media::live::{LivePlayer, Track};
use rustyweb_media::mse::{MediaSourceBuffers, to_micros, to_seconds};
use rustyweb_media::player::{Info, Input, Listener, Playback, Player as Engine, Speaker};
use rustyweb_media::stream::{Fetcher, Flow, Stream};
use rustyweb_media::video::{Picture, to_bgra};
use servo_base::generic_channel::{self, GenericCallback};
use servo_media::player::audio::AudioRenderer;
use servo_media::player::media_source::MediaSourceBackend;
use servo_media::player::metadata::Metadata;
use servo_media::player::video::{Buffer, VideoFrame, VideoFrameData, VideoFrameRenderer};
use servo_media::player::{PlaybackState, Player, PlayerError, PlayerEvent, SeekLock};
use servo_media::streams::live::track;
use servo_media::streams::registry::MediaStreamId;
use servo_media::{MediaInstance, MediaInstanceError};

use super::source_buffers::SourceBuffers;
use super::lock;

pub struct PagePlayer {
    id: usize,
    engine: Arc<Engine>,
    input: PageInput,
    /// Bytes from the network, unless the page uses Media Source Extensions.
    stream: Stream,
    events: GenericCallback<PlayerEvent>,
    settings: Mutex<Settings>,
    video: Option<Arc<Mutex<dyn VideoFrameRenderer>>>,
    /// Takes the place of the engine when the page shows a camera or a call.
    live: Mutex<Option<Live>>,
}

struct Live {
    player: LivePlayer,
    tracks: Vec<(MediaStreamId, Arc<Track>)>,
}

struct Settings {
    /// Servo holds back the data until it was asked for it the first time.
    was_asked: bool,
    muted: bool,
    /// Whether the page turned off the track with the sound.
    is_track_off: bool,
}

impl PagePlayer {
    pub fn new(
        id: usize,
        events: GenericCallback<PlayerEvent>,
        video: Option<Arc<Mutex<dyn VideoFrameRenderer>>>,
        audio: Option<Arc<Mutex<dyn AudioRenderer>>>,
    ) -> Self {
        let stream = Stream::new(Box::new(Download(events.clone())));
        let input = PageInput::new(stream.clone());
        let speaker = match audio {
            // The page takes the sound for Web Audio, and plays it from there.
            Some(renderer) => Speaker::Tap(Box::new(move |samples| tap(&renderer, samples))),
            None => Speaker::System {
                app_name: super::APP_NAME.into(),
            },
        };
        let listener = PageListener {
            events: events.clone(),
            video: video.clone(),
        };
        Self {
            id,
            engine: Arc::new(Engine::new(Box::new(input.clone()), speaker, listener)),
            input,
            stream,
            events,
            settings: Mutex::new(Settings {
                was_asked: false,
                muted: false,
                is_track_off: false,
            }),
            video,
            live: Mutex::default(),
        }
    }

    fn change_settings(&self, change: impl FnOnce(&mut Settings)) {
        let mut settings = lock(&self.settings);
        change(&mut settings);
        let muted = settings.muted || settings.is_track_off;
        self.engine.set_muted(muted);
        self.with_live(|live| live.set_muted(muted));
    }

    /// Does nothing for a file.
    fn with_live(&self, act: impl FnOnce(&LivePlayer)) {
        if let Some(live) = &*lock(&self.live) {
            act(&live.player);
        }
    }

    fn start_live(&self) -> LivePlayer {
        let listener = PageListener {
            events: self.events.clone(),
            video: self.video.clone(),
        };
        let player = LivePlayer::new(super::APP_NAME, listener);
        let settings = lock(&self.settings);
        player.set_muted(settings.muted || settings.is_track_off);
        player.set_volume(self.engine.volume());
        if !self.engine.is_paused() {
            player.play();
        }
        self.engine.close();
        player
    }

    fn duration(&self) -> Option<f64> {
        self.engine.info()?.duration.map(to_seconds)
    }
}

fn tap(renderer: &Mutex<dyn AudioRenderer>, samples: &[f32]) {
    let mut renderer = lock(renderer);
    for channel in 0..2 {
        let samples: Vec<f32> = samples.iter().skip(channel).step_by(2).copied().collect();
        renderer.render(Box::new(samples), 1 << channel);
    }
}

impl MallocSizeOf for PagePlayer {
    fn size_of(&self, _: &mut MallocSizeOfOps) -> usize {
        0
    }
}

impl MediaInstance for PagePlayer {
    fn get_id(&self) -> usize {
        self.id
    }

    fn mute(&self, muted: bool) -> Result<(), MediaInstanceError> {
        self.engine.set_tab_muted(muted);
        self.with_live(|live| live.set_tab_muted(muted));
        Ok(())
    }

    fn suspend(&self) -> Result<(), MediaInstanceError> {
        self.engine.set_suspended(true);
        self.with_live(|live| live.set_suspended(true));
        Ok(())
    }

    fn resume(&self) -> Result<(), MediaInstanceError> {
        self.engine.set_suspended(false);
        self.with_live(|live| live.set_suspended(false));
        Ok(())
    }
}

impl Player for PagePlayer {
    fn play(&self) -> Result<(), PlayerError> {
        self.stream.set_played(true);
        self.engine.play();
        self.with_live(LivePlayer::play);
        Ok(())
    }

    fn pause(&self) -> Result<(), PlayerError> {
        self.engine.pause();
        self.with_live(LivePlayer::pause);
        Ok(())
    }

    fn paused(&self) -> bool {
        match &*lock(&self.live) {
            Some(live) => live.player.is_paused(),
            None => self.engine.is_paused(),
        }
    }

    fn can_resume(&self) -> bool {
        true
    }

    fn stop(&self) -> Result<(), PlayerError> {
        self.engine.close();
        *lock(&self.live) = None;
        Ok(())
    }

    fn seek(&self, time: f64) -> Result<(), PlayerError> {
        self.engine.seek(to_micros(time));
        Ok(())
    }

    fn seekable(&self) -> Vec<Range<f64>> {
        self.duration()
            .map(|duration| 0.0..duration)
            .into_iter()
            .collect()
    }

    fn set_mute(&self, muted: bool) -> Result<(), PlayerError> {
        self.change_settings(|settings| settings.muted = muted);
        Ok(())
    }

    fn muted(&self) -> bool {
        lock(&self.settings).muted
    }

    fn set_volume(&self, volume: f64) -> Result<(), PlayerError> {
        self.engine.set_volume(volume);
        self.with_live(|live| live.set_volume(volume));
        Ok(())
    }

    fn volume(&self) -> f64 {
        self.engine.volume()
    }

    fn set_input_size(&self, size: u64) -> Result<(), PlayerError> {
        self.stream.set_len(size);
        Ok(())
    }

    fn set_seekable(&self, seekable: bool) -> Result<(), PlayerError> {
        self.stream.set_can_jump(seekable);
        // Servo calls this when the first response has come.
        let was_asked = std::mem::replace(&mut lock(&self.settings).was_asked, true);
        if !was_asked {
            let _ = self.events.send(PlayerEvent::NeedData);
        }
        Ok(())
    }

    fn set_download_buffering_enabled(&self, _: bool) -> Result<(), PlayerError> {
        Ok(())
    }

    fn set_playback_rate(&self, rate: f64) -> Result<(), PlayerError> {
        self.engine.set_speed(rate);
        Ok(())
    }

    fn playback_rate(&self) -> f64 {
        self.engine.speed()
    }

    fn push_data(&self, data: Vec<u8>) -> Result<(), PlayerError> {
        match self.stream.push(&data) {
            Flow::More => Ok(()),
            // Servo stops the download then, without an error for the page.
            Flow::Enough => Err(PlayerError::EnoughData),
        }
    }

    fn end_of_stream(&self) -> Result<(), PlayerError> {
        self.stream.end();
        Ok(())
    }

    fn buffered(&self) -> Vec<Range<f64>> {
        // Which byte belongs to which time is only known in the demuxer, so this takes the average.
        let duration = self.duration().unwrap_or(0.0);
        self.stream
            .buffered()
            .into_iter()
            .map(|range| range.start * duration..range.end * duration)
            .collect()
    }

    /// Can be called again for more tracks at any time.
    fn set_stream(&self, id: &MediaStreamId, _: bool) -> Result<(), PlayerError> {
        let track = track(id).ok_or(PlayerError::SetStreamFailed)?;
        let mut live = lock(&self.live);
        let live = live.get_or_insert_with(|| Live {
            player: self.start_live(),
            tracks: Vec::new(),
        });
        if live.tracks.iter().all(|(other, _)| other != id) {
            live.player.add(track.clone());
            live.tracks.push((*id, track));
        }
        Ok(())
    }

    fn remove_stream(&self, id: &MediaStreamId) {
        if let Some(live) = &mut *lock(&self.live) {
            for (_, track) in live.tracks.extract_if(.., |(other, _)| other == id) {
                live.player.remove(&track);
            }
        }
    }

    fn render_use_gl(&self) -> bool {
        false
    }

    fn set_audio_track(&self, index: i32, enabled: bool) -> Result<(), PlayerError> {
        if index != 0 {
            return Err(PlayerError::SetTrackFailed);
        }
        self.change_settings(|settings| settings.is_track_off = !enabled);
        Ok(())
    }

    fn set_video_track(&self, index: i32, _: bool) -> Result<(), PlayerError> {
        if index == 0 {
            Ok(())
        } else {
            Err(PlayerError::SetTrackFailed)
        }
    }

    fn media_source(&self) -> Result<Arc<dyn MediaSourceBackend>, PlayerError> {
        let buffers = MediaSourceBuffers::new();
        self.input.use_media_source(buffers.clone());
        Ok(Arc::new(SourceBuffers {
            buffers,
            player: self.engine.clone(),
        }))
    }
}

/// A file from the network at first. The page can change it to a media source before any data came.
#[derive(Clone)]
struct PageInput(Arc<Mutex<Source>>);

#[derive(Clone)]
enum Source {
    File(Stream),
    MediaSource(MediaSourceBuffers),
}

impl PageInput {
    fn new(stream: Stream) -> Self {
        Self(Arc::new(Mutex::new(Source::File(stream))))
    }

    fn use_media_source(&self, buffers: MediaSourceBuffers) {
        let old = std::mem::replace(&mut *lock(&self.0), Source::MediaSource(buffers));
        // The reader waits for the file. This wakes it up, and it opens the input again.
        if let Source::File(stream) = old {
            stream.interrupt();
        }
    }

    fn get(&self) -> Box<dyn Input> {
        match lock(&self.0).clone() {
            Source::File(stream) => Box::new(stream),
            Source::MediaSource(buffers) => Box::new(buffers),
        }
    }
}

impl Input for PageInput {
    fn open(&self) -> std::io::Result<Box<dyn rustyweb_media::container::Demuxer>> {
        self.get().open()
    }

    fn interrupt(&self) {
        self.get().interrupt();
    }

    fn resume(&self) {
        self.get().resume();
    }

    fn close(&self) {
        self.get().close();
    }

    fn reserve(&self) -> Micros {
        self.get().reserve()
    }
}

/// Asks the element to download from another place.
struct Download(GenericCallback<PlayerEvent>);

impl Fetcher for Download {
    fn restart(&self, offset: u64, switched: &mut dyn FnMut()) -> bool {
        let Some((lock_channel, answers)) = generic_channel::channel() else {
            return false;
        };
        let event = PlayerEvent::SeekData(offset, SeekLock { lock_channel });
        if self.0.send(event).is_err() {
            return false;
        }
        // When the element is gone, so is the sender, and this fails.
        let Ok((is_started, done)) = answers.recv() else {
            return false;
        };
        if is_started {
            switched();
        }
        // The element waits for this before it passes on new data.
        let _ = done.send(());
        is_started && self.0.send(PlayerEvent::NeedData).is_ok()
    }
}

struct PageListener {
    events: GenericCallback<PlayerEvent>,
    video: Option<Arc<Mutex<dyn VideoFrameRenderer>>>,
}

impl PageListener {
    fn send(&self, event: PlayerEvent) {
        if let Err(error) = self.events.send(event) {
            log::debug!("the page of a player is gone: {error:?}");
        }
    }
}

impl Listener for PageListener {
    fn opened(&mut self, info: &Info) {
        let name = |track: &Option<rustyweb_media::Track>| {
            track
                .iter()
                .map(|track| format!("{:?}", track.codec))
                .collect()
        };
        let micros = |time: Micros| Duration::from_micros(time.max(0) as u64);
        self.send(PlayerEvent::MetadataUpdated(Metadata {
            duration: info.duration.map(micros),
            width: info.video.as_ref().map_or(0, |track| track.width),
            height: info.video.as_ref().map_or(0, |track| track.height),
            format: String::new(),
            is_seekable: info.duration.is_some(),
            video_tracks: name(&info.video),
            audio_tracks: name(&info.audio),
            is_live: info.duration.is_none(),
            title: None,
        }));
    }

    fn picture(&mut self, picture: Picture) {
        let Some(renderer) = &self.video else {
            return;
        };
        let mut pixels = Vec::new();
        to_bgra(&picture, &mut pixels);
        let (width, height) = picture.shown_size();
        let buffer = Arc::new(Pixels(Arc::new(pixels)));
        let frame = VideoFrame::new(width as i32, height as i32, buffer);
        if let Some(frame) = frame {
            lock(renderer).render(frame);
            self.send(PlayerEvent::VideoFrameUpdated);
        }
    }

    fn position(&mut self, time: Micros) {
        self.send(PlayerEvent::PositionChanged(to_seconds(time)));
    }

    fn playback(&mut self, playback: Playback) {
        self.send(PlayerEvent::StateChanged(match playback {
            Playback::Paused => PlaybackState::Paused,
            Playback::Playing => PlaybackState::Playing,
            Playback::Buffering => PlaybackState::Buffering,
        }));
    }

    fn sought(&mut self, time: Micros) {
        self.send(PlayerEvent::SeekDone(to_seconds(time)));
    }

    fn duration(&mut self, duration: Micros) {
        let duration = Duration::from_micros(duration.max(0) as u64);
        self.send(PlayerEvent::DurationChanged(Some(duration)));
    }

    fn ended(&mut self) {
        self.send(PlayerEvent::EndOfStream);
    }

    fn failed(&mut self, message: &str) {
        self.send(PlayerEvent::Error(message.into()));
    }
}

struct Pixels(Arc<Vec<u8>>);

impl MallocSizeOf for Pixels {
    fn size_of(&self, _: &mut MallocSizeOfOps) -> usize {
        self.0.len()
    }
}

impl Buffer for Pixels {
    fn to_vec(&self) -> Option<VideoFrameData> {
        Some(VideoFrameData::Raw(self.0.clone()))
    }
}
