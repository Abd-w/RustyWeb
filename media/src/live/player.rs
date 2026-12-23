//! Plays live tracks in an element of a page. Everything is shown as soon as it comes.

use std::sync::{Arc, Mutex, Weak};

use super::devices::RATE;
use super::queue::{CHANNELS, Queue};
use super::{Kind, Listening, Piece, Track, lock, now};
use crate::audio::{AudioOutput, open_output, open_silent};
use crate::player::{Info, Listener, Playback};
use crate::video::Picture;
use crate::{Codec, Look, Micros, Track as Description};

const POSITION_EVERY: Micros = 200_000;

/// Plays until it is dropped.
pub struct LivePlayer {
    shared: Arc<Shared>,
    tracks: Mutex<Vec<(Arc<Track>, Listening)>>,
    output: Mutex<Option<Box<dyn AudioOutput>>>,
    app_name: String,
}

struct Shared {
    state: Mutex<State>,
    /// Locked before `state`.
    listener: Mutex<Box<dyn Listener>>,
}

struct State {
    is_playing: bool,
    is_suspended: bool,
    /// Whether the page knows what comes here.
    is_open: bool,
    has_picture: bool,
    volume: f32,
    /// By the page and for the whole tab.
    muted: [bool; 2],
    queues: Vec<Weak<Mutex<Queue>>>,
    /// When it began, or would have begun without the pauses.
    start: Micros,
    paused_at: Option<Micros>,
    last_report: Micros,
}

impl LivePlayer {
    pub fn new(app_name: &str, listener: impl Listener + 'static) -> Self {
        let time = now();
        Self {
            shared: Arc::new(Shared {
                state: Mutex::new(State {
                    is_playing: false,
                    is_suspended: false,
                    is_open: false,
                    has_picture: false,
                    volume: 1.0,
                    muted: [false; 2],
                    queues: Vec::new(),
                    start: time,
                    paused_at: Some(time),
                    last_report: time,
                }),
                listener: Mutex::new(Box::new(listener)),
            }),
            tracks: Mutex::default(),
            output: Mutex::default(),
            app_name: app_name.into(),
        }
    }

    /// Adds a track. The page is told what there is with the first picture, or with the first sound if no picture is
    /// expected.
    pub fn add(&self, track: Arc<Track>) {
        let shared = Arc::downgrade(&self.shared);
        let listening = match track.kind() {
            Kind::Picture => {
                lock(&self.shared.state).has_picture = true;
                track.listen(Box::new(move |piece| {
                    if let (Some(shared), Piece::Picture(picture)) = (shared.upgrade(), piece) {
                        shared.picture(picture);
                    }
                }))
            }
            Kind::Sound => {
                let queue = Arc::new(Mutex::new(Queue::new(RATE)));
                lock(&self.shared.state).queues.push(Arc::downgrade(&queue));
                self.open_output();
                track.listen(Box::new(move |piece| {
                    if let (Some(shared), Piece::Sound(sound)) = (shared.upgrade(), piece) {
                        lock(&queue).push(sound);
                        shared.open_with_sound();
                        shared.report_position();
                    }
                }))
            }
        };
        let newest = track.newest();
        lock(&self.tracks).push((track, listening));
        if let Some(Piece::Picture(picture)) = newest {
            self.shared.picture(&picture);
        }
    }

    pub fn remove(&self, track: &Arc<Track>) {
        lock(&self.tracks).retain(|(other, _)| !Arc::ptr_eq(other, track));
    }

    fn open_output(&self) {
        let mut output = lock(&self.output);
        if output.is_some() {
            return;
        }
        let fill = || {
            let shared = self.shared.clone();
            Box::new(move |samples: &mut [f32]| shared.fill(samples))
        };
        let opened = open_output(&self.app_name, RATE, CHANNELS, fill()).or_else(|error| {
            log::warn!("{error}");
            open_silent(&self.app_name, RATE, CHANNELS, fill())
        });
        match opened {
            Ok(opened) => {
                opened.set_paused(!lock(&self.shared.state).is_running());
                *output = Some(opened);
            }
            Err(error) => log::warn!("{error}"),
        }
    }

    pub fn play(&self) {
        self.change(|state| {
            state.is_playing = true;
            if let Some(paused_at) = state.paused_at.take() {
                state.start += now() - paused_at;
            }
        });
        self.shared.report_playback();
        // A picture may have come while nothing was shown.
        let tracks = lock(&self.tracks);
        let newest = tracks.iter().find_map(|(track, _)| match track.newest() {
            Some(Piece::Picture(picture)) => Some(picture),
            _ => None,
        });
        drop(tracks);
        if let Some(picture) = newest {
            self.shared.picture(&picture);
        }
    }

    pub fn pause(&self) {
        self.change(|state| {
            state.is_playing = false;
            state.paused_at.get_or_insert_with(now);
        });
        self.shared.report_playback();
    }

    pub fn is_paused(&self) -> bool {
        !lock(&self.shared.state).is_playing
    }

    pub fn set_volume(&self, volume: f64) {
        self.change(|state| state.volume = volume.clamp(0.0, 1.0) as f32);
    }

    pub fn volume(&self) -> f64 {
        lock(&self.shared.state).volume.into()
    }

    pub fn set_muted(&self, muted: bool) {
        self.change(|state| state.muted[0] = muted);
    }

    pub fn set_tab_muted(&self, muted: bool) {
        self.change(|state| state.muted[1] = muted);
    }

    /// Stops without telling the page, for example while its tab sleeps.
    pub fn set_suspended(&self, is_suspended: bool) {
        self.change(|state| state.is_suspended = is_suspended);
    }

    fn change(&self, change: impl FnOnce(&mut State)) {
        let mut state = lock(&self.shared.state);
        change(&mut state);
        let is_running = state.is_running();
        drop(state);
        if let Some(output) = &*lock(&self.output) {
            output.set_paused(!is_running);
        }
    }
}

impl State {
    fn is_running(&self) -> bool {
        self.is_playing && !self.is_suspended
    }

    fn position(&self) -> Micros {
        self.paused_at.unwrap_or_else(now) - self.start
    }

    fn playback(&self) -> Playback {
        if self.is_playing {
            Playback::Playing
        } else {
            Playback::Paused
        }
    }
}

impl Shared {
    fn picture(&self, picture: &Arc<Picture>) {
        let mut listener = lock(&self.listener);
        let mut state = lock(&self.state);
        // Before it plays, one picture shows what is there. While it is paused, the last one stays.
        let is_first = !state.is_open;
        if !is_first && !state.is_running() {
            return;
        }
        state.is_open = true;
        let playback = state.playback();
        let has_sound = !state.queues.is_empty();
        drop(state);
        if is_first {
            listener.opened(&info(Some(picture.shown_size()), has_sound));
        }
        listener.picture(Picture::clone(picture));
        if is_first {
            listener.playback(playback);
        }
        drop(listener);
        self.report_position();
    }

    /// Without any picture, the page is told as soon as there is sound.
    fn open_with_sound(&self) {
        let mut listener = lock(&self.listener);
        let mut state = lock(&self.state);
        if state.is_open || state.has_picture {
            return;
        }
        state.is_open = true;
        let playback = state.playback();
        drop(state);
        listener.opened(&info(None, true));
        listener.playback(playback);
    }

    fn report_playback(&self) {
        let mut listener = lock(&self.listener);
        let state = lock(&self.state);
        if state.is_open {
            let playback = state.playback();
            drop(state);
            listener.playback(playback);
        }
    }

    fn report_position(&self) {
        let mut listener = lock(&self.listener);
        let mut state = lock(&self.state);
        let time = now();
        if state.is_open && state.is_running() && time - state.last_report >= POSITION_EVERY {
            state.last_report = time;
            let position = state.position();
            drop(state);
            listener.position(position);
        }
    }

    fn fill(&self, samples: &mut [f32]) {
        samples.fill(0.0);
        let mut state = lock(&self.state);
        state.queues.retain(|queue| queue.strong_count() > 0);
        let queues: Vec<_> = state.queues.iter().filter_map(Weak::upgrade).collect();
        let volume = if state.muted.contains(&true) {
            0.0
        } else {
            state.volume
        };
        drop(state);
        for queue in queues {
            lock(&queue).add_to(samples, volume);
        }
    }
}

fn info(size: Option<(u32, u32)>, has_sound: bool) -> Info {
    let track = |codec| Description {
        id: 1,
        codec,
        setup: Vec::new(),
        width: 0,
        height: 0,
        look: Look::default(),
        sample_rate: 0,
        channels: 0,
    };
    Info {
        duration: None,
        video: size.map(|(width, height)| Description {
            width,
            height,
            ..track(Codec::Vp8)
        }),
        audio: has_sound.then(|| track(Codec::Opus)),
    }
}
