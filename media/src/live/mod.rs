//! Pictures and sound that are made right now, by a camera, a microphone or somebody at the other end of a call.
//!
//! A `Feed` is where they come in, and a `Track` is what a page holds of it. Several tracks can share a feed, and each
//! can be turned off for itself. A device works only as long as there is a track that was not stopped.

#[cfg(target_os = "linux")]
mod camera;
mod clean;
mod devices;
mod in_use;
mod pattern;
mod player;
pub mod questions;
mod queue;

use std::any::Any;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant};

pub use clean::{Cleaner, Cleaning, Played};
pub use devices::{
    CameraWish, Device, DeviceError, RATE, cameras, microphones, open_camera, open_microphone,
    use_fake_devices,
};
pub use in_use::{InUse, in_use, on_use_change};
pub use player::LivePlayer;
pub use queue::Reader;

use crate::Micros;
use crate::audio::Sound;
use crate::video::{Picture, Plane};

#[derive(Clone)]
pub enum Piece {
    Picture(Arc<Picture>),
    Sound(Arc<Sound>),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Kind {
    Picture,
    Sound,
}

/// Gets every piece as it comes, in the thread that made it. It must be quick.
pub type Listener = Box<dyn FnMut(&Piece) + Send>;

type EndListener = Box<dyn FnOnce() + Send>;

struct Shared {
    kind: Kind,
    /// For people, such as the name of the camera.
    label: String,
    /// What the system knows the device by. Two can have the same name.
    device_id: String,
    listeners: Mutex<HashMap<u64, Entry>>,
    /// The newest picture, so that those who come later do not have to wait for the next one.
    newest: Mutex<Option<Piece>>,
    /// Pictures per second, when the device says it.
    rate: Mutex<Option<f64>>,
    /// What is done to the sound of a microphone.
    cleaning: Mutex<Option<Cleaning>>,
    has_ended: AtomicBool,
    end_listeners: Mutex<Vec<(Weak<Gate>, EndListener)>>,
    /// Keeps the device going.
    device: Mutex<Vec<Box<dyn Any + Send>>>,
}

struct Entry {
    gate: Arc<Gate>,
    /// It has a lock of its own, so that a slow one does not hold up others that come or go.
    listener: Arc<Mutex<Listener>>,
}

/// What a page did with one track.
struct Gate {
    is_enabled: AtomicBool,
    is_stopped: AtomicBool,
}

pub(crate) fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The time that all live pieces count in.
pub fn now() -> Micros {
    static START: LazyLock<Instant> = LazyLock::new(Instant::now);
    START.elapsed().as_micros() as Micros
}

/// The end that makes pictures or sound.
#[derive(Clone)]
pub struct Feed(Weak<Shared>);

/// Makes a feed with its first track.
pub fn feed(kind: Kind, label: &str) -> (Feed, Track) {
    feed_of(
        kind,
        &Device {
            id: String::new(),
            name: label.into(),
        },
    )
}

fn feed_of(kind: Kind, device: &Device) -> (Feed, Track) {
    let shared = Arc::new(Shared {
        kind,
        label: device.name.clone(),
        device_id: device.id.clone(),
        listeners: Mutex::default(),
        newest: Mutex::default(),
        rate: Mutex::default(),
        cleaning: Mutex::default(),
        has_ended: AtomicBool::new(false),
        end_listeners: Mutex::default(),
        device: Mutex::default(),
    });
    let feed = Feed(Arc::downgrade(&shared));
    (feed, Track::new(shared))
}

impl Feed {
    /// Hands a piece to everybody who listens. Returns false when there is no track any more.
    pub fn send(&self, piece: Piece) -> bool {
        let Some(shared) = self.0.upgrade() else {
            return false;
        };
        if matches!(piece, Piece::Picture(_)) {
            *lock(&shared.newest) = Some(piece.clone());
        }
        let listeners: Vec<_> = lock(&shared.listeners)
            .values()
            .map(|entry| (entry.gate.clone(), entry.listener.clone()))
            .collect();
        let mut nothing = None;
        for (gate, listener) in listeners {
            if gate.is_stopped.load(Ordering::Relaxed) {
                continue;
            }
            let piece = if gate.is_enabled.load(Ordering::Relaxed) {
                &piece
            } else {
                nothing.get_or_insert_with(|| blank(&piece))
            };
            lock(&listener)(piece);
        }
        true
    }

    pub fn is_wanted(&self) -> bool {
        self.0.strong_count() > 0
    }

    /// How many pictures per second come.
    pub fn set_rate(&self, rate: f64) {
        if let Some(shared) = self.0.upgrade() {
            *lock(&shared.rate) = Some(rate);
        }
    }

    /// What is done to the sound before it comes here.
    pub fn set_cleaning(&self, cleaning: Cleaning) {
        if let Some(shared) = self.0.upgrade() {
            *lock(&shared.cleaning) = Some(cleaning);
        }
    }

    /// Keeps something until the last track is gone.
    pub fn keep(&self, device: impl Any + Send) {
        if let Some(shared) = self.0.upgrade() {
            lock(&shared.device).push(Box::new(device));
        }
    }

    /// Nothing comes any more, because the camera was unplugged or the other side hung up.
    pub fn end(&self) {
        let Some(shared) = self.0.upgrade() else {
            return;
        };
        if shared.has_ended.swap(true, Ordering::SeqCst) {
            return;
        }
        let listeners = std::mem::take(&mut *lock(&shared.end_listeners));
        for (gate, listener) in listeners {
            let stopped = |gate: Arc<Gate>| gate.is_stopped.load(Ordering::Relaxed);
            // A page that stopped a track itself is not told.
            if !gate.upgrade().is_none_or(stopped) {
                listener();
            }
        }
    }
}

/// Black, or silent.
fn blank(piece: &Piece) -> Piece {
    match piece {
        Piece::Picture(picture) => {
            let fill = |plane: &Plane, value: u8| Plane {
                data: vec![value; plane.data.len()],
                stride: plane.stride,
            };
            let [y, u, v] = &picture.planes;
            let black = if picture.full_range { 0 } else { 16 };
            Piece::Picture(Arc::new(Picture {
                planes: [fill(y, black), fill(u, 128), fill(v, 128)],
                pts: picture.pts,
                width: picture.width,
                height: picture.height,
                subsampling: picture.subsampling,
                matrix: picture.matrix,
                full_range: picture.full_range,
                look: picture.look,
            }))
        }
        Piece::Sound(sound) => Piece::Sound(Arc::new(Sound {
            samples: vec![0.0; sound.samples.len()],
            ..**sound
        })),
    }
}

/// What a page holds. The device stops when all tracks of it are stopped or gone.
pub struct Track {
    shared: Mutex<Option<Arc<Shared>>>,
    gate: Arc<Gate>,
    kind: Kind,
    label: String,
    device_id: String,
}

impl Track {
    fn new(shared: Arc<Shared>) -> Self {
        Self {
            gate: Arc::new(Gate {
                is_enabled: AtomicBool::new(true),
                is_stopped: AtomicBool::new(false),
            }),
            kind: shared.kind,
            label: shared.label.clone(),
            device_id: shared.device_id.clone(),
            shared: Mutex::new(Some(shared)),
        }
    }

    pub fn kind(&self) -> Kind {
        self.kind
    }

    pub fn label(&self) -> &str {
        &self.label
    }

    /// Empty for what is not from a device.
    pub fn device_id(&self) -> &str {
        &self.device_id
    }

    pub fn is_enabled(&self) -> bool {
        self.gate.is_enabled.load(Ordering::Relaxed)
    }

    /// A track that is turned off goes on as black or silent, and can be turned on again.
    pub fn set_enabled(&self, is_enabled: bool) {
        self.gate.is_enabled.store(is_enabled, Ordering::Relaxed);
    }

    /// Whether nothing comes any more, by `stop` or because the source ended.
    pub fn has_ended(&self) -> bool {
        let shared = lock(&self.shared);
        shared
            .as_ref()
            .is_none_or(|shared| shared.has_ended.load(Ordering::SeqCst))
    }

    /// Ends this track for good.
    pub fn stop(&self) {
        self.gate.is_stopped.store(true, Ordering::Relaxed);
        let shared = lock(&self.shared).take();
        if let Some(shared) = &shared {
            lock(&shared.listeners).retain(|_, entry| !Arc::ptr_eq(&entry.gate, &self.gate));
            let own = Arc::as_ptr(&self.gate);
            let mut end_listeners = lock(&shared.end_listeners);
            // They are dropped after the lock, because they can hold anything.
            let (_dropped, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut *end_listeners)
                .into_iter()
                .partition(|(gate, _)| gate.as_ptr() == own);
            *end_listeners = kept;
            drop(end_listeners);
        }
    }

    /// Another track of the same source, with its own switch.
    pub fn split(&self) -> Self {
        let shared = lock(&self.shared).clone();
        Self {
            gate: Arc::new(Gate {
                is_enabled: AtomicBool::new(self.is_enabled()),
                is_stopped: AtomicBool::new(shared.is_none()),
            }),
            kind: self.kind,
            label: self.label.clone(),
            device_id: self.device_id.clone(),
            shared: Mutex::new(shared),
        }
    }

    /// The newest picture, if one came yet.
    pub fn newest(&self) -> Option<Piece> {
        let shared = lock(&self.shared).clone()?;
        let newest = lock(&shared.newest).clone()?;
        Some(if self.is_enabled() {
            newest
        } else {
            blank(&newest)
        })
    }

    /// How many pictures per second come, when the device says it.
    pub fn rate(&self) -> Option<f64> {
        *lock(&lock(&self.shared).as_ref()?.rate)
    }

    /// Only microphones have one.
    pub fn cleaning(&self) -> Option<Cleaning> {
        *lock(&lock(&self.shared).as_ref()?.cleaning)
    }

    /// Returns whether a picture came within this time.
    pub fn wait_for_picture(&self, most: Duration) -> bool {
        let (sender, receiver) = std::sync::mpsc::channel();
        let _listening = self.listen(Box::new(move |_| {
            let _ = sender.send(());
        }));
        self.newest().is_some() || receiver.recv_timeout(most).is_ok()
    }

    /// Calls the listener until the result is dropped. That does not keep the device going.
    pub fn listen(&self, listener: Listener) -> Listening {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let shared = lock(&self.shared).clone();
        if let Some(shared) = &shared {
            let entry = Entry {
                gate: self.gate.clone(),
                listener: Arc::new(Mutex::new(listener)),
            };
            lock(&shared.listeners).insert(id, entry);
        }
        Listening {
            shared: shared.as_ref().map(Arc::downgrade).unwrap_or_default(),
            id,
        }
    }

    /// Calls this once when the source ends, but not after `stop`.
    pub fn on_end(&self, listener: impl FnOnce() + Send + 'static) {
        let Some(shared) = lock(&self.shared).clone() else {
            return;
        };
        let mut listeners = lock(&shared.end_listeners);
        listeners.retain(|(gate, _)| gate.strong_count() > 0);
        if !shared.has_ended.load(Ordering::SeqCst) {
            listeners.push((Arc::downgrade(&self.gate), Box::new(listener)));
            return;
        }
        drop(listeners);
        listener();
    }
}

impl Drop for Track {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Somebody listens as long as this exists.
pub struct Listening {
    shared: Weak<Shared>,
    id: u64,
}

impl Drop for Listening {
    fn drop(&mut self) {
        if let Some(shared) = self.shared.upgrade() {
            lock(&shared.listeners).remove(&self.id);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::{Receiver, channel};

    use super::*;

    /// Gets the first sample of every piece.
    fn hear(track: &Track) -> (Receiver<f32>, Listening) {
        let (sender, receiver) = channel();
        let listening = track.listen(Box::new(move |piece| {
            if let Piece::Sound(sound) = piece {
                let _ = sender.send(sound.samples[0]);
            }
        }));
        (receiver, listening)
    }

    fn piece() -> Piece {
        devices::sound(vec![0.5; 4])
    }

    #[test]
    fn each_track_has_its_own_switch() {
        let (feed, first) = feed(Kind::Sound, "name");
        let second = first.split();
        assert_eq!(second.label(), "name");
        let (heard_first, _first) = hear(&first);
        let (heard_second, _second) = hear(&second);
        first.set_enabled(false);
        assert!(feed.send(piece()));
        assert_eq!(heard_first.try_recv(), Ok(0.0));
        assert_eq!(heard_second.try_recv(), Ok(0.5));
        first.set_enabled(true);
        second.stop();
        assert!(second.has_ended() && !first.has_ended());
        assert!(feed.send(piece()));
        assert_eq!(heard_first.try_recv(), Ok(0.5));
        assert!(heard_second.try_recv().is_err());
    }

    #[test]
    fn the_device_stops_with_the_last_track() {
        struct Device(std::sync::mpsc::Sender<()>);
        impl Drop for Device {
            fn drop(&mut self) {
                let _ = self.0.send(());
            }
        }
        let (sender, stopped) = channel();
        let (feed, first) = feed(Kind::Sound, "");
        feed.keep(Device(sender));
        let (_heard, _listening) = hear(&first);
        let second = first.split();
        first.stop();
        assert!(feed.is_wanted() && stopped.try_recv().is_err());
        drop(second);
        assert!(stopped.try_recv().is_ok());
        assert!(!feed.is_wanted() && !feed.send(piece()));
        assert!(first.split().has_ended());
    }

    #[test]
    fn only_tracks_that_still_play_are_told_about_the_end() {
        let (feed, first) = feed(Kind::Sound, "");
        let (second, third) = (first.split(), first.split());
        let (sender, ended) = channel();
        for (number, track) in [&first, &second, &third].into_iter().enumerate() {
            let sender = sender.clone();
            track.on_end(move || sender.send(number).unwrap());
        }
        first.stop();
        drop(third);
        feed.end();
        feed.end();
        assert_eq!(ended.try_iter().collect::<Vec<_>>(), [1]);
        assert!(second.has_ended());
        // Too late to hear about it later.
        second.on_end(move || sender.send(7).unwrap());
        assert_eq!(ended.try_iter().collect::<Vec<_>>(), [7]);
    }

    #[test]
    fn a_reader_gets_sound_at_its_own_rate() {
        let (feed, track) = feed(Kind::Sound, "");
        let reader = Reader::new(Arc::new(track), 24_000);
        let mut out = [1.0; 256];
        reader.read(&mut out);
        assert_eq!(out, [0.0; 256]);
        for _ in 0..10 {
            feed.send(devices::sound(vec![0.5; 480]));
        }
        reader.read(&mut out);
        reader.read(&mut out);
        assert!(
            out.iter().all(|sample| (sample - 0.5).abs() < 0.05),
            "{out:?}"
        );
        // Whoever does not read for a long time goes on with the newest.
        for _ in 0..1000 {
            feed.send(devices::sound(vec![0.25; 480]));
        }
        reader.read(&mut out);
        assert!(
            out.iter().all(|sample| (sample - 0.25).abs() < 0.05),
            "{out:?}"
        );
    }
}
