//! Finds the cameras and microphones, and opens them.

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, Mutex, Weak};
use std::time::Duration;

use super::clean::Cleaning;
#[cfg(target_os = "linux")]
use super::clean::{Cleaner, Played};
use super::in_use::Use;
use super::{Feed, Kind, Piece, Shared, Track, feed_of, lock, now, pattern};
use crate::audio::{self, Sound};

/// What sound from microphones is like.
pub const RATE: u32 = 48_000;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Device {
    pub id: String,
    /// For people.
    pub name: String,
}

/// A camera can need a few seconds to wake up.
const FIRST_PICTURE: Duration = Duration::from_secs(8);

/// What a page asks for. The camera does what comes closest.
#[derive(Clone, Debug, Default)]
pub struct CameraWish {
    pub id: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    /// Pictures per second.
    pub rate: Option<f64>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DeviceError {
    /// There is none, or not the one that was asked for.
    NotFound,
    /// It is there but does not work, mostly because another program uses it.
    Failed(String),
}

impl fmt::Display for DeviceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound => formatter.write_str("there is no such device"),
            Self::Failed(reason) => formatter.write_str(reason),
        }
    }
}

impl std::error::Error for DeviceError {}

static USE_FAKES: AtomicBool = AtomicBool::new(false);

/// For tests on machines without a camera: pretends that there is one, and a microphone that hears a tone.
pub fn use_fake_devices(yes: bool) {
    USE_FAKES.store(yes, Ordering::SeqCst);
}

fn fakes() -> bool {
    USE_FAKES.load(Ordering::SeqCst)
}

fn fake(id: &str, name: &str) -> Device {
    Device {
        id: id.into(),
        name: name.into(),
    }
}

/// A pretended camera that another program uses all the time.
const BUSY: &str = "busy";

pub fn cameras() -> Vec<Device> {
    if fakes() {
        return vec![fake(BUSY, "Test camera"), fake("fake", "Test camera")];
    }
    #[cfg(target_os = "linux")]
    return super::camera::list();
    #[cfg(not(target_os = "linux"))]
    Vec::new()
}

/// The first is the one that the user chose in the system's settings.
pub fn microphones(app_name: &str) -> Vec<Device> {
    if fakes() {
        return vec![fake("fake", "Test microphone")];
    }
    #[cfg(target_os = "linux")]
    match audio::microphones(app_name) {
        Ok(found) => {
            let found = found.into_iter();
            return found
                .map(|audio::Microphone { id, name }| Device { id, name })
                .collect();
        }
        Err(error) => log::debug!("{error}"),
    }
    let _ = app_name;
    Vec::new()
}

/// A camera can only be used once, so all pages share it. Nothing here keeps it going.
static OPEN: LazyLock<Mutex<HashMap<String, Weak<Shared>>>> = LazyLock::new(Mutex::default);

/// Waits for the first picture, which can take seconds.
pub fn open_camera(wish: &CameraWish) -> Result<Track, DeviceError> {
    let devices = cameras();
    let wanted = match &wish.id {
        Some(id) => devices
            .into_iter()
            .filter(|device| device.id == *id)
            .collect(),
        None => devices,
    };
    let mut result = Err(DeviceError::NotFound);
    for device in wanted {
        result = open_one_camera(&device, wish).and_then(|track| {
            // Some cameras can be opened but do not work. Pages also want to know the size at once.
            if track.wait_for_picture(FIRST_PICTURE) {
                Ok(track)
            } else {
                Err(DeviceError::Failed("the camera sends no pictures".into()))
            }
        });
        if result.is_ok() {
            break;
        }
    }
    result
}

fn open_one_camera(device: &Device, wish: &CameraWish) -> Result<Track, DeviceError> {
    // Locked until the camera is open, so that two pages that come at the same time share it.
    let mut open = lock(&OPEN);
    open.retain(|_, shared| shared.strong_count() > 0);
    if let Some(shared) = open.get(&device.id).and_then(Weak::upgrade)
        && !shared.has_ended.load(Ordering::SeqCst)
    {
        return Ok(Track::new(shared));
    }
    let (feed, track) = feed_of(Kind::Picture, device);
    if fakes() {
        if device.id == BUSY {
            return Err(DeviceError::Failed("another program uses it".into()));
        }
        let (width, height) = (wish.width.unwrap_or(640), wish.height.unwrap_or(480));
        let size = (width.clamp(16, 1920) & !1, height.clamp(16, 1080) & !1);
        let rate = wish.rate.unwrap_or(30.0).clamp(1.0, 60.0);
        feed.set_rate(rate);
        start("camera", feed.clone(), move |feed| {
            pattern::show(feed, size, rate);
        })?;
    } else {
        start_camera(device, wish, &feed)?;
    }
    feed.keep(Use::new(Kind::Picture));
    open.insert(device.id.clone(), feed.0);
    Ok(track)
}

#[cfg(target_os = "linux")]
fn start_camera(device: &Device, wish: &CameraWish, feed: &Feed) -> Result<(), DeviceError> {
    let open = || super::camera::Camera::open(device.id.as_ref(), wish);
    let mut camera = open();
    // A page that stops the camera and starts it again at once finds it still closing.
    for _ in 0..10 {
        let is_busy = |error: &std::io::Error| error.kind() == std::io::ErrorKind::ResourceBusy;
        if !camera.as_ref().is_err_and(is_busy) {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
        camera = open();
    }
    let camera =
        camera.map_err(|error| DeviceError::Failed(format!("cannot use the camera: {error}")))?;
    feed.set_rate(camera.rate);
    start("camera", feed.clone(), move |feed| camera.run(feed))
}

#[cfg(not(target_os = "linux"))]
fn start_camera(_: &Device, _: &CameraWish, _: &Feed) -> Result<(), DeviceError> {
    Err(DeviceError::NotFound)
}

fn start(
    name: &str,
    feed: Feed,
    run: impl FnOnce(&Feed) + Send + 'static,
) -> Result<(), DeviceError> {
    std::thread::Builder::new()
        .name(name.into())
        .spawn(move || run(&feed))
        .map(drop)
        .map_err(|error| DeviceError::Failed(error.to_string()))
}

/// The sound has one channel. Without an `id` it is the microphone that the user chose in the system's settings.
pub fn open_microphone(
    app_name: &str,
    id: Option<&str>,
    cleaning: Cleaning,
) -> Result<Track, DeviceError> {
    let devices = microphones(app_name);
    let device = match id {
        Some(id) => devices.iter().find(|device| device.id == id),
        None => devices.first(),
    };
    let device = device.ok_or(DeviceError::NotFound)?;
    let (feed, track) = feed_of(Kind::Sound, device);
    if fakes() {
        start("microphone", feed.clone(), pattern::beep)?;
    } else {
        start_microphone(app_name, id, cleaning, &feed)?;
    }
    feed.set_cleaning(cleaning);
    feed.keep(Use::new(Kind::Sound));
    Ok(track)
}

#[cfg(target_os = "linux")]
fn start_microphone(
    app_name: &str,
    id: Option<&str>,
    cleaning: Cleaning,
    feed: &Feed,
) -> Result<(), DeviceError> {
    let played = if cleaning.removes_echo {
        listen_to_speakers(app_name, feed)
    } else {
        None
    };
    let mut cleaner = Cleaner::new(cleaning, played);
    let own = feed.clone();
    let take = Box::new(move |samples: Option<&[f32]>| match samples {
        Some(samples) => {
            let samples = match &mut cleaner {
                Some(cleaner) => cleaner.clean(samples),
                None => samples.to_vec(),
            };
            if !samples.is_empty() {
                own.send(sound(samples));
            }
        }
        None => own.end(),
    });
    let input = audio::open_input(app_name, id, RATE, 1, take)
        .map_err(|error| DeviceError::Failed(error.to_string()))?;
    feed.keep(input);
    Ok(())
}

/// Everything that the speakers play, also of other programs, comes back through the microphone.
#[cfg(target_os = "linux")]
fn listen_to_speakers(app_name: &str, feed: &Feed) -> Option<Played> {
    let played = Played::default();
    let own = played.clone();
    let take = Box::new(move |samples: Option<&[f32]>| own.push(samples.unwrap_or_default()));
    match audio::open_input(app_name, Some("@DEFAULT_MONITOR@"), RATE, 1, take) {
        Ok(input) => {
            feed.keep(input);
            Some(played)
        }
        Err(error) => {
            log::warn!("No echo can be removed from the microphone: {error}");
            None
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn start_microphone(_: &str, _: Option<&str>, _: Cleaning, _: &Feed) -> Result<(), DeviceError> {
    Err(DeviceError::NotFound)
}

pub fn sound(samples: Vec<f32>) -> Piece {
    let length = samples.len() as i64 * 1_000_000 / i64::from(RATE);
    Piece::Sound(
        Sound {
            pts: now() - length,
            sample_rate: RATE,
            channels: 1,
            samples,
        }
        .into(),
    )
}

/// Waits for the next of the regular times. After a longer delay it goes on from there.
pub fn pace(next: &mut std::time::Instant, interval: Duration) {
    let time = std::time::Instant::now();
    if let Some(wait) = next.checked_duration_since(time) {
        std::thread::sleep(wait);
    } else if time - *next > Duration::from_millis(500) {
        *next = time;
    }
    *next += interval;
}
