//! Compresses the pictures and the sound that go to the other side.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use opus_pure::{Application, OpusEncoder};
use vp8_encoder::{Encoder, EncoderConfig, scale_i420};

use crate::Micros;
use crate::audio::{Resampler, Sound};
use crate::live::{Kind, Listening, Piece, Track, lock, now};
use crate::video::{Picture, Plane, Subsampling};

const SOUND_RATE: u32 = 48_000;
/// 20 ms.
const SOUND_FRAME: usize = 960;
/// When the sound was away for longer than this, its time jumps ahead.
const LARGEST_GAP: i64 = SOUND_RATE as i64 / 10;

const PICTURE_RATE: u32 = 30;
/// A picture that comes a bit early still counts as the next one.
const LEAST_INTERVAL: Micros = 1_000_000 / (PICTURE_RATE as Micros + 5);
/// The sizes to send, as parts of eight of the full width and height.
const SCALES: [u32; 5] = [8, 6, 4, 3, 2];
/// Smaller is not sent, however slow the network is.
const LEAST_HEIGHT: u32 = 90;
/// The size changes only after this many pictures, because each change needs a large picture.
const PICTURES_TO_JUDGE: u32 = 60;

/// Something to send, with its time in the clock of the format: 90 kHz for pictures and 48 kHz for sound.
pub struct Coded {
    pub time: u64,
    /// When it was seen or heard.
    pub made: Instant,
    pub data: Vec<u8>,
}

pub type Out = Arc<dyn Fn(Coded) + Send + Sync>;

#[derive(Default)]
pub struct Counts {
    pub width: AtomicU32,
    pub height: AtomicU32,
    pub pictures: AtomicU64,
}

/// Sends a track until it is dropped.
pub struct Sending {
    control: Arc<Control>,
    _listening: Listening,
}

struct Control {
    /// Bits per second.
    rate: AtomicU32,
    needs_keyframe: AtomicBool,
    is_over: AtomicBool,
    /// Only the newest picture, so that a slow computer does not fall behind.
    picture: Mutex<Option<Arc<Picture>>>,
    came: Condvar,
}

impl Sending {
    pub fn new(track: &Track, rate: u32, counts: Arc<Counts>, out: Out) -> Self {
        let control = Arc::new(Control {
            rate: AtomicU32::new(rate),
            needs_keyframe: AtomicBool::new(true),
            is_over: AtomicBool::new(false),
            picture: Mutex::default(),
            came: Condvar::new(),
        });
        let listening = match track.kind() {
            Kind::Picture => {
                let own = control.clone();
                std::thread::Builder::new()
                    .name("call pictures".into())
                    .spawn(move || own.send_pictures(&counts, &out))
                    .expect("the system can start a thread");
                let own = control.clone();
                let show = move |picture: &Arc<Picture>| {
                    *lock(&own.picture) = Some(picture.clone());
                    own.came.notify_one();
                };
                // A drawing that does not change would never come.
                if let Some(Piece::Picture(picture)) = track.newest() {
                    show(&picture);
                }
                track.listen(Box::new(move |piece| {
                    if let Piece::Picture(picture) = piece {
                        show(picture);
                    }
                }))
            }
            Kind::Sound => {
                let mut coder = SoundCoder::default();
                track.listen(Box::new(move |piece| {
                    if let Piece::Sound(sound) = piece {
                        coder.code(sound, &out);
                    }
                }))
            }
        };
        Self {
            control,
            _listening: listening,
        }
    }

    pub fn set_rate(&self, rate: u32) {
        self.control.rate.store(rate, Ordering::Relaxed);
    }

    /// The other side lost something, and needs a picture that stands for itself.
    pub fn send_keyframe(&self) {
        self.control.needs_keyframe.store(true, Ordering::Relaxed);
        self.control.came.notify_one();
    }
}

impl Drop for Sending {
    fn drop(&mut self) {
        self.control.is_over.store(true, Ordering::Relaxed);
        self.control.came.notify_one();
    }
}

impl Control {
    fn send_pictures(&self, counts: &Counts, out: &Out) {
        let mut coder = PictureCoder::default();
        let mut last: Option<Arc<Picture>> = None;
        let mut last_time = now() - 1_000_000;
        loop {
            let mut waiting = lock(&self.picture);
            let picture = loop {
                if self.is_over.load(Ordering::Relaxed) {
                    return;
                }
                if let Some(picture) = waiting.take() {
                    break picture;
                }
                // A still picture has to be sent again to those who missed it.
                if self.needs_keyframe.load(Ordering::Relaxed)
                    && let Some(last) = &last
                    && now() - last_time > 200_000
                {
                    break last.clone();
                }
                let (guard, _) = self
                    .came
                    .wait_timeout(waiting, Duration::from_millis(100))
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                waiting = guard;
            };
            drop(waiting);
            let time = now();
            if time - last_time < LEAST_INTERVAL {
                continue;
            }
            last_time = time;
            let made = Instant::now();
            let is_key = self.needs_keyframe.swap(false, Ordering::Relaxed);
            let rate = self.rate.load(Ordering::Relaxed);
            match coder.code(&picture, rate, is_key) {
                Ok(Some(data)) => {
                    counts.width.store(coder.size.0, Ordering::Relaxed);
                    counts.height.store(coder.size.1, Ordering::Relaxed);
                    counts.pictures.fetch_add(1, Ordering::Relaxed);
                    out(Coded {
                        time: time as u64 * 9 / 100,
                        made,
                        data,
                    });
                }
                // It was left out, to stay within the rate.
                Ok(None) if is_key => self.needs_keyframe.store(true, Ordering::Relaxed),
                Ok(None) => {}
                Err(error) => log::warn!("A picture was not sent: {error}"),
            }
            last = Some(picture);
        }
    }
}

/// The most that is worth to send for a picture of this height, in bits per second.
pub fn wanted_rate(height: u32) -> u32 {
    match height {
        0..=180 => 200_000,
        181..=360 => 700_000,
        361..=480 => 1_200_000,
        481..=720 => 2_200_000,
        _ => 3_500_000,
    }
}

#[derive(Default)]
struct PictureCoder {
    encoder: Option<Encoder>,
    /// The size that comes in and the size that goes out.
    source: (u32, u32),
    size: (u32, u32),
    /// An index into `SCALES`.
    scale: usize,
    rate: u32,
    pictures: u32,
    spent: Duration,
    /// After it was too slow for a size, that size is not tried again.
    fastest_scale: usize,
    full: Vec<u8>,
    scaled: Vec<u8>,
}

impl PictureCoder {
    fn code(
        &mut self,
        picture: &Picture,
        rate: u32,
        is_key: bool,
    ) -> Result<Option<Vec<u8>>, vp8_encoder::EncodeError> {
        let start = Instant::now();
        let source = (picture.width, picture.height);
        if self.source != source {
            self.source = source;
            self.encoder = None;
            self.fastest_scale = 0;
            self.scale = scale_for(source, rate);
        }
        if self.pictures >= PICTURES_TO_JUDGE {
            self.judge(rate);
        }
        let part = SCALES[self.scale];
        // Even sizes, because the colours have half of them.
        let scaled = |length: u32| (length * part / 8).max(2) & !1;
        let size = if part == 8 {
            source
        } else {
            (scaled(source.0), scaled(source.1))
        };
        if self.encoder.is_none() || self.size != size {
            let config = EncoderConfig::new(size.0, size.1, PICTURE_RATE, rate);
            self.encoder = Some(Encoder::new(config)?);
            self.size = size;
            self.rate = rate;
            self.pictures = 0;
            self.spent = Duration::ZERO;
        }
        let encoder = self.encoder.as_mut().expect("it was just made");
        if self.rate != rate {
            self.rate = rate;
            encoder.set_rates(rate, PICTURE_RATE);
        }
        self.full.clear();
        write_i420(picture, &mut self.full);
        let mut input = vp8_encoder::Picture::from_i420(&self.full, source.0, source.1)
            .ok_or(vp8_encoder::EncodeError::InvalidPicture)?;
        if size != source {
            self.scaled.clear();
            scale_i420(&input, size.0, size.1, &mut self.scaled);
            input = vp8_encoder::Picture::from_i420(&self.scaled, size.0, size.1)
                .ok_or(vp8_encoder::EncodeError::InvalidPicture)?;
        }
        let coded = encoder.encode(&input, is_key)?;
        self.pictures += 1;
        self.spent += start.elapsed();
        Ok(coded.map(|coded| coded.data))
    }

    /// Changes the size when this computer is too slow for it, or when the network carries another one.
    fn judge(&mut self, rate: u32) {
        let spent = self.spent / self.pictures;
        self.pictures = 0;
        self.spent = Duration::ZERO;
        // It must also have time for the rest of the page.
        if spent > Duration::from_millis(700) / PICTURE_RATE && self.can_shrink() {
            self.scale += 1;
            self.fastest_scale = self.scale;
            return;
        }
        let fitting = scale_for(self.source, rate).max(self.fastest_scale);
        if fitting > self.scale {
            self.scale = fitting;
        } else if fitting < self.scale {
            // Only when there is some room, or it would go back and forth.
            let larger = scale_for(self.source, rate / 4 * 3).max(self.fastest_scale);
            self.scale = self.scale.min(larger);
        }
    }

    fn can_shrink(&self) -> bool {
        SCALES
            .get(self.scale + 1)
            .is_some_and(|part| self.source.1 * part / 8 >= LEAST_HEIGHT)
    }
}

/// The largest size that looks good with so few bits.
fn scale_for((_, height): (u32, u32), rate: u32) -> usize {
    let mut best = 0;
    for (index, part) in SCALES.iter().enumerate() {
        let height = height * part / 8;
        if index > 0 && height < LEAST_HEIGHT {
            break;
        }
        best = index;
        if wanted_rate(height) / 5 * 2 <= rate {
            break;
        }
    }
    best
}

/// Writes brightness and colours one after another, with a quarter of the colours and in the limited range, which is
/// what VP8 knows.
fn write_i420(picture: &Picture, out: &mut Vec<u8>) {
    let (width, height) = (picture.width as usize, picture.height as usize);
    let (half_width, half_height) = (width.div_ceil(2), height.div_ceil(2));
    let narrow = |value: u8, range: u32| (u32::from(value) * range + 127) / 255 + 16;
    let [y, u, v] = &picture.planes;
    for row in 0..height {
        let row = &y.data[row * y.stride..][..width];
        if picture.full_range {
            out.extend(row.iter().map(|&value| narrow(value, 219) as u8));
        } else {
            out.extend(row);
        }
    }
    // How many samples there are for one that goes out.
    let (across, down) = match picture.subsampling {
        Subsampling::Yuv420 => (1, 1),
        Subsampling::Yuv422 => (1, 2),
        Subsampling::Yuv444 => (2, 2),
    };
    let source = (
        if across == 1 { half_width } else { width },
        if down == 1 { half_height } else { height },
    );
    for plane in [u, v] {
        if plane.data.is_empty() {
            out.extend(std::iter::repeat_n(128, half_width * half_height));
            continue;
        }
        let start = out.len();
        shrink(
            plane,
            source,
            (across, down),
            (half_width, half_height),
            out,
        );
        if picture.full_range {
            for value in &mut out[start..] {
                *value = narrow(*value, 224) as u8;
            }
        }
    }
}

fn shrink(
    plane: &Plane,
    source: (usize, usize),
    (across, down): (usize, usize),
    (width, height): (usize, usize),
    out: &mut Vec<u8>,
) {
    for row in 0..height {
        let line = |offset: usize| {
            let row = (row * down + offset).min(source.1 - 1);
            &plane.data[row * plane.stride..][..source.0]
        };
        let (first, second) = (line(0), line(down - 1));
        if across == 1 {
            let pairs = first.iter().zip(second);
            out.extend(pairs.map(|(&a, &b)| a.midpoint(b)));
            continue;
        }
        out.extend((0..width).map(|column| {
            let (left, right) = (column * 2, (column * 2 + 1).min(source.0 - 1));
            let sum = [first[left], first[right], second[left], second[right]];
            (sum.iter()
                .map(|&value| u32::from(value))
                .sum::<u32>()
                .div_ceil(4))
            .min(255) as u8
        }));
    }
}

#[derive(Default)]
struct SoundCoder {
    encoder: Option<(OpusEncoder, Resampler, usize)>,
    waiting: Vec<f32>,
    /// The time of the first waiting sample, in samples.
    time: Option<i64>,
}

impl SoundCoder {
    fn code(&mut self, sound: &Sound, out: &Out) {
        let channels = sound.channels.clamp(1, 2) as usize;
        if self
            .encoder
            .as_ref()
            .is_none_or(|(_, _, old)| *old != channels)
        {
            // Music comes with two channels. One channel is a microphone.
            let (application, rate) = if channels == 1 {
                (Application::Voip, 40_000)
            } else {
                (Application::Audio, 96_000)
            };
            let mut encoder = match OpusEncoder::new(SOUND_RATE as i32, channels, application) {
                Ok(encoder) => encoder,
                Err(error) => return log::warn!("The sound was not sent: {error}"),
            };
            encoder.bitrate_bps = rate;
            encoder.use_inband_fec = true;
            encoder.packet_loss_perc = 5;
            let resampler = Resampler::new(SOUND_RATE, channels as u32);
            self.encoder = Some((encoder, resampler, channels));
            self.waiting.clear();
        }
        let (encoder, resampler, _) = self.encoder.as_mut().expect("it was just made");
        self.waiting.extend(resampler.process(sound).samples);
        let clock =
            now() * i64::from(SOUND_RATE) / 1_000_000 - (self.waiting.len() / channels) as i64;
        let time = self.time.get_or_insert(clock);
        if clock - *time > LARGEST_GAP {
            *time = clock;
        }
        let mut packet = [0; 1500];
        let length = SOUND_FRAME * channels;
        let mut done = 0;
        for frame in self.waiting.chunks_exact(length) {
            done += length;
            match encoder.encode(frame, SOUND_FRAME, &mut packet) {
                Ok(size) => out(Coded {
                    time: (*time).max(0) as u64,
                    made: Instant::now(),
                    data: packet[..size].to_vec(),
                }),
                Err(error) => log::warn!("The sound was not sent: {error}"),
            }
            *time += SOUND_FRAME as i64;
        }
        self.waiting.drain(..done);
    }
}
