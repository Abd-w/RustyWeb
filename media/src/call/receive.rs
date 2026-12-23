//! Turns what comes from the other side into pictures and sound again.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{Sender, channel};

use opuscule::{Channels, Decoder, SampleRate};

use crate::audio::Sound;
use crate::live::{Feed, Piece, now};
use crate::video::{self, VideoDecoder};
use crate::{Codec, Look, Track};

const SOUND_RATE: u32 = 48_000;
/// The longest packet, 120 ms with two channels.
const MOST_SAMPLES: usize = 5760 * 2;
/// More lost packets in a row than this become silence.
const MOST_GUESSED: u64 = 5;
/// With more pictures than this waiting, this computer is too slow, and goes on at the next one that stands for itself.
const MOST_WAITING: usize = 20;

pub struct Coded {
    pub codec: Codec,
    pub data: Arc<[u8]>,
    pub is_key: bool,
    /// Something before it was lost.
    pub has_gap: bool,
}

#[derive(Default)]
pub struct Counts {
    pub width: AtomicU32,
    pub height: AtomicU32,
    pub pictures: AtomicU64,
    waiting: AtomicUsize,
}

/// Decodes pictures in its own thread, until it is dropped.
pub struct Pictures {
    sender: Sender<Coded>,
    counts: Arc<Counts>,
}

impl Pictures {
    /// `ask` is called when only a new keyframe helps.
    pub fn new(feed: Feed, counts: Arc<Counts>, ask: impl Fn() + Send + 'static) -> Self {
        let (sender, receiver) = channel::<Coded>();
        let own = counts.clone();
        std::thread::Builder::new()
            .name("call video".into())
            .spawn(move || {
                let mut show = Show {
                    feed,
                    decoder: None,
                    codec: None,
                    parameters: Vec::new(),
                    waits_for_key: true,
                    counts: own,
                };
                for coded in receiver {
                    let waiting = show.counts.waiting.fetch_sub(1, Ordering::Relaxed);
                    if !show.show(coded, waiting > MOST_WAITING) {
                        ask();
                    }
                }
            })
            .expect("the system can start a thread");
        Self { sender, counts }
    }

    pub fn push(&self, coded: Coded) {
        self.counts.waiting.fetch_add(1, Ordering::Relaxed);
        let _ = self.sender.send(coded);
    }
}

struct Show {
    feed: Feed,
    decoder: Option<Box<dyn VideoDecoder>>,
    codec: Option<Codec>,
    /// Of H.264.
    parameters: Vec<Vec<u8>>,
    waits_for_key: bool,
    counts: Arc<Counts>,
}

impl Show {
    /// Returns false when a keyframe is needed.
    fn show(&mut self, coded: Coded, is_late: bool) -> bool {
        self.waits_for_key |= coded.has_gap || is_late;
        if self.waits_for_key && !coded.is_key {
            return false;
        }
        // Nobody looks. The next picture that is wanted has to stand for itself.
        if !self.feed.is_wanted() {
            self.waits_for_key = true;
            return true;
        }
        self.waits_for_key = false;
        if self.codec != Some(coded.codec) {
            self.codec = Some(coded.codec);
            self.decoder = None;
            self.parameters.clear();
        }
        let mut data = coded.data;
        if coded.codec == Codec::H264 {
            let units = split_units(&data);
            let parameters: Vec<_> = units
                .iter()
                .filter(|unit| matches!(unit[0] & 31, 7 | 8))
                .map(|unit| unit.to_vec())
                .collect();
            if coded.is_key && !parameters.is_empty() && parameters != self.parameters {
                self.parameters = parameters;
                self.decoder = None;
            }
            data = with_lengths(&units).into();
        }
        if self.decoder.is_none() {
            let setup = match coded.codec {
                Codec::H264 => avc_record(&self.parameters),
                _ => Vec::new(),
            };
            match video::open(&description(coded.codec, setup)) {
                Ok(decoder) => self.decoder = Some(decoder),
                Err(error) => {
                    log::warn!("The video of a call cannot be shown: {error}");
                    self.waits_for_key = true;
                    return false;
                }
            }
        }
        let decoder = self.decoder.as_mut().expect("it was just opened");
        let mut pictures = Vec::new();
        let result = decoder.decode(&data, now(), &mut pictures);
        for picture in pictures {
            self.counts.width.store(picture.width, Ordering::Relaxed);
            self.counts.height.store(picture.height, Ordering::Relaxed);
            self.counts.pictures.fetch_add(1, Ordering::Relaxed);
            self.feed.send(Piece::Picture(Arc::new(picture)));
        }
        if let Err(error) = result {
            log::debug!("A picture of a call is broken: {error}");
            self.waits_for_key = true;
            return false;
        }
        true
    }
}

fn description(codec: Codec, setup: Vec<u8>) -> Track {
    Track {
        id: 1,
        codec,
        setup,
        width: 0,
        height: 0,
        look: Look::default(),
        sample_rate: 0,
        channels: 0,
    }
}

/// Finds the units between the start codes 0 0 1.
fn split_units(data: &[u8]) -> Vec<&[u8]> {
    let mut units = Vec::new();
    let mut start = None;
    let mut index = 0;
    while index + 3 <= data.len() {
        if data[index..].starts_with(&[0, 0, 1]) {
            if let Some(start) = start {
                units.push(&data[start..index]);
            }
            index += 3;
            start = Some(index);
        } else {
            index += 1;
        }
    }
    units.extend(start.map(|start| &data[start..]));
    for unit in &mut units {
        // A longer start code, or filling.
        while let [rest @ .., 0] = unit {
            *unit = rest;
        }
    }
    units.retain(|unit| !unit.is_empty());
    units
}

/// The form that files have, with a length of four bytes before each unit.
fn with_lengths(units: &[&[u8]]) -> Vec<u8> {
    units
        .iter()
        .flat_map(|unit| {
            (unit.len() as u32)
                .to_be_bytes()
                .into_iter()
                .chain(unit.iter().copied())
        })
        .collect()
}

fn avc_record(parameters: &[Vec<u8>]) -> Vec<u8> {
    let of_kind = |kind| parameters.iter().filter(move |unit| unit[0] & 31 == kind);
    let profile = of_kind(7)
        .find_map(|unit| unit.get(1..4))
        .unwrap_or(&[66, 0, 31]);
    let mut record = vec![1];
    record.extend(profile);
    record.push(0xff);
    for (kind, mask) in [(7, 0xe0), (8, 0)] {
        record.push(of_kind(kind).count() as u8 | mask);
        for unit in of_kind(kind) {
            record.extend((unit.len() as u16).to_be_bytes());
            record.extend(unit);
        }
    }
    record
}

/// Decodes sound right away, because that takes hardly any time.
pub struct Sounds {
    feed: Feed,
    decoder: Decoder,
    buffer: Vec<f32>,
    /// The number of the last packet, and how long it was.
    last: Option<(u64, usize)>,
}

impl Sounds {
    pub fn new(feed: Feed) -> Self {
        Self {
            feed,
            decoder: Decoder::new(SampleRate::Hz48000, Channels::Stereo),
            buffer: vec![0.0; MOST_SAMPLES],
            last: None,
        }
    }

    pub fn push(&mut self, number: u64, data: &[u8]) {
        let lost = match self.last {
            Some((last, _)) => number.saturating_sub(last + 1),
            None => 0,
        };
        if let Some((_, frames)) = self.last
            && (1..=MOST_GUESSED).contains(&lost)
        {
            for index in 0..lost {
                // A packet can hold a rough copy of the one before it.
                let copy = (index + 1 == lost).then_some(data);
                let buffer = &mut self.buffer[..frames * 2];
                match self.decoder.decode(copy, buffer, copy.is_some()) {
                    Ok(frames) => self.send(frames),
                    Err(error) => log::debug!("Lost sound was not filled in: {error:?}"),
                }
            }
        }
        match self.decoder.decode(Some(data), &mut self.buffer, false) {
            Ok(frames) => {
                self.send(frames);
                self.last = Some((number, frames));
            }
            Err(error) => log::debug!("Sound of a call is broken: {error:?}"),
        }
    }

    fn send(&self, frames: usize) {
        let samples = self.buffer[..frames * 2].to_vec();
        self.feed.send(Piece::Sound(Arc::new(Sound {
            pts: now(),
            sample_rate: SOUND_RATE,
            channels: 2,
            samples,
        })));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_finds_the_units_of_h264() {
        let data = [
            0, 0, 0, 1, 0x67, 66, 0, 31, 9, 0, 0, 0, 1, 0x68, 5, 0, 0, 1, 0x65, 0, 0, 7,
        ];
        let units = split_units(&data);
        assert_eq!(
            units,
            [&[0x67, 66, 0, 31, 9][..], &[0x68, 5], &[0x65, 0, 0, 7]]
        );
        assert_eq!(with_lengths(&units[1..2]), [0, 0, 0, 2, 0x68, 5]);
        let parameters: Vec<_> = units[..2].iter().map(|unit| unit.to_vec()).collect();
        assert_eq!(
            avc_record(&parameters),
            [
                1, 66, 0, 31, 0xff, 0xe1, 0, 5, 0x67, 66, 0, 31, 9, 1, 0, 2, 0x68, 5
            ]
        );
        assert!(split_units(&[]).is_empty() && split_units(&[0, 0, 1]).is_empty());
    }
}
