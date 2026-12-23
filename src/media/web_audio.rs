//! Sound output and `decodeAudioData()` for Web Audio.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::io::{self, Cursor, Read, Seek, SeekFrom};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};

use rustyweb_media::audio::{self, AudioOutput, Resampler, open_output, open_silent};
use rustyweb_media::container::{self, Source};
use rustyweb_media::live::Feed;
use servo_media::audio::block::{Chunk, FRAMES_PER_BLOCK_USIZE};
use servo_media::audio::decoder::{
    AudioDecoder, AudioDecoderCallbacks, AudioDecoderError, AudioDecoderOptions,
};
use servo_media::audio::render_thread::{AudioRenderThreadMsg, SinkEosCallback};
use servo_media::audio::sink::{AudioSink, AudioSinkError};
use servo_media::streams::MediaSocket;

use super::lock;
use super::streams::{self, Socket};

const CHANNELS: usize = 2;

/// Rendered blocks that wait for the output. Games want little delay, and the output has its own reserve.
const ENOUGH: usize = FRAMES_PER_BLOCK_USIZE * CHANNELS * 8;

/// The most memory that one `decodeAudioData()` can use: half an hour in stereo.
const MAX_DECODED: usize = 48_000 * 60 * 30 * 2;

#[derive(Default)]
pub struct Sink {
    queue: Arc<Mutex<VecDeque<f32>>>,
    start: RefCell<Option<(u32, Sender<AudioRenderThreadMsg>)>>,
    /// Opened when the page starts to play, because many pages only look at what the browser can do.
    output: RefCell<Option<Box<dyn AudioOutput>>>,
    /// The track that gets the sound instead of the speakers, and the rate of it.
    track: RefCell<Option<(Feed, u32)>>,
}

impl AudioSink for Sink {
    fn init(
        &self,
        sample_rate: f32,
        renderer: Sender<AudioRenderThreadMsg>,
    ) -> Result<(), AudioSinkError> {
        *self.start.borrow_mut() = Some((sample_rate as u32, renderer));
        Ok(())
    }

    fn init_stream(
        &self,
        _: u8,
        sample_rate: f32,
        socket: Box<dyn MediaSocket>,
    ) -> Result<(), AudioSinkError> {
        let socket = socket.as_any().downcast_ref::<Socket>();
        let socket = socket
            .ok_or_else(|| AudioSinkError::Backend("the stream is of another kind".into()))?;
        *self.track.borrow_mut() = Some((socket.feed(), sample_rate as u32));
        Ok(())
    }

    fn play(&self) -> Result<(), AudioSinkError> {
        if self.track.borrow().is_some() {
            return Ok(());
        }
        let mut output = self.output.borrow_mut();
        if let Some(output) = &*output {
            output.set_paused(false);
            return Ok(());
        }
        let start = self.start.borrow();
        let (rate, renderer) = start.as_ref().ok_or(AudioSinkError::StateChangeFailed)?;
        let fill = || {
            let queue = self.queue.clone();
            let renderer = renderer.clone();
            Box::new(move |samples: &mut [f32]| {
                let mut queue = lock(&queue);
                let count = queue.len().min(samples.len());
                for (sample, queued) in samples.iter_mut().zip(queue.drain(..count)) {
                    *sample = queued;
                }
                samples[count..].fill(0.0);
                drop(queue);
                let _ = renderer.send(AudioRenderThreadMsg::SinkNeedData);
            })
        };
        let opened =
            open_output(super::APP_NAME, *rate, CHANNELS as u32, fill()).or_else(|error| {
                log::warn!("playing without sound: {error}");
                open_silent("", *rate, CHANNELS as u32, fill())
            });
        *output = Some(opened.map_err(|error| AudioSinkError::Backend(error.to_string()))?);
        Ok(())
    }

    fn stop(&self) -> Result<(), AudioSinkError> {
        if let Some(output) = &*self.output.borrow() {
            output.set_paused(true);
        }
        Ok(())
    }

    fn has_enough_data(&self) -> bool {
        lock(&self.queue).len() >= ENOUGH
    }

    fn push_data(&self, chunk: Chunk) -> Result<(), AudioSinkError> {
        let mut frames = Vec::with_capacity(FRAMES_PER_BLOCK_USIZE * CHANNELS);
        match chunk.blocks.first().filter(|block| !block.is_silence()) {
            Some(block) => {
                let right = u8::from(block.chan_count() > 1);
                for frame in 0..FRAMES_PER_BLOCK_USIZE {
                    frames.push(block.data_chan_frame(frame, 0));
                    frames.push(block.data_chan_frame(frame, right));
                }
            }
            None => frames.resize(FRAMES_PER_BLOCK_USIZE * CHANNELS, 0.0),
        }
        match &*self.track.borrow() {
            Some((feed, rate)) => streams::send(feed, *rate, frames),
            None => lock(&self.queue).extend(frames),
        }
        Ok(())
    }

    /// Only a context without real output calls back at its end.
    fn set_eos_callback(&self, _: SinkEosCallback) {}
}

pub struct Decoder;

impl AudioDecoder for Decoder {
    fn decode(
        &self,
        data: Vec<u8>,
        callbacks: AudioDecoderCallbacks,
        options: Option<AudioDecoderOptions>,
    ) {
        let rate = options.unwrap_or_default().sample_rate as u32;
        match decode(data, rate) {
            Ok(channels) => {
                callbacks.ready(channels.len() as u32);
                for (index, samples) in channels.into_iter().enumerate() {
                    callbacks.progress(Box::new(samples), 1 << index);
                }
                callbacks.eos();
            }
            Err(error) => callbacks.error(AudioDecoderError::Backend(error.to_string())),
        }
    }
}

struct Memory(Cursor<Vec<u8>>);

impl Read for Memory {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        self.0.read(buffer)
    }
}

impl Seek for Memory {
    fn seek(&mut self, target: SeekFrom) -> io::Result<u64> {
        self.0.seek(target)
    }
}

impl Source for Memory {
    fn len(&self) -> Option<u64> {
        Some(self.0.get_ref().len() as u64)
    }
}

/// Decodes a whole file, and returns the samples of each channel.
fn decode(data: Vec<u8>, rate: u32) -> io::Result<Vec<Vec<f32>>> {
    let mut demuxer = container::open(Box::new(Memory(Cursor::new(data))))?;
    let (track, mut decoder) = demuxer
        .tracks()
        .iter()
        .find_map(|track| Some((track.id, audio::open(track).ok()?)))
        .ok_or_else(|| io::Error::new(io::ErrorKind::Unsupported, "the file has no sound"))?;
    let mut resampler: Option<Resampler> = None;
    let mut samples = Vec::new();
    while let Some(packet) = demuxer.next_packet()? {
        if packet.track != track {
            continue;
        }
        let Ok(mut sound) = decoder.decode(&packet.data, packet.pts) else {
            continue;
        };
        sound.trim(0, &packet);
        if sound.samples.is_empty() {
            continue;
        }
        let resampler = resampler.get_or_insert_with(|| Resampler::new(rate, sound.channels));
        samples.append(&mut resampler.process(&sound).samples);
        if samples.len() > MAX_DECODED {
            return Err(io::Error::other("the file is too long"));
        }
    }
    let Some(mut resampler) = resampler else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "nothing in the file could be decoded",
        ));
    };
    samples.append(&mut resampler.finish().samples);
    let channels = resampler.channels() as usize;
    Ok((0..channels)
        .map(|channel| {
            samples
                .iter()
                .skip(channel)
                .step_by(channels)
                .copied()
                .collect()
        })
        .collect())
}
