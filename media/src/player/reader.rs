//! Takes packets out of the file.

use std::io::ErrorKind;
use std::sync::Arc;

use super::{Info, Shared, decoding};
use crate::container::Demuxer;
use crate::{Codec, Track, audio, video};

pub fn run(shared: &Arc<Shared>) {
    let Some(mut demuxer) = open(shared) else {
        return;
    };
    let Some((video, audio)) = start_decoders(shared, &*demuxer) else {
        return;
    };
    loop {
        let mut state = shared.lock();
        let seek = loop {
            if state.closed || state.failure.is_some() {
                return;
            }
            let seek = state.reader_seek.take();
            if seek.is_some() || !state.read_all && !state.is_full() {
                break seek;
            }
            state = shared.wait(state);
        };
        let generation = state.generation;
        if let Some(time) = seek {
            shared.input.resume();
            drop(state);
            if let Err(error) = demuxer.seek(time) {
                if error.kind() != ErrorKind::Interrupted {
                    return end(shared, &error);
                }
                // If a later seek interrupted this one, its time counts.
                shared.lock().reader_seek.get_or_insert(time);
            }
            // A new seek may have come before the demuxer began with this one, so look for it before waiting for data.
            continue;
        }
        drop(state);

        let packet = match demuxer.next_packet() {
            Ok(packet) => packet,
            Err(error) if error.kind() == ErrorKind::Interrupted => {
                let state = shared.lock();
                if state.reader_seek.is_none() {
                    shared.input.resume();
                }
                continue;
            }
            // Half a file is better than none. Browsers play what a stopped download left behind.
            Err(error)
                if error.kind() == ErrorKind::UnexpectedEof && shared.lock().read_end > 0 =>
            {
                log::warn!("the file ends too early");
                None
            }
            Err(error) => return end(shared, &error),
        };
        let mut state = shared.lock();
        if state.generation != generation {
            continue;
        }
        match packet {
            Some(packet) if Some(packet.track) == video => {
                state.read_end = state.read_end.max(packet.pts + packet.duration);
                state.video.push(packet);
            }
            Some(packet) if Some(packet.track) == audio => {
                state.read_end = state.read_end.max(packet.pts + packet.duration);
                state.audio.push(packet);
            }
            Some(_) => continue,
            None => state.read_all = true,
        }
        drop(state);
        shared.changed.notify_all();
    }
}

fn open(shared: &Shared) -> Option<Box<dyn Demuxer>> {
    loop {
        match shared.input.open() {
            Ok(demuxer) => return Some(demuxer),
            // A page may seek before the file is open. The seek waits in the state.
            Err(error) if error.kind() == ErrorKind::Interrupted => {
                let state = shared.lock();
                if state.closed {
                    return None;
                }
                shared.input.resume();
            }
            Err(error) => {
                end(shared, &error);
                return None;
            }
        }
    }
}

fn end(shared: &Shared, error: &std::io::Error) {
    if error.kind() != ErrorKind::BrokenPipe {
        shared.fail(error.to_string());
    }
}

/// Starts to decode the first track of each kind that can be decoded, and returns the numbers of the tracks.
fn start_decoders(
    shared: &Arc<Shared>,
    demuxer: &dyn Demuxer,
) -> Option<(Option<u32>, Option<u32>)> {
    let mut problems = Vec::new();
    let mut first = |is_video: bool, open: &mut dyn FnMut(&Track) -> Result<(), String>| {
        demuxer
            .tracks()
            .iter()
            .filter(|track| track.codec.is_video() == is_video)
            .find(|track| match open(track) {
                Ok(()) => true,
                Err(error) => {
                    problems.push(format!("{:?}: {error}", track.codec));
                    false
                }
            })
            .cloned()
    };
    let mut video_decoder = None;
    let video = first(true, &mut |track| {
        video_decoder = Some(video::open(track).map_err(|error| error.to_string())?);
        Ok(())
    });
    let mut audio_decoder = None;
    let audio = first(false, &mut |track| {
        audio_decoder = Some(audio::open(track).map_err(|error| error.to_string())?);
        Ok(())
    });
    for problem in &problems {
        log::warn!("a track cannot be played: {problem}");
    }
    if video.is_none() && audio.is_none() {
        shared.fail(match problems.first() {
            Some(problem) => problem.clone(),
            None => "the file has no track that can be played".into(),
        });
        return None;
    }

    let numbers = (
        video.as_ref().map(|track| track.id),
        audio.as_ref().map(|track| track.id),
    );
    let codecs: Vec<Codec> = video
        .iter()
        .chain(&audio)
        .map(|track| track.codec)
        .collect();
    log::debug!("playing {codecs:?}");
    shared.change(|state| {
        state.video.exists = video.is_some();
        state.audio.exists = audio.is_some();
        state.video_done = video.is_none();
        state.audio_done = audio.is_none();
        state.info = Some(Info {
            duration: demuxer.duration(),
            video,
            audio,
        });
    });
    if let Some(decoder) = video_decoder {
        shared.spawn("video decoder", |shared| {
            decoding::run_video(shared, decoder);
        });
    }
    if let Some(decoder) = audio_decoder {
        shared.spawn("audio decoder", |shared| {
            decoding::run_audio(shared, decoder);
        });
    }
    Some(numbers)
}
