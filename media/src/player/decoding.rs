//! The two threads that decode.

use std::time::Duration;

use super::{SOUND_CHANNELS, SOUND_RATE, Shared, State};
use crate::audio::{self, AudioDecoder, Resampler};
use crate::video::{self, Picture, VideoDecoder};
use crate::{Micros, Packet};

/// Decoded pictures wait here for their time. Some take several times as long to decode as others, so there have to be a
/// few. A picture in 4K takes 12 MB, and nine of them bridge the slowest ones.
const MAX_PICTURES: usize = 10;
const MIN_PICTURES: usize = 3;
const MAX_PICTURE_BYTES: usize = 112 << 20;

const MAX_SOUND: Micros = 500_000;

/// When the decoder is so far behind, it leaves out everything up to the next keyframe.
const TOO_LATE: Micros = 700_000;

/// Broken packets in a row after which the track is given up.
const MAX_ERRORS: u32 = 200;

enum Work {
    Packet(Packet),
    /// The last packet of the file was decoded.
    Finish,
}

pub fn run_video(shared: &Shared, mut decoder: Box<dyn VideoDecoder>) {
    let mut generation = 0;
    let mut errors = 0;
    let mut pictures = Vec::new();
    loop {
        let mut state = shared.lock();
        let work = loop {
            if state.closed || state.failure.is_some() {
                return;
            }
            if state.generation != generation {
                generation = state.generation;
                decoder.reset();
            }
            if skip_late(&mut state) {
                decoder.reset();
            }
            if has_room(&state) {
                if let Some(packet) = state.video.pop() {
                    break Work::Packet(packet);
                }
                if state.read_all && !state.video_done {
                    break Work::Finish;
                }
            }
            state = shared.wait(state);
        };
        drop(state);
        // The reader may have waited for the room.
        shared.changed.notify_all();

        let is_last = matches!(work, Work::Finish);
        match work {
            Work::Packet(packet) => {
                if let Some(track) = &packet.new_track {
                    decoder.finish(&mut pictures);
                    decoder = match video::open(track) {
                        Ok(decoder) => decoder,
                        Err(error) => return shared.fail(error.to_string()),
                    };
                }
                match decoder.decode(&packet.data, packet.pts, &mut pictures) {
                    Ok(()) => errors = 0,
                    Err(error) => {
                        log::debug!("video at {} µs: {error}", packet.pts);
                        errors += 1;
                        if errors > MAX_ERRORS {
                            return shared.fail(error.to_string());
                        }
                    }
                }
            }
            Work::Finish => decoder.finish(&mut pictures),
        }

        shared.change(|state| {
            if state.generation == generation {
                for picture in pictures.drain(..) {
                    add_picture(state, picture);
                }
                // More packets may have come since, when a page goes on with a stream that it had ended.
                state.video_done = is_last && state.read_all;
            }
        });
        pictures.clear();
    }
}

fn has_room(state: &State) -> bool {
    let bytes: usize = state
        .pictures
        .iter()
        .flat_map(|picture| &picture.planes)
        .map(|plane| plane.data.len())
        .sum();
    let count = state.pictures.len();
    count < MIN_PICTURES || count < MAX_PICTURES && bytes < MAX_PICTURE_BYTES
}

fn add_picture(state: &mut State, picture: Picture) {
    // After a switch to another quality, some pictures come a second time.
    if state.last_picture.is_some_and(|last| picture.pts <= last) {
        return;
    }
    state.last_picture = Some(picture.pts);
    // Decoding starts at a keyframe before the wanted time. Of those pictures only the last one can be needed.
    if picture.pts <= state.start {
        state.pictures.clear();
    }
    state.pictures.push_back(picture);
}

/// Drops packets when there is no hope to decode them in time, and says whether it did.
fn skip_late(state: &mut State) -> bool {
    let Some(now) = state.now else {
        return false;
    };
    let is_late = state
        .video
        .packets
        .front()
        .is_some_and(|packet| packet.pts < now - TOO_LATE);
    if !is_late || !state.pictures.is_empty() {
        return false;
    }
    let keyframe = state
        .video
        .packets
        .iter()
        .rposition(|packet| packet.keyframe && packet.new_track.is_none())
        .filter(|&index| index > 0)
        // The setup for later packets must not get lost.
        .filter(|&index| {
            state
                .video
                .packets
                .range(..index)
                .all(|packet| packet.new_track.is_none())
        });
    let Some(index) = keyframe else {
        return false;
    };
    log::debug!("video is late, leaving out {index} packets");
    for _ in 0..index {
        state.video.pop();
    }
    true
}

pub fn run_audio(shared: &Shared, mut decoder: Box<dyn AudioDecoder>) {
    let mut generation = 0;
    let mut resampler = Resampler::new(SOUND_RATE, SOUND_CHANNELS);
    loop {
        let mut state = shared.lock();
        let work = loop {
            if state.closed || state.failure.is_some() {
                return;
            }
            if state.generation != generation {
                generation = state.generation;
                decoder.reset();
                resampler.reset();
            }
            if shared.sound().queued() < MAX_SOUND {
                if let Some(packet) = state.audio.pop() {
                    break Work::Packet(packet);
                }
                if state.read_all && !state.audio_done {
                    break Work::Finish;
                }
                state = shared.wait(state);
            } else {
                // The sound output does not say when it took something, because it must not wait for anybody.
                state = shared.wait_for(state, Duration::from_millis(100));
            }
        };
        let start = state.start;
        let speed = state.speed;
        drop(state);
        shared.changed.notify_all();

        if speed > 0.0 && speed != resampler.speed() {
            resampler.set_speed(speed);
        }
        let is_last = matches!(work, Work::Finish);
        let sound = match work {
            Work::Packet(packet) => {
                if let Some(track) = &packet.new_track {
                    decoder = match audio::open(track) {
                        Ok(decoder) => decoder,
                        Err(error) => return shared.fail(error.to_string()),
                    };
                }
                match decoder.decode(&packet.data, packet.pts) {
                    Ok(mut sound) => {
                        sound.trim(start.max(0), &packet);
                        resampler.process(&sound)
                    }
                    Err(error) => {
                        // The queue puts silence in its place.
                        log::debug!("sound at {} µs: {error}", packet.pts);
                        continue;
                    }
                }
            }
            Work::Finish => resampler.finish(),
        };

        shared.change(|state| {
            if state.generation == generation {
                let mut queue = shared.sound();
                queue.speed = resampler.speed();
                queue.push(&sound);
                state.audio_done = is_last && state.read_all;
                queue.ended = state.audio_done;
            }
        });
    }
}
