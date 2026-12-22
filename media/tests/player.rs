//! Plays small files in real time, without a sound system.

use std::io::Read;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rustyweb_media::Micros;
use rustyweb_media::mse::{EndOfStream, MediaSourceBuffers};
use rustyweb_media::player::{Info, Input, Listener, Playback, Player, Speaker};
use rustyweb_media::stream::{Fetcher, Stream};
use rustyweb_media::video::Picture;

#[derive(Debug, PartialEq)]
enum Event {
    Opened(Info),
    Picture(Micros),
    Position(Micros),
    Playback(Playback),
    Sought(Micros),
    Duration(Micros),
    Ended,
    Failed(String),
}

struct Events(Sender<Event>);

impl Listener for Events {
    fn opened(&mut self, info: &Info) {
        let _ = self.0.send(Event::Opened(info.clone()));
    }
    fn picture(&mut self, picture: Picture) {
        let _ = self.0.send(Event::Picture(picture.pts));
    }
    fn position(&mut self, time: Micros) {
        let _ = self.0.send(Event::Position(time));
    }
    fn playback(&mut self, playback: Playback) {
        let _ = self.0.send(Event::Playback(playback));
    }
    fn sought(&mut self, time: Micros) {
        let _ = self.0.send(Event::Sought(time));
    }
    fn duration(&mut self, duration: Micros) {
        let _ = self.0.send(Event::Duration(duration));
    }
    fn ended(&mut self) {
        let _ = self.0.send(Event::Ended);
    }
    fn failed(&mut self, message: &str) {
        let _ = self.0.send(Event::Failed(message.into()));
    }
}

struct NoMore;

impl Fetcher for NoMore {
    fn restart(&self, _: u64, _: &mut dyn FnMut()) -> bool {
        false
    }
}

fn data(name: &str) -> Vec<u8> {
    let path = format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"));
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .unwrap()
        .read_to_end(&mut bytes)
        .unwrap();
    bytes
}

fn start(input: impl Input, speaker: Speaker) -> (Player, Receiver<Event>) {
    let (sender, events) = channel();
    (
        Player::new(Box::new(input), speaker, Events(sender)),
        events,
    )
}

fn file(name: &str) -> (Player, Receiver<Event>) {
    let stream = Stream::new(Box::new(NoMore));
    stream.push(&data(name));
    stream.end();
    start(stream, Speaker::Nowhere)
}

/// All events up to the first that fits.
fn until(events: &Receiver<Event>, fits: impl Fn(&Event) -> bool) -> Vec<Event> {
    let mut seen = Vec::new();
    let end = Instant::now() + Duration::from_secs(20);
    loop {
        match events.recv_timeout(end.saturating_duration_since(Instant::now())) {
            Ok(event) => {
                assert!(
                    !matches!(event, Event::Failed(_)) || fits(&event),
                    "{event:?} after {seen:?}"
                );
                let is_last = fits(&event);
                seen.push(event);
                if is_last {
                    return seen;
                }
            }
            Err(error) => panic!("{error} after {seen:?}"),
        }
    }
}

fn pictures(events: &[Event]) -> Vec<Micros> {
    events
        .iter()
        .filter_map(|event| match event {
            Event::Picture(pts) => Some(*pts),
            _ => None,
        })
        .collect()
}

const PAUSED: Event = Event::Playback(Playback::Paused);
const PLAYING: Event = Event::Playback(Playback::Playing);

#[test]
fn every_format_opens_plays_and_ends() {
    let names = [
        "plain.mp4",
        "faststart.mp4",
        "fragments.mp4",
        "separate.mp4",
        "sidx.mp4",
        "vp9.mp4",
        "av1.mp4",
        "opus.mp4",
        "flac.mp4",
        "vp8.webm",
        "vp9.webm",
        "live.webm",
        "cues.webm",
        "h264.mkv",
        "mp3.mov",
        "pcm.mov",
        "hybrid.m4a",
        "sound.opus",
        "sound.flac",
        "sound.wav",
        "vorbis.ogg",
        "flac.ogg",
        "plain.mp3",
        "cbr.mp3",
        "adts.aac",
    ];
    std::thread::scope(|scope| {
        for name in names {
            scope.spawn(move || {
                let (player, events) = file(name);
                let seen = until(&events, |event| *event == PAUSED);
                let Event::Opened(info) = &seen[0] else {
                    panic!("{name}: {seen:?}");
                };
                assert_eq!(pictures(&seen).len(), usize::from(info.video.is_some()));
                let started = Instant::now();
                player.play();
                let seen = until(&events, |event| *event == Event::Ended);
                let took = started.elapsed().as_micros() as Micros;
                assert_eq!(seen[0], PLAYING, "{name}");
                let Some(Event::Position(end)) = seen.iter().rev().nth(1) else {
                    panic!("{name}: {seen:?}");
                };
                assert!(
                    (took - end).abs() < 500_000,
                    "{name}: {took} µs for {end} µs"
                );
                let last_duration = seen.iter().rev().find_map(|event| match event {
                    Event::Duration(duration) => Some(*duration),
                    _ => None,
                });
                let duration = last_duration.or(info.duration).unwrap();
                assert!(*end >= duration, "{name}: ends at {end} of {duration}");
                assert!(pictures(&seen).is_sorted());
                assert!(!player.is_paused());
            });
        }
    });
}

#[test]
fn a_seek_shows_the_right_picture_while_paused_and_goes_on_while_playing() {
    let (player, events) = file("plain.mp4");
    let first = until(&events, |event| *event == PAUSED);
    let Event::Opened(info) = &first[0] else {
        panic!("{first:?}");
    };
    let duration = info.duration.unwrap();
    let target = duration / 2;
    player.seek(target);
    let seen = until(&events, |event| *event == Event::Sought(target));
    let shown = pictures(&seen);
    assert_eq!(shown.len(), 1);
    assert!(
        shown[0] <= target && target - shown[0] < 50_000,
        "{shown:?}"
    );

    player.play();
    until(
        &events,
        |event| matches!(event, Event::Picture(pts) if *pts > target),
    );
    player.seek(0);
    let seen = until(&events, |event| matches!(event, Event::Picture(0)));
    assert!(!seen.contains(&Event::Ended));
    // Playback goes on by itself, and again after the end.
    until(&events, |event| *event == Event::Ended);
    player.seek(target);
    until(&events, |event| *event == Event::Ended);
}

#[test]
fn a_seek_ends_in_a_video_without_sound_and_in_sound_without_a_video() {
    for name in ["../fixtures/mse/video-low.mp4", "sound.opus"] {
        let (player, events) = file(name);
        until(&events, |event| *event == PAUSED);
        player.seek(1_000_000);
        until(&events, |event| *event == Event::Sought(1_000_000));
    }
}

#[test]
fn only_the_last_of_many_seeks_counts() {
    let (player, events) = file("vp9.webm");
    until(&events, |event| *event == PAUSED);
    for time in 0..200 {
        player.seek(time * 1000);
    }
    until(&events, |event| *event == Event::Sought(199_000));
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(events.try_recv().ok(), Some(Event::Position(199_000)));
    assert_eq!(events.try_recv().ok(), None);
}

#[test]
fn pause_stops_the_time() {
    let (player, events) = file("plain.mp4");
    player.play();
    until(
        &events,
        |event| matches!(event, Event::Position(time) if *time > 100_000),
    );
    player.pause();
    let seen = until(&events, |event| *event == PAUSED);
    let position = seen.iter().rev().find_map(|event| match event {
        Event::Position(time) => Some(*time),
        _ => None,
    });
    assert_eq!(
        events.recv_timeout(Duration::from_millis(300)),
        Err(RecvTimeoutError::Timeout)
    );
    player.play();
    let seen = until(&events, |event| matches!(event, Event::Position(_)));
    let Some(Event::Position(next)) = seen.last() else {
        unreachable!();
    };
    assert!(next - position.unwrap() < 200_000, "{position:?} {next}");
}

#[test]
fn double_speed_takes_half_the_time() {
    let (player, events) = file("plain.mp4");
    player.set_speed(2.0);
    until(&events, |event| *event == PAUSED);
    let started = Instant::now();
    player.play();
    let seen = until(&events, |event| *event == Event::Ended);
    let took = started.elapsed().as_micros() as Micros;
    let Some(Event::Position(end)) = seen.iter().rev().nth(1) else {
        panic!("{seen:?}");
    };
    assert!((took - end / 2).abs() < 300_000, "{took} for {end}");
}

#[test]
fn the_sound_arrives_whole_and_at_full_volume() {
    let samples = Arc::new(Mutex::new(Vec::<f32>::new()));
    let taken = samples.clone();
    let stream = Stream::new(Box::new(NoMore));
    stream.push(&data("sound.wav"));
    stream.end();
    let speaker = Speaker::Tap(Box::new(move |part| {
        taken.lock().unwrap().extend_from_slice(part);
    }));
    let (player, events) = start(stream, speaker);
    player.play();
    let seen = until(&events, |event| *event == Event::Ended);
    let Event::Opened(info) = &seen[0] else {
        panic!("{seen:?}");
    };
    let samples = samples.lock().unwrap();
    let loud = samples.iter().filter(|sample| sample.abs() > 0.001).count();
    let expected = info.duration.unwrap() as usize * 96 / 1000;
    assert!(
        loud > expected * 8 / 10 && loud <= expected * 101 / 100,
        "{loud} of {expected}"
    );
}

#[test]
fn missing_data_stops_the_time_and_new_data_starts_it() {
    let bytes = data("live.webm");
    let stream = Stream::new(Box::new(NoMore));
    let half = bytes.len() / 2;
    stream.push(&bytes[..half]);
    let (player, events) = start(stream.clone(), Speaker::Nowhere);
    player.play();
    until(&events, |event| {
        *event == Event::Playback(Playback::Buffering)
    });
    stream.push(&bytes[half..]);
    stream.end();
    let seen = until(&events, |event| *event == Event::Ended);
    assert!(seen.contains(&PLAYING));
}

#[test]
fn a_media_source_plays_after_its_segments_were_appended() {
    let buffers = MediaSourceBuffers::new();
    let (player, events) = start(buffers.clone(), Speaker::Nowhere);
    player.play();
    let id = buffers.add_buffer("video/mp4").unwrap();
    for part in data("fragments.mp4").chunks(5000) {
        buffers.append(id, part).unwrap();
        std::thread::sleep(Duration::from_millis(5));
    }
    until(&events, |event| *event == PLAYING);
    buffers.end(EndOfStream::Complete);
    let seen = until(&events, |event| *event == Event::Ended);
    assert!(pictures(&seen).is_sorted());
    player.seek(0);
    until(&events, |event| *event == Event::Ended);
}

#[test]
fn garbage_fails_and_closing_ends_all_threads() {
    let stream = Stream::new(Box::new(NoMore));
    stream.push(&[7; 5000]);
    stream.end();
    let (_player, events) = start(stream, Speaker::Nowhere);
    until(&events, |event| matches!(event, Event::Failed(_)));

    // The listener lives in one of the threads, so the channel closes when that ends.
    for play in [false, true] {
        let (player, events) = file("plain.mp4");
        until(&events, |event| *event == PAUSED);
        if play {
            player.play();
            until(&events, |event| matches!(event, Event::Picture(_)));
        }
        drop(player);
        let end = Instant::now() + Duration::from_secs(5);
        while events.recv_timeout(Duration::from_secs(5)).is_ok() {
            assert!(Instant::now() < end);
        }
        assert_eq!(
            events.recv_timeout(Duration::from_secs(5)),
            Err(RecvTimeoutError::Disconnected)
        );
    }

    let stream = Stream::new(Box::new(NoMore));
    let (player, events) = start(stream, Speaker::Nowhere);
    drop(player);
    assert_eq!(
        events.recv_timeout(Duration::from_secs(5)),
        Err(RecvTimeoutError::Disconnected)
    );
}
