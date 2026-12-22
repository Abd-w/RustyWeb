//! Plays real segments through the source buffers of Media Source Extensions.
//!
//! The files in `fixtures/mse` have four seconds of a test picture (25 pictures per second, a keyframe each second) or
//! of a tone. They were made with FFmpeg, like this one:
//! `ffmpeg -f lavfi -i testsrc=size=320x180:rate=25:duration=4 -c:v libx264 -g 25 -bf 2 -crf 38
//! -movflags +frag_keyframe+empty_moov+default_base_moof video-high.mp4`

use std::ops::Range;

use rustyweb_media::container::Demuxer;
use rustyweb_media::mse::{AppendMode, BufferId, EndOfStream, MediaSourceBuffers, MseError};
use rustyweb_media::{Codec, Micros, Packet};

const VIDEO_LOW: &[u8] = include_bytes!("fixtures/mse/video-low.mp4");
const VIDEO_HIGH: &[u8] = include_bytes!("fixtures/mse/video-high.mp4");
const VIDEO_WEBM: &[u8] = include_bytes!("fixtures/mse/video.webm");
const SOUND_MP4: &[u8] = include_bytes!("fixtures/mse/sound.mp4");
const SOUND_WEBM: &[u8] = include_bytes!("fixtures/mse/sound.webm");

const SECOND: Micros = 1_000_000;

fn append(buffers: &MediaSourceBuffers, id: BufferId, bytes: &[u8], piece: usize) {
    for piece in bytes.chunks(piece) {
        buffers.append(id, piece).unwrap();
    }
}

/// All packets up to the end of the stream.
fn read(buffers: &MediaSourceBuffers) -> Vec<Packet> {
    buffers.end(EndOfStream::Complete);
    let mut reader = buffers.reader().unwrap();
    std::iter::from_fn(|| reader.next_packet().unwrap()).collect()
}

/// Checks a single range, to a few milliseconds.
fn assert_buffered(ranges: &[Range<Micros>], start: f64, end: f64) {
    let [range] = ranges else {
        panic!("one range expected: {ranges:?}")
    };
    let is_near = |time: Micros, seconds: f64| (time as f64 / 1e6 - seconds).abs() < 0.03;
    assert!(
        is_near(range.start, start) && is_near(range.end, end),
        "{range:?}"
    );
}

#[test]
fn plays_mp4_cut_anywhere() {
    let mut results = Vec::new();
    for piece in [usize::MAX, 4096, 7] {
        let buffers = MediaSourceBuffers::new();
        let video = buffers.add_buffer("video/mp4").unwrap();
        let sound = buffers.add_buffer("audio/mp4").unwrap();
        append(&buffers, video, VIDEO_LOW, piece);
        append(&buffers, sound, SOUND_MP4, piece);
        assert_buffered(&buffers.buffered(video), 0.08, 4.08);
        assert_buffered(&buffers.buffered(sound), 0.0, 4.03);
        assert_buffered(&buffers.buffered_by_all(), 0.08, 4.03);
        let tracks = buffers.tracks().unwrap();
        assert_eq!(
            (tracks[0].codec, tracks[1].codec),
            (Codec::H264, Codec::Aac)
        );
        assert_eq!((tracks[0].width, tracks[0].height), (160, 90));
        results.push(read(&buffers));
    }
    let pictures = |packet: &&Packet| packet.track == results[0][0].track;
    assert_eq!(results[0].iter().filter(pictures).count(), 100);
    assert!(results[0].is_sorted_by_key(|packet| packet.dts));
    assert_eq!(results[0], results[1]);
    assert_eq!(results[0], results[2]);
}

#[test]
fn plays_webm_cut_anywhere() {
    let mut results = Vec::new();
    for piece in [usize::MAX, 1000, 3] {
        let buffers = MediaSourceBuffers::new();
        let video = buffers.add_buffer("video/webm").unwrap();
        let sound = buffers.add_buffer("audio/webm").unwrap();
        append(&buffers, sound, SOUND_WEBM, piece);
        append(&buffers, video, VIDEO_WEBM, piece);
        assert_buffered(&buffers.buffered_by_all(), 0.0, 4.0);
        assert_eq!(buffers.ahead(SECOND).unwrap().micros / 100_000, 30);
        results.push(read(&buffers));
    }
    assert_eq!(results[0], results[1]);
    assert_eq!(results[0], results[2]);
}

#[test]
fn switches_the_quality_and_the_codec() {
    let buffers = MediaSourceBuffers::new();
    let id = buffers.add_buffer("video/mp4").unwrap();
    append(&buffers, id, VIDEO_LOW, 5000);
    buffers.set_timestamp_offset(id, 2 * SECOND).unwrap();
    append(&buffers, id, VIDEO_HIGH, 5000);
    assert_buffered(&buffers.buffered(id), 0.08, 6.08);

    // WebM has no pictures out of order, so it starts at 0 and replaces the picture at 5.96 too.
    buffers.change_type(id, "video/webm").unwrap();
    buffers
        .set_timestamp_offset(id, 5 * SECOND + 80_000)
        .unwrap();
    append(&buffers, id, VIDEO_WEBM, 5000);
    assert_buffered(&buffers.buffered(id), 0.08, 9.08);

    let packets = read(&buffers);
    assert_eq!(packets.len(), 225);
    assert!(packets.is_sorted_by_key(|packet| packet.dts));
    let changes: Vec<_> = packets
        .iter()
        .filter_map(|packet| {
            let track = packet.new_track.as_ref()?;
            assert!(packet.keyframe);
            Some((packet.pts / 10_000, track.codec, track.height))
        })
        .collect();
    // The reader was made at the end, so its tracks have the last setup, and the first packet has another one.
    assert_eq!(
        changes,
        [
            (8, Codec::H264, 90),
            (208, Codec::H264, 180),
            (508, Codec::Vp9, 90)
        ]
    );
}

#[test]
fn sequence_mode() {
    let buffers = MediaSourceBuffers::new();
    let id = buffers.add_buffer("video/mp4").unwrap();
    buffers.set_mode(id, AppendMode::Sequence).unwrap();
    for _ in 0..3 {
        append(&buffers, id, VIDEO_LOW, usize::MAX);
    }
    assert_buffered(&buffers.buffered(id), 0.0, 12.0);
    assert_eq!(read(&buffers).len(), 300);
}

#[test]
fn abort_drops_half_a_segment() {
    let buffers = MediaSourceBuffers::new();
    let id = buffers.add_buffer("video/mp4").unwrap();
    append(&buffers, id, &VIDEO_LOW[..VIDEO_LOW.len() / 2], usize::MAX);
    assert!(buffers.is_inside_segment(id));
    let before = buffers.buffered(id);
    buffers.reset_parser(id).unwrap();
    assert!(!buffers.is_inside_segment(id));
    append(&buffers, id, VIDEO_LOW, usize::MAX);
    assert!(before[0].end < 4 * SECOND);
    assert_buffered(&buffers.buffered(id), 0.08, 4.08);
}

#[test]
fn refuses_other_data() {
    let buffers = MediaSourceBuffers::new();
    let id = buffers.add_buffer("video/mp4").unwrap();
    append(&buffers, id, VIDEO_LOW, usize::MAX);
    // A box cannot be shorter than its header.
    let error = buffers.append(id, &[0, 0, 0, 3, 0, 0, 0, 3]);
    assert!(matches!(error, Err(MseError::Append(_))), "{error:?}");
    // What is there stays playable.
    buffers.reset_parser(id).unwrap();
    assert_buffered(&buffers.buffered(id), 0.08, 4.08);
}
