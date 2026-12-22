//! Tests the file and segment parsers with small files of every format. `data/make.sh` tells how they were made, and
//! `data/expected.txt` has what ffprobe says about them.

use std::collections::BTreeMap;
use std::io::{self, Cursor, Read, Seek, SeekFrom};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rustyweb_media::container::segment::{SegmentEvent, SegmentKind, SegmentParser};
use rustyweb_media::container::{Demuxer, Source, open};
use rustyweb_media::{Codec, Packet, PcmFormat, Track};

macro_rules! files {
    ($($name:literal),* $(,)?) => {
        &[$(($name, include_bytes!(concat!("data/", $name)))),*]
    };
}

const FILES: &[(&str, &[u8])] = files![
    "plain.mp4",
    "faststart.mp4",
    "fragments.mp4",
    "separate.mp4",
    "sidx.mp4",
    "hybrid.m4a",
    "vp9.mp4",
    "av1.mp4",
    "opus.mp4",
    "flac.mp4",
    "mp3.mov",
    "pcm.mov",
    "vp9.webm",
    "live.webm",
    "cues.webm",
    "vp8.webm",
    "h264.mkv",
    "cbr.mp3",
    "plain.mp3",
    "adts.aac",
    "sound.flac",
    "sound.wav",
    "flac.ogg",
    "vorbis.ogg",
    "sound.opus",
];

fn file(name: &str) -> &'static [u8] {
    FILES.iter().find(|(other, _)| *other == name).unwrap().1
}

/// Counts what a network source would have to do.
#[derive(Default)]
struct Costs {
    jumps: AtomicU64,
    bytes: AtomicU64,
}

struct Memory {
    data: Cursor<Vec<u8>>,
    costs: Arc<Costs>,
    known_length: bool,
    /// Makes some calls fail with `Interrupted`, and others read little.
    interrupt: Option<Random>,
}

impl Memory {
    fn new(data: &[u8]) -> Self {
        Self {
            data: Cursor::new(data.to_vec()),
            costs: Arc::default(),
            known_length: true,
            interrupt: None,
        }
    }

    fn maybe_interrupt(&mut self) -> io::Result<()> {
        if let Some(random) = &mut self.interrupt
            && random.below(20) == 0
        {
            return Err(io::ErrorKind::Interrupted.into());
        }
        Ok(())
    }
}

impl Read for Memory {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        self.maybe_interrupt()?;
        let limit = match &mut self.interrupt {
            Some(random) => 1 + random.below(1000),
            None => buffer.len(),
        };
        let limit = limit.min(buffer.len());
        let count = self.data.read(&mut buffer[..limit])?;
        self.costs.bytes.fetch_add(count as u64, Ordering::Relaxed);
        Ok(count)
    }
}

impl Seek for Memory {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        self.maybe_interrupt()?;
        self.costs.jumps.fetch_add(1, Ordering::Relaxed);
        self.data.seek(to)
    }
}

impl Source for Memory {
    fn len(&self) -> Option<u64> {
        self.known_length.then(|| self.data.get_ref().len() as u64)
    }
}

/// A fixed sequence of numbers, so that failures can be repeated.
struct Random(u64);

impl Random {
    fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as usize % limit
    }
}

fn open_bytes(data: &[u8]) -> io::Result<Box<dyn Demuxer>> {
    open(Box::new(Memory::new(data)))
}

fn all_packets(demuxer: &mut dyn Demuxer) -> Vec<Packet> {
    std::iter::from_fn(|| demuxer.next_packet().unwrap()).collect()
}

fn of_track(packets: &[Packet], track: u32) -> Vec<&Packet> {
    packets
        .iter()
        .filter(|packet| packet.track == track)
        .collect()
}

fn crc32(data: &[u8]) -> u32 {
    !data.iter().fold(!0, |crc, &byte| {
        (0..8).fold(crc ^ u32::from(byte), |crc, _| {
            if crc & 1 == 1 {
                crc >> 1 ^ 0xedb8_8320
            } else {
                crc >> 1
            }
        })
    })
}

struct Expected {
    stream: usize,
    pts: i64,
    dts: Option<i64>,
    duration: Option<i64>,
    keyframe: bool,
    crc: u32,
}

/// What ffprobe says about each file.
fn expected() -> BTreeMap<&'static str, Vec<Expected>> {
    let mut files: BTreeMap<_, Vec<Expected>> = BTreeMap::new();
    let mut name = "";
    for line in include_str!("data/expected.txt").lines() {
        if let Some(next) = line.strip_prefix("# ") {
            name = next;
            continue;
        }
        let fields: Vec<_> = line.split(' ').collect();
        files.entry(name).or_default().push(Expected {
            stream: fields[0].parse().unwrap(),
            pts: fields[1].parse().unwrap(),
            dts: fields[2].parse().ok(),
            duration: fields[3].parse().ok(),
            keyframe: fields[4] == "1",
            crc: u32::from_str_radix(fields[5], 16).unwrap(),
        });
    }
    files
}

/// A file name, the largest difference of times, how far all of ours are earlier, and which packets have another
/// duration, as pairs of a stream and a number.
type Difference = (&'static str, i64, i64, &'static [(usize, usize)]);

#[test]
fn packets_match_ffprobe() {
    let differences: &[Difference] = &[
        ("plain.mp4", 1, 0, &[]),
        ("faststart.mp4", 1, 0, &[]),
        // ffprobe takes the duration of AAC from the codec, and this is what the file says.
        ("fragments.mp4", 1, 0, &[(1, 0), (1, 69)]),
        ("separate.mp4", 1, 0, &[(1, 69)]),
        ("sidx.mp4", 1, 0, &[(1, 69)]),
        ("hybrid.m4a", 1, 0, &[(0, 69)]),
        ("vp9.mp4", 1, 0, &[]),
        ("av1.mp4", 1, 0, &[]),
        ("opus.mp4", 1, 0, &[]),
        ("flac.mp4", 1, 0, &[]),
        ("mp3.mov", 1, 0, &[]),
        ("pcm.mov", 1, 0, &[]),
        // ffprobe rounds to milliseconds here. The last packet of Opus has padding that should not be heard.
        ("vp9.webm", 500, 0, &[(1, 80)]),
        ("live.webm", 500, 0, &[(1, 80)]),
        ("cues.webm", 500, 0, &[(1, 80)]),
        // The first packet of Vorbis gives no sound.
        ("vp8.webm", 500, 0, &[(1, 0)]),
        ("h264.mkv", 500, 0, &[]),
        // LAME says how much silence it added at the start, and we leave it out.
        ("cbr.mp3", 1, 25_057, &[(0, 62)]),
        ("plain.mp3", 1, 0, &[]),
        ("sound.flac", 1, 0, &[]),
        ("flac.ogg", 1, 0, &[]),
        ("sound.opus", 1, 0, &[]),
    ];
    let expected = expected();
    for (name, tolerance, earlier, durations) in differences {
        let mut demuxer = open_bytes(file(name)).unwrap();
        let packets = all_packets(&mut *demuxer);
        let expected = &expected[name];
        assert_eq!(packets.len(), expected.len(), "{name}");
        for (index, track) in demuxer.tracks().iter().enumerate() {
            let ours = of_track(&packets, track.id);
            let theirs = expected.iter().filter(|packet| packet.stream == index);
            for (number, (ours, theirs)) in ours.into_iter().zip(theirs).enumerate() {
                let close = |ours: i64, theirs: i64| (ours + earlier - theirs).abs() <= *tolerance;
                let place = format!("{name}, stream {index}, packet {number}: {}", ours.pts);
                assert_eq!(crc32(&ours.data), theirs.crc, "{place}");
                assert_eq!(ours.keyframe, theirs.keyframe, "{place}");
                assert!(close(ours.pts, theirs.pts), "{place}");
                assert!(
                    theirs.dts.is_none_or(|dts| close(ours.dts, dts)),
                    "{place}: dts {}",
                    ours.dts
                );
                let same = theirs
                    .duration
                    .is_none_or(|duration| (ours.duration - duration).abs() <= *tolerance);
                let known = durations.contains(&(index, number));
                assert_eq!(same, !known, "{place}: duration {}", ours.duration);
            }
        }
    }
}

#[test]
fn adts_frames_lose_their_header() {
    let data = file("adts.aac");
    let mut demuxer = open_bytes(data).unwrap();
    assert_eq!(demuxer.tracks()[0].codec, Codec::Aac);
    assert_eq!(demuxer.tracks()[0].setup, [0x12, 0x08]);
    let mut position = 0;
    let packets = all_packets(&mut *demuxer);
    let expected = &expected()["adts.aac"];
    assert_eq!(packets.len(), expected.len());
    for (ours, theirs) in packets.iter().zip(expected) {
        let end = position + 7 + ours.data.len();
        assert_eq!(crc32(&data[position..end]), theirs.crc);
        assert_eq!(data[position + 7..end], ours.data);
        assert!((ours.pts - theirs.pts).abs() <= 1);
        position = end;
    }
    assert_eq!(position, data.len());
}

#[test]
fn wav_and_vorbis() {
    // ffprobe cuts sound that is not compressed at other places.
    let data = file("sound.wav");
    let packets = all_packets(&mut *open_bytes(data).unwrap());
    let sound: Vec<u8> = packets
        .iter()
        .flat_map(|packet| packet.data.clone())
        .collect();
    assert_eq!(sound, data[44..]);
    let mut pts = 0;
    for packet in &packets {
        assert_eq!(packet.pts, pts);
        pts += packet.duration;
    }
    assert_eq!(pts, 100_000);

    // The first packet has no sound. ffprobe gives it a time before 0 and a duration nevertheless.
    let packets = all_packets(&mut *open_bytes(file("vorbis.ogg")).unwrap());
    let expected = &expected()["vorbis.ogg"];
    assert_eq!(packets.len(), expected.len());
    assert_eq!((packets[0].pts, packets[0].duration), (0, 0));
    for (ours, theirs) in packets.iter().zip(expected).skip(1) {
        assert!((ours.pts - theirs.pts).abs() <= 1);
        assert!((ours.duration - theirs.duration.unwrap()).abs() <= 1);
        assert_eq!(crc32(&ours.data), theirs.crc);
    }
}

#[test]
fn tracks_and_durations() {
    let video = |id, codec, setup_length| (id, codec, setup_length, 96, 64, 0, 0);
    let sound = |id, codec, setup, rate, channels| (id, codec, setup, 0, 0, rate, channels);
    let aac = sound(2, Codec::Aac, 5, 44_100, 1);
    let h264 = video(1, Codec::H264, 44);
    let opus = sound(2, Codec::Opus, 19, 48_000, 1);
    let cases = [
        ("plain.mp4", 1_600_000, vec![h264, aac]),
        ("fragments.mp4", 1_680_000, vec![h264, aac]),
        ("separate.mp4", 1_600_000, vec![h264, aac]),
        ("sidx.mp4", 1_600_000, vec![h264, aac]),
        ("vp9.mp4", 1_600_000, vec![video(1, Codec::Vp9, 0)]),
        ("av1.mp4", 1_600_000, vec![video(1, Codec::Av1, 16)]),
        (
            "opus.mp4",
            1_600_000,
            vec![sound(1, Codec::Opus, 19, 48_000, 1)],
        ),
        (
            "flac.mp4",
            500_000,
            vec![sound(1, Codec::Flac, 34, 16_000, 1)],
        ),
        (
            "mp3.mov",
            1_600_000,
            vec![sound(1, Codec::Mp3, 0, 44_100, 1)],
        ),
        (
            "pcm.mov",
            80_000,
            vec![sound(1, Codec::Pcm(PcmFormat::S16Be), 0, 44_100, 2)],
        ),
        ("vp9.webm", 1_608_000, vec![video(1, Codec::Vp9, 0), opus]),
        // This file does not tell its length.
        ("live.webm", 1_608_000, vec![video(1, Codec::Vp9, 0), opus]),
        ("h264.mkv", 1_623_000, vec![h264, aac]),
        (
            "cbr.mp3",
            1_600_000,
            vec![sound(1, Codec::Mp3, 0, 44_100, 1)],
        ),
        (
            "plain.mp3",
            1_645_714,
            vec![sound(1, Codec::Mp3, 0, 44_100, 1)],
        ),
        (
            "sound.flac",
            800_000,
            vec![sound(1, Codec::Flac, 34, 8000, 1)],
        ),
        (
            "sound.wav",
            100_000,
            vec![sound(1, Codec::Pcm(PcmFormat::S16Le), 0, 44_100, 1)],
        ),
        (
            "sound.opus",
            1_600_000,
            vec![sound(1, Codec::Opus, 19, 48_000, 1)],
        ),
    ];
    for (name, duration, tracks) in cases {
        let demuxer = open_bytes(file(name)).unwrap();
        assert_eq!(demuxer.duration(), Some(duration), "{name}");
        let found: Vec<_> = demuxer
            .tracks()
            .iter()
            .map(|track| {
                (
                    track.id,
                    track.codec,
                    track.setup.len(),
                    track.width,
                    track.height,
                    track.sample_rate,
                    track.channels,
                )
            })
            .collect();
        assert_eq!(found, tracks, "{name}");
    }
    let vorbis = open_bytes(file("vorbis.ogg")).unwrap();
    let webm = open_bytes(file("vp8.webm")).unwrap();
    // The files differ in the comment header only, which names the program that wrote it.
    assert_eq!(vorbis.tracks()[0].setup[0], 2);
    assert_eq!(webm.tracks()[1].setup[..2], vorbis.tracks()[0].setup[..2]);
}

#[test]
fn seeks_go_to_the_last_keyframe() {
    for (name, data) in FILES {
        let mut demuxer = open_bytes(data).unwrap();
        let all = all_packets(&mut *demuxer);
        let tracks = demuxer.tracks().to_vec();
        let main = tracks
            .iter()
            .find(|track| track.codec.is_video())
            .unwrap_or(&tracks[0]);
        // Sound starts a little earlier, for the sake of its decoder.
        let preroll = match main.codec.is_video() || *name == "sound.wav" {
            true => 0,
            false => 100_000,
        };
        for time in [
            1_000_000, 0, 1_590_000, 480_000, 479_999, 130_000, 9_000_000, -5,
        ] {
            let found = demuxer.seek(time).unwrap();
            let packets = all_packets(&mut *demuxer);
            let whole = of_track(&all, main.id);
            let wanted = whole
                .iter()
                .rev()
                .find(|packet| packet.keyframe && packet.pts <= time.max(0) - preroll)
                .unwrap_or(&whole[0]);
            let place = format!("{name}, seek to {time}, found {found}");
            assert!((found - wanted.pts.max(0)).abs() <= 1, "{place}");
            for track in &tracks {
                // Everything from the first packet on must be the same as without a seek.
                let after = of_track(&packets, track.id);
                let whole = of_track(&all, track.id);
                assert!(!after.is_empty() || track.id != main.id, "{place}");
                let start = whole.len() - after.len();
                for (after, whole) in after.iter().zip(&whole[start..]) {
                    assert!((after.pts - whole.pts).abs() <= 1, "{place}");
                    assert_eq!(after.data, whole.data, "{place}");
                    assert_eq!(after.keyframe, whole.keyframe, "{place}");
                }
                if let Some(first) = after.first() {
                    assert!(first.keyframe, "{place}");
                    if track.id == main.id {
                        assert!((first.pts - wanted.pts).abs() <= 1, "{place}");
                    }
                    // In fragments and clusters, the sound may start one packet after the picture.
                    assert!(first.pts <= found + 25_000, "{place}: {}", first.pts);
                }
            }
        }
    }
}

#[test]
fn interruptions_lose_nothing() {
    for (name, data) in FILES {
        let all = all_packets(&mut *open_bytes(data).unwrap());
        let mut seed = 1;
        let mut demuxer = loop {
            // An interrupted attempt to open leaves nothing, so this takes several attempts.
            let mut memory = Memory::new(data);
            memory.interrupt = Some(Random(seed));
            seed += 1;
            match open(Box::new(memory)) {
                Ok(demuxer) => break demuxer,
                Err(error) => assert_eq!(error.kind(), io::ErrorKind::Interrupted, "{name}"),
            }
        };
        let mut packets = Vec::new();
        loop {
            match demuxer.next_packet() {
                Ok(Some(packet)) => packets.push(packet),
                Ok(None) => break,
                Err(error) => assert_eq!(error.kind(), io::ErrorKind::Interrupted, "{name}"),
            }
        }
        assert!(packets == all, "{name}");
    }
}

/// The bytes of a file with a lot of nothing inserted, which only a jump can pass quickly.
struct Sparse {
    data: Vec<u8>,
    gap_start: u64,
    gap: u64,
    position: u64,
    costs: Arc<Costs>,
}

impl Read for Sparse {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let length = self.data.len() as u64 + self.gap;
        let mut count = 0;
        while count < buffer.len() && self.position < length {
            buffer[count] = if self.position < self.gap_start {
                self.data[self.position as usize]
            } else if self.position < self.gap_start + self.gap {
                0
            } else {
                self.data[(self.position - self.gap) as usize]
            };
            count += 1;
            self.position += 1;
        }
        self.costs.bytes.fetch_add(count as u64, Ordering::Relaxed);
        Ok(count)
    }
}

impl Seek for Sparse {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        self.costs.jumps.fetch_add(1, Ordering::Relaxed);
        let SeekFrom::Start(position) = to else {
            return Err(io::ErrorKind::Unsupported.into());
        };
        self.position = position;
        Ok(position)
    }
}

impl Source for Sparse {
    fn len(&self) -> Option<u64> {
        Some(self.data.len() as u64 + self.gap)
    }
}

#[test]
fn opening_jumps_over_the_samples() {
    // Makes the 'mdat' box, which comes before 'moov', 3 GB longer.
    let mut data = file("plain.mp4").to_vec();
    let mdat = data.windows(4).position(|name| name == b"mdat").unwrap() - 4;
    let size = u32::from_be_bytes(data[mdat..mdat + 4].try_into().unwrap());
    let gap = 3 << 30;
    data[mdat..mdat + 4].copy_from_slice(&(size + gap).to_be_bytes());
    let costs = Arc::new(Costs::default());
    let mut demuxer = open(Box::new(Sparse {
        data,
        gap_start: u64::from(size) + mdat as u64,
        gap: gap.into(),
        position: 0,
        costs: costs.clone(),
    }))
    .unwrap();
    assert_eq!(costs.jumps.load(Ordering::Relaxed), 1);
    assert_eq!(all_packets(&mut *demuxer).len(), 110);
    assert_eq!(costs.jumps.load(Ordering::Relaxed), 2);
    assert!(costs.bytes.load(Ordering::Relaxed) < 200_000);
}

#[test]
fn small_files_need_no_jump() {
    for (name, data) in FILES {
        let memory = Memory::new(data);
        let costs = memory.costs.clone();
        let mut demuxer = open(Box::new(memory)).unwrap();
        all_packets(&mut *demuxer);
        assert_eq!(costs.jumps.load(Ordering::Relaxed), 0, "{name}");
        assert_eq!(costs.bytes.load(Ordering::Relaxed), data.len() as u64);
    }
}

#[test]
fn streams_without_a_length() {
    for (name, data) in FILES {
        let all = all_packets(&mut *open_bytes(data).unwrap());
        let mut memory = Memory::new(data);
        memory.known_length = false;
        let packets = all_packets(&mut *open(Box::new(memory)).unwrap());
        assert!(packets == all, "{name}");
    }
}

/// Pushes a file in pieces, and returns the tracks of each `Init` and all packets.
fn push_pieces(
    parser: &mut SegmentParser,
    data: &[u8],
    mut piece: impl FnMut() -> usize,
) -> (Vec<Vec<Track>>, Vec<Packet>) {
    let mut inits = Vec::new();
    let mut packets = Vec::new();
    let mut rest = data;
    while !rest.is_empty() {
        let (bytes, after) = rest.split_at(piece().min(rest.len()));
        rest = after;
        for event in parser.push(bytes).unwrap() {
            match event {
                SegmentEvent::Init { tracks, .. } => inits.push(tracks),
                SegmentEvent::Packets(more) => {
                    assert!(!more.is_empty());
                    packets.extend(more);
                }
            }
        }
    }
    (inits, packets)
}

#[test]
fn segments_match_files() {
    for (name, kind) in [
        ("fragments.mp4", SegmentKind::Mp4),
        ("sidx.mp4", SegmentKind::Mp4),
        ("vp9.webm", SegmentKind::WebM),
        ("live.webm", SegmentKind::WebM),
        ("cues.webm", SegmentKind::WebM),
        ("vp8.webm", SegmentKind::WebM),
    ] {
        let data = file(name);
        let mut demuxer = open_bytes(data).unwrap();
        let all = all_packets(&mut *demuxer);
        let mut random = Random(7);
        for round in 0..4 {
            let mut parser = SegmentParser::new(kind);
            let (inits, packets) = push_pieces(&mut parser, data, || match round {
                0 => 1,
                1 => usize::MAX,
                2 => 1 + random.below(20),
                _ => 1 + random.below(5000),
            });
            assert_eq!(inits, [demuxer.tracks()], "{name}");
            for track in demuxer.tracks() {
                assert!(
                    of_track(&packets, track.id) == of_track(&all, track.id),
                    "{name}"
                );
            }
            assert!(!parser.is_inside_segment(), "{name}");
        }
    }
}

#[test]
fn segment_packets_come_as_soon_as_possible() {
    let data = file("fragments.mp4");
    let mut parser = SegmentParser::new(SegmentKind::Mp4);
    let moof = data.windows(4).position(|name| name == b"moof").unwrap() - 4;
    let mdat = data.windows(4).position(|name| name == b"mdat").unwrap() + 4;
    let events = parser.push(&data[..moof]).unwrap();
    assert!(matches!(events[..], [SegmentEvent::Init { .. }]));
    assert!(!parser.is_inside_segment());
    let first = &all_packets(&mut *open_bytes(data).unwrap())[0];
    let end = mdat + first.data.len();
    assert_eq!(parser.push(&data[moof..end - 1]), Ok(Vec::new()));
    assert!(parser.is_inside_segment());
    let events = parser.push(&data[end - 1..end]).unwrap();
    assert!(events == [SegmentEvent::Packets(vec![first.clone()])]);
}

#[test]
fn segments_after_a_reset() {
    for (name, kind, start) in [
        ("fragments.mp4", SegmentKind::Mp4, &b"moof"[..]),
        (
            "live.webm",
            SegmentKind::WebM,
            &[0x1f, 0x43, 0xb6, 0x75][..],
        ),
    ] {
        let data = file(name);
        let header = if kind == SegmentKind::Mp4 { 4 } else { 0 };
        let starts: Vec<usize> = data
            .windows(4)
            .enumerate()
            .filter(|(_, bytes)| *bytes == start)
            .map(|(position, _)| position - header)
            .collect();
        let mut parser = SegmentParser::new(kind);
        let mut whole = SegmentParser::new(kind);
        whole.push(&data[..starts[0]]).unwrap();
        let (_, first) = push_pieces(&mut whole, &data[starts[0]..starts[1]], || usize::MAX);
        // Stops within the second segment, and then appends the first one without its header.
        parser.push(&data[..starts[1] + 500]).unwrap();
        parser.reset();
        let (inits, packets) = push_pieces(&mut parser, &data[starts[0]..starts[1]], || 100);
        assert!(inits.is_empty());
        assert!(packets == first, "{name}");
        // Going back needs no reset at the end of a segment.
        let (_, packets) = push_pieces(&mut parser, &data[starts[0]..starts[1]], || 100);
        assert!(packets == first, "{name}");
        // Another header can follow too.
        let (inits, _) = push_pieces(&mut parser, data, || 1000);
        assert_eq!(inits.len(), 1);
    }
}

#[test]
fn broken_segments() {
    let data = file("fragments.mp4");
    let moof = data.windows(4).position(|name| name == b"moof").unwrap() - 4;
    let mut parser = SegmentParser::new(SegmentKind::Mp4);
    let error = parser.push(&data[moof..]).unwrap_err();
    assert_eq!(
        error.to_string(),
        "a media segment before any initialization segment"
    );
    assert_eq!(parser.push(&[]), Err(error));
    parser.reset();
    assert_eq!(parser.push(&data[..moof]).unwrap().len(), 1);

    let mut parser = SegmentParser::new(SegmentKind::WebM);
    assert!(parser.push(data).is_err());
}

/// Replaces the last occurrence. The names of formats can also be in the first box of a file.
fn replace(data: &[u8], from: &[u8], to: &[u8]) -> Vec<u8> {
    let mut data = data.to_vec();
    let position = data
        .windows(from.len())
        .rposition(|bytes| bytes == from)
        .unwrap();
    data[position..position + to.len()].copy_from_slice(to);
    data
}

#[test]
fn unsupported_tracks() {
    for (name, codec, message) in [
        ("vp9.mp4", b"vp09", "video format \"zzzz\" is not supported"),
        ("av1.mp4", b"av01", "video format \"zzzz\" is not supported"),
    ] {
        let error = open_bytes(&replace(file(name), codec, b"zzzz"))
            .err()
            .unwrap();
        assert_eq!(error.kind(), io::ErrorKind::Unsupported);
        assert_eq!(error.to_string(), message);
    }
    for (kind, message) in [
        (b"encv", "encrypted video"),
        (b"hvc1", "HEVC video is not supported"),
    ] {
        let error = open_bytes(&replace(file("vp9.mp4"), b"vp09", kind))
            .err()
            .unwrap();
        assert_eq!(error.kind(), io::ErrorKind::Unsupported);
        assert_eq!(error.to_string(), message);
        // The sound of such a file still plays.
        let mut demuxer = open_bytes(&replace(file("plain.mp4"), b"avc1", kind)).unwrap();
        assert_eq!(demuxer.tracks().len(), 1);
        assert_eq!(demuxer.tracks()[0].codec, Codec::Aac);
        assert_eq!(all_packets(&mut *demuxer).len(), 70);
    }
    let error = open_bytes(&replace(file("opus.mp4"), b"Opus", b"enca"))
        .err()
        .unwrap();
    assert_eq!(error.to_string(), "encrypted sound");
    for rubbish in [&b""[..], b"x", b"<!DOCTYPE html><html></html>", &[0; 5000]] {
        let error = open_bytes(rubbish).err().unwrap();
        assert_eq!(error.kind(), io::ErrorKind::Unsupported);
    }
}

#[test]
fn ogg_links_follow_each_other() {
    let mut data = file("vorbis.ogg").to_vec();
    data.extend(file("sound.opus"));
    let mut demuxer = open_bytes(&data).unwrap();
    assert_eq!(demuxer.tracks()[0].codec, Codec::Vorbis);
    // The end of the last link tells nothing about the length of all.
    assert_eq!(demuxer.duration(), None);
    let packets = all_packets(&mut *demuxer);
    let changes: Vec<_> = packets
        .iter()
        .filter_map(|packet| Some((packet.pts, packet.new_track.as_ref()?.codec)))
        .collect();
    assert_eq!(changes, [(1_600_000 - 6500, Codec::Opus)]);
    let last = packets.last().unwrap();
    assert_eq!(last.pts + last.duration, 3_200_000);
    // Back in the first link, the decoder must change again.
    demuxer.seek(0).unwrap();
    let first = demuxer.next_packet().unwrap().unwrap();
    assert_eq!(first.new_track.unwrap().codec, Codec::Vorbis);
}

/// Damages files in many ways. Nothing may panic, hang or go back in time.
#[test]
fn damaged_files() {
    const ROUNDS: usize = 300;
    for (name, original) in FILES {
        let mut random = Random(0x5eed);
        for round in 0..ROUNDS {
            let mut data = original.to_vec();
            // The headers are where most damage matters.
            let area = [300, 1500, data.len()][random.below(3)].min(data.len());
            let at_end = random.below(4) == 0;
            for _ in 0..random.below(6) {
                let mut position = random.below(area);
                if at_end {
                    position = data.len() - 1 - position;
                }
                data[position] = match random.below(4) {
                    0 => 0,
                    1 => 0xff,
                    2 => data[position] ^ 1 << random.below(8),
                    _ => random.below(256) as u8,
                };
            }
            let position = random.below(data.len());
            let end = (position + random.below(100)).min(data.len());
            match round % 4 {
                0 => data.truncate(position),
                1 => drop(data.drain(position..end)),
                2 => data.extend_from_within(position..end),
                _ => (),
            }
            let place = format!("{name}, round {round}");
            let mut memory = Memory::new(&data);
            memory.known_length = random.below(4) > 0;
            if let Ok(mut demuxer) = open(Box::new(memory)) {
                read_damaged(&mut *demuxer, &place);
            }
            let kind = if original[0] == 0x1a {
                SegmentKind::WebM
            } else {
                SegmentKind::Mp4
            };
            let mut parser = SegmentParser::new(kind);
            for piece in data.chunks(1 + random.below(3000)) {
                if parser.push(piece).is_err() {
                    break;
                }
            }
        }
    }
}

fn read_damaged(demuxer: &mut dyn Demuxer, place: &str) {
    let mut times = BTreeMap::new();
    let mut count = 0;
    while let Ok(Some(packet)) = demuxer.next_packet() {
        let last = times.insert(packet.track, packet.dts);
        assert!(last.is_none_or(|last| last <= packet.dts), "{place}");
        assert!(packet.duration >= 0, "{place}");
        count += 1;
        assert!(count < 100_000, "{place}");
    }
    for time in [0, 700_000, 5_000_000, i64::MAX] {
        if demuxer.seek(time).is_ok() {
            let _ = demuxer.next_packet();
        }
    }
}
