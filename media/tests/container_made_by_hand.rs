//! Tests what ffmpeg does not write, with small files that are put together here.

use std::io::{self, Cursor, Read, Seek, SeekFrom};

use rustyweb_media::container::segment::{SegmentEvent, SegmentKind, SegmentParser};
use rustyweb_media::container::{Demuxer, Source, open};
use rustyweb_media::{Codec, Look, Packet, Transfer, Turn};

struct Memory(Cursor<Vec<u8>>);

impl Read for Memory {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        self.0.read(buffer)
    }
}

impl Seek for Memory {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        self.0.seek(to)
    }
}

impl Source for Memory {
    fn len(&self) -> Option<u64> {
        Some(self.0.get_ref().len() as u64)
    }
}

fn open_bytes(data: Vec<u8>) -> io::Result<Box<dyn Demuxer>> {
    open(Box::new(Memory(Cursor::new(data))))
}

fn all_packets(demuxer: &mut dyn Demuxer) -> Vec<Packet> {
    std::iter::from_fn(|| demuxer.next_packet().unwrap()).collect()
}

fn mp4_box(kind: &[u8; 4], body: &[&[u8]]) -> Vec<u8> {
    let body = body.concat();
    let mut bytes = (body.len() as u32 + 8).to_be_bytes().to_vec();
    bytes.extend(kind);
    bytes.extend(body);
    bytes
}

fn numbers(numbers: &[u32]) -> Vec<u8> {
    numbers
        .iter()
        .flat_map(|number| number.to_be_bytes())
        .collect()
}

/// A track of VP9 video, or of FLAC sound, with 1000 ticks per second.
struct TrackBoxes<'a> {
    id: u32,
    video: bool,
    descriptions: &'a [[u8; 4]],
    edits: &'a [[u32; 3]],
    /// The first five numbers of the transformation matrix.
    matrix: [i32; 5],
    /// Boxes after the fields of each description of video.
    more: Vec<u8>,
    tables: Vec<Vec<u8>>,
}

fn trak(track: &TrackBoxes) -> Vec<u8> {
    let mut tkhd = numbers(&[0, 0, 0, track.id, 0, 0]);
    tkhd.extend([0; 16]);
    tkhd.extend(
        track
            .matrix
            .iter()
            .flat_map(|part| (part << 16).to_be_bytes()),
    );
    tkhd.extend([0; 16]);
    tkhd.extend(numbers(&[64 << 16, 48 << 16]));
    let entries: Vec<_> = track
        .descriptions
        .iter()
        .map(|kind| {
            let mut entry = vec![0; 6];
            entry.extend([0, 1]);
            if track.video {
                entry.extend([0; 16]);
                entry.extend([0, 64, 0, 48]);
                entry.extend([0; 50]);
                entry.extend(&track.more);
            } else {
                entry.extend([0; 8]);
                entry.extend([0, 1, 0, 16, 0, 0, 0, 0]);
                entry.extend(numbers(&[8000 << 16]));
            }
            mp4_box(kind, &[&entry])
        })
        .collect();
    let handler: &[u8] = if track.video { b"vide" } else { b"soun" };
    let mut elst = numbers(&[0, track.edits.len() as u32]);
    elst.extend(track.edits.iter().flat_map(|edit| numbers(edit)));
    let stsd = mp4_box(
        b"stsd",
        &[&numbers(&[0, entries.len() as u32]), &entries.concat()],
    );
    mp4_box(
        b"trak",
        &[
            &mp4_box(b"tkhd", &[&tkhd]),
            &mp4_box(b"edts", &[&mp4_box(b"elst", &[&elst])]),
            &mp4_box(
                b"mdia",
                &[
                    &mp4_box(b"mdhd", &[&numbers(&[0, 0, 0, 1000, 0, 0])]),
                    &mp4_box(b"hdlr", &[&[0; 8], handler, &[0; 13]]),
                    &mp4_box(
                        b"minf",
                        &[&mp4_box(b"stbl", &[&stsd, &track.tables.concat()])],
                    ),
                ],
            ),
        ],
    )
}

fn moov(tracks: &[TrackBoxes], more: &[u8]) -> Vec<u8> {
    let tracks: Vec<_> = tracks.iter().map(trak).collect();
    let mut mvhd = numbers(&[0, 0, 0, 1000, 0]);
    mvhd.extend([0; 80]);
    mp4_box(
        b"moov",
        &[&mp4_box(b"mvhd", &[&mvhd]), &tracks.concat(), more],
    )
}

#[test]
fn direction_and_light_in_mp4() {
    let colr = |transfer| mp4_box(b"colr", &[b"nclx", &[0, 9, 0, transfer, 0, 9, 0]]);
    let vpcc = |transfer| mp4_box(b"vpcC", &[&[1, 0, 0, 0, 2, 51, 0xa2, 9, transfer, 9, 0, 0]]);
    let cases = [
        ([1, 0, 0, 0, 1], Turn::None, vec![], Transfer::Sdr),
        ([0, 1, 0, -1, 0], Turn::Right, colr(1), Transfer::Sdr),
        ([-1, 0, 0, 0, -1], Turn::Half, colr(16), Transfer::Pq),
        ([0, -1, 0, 1, 0], Turn::Left, vpcc(18), Transfer::Hlg),
        ([0, 0, 0, 0, 0], Turn::None, vpcc(16), Transfer::Pq),
    ];
    for (matrix, turn, more, transfer) in cases {
        let track = TrackBoxes {
            id: 1,
            video: true,
            descriptions: &[*b"vp09"],
            edits: &[],
            matrix,
            more,
            tables: vec![
                mp4_box(b"stts", &[&numbers(&[0, 1, 1, 40])]),
                mp4_box(b"stsc", &[&numbers(&[0, 1, 1, 1, 1])]),
                mp4_box(b"stsz", &[&numbers(&[0, 0, 1, 1])]),
                mp4_box(b"stco", &[&numbers(&[0, 1, 16])]),
            ],
        };
        let mut file = mp4_box(b"ftyp", &[]);
        file.extend(mp4_box(b"mdat", &[&[1]]));
        file.extend(moov(&[track], &[]));
        let demuxer = open_bytes(file).unwrap();
        let track = &demuxer.tracks()[0];
        assert_eq!(track.look, Look { turn, transfer });
        assert_eq!((track.width, track.height), turn.apply((64, 48)));
    }
}

#[test]
fn unusual_sample_tables() {
    // Two chunks of three samples each, with sizes 1 to 6, 40 ticks apart.
    let data: Vec<u8> = (0..21).collect();
    let first = 16;
    let offsets = |wide: bool| {
        let positions = [first, first + 6];
        if wide {
            mp4_box(
                b"co64",
                &[&numbers(&[0, 2, 0, positions[0], 0, positions[1]])],
            )
        } else {
            mp4_box(b"stco", &[&numbers(&[0, 2, positions[0], positions[1]])])
        }
    };
    let sizes: [Vec<u8>; 4] = [
        mp4_box(b"stsz", &[&numbers(&[0, 0, 6, 1, 2, 3, 4, 5, 6])]),
        mp4_box(
            b"stz2",
            &[&numbers(&[0, 16, 6]), &[0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6]],
        ),
        mp4_box(b"stz2", &[&numbers(&[0, 8, 6]), &[1, 2, 3, 4, 5, 6]]),
        mp4_box(b"stz2", &[&numbers(&[0, 4, 6]), &[0x12, 0x34, 0x56]]),
    ];
    for (index, sizes) in sizes.into_iter().enumerate() {
        let tables = vec![
            mp4_box(b"stts", &[&numbers(&[0, 1, 6, 40])]),
            // Old writers put negative numbers into version 0.
            mp4_box(b"ctts", &[&numbers(&[0, 3, 2, 40, 1, -40i32 as u32, 3, 0])]),
            mp4_box(b"stsc", &[&numbers(&[0, 2, 1, 3, 1, 2, 3, 2])]),
            sizes,
            offsets(index % 2 == 0),
            mp4_box(b"stss", &[&numbers(&[0, 2, 1, 4])]),
        ];
        let track = TrackBoxes {
            id: 7,
            video: true,
            descriptions: &[*b"vp09", *b"vp08"],
            // Nothing for half a second, and then the track without its first 40 ms.
            matrix: [1, 0, 0, 0, 1],
            more: Vec::new(),
            edits: &[[500, u32::MAX, 1 << 16], [200, 40, 1 << 16]],
            tables,
        };
        let mut file = mp4_box(b"ftyp", &[]);
        file.extend(mp4_box(b"mdat", &[&data]));
        file.extend(moov(&[track], &[]));
        let mut demuxer = open_bytes(file).unwrap();
        assert_eq!(demuxer.duration(), Some(700_000));
        let track = &demuxer.tracks()[0];
        assert_eq!((track.id, track.codec), (7, Codec::Vp9));
        assert_eq!((track.width, track.height), (64, 48));

        let packets = all_packets(&mut *demuxer);
        let pts: Vec<_> = packets.iter().map(|packet| packet.pts / 1000).collect();
        assert_eq!(pts, [500, 540, 500, 580, 620, 660]);
        let dts: Vec<_> = packets.iter().map(|packet| packet.dts / 1000).collect();
        assert_eq!(dts, [420, 460, 500, 540, 580, 620]);
        let keys: Vec<_> = packets.iter().map(|packet| packet.keyframe).collect();
        assert_eq!(keys, [true, false, false, true, false, false]);
        let mut start = 0;
        for (index, packet) in packets.iter().enumerate() {
            assert_eq!(packet.data, data[start..=start + index]);
            start += index + 1;
        }
        // The second chunk is in another format.
        let changes: Vec<_> = packets
            .iter()
            .map(|packet| packet.new_track.as_ref().map(|track| track.codec))
            .collect();
        assert_eq!(changes, [None, None, None, Some(Codec::Vp8), None, None]);
        assert_eq!(demuxer.seek(600_000).unwrap(), 580_000);
        assert_eq!(all_packets(&mut *demuxer).len(), 3);
    }
}

#[test]
fn tables_that_promise_too_much() {
    // Millions of samples of one byte cost no memory, and the file ends after a few.
    let count = u32::MAX;
    let track = TrackBoxes {
        id: 1,
        video: true,
        descriptions: &[*b"vp09"],
        matrix: [1, 0, 0, 0, 1],
        more: Vec::new(),
        edits: &[],
        tables: vec![
            mp4_box(b"stts", &[&numbers(&[0, 1, count, 1])]),
            mp4_box(b"stsc", &[&numbers(&[0, 1, 1, count, 1])]),
            mp4_box(b"stsz", &[&numbers(&[0, 1, count])]),
            mp4_box(b"stco", &[&numbers(&[0, 1, 8])]),
        ],
    };
    let mut file = mp4_box(b"mdat", &[&[1; 100]]);
    file.extend(moov(&[track], &[]));
    let length = file.len();
    let mut demuxer = open_bytes(file).unwrap();
    assert_eq!(all_packets(&mut *demuxer).len(), length - 8);
    // Behind the end, a seek finds the last sample that the file really has.
    let last = length as i64 - 9;
    assert_eq!(demuxer.seek(i64::MAX).unwrap(), last * 1000);
    assert_eq!(all_packets(&mut *demuxer).len(), 1);
}

/// A fragment without times of its own, as old writers made them.
fn moof(sizes: &[u32], flags: u32) -> Vec<u8> {
    let trun = [&[0x201, sizes.len() as u32, 0][..], sizes].concat();
    let tfhd = numbers(&[0x2_0000 | 0x28, 1, 40, flags]);
    let mut moof = mp4_box(
        b"moof",
        &[
            &mp4_box(b"mfhd", &[&numbers(&[0, 1])]),
            &mp4_box(
                b"traf",
                &[
                    &mp4_box(b"tfhd", &[&tfhd]),
                    &mp4_box(b"trun", &[&numbers(&trun)]),
                ],
            ),
        ],
    );
    let offset = moof.len() as u32 + 8;
    let place = moof.len() - 4 * sizes.len() - 4;
    moof[place..place + 4].copy_from_slice(&offset.to_be_bytes());
    moof
}

#[test]
fn fragments_without_times() {
    let mvex = mp4_box(
        b"mvex",
        &[&mp4_box(b"trex", &[&numbers(&[0, 1, 1, 0, 0, 0])])],
    );
    let track = TrackBoxes {
        id: 1,
        video: true,
        descriptions: &[*b"vp09"],
        matrix: [1, 0, 0, 0, 1],
        more: Vec::new(),
        edits: &[],
        tables: Vec::new(),
    };
    let mut file = moov(&[track], &mvex);
    let start = file.len();
    for (number, flags) in [(1, 0), (2, 1 << 16), (3, 0), (4, 1 << 16)] {
        file.extend(moof(&[1, 2], flags));
        file.extend(mp4_box(b"mdat", &[&[number; 3]]));
    }
    let expected: Vec<_> = (0..8)
        .map(|index: i64| {
            (
                index * 40_000,
                vec![index as u8 / 2 + 1; index as usize % 2 + 1],
            )
        })
        .collect();
    let simple = |packets: &[Packet]| -> Vec<_> {
        packets
            .iter()
            .map(|packet| (packet.pts, packet.data.clone()))
            .collect()
    };
    let mut demuxer = open_bytes(file.clone()).unwrap();
    assert_eq!(demuxer.duration(), None);
    assert_eq!(simple(&all_packets(&mut *demuxer)), expected);
    // The keyframe of the last fragment is in the one before.
    assert_eq!(demuxer.seek(310_000).unwrap(), 200_000);
    assert_eq!(simple(&all_packets(&mut *demuxer)), expected[5..]);
    let mut demuxer = open_bytes(file.clone()).unwrap();
    assert_eq!(demuxer.seek(310_000).unwrap(), 200_000);
    assert_eq!(simple(&all_packets(&mut *demuxer)), expected[5..]);

    let mut parser = SegmentParser::new(SegmentKind::Mp4);
    parser.push(&file[..start]).unwrap();
    let events = parser.push(&file[start..]).unwrap();
    let [SegmentEvent::Packets(packets)] = &events[..] else {
        panic!("{events:?}");
    };
    assert_eq!(simple(packets), expected);
}

fn element(id: u32, body: &[u8]) -> Vec<u8> {
    let mut bytes: Vec<u8> = id
        .to_be_bytes()
        .into_iter()
        .skip_while(|&byte| byte == 0)
        .collect();
    bytes.extend((0x1000_0000 | body.len() as u32).to_be_bytes());
    bytes.extend(body);
    bytes
}

/// Starts an element whose size is not known.
fn open_element(id: u32) -> Vec<u8> {
    let mut bytes = id.to_be_bytes().to_vec();
    bytes.push(0xff);
    bytes
}

const LACING: [u8; 4] = [0, 0x02, 0x06, 0x04];

#[test]
fn laced_blocks() {
    // Uncompressed sound with 1000 samples per second, so each byte lasts one tick.
    let track = [
        element(0xd7, &[1]),
        element(0x83, &[2]),
        element(0x86, b"A_PCM/INT/LIT"),
        element(
            0xe1,
            &[
                element(0xb5, &1000f32.to_be_bytes()),
                element(0x6264, &[8]),
                element(0x9f, &[1]),
            ]
            .concat(),
        ),
        // The writer removed the byte 9 from the front of each frame.
        element(
            0x6d80,
            &element(
                0x6240,
                &element(
                    0x5034,
                    &[element(0x4254, &[3]), element(0x4255, &[9])].concat(),
                ),
            ),
        ),
    ]
    .concat();
    let sound: Vec<u8> = (0..700).map(|index| index as u8).collect();
    let block = |ticks: u8, flags: u8, parts: &[&[u8]]| -> Vec<u8> {
        [&[0x81, 0, ticks, flags][..], &parts.concat()].concat()
    };
    let start = [
        element(0x1a45_dfa3, &element(0x4282, b"webm")),
        open_element(0x1853_8067),
        element(0x1654_ae6b, &element(0xae, &track)),
        open_element(0x1f43_b675),
        element(0xe7, &[10]),
        // No lacing.
        element(0xa3, &block(0, 0x80 | LACING[0], &[&sound[..5]])),
        // Three frames of 300, 255 and 5 bytes. The sizes are sums of bytes.
        element(
            0xa3,
            &block(
                10,
                0x80 | LACING[1],
                &[&[2, 255, 45, 255, 0], &sound[..560]],
            ),
        ),
        // Sizes 300, 310 and 10 as a number and a difference.
        element(
            0xa3,
            &block(
                20,
                0x80 | LACING[2],
                &[&[2, 0x41, 0x2c, 0x80 | (63 + 10)], &sound[..620]],
            ),
        ),
        // Another cluster of unknown size ends the first one.
        open_element(0x1f43_b675),
        element(0xe7, &[100]),
        // Equal frames, in a group that says how much of the end is padding.
        element(
            0xa0,
            &[
                element(0xa1, &block(1, LACING[3], &[&[3], &sound[..8]])),
                element(0x75a2, &2_000_000u32.to_be_bytes()),
            ]
            .concat(),
        ),
        // An empty lace is broken, and must not hurt what follows.
        element(0xa3, &block(2, 0x80 | LACING[1], &[&[200, 255]])),
        element(0xa3, &block(3, 0x80, &[&sound[..1]])),
    ]
    .concat();
    let mut demuxer = open_bytes(start.clone()).unwrap();
    let packets = all_packets(&mut *demuxer);
    let found: Vec<_> = packets
        .iter()
        .map(|packet| {
            assert_eq!(packet.data[0], 9);
            (packet.pts, packet.duration, packet.data.len())
        })
        .collect();
    let milliseconds = [
        (10, 6, 6),
        (20, 301, 301),
        (321, 256, 256),
        (577, 6, 6),
        (30, 301, 301),
        (331, 311, 311),
        (642, 11, 11),
        (101, 3, 3),
        (104, 3, 3),
        (107, 3, 3),
        (110, 1, 3),
        (103, 2, 2),
    ];
    assert_eq!(
        found,
        milliseconds.map(|(pts, duration, size)| (pts * 1000, duration * 1000, size))
    );
    assert_eq!(packets[2].data[1..], sound[300..555]);
    assert_eq!(packets[5].data[1..], sound[300..610]);
}

#[test]
fn rubbish_between_clusters() {
    let track = [
        element(0xd7, &[1]),
        element(0x83, &[1]),
        element(0x86, b"V_VP8"),
        element(
            0xe0,
            &[
                element(0xb0, &[100]),
                element(0xba, &[50]),
                // The left 20 columns are hidden, and the shape is 2 to 1.
                element(0x54cc, &[20]),
                element(0x54b0, &[2]),
                element(0x54ba, &[1]),
                element(0x54b2, &[3]),
                element(0x55b0, &element(0x55ba, &[16])),
            ]
            .concat(),
        ),
    ]
    .concat();
    let cluster = |ticks: u8| {
        element(
            0x1f43_b675,
            &[
                element(0xe7, &[ticks]),
                element(0xa3, &[0x81, 0, 0, 0x80, ticks]),
            ]
            .concat(),
        )
    };
    let file = [
        element(0x1a45_dfa3, &[]),
        open_element(0x1853_8067),
        element(0x1654_ae6b, &element(0xae, &track)),
        cluster(1),
        vec![0; 100_000],
        cluster(2),
        vec![0x1f, 0x43, 0xb6, 0x75, 0, 1, 2],
        cluster(3),
    ]
    .concat();
    let mut demuxer = open_bytes(file).unwrap();
    let track = &demuxer.tracks()[0];
    assert_eq!((track.width, track.height), (100, 50));
    assert_eq!(track.look.transfer, Transfer::Pq);
    let packets = all_packets(&mut *demuxer);
    let found: Vec<_> = packets.iter().map(|packet| packet.data.clone()).collect();
    assert_eq!(found, [[1], [2], [3]]);
}

#[test]
fn mp3_with_tags_and_rubbish() {
    let sound = include_bytes!("data/plain.mp3");
    let count = all_packets(&mut *open_bytes(sound.to_vec()).unwrap()).len();
    let mut tag = b"ID3\x04\0\0\0\0\x07\x68".to_vec();
    tag.extend([0; 1000]);
    let mut file = tag.clone();
    // Zeros after the tag, and what looks like a frame but has nothing after it.
    file.extend([0; 500]);
    file.extend([0xff, 0xfb, 0x90, 0]);
    file.extend([7; 3000]);
    file.extend(sound);
    file.extend([5; 400]);
    file.extend(&tag);
    file.extend(sound);
    file.extend(b"TAG");
    file.extend([0; 125]);
    let mut demuxer = open_bytes(file).unwrap();
    assert_eq!(demuxer.tracks()[0].codec, Codec::Mp3);
    let packets = all_packets(&mut *demuxer);
    assert_eq!(packets.len(), 2 * count);
    let sizes: usize = packets.iter().map(|packet| packet.data.len()).sum();
    assert_eq!(sizes, 2 * sound.len());
}
