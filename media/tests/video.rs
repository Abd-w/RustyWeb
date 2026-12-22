//! Decodes small files and compares every picture and its time with what ffmpeg made of the same file.
//!
//! `data/make-video.py` makes the files.

use rustyweb_media::video::{Picture, Subsampling, VideoDecoder, open, to_bgra};
use rustyweb_media::{Codec, Look, Micros, Track};

macro_rules! sample {
    ($name:literal, $kind:literal) => {
        Sample {
            name: $name,
            file: include_bytes!(concat!("data/", $name, ".", $kind)),
            hashes: include_str!(concat!("data/", $name, ".crc")),
        }
    };
}

struct Sample {
    name: &'static str,
    file: &'static [u8],
    /// The time and hash of each picture.
    hashes: &'static str,
}

const H264: Sample = sample!("video-h264", "mp4");
const H264_INTERLACED: Sample = sample!("video-h264-interlaced", "mp4");
const H264_10BIT: Sample = sample!("video-h264-10bit", "mp4");
const VP8: Sample = sample!("video-vp8", "ivf");
const VP9_10BIT: Sample = sample!("video-vp9-10bit", "ivf");
const VP9_RESIZE: Sample = sample!("video-vp9-resize", "ivf");
const AV1: Sample = sample!("video-av1", "ivf");
const AV1_10BIT: Sample = sample!("video-av1-10bit", "ivf");
const ALL: [Sample; 8] = [
    H264,
    H264_INTERLACED,
    H264_10BIT,
    VP8,
    VP9_10BIT,
    VP9_RESIZE,
    AV1,
    AV1_10BIT,
];

mod samples {
    //! The least that can read the files. The real readers are in `rustyweb_media::container`, with their own tests.

    use super::{Codec, Look, Micros, Track};

    pub type Packets = Vec<(Micros, Vec<u8>)>;

    pub fn track(codec: Codec, setup: Vec<u8>) -> Track {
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

    pub fn read(file: &[u8]) -> (Track, Packets) {
        if file.starts_with(b"DKIF") {
            read_ivf(file)
        } else {
            read_mp4(file)
        }
    }

    fn read_ivf(file: &[u8]) -> (Track, Packets) {
        let codec = match &file[8..12] {
            b"VP80" => Codec::Vp8,
            b"VP90" => Codec::Vp9,
            _ => Codec::Av1,
        };
        let number =
            |at: usize| i64::from(u32::from_le_bytes(file[at..at + 4].try_into().unwrap()));
        let (rate, scale) = (number(16), number(20));
        let mut packets = Vec::new();
        let mut at = 32;
        while at < file.len() {
            let end = at + 12 + number(at) as usize;
            let pts = number(at + 4) * 1_000_000 * scale / rate;
            packets.push((pts, file[at + 12..end].to_vec()));
            at = end;
        }
        (track(codec, Vec::new()), packets)
    }

    /// Reads an MP4 file with one H.264 track and no fragments.
    fn read_mp4(file: &[u8]) -> (Track, Packets) {
        let media = find(find(find(file, b"moov"), b"trak"), b"mdia");
        let scale = number(find(media, b"mdhd"), 12);
        let table = find(find(media, b"minf"), b"stbl");
        let entry = &find(table, b"stsd")[8..];
        let setup = find(&entry[86..], b"avcC").to_vec();

        let sizes = find(table, b"stsz");
        let count = number(sizes, 8) as usize;
        let chunks = find(table, b"stco");
        let runs = find(table, b"stsc");
        let mut offsets = Vec::new();
        for run in 0..number(runs, 4) as usize {
            let first = number(runs, 8 + run * 12);
            let after = match run + 1 < number(runs, 4) as usize {
                true => number(runs, 20 + run * 12),
                false => number(chunks, 4) + 1,
            };
            for chunk in first..after {
                let mut offset = number(chunks, 4 + chunk as usize * 4) as usize;
                for _ in 0..number(runs, 12 + run * 12) {
                    offsets.push(offset);
                    offset += number(sizes, 12 + (offsets.len() - 1) * 4) as usize;
                }
            }
        }

        let durations = expand(find(table, b"stts"));
        let mut delays = vec![0; count];
        if let Some(delay) = boxes(table).find(|(name, _)| name == b"ctts") {
            delays = expand(delay.1);
        }
        let edits = find(find(find(find(file, b"moov"), b"trak"), b"edts"), b"elst");
        let start = number(edits, 12);
        let mut dts = 0;
        let packets = (0..count).map(|index| {
            let pts = dts + delays[index] - start;
            dts += durations[index];
            let size = number(sizes, 12 + index * 4) as usize;
            let data = file[offsets[index]..offsets[index] + size].to_vec();
            (pts * 1_000_000 / scale, data)
        });
        let packets = packets.collect();
        (track(Codec::H264, setup), packets)
    }

    fn number(bytes: &[u8], at: usize) -> i64 {
        i64::from(u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap()))
    }

    fn boxes(mut bytes: &[u8]) -> impl Iterator<Item = (&[u8], &[u8])> {
        std::iter::from_fn(move || {
            if bytes.is_empty() {
                return None;
            }
            let (found, rest) = bytes.split_at(number(bytes, 0) as usize);
            bytes = rest;
            Some((&found[4..8], &found[8..]))
        })
    }

    fn find<'a>(bytes: &'a [u8], name: &[u8; 4]) -> &'a [u8] {
        boxes(bytes).find(|(found, _)| found == name).unwrap().1
    }

    /// One value per packet, from a table with a count for each value.
    fn expand(table: &[u8]) -> Vec<i64> {
        (0..number(table, 4) as usize)
            .flat_map(|run| {
                let count = number(table, 8 + run * 8) as usize;
                std::iter::repeat_n(number(table, 12 + run * 8), count)
            })
            .collect()
    }
}

/// The time and hash of a picture.
type Seen = (Micros, u32);

impl Sample {
    fn expected(&self) -> Vec<Seen> {
        let lines = self.hashes.lines().map(|line| {
            let (time, hash) = line.split_once(' ').unwrap();
            (
                time.parse().unwrap(),
                u32::from_str_radix(hash, 16).unwrap(),
            )
        });
        lines.collect()
    }

    fn check(&self) {
        let (track, packets) = samples::read(self.file);
        let expected = self.expected();
        let mut decoder = open(&track).unwrap();
        assert_eq!(
            decode(decoder.as_mut(), &packets),
            expected,
            "{}",
            self.name
        );

        // Again after the end, and after a seek that leaves pictures unseen.
        assert_eq!(
            decode(decoder.as_mut(), &packets),
            expected,
            "{}",
            self.name
        );
        for (pts, data) in &packets[..packets.len() / 2] {
            decoder.decode(data, *pts, &mut Vec::new()).unwrap();
        }
        decoder.reset();
        assert_eq!(
            decode(decoder.as_mut(), &packets),
            expected,
            "{}",
            self.name
        );
    }
}

fn decode(decoder: &mut dyn VideoDecoder, packets: &samples::Packets) -> Vec<Seen> {
    let mut pictures = Vec::new();
    for (pts, data) in packets {
        decoder.decode(data, *pts, &mut pictures).unwrap();
    }
    decoder.finish(&mut pictures);
    let seen = pictures.iter().map(|picture| (picture.pts, hash(picture)));
    seen.collect()
}

fn hash(picture: &Picture) -> u32 {
    let (width, height) = (picture.width as usize, picture.height as usize);
    assert_eq!(picture.subsampling, Subsampling::Yuv420);
    let half = (width.div_ceil(2), height.div_ceil(2));
    let mut crc = !0;
    for (plane, (width, height)) in picture.planes.iter().zip([(width, height), half, half]) {
        for row in plane.data.chunks(plane.stride).take(height) {
            for byte in &row[..width] {
                crc ^= u32::from(*byte);
                for _ in 0..8 {
                    crc = crc >> 1 ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
                }
            }
        }
    }
    !crc
}

#[test]
fn h264_with_pictures_out_of_order() {
    H264.check();
}

#[test]
fn h264_interlaced() {
    H264_INTERLACED.check();
}

#[test]
fn h264_with_10_bits() {
    H264_10BIT.check();
}

#[test]
fn vp8_with_an_odd_size() {
    VP8.check();
}

#[test]
fn vp9_with_10_bits() {
    VP9_10BIT.check();
}

#[test]
fn vp9_that_changes_its_size_between_keyframes() {
    VP9_RESIZE.check();
}

#[test]
fn av1_with_an_odd_size_and_film_grain() {
    AV1.check();
}

#[test]
fn av1_with_10_bits() {
    AV1_10BIT.check();
}

/// Pictures that come after a keyframe but are shown before it may need the ones before the keyframe.
#[test]
fn h264_starts_at_a_keyframe_that_others_refer_across() {
    let (track, packets) = samples::read(H264.file);
    let start = 9;
    let time = packets[start].0;
    assert!(
        packets[start + 1].0 < time,
        "nothing is shown before the keyframe"
    );
    let mut expected = H264.expected();
    expected.retain(|(pts, _)| *pts >= time);

    let mut decoder = open(&track).unwrap();
    let rest = packets[start..].to_vec();
    assert_eq!(decode(decoder.as_mut(), &rest), expected);
    decoder.reset();
    assert_eq!(decode(decoder.as_mut(), &rest), expected);
}

#[test]
fn damage_does_no_lasting_harm() {
    for sample in &ALL {
        let (track, packets) = samples::read(sample.file);
        let mut decoder = open(&track).unwrap();
        let mut pictures = Vec::new();
        let mut pixels = Vec::new();
        for round in 0..6 {
            for (index, (pts, data)) in packets.iter().enumerate() {
                let mut data = data.clone();
                // The numbers only have to spread the damage out.
                let at = (index * 7919 + round * 104_729) % data.len();
                let near = at % data.len().min(24);
                match (index + round) % 6 {
                    0 => data.truncate(at),
                    1 => data[at] ^= 0x55,
                    2 => data[near] ^= 1 << (at % 8),
                    _ => {}
                }
                let _ = decoder.decode(&data, *pts, &mut pictures);
            }
            decoder.reset();
        }
        for picture in &pictures {
            to_bgra(picture, &mut pixels);
            let size = picture.width as usize * picture.height as usize * 4;
            assert_eq!(pixels.len(), size, "{}", sample.name);
        }
        assert_eq!(
            decode(decoder.as_mut(), &packets),
            sample.expected(),
            "{}",
            sample.name
        );
    }
}

#[test]
fn refuses_very_large_pictures() {
    let mut pictures = Vec::new();

    let (track, mut packets) = samples::read(VP8.file);
    // The width and height are two bytes each.
    packets[0].1[6..10].copy_from_slice(&[0xff, 0x3f, 0xff, 0x3f]);
    let mut decoder = open(&track).unwrap();
    assert!(decoder.decode(&packets[0].1, 0, &mut pictures).is_err());

    let (track, mut packets) = samples::read(VP9_RESIZE.file);
    // These have the low bits of the width, and the high bits of the height.
    packets[0].1[5..8].fill(0xff);
    let mut decoder = open(&track).unwrap();
    let error = decoder.decode(&packets[0].1, 0, &mut pictures).unwrap_err();
    assert!(error.0.contains("too large"), "{}", error.0);
    assert!(pictures.is_empty());
}

#[test]
fn refuses_tracks_that_it_cannot_decode() {
    assert!(open(&samples::track(Codec::Opus, Vec::new())).is_err());
    assert!(open(&samples::track(Codec::H264, vec![1, 2, 3])).is_err());
}

/// Only large pictures are decoded on several cores. No file is this small and this large at once, so this makes one.
#[test]
fn vp9_is_the_same_on_several_cores() {
    use rusty_vp9::{
        BitReader, Error, Vp9Decoder, Vp9Encoder, Vp9EncoderConfig, parse_uncompressed_header,
    };

    let (width, height) = (2048usize, 1088usize);
    let mut encoder = Vp9Encoder::default();
    let config = Vp9EncoderConfig {
        crf: Some(20),
        speed: Some(6),
        ..Default::default()
    };
    encoder.configure(&config).unwrap();
    let mut packets = Vec::new();
    for time in 0..4 {
        // Shapes that move to the right and down, over the edges of the tiles.
        let plane = |scale: usize| -> Vec<u8> {
            (0..height / scale * (width / scale))
                .map(|index| {
                    let x = index % (width / scale) * scale + 1000 - 7 * time;
                    let y = index / (width / scale) * scale + 1000 - 3 * time;
                    ((x / 24 * (y / 40)) * 37 + x * y / 256) as u8
                })
                .collect()
        };
        let (y, u) = (plane(1), plane(2));
        let strides = [width, width / 2, width / 2];
        encoder
            .push_frame([&y, &u, &u], strides, width as u32, height as u32)
            .unwrap();
        while let Ok(packet) = encoder.next_packet() {
            packets.push(packet.data);
        }
    }
    assert_eq!(packets.len(), 4);
    let header = parse_uncompressed_header(&mut BitReader::new(&packets[0]), &[(0, 0); 8]).unwrap();
    assert!(header.tile_cols_log2 >= 2, "too few tiles for this test");

    let decode = |threads| -> Vec<Vec<Vec<u8>>> {
        let mut decoder = Vp9Decoder::with_threads(threads);
        packets
            .iter()
            .map(|packet| {
                decoder.push(packet, None).unwrap();
                let frame = decoder.next_frame().unwrap();
                assert!(matches!(decoder.next_frame(), Err(Error::Again)));
                frame.planes
            })
            .collect()
    };
    let expected = decode(1);
    assert!(expected[0] != expected[3]);
    for threads in [2, 3, 8] {
        assert!(decode(threads) == expected, "{threads} threads");
    }
}
