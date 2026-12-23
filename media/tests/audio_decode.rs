//! Decodes the first packets of files, and compares with what FFmpeg makes of them.
//!
//! A fixture holds, as little endian numbers: the rate and channels of the result, the first frame to compare, the
//! distance of the compared frames, how many samples are compared, the length of the setup, and the number of packets;
//! then the lengths of the packets with 16 bits each, the expected samples with 24 bits each, the setup and the packets.
//! `audio-sbr-random` and `audio-ps-random` are ordinary AAC with made up SBR and parametric stereo, because encoders use
//! only a small part of what these have.

use rustyweb_media::audio::{AudioDecoder, open};
use rustyweb_media::{Codec, Look, PcmFormat, Track};

struct Fixture {
    track: Track,
    packets: Vec<Vec<u8>>,
    rate: u32,
    channels: u32,
    first: usize,
    step: usize,
    expected: Vec<f32>,
}

fn load(name: &str, codec: Codec) -> Fixture {
    let path = format!("{}/tests/data/audio-{name}.bin", env!("CARGO_MANIFEST_DIR"));
    let data = std::fs::read(path).unwrap();
    let mut rest = &data[..];
    let mut take = |count: usize| {
        let (part, after) = rest.split_at(count);
        rest = after;
        part
    };
    let [rate, channels, first, step, samples, setup, packets] =
        [(); 7].map(|()| u32::from_le_bytes(take(4).try_into().unwrap()));
    let lengths: Vec<usize> = take(2 * packets as usize)
        .as_chunks()
        .0
        .iter()
        .map(|&bytes| usize::from(u16::from_le_bytes(bytes)))
        .collect();
    let expected = take(3 * samples as usize)
        .as_chunks()
        .0
        .iter()
        .map(|&[a, b, c]| i32::from_le_bytes([0, a, b, c]) as f32 / 2_147_483_648.0)
        .collect();
    let track = Track {
        id: 1,
        codec,
        setup: take(setup as usize).to_vec(),
        width: 0,
        height: 0,
        look: Look::default(),
        sample_rate: rate,
        channels,
    };
    Fixture {
        track,
        packets: lengths
            .iter()
            .map(|&length| take(length).to_vec())
            .collect(),
        rate,
        channels,
        first: first as usize,
        step: step as usize,
        expected,
    }
}

fn decode_all(decoder: &mut dyn AudioDecoder, fixture: &Fixture) -> Vec<f32> {
    let mut samples = Vec::new();
    for (number, packet) in fixture.packets.iter().enumerate() {
        let sound = decoder.decode(packet, number as i64).unwrap();
        assert_eq!(sound.pts, number as i64);
        if !sound.samples.is_empty() {
            assert_eq!(
                (sound.sample_rate, sound.channels),
                (fixture.rate, fixture.channels)
            );
        }
        samples.extend(sound.samples);
    }
    samples
}

/// `decibels` is how far the difference has to be below the sound.
fn check(name: &str, codec: Codec, decibels: f64) {
    let fixture = load(name, codec);
    let mut decoder = open(&fixture.track).unwrap();
    let samples = decode_all(&mut *decoder, &fixture);
    let channels = fixture.channels as usize;
    let mut signal = 0.0;
    let mut noise = 0.0;
    let mut compared = 0;
    let frames = samples.chunks_exact(channels).skip(fixture.first);
    let expected = fixture.expected.chunks_exact(channels);
    for (frame, expected) in frames.step_by(fixture.step).zip(expected) {
        for (&sample, &expected) in frame.iter().zip(expected) {
            signal += f64::from(expected).powi(2);
            noise += f64::from(sample - expected).powi(2);
            compared += 1;
        }
    }
    assert_eq!(compared, fixture.expected.len(), "{name}");
    let found = 10.0 * (signal / noise.max(1e-30)).log10();
    assert!(found > decibels, "{name}: {found:.1} dB");

    // Another start must not remember the first.
    decoder.reset();
    assert!(decode_all(&mut *decoder, &fixture) == samples, "{name}");
}

// The expected samples have 24 bits, which alone are good for about 120 dB at the level of these files.

#[test]
fn aac() {
    check("aac-lc", Codec::Aac, 110.0);
    check("aac-51", Codec::Aac, 110.0);
    check("aac-71", Codec::Aac, 110.0);
}

#[test]
fn he_aac() {
    check("he-aac", Codec::Aac, 100.0);
    check("he-aac-v2", Codec::Aac, 90.0);
}

#[test]
fn unusual_he_aac() {
    check("sbr-random", Codec::Aac, 100.0);
    check("ps-random", Codec::Aac, 100.0);
}

#[test]
fn he_aac_can_be_announced() {
    // Object type 5 for SBR with 24 kHz inside and 48 kHz outside, instead of finding out from the packets.
    let mut fixture = load("he-aac", Codec::Aac);
    assert_eq!(fixture.track.setup, [0x13, 0x10]);
    let found = decode_all(&mut *open(&fixture.track).unwrap(), &fixture);
    fixture.track.setup = vec![0x2b, 0x11, 0x88, 0x00];
    let announced = decode_all(&mut *open(&fixture.track).unwrap(), &fixture);
    assert!(found == announced);
}

#[test]
fn mp3() {
    check("mp3", Codec::Mp3, 110.0);
}

#[test]
fn opus() {
    check("opus", Codec::Opus, 90.0);
    check("opus-51", Codec::Opus, 90.0);
}

#[test]
fn vorbis() {
    check("vorbis", Codec::Vorbis, 110.0);
    check("vorbis-51", Codec::Vorbis, 110.0);
}

#[test]
fn flac_is_exact() {
    check("flac-16", Codec::Flac, 290.0);
    check("flac-24", Codec::Flac, 290.0);
}

#[test]
fn pcm() {
    let decode = |format, data: &[u8]| {
        let track = Track {
            id: 1,
            codec: Codec::Pcm(format),
            setup: Vec::new(),
            width: 0,
            height: 0,
            look: Look::default(),
            sample_rate: 8000,
            channels: 1,
        };
        open(&track).unwrap().decode(data, 0).unwrap().samples
    };
    assert_eq!(decode(PcmFormat::U8, &[0, 128, 192]), [-1.0, 0.0, 0.5]);
    assert_eq!(decode(PcmFormat::S16Le, &[0, 0x40, 0, 0x80]), [0.5, -1.0]);
    assert_eq!(decode(PcmFormat::S16Be, &[0x40, 0, 0x80, 0]), [0.5, -1.0]);
    assert_eq!(decode(PcmFormat::S24Le, &[0, 0, 0xc0]), [-0.5]);
    assert_eq!(decode(PcmFormat::S24Be, &[0xc0, 0, 0]), [-0.5]);
    assert_eq!(decode(PcmFormat::S32Le, &[0, 0, 0, 0x20]), [0.25]);
    assert_eq!(decode(PcmFormat::S32Be, &[0x20, 0, 0, 0]), [0.25]);
    assert_eq!(decode(PcmFormat::F32Le, &0.75f32.to_le_bytes()), [0.75]);
    assert_eq!(decode(PcmFormat::F32Be, &0.75f32.to_be_bytes()), [0.75]);
    assert_eq!(decode(PcmFormat::F64Le, &0.75f64.to_le_bytes()), [0.75]);
    let telephone = |value: i16| f32::from(value) / 32768.0;
    assert_eq!(
        decode(PcmFormat::ALaw, &[0xd5, 0x55, 0xaa, 0x2a]),
        [8, -8, 32256, -32256].map(telephone)
    );
    assert_eq!(
        decode(PcmFormat::MuLaw, &[0xff, 0x80, 0x00, 0x5a]),
        [0, 32124, -32124, -556].map(telephone)
    );
    // Half a sample at the end is left out.
    assert_eq!(decode(PcmFormat::S16Le, &[0, 0x40, 0]), [0.5]);
}

/// Damaged data may give errors or noise, but never a panic, an endless sample or half a frame.
#[test]
fn survives_damage() {
    let files = [
        ("aac-lc", Codec::Aac),
        ("aac-71", Codec::Aac),
        ("sbr-random", Codec::Aac),
        ("ps-random", Codec::Aac),
        ("mp3", Codec::Mp3),
        ("opus", Codec::Opus),
        ("opus-51", Codec::Opus),
        ("vorbis", Codec::Vorbis),
        ("vorbis-51", Codec::Vorbis),
        ("flac-16", Codec::Flac),
    ];
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut random = move |below: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 16) as usize % below.max(1)
    };
    let mut decoded = 0;
    for (name, codec) in files {
        let fixture = load(name, codec);
        for round in 0..12 {
            let mut track = fixture.track.clone();
            if round % 3 == 0 && !track.setup.is_empty() {
                let place = random(track.setup.len().min(64));
                track.setup[place] = random(256) as u8;
            }
            let Ok(mut decoder) = open(&track) else {
                continue;
            };
            for packet in fixture.packets.iter().take(10) {
                let mut packet = packet.clone();
                match random(4) {
                    0 => packet.truncate(random(packet.len())),
                    1 => {
                        for _ in 0..8 {
                            let place = random(packet.len());
                            packet[place] ^= 1 << random(8);
                        }
                    }
                    2 => packet[..12].fill_with(|| random(256) as u8),
                    _ => {}
                }
                let Ok(sound) = decoder.decode(&packet, 0) else {
                    continue;
                };
                decoded += 1;
                assert!(sound.samples.iter().all(|sample| sample.abs() <= 16.0));
                if !sound.samples.is_empty() {
                    assert_eq!(sound.samples.len() % sound.channels as usize, 0);
                }
            }
        }
    }
    assert!(decoded > 100);
}

#[test]
fn refuses_what_it_does_not_know() {
    let mut track = load("aac-lc", Codec::Aac).track;
    track.codec = Codec::H264;
    assert!(open(&track).is_err());
    track.codec = Codec::Aac;
    // The Main profile.
    track.setup = vec![0x09, 0x90];
    assert!(open(&track).is_err());
    track.setup.clear();
    assert!(open(&track).is_err());
}
