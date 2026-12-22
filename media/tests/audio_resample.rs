//! Tones through the resampler: they must stay tones, whatever happens to rate, speed and pieces.

use std::f64::consts::TAU;

use rustyweb_media::audio::{Resampler, Sound};

/// Pieces of a tone at half the full level that begins at time 0.
struct Tone {
    frequency: f64,
    time: f64,
}

impl Tone {
    fn piece(&mut self, sample_rate: u32, frames: usize) -> Sound {
        let rate = f64::from(sample_rate);
        let samples = (0..frames)
            .map(|n| {
                let time = self.time + n as f64 / rate;
                (0.5 * (TAU * self.frequency * time).sin()) as f32
            })
            .collect();
        let pts = (self.time * 1e6).round() as i64;
        self.time += frames as f64 / rate;
        Sound {
            pts,
            sample_rate,
            channels: 1,
            samples,
        }
    }
}

/// How well the samples fit a tone: its level, and the difference to the best fit below it in decibels.
fn fit(samples: &[f32], rate: u32, frequency: f64) -> (f64, f64) {
    let step = TAU * frequency / f64::from(rate);
    let [mut ss, mut cc, mut sc, mut sx, mut cx] = [0.0; 5];
    for (n, &sample) in samples.iter().enumerate() {
        let (s, c) = (step * n as f64).sin_cos();
        ss += s * s;
        cc += c * c;
        sc += s * c;
        sx += s * f64::from(sample);
        cx += c * f64::from(sample);
    }
    let divisor = ss * cc - sc * sc;
    let (a, b) = ((sx * cc - cx * sc) / divisor, (cx * ss - sx * sc) / divisor);
    let mut noise = 0.0;
    for (n, &sample) in samples.iter().enumerate() {
        let (s, c) = (step * n as f64).sin_cos();
        noise += (f64::from(sample) - a * s - b * c).powi(2);
    }
    let level = a.hypot(b);
    let noise = noise / samples.len() as f64;
    (level, 10.0 * (level * level / 2.0 / noise).log10())
}

/// The largest jump out of the wave. A tone follows from its last two samples, so this finds every click.
fn largest_click(samples: &[f32], rate: u32, frequency: f64) -> f64 {
    let factor = 2.0 * (TAU * frequency / f64::from(rate)).cos();
    samples
        .windows(3)
        .map(|w| {
            let [a, b, c] = [w[0], w[1], w[2]].map(f64::from);
            (a + c - factor * b).abs()
        })
        .fold(0.0, f64::max)
}

#[test]
fn changes_the_rate_cleanly() {
    for (from, to) in [
        (44100, 48000),
        (48000, 44100),
        (22050, 48000),
        (96000, 48000),
        (8000, 44100),
        (44056, 48000),
    ] {
        for part in [0.01, 0.2, 0.4] {
            let frequency = part * f64::from(from.min(to));
            let mut tone = Tone {
                frequency,
                time: 0.0,
            };
            let mut resampler = Resampler::new(to, 1);
            let mut samples = Vec::new();
            for frames in [1000, 1, 1024, 4096, 77, 9000] {
                samples.extend(resampler.process(&tone.piece(from, frames)).samples);
            }
            samples.extend(resampler.finish().samples);
            let expected = (tone.time * f64::from(to)).ceil();
            assert!((samples.len() as f64 - expected).abs() <= 1.0);
            let edge = 100 * to as usize / from.min(to) as usize;
            let (level, quality) = fit(&samples[edge..samples.len() - edge], to, frequency);
            assert!((level - 0.5).abs() < 1e-4, "{from} {to} {part}: {level}");
            assert!(quality > 100.0, "{from} {to} {part}: {quality}");
        }
    }
}

#[test]
fn leaves_out_what_the_new_rate_cannot_have() {
    let mut tone = Tone {
        frequency: 26_000.0,
        time: 0.0,
    };
    let mut resampler = Resampler::new(48000, 1);
    let samples = resampler.process(&tone.piece(96000, 20_000)).samples;
    assert!(samples[200..].iter().all(|sample| sample.abs() < 1e-4));
}

#[test]
fn keeps_sound_with_the_right_rate_as_it_is() {
    let mut tone = Tone {
        frequency: 1000.0,
        time: 0.0,
    };
    let mut resampler = Resampler::new(48000, 1);
    for frames in [1024, 5, 2048] {
        let piece = tone.piece(48000, frames);
        assert_eq!(resampler.process(&piece), piece);
    }
    assert!(resampler.finish().samples.is_empty());
}

#[test]
fn does_not_click_when_the_rate_changes() {
    let mut tone = Tone {
        frequency: 1000.0,
        time: 0.0,
    };
    let mut resampler = Resampler::new(48000, 1);
    let mut samples = Vec::new();
    for rate in [48000, 24000, 48000, 44100, 22050, 44100, 32000, 48000] {
        for _ in 0..5 {
            samples.extend(resampler.process(&tone.piece(rate, 1017)).samples);
        }
    }
    let click = largest_click(&samples, 48000, 1000.0);
    assert!(click < 1e-3, "{click}");
    let (level, quality) = fit(&samples, 48000, 1000.0);
    assert!((level - 0.5).abs() < 1e-3);
    // Also the time has to be right all the way.
    assert!(quality > 60.0, "{quality}");
}

#[test]
fn keeps_the_pitch_at_other_speeds() {
    for speed in [0.25, 0.5, 0.8, 1.25, 2.0, 4.0] {
        let mut tone = Tone {
            frequency: 440.0,
            time: 0.0,
        };
        let mut resampler = Resampler::new(48000, 1);
        resampler.set_speed(speed);
        let mut samples = Vec::new();
        for _ in 0..96 {
            let sound = resampler.process(&tone.piece(48000, 1000));
            if !sound.samples.is_empty() {
                let expected = samples.len() as f64 / 48000.0 * speed * 1e6;
                assert!((sound.pts as f64 - expected).abs() < 100.0);
            }
            samples.extend(sound.samples);
        }
        samples.extend(resampler.finish().samples);
        let expected = 96_000.0 / speed;
        assert!((samples.len() as f64 - expected).abs() <= 1.0, "{speed}");
        let middle = &samples[100..samples.len() - 8000];
        let click = largest_click(middle, 48000, 440.0);
        assert!(click < 5e-3, "{speed}: {click}");
        let crossings = middle.windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0);
        let frequency = crossings.count() as f64 * 48000.0 / middle.len() as f64;
        assert!((frequency - 440.0).abs() < 5.0, "{speed}: {frequency}");
    }
}

#[test]
fn does_not_click_when_the_speed_changes() {
    let mut tone = Tone {
        frequency: 440.0,
        time: 0.0,
    };
    let mut resampler = Resampler::new(48000, 1);
    let mut samples = Vec::new();
    for speed in [1.0, 2.0, 1.0, 0.5, 1.3, 1.0, 4.0, 0.25, 1.0] {
        resampler.set_speed(speed);
        for _ in 0..10 {
            samples.extend(resampler.process(&tone.piece(48000, 1200)).samples);
        }
    }
    let click = largest_click(&samples, 48000, 440.0);
    assert!(click < 5e-3, "{click}");
}

#[test]
fn follows_jumps_in_time_but_not_rounding() {
    let mut resampler = Resampler::new(48000, 1);
    let piece = |pts| Sound {
        pts,
        sample_rate: 48000,
        channels: 1,
        samples: vec![0.0; 480],
    };
    assert_eq!(resampler.process(&piece(5_000)).pts, 5_000);
    assert_eq!(resampler.process(&piece(15_400)).pts, 15_000);
    assert_eq!(resampler.process(&piece(900_000)).pts, 900_000);
    resampler.reset();
    assert_eq!(resampler.process(&piece(-7)).pts, -7);
}

#[test]
fn changes_the_channels_between_pieces() {
    let mut resampler = Resampler::new(48000, 2);
    let mut sound = Sound {
        pts: 0,
        sample_rate: 48000,
        channels: 1,
        samples: vec![0.5; 100],
    };
    assert_eq!(resampler.process(&sound).samples, [0.5; 200]);
    sound.channels = 2;
    assert_eq!(resampler.process(&sound).samples, [0.5; 100]);
    sound.channels = 0;
    assert!(resampler.process(&sound).samples.is_empty());
}
