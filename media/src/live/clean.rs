//! Makes the sound of a microphone better for a call: without what the speakers play, without noise, and loud enough.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use sonora::config::{AdaptiveDigital, EchoCanceller, GainController2, HighPassFilter};
use sonora::config::{MaxProcessingRate, NoiseSuppression, Pipeline};
use sonora::{AudioProcessing, Config, StreamConfig};

use super::{devices::RATE, lock};

/// What is done to the sound.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Cleaning {
    pub removes_echo: bool,
    pub removes_noise: bool,
    pub adjusts_gain: bool,
}

impl Cleaning {
    pub const ALL: Self = Self {
        removes_echo: true,
        removes_noise: true,
        adjusts_gain: true,
    };
    pub const NONE: Self = Self {
        removes_echo: false,
        removes_noise: false,
        adjusts_gain: false,
    };
}

/// The library takes 10 milliseconds at a time.
const FRAME: usize = RATE as usize / 100;
/// More of what is played does not wait here. Then both devices have different clocks, or one had a break.
const MOST_WAITING: usize = 20 * FRAME;
/// Frames without news from the speakers until they count as silent.
const PATIENCE: u32 = 10;

/// What the speakers play, on its way to the cleaner.
#[derive(Clone, Default)]
pub struct Played(Arc<Mutex<VecDeque<f32>>>);

impl Played {
    pub fn push(&self, samples: &[f32]) {
        let mut waiting = lock(&self.0);
        waiting.extend(samples);
        let excess = waiting.len().saturating_sub(MOST_WAITING);
        waiting.drain(..excess);
    }

    fn take(&self, frame: &mut [f32]) -> bool {
        let mut waiting = lock(&self.0);
        if waiting.len() < frame.len() {
            return false;
        }
        for (sample, next) in frame.iter_mut().zip(waiting.drain(..FRAME)) {
            *sample = next;
        }
        true
    }
}

pub struct Cleaner {
    library: AudioProcessing,
    played: Option<Played>,
    /// Frames since something was played.
    quiet: u32,
    waiting: Vec<f32>,
}

impl Cleaner {
    /// Echo can only be removed with `played`. Returns nothing when there is nothing to do.
    pub fn new(cleaning: Cleaning, played: Option<Played>) -> Option<Self> {
        let played = played.filter(|_| cleaning.removes_echo);
        if played.is_none() && !cleaning.removes_noise && !cleaning.adjusts_gain {
            return None;
        }
        let config = Config {
            pipeline: Pipeline {
                maximum_internal_processing_rate: MaxProcessingRate::Rate48kHz,
                ..Pipeline::default()
            },
            high_pass_filter: Some(HighPassFilter::default()),
            echo_canceller: played.as_ref().map(|_| EchoCanceller::default()),
            noise_suppression: cleaning.removes_noise.then(NoiseSuppression::default),
            gain_controller2: cleaning.adjusts_gain.then(|| GainController2 {
                adaptive_digital: Some(AdaptiveDigital::default()),
                ..GainController2::default()
            }),
            ..Config::default()
        };
        let sound = StreamConfig::new(RATE, 1);
        let library = AudioProcessing::builder()
            .config(config)
            .capture_config(sound)
            .render_config(sound)
            .build();
        Some(Self {
            library,
            played,
            quiet: 0,
            waiting: Vec::new(),
        })
    }

    /// Takes any amount of sound with one channel, and returns what is ready.
    pub fn clean(&mut self, samples: &[f32]) -> Vec<f32> {
        self.waiting.extend_from_slice(samples);
        let ready = self.waiting.len() / FRAME * FRAME;
        let mut cleaned = Vec::with_capacity(ready);
        let mut input = std::mem::take(&mut self.waiting);
        for frame in input.as_chunks::<FRAME>().0 {
            self.hear_played();
            let mut out = [0.0; FRAME];
            if let Err(error) = self.library.process_capture_f32(&[frame], &mut [&mut out]) {
                log::warn!("The sound of a microphone cannot be cleaned: {error:?}");
                out.copy_from_slice(frame);
            }
            cleaned.extend_from_slice(&out);
        }
        input.drain(..ready);
        self.waiting = input;
        cleaned
    }

    fn hear_played(&mut self) {
        let Some(played) = &self.played else { return };
        let mut frame = [0.0; FRAME];
        let mut out = [0.0; FRAME];
        let mut has_news = false;
        while played.take(&mut frame) {
            has_news = true;
            let _ = self.library.process_render_f32(&[&frame], &mut [&mut out]);
        }
        self.quiet = if has_news { 0 } else { self.quiet + 1 };
        // Some sound servers send nothing while no program plays.
        if self.quiet > PATIENCE {
            let _ = self
                .library
                .process_render_f32(&[&[0.0; FRAME]], &mut [&mut out]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Something like speech: noise in syllables, different for each seed.
    fn voice(seed: u32, length: usize) -> Vec<f32> {
        let mut state = seed;
        let mut low = [0.0f32; 2];
        (0..length)
            .map(|index| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = (state >> 8) as f32 / (1 << 23) as f32 - 1.0;
                low[0] += 0.15 * (noise - low[0]);
                low[1] += 0.02 * (low[0] - low[1]);
                let time = index as f32 / RATE as f32;
                let syllable = (time * (3.0 + seed as f32 * 0.37) * std::f32::consts::TAU)
                    .sin()
                    .max(0.0);
                (low[0] - low[1]) * syllable
            })
            .collect()
    }

    /// Late, quieter and with a second way over a wall.
    fn echo(played: &[f32]) -> Vec<f32> {
        let at = |index: usize, delay: usize| index.checked_sub(delay).map_or(0.0, |i| played[i]);
        (0..played.len())
            .map(|index| 0.4 * at(index, 3000) + 0.15 * at(index, 3700))
            .collect()
    }

    fn decibels(samples: &[f32]) -> f32 {
        let power = samples.iter().map(|sample| sample * sample).sum::<f32>();
        10.0 * (power / samples.len() as f32 + 1e-12).log10()
    }

    /// The pieces are as uneven as those of a real sound server.
    fn run(cleaner: &mut Cleaner, played: &Played, far: &[f32], near: &[f32]) -> Vec<f32> {
        let mut out = Vec::new();
        let mut start = 0;
        for length in [480, 960, 300, 700].into_iter().cycle() {
            if start >= near.len() {
                break;
            }
            let end = near.len().min(start + length);
            played.push(&far[start..end]);
            out.extend(cleaner.clean(&near[start..end]));
            start = end;
        }
        out
    }

    const SECOND: usize = RATE as usize;

    #[test]
    fn removes_what_the_speakers_play() {
        let played = Played::default();
        let echo_only = Cleaning {
            removes_echo: true,
            ..Cleaning::NONE
        };
        let mut cleaner = Cleaner::new(echo_only, Some(played.clone())).unwrap();
        let far = voice(1, 8 * SECOND);
        let near = echo(&far);
        let out = run(&mut cleaner, &played, &far, &near);
        let last = 5 * SECOND..7 * SECOND;
        let (before, after) = (decibels(&near[last.clone()]), decibels(&out[last]));
        assert!(after < before - 25.0, "from {before} to {after} dB");
    }

    #[test]
    fn keeps_the_voice_of_the_user() {
        let played = Played::default();
        let mut cleaner = Cleaner::new(Cleaning::ALL, Some(played.clone())).unwrap();
        let mut far = voice(1, 5 * SECOND);
        far.resize(9 * SECOND, 0.0);
        let mut near = echo(&far);
        let own = voice(2, 9 * SECOND);
        for (sample, own) in near.iter_mut().zip(&own).skip(5 * SECOND) {
            *sample += own;
        }
        let out = run(&mut cleaner, &played, &far, &near);
        let last = 7 * SECOND..8 * SECOND;
        let (before, after) = (decibels(&own[last.clone()]), decibels(&out[last]));
        assert!(after > before - 6.0, "from {before} to {after} dB");
    }

    #[test]
    fn removes_noise() {
        let noise_only = Cleaning {
            removes_noise: true,
            ..Cleaning::NONE
        };
        let mut cleaner = Cleaner::new(noise_only, None).unwrap();
        let mut state = 7u32;
        let hiss = (0..5 * SECOND).map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / (1 << 23) as f32 - 1.0) * 0.01
        });
        let hiss: Vec<_> = hiss.collect();
        let out = cleaner.clean(&hiss);
        let last = 3 * SECOND..4 * SECOND;
        let (before, after) = (decibels(&hiss[last.clone()]), decibels(&out[last]));
        assert!(after < before - 8.0, "from {before} to {after} dB");
    }

    #[test]
    fn does_nothing_without_a_wish() {
        assert!(Cleaner::new(Cleaning::NONE, Some(Played::default())).is_none());
    }
}
