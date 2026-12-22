//! The queue between the decoder and the sound output. It also knows which part of the file is heard right now, and that
//! is the clock for the pictures.

use std::collections::VecDeque;

use crate::Micros;
use crate::audio::Sound;

/// Changes of the volume are spread over this many seconds, because a jump is heard as a click.
const FADE: f32 = 0.01;

/// Sound may be so far off its time before the difference is corrected. Files round times to milliseconds.
const TOLERANCE: f64 = 10_000.0;

/// Gets what is played, interleaved.
pub type Tap = Box<dyn FnMut(&[f32]) + Send>;

/// Frames in a row, over which the time in the file grows evenly.
#[derive(Clone, Copy, Debug)]
struct Run {
    frames: u64,
    /// The time in the file of the first frame.
    pts: f64,
    /// How much time in the file passes with each frame. 0 when playback waits.
    step: f64,
    is_silent: bool,
}

pub struct SoundQueue {
    rate: u32,
    channels: usize,
    samples: VecDeque<f32>,
    runs: VecDeque<Run>,
    queued: u64,
    /// The time in the file behind the last run.
    end: f64,
    /// All frames that the output got.
    handed: u64,
    /// What the output got lately, with the number of the first frame.
    handed_runs: VecDeque<(u64, Run)>,
    /// No more sound will follow. Time goes on without it, because the video can be longer.
    pub ended: bool,
    pub speed: f64,
    pub volume: f32,
    gain: f32,
    pub tap: Option<Tap>,
}

impl SoundQueue {
    pub fn new(rate: u32, channels: u32) -> Self {
        Self {
            rate,
            channels: channels as usize,
            samples: VecDeque::new(),
            runs: VecDeque::new(),
            queued: 0,
            end: 0.0,
            handed: 0,
            handed_runs: VecDeque::new(),
            ended: false,
            speed: 1.0,
            volume: 1.0,
            gain: 1.0,
            tap: None,
        }
    }

    /// Forgets all sound. Playback goes on at `time`.
    pub fn clear(&mut self, time: Micros) {
        self.samples.clear();
        self.runs.clear();
        self.queued = 0;
        self.end = time as f64;
        self.handed_runs.clear();
        self.ended = false;
    }

    /// Queued sound, in microseconds until it has been heard.
    pub fn queued(&self) -> Micros {
        (self.queued as f64 * 1e6 / f64::from(self.rate)) as Micros
    }

    /// Adds sound in the format of the output. Fills gaps with silence, and leaves out what is already there.
    pub fn push(&mut self, sound: &Sound) {
        let mut frames = sound.samples.len() / self.channels;
        if frames == 0 {
            return;
        }
        let step = self.speed * 1e6 / f64::from(self.rate);
        let mut pts = sound.pts as f64;
        let mut skip = 0;
        if pts > self.end + TOLERANCE {
            self.add(Run {
                frames: ((pts - self.end) / step) as u64,
                pts: self.end,
                step,
                is_silent: true,
            });
        } else if pts < self.end - TOLERANCE {
            skip = (((self.end - pts) / step) as usize).min(frames);
            pts += skip as f64 * step;
            frames -= skip;
        }
        if frames == 0 {
            return;
        }
        self.samples
            .extend(&sound.samples[skip * self.channels..][..frames * self.channels]);
        self.add(Run {
            frames: frames as u64,
            pts,
            step,
            is_silent: false,
        });
    }

    fn add(&mut self, run: Run) {
        if run.frames > 0 {
            self.queued += run.frames;
            self.end = run.pts + run.frames as f64 * run.step;
            self.runs.push_back(run);
        }
    }

    /// Hands the next samples to the output.
    pub fn fill(&mut self, output: &mut [f32]) {
        let mut rest = &mut output[..];
        while rest.len() >= self.channels {
            let space = (rest.len() / self.channels) as u64;
            let (part, is_empty) = match self.runs.front_mut() {
                Some(run) => {
                    let part = Run {
                        frames: run.frames.min(space),
                        ..*run
                    };
                    run.frames -= part.frames;
                    run.pts += part.frames as f64 * run.step;
                    self.queued -= part.frames;
                    (part, run.frames == 0)
                }
                None => {
                    let step = if self.ended {
                        self.speed * 1e6 / f64::from(self.rate)
                    } else {
                        0.0
                    };
                    let part = Run {
                        frames: space,
                        pts: self.end,
                        step,
                        is_silent: true,
                    };
                    self.end += space as f64 * step;
                    (part, false)
                }
            };
            if is_empty {
                self.runs.pop_front();
            }
            let (now, later) = rest.split_at_mut(part.frames as usize * self.channels);
            rest = later;
            if part.is_silent {
                now.fill(0.0);
            } else {
                let queued = self.samples.drain(..now.len());
                for (sample, queued) in now.iter_mut().zip(queued) {
                    *sample = queued;
                }
            }
            self.handed_runs.push_back((self.handed, part));
            self.handed += part.frames;
        }
        rest.fill(0.0);
        // No output holds more than some seconds.
        let old = self.handed.saturating_sub(u64::from(self.rate) * 10);
        while self
            .handed_runs
            .front()
            .is_some_and(|(first, run)| first + run.frames < old)
        {
            self.handed_runs.pop_front();
        }
        self.fade(output);
        if let Some(tap) = &mut self.tap {
            tap(output);
            output.fill(0.0);
        }
    }

    fn fade(&mut self, output: &mut [f32]) {
        let step = 1.0 / (FADE * self.rate as f32);
        for frame in output.chunks_exact_mut(self.channels) {
            self.gain += (self.volume - self.gain).clamp(-step, step);
            for sample in frame {
                *sample *= self.gain;
            }
        }
    }

    /// The time in the file that is heard when the output still holds `latency` microseconds.
    pub fn heard(&self, latency: Micros) -> Micros {
        let held = (latency.max(0) as f64 * f64::from(self.rate) / 1e6) as u64;
        let frame = self.handed.saturating_sub(held);
        let run = self
            .handed_runs
            .iter()
            .rev()
            .find(|(first, _)| *first <= frame)
            .or(self.handed_runs.front());
        match run {
            Some((first, run)) => {
                let frames = frame.saturating_sub(*first).min(run.frames);
                (run.pts + frames as f64 * run.step) as Micros
            }
            None => self.runs.front().map_or(self.end, |run| run.pts) as Micros,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 48_000;

    fn sound(pts: Micros, frames: usize) -> Sound {
        Sound {
            pts,
            sample_rate: RATE,
            channels: 2,
            samples: vec![1.0; frames * 2],
        }
    }

    #[test]
    fn time_follows_what_is_heard() {
        let mut queue = SoundQueue::new(RATE, 2);
        queue.clear(1_000_000);
        assert_eq!(queue.heard(0), 1_000_000);
        queue.push(&sound(1_000_000, 4800));
        assert_eq!(queue.queued(), 100_000);
        let mut output = [0.0; 4800];
        queue.fill(&mut output);
        assert!(output.iter().all(|&sample| sample == 1.0));
        assert_eq!(queue.heard(50_000), 1_000_000);
        assert_eq!(queue.heard(20_000), 1_030_000);
        assert_eq!(queue.heard(0), 1_050_000);
    }

    #[test]
    fn time_stands_still_without_data_but_not_at_the_end() {
        let mut queue = SoundQueue::new(RATE, 2);
        queue.push(&sound(0, 480));
        let mut output = [0.0; 1920];
        queue.fill(&mut output);
        assert_eq!(queue.heard(0), 10_000);
        assert!(output[960..].iter().all(|&sample| sample == 0.0));
        queue.ended = true;
        queue.fill(&mut output);
        assert_eq!(queue.heard(0), 30_000);
    }

    #[test]
    fn gaps_are_filled_and_overlaps_left_out() {
        let mut queue = SoundQueue::new(RATE, 2);
        queue.push(&sound(100_000, 4800));
        assert_eq!(queue.queued(), 200_000);
        queue.push(&sound(150_000, 4800));
        assert_eq!(queue.queued(), 250_000);
        // Rounded times are no gap.
        queue.push(&sound(253_000, 480));
        assert_eq!(queue.queued(), 260_000);
        assert_eq!(queue.end, 263_000.0);
    }

    #[test]
    fn a_faster_speed_moves_time_faster() {
        let mut queue = SoundQueue::new(RATE, 2);
        queue.speed = 2.0;
        queue.push(&sound(0, 4800));
        queue.fill(&mut [0.0; 9600]);
        assert_eq!(queue.heard(0), 200_000);
    }

    #[test]
    fn the_volume_does_not_jump() {
        let mut queue = SoundQueue::new(RATE, 2);
        queue.push(&sound(0, 4800));
        queue.volume = 0.0;
        let mut output = [0.0; 9600];
        queue.fill(&mut output);
        assert!(output[0] > 0.99);
        assert!(
            output
                .windows(3)
                .all(|three| (three[0] - three[2]).abs() < 0.01)
        );
        assert_eq!(output[9599], 0.0);
    }
}
