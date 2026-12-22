//! Turns decoded pieces into one stream with a fixed rate, at any playback speed.

use std::collections::VecDeque;
use std::f64::consts::PI;

use super::{Sound, remix};
use crate::Micros;

/// How far the times of the pieces may be from what their lengths add up to. Containers round their times, and playing
/// has to go on smoothly over that.
const TOLERANCE: f64 = 20_000.0;

/// Turns the pieces of one track into a stream with a fixed rate and number of channels.
///
/// Rate, channels and speed may change between pieces. At normal speed, sound that already has the right rate comes
/// out bit by bit as it went in.
pub struct Resampler {
    rate: u32,
    channels: u32,
    converter: Option<Converter>,
    /// The number of frames that came out of `converter` so far, which is where `stretcher` counts from too.
    converted: u64,
    /// Which time belongs to which converted frame.
    anchors: VecDeque<(f64, f64)>,
    stretcher: Stretcher,
}

impl Resampler {
    /// `rate` and `channels` are what comes out.
    pub fn new(rate: u32, channels: u32) -> Self {
        let (rate, channels) = (rate.max(1), channels.max(1));
        Self {
            rate,
            channels,
            converter: None,
            converted: 0,
            anchors: VecDeque::new(),
            stretcher: Stretcher::new(rate, channels as usize),
        }
    }

    pub fn sample_rate(&self) -> u32 {
        self.rate
    }

    pub fn channels(&self) -> u32 {
        self.channels
    }

    /// Sets the playback speed for what comes out from now on, between 0.25 and 4. The pitch stays.
    pub fn set_speed(&mut self, speed: f64) {
        if speed.is_finite() {
            self.stretcher.speed = speed.clamp(0.25, 4.0);
        }
    }

    pub fn speed(&self) -> f64 {
        self.stretcher.speed
    }

    /// Takes the next piece, and returns all that can be played now. A little is kept back until the sound behind it
    /// is known: about 1 ms if the rate changes, and up to 40 ms at another speed than 1.
    ///
    /// The time of the result is the media time of its first frame. Behind that, media time runs `speed` times as fast
    /// as the frames.
    pub fn process(&mut self, sound: &Sound) -> Sound {
        if sound.sample_rate == 0 || sound.channels == 0 {
            return self.play(false);
        }
        let samples = remix(&sound.samples, sound.channels, self.channels);
        let samples = &samples[..samples.len() / self.channels as usize * self.channels as usize];
        if samples.is_empty() {
            return self.play(false);
        }

        let channels = self.channels as usize;
        let mut output = Vec::new();
        match &mut self.converter {
            Some(converter) if converter.from == sound.sample_rate => {}
            Some(converter) => {
                let next = converter.follow(sound.sample_rate, samples, &mut output);
                *converter = next;
            }
            none => {
                *none = Some(Converter::new(sound.sample_rate, self.rate, channels));
            }
        }
        let converter = self.converter.as_mut().expect("it was just set");
        self.converted += (output.len() / channels) as u64;
        let start = self.converted as f64 + converter.pending();
        self.anchor(start, sound.pts as f64);
        let converter = self.converter.as_mut().expect("it was just set");
        let before = output.len();
        converter.push(samples, &mut output);
        self.converted += ((output.len() - before) / channels) as u64;
        self.stretcher.push(&output);
        self.play(false)
    }

    /// Returns what was kept back, when no more sound follows. The next piece starts anew.
    pub fn finish(&mut self) -> Sound {
        let mut output = Vec::new();
        if let Some(mut converter) = self.converter.take() {
            converter.finish(&mut output);
        }
        self.converted += (output.len() / self.channels as usize) as u64;
        self.stretcher.push(&output);
        let sound = self.play(true);
        self.reset();
        sound
    }

    /// Forgets everything but the speed, when playback goes on at another place.
    pub fn reset(&mut self) {
        let speed = self.stretcher.speed;
        *self = Self::new(self.rate, self.channels);
        self.stretcher.speed = speed;
    }

    fn anchor(&mut self, frame: f64, pts: f64) {
        let expected = self.anchors.back().map(|&anchor| self.time(anchor, frame));
        if expected.is_none_or(|expected| (expected - pts).abs() > TOLERANCE) {
            self.anchors.push_back((frame, pts));
        }
    }

    fn time(&self, anchor: (f64, f64), frame: f64) -> f64 {
        anchor.1 + (frame - anchor.0) * 1e6 / f64::from(self.rate)
    }

    fn play(&mut self, all: bool) -> Sound {
        let frame = self.stretcher.position();
        // Half a frame may be missing where the rate changes.
        while self
            .anchors
            .get(1)
            .is_some_and(|anchor| anchor.0 <= frame + 0.5)
        {
            self.anchors.pop_front();
        }
        let pts = match self.anchors.front() {
            Some(&anchor) => self.time(anchor, frame).round() as Micros,
            None => 0,
        };
        let mut samples = Vec::new();
        self.stretcher.pull(all, &mut samples);
        Sound {
            pts,
            sample_rate: self.rate,
            channels: self.channels,
            samples,
        }
    }
}

/// Changes the rate with a windowed sinc filter.
struct Converter {
    from: u32,
    to: u32,
    channels: usize,
    /// Empty when both rates are the same.
    filter: Filter,
    /// The last input of each channel.
    input: Vec<Vec<f32>>,
    /// The place of the next output frame in `input`: whole frames, and a fraction in units of `1 / filter.steps`.
    place: usize,
    fraction: u64,
}

#[derive(Default)]
struct Filter {
    /// How many frames of input the filter needs on each side.
    reach: usize,
    /// Between two frames of input there are this many places where output can be.
    steps: u64,
    /// The distance of two frames of output, in steps.
    stride: u64,
    /// For each place `2 * reach` factors. When there are too many places, only every so manieth has them.
    factors: Vec<f32>,
    phases: u64,
}

const MAX_PHASES: u64 = 1024;

impl Filter {
    /// With `places` output can be at that many places between two frames of input, also when the rates do not need it.
    fn new(from: u32, to: u32, places: u64) -> Self {
        /// Frames of input on each side when the rate goes up.
        const REACH: f64 = 48.0;
        /// Side lobes of the window stay 100 dB below.
        const SHAPE: f64 = 10.06;

        let divisor = gcd(from, to);
        let multiple = places.div_ceil(u64::from(to / divisor));
        let steps = u64::from(to / divisor) * multiple;
        let phases = steps.min(MAX_PHASES);
        // Going down, the filter has to end at half the new rate.
        let narrow = (f64::from(to) / f64::from(from)).min(1.0);
        let reach = (REACH / narrow).ceil() as usize;
        // The filter falls from full to nothing over this width, most of it below half the lower rate.
        let width = 92.0 / (2.285 * 2.0 * REACH) / PI;
        let cutoff = narrow * (1.0 - 0.4 * width);
        let mut factors = Vec::with_capacity((phases as usize + 1) * 2 * reach);
        // One phase more than needed, for looking between two of them.
        for phase in 0..=phases {
            let offset = phase as f64 / phases as f64;
            let row: Vec<f64> = (0..2 * reach)
                .map(|n| {
                    let distance = n as f64 - (reach as f64 - 1.0) - offset;
                    let edge = distance / reach as f64;
                    let window = bessel(SHAPE * (1.0 - edge * edge).max(0.0).sqrt());
                    let angle = PI * cutoff * distance;
                    let sinc = if angle.abs() < 1e-9 {
                        1.0
                    } else {
                        angle.sin() / angle
                    };
                    window * sinc
                })
                .collect();
            // Steady input has to come out at the same level for all phases.
            let sum: f64 = row.iter().sum();
            factors.extend(row.iter().map(|value| (value / sum) as f32));
        }
        Self {
            reach,
            steps,
            stride: u64::from(from / divisor) * multiple,
            factors,
            phases,
        }
    }

    fn row(&self, phase: u64) -> &[f32] {
        let length = 2 * self.reach;
        &self.factors[phase as usize * length..][..length]
    }

    /// `input` has the `2 * reach` frames around the place.
    fn run(&self, input: &[f32], fraction: u64) -> f32 {
        if self.phases == self.steps {
            return dot(self.row(fraction), input);
        }
        let phase = fraction as f64 * self.phases as f64 / self.steps as f64;
        let below = phase as u64;
        let weight = (phase - below as f64) as f32;
        let (a, b) = (dot(self.row(below), input), dot(self.row(below + 1), input));
        a + weight * (b - a)
    }
}

impl Converter {
    fn new(from: u32, to: u32, channels: usize) -> Self {
        let filter = if from == to {
            Filter::default()
        } else {
            Filter::new(from, to, 1)
        };
        // Silence comes before the first frame.
        let before = filter.reach;
        Self {
            from,
            to,
            channels,
            filter,
            input: vec![vec![0.0; before]; channels],
            place: before,
            fraction: 0,
        }
    }

    fn is_direct(&self) -> bool {
        self.filter.reach == 0
    }

    /// How many frames of output are still missing for the input so far.
    fn pending(&self) -> f64 {
        if self.is_direct() {
            return 0.0;
        }
        let fraction = self.fraction as f64 / self.filter.steps as f64;
        let frames = self.input[0].len() as f64 - self.place as f64 - fraction;
        frames * f64::from(self.to) / f64::from(self.from)
    }

    fn push(&mut self, samples: &[f32], output: &mut Vec<f32>) {
        if self.is_direct() {
            output.extend_from_slice(samples);
            // The next filter wants to know them.
            let kept = samples.len().saturating_sub(MEMORY * self.channels);
            self.store(&samples[kept..]);
        } else {
            self.store(samples);
            self.run(output, usize::MAX);
        }
        self.forget();
    }

    fn store(&mut self, samples: &[f32]) {
        for (channel, input) in self.input.iter_mut().enumerate() {
            input.extend(samples.iter().skip(channel).step_by(self.channels));
        }
    }

    /// Computes all frames that lie before `end` in the input, and for which there is enough input.
    fn run(&mut self, output: &mut Vec<f32>, end: usize) {
        let Filter {
            reach,
            steps,
            stride,
            ..
        } = self.filter;
        while self.place < end && self.place + reach < self.input[0].len() {
            let window = self.place + 1 - reach..self.place + 1 + reach;
            for input in &self.input {
                output.push(self.filter.run(&input[window.clone()], self.fraction));
            }
            let position = self.fraction + stride;
            self.place += (position / steps) as usize;
            self.fraction = position % steps;
        }
    }

    fn forget(&mut self) {
        let length = self.input[0].len();
        let keep = self.filter.reach.max(MEMORY);
        // Not each time, because the rest has to be moved.
        let extra = if self.is_direct() {
            length.saturating_sub(keep)
        } else {
            self.place.min(length).saturating_sub(keep)
        };
        if extra > 4096 {
            for input in &mut self.input {
                input.drain(..extra);
            }
            self.place = self.place.saturating_sub(extra);
        }
    }

    fn finish(&mut self, output: &mut Vec<f32>) {
        if self.is_direct() {
            return;
        }
        let end = self.input[0].len();
        for input in &mut self.input {
            input.resize(end + self.filter.reach + 1, 0.0);
        }
        self.run(output, end);
    }

    /// Goes over to another rate, which begins with `samples`. Both filters look over the join, so that it is not heard.
    fn follow(&mut self, from: u32, samples: &[f32], output: &mut Vec<f32>) -> Self {
        let end = self.input[0].len();
        // How many frames of the new input one of the old is long.
        let ratio = f64::from(from) / f64::from(self.from);
        let heads: Vec<Vec<f32>> = (0..self.channels)
            .map(|channel| {
                let samples = samples.iter().copied().skip(channel);
                samples.step_by(self.channels).take(8 * MEMORY).collect()
            })
            .collect();

        // The next frame of output is this much behind the join, in frames of the old input.
        let mut rest = 0.0;
        if !self.is_direct() {
            for (old, head) in self.input.iter_mut().zip(&heads) {
                let after: Vec<f32> = (0..=self.filter.reach)
                    .map(|n| between(old, head, n as f64, ratio))
                    .collect();
                old.extend(after);
            }
            self.run(output, end);
            rest = (self.place - end) as f64 + self.fraction as f64 / self.filter.steps as f64;
        }

        let mut next = Self::new(from, self.to, self.channels);
        let places = (rest * ratio * MAX_PHASES as f64).round() as u64;
        if places == 0 {
            next.fill_past(&self.input, end, &heads, ratio);
            return next;
        }
        // The new frames do not begin at a frame of output. The difference stays as it is, which needs more places.
        next.filter = Filter::new(from, self.to, MAX_PHASES);
        next.input.fill(vec![0.0; next.filter.reach]);
        next.fill_past(&self.input, end, &heads, ratio);
        let position = (rest * ratio * next.filter.steps as f64).round() as u64;
        next.place = next.filter.reach + (position / next.filter.steps) as usize;
        next.fraction = position % next.filter.steps;
        next
    }

    /// Sets what the filter sees before its first frame. `old` are the frames of another rate up to the join at `end`.
    fn fill_past(&mut self, old: &[Vec<f32>], end: usize, heads: &[Vec<f32>], ratio: f64) {
        for (new, (old, head)) in self.input.iter_mut().zip(old.iter().zip(heads)) {
            let count = new.len();
            for (n, value) in new.iter_mut().enumerate() {
                let place = (n as f64 - count as f64) / ratio;
                *value = between(&old[..end], head, place, ratio);
            }
        }
    }
}

/// How many frames of the past are kept for the next filter.
const MEMORY: usize = 1024;

/// A value near the join of two pieces with different rates. `place` counts frames of the first piece from the join, and
/// `ratio` is how many frames of the second piece one of the first is long.
fn between(old: &[f32], new: &[f32], place: f64, ratio: f64) -> f32 {
    // Before the join a point is counted in frames of the first piece, behind it in frames of the second.
    let nearest = if place < 0.0 {
        place.floor()
    } else {
        (place * ratio).floor()
    } as isize;
    let points: [(f64, f64); 6] = std::array::from_fn(|n| {
        let point = nearest - 2 + n as isize;
        let (time, value) = if point < 0 {
            let index = old.len().checked_sub(point.unsigned_abs());
            (point as f64, index.map_or(0.0, |index| old[index]))
        } else {
            let value = new.get(point as usize).or(new.last());
            (point as f64 / ratio, value.copied().unwrap_or(0.0))
        };
        (time, f64::from(value))
    });
    // The polynomial through these points.
    let mut sum = 0.0;
    for (n, &(time, value)) in points.iter().enumerate() {
        let mut factor = 1.0;
        for (other, &(other_time, _)) in points.iter().enumerate() {
            if other != n {
                factor *= (place - other_time) / (time - other_time);
            }
        }
        sum += factor * value;
    }
    sum as f32
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// The modified Bessel function that the Kaiser window is made of.
fn bessel(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    for n in 1..60 {
        term *= (x / 2.0 / f64::from(n)).powi(2);
        sum += term;
    }
    sum
}

/// Written so that the compiler can use vector instructions.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (a, a_rest) = a.as_chunks::<8>();
    let (b, b_rest) = b.as_chunks::<8>();
    let mut sums = [0.0f32; 8];
    for (a, b) in a.iter().zip(b) {
        for n in 0..8 {
            sums[n] += a[n] * b[n];
        }
    }
    let rest: f32 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
    sums.iter().sum::<f32>() + rest
}

/// Plays faster or slower with the same pitch (WSOLA): it goes through the sound in larger or smaller steps than it plays,
/// and moves each step a little so that it continues the wave before.
struct Stretcher {
    speed: f64,
    channels: usize,
    /// The input that is still needed, interleaved. It begins with frame `first`.
    input: Vec<f32>,
    first: u64,
    /// The frame that continues what was played last.
    next: u64,
    /// The frame that should be played now. A step may be some milliseconds away from it.
    ideal: f64,
    /// Frames in a step. Each step is faded into the next over its whole length.
    step: usize,
    /// How far a step may be moved, to both sides.
    search: usize,
    /// How many frames are taken together for the first, rough search.
    group: usize,
}

impl Stretcher {
    fn new(rate: u32, channels: usize) -> Self {
        let rate = rate as usize;
        Self {
            speed: 1.0,
            channels,
            input: Vec::new(),
            first: 0,
            next: 0,
            ideal: 0.0,
            step: (rate / 100).max(1),
            // Together this is the length of one wave of 33 Hz.
            search: (rate * 15 / 1000).max(1),
            group: (rate / 8000).max(1),
        }
    }

    fn push(&mut self, samples: &[f32]) {
        self.input.extend_from_slice(samples);
    }

    fn end(&self) -> u64 {
        self.first + (self.input.len() / self.channels) as u64
    }

    /// The frame of the input that comes out next.
    fn position(&self) -> f64 {
        if self.speed == 1.0 {
            self.next as f64
        } else {
            self.ideal
        }
    }

    fn slice(&self, frame: u64, count: usize) -> &[f32] {
        let start = (frame - self.first) as usize * self.channels;
        &self.input[start..][..count * self.channels]
    }

    fn pull(&mut self, all: bool, output: &mut Vec<f32>) {
        if self.speed == 1.0 {
            // This continues the wave exactly, also after another speed.
            let count = (self.end() - self.next) as usize;
            output.extend_from_slice(self.slice(self.next, count));
            self.next = self.end();
            self.ideal = self.next as f64;
        } else {
            let end = self.end();
            let begin = output.len();
            let rest = (end as f64 - self.ideal).max(0.0) / self.speed;
            if all {
                // What was played last may end right here.
                let missing = (self.next + self.step as u64).saturating_sub(end) as usize;
                let length = self.input.len() + missing * self.channels;
                self.input.resize(length, 0.0);
            }
            while !all || self.ideal < end as f64 {
                // Steps stay so far from the end that the next one can still continue them. Without more sound the last
                // milliseconds are repeated instead.
                let high = self.ideal as u64 + self.search as u64;
                let high = if all {
                    high.min(end.saturating_sub(2 * self.step as u64))
                } else {
                    high
                };
                if high < self.first || high.max(self.next) + self.step as u64 > self.end() {
                    break;
                }
                self.make_step(high, output);
            }
            if all {
                output.resize(begin + rest.round() as usize * self.channels, 0.0);
            }
        }
        // Without this much of the past the first steps at another speed could not be moved.
        let past = self.search + self.step;
        let keep = (self.ideal as u64)
            .min(self.next)
            .saturating_sub(past as u64);
        let extra = keep.saturating_sub(self.first) as usize;
        if extra > 8 * past || all {
            self.input.drain(..extra * self.channels);
            self.first = keep;
        }
    }

    /// Plays a step that begins at frame `high` at the latest.
    fn make_step(&mut self, high: u64, output: &mut Vec<f32>) {
        let start = self.find(high);
        let old = self.slice(self.next, self.step);
        let new = self.slice(start, self.step);
        let frames = old
            .chunks_exact(self.channels)
            .zip(new.chunks_exact(self.channels));
        for (index, (old, new)) in frames.enumerate() {
            let weight = (index as f32 + 0.5) / self.step as f32;
            let weight = weight * weight * (3.0 - 2.0 * weight);
            output.extend(old.iter().zip(new).map(|(&a, &b)| a + weight * (b - a)));
        }
        self.next = start + self.step as u64;
        self.ideal += self.step as f64 * self.speed;
    }

    /// Finds the place near `ideal` that looks most like the continuation of what was played.
    fn find(&self, high: u64) -> u64 {
        let ideal = (self.ideal as u64).min(high);
        let low = ideal.saturating_sub(self.search as u64).max(self.first);
        let count = (high - low) as usize;

        let target = self.reduce(self.slice(self.next, self.step));
        let input = self.reduce(self.slice(low, count + self.step));
        let places = input.len().saturating_sub(target.len()) / self.channels;
        let middle = (ideal - low) as usize;
        let rough = best(
            &target,
            &input,
            self.channels,
            (0..=places).map(|place| (place, place.abs_diff(middle / self.group))),
        );
        let Some(rough) = rough else {
            return ideal;
        };
        let rough = rough * self.group;
        let range = rough.saturating_sub(self.group)..=(rough + self.group).min(count);
        let fine = best(
            self.slice(self.next, self.step),
            self.slice(low, count + self.step),
            self.channels,
            range.map(|place| (place, place.abs_diff(rough))),
        );
        low + fine.unwrap_or(rough) as u64
    }

    /// Means over groups of frames, for each channel.
    fn reduce(&self, samples: &[f32]) -> Vec<f32> {
        let groups = samples.chunks_exact(self.group * self.channels);
        let mut output = Vec::with_capacity(groups.len() * self.channels);
        for group in groups {
            for channel in 0..self.channels {
                let values = group.iter().skip(channel).step_by(self.channels);
                output.push(values.sum::<f32>());
            }
        }
        output
    }
}

/// Finds the place where `input` is most like `target`, or nothing if it is all different or silent. The places come with
/// their distance, and among equals the nearest wins.
fn best(
    target: &[f32],
    input: &[f32],
    channels: usize,
    places: impl Iterator<Item = (usize, usize)>,
) -> Option<usize> {
    let mut found = None;
    let mut highest = 0.0f32;
    let mut nearest = usize::MAX;
    for (place, distance) in places {
        let Some(part) = input.get(place * channels..place * channels + target.len()) else {
            break;
        };
        let energy = dot(part, part);
        if energy <= 1e-12 {
            continue;
        }
        let likeness = dot(target, part) / energy.sqrt();
        if likeness > highest * 1.000_1 || likeness > highest * 0.999_9 && distance < nearest {
            highest = highest.max(likeness);
            nearest = distance;
            found = Some(place);
        }
    }
    found
}
