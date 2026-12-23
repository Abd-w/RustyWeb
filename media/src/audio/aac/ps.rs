//! Parametric stereo: makes two channels from one and a few numbers about how they differ.
//!
//! The lowest bands are first split further. A decorrelated copy of the sound is made, and left and right are mixtures
//! of the sound and this copy. The steps are those of ISO/IEC 14496-3, 8.6.4.

use std::f64::consts::PI;
use std::sync::LazyLock;

use super::Broken;
use super::bits::{Bits, Book};
use super::qmf::{SLOTS, Slot};
use super::tables;
use crate::audio::transform::{Complex, multiply};

const MAX_PARTS: usize = 34;
const MAX_BANDS: usize = 91;
/// The lowest QMF bands, which are split further, at most.
const SPLIT_BANDS: usize = 5;
/// The splitting filters reach this far to both sides.
const REACH: usize = 6;
const LONG_DELAY: usize = 14;
const LINKS: usize = 3;
const LINK_DELAYS: [usize; LINKS] = [3, 4, 5];
const LINK_GAINS: [f32; LINKS] = [0.651_439_1, 0.564_718_1, 0.489_541_65];
const LINK_HISTORY: usize = 5;

struct Books {
    /// By whether the steps are fine, and whether it is the difference to the time before.
    level: [[Book; 2]; 2],
    coherence: [Book; 2],
    /// First the difference between the channels, then the overall phase.
    phases: [[Book; 2]; 2],
}

static BOOKS: LazyLock<Books> = LazyLock::new(|| {
    let pair = |frequency, time| [Book::new(frequency), Book::new(time)];
    Books {
        level: [
            pair(tables::IID_COARSE_FREQ, tables::IID_COARSE_TIME),
            pair(tables::IID_FINE_FREQ, tables::IID_FINE_TIME),
        ],
        coherence: pair(tables::ICC_FREQ, tables::ICC_TIME),
        phases: [
            pair(tables::IPD_FREQ, tables::IPD_TIME),
            pair(tables::OPD_FREQ, tables::OPD_TIME),
        ],
    }
});

/// One of the two ways to divide the spectrum.
struct Division {
    /// The filters for each of the lowest QMF bands, one filter for each part. Two parts can be one band.
    splits: Vec<Vec<(usize, [Complex; 2 * REACH + 1])>>,
    /// How many bands come from the split QMF bands.
    split_count: usize,
    bands: usize,
    /// For each band the group of parameters it belongs to.
    parts: Vec<u8>,
    part_count: usize,
    phase_parts: usize,
    /// The bands with negative frequencies, for which phases turn the other way.
    mirrored: std::ops::Range<usize>,
    /// Bands below use the all-pass filters, those below the next limit a long delay, and the rest a short one.
    all_pass: usize,
    long_delay: usize,
    /// Behind this band the all-pass filters get weaker.
    full_gain: usize,
    /// The fractional delays in front of the filters and in their links.
    turns: Vec<(Complex, [Complex; LINKS])>,
}

/// Filters that split a QMF band into `count` parts.
fn split_filters(prototype: [f64; REACH + 1], count: usize) -> Vec<[Complex; 2 * REACH + 1]> {
    (0..count)
        .map(|part| {
            std::array::from_fn(|n| {
                let place = n as f64 - REACH as f64;
                let value = prototype[REACH - (REACH as isize - n as isize).unsigned_abs()];
                if count == 2 {
                    // These filters are real.
                    return [(value * (PI * part as f64 * place).cos()) as f32, 0.0];
                }
                let angle = 2.0 * PI / count as f64 * (part as f64 + 0.5) * place;
                [(value * angle.cos()) as f32, (value * angle.sin()) as f32]
            })
        })
        .collect()
}

fn runs(lengths: &[(u8, usize)]) -> impl Iterator<Item = u8> + '_ {
    lengths
        .iter()
        .flat_map(|&(value, count)| std::iter::repeat_n(value, count))
}

impl Division {
    fn coarse() -> Self {
        const EIGHT: [f64; 7] = [
            0.00746082949812,
            0.02270420949825,
            0.04546865930473,
            0.07266113929591,
            0.09885108575264,
            0.11793710567217,
            0.125,
        ];
        const TWO: [f64; 7] = [
            0.0,
            0.01899487526049,
            0.0,
            -0.07293139167538,
            0.0,
            0.30596630545168,
            0.5,
        ];
        let assign = |filters: Vec<_>, bands: &[usize]| -> Vec<_> {
            bands.iter().copied().zip(filters).collect()
        };
        let centres = [
            -0.375, -0.125, 0.125, 0.375, 0.625, 0.875, 1.25, 1.75, 2.25, 2.75,
        ];
        let mut parts = vec![1, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
        parts.extend(runs(&[
            (14, 2),
            (15, 3),
            (16, 4),
            (17, 5),
            (18, 12),
            (19, 29),
        ]));
        Self {
            splits: vec![
                assign(split_filters(EIGHT, 8), &[2, 3, 4, 5, 5, 4, 0, 1]),
                assign(split_filters(TWO, 2), &[7, 6]),
                assign(split_filters(TWO, 2), &[8, 9]),
            ],
            split_count: 10,
            bands: 71,
            parts,
            part_count: 20,
            phase_parts: 11,
            mirrored: 0..2,
            all_pass: 30,
            long_delay: 42,
            full_gain: 10,
            turns: turns(&centres, 3, 30),
        }
    }

    fn fine() -> Self {
        const TWELVE: [f64; 7] = [
            0.04081179924692,
            0.03812810994926,
            0.05144908135699,
            0.06399831151592,
            0.07428313801106,
            0.08100347892914,
            0.08333333333333,
        ];
        const EIGHT: [f64; 7] = [
            0.01565675600122,
            0.03752716391991,
            0.05417891378782,
            0.08417044116767,
            0.10307344158036,
            0.12222452249753,
            0.125,
        ];
        const FOUR: [f64; 7] = [
            -0.05908211155639,
            -0.04871498374946,
            0.0,
            0.07778723915851,
            0.16486303567403,
            0.23279856662996,
            0.25,
        ];
        let mut centres: Vec<f64> = Vec::new();
        let mut splits = Vec::new();
        for (qmf, (prototype, count)) in [(TWELVE, 12), (EIGHT, 8), (FOUR, 4), (FOUR, 4), (FOUR, 4)]
            .into_iter()
            .enumerate()
        {
            let first = centres.len();
            splits.push((first..).zip(split_filters(prototype, count)).collect());
            centres.extend((0..count).map(|part| {
                // The frequency of the part, as near to its QMF band as it can be.
                let frequency = (2 * part + 1) as f64 / count as f64;
                let middle = qmf as f64 + 0.5;
                frequency + 2.0 * ((middle - frequency) / 2.0).round()
            }));
        }
        let mut parts = vec![
            0, 1, 2, 3, 4, 5, 6, 6, 7, 2, 1, 0, 10, 10, 4, 5, 6, 7, 8, 9, 10, 11, 12, 9, 14, 11,
            12, 13, 14, 15, 16, 13, 16, 17, 18, 19, 20, 21,
        ];
        parts.extend(runs(&[(22, 2), (23, 2), (24, 2), (25, 2), (26, 2)]));
        parts.extend(runs(&[
            (27, 3),
            (28, 3),
            (29, 3),
            (30, 3),
            (31, 4),
            (32, 4),
        ]));
        parts.resize(91, 33);
        Self {
            splits,
            split_count: 32,
            bands: 91,
            parts,
            part_count: 34,
            phase_parts: 17,
            mirrored: 9..14,
            all_pass: 50,
            long_delay: 62,
            full_gain: 32,
            turns: turns(&centres, 5, 50),
        }
    }

    /// What to add to the number of a QMF band to get the number of its band here.
    fn shift(&self) -> usize {
        self.split_count - self.splits.len()
    }
}

/// `centres` are the frequencies of the split bands, in units of a QMF band. `count` bands are needed.
fn turns(centres: &[f64], qmf: usize, count: usize) -> Vec<(Complex, [Complex; LINKS])> {
    let above = (qmf..).map(|band| band as f64 + 0.5);
    let unit = |angle: f64| [angle.cos() as f32, angle.sin() as f32];
    centres
        .iter()
        .copied()
        .chain(above)
        .take(count)
        .map(|centre| {
            let links = [0.43, 0.75, 0.347].map(|delay| unit(-PI * delay * centre));
            (unit(-PI * 0.39 * centre), links)
        })
        .collect()
}

static COARSE: LazyLock<Division> = LazyLock::new(Division::coarse);
static FINE: LazyLock<Division> = LazyLock::new(Division::fine);

/// The parameters of one stretch of time, by part.
#[derive(Clone, Copy)]
struct Envelope {
    /// The last slot of it.
    end: usize,
    level: [i32; MAX_PARTS],
    coherence: [i32; MAX_PARTS],
    /// The difference between the channels, and the overall phase, in eighths of a turn.
    phases: [[i32; MAX_PARTS]; 2],
}

const NEUTRAL: Envelope = Envelope {
    end: SLOTS - 1,
    level: [0; MAX_PARTS],
    coherence: [0; MAX_PARTS],
    phases: [[0; MAX_PARTS]; 2],
};

/// How the sound and its decorrelated copy are mixed: the first two for the left side, and the others for the right.
type Mix = [Complex; 4];

const MONO: Mix = [[1.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 0.0]];

pub struct Stereo {
    has_level: bool,
    has_coherence: bool,
    has_extension: bool,
    has_phases: bool,
    level_mode: usize,
    coherence_mode: usize,
    envelopes: Vec<Envelope>,
    fine: bool,

    /// The lowest QMF bands of some slots before the frame, and then the frame.
    split_input: [[Complex; REACH + SLOTS + REACH]; SPLIT_BANDS],
    /// The sound in bands, after the slots that the delays need.
    sound: Vec<[Complex; LONG_DELAY + SLOTS]>,
    links: Vec<[[Complex; LINK_HISTORY + SLOTS]; LINKS]>,
    /// For the detection of attacks, by part: a decaying peak, the mean energy, and the mean distance to the peak.
    peak: [f32; MAX_PARTS],
    mean: [f32; MAX_PARTS],
    distance: [f32; MAX_PARTS],
    mix: [Mix; MAX_PARTS],
    phases_before: [[[i32; MAX_PARTS]; 2]; 2],
}

impl Default for Stereo {
    fn default() -> Self {
        Self {
            has_level: false,
            has_coherence: false,
            has_extension: false,
            has_phases: false,
            level_mode: 0,
            coherence_mode: 0,
            envelopes: vec![NEUTRAL],
            fine: false,
            split_input: [[[0.0; 2]; REACH + SLOTS + REACH]; SPLIT_BANDS],
            sound: vec![[[0.0; 2]; LONG_DELAY + SLOTS]; MAX_BANDS],
            links: vec![
                [[[0.0; 2]; LINK_HISTORY + SLOTS]; LINKS];
                COARSE.all_pass.max(FINE.all_pass)
            ],
            peak: [0.0; MAX_PARTS],
            mean: [0.0; MAX_PARTS],
            distance: [0.0; MAX_PARTS],
            mix: [MONO; MAX_PARTS],
            phases_before: [[[0; MAX_PARTS]; 2]; 2],
        }
    }
}

const PARTS: [usize; 3] = [10, 20, 34];
const PHASE_PARTS: [usize; 3] = [5, 11, 17];

impl Stereo {
    /// Reads the parameters of a frame. When they are broken, both channels get the same sound.
    pub fn read(&mut self, bits: &mut Bits) {
        if let Err(error) = self.try_read(bits) {
            log::debug!("parametric stereo: {}", error.0);
            self.envelopes = vec![NEUTRAL];
        }
    }

    fn try_read(&mut self, bits: &mut Bits) -> Result<(), Broken> {
        if bits.flag() {
            self.has_level = bits.flag();
            if self.has_level {
                self.level_mode = bits.read(3) as usize;
            }
            self.has_coherence = bits.flag();
            if self.has_coherence {
                self.coherence_mode = bits.read(3) as usize;
            }
            self.has_extension = bits.flag();
            if self.level_mode > 5 || self.coherence_mode > 5 {
                self.level_mode = 0;
                self.coherence_mode = 0;
                return Err(Broken("the mode is not defined"));
            }
        }
        let free_borders = bits.flag();
        let index = bits.read(2) as usize;
        let count = if free_borders {
            index + 1
        } else {
            [0, 1, 2, 4][index]
        };

        let before = *self.envelopes.last().unwrap_or(&NEUTRAL);
        let mut envelopes = vec![NEUTRAL; count];
        for (index, envelope) in envelopes.iter_mut().enumerate() {
            envelope.end = if free_borders {
                bits.read(5) as usize
            } else {
                (index + 1) * SLOTS / count - 1
            };
        }
        if !envelopes.is_sorted_by_key(|envelope| envelope.end) {
            return Err(Broken("the borders are not in order"));
        }
        if self.has_level {
            let books = &BOOKS.level[self.level_mode / 3];
            let limit = if self.level_mode >= 3 { 15 } else { 7 };
            read_parts(
                bits,
                &before,
                &mut envelopes,
                books,
                PARTS[self.level_mode % 3],
                |envelope| &mut envelope.level,
                |level| (-limit..=limit).contains(&level).then_some(level),
            )?;
        }
        if self.has_coherence {
            read_parts(
                bits,
                &before,
                &mut envelopes,
                &BOOKS.coherence,
                PARTS[self.coherence_mode % 3],
                |envelope| &mut envelope.coherence,
                |coherence| (0..8).contains(&coherence).then_some(coherence),
            )?;
        }
        self.has_phases = false;
        if self.has_extension {
            let mut size = bits.read(4) as usize;
            if size == 15 {
                size += bits.read(8) as usize;
            }
            let mut extension = bits.split(8 * size)?;
            if extension.left() > 7 && extension.read(2) == 0 {
                self.has_phases = extension.flag();
                if self.has_phases {
                    self.read_phases(&mut extension, &before, &mut envelopes)?;
                }
            }
        }
        bits.check()?;

        // What the stream leaves open stays as it was.
        if envelopes
            .last()
            .is_none_or(|envelope| envelope.end < SLOTS - 1)
        {
            let last = *envelopes.last().unwrap_or(&before);
            envelopes.push(Envelope {
                end: SLOTS - 1,
                ..last
            });
        }
        self.envelopes = envelopes;
        Ok(())
    }

    /// Both kinds of phases alternate, envelope by envelope.
    fn read_phases(
        &self,
        bits: &mut Bits,
        before: &Envelope,
        envelopes: &mut [Envelope],
    ) -> Result<(), Broken> {
        let count = PHASE_PARTS[self.level_mode % 3];
        let mut before = *before;
        for envelope in envelopes {
            for kind in 0..2 {
                read_parts(
                    bits,
                    &before,
                    std::slice::from_mut(envelope),
                    &BOOKS.phases[kind],
                    count,
                    |envelope| &mut envelope.phases[kind],
                    |phase| Some(phase & 7),
                )?;
            }
            before = *envelope;
        }
        Ok(())
    }

    /// Takes the frame in `left`, with some slots of the next one, and makes the two channels of it.
    pub fn apply(&mut self, left: &mut [Slot], right: &mut [Slot]) {
        let level_parts = PARTS[self.level_mode % 3];
        let coherence_parts = PARTS[self.coherence_mode % 3];
        if self.has_level || self.has_coherence {
            let fine =
                self.has_level && level_parts == 34 || self.has_coherence && coherence_parts == 34;
            if fine != self.fine {
                self.change_division(fine);
            }
        }
        let division: &Division = if self.fine { &FINE } else { &COARSE };
        self.split(division, left);
        let copy = self.decorrelate(division);

        for slot in left[..SLOTS].iter_mut().chain(right.iter_mut()) {
            slot.fill([0.0; 2]);
        }
        let mut start = 0;
        let envelopes = std::mem::take(&mut self.envelopes);
        for envelope in &envelopes {
            let targets = self.find_mix(division, envelope);
            let slots = start..envelope.end + 1;
            for band in 0..division.bands {
                let part = usize::from(division.parts[band]);
                let mirrored = division.mirrored.contains(&band);
                let conjugate = |mix: Mix| {
                    mix.map(|value| [value[0], if mirrored { -value[1] } else { value[1] }])
                };
                let mut mix = conjugate(self.mix[part]);
                let target = conjugate(targets[part]);
                let mut step = [[0.0; 2]; 4];
                for ((step, to), from) in step.iter_mut().zip(&target).zip(&mix) {
                    *step = [0, 1].map(|n| (to[n] - from[n]) / slots.len().max(1) as f32);
                }
                let qmf = division.qmf_band(band);
                for index in slots.clone() {
                    for (value, step) in mix.iter_mut().zip(&step) {
                        value[0] += step[0];
                        value[1] += step[1];
                    }
                    let sound = self.sound[band][LONG_DELAY + index];
                    let copy = copy[band][index];
                    for (side, mix) in [(&mut *left, &mix[..2]), (&mut *right, &mix[2..])] {
                        let a = multiply(sound, mix[0]);
                        let b = multiply(copy, mix[1]);
                        let value = &mut side[index][qmf];
                        value[0] += a[0] + b[0];
                        value[1] += a[1] + b[1];
                    }
                }
            }
            self.mix = targets;
            start = envelope.end + 1;
        }

        // A frame without new parameters keeps the last ones.
        let last = envelopes.last().copied().unwrap_or(NEUTRAL);
        self.envelopes.push(Envelope {
            end: SLOTS - 1,
            ..last
        });
    }

    /// Filters have to start anew when the bands change, but the mixture goes on.
    fn change_division(&mut self, fine: bool) {
        self.fine = fine;
        self.sound.fill([[0.0; 2]; LONG_DELAY + SLOTS]);
        self.links.fill([[[0.0; 2]; LINK_HISTORY + SLOTS]; LINKS]);
        self.peak = [0.0; MAX_PARTS];
        self.mean = [0.0; MAX_PARTS];
        self.distance = [0.0; MAX_PARTS];
        self.phases_before = [[[0; MAX_PARTS]; 2]; 2];
        let before = self.mix;
        for number in 0..4 {
            for side in 0..2 {
                let values = before.map(|mix| mix[number][side]);
                let values = if fine {
                    to_fine(&values, |a, b| (a + b) / 2.0)
                } else {
                    to_coarse(&values, |sum, count| sum / count as f32)
                };
                for (mix, value) in self.mix.iter_mut().zip(values) {
                    mix[number][side] = value;
                }
            }
        }
    }

    fn split(&mut self, division: &Division, frame: &[Slot]) {
        for band in &mut self.sound {
            band.copy_within(SLOTS.., 0);
            band[LONG_DELAY..].fill([0.0; 2]);
        }
        for (qmf, input) in self.split_input.iter_mut().enumerate() {
            input.copy_within(SLOTS..SLOTS + REACH, 0);
            for (value, slot) in input[REACH..].iter_mut().zip(frame) {
                *value = slot[qmf];
            }
        }
        for (filters, input) in division.splits.iter().zip(&self.split_input) {
            for (band, filter) in filters {
                let output = &mut self.sound[*band][LONG_DELAY..];
                for (value, input) in output.iter_mut().zip(input.windows(2 * REACH + 1)) {
                    for (&factor, &input) in filter.iter().zip(input.iter().rev()) {
                        let part = multiply(factor, input);
                        value[0] += part[0];
                        value[1] += part[1];
                    }
                }
            }
        }
        let whole_bands = self.sound[..division.bands].iter_mut().enumerate();
        for (band, sound) in whole_bands.skip(division.split_count) {
            let qmf = division.qmf_band(band);
            for (value, slot) in sound[LONG_DELAY..].iter_mut().zip(frame) {
                *value = slot[qmf];
            }
        }
    }

    /// Makes a copy of the sound that is as loud but looks nothing like it.
    fn decorrelate(&mut self, division: &Division) -> Vec<[Complex; SLOTS]> {
        let mut energies = vec![[0.0f32; SLOTS]; division.part_count];
        for (band, &part) in division.parts.iter().enumerate() {
            let values = &self.sound[band][LONG_DELAY..];
            for (energy, value) in energies[usize::from(part)].iter_mut().zip(values) {
                *energy += value[0] * value[0] + value[1] * value[1];
            }
        }
        // After an attack the copy would be heard as an echo, so it is made quieter.
        for (part, row) in energies.iter_mut().enumerate() {
            for value in row {
                let energy = *value;
                self.peak[part] = (self.peak[part] * 0.765_928_3).max(energy);
                self.mean[part] += 0.25 * (energy - self.mean[part]);
                let distance = self.peak[part] - energy;
                self.distance[part] += 0.25 * (distance - self.distance[part]);
                let limit = 1.5 * self.distance[part];
                *value = if limit > self.mean[part] {
                    self.mean[part] / limit
                } else {
                    1.0
                };
            }
        }
        let gains = energies;

        let mut copy = vec![[[0.0; 2]; SLOTS]; division.bands];
        for (band, output) in copy.iter_mut().enumerate() {
            let sound = &self.sound[band];
            let gains = &gains[usize::from(division.parts[band])];
            if band < division.all_pass {
                let decay = 1.0 - 0.05 * band.saturating_sub(division.full_gain) as f32;
                let decay = decay.max(0.0);
                let (turn, link_turns) = &division.turns[band];
                let links = &mut self.links[band];
                for link in links.iter_mut() {
                    link.copy_within(SLOTS.., 0);
                }
                for (index, output) in output.iter_mut().enumerate() {
                    let mut value = multiply(sound[LONG_DELAY + index - 2], *turn);
                    for (number, link) in links.iter_mut().enumerate() {
                        let gain = LINK_GAINS[number] * decay;
                        let place = LINK_HISTORY + index;
                        let delayed =
                            multiply(link[place - LINK_DELAYS[number]], link_turns[number]);
                        let next = [0, 1].map(|n| delayed[n] - gain * value[n]);
                        link[place] = [0, 1].map(|n| value[n] + gain * next[n]);
                        value = next;
                    }
                    *output = value.map(|value| value * gains[index]);
                }
            } else {
                let delay = if band < division.long_delay {
                    LONG_DELAY
                } else {
                    1
                };
                for (index, output) in output.iter_mut().enumerate() {
                    *output = sound[LONG_DELAY + index - delay].map(|value| value * gains[index]);
                }
            }
        }
        copy
    }

    /// The mixture at the end of an envelope, for each part.
    fn find_mix(&mut self, division: &Division, envelope: &Envelope) -> [Mix; MAX_PARTS] {
        let spread = |values: &[i32; MAX_PARTS], count: usize| {
            let mut values = *values;
            if count == 10 {
                for part in (0..20).rev() {
                    values[part] = values[part / 2];
                }
            }
            match (count == 34, self.fine) {
                (false, true) => to_fine(&values, |a, b| (a + b) / 2),
                (true, false) => to_coarse(&values, |sum, count| sum / count),
                _ => values,
            }
        };
        let levels = spread(&envelope.level, PARTS[self.level_mode % 3]);
        let coherences = spread(&envelope.coherence, PARTS[self.coherence_mode % 3]);
        // When the phases end, they fade like at any other change.
        let phases = if self.has_phases {
            envelope
                .phases
                .map(|phases| spread(&phases, PARTS[self.level_mode % 3]))
        } else {
            [[0; MAX_PARTS]; 2]
        };

        let mut mixes = [MONO; MAX_PARTS];
        for (part, mix) in mixes[..division.part_count].iter_mut().enumerate() {
            let level = if self.has_level { levels[part] } else { 0 };
            let coherence = if self.has_coherence {
                coherences[part]
            } else {
                0
            };
            let factors = mix_factors(
                level,
                self.level_mode >= 3,
                coherence,
                self.coherence_mode >= 3,
            );
            let mut turns = [[1.0, 0.0]; 2];
            if part < division.phase_parts {
                let [between, overall] = [0, 1].map(|kind| {
                    let [older, old] = self.phases_before.map(|phases| phases[kind][part]);
                    smooth_phase(older, old, phases[kind][part])
                });
                turns = [overall, multiply(overall, [between[0], -between[1]])];
            }
            *mix = [0, 1, 2, 3].map(|n| turns[n / 2].map(|value| value * factors[n]));
        }
        self.phases_before = [self.phases_before[1], phases];
        mixes
    }
}

impl Division {
    fn qmf_band(&self, band: usize) -> usize {
        if band >= self.split_count {
            return band - self.shift();
        }
        self.splits
            .iter()
            .position(|filters| filters.iter().any(|filter| filter.0 == band))
            .unwrap_or(0)
    }
}

/// Reads one kind of parameter for all envelopes. `check` returns the value to keep, if it is allowed.
fn read_parts(
    bits: &mut Bits,
    before: &Envelope,
    envelopes: &mut [Envelope],
    books: &[Book; 2],
    count: usize,
    field: impl Fn(&mut Envelope) -> &mut [i32; MAX_PARTS],
    check: impl Fn(i32) -> Option<i32>,
) -> Result<(), Broken> {
    let mut before = *before;
    for envelope in envelopes {
        let by_time = bits.flag();
        let book = &books[usize::from(by_time)];
        let old = *field(&mut before);
        let values = field(envelope);
        let mut last = 0;
        for part in 0..count {
            let base = if by_time { old[part] } else { last };
            last = check(base + book.read(bits)).ok_or(Broken("a parameter is out of range"))?;
            values[part] = last;
        }
        before = *envelope;
    }
    bits.check()
}

/// From 34 parts to 20.
fn to_coarse<T: Copy + std::iter::Sum>(
    values: &[T; MAX_PARTS],
    mean: impl Fn(T, i32) -> T,
) -> [T; MAX_PARTS] {
    const GROUPS: [&[usize]; 20] = [
        &[0, 0, 1],
        &[1, 2, 2],
        &[3, 3, 4],
        &[4, 5, 5],
        &[6, 7],
        &[8, 9],
        &[10],
        &[11],
        &[12, 13],
        &[14, 15],
        &[16],
        &[17],
        &[18],
        &[19],
        &[20, 21],
        &[22, 23],
        &[24, 25],
        &[26, 27],
        &[28, 29, 30, 31],
        &[32, 33],
    ];
    let mut result = *values;
    for (target, group) in result.iter_mut().zip(GROUPS) {
        *target = mean(
            group.iter().map(|&part| values[part]).sum(),
            group.len() as i32,
        );
    }
    result
}

/// From 20 parts to 34.
fn to_fine<T: Copy>(values: &[T; MAX_PARTS], mean: impl Fn(T, T) -> T) -> [T; MAX_PARTS] {
    const SOURCES: [(usize, usize); MAX_PARTS] = [
        (0, 0),
        (0, 1),
        (1, 1),
        (2, 2),
        (2, 3),
        (3, 3),
        (4, 4),
        (4, 4),
        (5, 5),
        (5, 5),
        (6, 6),
        (7, 7),
        (8, 8),
        (8, 8),
        (9, 9),
        (9, 9),
        (10, 10),
        (11, 11),
        (12, 12),
        (13, 13),
        (14, 14),
        (14, 14),
        (15, 15),
        (15, 15),
        (16, 16),
        (16, 16),
        (17, 17),
        (17, 17),
        (18, 18),
        (18, 18),
        (18, 18),
        (18, 18),
        (19, 19),
        (19, 19),
    ];
    SOURCES.map(|(a, b)| {
        if a == b {
            values[a]
        } else {
            mean(values[a], values[b])
        }
    })
}

/// The mean direction of three phases, of which the newest counts most.
fn smooth_phase(older: i32, old: i32, now: i32) -> Complex {
    let mut sum = [0.0f32; 2];
    for (phase, weight) in [(older, 0.25), (old, 0.5), (now, 1.0)] {
        let (sine, cosine) = (phase as f32 * std::f32::consts::FRAC_PI_4).sin_cos();
        sum[0] += weight * cosine;
        sum[1] += weight * sine;
    }
    let length = sum[0].hypot(sum[1]);
    sum.map(|value| value / length)
}

/// How much of the sound and of its copy the left side gets, and then the right side.
fn mix_factors(level: i32, fine: bool, coherence: i32, rotated: bool) -> [f32; 4] {
    const COARSE_DB: [f32; 8] = [0.0, 2.0, 4.0, 7.0, 10.0, 14.0, 18.0, 25.0];
    const FINE_DB: [f32; 16] = [
        0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 13.0, 16.0, 19.0, 22.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0,
    ];
    const COHERENCE: [f32; 8] = [1.0, 0.937, 0.841_18, 0.600_92, 0.367_64, 0.0, -0.589, -1.0];
    use std::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_2, SQRT_2};
    let index = level.unsigned_abs() as usize;
    let decibels = if fine {
        FINE_DB[index.min(15)]
    } else {
        COARSE_DB[index.min(7)]
    };
    let ratio = 10f32.powf(decibels * level.signum() as f32 / 20.0);
    let coherence = COHERENCE[coherence.clamp(0, 7) as usize];
    if rotated {
        let coherence = coherence.max(0.05);
        let mut angle = 0.5 * (2.0 * ratio * coherence).atan2(ratio * ratio - 1.0);
        if angle < 0.0 {
            angle += FRAC_PI_2;
        }
        let sum = ratio + 1.0 / ratio;
        let spread = (1.0 + (4.0 * coherence * coherence - 4.0) / (sum * sum)).sqrt();
        let width = ((1.0 - spread) / (1.0 + spread)).max(0.0).sqrt().atan();
        return [
            SQRT_2 * angle.cos() * width.cos(),
            -SQRT_2 * angle.sin() * width.sin(),
            SQRT_2 * angle.sin() * width.cos(),
            SQRT_2 * angle.cos() * width.sin(),
        ];
    }
    let right = SQRT_2 / (1.0 + ratio * ratio).sqrt();
    let left = ratio * right;
    let angle = 0.5 * coherence.acos();
    let tilt = angle * (right - left) * FRAC_1_SQRT_2;
    [
        left * (tilt + angle).cos(),
        left * (tilt + angle).sin(),
        right * (tilt - angle).cos(),
        right * (tilt - angle).sin(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixtures_keep_the_energy() {
        for level in -7..=7 {
            for coherence in 0..8 {
                for rotated in [false, true] {
                    let mix = mix_factors(level, false, coherence, rotated);
                    let energy: f32 = mix.iter().map(|value| value * value).sum();
                    assert!((energy - 2.0).abs() < 1e-3, "{level} {coherence} {energy}");
                }
            }
        }
    }

    #[test]
    fn fine_bands_are_where_the_standard_puts_them() {
        // Taken from the fractional delays: the angle is the frequency times a constant.
        let centre = |band: usize| {
            let [x, y] = FINE.turns[band].0;
            -f64::from(y).atan2(f64::from(x)) / (PI * 0.39)
        };
        for (band, expected) in [
            (0, 1.0 / 12.0),
            (9, -5.0 / 12.0),
            (12, 17.0 / 8.0),
            (14, 0.625),
        ] {
            assert!((centre(band) - expected).abs() < 1e-5, "{band}");
        }
        assert_eq!(COARSE.parts.len(), COARSE.bands);
        assert_eq!(FINE.parts.len(), FINE.bands);
    }
}
