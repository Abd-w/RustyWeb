//! The filter banks of SBR: 32 bands of the core on the way in, and 64 bands (or 32) on the way out.

use std::f64::consts::PI;
use std::sync::LazyLock;

use super::tables::QMF_WINDOW;
use crate::audio::transform::{Complex, CosineTransform, multiply};

/// How many slots a frame has, and how many samples of the core a slot has.
pub const SLOTS: usize = 32;
pub const CORE_BANDS: usize = 32;
pub const BANDS: usize = 64;

pub type Slot = [Complex; BANDS];

/// All 640 values of the prototype filter, of which the second half mirrors the first.
static WINDOW: LazyLock<Vec<f32>> = LazyLock::new(|| {
    (0..640)
        .map(|n| match n {
            0..=320 => QMF_WINDOW[n],
            384 | 512 => -QMF_WINDOW[640 - n],
            _ => QMF_WINDOW[640 - n],
        })
        .collect()
});

/// Every second value, for the banks with 32 bands.
static HALF_WINDOW: LazyLock<Vec<f32>> =
    LazyLock::new(|| WINDOW.iter().copied().step_by(2).collect());

/// `sum over n of data[n] * sin(pi / size * (k + 1/2) * (n + 1/2))`
fn sine_transform(transform: &mut CosineTransform, data: &mut [f32]) {
    data.reverse();
    transform.run(data);
    for value in data.iter_mut().skip(1).step_by(2) {
        *value = -*value;
    }
}

/// Splits the core into bands.
pub struct Analysis {
    transform: CosineTransform,
    turns: [Complex; CORE_BANDS],
    /// The samples of the frame before that the filter still reaches, and then the frame.
    samples: Vec<f32>,
}

const HISTORY: usize = 320 - CORE_BANDS;

impl Analysis {
    pub fn new() -> Self {
        Self {
            transform: CosineTransform::new(CORE_BANDS),
            turns: std::array::from_fn(|k| {
                let angle = -3.0 * PI / 128.0 * (k as f64 + 0.5);
                [2.0 * angle.cos() as f32, 2.0 * angle.sin() as f32]
            }),
            samples: vec![0.0; HISTORY + SLOTS * CORE_BANDS],
        }
    }

    pub fn run(&mut self, frame: &[f32], output: &mut [[Complex; CORE_BANDS]]) {
        self.samples.copy_within(SLOTS * CORE_BANDS.., 0);
        self.samples[HISTORY..].copy_from_slice(frame);
        for (index, slot) in output[..SLOTS].iter_mut().enumerate() {
            let newest_last = &self.samples[index * CORE_BANDS..][..320];
            let mut folded = [0.0f32; 64];
            for (n, (sample, factor)) in
                newest_last.iter().rev().zip(HALF_WINDOW.iter()).enumerate()
            {
                folded[n % 64] += sample * factor;
            }
            let mut cosine: [f32; CORE_BANDS] = std::array::from_fn(|n| folded[n] - folded[63 - n]);
            let mut sine: [f32; CORE_BANDS] = std::array::from_fn(|n| folded[n] + folded[63 - n]);
            self.transform.run(&mut cosine);
            sine_transform(&mut self.transform, &mut sine);
            for (k, value) in slot.iter_mut().enumerate() {
                *value = multiply([cosine[k], sine[k]], self.turns[k]);
            }
        }
    }
}

/// Puts the bands together. With 32 bands instead of 64 the output has the rate of the core.
pub struct Synthesis {
    transform: CosineTransform,
    bands: usize,
    /// Only for 32 bands, which need another phase.
    turns: Vec<Complex>,
    history: Vec<f32>,
}

impl Synthesis {
    pub fn new(bands: usize) -> Self {
        let turns = (0..bands)
            .map(|k| {
                let angle = if bands == BANDS {
                    0.0
                } else {
                    -PI / 128.0 * (k as f64 + 0.5)
                };
                [angle.cos() as f32 / 64.0, angle.sin() as f32 / 64.0]
            })
            .collect();
        Self {
            transform: CosineTransform::new(bands),
            bands,
            turns,
            history: vec![0.0; 20 * bands],
        }
    }

    pub fn run_all(&mut self, slots: &[Slot]) -> Vec<f32> {
        let mut output = Vec::with_capacity(slots.len() * self.bands);
        for slot in slots {
            self.run(slot, &mut output);
        }
        output
    }

    /// Appends the samples of one slot.
    fn run(&mut self, slot: &Slot, output: &mut Vec<f32>) {
        let size = self.bands;
        let mut real = [0.0f32; BANDS];
        let mut imaginary = [0.0f32; BANDS];
        for (k, (&value, &turn)) in slot.iter().zip(&self.turns).enumerate() {
            [real[k], imaginary[k]] = multiply(value, turn);
        }
        self.transform.run(&mut real[..size]);
        sine_transform(&mut self.transform, &mut imaginary[..size]);

        self.history.copy_within(..18 * size, 2 * size);
        let (first, second) = self.history[..2 * size].split_at_mut(size);
        for n in 0..size {
            first[n] = imaginary[n] - real[n];
            second[size - 1 - n] = imaginary[n] + real[n];
        }

        let window = if size == BANDS {
            &**WINDOW
        } else {
            &**HALF_WINDOW
        };
        let start = output.len();
        output.resize(start + size, 0.0);
        let output = &mut output[start..];
        for pair in 0..5 {
            for (part, place) in [(2 * pair, 4 * pair), (2 * pair + 1, 4 * pair + 3)] {
                let factors = &window[part * size..][..size];
                let values = &self.history[place * size..][..size];
                for ((sample, factor), value) in output.iter_mut().zip(factors).zip(values) {
                    *sample += factor * value;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bands taken apart and put together again give the signal back, later.
    #[test]
    fn banks_reconstruct_the_signal() {
        for (bands, delay) in [(BANDS, 578), (CORE_BANDS, 289)] {
            let step = 2.0 * PI * 0.013;
            let input: Vec<f32> = (0..3 * 1024)
                .map(|n| (f64::from(n) * step).sin() as f32)
                .collect();
            let mut analysis = Analysis::new();
            let mut synthesis = Synthesis::new(bands);
            let mut output = Vec::new();
            for frame in input.as_chunks::<1024>().0 {
                let mut low = [[[0.0; 2]; CORE_BANDS]; SLOTS];
                analysis.run(frame, &mut low);
                let slots = low.map(|low| {
                    let mut slot = [[0.0; 2]; BANDS];
                    slot[..CORE_BANDS].copy_from_slice(&low);
                    slot
                });
                output.extend(synthesis.run_all(&slots));
            }
            let factor = (bands / CORE_BANDS) as f64;
            for (n, &value) in output.iter().enumerate().skip(1500) {
                let expected = ((n - delay) as f64 * step / factor).sin();
                assert!((f64::from(value) - expected).abs() < 2e-3, "{bands} {n}");
            }
        }
    }
}
