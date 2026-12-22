//! The filter bank of the core, which turns spectra into samples.

use std::f64::consts::PI;

use crate::audio::transform::{CosineTransform, unfold};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Sequence {
    #[default]
    Long,
    Start,
    Short,
    Stop,
}

const LONG: usize = 1024;
const SHORT: usize = 128;
/// Where the short blocks begin to overlap within a long one.
const FLAT: usize = (LONG - SHORT) / 2;

/// The rising halves of both window shapes, in both sizes.
struct Windows {
    long: [Vec<f32>; 2],
    short: [Vec<f32>; 2],
}

fn sine_window(size: usize) -> Vec<f32> {
    (0..size)
        .map(|n| (PI * (n as f64 + 0.5) / (2 * size) as f64).sin() as f32)
        .collect()
}

/// The Kaiser-Bessel derived window.
fn kaiser_window(size: usize, alpha: f64) -> Vec<f32> {
    let bessel = |x: f64| {
        let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
        while term > sum * 1e-17 {
            term *= (x / (2.0 * k)) * (x / (2.0 * k));
            sum += term;
            k += 1.0;
        }
        sum
    };
    let kernel: Vec<f64> = (0..=size)
        .map(|n| {
            let place = 2.0 * n as f64 / size as f64 - 1.0;
            bessel(PI * alpha * (1.0 - place * place).sqrt())
        })
        .collect();
    let total: f64 = kernel.iter().sum();
    let mut sum = 0.0;
    kernel[..size]
        .iter()
        .map(|value| {
            sum += value;
            (sum / total).sqrt() as f32
        })
        .collect()
}

/// Turns spectra into samples.
pub struct FilterBank {
    long: CosineTransform,
    short: CosineTransform,
    windows: Windows,
}

/// What a channel keeps from one block to the next.
#[derive(Clone)]
pub struct Overlap {
    tail: [f32; LONG],
    kaiser: bool,
}

impl Default for Overlap {
    fn default() -> Self {
        Self {
            tail: [0.0; LONG],
            kaiser: false,
        }
    }
}

impl FilterBank {
    pub fn new() -> Self {
        Self {
            long: CosineTransform::new(LONG),
            short: CosineTransform::new(SHORT),
            windows: Windows {
                long: [sine_window(LONG), kaiser_window(LONG, 4.0)],
                short: [sine_window(SHORT), kaiser_window(SHORT, 6.0)],
            },
        }
    }

    /// Replaces the spectrum by samples.
    pub fn run(
        &mut self,
        spectrum: &mut [f32; LONG],
        sequence: Sequence,
        kaiser: bool,
        overlap: &mut Overlap,
    ) {
        // The scale of the inverse transform, 2 / N.
        const LONG_SCALE: f32 = 1.0 / LONG as f32;
        const SHORT_SCALE: f32 = 1.0 / SHORT as f32;
        let before = usize::from(overlap.kaiser);
        let after = usize::from(kaiser);
        let mut block = [0.0f32; 2 * LONG];

        if sequence == Sequence::Short {
            for (index, part) in spectrum.as_chunks_mut::<SHORT>().0.iter_mut().enumerate() {
                self.short.run(part);
                let rise = &self.windows.short[if index == 0 { before } else { after }];
                let fall = &self.windows.short[after];
                let target = &mut block[FLAT + index * SHORT..][..2 * SHORT];
                for n in 0..SHORT {
                    target[n] += unfold(part, n) * rise[n] * SHORT_SCALE;
                    target[SHORT + n] +=
                        unfold(part, SHORT + n) * fall[SHORT - 1 - n] * SHORT_SCALE;
                }
            }
        } else {
            self.long.run(spectrum);
            for (n, value) in block.iter_mut().enumerate() {
                *value = unfold(spectrum, n) * LONG_SCALE;
            }
            let (rising, falling) = block.split_at_mut(LONG);
            if sequence == Sequence::Stop {
                rising[..FLAT].fill(0.0);
                let window = &self.windows.short[before];
                scale(&mut rising[FLAT..FLAT + SHORT], window.iter());
            } else {
                scale(rising, self.windows.long[before].iter());
            }
            if sequence == Sequence::Start {
                let window = &self.windows.short[after];
                scale(&mut falling[FLAT..FLAT + SHORT], window.iter().rev());
                falling[FLAT + SHORT..].fill(0.0);
            } else {
                scale(falling, self.windows.long[after].iter().rev());
            }
        }

        for (n, sample) in spectrum.iter_mut().enumerate() {
            *sample = block[n] + overlap.tail[n];
        }
        overlap.tail.copy_from_slice(&block[LONG..]);
        overlap.kaiser = kaiser;
    }
}

fn scale<'a>(values: &mut [f32], window: impl Iterator<Item = &'a f32>) {
    for (value, factor) in values.iter_mut().zip(window) {
        *value *= factor;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_add_up_to_one() {
        for window in [
            sine_window(1024),
            kaiser_window(1024, 4.0),
            kaiser_window(128, 6.0),
        ] {
            for (rise, fall) in window.iter().zip(window.iter().rev()) {
                assert!((rise * rise + fall * fall - 1.0).abs() < 1e-6);
            }
        }
    }
}
