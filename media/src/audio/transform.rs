//! The cosine transform behind the filter banks of AAC and Vorbis.

use std::f64::consts::PI;

pub type Complex = [f32; 2];

pub fn multiply(a: Complex, b: Complex) -> Complex {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

fn unit(angle: f64) -> Complex {
    [angle.cos() as f32, angle.sin() as f32]
}

/// `y[n] = sum over k of x[k] * cos(pi / size * (n + 1/2) * (k + 1/2))`, by way of a complex Fourier transform of half
/// the size.
pub struct CosineTransform {
    /// Turns the numbers before and after the Fourier transform.
    turns: Vec<Complex>,
    /// The factors of all stages of the Fourier transform, one stage after the other.
    twiddles: Vec<Complex>,
    /// Where each number goes before the first stage.
    order: Vec<u32>,
    scratch: Vec<Complex>,
}

impl CosineTransform {
    /// `size` must be a power of two, and at least 4.
    pub fn new(size: usize) -> Self {
        let half = size / 2;
        let stages = half.trailing_zeros();
        let mut twiddles = Vec::with_capacity(half);
        for stage in 0..stages {
            let span = 1 << stage;
            twiddles.extend((0..span).map(|n| unit(-PI * n as f64 / span as f64)));
        }
        Self {
            turns: (0..half)
                .map(|n| unit(-PI * (8 * n + 1) as f64 / (8 * size) as f64))
                .collect(),
            twiddles,
            order: (0..half as u32)
                .map(|n| n.reverse_bits() >> (32 - stages))
                .collect(),
            scratch: vec![[0.0; 2]; half],
        }
    }

    pub fn run(&mut self, data: &mut [f32]) {
        let half = self.scratch.len();
        let size = 2 * half;
        let data = &mut data[..size];
        for (n, (&turn, &target)) in self.turns.iter().zip(&self.order).enumerate() {
            self.scratch[target as usize] = multiply([data[2 * n], data[size - 1 - 2 * n]], turn);
        }

        let mut twiddles = &self.twiddles[..];
        let mut span = 1;
        while span < half {
            let (stage, rest) = twiddles.split_at(span);
            for block in self.scratch.chunks_exact_mut(2 * span) {
                let (low, high) = block.split_at_mut(span);
                for ((a, b), &twiddle) in low.iter_mut().zip(high).zip(stage) {
                    let turned = multiply(*b, twiddle);
                    *b = [a[0] - turned[0], a[1] - turned[1]];
                    *a = [a[0] + turned[0], a[1] + turned[1]];
                }
            }
            twiddles = rest;
            span *= 2;
        }

        for (n, (&value, &turn)) in self.scratch.iter().zip(&self.turns).enumerate() {
            let turned = multiply(value, turn);
            data[2 * n] = turned[0];
            data[size - 1 - 2 * n] = -turned[1];
        }
    }
}

/// Element `n` of an inverse modified cosine transform. Its output is twice as long as `half`, the result of the plain
/// transform, and mirrors it.
pub fn unfold(half: &[f32], n: usize) -> f32 {
    let size = half.len();
    let place = n + size / 2;
    if place < size {
        half[place]
    } else if place < 2 * size {
        -half[2 * size - 1 - place]
    } else {
        -half[place - 2 * size]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transform_matches_its_definition() {
        for size in [4, 32, 64, 128, 1024] {
            let input: Vec<f32> = (0..size)
                .map(|n| ((n * n * 7 + 3) % 31) as f32 - 15.0)
                .collect();
            let mut output = input.clone();
            CosineTransform::new(size).run(&mut output);
            for (n, &value) in output.iter().enumerate() {
                let expected: f64 = input
                    .iter()
                    .enumerate()
                    .map(|(k, &x)| {
                        let angle = PI / size as f64 * (n as f64 + 0.5) * (k as f64 + 0.5);
                        f64::from(x) * angle.cos()
                    })
                    .sum();
                assert!(
                    (f64::from(value) - expected).abs() < 1e-6 * size as f64,
                    "{size} {n}: {value} {expected}"
                );
            }
        }
    }
}
