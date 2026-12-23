//! Shows HDR pictures on normal screens.
//!
//! HDR describes light up to 10000 nits, or relative to the screen in the case of HLG, and colours that most screens do
//! not have. This squeezes the bright parts with the same curve as Chromium does, so that pages look alike, and moves
//! the colours to those of a normal screen.

use std::sync::LazyLock;

use crate::Transfer;

/// The brightness of white paper in HDR video, in nits (ITU-R BT.2408).
const WHITE: f32 = 203.0;
/// The brightest light that is still told apart from brighter ones. Most HDR video is made for this.
const PEAK: f32 = 1000.0;

/// The part of each primary colour in the brightness, in BT.2020.
const BRIGHTNESS: [f32; 3] = [0.2627, 0.678, 0.0593];

/// From the primary colours of BT.2020 to those of BT.709.
const TO_709: [[f32; 3]; 3] = [
    [1.6605, -0.5876, -0.0728],
    [-0.1246, 1.1329, -0.0083],
    [-0.0182, -0.1006, 1.1187],
];

/// How finely the way back to 8 bits is tabled. The steps are even in the square root of the light, which is about how
/// eyes see it.
const STEPS: usize = 2048;
/// The size of the table, which is a power of two so that no index is outside.
const TABLE: usize = 2 * STEPS;

pub(super) struct Tone {
    /// The light for each value, where 1 is white paper. For HLG, this is before the factor for the screen.
    light: [f32; 256],
    is_hlg: bool,
    bytes: Box<[u8; TABLE]>,
}

static PQ: LazyLock<Tone> = LazyLock::new(|| Tone::make(pq_nits, false));
static HLG: LazyLock<Tone> = LazyLock::new(|| Tone::make(|value| hlg_light(value) * PEAK, true));

impl Tone {
    /// `None` when the picture is made for a normal screen.
    pub(super) fn new(transfer: Transfer) -> Option<&'static Self> {
        match transfer {
            Transfer::Sdr => None,
            Transfer::Pq => Some(&PQ),
            Transfer::Hlg => Some(&HLG),
        }
    }

    fn make(nits: impl Fn(f32) -> f32, is_hlg: bool) -> Self {
        let bytes = std::array::from_fn(|step| {
            let light = (step.min(STEPS) as f32 / STEPS as f32).powi(2);
            let value = if light <= 0.003_130_8 {
                light * 12.92
            } else {
                1.055 * light.powf(1.0 / 2.4) - 0.055
            };
            (value * 255.0).round() as u8
        });
        Self {
            light: std::array::from_fn(|value| nits(value as f32 / 255.0) / WHITE),
            is_hlg,
            bytes: Box::new(bytes),
        }
    }

    /// In several short loops, because the compiler can use wide registers only for those that look nothing up.
    #[inline(always)]
    pub(super) fn adapt(&self, bgra: &mut [u8]) {
        const COUNT: usize = 128;
        let mut light = [[0.0f32; COUNT]; 3];
        let mut steps = [[0i32; COUNT]; 3];
        for pixels in bgra.as_chunks_mut::<4>().0.chunks_mut(COUNT) {
            for (index, pixel) in pixels.iter().enumerate() {
                light[0][index] = self.light[usize::from(pixel[2])];
                light[1][index] = self.light[usize::from(pixel[1])];
                light[2][index] = self.light[usize::from(pixel[0])];
            }
            for index in 0..COUNT {
                let mut colour = [light[0][index], light[1][index], light[2][index]];
                if self.is_hlg {
                    // The screen makes bright scenes stand out more: the power 1.2 of the brightness.
                    let factor = fifth_root(sum(colour, BRIGHTNESS) * (WHITE / PEAK));
                    colour = colour.map(|light| light * factor);
                }
                let top = colour[0].max(colour[1]).max(colour[2]);
                let squeeze = (1.0 + top * ((WHITE / PEAK) * (WHITE / PEAK))) / (1.0 + top);
                for (steps, row) in steps.iter_mut().zip(TO_709) {
                    let light = (sum(colour, row) * squeeze).clamp(0.0, 1.0);
                    steps[index] = (light.sqrt() * STEPS as f32 + 0.5) as i32;
                }
            }
            for (index, pixel) in pixels.iter_mut().enumerate() {
                let byte = |colour: usize| self.bytes[steps[colour][index] as usize & (TABLE - 1)];
                *pixel = [byte(2), byte(1), byte(0), 255];
            }
        }
    }
}

/// Close enough to be seen as the same, and made of what processors do for many numbers at a time.
#[inline(always)]
fn fifth_root(value: f32) -> f32 {
    let value = value + 1e-6;
    let eighth = value.sqrt().sqrt().sqrt();
    let guess = eighth * eighth.sqrt();
    let square = guess * guess;
    (4.0 * guess + value / (square * square)) * 0.2
}

#[inline(always)]
fn sum(light: [f32; 3], factors: [f32; 3]) -> f32 {
    light[0] * factors[0] + light[1] * factors[1] + light[2] * factors[2]
}

/// The light of a PQ value from 0 to 1 (SMPTE ST 2084).
fn pq_nits(value: f32) -> f32 {
    const M1: f32 = 2610.0 / 16384.0;
    const M2: f32 = 2523.0 / 32.0;
    const C1: f32 = 3424.0 / 4096.0;
    const C2: f32 = 2413.0 / 128.0;
    const C3: f32 = 2392.0 / 128.0;
    let power = value.powf(1.0 / M2);
    10_000.0 * ((power - C1).max(0.0) / (C2 - C3 * power)).powf(1.0 / M1)
}

/// The light of an HLG value from 0 to 1, as the camera saw it, relative to the brightest (ITU-R BT.2100).
fn hlg_light(value: f32) -> f32 {
    const A: f32 = 0.178_832_77;
    const B: f32 = 0.284_668_92;
    const C: f32 = 0.559_910_7;
    if value <= 0.5 {
        value * value / 3.0
    } else {
        (((value - C) / A).exp() + B) / 12.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grey(transfer: Transfer, value: u8) -> u8 {
        let mut pixel = [value, value, value, 255];
        Tone::new(transfer).unwrap().adapt(&mut pixel);
        assert!(pixel[0].abs_diff(pixel[1]) <= 1 && pixel[1].abs_diff(pixel[2]) <= 1);
        assert_eq!(pixel[3], 255);
        pixel[1]
    }

    #[test]
    fn known_values_have_the_right_light() {
        assert!((pq_nits(0.508) - 100.0).abs() < 1.0);
        assert!((pq_nits(1.0) - 10_000.0).abs() < 1.0);
        assert!((hlg_light(0.5) - 1.0 / 12.0).abs() < 1e-4);
        assert!((hlg_light(1.0) - 1.0).abs() < 1e-3);
    }

    #[test]
    fn the_fifth_root_is_close() {
        for value in [1e-4f32, 1e-3, 0.01, 0.1, 0.5, 1.0] {
            let ratio = fifth_root(value) / value.powf(0.2);
            assert!((0.97..1.03).contains(&ratio), "{value}: {ratio}");
        }
    }

    #[test]
    fn grey_rises_from_black_to_white() {
        for transfer in [Transfer::Pq, Transfer::Hlg] {
            let shades: Vec<u8> = (0..=255).map(|value| grey(transfer, value)).collect();
            assert!(shades.is_sorted());
            assert_eq!((shades[0], shades[255]), (0, 255));
        }
        // White paper is 58 % of PQ and 75 % of HLG, and looks nearly white.
        for shade in [grey(Transfer::Pq, 148), grey(Transfer::Hlg, 191)] {
            assert!((180..=205).contains(&shade), "{shade}");
        }
    }

    #[test]
    fn strong_colours_stay_what_they_are() {
        let mut pixel = [20, 20, 160, 255];
        Tone::new(Transfer::Pq).unwrap().adapt(&mut pixel);
        assert!(
            pixel[2] > 200 && pixel[0] < 30 && pixel[1] < 30,
            "{pixel:?}"
        );
    }
}
