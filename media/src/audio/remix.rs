//! Turns one arrangement of speakers into another.

use std::borrow::Cow;
use std::f32::consts::FRAC_1_SQRT_2 as HALF;

/// Mixes interleaved samples with the "speakers" rules of the Web Audio API, which knows 1, 2, 4 and 6 channels.
///
/// 7.1 is not in these rules. Its sides and backs go to the surround channels of 5.1 first, because playing it on two
/// speakers must not lose what is said in the centre. All other cases keep the channels that both sides have.
pub fn remix(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    let (from, to) = (from as usize, to as usize);
    if from == to || from == 0 || to == 0 {
        return samples.to_vec();
    }
    let mut samples = Cow::Borrowed(samples);
    let mut from = from;
    if from == 8 && to < 8 {
        samples = Cow::Owned(convert(&samples, |[fl, fr, c, lfe, bl, br, sl, sr]| {
            [fl, fr, c, lfe, HALF * (bl + sl), HALF * (br + sr)]
        }));
        from = 6;
    }
    match (from, to) {
        (1, 2) => convert(&samples, |[m]| [m; 2]),
        (1, 4) => convert(&samples, |[m]| [m, m, 0.0, 0.0]),
        (1, 6) => convert(&samples, |[m]| [0.0, 0.0, m, 0.0, 0.0, 0.0]),
        (1, 8) => convert(&samples, |[m]| [0.0, 0.0, m, 0.0, 0.0, 0.0, 0.0, 0.0]),
        (4, 6) => convert(&samples, |[l, r, sl, sr]| [l, r, 0.0, 0.0, sl, sr]),
        (4, 8) => convert(&samples, |[l, r, sl, sr]| {
            [l, r, 0.0, 0.0, sl, sr, 0.0, 0.0]
        }),
        (2, 1) => convert(&samples, |[l, r]| [0.5 * (l + r)]),
        (4, 1) => convert(&samples, |[l, r, sl, sr]| [0.25 * (l + r + sl + sr)]),
        (6, 1) => convert(&samples, |[l, r, c, _, sl, sr]| {
            [HALF * (l + r) + c + 0.5 * (sl + sr)]
        }),
        (4, 2) => convert(&samples, |[l, r, sl, sr]| [0.5 * (l + sl), 0.5 * (r + sr)]),
        (6, 2) => convert(&samples, |[l, r, c, _, sl, sr]| {
            [l + HALF * (c + sl), r + HALF * (c + sr)]
        }),
        (6, 4) => convert(&samples, |[l, r, c, _, sl, sr]| {
            [l + HALF * c, r + HALF * c, sl, sr]
        }),
        _ if from == to => samples.into_owned(),
        _ => {
            let both = from.min(to);
            let mut output = vec![0.0; samples.len() / from * to];
            for (input, output) in samples.chunks_exact(from).zip(output.chunks_exact_mut(to)) {
                output[..both].copy_from_slice(&input[..both]);
            }
            output
        }
    }
}

fn convert<const FROM: usize, const TO: usize>(
    samples: &[f32],
    mix: impl Fn([f32; FROM]) -> [f32; TO],
) -> Vec<f32> {
    let frames = samples.as_chunks::<FROM>().0;
    frames.iter().flat_map(|&frame| mix(frame)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follows_the_speaker_rules() {
        assert_eq!(remix(&[0.5, -0.25], 1, 2), [0.5, 0.5, -0.25, -0.25]);
        assert_eq!(remix(&[0.5], 1, 6), [0.0, 0.0, 0.5, 0.0, 0.0, 0.0]);
        assert_eq!(remix(&[0.5, 0.25], 2, 1), [0.375]);
        assert_eq!(remix(&[0.5, 0.25], 2, 6), [0.5, 0.25, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(remix(&[1.0, 0.0, 0.5, 0.25], 4, 2), [0.75, 0.125]);
        let surround = [0.1, 0.2, 0.3, 0.9, 0.4, 0.5];
        assert_eq!(
            remix(&surround, 6, 2),
            [0.1 + HALF * (0.3 + 0.4), 0.2 + HALF * (0.3 + 0.5)]
        );
        assert_eq!(
            remix(&surround, 6, 1),
            [HALF * (0.1 + 0.2) + 0.3 + 0.5 * (0.4 + 0.5)]
        );
        assert_eq!(
            remix(&surround, 6, 4),
            [0.1 + HALF * 0.3, 0.2 + HALF * 0.3, 0.4, 0.5]
        );
    }

    #[test]
    fn keeps_the_centre_of_eight_channels() {
        let mut sound = [0.0; 8];
        sound[2] = 1.0;
        assert_eq!(remix(&sound, 8, 2), [HALF, HALF]);
        assert_eq!(remix(&sound, 8, 6), [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn other_layouts_keep_what_both_have() {
        assert_eq!(remix(&[1.0, 2.0, 3.0], 3, 2), [1.0, 2.0]);
        assert_eq!(remix(&[1.0, 2.0, 3.0], 3, 5), [1.0, 2.0, 3.0, 0.0, 0.0]);
    }
}
