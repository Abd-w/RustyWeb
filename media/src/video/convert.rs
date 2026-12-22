//! Turns pictures into pixels for the screen.

use std::thread;

use super::light::Tone;
use super::{Matrix, Picture, Plane, Subsampling};
use crate::Turn;

/// Below this many pixels, starting threads takes longer than it saves.
const PIXELS_PER_THREAD: usize = 1 << 20;

/// Converts a picture to 8-bit BGRA without gaps between the rows, upright and for a normal screen. All pixels are
/// opaque.
pub fn to_bgra(picture: &Picture, out: &mut Vec<u8>) {
    if picture.look.turn == Turn::None {
        return to_bgra_lying(picture, out);
    }
    let mut lying = Vec::new();
    to_bgra_lying(picture, &mut lying);
    out.resize(lying.len(), 0);
    let size = (picture.width as usize, picture.height as usize);
    turn(
        lying.as_chunks().0,
        size,
        picture.look.turn,
        out.as_chunks_mut().0,
    );
}

fn turn(pixels: &[[u8; 4]], (width, height): (usize, usize), turn: Turn, out: &mut [[u8; 4]]) {
    // Small squares at a time, because going down a column needs a new part of the memory for each pixel.
    const SQUARE: usize = 16;
    let (out_width, _) = turn.apply((width, height));
    for top in (0..height).step_by(SQUARE) {
        for left in (0..width).step_by(SQUARE) {
            for y in top..height.min(top + SQUARE) {
                for x in left..width.min(left + SQUARE) {
                    let (to_x, to_y) = match turn {
                        Turn::None => (x, y),
                        Turn::Right => (height - 1 - y, x),
                        Turn::Half => (width - 1 - x, height - 1 - y),
                        Turn::Left => (y, width - 1 - x),
                    };
                    out[to_y * out_width + to_x] = pixels[y * width + x];
                }
            }
        }
    }
}

fn to_bgra_lying(picture: &Picture, out: &mut Vec<u8>) {
    let (width, height) = (picture.width as usize, picture.height as usize);
    // This keeps the old bytes when the size stays the same, because all of them are overwritten.
    out.resize(width * height * 4, 0);
    if out.is_empty() {
        return;
    }
    let converter = Converter::new(picture);
    if !converter.planes_are_complete() {
        out.as_chunks_mut().0.fill([0, 0, 0, 255]);
        return;
    }
    let cores = thread::available_parallelism().map_or(1, |count| count.get());
    let threads = (width * height / PIXELS_PER_THREAD).clamp(1, cores.min(4));
    let rows = height.div_ceil(threads);
    thread::scope(|scope| {
        let mut bands = out.chunks_mut(rows * width * 4).enumerate();
        let first = bands.next();
        for (index, band) in bands {
            let converter = &converter;
            scope.spawn(move || converter.convert(index * rows, band));
        }
        if let Some((_, band)) = first {
            converter.convert(0, band);
        }
    });
}

struct Converter<'a> {
    picture: &'a Picture,
    width: usize,
    height: usize,
    /// The size of the colour planes, or 0 for a greyscale picture.
    chroma_width: usize,
    chroma_height: usize,
    factors: Factors,
    /// Only for HDR.
    tone: Option<&'static Tone>,
}

/// Fixed-point factors. Results have 6 bits after the point. Each factor is applied as the high half of a 16-bit
/// product, which has to fit in an `i16`, so the whole part of a factor is added separately.
struct Factors {
    black: i16,
    /// What to add to 1 times the brightness.
    y: i16,
    /// What to add to 1 times the colour difference.
    red_v: i16,
    blue_u: i16,
    /// These have no whole part.
    green_u: i16,
    green_v: i16,
}

impl Factors {
    fn new(matrix: Matrix, full_range: bool) -> Self {
        let (red, blue) = match matrix {
            Matrix::Bt601 => (0.299, 0.114),
            Matrix::Bt709 | Matrix::Identity => (0.2126, 0.0722),
            Matrix::Bt2020 => (0.2627, 0.0593),
        };
        let green = 1.0 - red - blue;
        let (black, y_scale, chroma_scale): (_, f64, f64) = if full_range {
            (0, 1.0, 1.0)
        } else {
            (16, 255.0 / 219.0, 255.0 / 224.0)
        };
        let red_v = 2.0 * (1.0 - red) * chroma_scale;
        let blue_u = 2.0 * (1.0 - blue) * chroma_scale;
        let fixed = |factor: f64| (factor * 16384.0).round() as i16;
        Self {
            black,
            y: ((y_scale - 1.0) * 32768.0).round() as i16,
            red_v: fixed(red_v - 1.0),
            blue_u: fixed(blue_u - 1.0),
            green_u: fixed(-blue_u * blue / green),
            green_v: fixed(-red_v * red / green),
        }
    }
}

impl<'a> Converter<'a> {
    fn new(picture: &'a Picture) -> Self {
        let (width, height) = (picture.width as usize, picture.height as usize);
        let (chroma_width, chroma_height) = match picture.subsampling {
            _ if picture.planes[1].data.is_empty() => (0, 0),
            Subsampling::Yuv420 => (width.div_ceil(2), height.div_ceil(2)),
            Subsampling::Yuv422 => (width.div_ceil(2), height),
            Subsampling::Yuv444 => (width, height),
        };
        Self {
            picture,
            width,
            height,
            chroma_width,
            chroma_height,
            factors: Factors::new(picture.matrix, picture.full_range),
            tone: Tone::new(picture.look.transfer),
        }
    }

    fn planes_are_complete(&self) -> bool {
        let complete = |plane: &Plane, width: usize, height: usize| {
            height == 0
                || plane.stride >= width && plane.data.len() >= plane.stride * (height - 1) + width
        };
        let [y, u, v] = &self.picture.planes;
        complete(y, self.width, self.height)
            && complete(u, self.chroma_width, self.chroma_height)
            && complete(v, self.chroma_width, self.chroma_height)
    }

    fn convert(&self, first_row: usize, out: &mut [u8]) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: the processor has AVX2.
            unsafe { self.convert_avx2(first_row, out) };
            return;
        }
        self.convert_rows(first_row, out);
    }

    /// The same code, for the compiler to use wider registers in.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn convert_avx2(&self, first_row: usize, out: &mut [u8]) {
        self.convert_rows(first_row, out);
    }

    #[inline(always)]
    fn convert_rows(&self, first_row: usize, out: &mut [u8]) {
        let mut blended = vec![128; self.chroma_width];
        let mut u = vec![128; self.width + 1];
        let mut v = vec![128; self.width + 1];
        for (index, out) in out.chunks_exact_mut(self.width * 4).enumerate() {
            let row = first_row + index;
            if self.chroma_width > 0 {
                self.scale_chroma(&self.picture.planes[1], row, &mut blended, &mut u);
                self.scale_chroma(&self.picture.planes[2], row, &mut blended, &mut v);
            }
            let y = plane_row(&self.picture.planes[0], row, self.width);
            let (u, v) = (&u[..self.width], &v[..self.width]);
            if self.picture.matrix == Matrix::Identity {
                self.convert_identity(y, u, v, out);
            } else {
                self.convert_row(y, u, v, out);
                if let Some(tone) = self.tone {
                    tone.adapt(out);
                }
            }
        }
    }

    /// Makes a row of colour as wide as the picture. Colour samples are halfway between two rows, and in line with
    /// the left one of two columns, which is where MPEG video has them.
    #[inline(always)]
    fn scale_chroma(&self, plane: &Plane, row: usize, blended: &mut [u8], out: &mut [u8]) {
        if self.chroma_width == self.width {
            out[..self.width].copy_from_slice(plane_row(plane, row, self.width));
            return;
        }
        if self.chroma_height == self.height {
            blended.copy_from_slice(plane_row(plane, row, self.chroma_width));
        } else {
            let near = row / 2;
            let far = if row.is_multiple_of(2) {
                near.saturating_sub(1)
            } else {
                (near + 1).min(self.chroma_height - 1)
            };
            let near = plane_row(plane, near, self.chroma_width);
            let far = plane_row(plane, far, self.chroma_width);
            for ((out, &near), &far) in blended.iter_mut().zip(near).zip(far) {
                *out = ((3 * u16::from(near) + u16::from(far) + 2) >> 2) as u8;
            }
        }
        let last = blended[self.chroma_width - 1];
        let pairs = out.as_chunks_mut().0;
        for (out, pair) in pairs.iter_mut().zip(blended.windows(2)) {
            let (left, right) = (pair[0], pair[1]);
            *out = [left, ((u16::from(left) + u16::from(right) + 1) >> 1) as u8];
        }
        pairs[self.chroma_width - 1] = [last; 2];
    }

    #[inline(always)]
    fn convert_row(&self, y: &[u8], u: &[u8], v: &[u8], out: &mut [u8]) {
        let factors = &self.factors;
        let pixels = out.as_chunks_mut().0;
        for (((out, &y), &u), &v) in pixels.iter_mut().zip(y).zip(u).zip(v) {
            let y = i16::from(y) - factors.black;
            let u = i16::from(u) - 128;
            let v = i16::from(v) - 128;
            // Half a step to round to nearest, and a little for what the products lose.
            let y = (y << 6) + high(y << 7, factors.y) + 33;
            let red = y.saturating_add((v << 6) + high(v << 8, factors.red_v));
            let green =
                y.saturating_add(high(u << 8, factors.green_u) + high(v << 8, factors.green_v));
            let blue = y.saturating_add((u << 6) + high(u << 8, factors.blue_u));
            *out = [to_byte(blue), to_byte(green), to_byte(red), 255];
        }
    }

    #[inline(always)]
    fn convert_identity(&self, green: &[u8], blue: &[u8], red: &[u8], out: &mut [u8]) {
        let factors = &self.factors;
        let scale = |value: u8| {
            let value = i16::from(value) - factors.black;
            to_byte((value << 6) + high(value << 7, factors.y) + 32)
        };
        let pixels = out.as_chunks_mut().0;
        for (((out, &green), &blue), &red) in pixels.iter_mut().zip(green).zip(blue).zip(red) {
            *out = [scale(blue), scale(green), scale(red), 255];
        }
    }
}

#[inline(always)]
fn high(a: i16, b: i16) -> i16 {
    ((i32::from(a) * i32::from(b)) >> 16) as i16
}

#[inline(always)]
fn to_byte(value: i16) -> u8 {
    (value >> 6).clamp(0, 255) as u8
}

#[inline(always)]
fn plane_row(plane: &Plane, row: usize, width: usize) -> &[u8] {
    &plane.data[row * plane.stride..][..width]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Look;

    fn flat(y: u8, u: u8, v: u8, matrix: Matrix, full_range: bool) -> Picture {
        let plane = |value, size: usize, stride| Plane {
            data: vec![value; size],
            stride,
        };
        Picture {
            pts: 0,
            width: 33,
            height: 3,
            planes: [plane(y, 120, 40), plane(u, 40, 20), plane(v, 40, 20)],
            subsampling: Subsampling::Yuv420,
            matrix,
            full_range,
            look: Look::default(),
        }
    }

    /// The definition in ITU-T H.273, with floating point.
    fn exact(y: u8, u: u8, v: u8, matrix: Matrix, full_range: bool) -> [f64; 3] {
        let (red, blue) = match matrix {
            Matrix::Bt601 => (0.299, 0.114),
            Matrix::Bt709 => (0.2126, 0.0722),
            _ => (0.2627, 0.0593),
        };
        let (y, u, v) = (f64::from(y), f64::from(u) - 128.0, f64::from(v) - 128.0);
        let (y, u, v) = if full_range {
            (y / 255.0, u / 255.0, v / 255.0)
        } else {
            ((y - 16.0) / 219.0, u / 224.0, v / 224.0)
        };
        let r = y + 2.0 * (1.0 - red) * v;
        let b = y + 2.0 * (1.0 - blue) * u;
        let g = (y - red * r - blue * b) / (1.0 - red - blue);
        [b, g, r].map(|value| (value * 255.0).clamp(0.0, 255.0))
    }

    #[test]
    fn colours_are_right_for_all_matrices_and_ranges() {
        let mut out = Vec::new();
        let steps = || (0..=255).step_by(15).map(|value| value as u8);
        for matrix in [Matrix::Bt601, Matrix::Bt709, Matrix::Bt2020] {
            for full_range in [false, true] {
                for y in steps() {
                    for (u, v) in steps().flat_map(|u| steps().map(move |v| (u, v))) {
                        to_bgra(&flat(y, u, v, matrix, full_range), &mut out);
                        assert_eq!(out.len(), 33 * 3 * 4);
                        assert!(
                            out.as_chunks::<4>()
                                .0
                                .iter()
                                .all(|pixel| *pixel == out[..4])
                        );
                        assert_eq!(out[3], 255);
                        for (got, exact) in out.iter().zip(exact(y, u, v, matrix, full_range)) {
                            let error = (f64::from(*got) - exact).abs();
                            assert!(error < 0.6, "{y} {u} {v} {matrix:?}: {got}, not {exact}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn turned_pictures_are_upright() {
        // Larger than the squares that are turned at a time, and not a multiple of them.
        let (width, height) = (37, 18);
        let mut picture = flat(0, 128, 128, Matrix::Bt709, true);
        (picture.width, picture.height) = (width as u32, height as u32);
        let grey = |x: usize, y: usize| (x * 6 + y) as u8;
        picture.planes = [
            Plane {
                data: (0..height)
                    .flat_map(|y| (0..width).map(move |x| grey(x, y)))
                    .collect(),
                stride: width,
            },
            Plane::default(),
            Plane::default(),
        ];
        let mut out = Vec::new();
        let mut corners = |turn| {
            picture.look.turn = turn;
            to_bgra(&picture, &mut out);
            let (width, height) = picture.shown_size();
            let (right, bottom) = (width as usize - 1, height as usize - 1);
            let at = |x, y| out[(y * (right + 1) + x) * 4];
            [at(0, 0), at(right, 0), at(right, bottom), at(0, bottom)]
        };
        let (a, b, c, d) = (grey(0, 0), grey(36, 0), grey(36, 17), grey(0, 17));
        assert_eq!(corners(Turn::None), [a, b, c, d]);
        assert_eq!(corners(Turn::Right), [d, a, b, c]);
        assert_eq!(corners(Turn::Half), [c, d, a, b]);
        assert_eq!(corners(Turn::Left), [b, c, d, a]);
    }

    #[test]
    fn identity_keeps_the_values() {
        let mut picture = flat(10, 20, 30, Matrix::Identity, true);
        picture.subsampling = Subsampling::Yuv444;
        for plane in &mut picture.planes {
            plane.data.resize(120, plane.data[0]);
            plane.stride = 40;
        }
        let mut out = Vec::new();
        to_bgra(&picture, &mut out);
        assert!(
            out.as_chunks::<4>()
                .0
                .iter()
                .all(|pixel| *pixel == [20, 10, 30, 255])
        );
    }

    #[test]
    fn colour_is_blended_between_samples() {
        let mut picture = flat(128, 128, 128, Matrix::Bt601, true);
        // One sample of strong blue, at the second colour column of the first colour row.
        picture.planes[1].data[1] = 228;
        let mut out = Vec::new();
        to_bgra(&picture, &mut out);
        let blue: Vec<_> = out
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| pixel[0])
            .collect();
        let row: Vec<_> = blue[..6].to_vec();
        assert_eq!(row[0], 128);
        assert!(row[1] > 200 && row[1] < 255);
        assert_eq!(row[2], 255);
        assert_eq!(row[3], row[1]);
        assert_eq!(row[4], 128);
        // The last row is a quarter of the way to the first colour row.
        assert_eq!(blue[2 * 33 + 2], 128 + 44);
    }

    #[test]
    fn grey_and_incomplete_pictures_are_opaque() {
        let mut picture = flat(255, 0, 0, Matrix::Bt709, true);
        picture.planes[1] = Plane::default();
        picture.planes[2] = Plane::default();
        let mut out = Vec::new();
        to_bgra(&picture, &mut out);
        assert!(out.iter().all(|&byte| byte == 255));
        picture.planes[0].data.truncate(50);
        to_bgra(&picture, &mut out);
        assert!(
            out.as_chunks::<4>()
                .0
                .iter()
                .all(|pixel| *pixel == [0, 0, 0, 255])
        );
    }
}
