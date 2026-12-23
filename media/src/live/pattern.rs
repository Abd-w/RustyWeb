//! What the camera and the microphone for tests give.

use std::sync::Arc;
use std::time::{Duration, Instant};

use super::devices::{RATE, pace, sound};
use super::{Feed, Piece, now};
use crate::Look;
use crate::video::{Matrix, Picture, Plane, Subsampling};

/// Green, with a bright square that goes round once every four seconds.
pub fn show(feed: &Feed, (width, height): (u32, u32), rate: f64) {
    let mut next = Instant::now();
    let mut count = 0u64;
    loop {
        let turn = count as f64 / rate / 4.0 * std::f64::consts::TAU;
        let picture = picture(width as usize, height as usize, turn);
        if !feed.send(Piece::Picture(Arc::new(picture))) {
            return;
        }
        pace(&mut next, Duration::from_secs_f64(1.0 / rate));
        count += 1;
    }
}

fn picture(width: usize, height: usize, turn: f64) -> Picture {
    let side = height / 4;
    let place = |length: usize, turn: f64| (((length - side) as f64) * (0.5 + 0.4 * turn)) as usize;
    let (left, top) = (place(width, turn.cos()), place(height, turn.sin()));
    let plane = |scale: usize, inside: u8, outside: u8| {
        let (across, down) = (width / scale, height / scale);
        let mut data = vec![outside; across * down];
        for row in data.chunks_mut(across).skip(top / scale).take(side / scale) {
            row[left / scale..][..side / scale].fill(inside);
        }
        Plane {
            data,
            stride: across,
        }
    };
    Picture {
        pts: now(),
        width: width as u32,
        height: height as u32,
        planes: [plane(1, 235, 100), plane(2, 128, 90), plane(2, 128, 80)],
        subsampling: Subsampling::Yuv420,
        matrix: Matrix::Bt601,
        full_range: false,
        look: Look::default(),
    }
}

/// A tone of 440 Hz.
pub fn beep(feed: &Feed) {
    const FRAMES: usize = RATE as usize / 100;
    let mut next = Instant::now();
    let mut count = 0usize;
    loop {
        let samples = (count..count + FRAMES).map(|frame| {
            let time = (frame % RATE as usize) as f32 / RATE as f32;
            (time * 440.0 * std::f32::consts::TAU).sin() * 0.25
        });
        if !feed.send(sound(samples.collect())) {
            return;
        }
        pace(&mut next, Duration::from_millis(10));
        count += FRAMES;
    }
}
