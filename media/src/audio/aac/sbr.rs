//! Spectral band replication: rebuilds the upper half of the spectrum from the lower half and a few numbers.
//!
//! The names of the steps are those of ISO/IEC 14496-3, 4.6.18.

use std::sync::LazyLock;

use super::Broken;
use super::bits::{Bits, Book};
use super::ps::Stereo;
use super::qmf::{Analysis, BANDS, CORE_BANDS, SLOTS, Slot, Synthesis};
use super::tables;
use crate::audio::transform::Complex;

/// The unit of all time borders is two slots.
const RATE: usize = 2;
const TIME_SLOTS: usize = SLOTS / RATE;
/// How many slots of the frame before the high band generator needs, and how far it looks back.
const LOW_HISTORY: usize = 8;
const LOOK_BACK: usize = 2;
/// Borders can be up to three units behind the frame.
const ALL_SLOTS: usize = SLOTS + 3 * RATE;
const MAX_ENVELOPES: usize = 5;
const MAX_HIGH: usize = 48;
const MAX_NOISE_BANDS: usize = 5;
const MAX_PATCHES: usize = 6;

struct Books {
    /// By whether the steps are 3 dB, and whether it is the difference to the time before.
    envelope: [[Book; 2]; 2],
    balance: [[Book; 2]; 2],
    noise_time: Book,
    noise_balance_time: Book,
}

static BOOKS: LazyLock<Books> = LazyLock::new(|| {
    let pair = |frequency, time| [Book::new(frequency), Book::new(time)];
    Books {
        envelope: [
            pair(tables::ENVELOPE_FINE_FREQ, tables::ENVELOPE_FINE_TIME),
            pair(tables::ENVELOPE_COARSE_FREQ, tables::ENVELOPE_COARSE_TIME),
        ],
        balance: [
            pair(tables::BALANCE_FINE_FREQ, tables::BALANCE_FINE_TIME),
            pair(tables::BALANCE_COARSE_FREQ, tables::BALANCE_COARSE_TIME),
        ],
        noise_time: Book::new(tables::NOISE_TIME),
        noise_balance_time: Book::new(tables::NOISE_BALANCE_TIME),
    }
});

#[derive(Clone, Debug, PartialEq)]
struct Header {
    amplitude_coarse: bool,
    /// Everything that the frequency tables follow from.
    spectrum: Spectrum,
    limiter_bands: u32,
    limiter_gains: usize,
    interpolate: bool,
    smooth: bool,
}

#[derive(Clone, Debug, PartialEq)]
struct Spectrum {
    start: usize,
    stop: usize,
    crossover: usize,
    scale: u32,
    alter: bool,
    noise_bands: u32,
}

impl Header {
    fn read(bits: &mut Bits) -> Self {
        let amplitude_coarse = bits.flag();
        let start = bits.read(4) as usize;
        let stop = bits.read(4) as usize;
        let crossover = bits.read(3) as usize;
        bits.skip(2);
        let more_spectrum = bits.flag();
        let more_limiter = bits.flag();
        let (scale, alter, noise_bands) = if more_spectrum {
            (bits.read(2), bits.flag(), bits.read(2))
        } else {
            (2, true, 2)
        };
        let (limiter_bands, limiter_gains, interpolate, smooth) = if more_limiter {
            (
                bits.read(2),
                bits.read(2) as usize,
                bits.flag(),
                !bits.flag(),
            )
        } else {
            (2, 2, true, false)
        };
        Self {
            amplitude_coarse,
            spectrum: Spectrum {
                start,
                stop,
                crossover,
                scale,
                alter,
                noise_bands,
            },
            limiter_bands,
            limiter_gains,
            interpolate,
            smooth,
        }
    }
}

/// Which QMF bands belong together.
#[derive(Clone, Default)]
struct Frequencies {
    /// The borders of the envelope bands in low and in high resolution.
    envelope: [Vec<usize>; 2],
    noise: Vec<usize>,
    limiter: Vec<usize>,
    /// Pieces of the lower half that are copied up: the first band and the number of bands.
    patches: Vec<(usize, usize)>,
}

fn round(value: f64) -> usize {
    (value + 0.5) as usize
}

/// The widths of `count` bands that go from `from` to `to` in equal steps of pitch, smallest first.
fn log_steps(from: usize, to: usize, count: usize) -> Vec<usize> {
    let ratio = to as f64 / from as f64;
    let border = |n: usize| round(from as f64 * ratio.powf(n as f64 / count as f64));
    let mut widths: Vec<usize> = (0..count).map(|n| border(n + 1) - border(n)).collect();
    widths.sort_unstable();
    widths
}

fn add_up(start: usize, widths: &[usize]) -> impl Iterator<Item = usize> + '_ {
    widths.iter().scan(start, |border, width| {
        *border += width;
        Some(*border)
    })
}

impl Frequencies {
    fn new(header: &Header, rate: u32) -> Result<Self, Broken> {
        let spectrum = &header.spectrum;
        let (first, last) = range(spectrum, rate)?;
        let master = master_table(spectrum, first, last)?;

        if spectrum.crossover >= master.len() - 1 {
            return Err(Broken("SBR has no bands"));
        }
        let high = master[spectrum.crossover..].to_vec();
        let count = high.len() - 1;
        let start = high[0];
        let end = high[count];
        if start > CORE_BANDS || end > BANDS || count > MAX_HIGH {
            return Err(Broken("the bands of SBR are out of range"));
        }
        let mut low = vec![start];
        low.extend(high.iter().skip(2 - count % 2).step_by(2));

        let octaves = (end as f64 / start as f64).log2();
        let noise_count = round(f64::from(spectrum.noise_bands) * octaves).max(1);
        if noise_count > MAX_NOISE_BANDS {
            return Err(Broken("SBR has too many noise bands"));
        }
        let mut noise = vec![start];
        let mut index = 0;
        for band in 0..noise_count {
            index += (low.len() - 1 - index) / (noise_count - band);
            noise.push(low[index]);
        }

        let patches = patches(&master, first, start, end, rate)?;
        let limiter = limiter_table(header.limiter_bands, &low, &patches);
        Ok(Self {
            envelope: [low, high],
            noise,
            limiter,
            patches,
        })
    }

    fn start(&self) -> usize {
        self.envelope[0][0]
    }

    fn count(&self) -> usize {
        self.envelope[0].last().unwrap_or(&0) - self.start()
    }
}

/// The first band that SBR may use, and the one behind the last.
fn range(spectrum: &Spectrum, rate: u32) -> Result<(usize, usize), Broken> {
    const OFFSETS: [[i32; 16]; 6] = [
        [-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7],
        [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13],
        [-5, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16],
        [-6, -4, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16],
        [-4, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16, 20],
        [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16, 20, 24],
    ];
    let offsets = match rate {
        0..=16000 => 0,
        16001..=22050 => 1,
        22051..=24000 => 2,
        24001..=32000 => 3,
        32001..=64000 => 4,
        _ => 5,
    };
    let (lowest_start, lowest_stop) = match rate {
        0..32000 => (3000, 6000),
        32000..64000 => (4000, 8000),
        _ => (5000, 10000),
    };
    let band = |frequency: u32| round(f64::from(frequency * 128) / f64::from(rate));
    let first = band(lowest_start) as i32 + OFFSETS[offsets][spectrum.start];
    let first = usize::try_from(first).unwrap_or(0).max(1);
    let last = match spectrum.stop {
        14 => 2 * first,
        15 => 3 * first,
        stop => {
            let lowest = band(lowest_stop);
            lowest + log_steps(lowest, 64, 13)[..stop].iter().sum::<usize>()
        }
    }
    .min(BANDS);
    let most = match rate {
        0..=32000 => 48,
        32001..=44100 => 35,
        _ => 32,
    };
    if last <= first || last - first > most {
        return Err(Broken("the range of SBR is not allowed"));
    }
    Ok((first, last))
}

/// The finest bands, from which all others are made.
fn master_table(spectrum: &Spectrum, first: usize, last: usize) -> Result<Vec<usize>, Broken> {
    let mut table = vec![first];
    if spectrum.scale == 0 {
        let width = if spectrum.alter { 2 } else { 1 };
        let count = if spectrum.alter {
            2 * round((last - first) as f64 / 4.0)
        } else {
            (last - first) / 2 * 2
        };
        if count == 0 {
            return Err(Broken("SBR has no bands"));
        }
        let mut widths = vec![width; count];
        let sum = count * width;
        if sum > last - first {
            for width in &mut widths[..sum - (last - first)] {
                *width -= 1;
            }
        } else {
            for width in widths.iter_mut().rev().take(last - first - sum) {
                *width += 1;
            }
        }
        table.extend(add_up(first, &widths));
        return Ok(table);
    }

    let per_octave = [12.0, 10.0, 8.0][spectrum.scale as usize - 1];
    let warp = if spectrum.alter { 1.3 } else { 1.0 };
    let count = |from: usize, to: usize, warp: f64| {
        2 * round(per_octave * (to as f64 / from as f64).log2() / (2.0 * warp))
    };
    let two_parts = last as f64 / first as f64 > 2.2449;
    let middle = if two_parts { 2 * first } else { last };
    let lower_count = count(first, middle, 1.0);
    if lower_count == 0 {
        return Err(Broken("SBR has no bands"));
    }
    let lower = log_steps(first, middle, lower_count);
    if lower[0] == 0 {
        return Err(Broken("a band of SBR is empty"));
    }
    table.extend(add_up(first, &lower));
    if two_parts {
        let upper_count = count(middle, last, warp);
        if upper_count == 0 {
            return Err(Broken("SBR has no bands"));
        }
        let mut upper = log_steps(middle, last, upper_count);
        // Bands must not get narrower on the way up.
        let widest_below = lower[lower_count - 1];
        if upper[0] < widest_below {
            let room = (upper[upper_count - 1] - upper[0]) / 2;
            let change = (widest_below - upper[0]).min(room);
            upper[0] += change;
            upper[upper_count - 1] -= change;
            upper.sort_unstable();
        }
        if upper[0] == 0 {
            return Err(Broken("a band of SBR is empty"));
        }
        table.extend(add_up(middle, &upper));
    }
    Ok(table)
}

fn patches(
    master: &[usize],
    first: usize,
    start: usize,
    end: usize,
    rate: u32,
) -> Result<Vec<(usize, usize)>, Broken> {
    let goal = round(2.048e6 / f64::from(rate));
    let last = master.len() - 1;
    let mut index = if goal < end {
        master
            .iter()
            .position(|&border| border >= goal)
            .unwrap_or(last)
    } else {
        last
    };
    let mut patches = Vec::new();
    let mut source_end = first;
    let mut target = start;
    let mut rounds = 0;
    loop {
        let mut place = index;
        let (border, odd) = loop {
            let border = master[place];
            // The parity keeps copied bands in phase.
            let odd = (border + first) % 2;
            if border + 1 + odd <= first + source_end {
                break (border, odd);
            }
            place = place
                .checked_sub(1)
                .ok_or(Broken("SBR finds no bands to copy"))?;
        };
        let count = border.saturating_sub(target);
        if count > 0 {
            let source = first
                .checked_sub(odd + count)
                .ok_or(Broken("SBR finds no bands to copy"))?;
            patches.push((source, count));
            target = border;
            source_end = border;
        } else {
            source_end = start;
        }
        if border == end {
            break;
        }
        if master[index].saturating_sub(border) < 3 {
            index = last;
        }
        rounds += 1;
        if rounds > 2 * MAX_PATCHES {
            return Err(Broken("SBR copies too many pieces"));
        }
    }
    if patches.len() > 1 && patches.last().is_some_and(|patch| patch.1 < 3) {
        patches.pop();
    }
    if patches.is_empty() || patches.len() > MAX_PATCHES {
        return Err(Broken("SBR copies too many pieces"));
    }
    Ok(patches)
}

/// Groups of bands within which the gain is limited.
fn limiter_table(setting: u32, low: &[usize], patches: &[(usize, usize)]) -> Vec<usize> {
    let start = low[0];
    let end = low[low.len() - 1];
    if setting == 0 {
        return vec![start, end];
    }
    let per_octave = [1.2, 2.0, 3.0][setting as usize - 1];
    let mut borders = vec![start];
    borders.extend(add_up(
        start,
        &patches.iter().map(|patch| patch.1).collect::<Vec<_>>(),
    ));
    // The patches may leave the last bands out. The table has to reach them all the same.
    *borders.last_mut().expect("there is a patch") = end;
    let mut table = low.to_vec();
    table.extend(&borders[1..borders.len() - 1]);
    table.sort_unstable();
    let mut index = 1;
    while index < table.len() {
        let octaves = (table[index] as f64 / table[index - 1] as f64).log2();
        if octaves * per_octave >= 0.49 {
            index += 1;
        } else if table[index] == table[index - 1] || !borders.contains(&table[index]) {
            table.remove(index);
        } else if !borders.contains(&table[index - 1]) {
            table.remove(index - 1);
        } else {
            index += 1;
        }
    }
    table
}

/// How the frame is divided in time.
#[derive(Clone, Default)]
struct Grid {
    /// The borders of the envelopes, in units of two slots.
    borders: Vec<usize>,
    /// Whether an envelope has the high resolution.
    fine: Vec<bool>,
    noise_borders: Vec<usize>,
    /// The envelope that begins with an attack.
    attack: Option<usize>,
    /// Whether the header's step size does not count.
    always_fine_steps: bool,
}

impl Grid {
    fn read(bits: &mut Bits) -> Result<Self, Broken> {
        let class = bits.read(2);
        let mut grid = Self::default();
        if class == 0 {
            let count = 1 << bits.read(2);
            if count > MAX_ENVELOPES {
                return Err(Broken("SBR has too many envelopes"));
            }
            grid.always_fine_steps = count == 1;
            grid.fine = vec![bits.flag(); count];
            grid.borders = (0..=count)
                .map(|n| round((n * TIME_SLOTS) as f64 / count as f64))
                .collect();
            grid.set_noise(count / 2);
            return Ok(grid);
        }

        let from_start = class >= 2;
        let from_end = class != 2;
        let start = if from_start { bits.read(2) as usize } else { 0 };
        let end = TIME_SLOTS + if from_end { bits.read(2) as usize } else { 0 };
        let start_count = if from_start { bits.read(2) } else { 0 };
        let end_count = if from_end { bits.read(2) } else { 0 };
        let mut width = |_| 2 * bits.read(2) as usize + 2;
        let after_start: Vec<usize> = (0..start_count).map(&mut width).collect();
        let before_end: Vec<usize> = (0..end_count).map(&mut width).collect();
        let count = after_start.len() + before_end.len() + 1;
        if count > MAX_ENVELOPES {
            return Err(Broken("SBR has too many envelopes"));
        }
        grid.borders.push(start);
        grid.borders.extend(add_up(start, &after_start));
        let mut border = end;
        let mut backwards = vec![end];
        for width in before_end {
            border = border
                .checked_sub(width)
                .ok_or(Broken("the borders of SBR are not in order"))?;
            backwards.push(border);
        }
        grid.borders.extend(backwards.iter().rev());
        if !grid.borders.is_sorted_by(|a, b| a < b) {
            return Err(Broken("the borders of SBR are not in order"));
        }

        // Enough bits for `count + 1` values.
        let pointer = bits.read(usize::BITS - count.leading_zeros()) as usize;
        if pointer > count + 1 {
            return Err(Broken("SBR points to an envelope that is not there"));
        }
        grid.fine = (0..count).map(|_| bits.flag()).collect();
        if from_end {
            // Counted from the end.
            if class == 1 {
                grid.fine.reverse();
            }
            grid.attack = (pointer > 0).then(|| count + 1 - pointer);
            grid.set_noise(if pointer > 1 {
                count + 1 - pointer
            } else {
                count - 1
            });
        } else {
            grid.attack = (pointer > 1).then(|| pointer - 1);
            grid.set_noise(match pointer {
                0 => 1,
                1 => count - 1,
                _ => pointer - 1,
            });
        }
        Ok(grid)
    }

    fn count(&self) -> usize {
        self.fine.len()
    }

    fn set_noise(&mut self, middle: usize) {
        let count = self.count();
        self.noise_borders = vec![self.borders[0], self.borders[count]];
        if count > 1 {
            self.noise_borders.insert(1, self.borders[middle]);
        }
    }

    fn noise_count(&self) -> usize {
        self.noise_borders.len() - 1
    }
}

/// What the stream says about one channel, and what has to be remembered of it.
#[derive(Clone, Default)]
struct Parameters {
    grid: Grid,
    envelope_by_time: [bool; MAX_ENVELOPES],
    noise_by_time: [bool; 2],
    /// How much to flatten the copied bands, now and in the frame before.
    whitening: [[u8; MAX_NOISE_BANDS]; 2],
    /// Quantised levels, by envelope.
    envelope: Vec<[i32; MAX_HIGH]>,
    noise: Vec<[i32; MAX_NOISE_BANDS]>,
    /// The levels as energies.
    envelope_energy: Vec<[f32; MAX_HIGH]>,
    noise_energy: Vec<[f32; MAX_NOISE_BANDS]>,
    /// One bit for each band of the high resolution that has a sine.
    sines: u64,
    /// Of the frame before: the end of the last envelope, its resolution, and whether an attack was due right there.
    last_end: usize,
    last_fine: bool,
    attack_at_start: bool,
}

impl Parameters {
    fn start_frame(&mut self, grid: Grid) {
        let before = &self.grid;
        if before.count() > 0 {
            self.last_end = before.borders[before.count()];
            self.last_fine = before.fine[before.count() - 1];
            self.attack_at_start = before.attack == Some(before.count());
        }
        self.grid = grid;
    }

    fn read_directions(&mut self, bits: &mut Bits) {
        for by_time in &mut self.envelope_by_time[..self.grid.count()] {
            *by_time = bits.flag();
        }
        for by_time in &mut self.noise_by_time[..self.grid.noise_count()] {
            *by_time = bits.flag();
        }
    }

    fn read_whitening(&mut self, bits: &mut Bits, bands: usize) {
        self.whitening[1] = self.whitening[0];
        for mode in &mut self.whitening[0][..bands] {
            *mode = bits.read(2) as u8;
        }
    }

    fn read_envelope(
        &mut self,
        bits: &mut Bits,
        coarse: bool,
        balance: bool,
        frequencies: &Frequencies,
    ) -> Result<(), Broken> {
        let coarse = coarse && !self.grid.always_fine_steps;
        let books = if balance {
            &BOOKS.balance
        } else {
            &BOOKS.envelope
        };
        let books = &books[usize::from(coarse)];
        let first_bits = 7 - u32::from(coarse) - u32::from(balance);
        let step = if balance { 2 } else { 1 };
        let mut before = self.envelope.last().copied().unwrap_or([0; MAX_HIGH]);
        let mut before_fine = self.last_fine;
        self.envelope.clear();
        for (index, &fine) in self.grid.fine.iter().enumerate() {
            let table = &frequencies.envelope[usize::from(fine)];
            let count = table.len() - 1;
            let mut levels = [0; MAX_HIGH];
            if self.envelope_by_time[index] {
                let other = &frequencies.envelope[usize::from(before_fine)];
                for (band, level) in levels[..count].iter_mut().enumerate() {
                    // The band of the envelope before that has the lower border in it.
                    let same = other
                        .partition_point(|&border| border <= table[band])
                        .clamp(1, other.len() - 1);
                    *level = before[same - 1] + step * books[1].read(bits);
                }
            } else {
                let mut level = step * bits.read(first_bits) as i32;
                levels[0] = level;
                for target in &mut levels[1..count] {
                    level += step * books[0].read(bits);
                    *target = level;
                }
            }
            if levels[..count]
                .iter()
                .any(|level| !(0..=127).contains(level))
            {
                return Err(Broken("a level of SBR is out of range"));
            }
            self.envelope.push(levels);
            before = levels;
            before_fine = fine;
        }
        bits.check()
    }

    fn read_noise(&mut self, bits: &mut Bits, balance: bool, bands: usize) -> Result<(), Broken> {
        let (time, frequency) = if balance {
            (&BOOKS.noise_balance_time, &BOOKS.balance[1][0])
        } else {
            (&BOOKS.noise_time, &BOOKS.envelope[1][0])
        };
        let step = if balance { 2 } else { 1 };
        let mut before = self.noise.last().copied().unwrap_or([0; MAX_NOISE_BANDS]);
        self.noise.clear();
        for index in 0..self.grid.noise_count() {
            if self.noise_by_time[index] {
                for level in &mut before[..bands] {
                    *level += step * time.read(bits);
                }
            } else {
                let mut level = step * bits.read(5) as i32;
                before[0] = level;
                for target in &mut before[1..bands] {
                    level += step * frequency.read(bits);
                    *target = level;
                }
            }
            if before[..bands]
                .iter()
                .any(|level| !(0..=30).contains(level))
            {
                return Err(Broken("a noise level of SBR is out of range"));
            }
            self.noise.push(before);
        }
        bits.check()
    }

    fn read_sines(&mut self, bits: &mut Bits, bands: usize) {
        self.sines = 0;
        if bits.flag() {
            for band in 0..bands {
                self.sines |= u64::from(bits.flag()) << band;
            }
        }
    }

    fn steps_per_doubling(&self, coarse: bool) -> f32 {
        if coarse && !self.grid.always_fine_steps {
            1.0
        } else {
            2.0
        }
    }
}

/// Turns the levels into energies.
fn dequantise(channels: &mut [Parameters], coupled: bool, coarse: bool) {
    let energy = |level: i32, steps: f32| 64.0 * (level as f32 / steps).exp2();
    let noise = |level: i32| (6.0 - level as f32).exp2();
    if !coupled {
        for channel in channels {
            let steps = channel.steps_per_doubling(coarse);
            let convert = |levels: &[i32; MAX_HIGH]| levels.map(|level| energy(level, steps));
            channel.envelope_energy = channel.envelope.iter().map(convert).collect();
            channel.noise_energy = channel.noise.iter().map(|row| row.map(noise)).collect();
        }
        return;
    }
    let [left, right] = channels else { return };
    let steps = left.steps_per_doubling(coarse);
    let centre = 12.0 * steps;
    // The first channel has the sum, and the second one says how much of it is on the left.
    let share = |balance: f32| 1.0 / (1.0 + (-balance).exp2());
    left.envelope_energy.clear();
    right.envelope_energy.clear();
    for (sums, balances) in left.envelope.iter().zip(&right.envelope) {
        let both = |sign: f32| {
            std::array::from_fn(|band| {
                let balance = (balances[band] as f32 - centre) / steps;
                2.0 * energy(sums[band], steps) * share(sign * balance)
            })
        };
        left.envelope_energy.push(both(1.0));
        right.envelope_energy.push(both(-1.0));
    }
    left.noise_energy.clear();
    right.noise_energy.clear();
    for (sums, balances) in left.noise.iter().zip(&right.noise) {
        let both = |sign: f32| {
            std::array::from_fn(|band| {
                let balance = balances[band] as f32 - 12.0;
                2.0 * noise(sums[band]) * share(sign * balance)
            })
        };
        left.noise_energy.push(both(1.0));
        right.noise_energy.push(both(-1.0));
    }
}

/// Gains of one slot: for the copied signal and for the noise.
type Gains = [[f32; MAX_HIGH]; 2];

const SMOOTHING: [f32; 5] = [
    0.333_333_33,
    0.301_502_83,
    0.218_169_5,
    0.115_163_83,
    0.031_830_5,
];

/// The signal processing of one channel.
struct Channel {
    analysis: Analysis,
    synthesis: Synthesis,
    /// The lower half: some slots of the frame before, and then this frame.
    low: Vec<[Complex; CORE_BANDS]>,
    /// The upper half of this frame and of the one before.
    high: Vec<Slot>,
    high_before: Vec<Slot>,
    /// How strongly to flatten, by noise band.
    chirp: [f32; MAX_NOISE_BANDS],
    /// The gains of the last slots, newest first.
    gains_before: [Gains; 4],
    sines_before: [bool; MAX_HIGH],
    noise_index: usize,
    sine_index: usize,
    /// The first band of the upper half and the number of its bands, in the frame before.
    span_before: (usize, usize),
}

impl Channel {
    fn new(bands: usize) -> Self {
        Self {
            analysis: Analysis::new(),
            synthesis: Synthesis::new(bands),
            low: vec![[[0.0; 2]; CORE_BANDS]; LOW_HISTORY + SLOTS],
            high: vec![[[0.0; 2]; BANDS]; ALL_SLOTS],
            high_before: vec![[[0.0; 2]; BANDS]; ALL_SLOTS],
            chirp: [0.0; MAX_NOISE_BANDS],
            gains_before: [[[0.0; MAX_HIGH]; 2]; 4],
            sines_before: [false; MAX_HIGH],
            noise_index: 0,
            sine_index: 0,
            span_before: (CORE_BANDS, 0),
        }
    }

    fn analyse(&mut self, samples: &[f32]) {
        self.low.copy_within(SLOTS.., 0);
        self.analysis.run(samples, &mut self.low[LOW_HISTORY..]);
        for slot in &mut self.low[..LOW_HISTORY] {
            slot[self.span_before.0..].fill([0.0; 2]);
        }
        std::mem::swap(&mut self.high, &mut self.high_before);
        for slot in &mut self.high {
            slot.fill([0.0; 2]);
        }
    }

    /// Copies bands from the lower to the upper half, flattened by linear prediction.
    fn generate(&mut self, parameters: &Parameters, frequencies: &Frequencies) {
        let bands = frequencies.noise.len() - 1;
        for (band, chirp) in self.chirp[..bands].iter_mut().enumerate() {
            let target = match parameters.whitening.map(|modes| modes[band]) {
                [0, 1] | [1, 0] => 0.6,
                [0, _] => 0.0,
                [1, _] => 0.75,
                [2, _] => 0.9,
                _ => 0.98,
            };
            let weight = if target < *chirp { 0.75 } else { 0.90625 };
            *chirp = (weight * target + (1.0 - weight) * *chirp).min(0.996_093_75);
            if *chirp < 0.015_625 {
                *chirp = 0.0;
            }
        }

        let grid = &parameters.grid;
        let slots = RATE * grid.borders[0]..RATE * grid.borders[grid.count()];
        let mut target = frequencies.start();
        for &(source, count) in &frequencies.patches {
            for band in source..source + count {
                let [near, far] = self.predict(band);
                let noise_band = frequencies
                    .noise
                    .partition_point(|&border| border <= target)
                    .clamp(1, bands);
                let chirp = self.chirp[noise_band - 1];
                let near = near.map(|value| value * chirp);
                let far = far.map(|value| value * chirp * chirp);
                for index in slots.clone() {
                    let now = self.low[index + LOOK_BACK][band];
                    let one = self.low[index + LOOK_BACK - 1][band];
                    let two = self.low[index + LOOK_BACK - 2][band];
                    self.high[index][target] = [
                        now[0] + near[0] * one[0] - near[1] * one[1] + far[0] * two[0]
                            - far[1] * two[1],
                        now[1]
                            + near[0] * one[1]
                            + near[1] * one[0]
                            + far[0] * two[1]
                            + far[1] * two[0],
                    ];
                }
                target += 1;
            }
        }
    }

    /// Finds the two coefficients that predict a band from its own past.
    fn predict(&self, band: usize) -> [Complex; 2] {
        // In steady tones nearly everything cancels out below, which takes more digits.
        // The sum of `x[n - i] * conj(x[n - j])`.
        let correlate = |i: usize, j: usize| {
            let mut sum = [0.0f64; 2];
            for n in LOOK_BACK..self.low.len() {
                let a = self.low[n - i][band].map(f64::from);
                let b = self.low[n - j][band].map(f64::from);
                sum[0] += a[0] * b[0] + a[1] * b[1];
                sum[1] += a[1] * b[0] - a[0] * b[1];
            }
            sum
        };
        let [r01, r02, r12] = [correlate(0, 1), correlate(0, 2), correlate(1, 2)];
        let [r11, r22] = [correlate(1, 1)[0], correlate(2, 2)[0]];
        let determinant = r22 * r11 - (r12[0] * r12[0] + r12[1] * r12[1]) / (1.0 + 1e-6);
        let mut far = [0.0; 2];
        if determinant != 0.0 {
            far = [
                (r01[0] * r12[0] - r01[1] * r12[1] - r02[0] * r11) / determinant,
                (r01[0] * r12[1] + r01[1] * r12[0] - r02[1] * r11) / determinant,
            ];
        }
        let mut near = [0.0; 2];
        if r11 != 0.0 {
            near = [
                -(r01[0] + far[0] * r12[0] + far[1] * r12[1]) / r11,
                -(r01[1] + far[1] * r12[0] - far[0] * r12[1]) / r11,
            ];
        }
        let square = |value: [f64; 2]| value[0] * value[0] + value[1] * value[1];
        // Also false when a value is not a number.
        if square(near) < 16.0 && square(far) < 16.0 {
            [near, far].map(|value| value.map(|value| value as f32))
        } else {
            [[0.0; 2]; 2]
        }
    }

    /// Gives the copied bands the levels that the stream asks for, and adds noise and sines.
    fn adjust(
        &mut self,
        parameters: &Parameters,
        header: &Header,
        frequencies: &Frequencies,
        fresh: bool,
    ) {
        let grid = &parameters.grid;
        let first = frequencies.start();
        let count = frequencies.count();
        let mut noise_part = 0;
        let sines_at_start = self.sines_before;
        for envelope in 0..grid.count() {
            if noise_part + 1 < grid.noise_count()
                && grid.borders[envelope] >= grid.noise_borders[noise_part + 1]
            {
                noise_part += 1;
            }
            let attack =
                grid.attack == Some(envelope) || envelope == 0 && parameters.attack_at_start;

            // A sine stands in the middle of its band.
            let mut sines = [false; MAX_HIGH];
            for (band, borders) in frequencies.envelope[1].windows(2).enumerate() {
                let middle = (borders[0] + borders[1]) / 2 - first;
                let begun = grid.attack.is_none_or(|attack| envelope >= attack);
                sines[middle] =
                    parameters.sines >> band & 1 == 1 && (begun || sines_at_start[middle]);
            }
            self.sines_before = sines;

            let slots = RATE * grid.borders[envelope]..RATE * grid.borders[envelope + 1];
            let (gains, sine_levels) = self.find_gains(&Situation {
                header,
                frequencies,
                levels: &parameters.envelope_energy[envelope],
                fine: grid.fine[envelope],
                noise: &parameters.noise_energy[noise_part],
                sines: &sines,
                attack,
                slots: slots.clone(),
            });
            if fresh && envelope == 0 {
                // After new frequency tables the smoothing has no past, so it takes the first gains for it.
                self.gains_before = [gains; 4];
                self.noise_index = 0;
            }
            for index in slots {
                let mut now = gains;
                if header.smooth && !attack {
                    for (kind, row) in now.iter_mut().enumerate() {
                        for (band, value) in row[..count].iter_mut().enumerate() {
                            *value *= SMOOTHING[0];
                            for (before, factor) in self.gains_before.iter().zip(&SMOOTHING[1..]) {
                                *value += before[kind][band] * factor;
                            }
                        }
                    }
                }
                self.gains_before.rotate_right(1);
                self.gains_before[0] = gains;

                // The sines turn by a quarter in every slot, in the other direction in every second band.
                let turn = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]][self.sine_index];
                let slot = &mut self.high[index][first..first + count];
                for (band, value) in slot.iter_mut().enumerate() {
                    self.noise_index = (self.noise_index + 1) % tables::NOISE.len();
                    let gain = now[0][band];
                    *value = [value[0] * gain, value[1] * gain];
                    if sine_levels[band] != 0.0 {
                        let sign = if (band + first).is_multiple_of(2) {
                            1.0
                        } else {
                            -1.0
                        };
                        value[0] += sine_levels[band] * turn[0];
                        value[1] += sine_levels[band] * turn[1] * sign;
                    } else if !attack {
                        let noise = tables::NOISE[self.noise_index];
                        value[0] += now[1][band] * noise[0];
                        value[1] += now[1][band] * noise[1];
                    }
                }
                self.sine_index = (self.sine_index + 1) % 4;
            }
        }
    }

    /// Returns the gains and the levels of the sines for one envelope.
    fn find_gains(&self, now: &Situation) -> (Gains, [f32; MAX_HIGH]) {
        let first = now.frequencies.start();
        let count = now.frequencies.count();
        let mut gains = [[0.0f32; MAX_HIGH]; 2];
        let mut sine_levels = [0.0f32; MAX_HIGH];
        let mut wanted = [0.0f32; MAX_HIGH];
        let mut present = [0.0f32; MAX_HIGH];

        let slots = &self.high[now.slots.clone()];
        for (band, energy) in present[..count].iter_mut().enumerate() {
            let sum: f32 = slots
                .iter()
                .map(|slot| slot[first + band])
                .map(|value| value[0] * value[0] + value[1] * value[1])
                .sum();
            *energy = sum / slots.len() as f32;
        }
        let bands = &now.frequencies.envelope[usize::from(now.fine)];
        for (index, borders) in bands.windows(2).enumerate() {
            let range = borders[0] - first..borders[1] - first;
            if !now.header.interpolate {
                let mean = present[range.clone()].iter().sum::<f32>() / range.len() as f32;
                present[range.clone()].fill(mean);
            }
            let has_sine = now.sines[range.clone()].contains(&true);
            for band in range {
                let noise_band = now
                    .frequencies
                    .noise
                    .partition_point(|&border| border <= first + band)
                    .clamp(1, now.frequencies.noise.len() - 1);
                let noise = now.noise[noise_band - 1];
                let level = now.levels[index];
                let signal_share = 1.0 / (1.0 + noise);
                wanted[band] = level;
                gains[1][band] = (level * noise * signal_share).sqrt();
                if now.sines[band] {
                    sine_levels[band] = (level * signal_share).sqrt();
                }
                let share = if has_sine {
                    noise * signal_share
                } else if now.attack {
                    1.0
                } else {
                    signal_share
                };
                gains[0][band] = (level / (1.0 + present[band]) * share).sqrt();
            }
        }

        const TINY: f32 = 1e-12;
        for borders in now.frequencies.limiter.windows(2) {
            let range = borders[0] - first..borders[1] - first;
            let wanted: f32 = TINY + wanted[range.clone()].iter().sum::<f32>();
            let available: f32 = TINY + present[range.clone()].iter().sum::<f32>();
            let limit = [0.707_95, 1.0, 1.412_54, 1e10][now.header.limiter_gains];
            let limit = ((wanted / available).sqrt() * limit).min(1e5);
            let mut result = TINY;
            for band in range.clone() {
                if gains[0][band] > limit {
                    gains[1][band] *= limit / gains[0][band];
                    gains[0][band] = limit;
                }
                result += present[band] * gains[0][band] * gains[0][band];
                if sine_levels[band] != 0.0 {
                    result += sine_levels[band] * sine_levels[band];
                } else if !now.attack {
                    result += gains[1][band] * gains[1][band];
                }
            }
            // What the limiter took away is given back to the whole group, up to 2 dB.
            let boost = (wanted / result).sqrt().min(1.584_893_2);
            for band in range {
                gains[0][band] *= boost;
                gains[1][band] *= boost;
                sine_levels[band] *= boost;
            }
        }
        (gains, sine_levels)
    }

    /// Puts both halves next to each other. Parametric stereo needs the lower one for some slots more.
    fn join(&self, span: (usize, usize), last_end: usize) -> Vec<Slot> {
        let switch = (RATE * last_end).saturating_sub(SLOTS);
        (0..ALL_SLOTS)
            .map(|index| {
                let ((first, count), high) = if index < switch {
                    (self.span_before, &self.high_before[SLOTS + index])
                } else {
                    (span, &self.high[index])
                };
                let mut slot = [[0.0; 2]; BANDS];
                slot[..first].copy_from_slice(&self.low[index + LOOK_BACK][..first]);
                if index < SLOTS {
                    slot[first..first + count].copy_from_slice(&high[first..first + count]);
                }
                slot
            })
            .collect()
    }
}

struct Situation<'a> {
    header: &'a Header,
    frequencies: &'a Frequencies,
    levels: &'a [f32; MAX_HIGH],
    fine: bool,
    noise: &'a [f32; MAX_NOISE_BANDS],
    sines: &'a [bool; MAX_HIGH],
    attack: bool,
    slots: std::ops::Range<usize>,
}

/// SBR of one element, which has one or two channels.
pub struct Replicator {
    /// The rate behind SBR.
    rate: u32,
    bands: usize,
    header: Option<Header>,
    frequencies: Frequencies,
    coupled: bool,
    parameters: Vec<Parameters>,
    channels: Vec<Channel>,
    /// The first frame after new frequency tables.
    fresh: bool,
    /// Whether the frame came with data that can be used.
    ready: bool,
    stereo: Option<Box<Stereo>>,
    second_synthesis: Option<Synthesis>,
}

impl Replicator {
    /// `core_rate` is the rate of the core. With `half` the output keeps it instead of doubling it.
    pub fn new(channels: usize, core_rate: u32, half: bool) -> Self {
        let bands = if half { CORE_BANDS } else { BANDS };
        Self {
            rate: 2 * core_rate,
            bands,
            header: None,
            frequencies: Frequencies::default(),
            coupled: false,
            parameters: vec![Parameters::default(); channels],
            channels: (0..channels).map(|_| Channel::new(bands)).collect(),
            fresh: false,
            ready: false,
            stereo: None,
            second_synthesis: None,
        }
    }

    /// Reads the data of a frame. When it is broken, the frame has only the lower half.
    pub fn read(&mut self, bits: &mut Bits, with_checksum: bool) {
        self.ready = false;
        match self.try_read(bits, with_checksum) {
            Ok(ready) => self.ready = ready,
            Err(error) => {
                log::debug!("SBR: {}", error.0);
                self.header = None;
            }
        }
    }

    fn try_read(&mut self, bits: &mut Bits, with_checksum: bool) -> Result<bool, Broken> {
        if with_checksum {
            bits.skip(10);
        }
        if bits.flag() {
            let header = Header::read(bits);
            bits.check()?;
            let same_spectrum = self
                .header
                .as_ref()
                .is_some_and(|before| before.spectrum == header.spectrum);
            let same_limiter = self
                .header
                .as_ref()
                .is_some_and(|before| before.limiter_bands == header.limiter_bands);
            if !same_spectrum || !same_limiter {
                self.frequencies = Frequencies::new(&header, self.rate)?;
            }
            self.fresh |= !same_spectrum;
            self.header = Some(header);
        }
        let Some(header) = &self.header else {
            return Ok(false);
        };

        let coarse = header.amplitude_coarse;
        let frequencies = &self.frequencies;
        let noise_bands = frequencies.noise.len() - 1;
        let sine_bands = frequencies.envelope[1].len() - 1;
        self.coupled = false;
        if let [only] = &mut self.parameters[..] {
            if bits.flag() {
                bits.skip(4);
            }
            only.start_frame(Grid::read(bits)?);
            only.read_directions(bits);
            only.read_whitening(bits, noise_bands);
            only.read_envelope(bits, coarse, false, frequencies)?;
            only.read_noise(bits, false, noise_bands)?;
            only.read_sines(bits, sine_bands);
        } else if let [left, right] = &mut self.parameters[..] {
            if bits.flag() {
                bits.skip(8);
            }
            self.coupled = bits.flag();
            let grid = Grid::read(bits)?;
            left.start_frame(grid.clone());
            if self.coupled {
                right.start_frame(grid);
            } else {
                right.start_frame(Grid::read(bits)?);
            }
            left.read_directions(bits);
            right.read_directions(bits);
            left.read_whitening(bits, noise_bands);
            if self.coupled {
                right.whitening = [left.whitening[0], right.whitening[0]];
                left.read_envelope(bits, coarse, false, frequencies)?;
                left.read_noise(bits, false, noise_bands)?;
                right.read_envelope(bits, coarse, true, frequencies)?;
                right.read_noise(bits, true, noise_bands)?;
            } else {
                right.read_whitening(bits, noise_bands);
                left.read_envelope(bits, coarse, false, frequencies)?;
                right.read_envelope(bits, coarse, false, frequencies)?;
                left.read_noise(bits, false, noise_bands)?;
                right.read_noise(bits, false, noise_bands)?;
            }
            left.read_sines(bits, sine_bands);
            right.read_sines(bits, sine_bands);
        }
        bits.check()?;

        if bits.flag() {
            let mut size = bits.read(4) as usize;
            if size == 15 {
                size += bits.read(8) as usize;
            }
            let mut extension = bits.split(8 * size)?;
            // Parametric stereo is the only extension that is defined.
            if self.parameters.len() == 1 && extension.left() > 7 && extension.read(2) == 2 {
                self.stereo
                    .get_or_insert_with(Default::default)
                    .read(&mut extension);
            }
        }
        dequantise(&mut self.parameters, self.coupled, coarse);
        Ok(true)
    }

    /// Makes the output of a frame. `core` has one frame of 1024 samples for each channel. With parametric stereo one
    /// channel becomes two.
    pub fn process(&mut self, core: &[&[f32]]) -> Vec<Vec<f32>> {
        let mut outputs = Vec::with_capacity(2);
        let ready = std::mem::take(&mut self.ready);
        for (channel, (parameters, samples)) in self
            .channels
            .iter_mut()
            .zip(self.parameters.iter_mut().zip(core))
        {
            channel.analyse(samples);
            let mut span = (CORE_BANDS, 0);
            if let (true, Some(header)) = (ready, &self.header) {
                span = (self.frequencies.start(), self.frequencies.count());
                channel.generate(parameters, &self.frequencies);
                channel.adjust(parameters, header, &self.frequencies, self.fresh);
            } else {
                // The next frame starts over: nothing of it hangs over from this one.
                parameters.last_end = TIME_SLOTS;
                parameters.grid = Grid::default();
            }
            let mut slots = channel.join(span, parameters.last_end);
            channel.span_before = span;

            let mut right = None;
            if let Some(stereo) = &mut self.stereo {
                let mut slots_right = vec![[[0.0; 2]; BANDS]; SLOTS];
                stereo.apply(&mut slots, &mut slots_right);
                let synthesis = self
                    .second_synthesis
                    .get_or_insert_with(|| Synthesis::new(self.bands));
                right = Some(synthesis.run_all(&slots_right));
            }
            outputs.push(channel.synthesis.run_all(&slots[..SLOTS]));
            outputs.extend(right);
        }
        if ready {
            self.fresh = false;
        }
        outputs
    }
}
