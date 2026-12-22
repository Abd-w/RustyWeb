//! One channel of the core: reads the quantised spectrum and makes the real one.

use std::sync::LazyLock;

use super::Broken;
use super::bits::{Bits, Book};
use super::filter_bank::Sequence;
use super::tables;

pub const FRAME: usize = 1024;
const MAX_GROUPS: usize = 8;
const MAX_BANDS: usize = 52;
const MAX_TNS_ORDER: usize = 20;

/// The numbers of the special Huffman books.
const ZERO: u8 = 0;
const ESCAPE: u8 = 11;
const NOISE: u8 = 13;
const INTENSITY_NEGATIVE: u8 = 14;
const INTENSITY: u8 = 15;

/// How many scale factor bands TNS may touch, by sampling frequency index, in long and short blocks.
const TNS_LONG: [usize; 13] = [31, 31, 34, 40, 42, 51, 46, 46, 42, 42, 42, 39, 39];
const TNS_SHORT: [usize; 13] = [9, 9, 10, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14];

struct Tables {
    spectrum: Vec<Book>,
    scale_factor: Book,
    /// `n^(4/3)` for all quantised values.
    powers: Vec<f32>,
}

static TABLES: LazyLock<Tables> = LazyLock::new(|| Tables {
    spectrum: tables::SPECTRUM.iter().copied().map(Book::new).collect(),
    scale_factor: Book::new(tables::SCALE_FACTOR),
    powers: (0..8192)
        .map(|n| f64::from(n).powf(4.0 / 3.0) as f32)
        .collect(),
});

/// How a block is divided. Both channels of a pair often share it.
#[derive(Clone)]
pub struct Division {
    pub sequence: Sequence,
    pub kaiser: bool,
    max_band: usize,
    /// How many short blocks each group has. A long block is one group of one.
    groups: [usize; MAX_GROUPS],
    group_count: usize,
    /// Where the bands of a block begin. One more than there are bands.
    bands: &'static [u16],
    tns_bands: usize,
}

impl Division {
    pub fn read(bits: &mut Bits, rate_index: usize) -> Result<Self, Broken> {
        bits.skip(1);
        let sequence = match bits.read(2) {
            0 => Sequence::Long,
            1 => Sequence::Start,
            2 => Sequence::Short,
            _ => Sequence::Stop,
        };
        let kaiser = bits.flag();
        let mut groups = [0; MAX_GROUPS];
        let mut group_count = 1;
        groups[0] = 1;
        let (max_band, bands, tns_bands);
        if sequence == Sequence::Short {
            max_band = bits.read(4) as usize;
            for _ in 1..8 {
                if !bits.flag() {
                    group_count += 1;
                }
                groups[group_count - 1] += 1;
            }
            bands = tables::SHORT_BANDS[rate_index];
            tns_bands = TNS_SHORT[rate_index];
        } else {
            max_band = bits.read(6) as usize;
            if bits.flag() {
                return Err(Broken("prediction does not belong in AAC-LC"));
            }
            bands = tables::LONG_BANDS[rate_index];
            tns_bands = TNS_LONG[rate_index];
        }
        if max_band >= bands.len() {
            return Err(Broken("there are too many scale factor bands"));
        }
        Ok(Self {
            sequence,
            kaiser,
            max_band,
            groups,
            group_count,
            bands,
            tns_bands,
        })
    }

    /// The length of one block.
    fn block(&self) -> usize {
        if self.sequence == Sequence::Short {
            FRAME / 8
        } else {
            FRAME
        }
    }

    /// Calls `each` with the group and the band, and with the places in the spectrum that belong to them: a group of
    /// short blocks has one for each block.
    fn for_each_band(&self, mut each: impl FnMut(usize, usize, usize, usize, usize)) {
        let mut first_block = 0;
        for group in 0..self.group_count {
            for band in 0..self.max_band {
                let start = first_block * self.block() + usize::from(self.bands[band]);
                let width = usize::from(self.bands[band + 1] - self.bands[band]);
                each(group, band, start, width, self.groups[group]);
            }
            first_block += self.groups[group];
        }
    }
}

struct Filter {
    /// The first and the last bin, and the direction to go in.
    start: usize,
    end: usize,
    downwards: bool,
    order: usize,
    coefficients: [f32; MAX_TNS_ORDER],
}

/// Noise of a fixed sequence. Seed and factors are those of other decoders, so that the output can be compared.
pub struct Noise(u32);

impl Default for Noise {
    fn default() -> Self {
        Self(0x1f2e_3d4c)
    }
}

impl Noise {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0 as i32 as f32
    }
}

pub struct Channel {
    pub division: Division,
    books: [[u8; MAX_BANDS]; MAX_GROUPS],
    /// What to multiply a band with: the gain, or the level of the noise, or the level against the left channel.
    scales: [[f32; MAX_BANDS]; MAX_GROUPS],
    filters: Vec<Filter>,
    pub spectrum: Box<[f32; FRAME]>,
}

impl Channel {
    pub fn read(
        bits: &mut Bits,
        shared: Option<&Division>,
        rate_index: usize,
        noise: &mut Noise,
    ) -> Result<Self, Broken> {
        let gain = bits.read(8) as i32;
        let division = match shared {
            Some(division) => division.clone(),
            None => Division::read(bits, rate_index)?,
        };
        let mut channel = Self {
            division,
            books: [[ZERO; MAX_BANDS]; MAX_GROUPS],
            scales: [[0.0; MAX_BANDS]; MAX_GROUPS],
            filters: Vec::new(),
            spectrum: Box::new([0.0; FRAME]),
        };
        channel.read_books(bits)?;
        channel.read_scales(bits, gain)?;
        let mut quantised = [0i32; FRAME];
        let pulses = if bits.flag() {
            Some(channel.read_pulses(bits)?)
        } else {
            None
        };
        if bits.flag() {
            channel.read_filters(bits)?;
        }
        if bits.flag() {
            return Err(Broken("gain control does not belong in AAC-LC"));
        }
        channel.read_spectrum(bits, &mut quantised);
        bits.check()?;
        for (place, amount) in pulses.into_iter().flatten() {
            if let Some(value) = quantised.get_mut(place) {
                *value += if *value > 0 { amount } else { -amount };
            }
        }
        channel.apply_scales(&quantised, noise);
        Ok(channel)
    }

    fn read_books(&mut self, bits: &mut Bits) -> Result<(), Broken> {
        let length_bits = if self.division.sequence == Sequence::Short {
            3
        } else {
            5
        };
        let longest = (1 << length_bits) - 1;
        for group in 0..self.division.group_count {
            let mut band = 0;
            while band < self.division.max_band {
                let book = bits.read(4) as u8;
                if book == 12 {
                    return Err(Broken("the Huffman book is not defined"));
                }
                let first = band;
                loop {
                    let length = bits.read(length_bits);
                    band += length as usize;
                    if band > self.division.max_band {
                        return Err(Broken("a section has too many bands"));
                    }
                    if length != longest {
                        break;
                    }
                }
                self.books[group][first..band].fill(book);
                bits.check()?;
            }
        }
        Ok(())
    }

    fn read_scales(&mut self, bits: &mut Bits, gain: i32) -> Result<(), Broken> {
        let quarter_power = |exponent: i32| (f64::from(exponent) / 4.0).exp2() as f32;
        let mut factor = gain;
        let mut position = 0;
        let mut level = gain - 90;
        let mut level_known = false;
        for group in 0..self.division.group_count {
            for band in 0..self.division.max_band {
                let book = self.books[group][band];
                self.scales[group][band] = match book {
                    ZERO => continue,
                    INTENSITY | INTENSITY_NEGATIVE => {
                        position += TABLES.scale_factor.read(bits);
                        let sign = if book == INTENSITY { 1.0 } else { -1.0 };
                        sign * quarter_power(-position.clamp(-155, 100))
                    }
                    NOISE => {
                        level += if level_known {
                            TABLES.scale_factor.read(bits)
                        } else {
                            bits.read(9) as i32 - 256
                        };
                        level_known = true;
                        quarter_power(level.clamp(-100, 155))
                    }
                    _ => {
                        factor += TABLES.scale_factor.read(bits);
                        if !(0..256).contains(&factor) {
                            return Err(Broken("a scale factor is out of range"));
                        }
                        quarter_power(factor - 100)
                    }
                };
            }
        }
        bits.check()
    }

    fn read_pulses(&self, bits: &mut Bits) -> Result<Vec<(usize, i32)>, Broken> {
        if self.division.sequence == Sequence::Short {
            return Err(Broken("a short block has no pulses"));
        }
        let count = bits.read(2) + 1;
        let band = bits.read(6) as usize;
        let start = self.division.bands.get(band);
        let mut place = usize::from(*start.ok_or(Broken("a pulse is out of range"))?);
        Ok((0..count)
            .map(|_| {
                place += bits.read(5) as usize;
                (place, bits.read(4) as i32)
            })
            .collect())
    }

    fn read_filters(&mut self, bits: &mut Bits) -> Result<(), Broken> {
        let short = self.division.sequence == Sequence::Short;
        let (count_bits, length_bits, order_bits) = if short { (1, 4, 3) } else { (2, 6, 5) };
        let limit = self.division.tns_bands.min(self.division.max_band);
        for block in 0..if short { 8 } else { 1 } {
            let count = bits.read(count_bits);
            let resolution = if count > 0 { 3 + bits.read(1) } else { 0 };
            let mut top = self.division.bands.len() - 1;
            for _ in 0..count {
                let bottom = top.saturating_sub(bits.read(length_bits) as usize);
                let order = bits.read(order_bits) as usize;
                if order > MAX_TNS_ORDER {
                    return Err(Broken("a TNS filter is too long"));
                }
                if order > 0 {
                    let downwards = bits.flag();
                    let size = resolution - bits.read(1);
                    let edge = |band: usize| {
                        block * self.division.block() + usize::from(self.division.bands[band])
                    };
                    let mut filter = Filter {
                        start: edge(bottom.min(limit)),
                        end: edge(top.min(limit)),
                        downwards,
                        order,
                        coefficients: [0.0; MAX_TNS_ORDER],
                    };
                    for index in 0..order {
                        let raw = bits.read(size) as i32;
                        let value = raw << (32 - size) >> (32 - size);
                        filter.add_reflection(index, value, resolution);
                    }
                    self.filters.push(filter);
                }
                top = bottom;
            }
        }
        bits.check()
    }

    fn read_spectrum(&self, bits: &mut Bits, quantised: &mut [i32; FRAME]) {
        let block = self.division.block();
        self.division
            .for_each_band(|group, band, start, width, count| {
                let number = self.books[group][band];
                if number == ZERO || number > ESCAPE {
                    return;
                }
                let book = &TABLES.spectrum[usize::from(number) - 1];
                for index in 0..count {
                    let target = &mut quantised[start + index * block..][..width];
                    if number <= 4 {
                        for four in target.as_chunks_mut::<4>().0 {
                            read_four(bits, book, number, four);
                        }
                    } else {
                        for two in target.as_chunks_mut::<2>().0 {
                            read_two(bits, book, number, two);
                        }
                    }
                }
            });
    }

    fn apply_scales(&mut self, quantised: &[i32; FRAME], noise: &mut Noise) {
        let block = self.division.block();
        let (books, scales, spectrum) = (&self.books, &self.scales, &mut self.spectrum);
        self.division
            .for_each_band(|group, band, start, width, count| {
                let scale = scales[group][band];
                for index in 0..count {
                    let first = start + index * block;
                    let target = &mut spectrum[first..first + width];
                    match books[group][band] {
                        NOISE => {
                            target.fill_with(|| noise.next());
                            let energy: f32 = target.iter().map(|value| value * value).sum();
                            let factor = scale / energy.sqrt();
                            target.iter_mut().for_each(|value| *value *= factor);
                        }
                        ZERO | INTENSITY | INTENSITY_NEGATIVE => {}
                        _ => {
                            for (value, &number) in target.iter_mut().zip(&quantised[first..]) {
                                // A pulse can lift a value above those that the stream can give.
                                let index = (number.unsigned_abs() as usize).min(8191);
                                let power = TABLES.powers[index] * scale;
                                *value = if number < 0 { -power } else { power };
                            }
                        }
                    }
                }
            });
    }

    /// Runs the filters of temporal noise shaping, the last step before the filter bank.
    pub fn shape_noise(&mut self) {
        for filter in &self.filters {
            filter.run(&mut self.spectrum[filter.start..filter.end.max(filter.start)]);
        }
    }
}

fn read_four(bits: &mut Bits, book: &Book, number: u8, target: &mut [i32]) {
    let mut index = book.read(bits);
    for value in target.iter_mut().rev() {
        *value = index % 3;
        index /= 3;
    }
    for value in target {
        if number <= 2 {
            *value -= 1;
        } else if *value != 0 && bits.flag() {
            *value = -*value;
        }
    }
}

fn read_two(bits: &mut Bits, book: &Book, number: u8, target: &mut [i32]) {
    let index = book.read(bits);
    let size = match number {
        5 | 6 => 9,
        7 | 8 => 8,
        9 | 10 => 13,
        _ => 17,
    };
    let mut two = [index / size, index % size];
    if number <= 6 {
        two = two.map(|value| value - 4);
    } else {
        let negative = two.map(|value| value != 0 && bits.flag());
        if number == ESCAPE {
            two = two.map(|value| {
                if value == 16 {
                    read_escape(bits)
                } else {
                    value
                }
            });
        }
        for (value, negative) in two.iter_mut().zip(negative) {
            if negative {
                *value = -*value;
            }
        }
    }
    target.copy_from_slice(&two);
}

/// Ones up to a zero give the size, and the rest gives the value.
fn read_escape(bits: &mut Bits) -> i32 {
    let ones = bits.peek32().leading_ones().min(8);
    bits.skip(ones as usize + 1);
    (1 << (ones + 4)) + bits.read(ones + 4) as i32
}

impl Filter {
    /// Takes in one more reflection coefficient, and turns the filter so far into the direct form of that order.
    fn add_reflection(&mut self, index: usize, value: i32, resolution: u32) {
        let steps = (1 << (resolution - 1)) as f32;
        let half = if value >= 0 { -0.5 } else { 0.5 };
        let reflection = (value as f32 * std::f32::consts::FRAC_PI_2 / (steps + half)).sin();
        let before = self.coefficients;
        for (place, coefficient) in self.coefficients[..index].iter_mut().enumerate() {
            *coefficient += reflection * before[index - 1 - place];
        }
        self.coefficients[index] = reflection;
    }

    fn run(&self, values: &mut [f32]) {
        let mut history = [0.0f32; MAX_TNS_ORDER];
        let count = values.len();
        for step in 0..count {
            let place = if self.downwards {
                count - 1 - step
            } else {
                step
            };
            let mut value = values[place];
            for (coefficient, before) in self.coefficients[..self.order].iter().zip(&history) {
                value -= coefficient * before;
            }
            history.copy_within(..self.order - 1, 1);
            history[0] = value;
            values[place] = value;
        }
    }
}

/// Which bands of a pair are coded as middle and side.
pub enum Joint {
    None,
    Some([u64; MAX_GROUPS]),
    All,
}

impl Joint {
    pub fn read(bits: &mut Bits, division: &Division) -> Result<Self, Broken> {
        match bits.read(2) {
            0 => Ok(Self::None),
            1 => {
                let mut groups = [0u64; MAX_GROUPS];
                for used in &mut groups[..division.group_count] {
                    for band in 0..division.max_band {
                        *used |= u64::from(bits.flag()) << band;
                    }
                }
                Ok(Self::Some(groups))
            }
            2 => Ok(Self::All),
            _ => Err(Broken("the kind of joint stereo is not defined")),
        }
    }

    /// Turns the pair into left and right.
    pub fn apply(&self, left: &mut Channel, right: &mut Channel) {
        let block = left.division.block();
        let (left_books, left_scales) = (&left.books, &left.scales);
        right
            .division
            .for_each_band(|group, band, start, width, count| {
                let used = match self {
                    Self::None => false,
                    Self::Some(groups) => groups[group] >> band & 1 == 1,
                    Self::All => true,
                };
                let books = (left_books[group][band], right.books[group][band]);
                let scale = right.scales[group][band];
                for index in 0..count {
                    let range = start + index * block..start + index * block + width;
                    let pairs = left.spectrum[range.clone()]
                        .iter_mut()
                        .zip(&mut right.spectrum[range]);
                    match books {
                        (_, INTENSITY | INTENSITY_NEGATIVE) => {
                            // Here the mark means that the sides have opposite signs.
                            let turned = used && matches!(self, Self::Some(_));
                            let scale = if turned { -scale } else { scale };
                            pairs.for_each(|(left, right)| *right = *left * scale);
                        }
                        // Here it means that both sides have the same noise.
                        (NOISE, NOISE) if used => {
                            let ratio = scale / left_scales[group][band];
                            pairs.for_each(|(left, right)| *right = *left * ratio);
                        }
                        (0..=ESCAPE, 0..=ESCAPE) if used => {
                            pairs.for_each(|(left, right)| {
                                (*left, *right) = (*left + *right, *left - *right);
                            });
                        }
                        _ => {}
                    }
                }
            });
    }
}
