//! Our own Vorbis decoder, written from the Vorbis I specification of Xiph.Org.
//!
//! Floors of type 0 are refused: only encoders from before version 1.0 made them.

use super::transform::{CosineTransform, unfold};
use super::{AudioDecoder, AudioError, Sound};
use crate::Micros;

/// For each channel of the output, its place in the order that Vorbis and Opus have.
pub fn channel_order(channels: usize) -> Vec<usize> {
    let order: &[usize] = match channels {
        3 => &[0, 2, 1],
        5 => &[0, 2, 1, 3, 4],
        6 => &[0, 2, 1, 5, 3, 4],
        7 => &[0, 2, 1, 6, 5, 3, 4],
        8 => &[0, 2, 1, 7, 5, 6, 3, 4],
        _ => return (0..channels).collect(),
    };
    order.to_vec()
}

fn broken(what: &str) -> AudioError {
    AudioError(format!("Vorbis: {what}"))
}

/// Reads bits from the least significant end. Behind the end there are zeros.
struct Bits<'a> {
    data: &'a [u8],
    position: usize,
}

impl Bits<'_> {
    fn peek32(&self) -> u32 {
        let rest = self.data.get(self.position / 8..).unwrap_or(&[]);
        let mut bytes = [0u8; 8];
        let count = rest.len().min(8);
        bytes[..count].copy_from_slice(&rest[..count]);
        (u64::from_le_bytes(bytes) >> (self.position % 8)) as u32
    }

    fn read(&mut self, count: u32) -> u32 {
        let value = u64::from(self.peek32()) & ((1 << count) - 1);
        self.position += count as usize;
        value as u32
    }

    fn flag(&mut self) -> bool {
        self.read(1) == 1
    }

    fn ended(&self) -> bool {
        self.position > 8 * self.data.len()
    }

    fn check(&self) -> Result<(), AudioError> {
        if self.ended() {
            return Err(broken("a header ends too early"));
        }
        Ok(())
    }
}

/// How many bits a number needs.
fn width(value: u32) -> u32 {
    32 - value.leading_zeros()
}

/// Codes up to this length are found with one look into a table.
const FAST_BITS: u32 = 10;

struct Book {
    dimensions: usize,
    /// By the next bits: the entry and the length of its code, or length 0.
    fast: Vec<(u32, u8)>,
    /// The first bit of a code is the highest here. In rising order, with the length and the entry.
    codes: Vec<(u32, u8, u32)>,
    /// `dimensions` numbers for each entry, if the book has any.
    vectors: Vec<f32>,
}

impl Book {
    /// `budget` is how many numbers all books together may still have.
    fn read(bits: &mut Bits, budget: &mut usize) -> Result<Self, AudioError> {
        if bits.read(24) != 0x56_43_42 {
            return Err(broken("a codebook is missing"));
        }
        let dimensions = bits.read(16) as usize;
        let count = bits.read(24) as usize;
        let mut spend = |amount: usize| {
            *budget = budget
                .checked_sub(amount)
                .ok_or(broken("the codebooks are too large"))?;
            Ok::<_, AudioError>(())
        };
        spend(count)?;
        let lengths = Self::read_lengths(bits, count)?;
        bits.check()?;

        let kind = bits.read(4);
        let mut vectors = Vec::new();
        if kind == 1 || kind == 2 {
            let minimum = unpack_float(bits.read(32));
            let step = unpack_float(bits.read(32));
            let value_bits = bits.read(4) + 1;
            let running = bits.flag();
            let total = count
                .checked_mul(dimensions)
                .ok_or(broken("the codebooks are too large"))?;
            spend(total)?;
            let side = if kind == 1 {
                lattice_side(count, dimensions)
            } else {
                total
            };
            if side > 8 * bits.data.len() {
                return Err(broken("a header ends too early"));
            }
            let values: Vec<f32> = (0..side)
                .map(|_| bits.read(value_bits) as f32 * step + minimum)
                .collect();
            vectors.reserve(total);
            for entry in 0..count {
                let mut last = 0.0;
                let mut rest = entry;
                for dimension in 0..dimensions {
                    let index = if kind == 1 {
                        let index = rest % side;
                        rest /= side;
                        index
                    } else {
                        entry * dimensions + dimension
                    };
                    let value = values[index] + last;
                    if running {
                        last = value;
                    }
                    vectors.push(value);
                }
            }
        } else if kind != 0 {
            return Err(broken("the kind of a codebook is not defined"));
        }
        bits.check()?;

        let codes = assign_codes(&lengths)?;
        let mut fast = vec![(0, 0); 1 << FAST_BITS];
        for &(code, length, entry) in &codes {
            if u32::from(length) <= FAST_BITS {
                let first = code.reverse_bits() as usize;
                for slot in fast[first..].iter_mut().step_by(1 << length) {
                    *slot = (entry, length);
                }
            }
        }
        Ok(Self {
            dimensions,
            fast,
            codes,
            vectors,
        })
    }

    /// The length of the code of each entry, and 0 for unused entries.
    fn read_lengths(bits: &mut Bits, count: usize) -> Result<Vec<u8>, AudioError> {
        let mut lengths = Vec::with_capacity(count);
        if bits.flag() {
            // Sorted by length, so that only the number of entries of each length is there.
            let mut length = bits.read(5) + 1;
            while lengths.len() < count {
                let left = count - lengths.len();
                let run = bits.read(width(left as u32)) as usize;
                if run > left || length > 32 {
                    return Err(broken("a codebook has impossible codes"));
                }
                lengths.resize(lengths.len() + run, length as u8);
                length += 1;
            }
            return Ok(lengths);
        }
        let sparse = bits.flag();
        for _ in 0..count {
            let used = !sparse || bits.flag();
            lengths.push(if used { bits.read(5) as u8 + 1 } else { 0 });
        }
        Ok(lengths)
    }

    /// Returns the number of an entry, or `None` at the end of the packet.
    fn entry(&self, bits: &mut Bits) -> Option<usize> {
        let window = bits.peek32();
        let (mut entry, mut length) = self.fast[(window as usize) & ((1 << FAST_BITS) - 1)];
        if length == 0 {
            let window = window.reverse_bits();
            let index = self.codes.partition_point(|&(code, ..)| code <= window);
            let code;
            (code, length, entry) = *self.codes.get(index.checked_sub(1)?)?;
            if (window ^ code) >> (32 - length) != 0 {
                return None;
            }
        }
        bits.position += usize::from(length);
        (!bits.ended()).then_some(entry as usize)
    }

    fn vector(&self, bits: &mut Bits) -> Option<&[f32]> {
        let start = self.entry(bits)? * self.dimensions;
        self.vectors.get(start..start + self.dimensions)
    }
}

/// Gives every entry the first free code of its length.
fn assign_codes(lengths: &[u8]) -> Result<Vec<(u32, u8, u32)>, AudioError> {
    let mut codes = Vec::new();
    // By length, the one free branch of the tree that starts at this depth, if there is one.
    let mut free = [None; 33];
    free[0] = Some(0u32);
    for (entry, &length) in lengths.iter().enumerate() {
        if length == 0 {
            continue;
        }
        let wanted = usize::from(length);
        let depth = (0..=wanted)
            .rev()
            .find(|&depth| free[depth].is_some())
            .ok_or(broken("a codebook has impossible codes"))?;
        let code = free[depth].take().unwrap_or(0);
        for (below, free) in free.iter_mut().enumerate().take(wanted + 1).skip(depth + 1) {
            *free = Some(code | 1 << (32 - below));
        }
        codes.push((code, length, entry as u32));
    }
    codes.sort_unstable();
    Ok(codes)
}

/// The largest number whose power is not above the number of entries.
fn lattice_side(count: usize, dimensions: usize) -> usize {
    let fits = |side: usize| {
        let mut product = 1usize;
        (0..dimensions).all(|_| {
            product = product.saturating_mul(side);
            product <= count
        })
    };
    if dimensions == 0 || count == 0 {
        return 1;
    }
    let mut side = 1;
    while side < count && fits(side + 1) {
        side += 1;
    }
    side
}

fn unpack_float(value: u32) -> f32 {
    let mantissa = f64::from(value & 0x1f_ffff);
    let exponent = (value >> 21 & 0x3ff) as i32 - 788;
    let result = mantissa * f64::from(exponent).exp2();
    (if value >> 31 == 1 { -result } else { result }) as f32
}

/// The rough shape of a spectrum, as lines between points.
struct Floor {
    /// For each partition the class it has.
    partitions: Vec<usize>,
    classes: Vec<Class>,
    multiplier: i32,
    /// The places of the points: two borders, and then the others as they come in the stream.
    places: Vec<i32>,
    /// The points from left to right.
    order: Vec<usize>,
    /// For each point the closest ones on both sides among those before it.
    neighbours: Vec<(usize, usize)>,
}

struct Class {
    dimensions: usize,
    bits: u32,
    master: usize,
    books: Vec<Option<usize>>,
}

impl Floor {
    fn read(bits: &mut Bits, books: &[Book]) -> Result<Self, AudioError> {
        if bits.read(16) != 1 {
            return Err(broken("the kind of a floor is not supported"));
        }
        let check_book = |book: usize| {
            if book < books.len() {
                Ok(book)
            } else {
                Err(broken("a floor uses a codebook that is not there"))
            }
        };
        let count = bits.read(5);
        let partitions: Vec<usize> = (0..count).map(|_| bits.read(4) as usize).collect();
        let class_count = partitions.iter().max().map_or(0, |last| last + 1);
        let mut classes = Vec::new();
        for _ in 0..class_count {
            let dimensions = bits.read(3) as usize + 1;
            let class_bits = bits.read(2);
            let master = if class_bits > 0 {
                check_book(bits.read(8) as usize)?
            } else {
                0
            };
            let mut class_books = Vec::new();
            for _ in 0..1 << class_bits {
                let book = (bits.read(8) as usize).checked_sub(1);
                class_books.push(book.map(check_book).transpose()?);
            }
            classes.push(Class {
                dimensions,
                bits: class_bits,
                master,
                books: class_books,
            });
        }
        let multiplier = bits.read(2) as i32 + 1;
        let range_bits = bits.read(4);
        let mut places = vec![0, 1 << range_bits];
        for &class in &partitions {
            places.extend((0..classes[class].dimensions).map(|_| bits.read(range_bits) as i32));
        }
        bits.check()?;

        let mut order: Vec<usize> = (0..places.len()).collect();
        order.sort_by_key(|&point| places[point]);
        if places.len() > 65 || order.windows(2).any(|two| places[two[0]] == places[two[1]]) {
            return Err(broken("the points of a floor are not allowed"));
        }
        let neighbours = (0..places.len())
            .map(|point| {
                let before = || 0..point.max(2);
                let place = places[point];
                let low = before()
                    .filter(|&other| places[other] < place)
                    .max_by_key(|&other| places[other]);
                let high = before()
                    .filter(|&other| places[other] > place)
                    .min_by_key(|&other| places[other]);
                (low.unwrap_or(0), high.unwrap_or(1))
            })
            .collect();
        Ok(Self {
            partitions,
            classes,
            multiplier,
            places,
            order,
            neighbours,
        })
    }

    /// Returns the heights of the points, or `None` when the channel is silent.
    fn read_heights(&self, bits: &mut Bits, books: &[Book]) -> Option<Vec<i32>> {
        if !bits.flag() {
            return None;
        }
        let range = [256, 128, 86, 64][self.multiplier as usize - 1];
        let first_bits = width(range - 1);
        let mut heights = vec![bits.read(first_bits) as i32, bits.read(first_bits) as i32];
        for &class in &self.partitions {
            let class = &self.classes[class];
            let mut choice = if class.bits > 0 {
                books[class.master].entry(bits)?
            } else {
                0
            };
            for _ in 0..class.dimensions {
                let book = class.books[choice & ((1 << class.bits) - 1)];
                choice >>= class.bits;
                heights.push(match book {
                    Some(book) => books[book].entry(bits)? as i32,
                    None => 0,
                });
            }
        }
        Some(heights)
    }

    /// Multiplies the spectrum with the curve through the points.
    fn apply(&self, heights: &[i32], levels: &[f32], spectrum: &mut [f32]) {
        let range = [256, 128, 86, 64][self.multiplier as usize - 1];
        let mut used = vec![false; heights.len()];
        let mut result = heights.to_vec();
        used[..2].fill(true);
        for point in 2..heights.len() {
            // The stream has the difference to the line between the neighbours, folded so that it stays in range.
            let (low, high) = self.neighbours[point];
            let rise = result[high] - result[low];
            let run = self.places[high] - self.places[low];
            let part = rise.abs() * (self.places[point] - self.places[low]) / run;
            let expected = result[low] + part * rise.signum();
            let value = heights[point];
            result[point] = expected;
            if value == 0 {
                continue;
            }
            used[low] = true;
            used[high] = true;
            used[point] = true;
            let (above, below) = (range - expected, expected);
            result[point] = if value >= 2 * above.min(below) {
                if above > below {
                    value
                } else {
                    range - 1 - value
                }
            } else if value % 2 == 1 {
                expected - (value + 1) / 2
            } else {
                expected + value / 2
            }
            .clamp(0, range - 1);
        }

        let height = |point: usize| (result[point] * self.multiplier).clamp(0, 255);
        let (mut x, mut y) = (0, height(0));
        for &point in &self.order[1..] {
            if !used[point] {
                continue;
            }
            let (next_x, next_y) = (self.places[point], height(point));
            draw_line((x, y), (next_x, next_y), levels, spectrum);
            (x, y) = (next_x, next_y);
        }
        let level = levels[y as usize];
        for value in spectrum.iter_mut().skip(x as usize) {
            *value *= level;
        }
    }
}

fn draw_line(from: (i32, i32), to: (i32, i32), levels: &[f32], spectrum: &mut [f32]) {
    let run = to.0 - from.0;
    let rise = to.1 - from.1;
    let base = rise / run;
    let rest = rise.abs() - base.abs() * run;
    let mut y = from.1;
    let mut error = 0;
    let end = (to.0 as usize).min(spectrum.len());
    let start = (from.0 as usize).min(end);
    for value in &mut spectrum[start..end] {
        *value *= levels[y as usize];
        y += base;
        error += rest;
        if error >= run {
            error -= run;
            y += rise.signum();
        }
    }
}

/// The fine structure of the spectra.
struct Residue {
    kind: u32,
    begin: usize,
    end: usize,
    part: usize,
    class_book: usize,
    /// For each class the codebooks of up to eight passes.
    classes: Vec<[Option<usize>; 8]>,
}

impl Residue {
    fn read(bits: &mut Bits, books: &[Book]) -> Result<Self, AudioError> {
        let kind = bits.read(16);
        let begin = bits.read(24) as usize;
        let end = bits.read(24) as usize;
        let part = bits.read(24) as usize + 1;
        let class_count = bits.read(6) + 1;
        let class_book = bits.read(8) as usize;
        let cascades: Vec<u32> = (0..class_count)
            .map(|_| {
                let low = bits.read(3);
                low | if bits.flag() { bits.read(5) << 3 } else { 0 }
            })
            .collect();
        let mut classes = Vec::new();
        for cascade in cascades {
            let mut passes = [None; 8];
            for (pass, book) in passes.iter_mut().enumerate() {
                if cascade >> pass & 1 == 1 {
                    *book = Some(bits.read(8) as usize);
                }
            }
            classes.push(passes);
        }
        bits.check()?;
        let usable = |&book: &usize| {
            books
                .get(book)
                .is_some_and(|book| book.dimensions > 0 && !book.vectors.is_empty())
        };
        if kind > 2
            || begin > end
            || !classes.iter().flatten().flatten().all(usable)
            || books
                .get(class_book)
                .is_none_or(|book| book.dimensions == 0)
        {
            return Err(broken("a residue is not allowed"));
        }
        Ok(Self {
            kind,
            begin,
            end,
            part,
            class_book,
            classes,
        })
    }

    /// Adds to the spectra. `None` stands for a channel that is not in the packet.
    fn decode(&self, bits: &mut Bits, books: &[Book], spectra: &mut [Option<&mut [f32]>]) {
        let Some(size) = spectra.iter().flatten().map(|one| one.len()).next() else {
            return;
        };
        if self.kind == 2 {
            // All channels as one, with their values taking turns.
            let count = spectra.len();
            let mut joined = vec![0.0; size * count];
            self.decode_plain(bits, books, &mut [Some(&mut joined)]);
            for (channel, spectrum) in spectra.iter_mut().enumerate() {
                if let Some(spectrum) = spectrum {
                    let values = joined.iter().skip(channel).step_by(count);
                    for (target, value) in spectrum.iter_mut().zip(values) {
                        *target = *value;
                    }
                }
            }
        } else {
            self.decode_plain(bits, books, spectra);
        }
    }

    /// Does nothing more when the packet ends, which is allowed.
    fn decode_plain(
        &self,
        bits: &mut Bits,
        books: &[Book],
        spectra: &mut [Option<&mut [f32]>],
    ) -> Option<()> {
        let size = spectra.iter().flatten().map(|one| one.len()).next()?;
        let begin = self.begin.min(size);
        let parts = (self.end.min(size) - begin) / self.part;
        let class_book = &books[self.class_book];
        let group = class_book.dimensions;
        let mut classes = vec![vec![0usize; parts + group]; spectra.len()];
        for pass in 0..8 {
            for first in (0..parts).step_by(group) {
                if pass == 0 {
                    for (classes, _) in classes
                        .iter_mut()
                        .zip(spectra.iter())
                        .filter(|(_, spectrum)| spectrum.is_some())
                    {
                        let mut number = class_book.entry(bits)?;
                        for class in classes[first..first + group].iter_mut().rev() {
                            *class = number % self.classes.len();
                            number /= self.classes.len();
                        }
                    }
                }
                for part in first..(first + group).min(parts) {
                    for (classes, spectrum) in classes.iter().zip(spectra.iter_mut()) {
                        let (Some(spectrum), Some(book)) =
                            (spectrum, self.classes[classes[part]][pass])
                        else {
                            continue;
                        };
                        let start = begin + part * self.part;
                        let target = &mut spectrum[start..start + self.part];
                        self.add_vectors(bits, &books[book], target)?;
                    }
                }
            }
        }
        Some(())
    }

    fn add_vectors(&self, bits: &mut Bits, book: &Book, target: &mut [f32]) -> Option<()> {
        if self.kind == 0 {
            let step = target.len() / book.dimensions;
            for first in 0..step {
                let vector = book.vector(bits)?;
                for (place, value) in target[first..].iter_mut().step_by(step).zip(vector) {
                    *place += value;
                }
            }
            return Some(());
        }
        for places in target.chunks_mut(book.dimensions) {
            for (place, value) in places.iter_mut().zip(book.vector(bits)?) {
                *place += value;
            }
        }
        Some(())
    }
}

struct Mapping {
    /// Pairs of channels that are coded as magnitude and angle.
    couplings: Vec<(usize, usize)>,
    /// For each channel, the index of its floor and residue below.
    submaps: Vec<usize>,
    floors_and_residues: Vec<(usize, usize)>,
}

impl Mapping {
    fn read(
        bits: &mut Bits,
        channels: usize,
        floors: usize,
        residues: usize,
    ) -> Result<Self, AudioError> {
        let not_allowed = || broken("a mapping is not allowed");
        if bits.read(16) != 0 {
            return Err(not_allowed());
        }
        let submap_count = if bits.flag() { bits.read(4) + 1 } else { 1 };
        let mut couplings = Vec::new();
        if bits.flag() {
            let count = bits.read(8) + 1;
            let size = width(channels as u32 - 1);
            for _ in 0..count {
                let pair = (bits.read(size) as usize, bits.read(size) as usize);
                if pair.0 == pair.1 || pair.0.max(pair.1) >= channels {
                    return Err(not_allowed());
                }
                couplings.push(pair);
            }
        }
        if bits.read(2) != 0 {
            return Err(not_allowed());
        }
        let submaps: Vec<usize> = (0..channels)
            .map(|_| {
                if submap_count > 1 {
                    bits.read(4) as usize
                } else {
                    0
                }
            })
            .collect();
        let mut floors_and_residues = Vec::new();
        for _ in 0..submap_count {
            bits.read(8);
            let pair = (bits.read(8) as usize, bits.read(8) as usize);
            if pair.0 >= floors || pair.1 >= residues {
                return Err(not_allowed());
            }
            floors_and_residues.push(pair);
        }
        if submaps
            .iter()
            .any(|&submap| submap >= submap_count as usize)
        {
            return Err(not_allowed());
        }
        Ok(Self {
            couplings,
            submaps,
            floors_and_residues,
        })
    }
}

pub struct Vorbis {
    channels: usize,
    sample_rate: u32,
    order: Vec<usize>,
    books: Vec<Book>,
    floors: Vec<Floor>,
    residues: Vec<Residue>,
    mappings: Vec<Mapping>,
    /// For each mode, whether its blocks are long, and its mapping.
    modes: Vec<(bool, usize)>,
    /// Short and long.
    transforms: [CosineTransform; 2],
    /// Half the length of the blocks.
    halves: [usize; 2],
    /// The rising half of the window, for slopes of both lengths.
    windows: [Vec<f32>; 2],
    /// What the heights of the floors mean.
    levels: Vec<f32>,
    /// The second half of the last block for each channel, before the window, and whether the block was long.
    before: Option<(bool, Vec<Vec<f32>>)>,
}

/// Takes the three headers out of the form that Matroska has them in.
fn unlace(data: &[u8]) -> Option<[&[u8]; 3]> {
    let (&2, mut rest) = data.split_first()? else {
        return None;
    };
    let mut sizes = [0usize; 2];
    for size in &mut sizes {
        loop {
            let byte;
            (byte, rest) = rest.split_first()?;
            *size += usize::from(*byte);
            if *byte != 255 {
                break;
            }
        }
    }
    let (first, rest) = rest.split_at_checked(sizes[0])?;
    let (second, third) = rest.split_at_checked(sizes[1])?;
    Some([first, second, third])
}

impl Vorbis {
    /// `headers` are the three header packets, laced as in Matroska.
    pub fn new(headers: &[u8]) -> Result<Self, AudioError> {
        let [first, _, setup] =
            unlace(headers).ok_or_else(|| broken("the headers are not complete"))?;
        let start = first
            .strip_prefix(b"\x01vorbis")
            .filter(|rest| rest.len() >= 23);
        let start = start.ok_or_else(|| broken("the first header is broken"))?;
        let channels = usize::from(start[4]);
        let sample_rate = u32::from_le_bytes([start[5], start[6], start[7], start[8]]);
        let exponents = [start[21] & 15, start[21] >> 4];
        if start[..4] != [0; 4]
            || channels == 0
            || sample_rate == 0
            || exponents[0] > exponents[1]
            || exponents
                .iter()
                .any(|exponent| !(6..=13).contains(exponent))
        {
            return Err(broken("the first header is not allowed"));
        }
        let halves = exponents.map(|exponent| 1usize << (exponent - 1));

        let setup = setup
            .strip_prefix(b"\x05vorbis")
            .ok_or_else(|| broken("the setup header is missing"))?;
        let bits = &mut Bits {
            data: setup,
            position: 0,
        };
        let count = bits.read(8) + 1;
        // Real files have some ten thousand numbers.
        let mut budget = 8 << 20;
        let books = (0..count)
            .map(|_| Book::read(bits, &mut budget))
            .collect::<Result<Vec<_>, _>>()?;
        for _ in 0..bits.read(6) + 1 {
            // For things that were never defined.
            bits.read(16);
        }
        let count = bits.read(6) + 1;
        let floors = (0..count)
            .map(|_| Floor::read(bits, &books))
            .collect::<Result<Vec<_>, _>>()?;
        let count = bits.read(6) + 1;
        let residues = (0..count)
            .map(|_| Residue::read(bits, &books))
            .collect::<Result<Vec<_>, _>>()?;
        let count = bits.read(6) + 1;
        let mappings = (0..count)
            .map(|_| Mapping::read(bits, channels, floors.len(), residues.len()))
            .collect::<Result<Vec<_>, _>>()?;
        let count = bits.read(6) + 1;
        let modes: Vec<(bool, usize)> = (0..count)
            .map(|_| {
                let long = bits.flag();
                bits.read(32);
                (long, bits.read(8) as usize)
            })
            .collect();
        bits.check()?;
        if modes.iter().any(|mode| mode.1 >= mappings.len()) {
            return Err(broken("a mode has no mapping"));
        }
        Ok(Self {
            channels,
            sample_rate,
            order: channel_order(channels),
            books,
            floors,
            residues,
            mappings,
            modes,
            transforms: halves.map(CosineTransform::new),
            halves,
            windows: halves.map(window),
            levels: (0..256)
                .map(|height| (0.062_961_308_6 * f64::from(height - 255)).exp() as f32)
                .collect(),
            before: None,
        })
    }

    /// Reads a packet up to the output of the inverse transform, which is still folded.
    fn read(&mut self, data: &[u8]) -> Result<(bool, Vec<Vec<f32>>), AudioError> {
        let bits = &mut Bits { data, position: 0 };
        if bits.flag() {
            return Err(broken("this is not a packet with sound"));
        }
        let mode = bits.read(width(self.modes.len() as u32 - 1)) as usize;
        let &(long, mapping) = self
            .modes
            .get(mode)
            .ok_or_else(|| broken("the mode is not there"))?;
        if long {
            // Whether the neighbours are long too. Looking at them is safer after a seek.
            bits.read(2);
        }
        if bits.ended() {
            return Err(broken("the packet is too short"));
        }
        let mapping = &self.mappings[mapping];
        let heights: Vec<Option<Vec<i32>>> = mapping
            .submaps
            .iter()
            .map(|&submap| {
                let floor = mapping.floors_and_residues[submap].0;
                self.floors[floor].read_heights(bits, &self.books)
            })
            .collect();

        let mut needed: Vec<bool> = heights.iter().map(Option::is_some).collect();
        for &(a, b) in &mapping.couplings {
            let either = needed[a] || needed[b];
            (needed[a], needed[b]) = (either, either);
        }
        let half = self.halves[usize::from(long)];
        let mut spectra = vec![vec![0.0f32; half]; self.channels];
        for (submap, &(_, residue)) in mapping.floors_and_residues.iter().enumerate() {
            let mut group: Vec<Option<&mut [f32]>> = spectra
                .iter_mut()
                .zip(&needed)
                .zip(&mapping.submaps)
                .filter(|(_, own)| **own == submap)
                .map(|((spectrum, needed), _)| needed.then_some(&mut spectrum[..]))
                .collect();
            self.residues[residue].decode(bits, &self.books, &mut group);
        }

        // Later pairs may consist of the results of earlier ones, so the way back starts with the last.
        for &(magnitude, angle) in mapping.couplings.iter().rev() {
            let Ok([magnitudes, angles]) = spectra.get_disjoint_mut([magnitude, angle]) else {
                continue;
            };
            for (m, a) in magnitudes.iter_mut().zip(angles) {
                (*m, *a) = match (*m > 0.0, *a > 0.0) {
                    (true, true) => (*m, *m - *a),
                    (true, false) => (*m + *a, *m),
                    (false, true) => (*m, *m + *a),
                    (false, false) => (*m - *a, *m),
                };
            }
        }
        for ((spectrum, heights), &submap) in spectra.iter_mut().zip(&heights).zip(&mapping.submaps)
        {
            let floor = &self.floors[mapping.floors_and_residues[submap].0];
            match heights {
                Some(heights) => floor.apply(heights, &self.levels, spectrum),
                None => spectrum.fill(0.0),
            }
            self.transforms[usize::from(long)].run(spectrum);
        }
        Ok((long, spectra))
    }
}

/// The rising half of the window.
fn window(size: usize) -> Vec<f32> {
    use std::f64::consts::FRAC_PI_2;
    (0..size)
        .map(|n| {
            let inner = (FRAC_PI_2 * (n as f64 + 0.5) / size as f64).sin();
            (FRAC_PI_2 * inner * inner).sin() as f32
        })
        .collect()
}

impl AudioDecoder for Vorbis {
    fn decode(&mut self, data: &[u8], pts: Micros) -> Result<Sound, AudioError> {
        let (long, blocks) = self.read(data)?;
        let half = blocks[0].len();
        let mut samples = Vec::new();
        if let Some((long_before, before)) = &self.before {
            // The sound between the middle of the last block and the middle of this one. The blocks overlap in the
            // middle of that, as long as the shorter one does.
            let half_before = before[0].len();
            let slope = &self.windows[usize::from(long && *long_before)];
            let frames = (half_before + half) / 2;
            let overlap = half_before.abs_diff(half) / 2;
            let (start, end) = if half_before > half {
                (overlap, overlap + slope.len())
            } else {
                (0, slope.len())
            };
            // Where the first half of this block begins.
            let shift = half_before as isize / 2 - half as isize / 2;
            samples = vec![0.0; frames * self.channels];
            for (channel, &source) in self.order.iter().enumerate() {
                let (before, now) = (&before[source], &blocks[source]);
                let output = samples.iter_mut().skip(channel).step_by(self.channels);
                for (n, sample) in output.enumerate() {
                    let new = |n: usize| unfold(now, (n as isize - shift) as usize);
                    let old = |n: usize| unfold(before, half_before + n);
                    *sample = if n < start {
                        old(n)
                    } else if n < end {
                        old(n) * slope[end - 1 - n] + new(n) * slope[n - start]
                    } else {
                        new(n)
                    };
                }
            }
        }
        self.before = Some((long, blocks));
        Ok(Sound {
            pts,
            sample_rate: self.sample_rate,
            channels: self.channels as u32,
            samples,
        })
    }

    fn reset(&mut self) {
        self.before = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_are_given_out_as_in_the_specification() {
        // The example of section 3.2.1.
        let codes = assign_codes(&[2, 4, 4, 4, 4, 2, 3, 3]).unwrap();
        let mut by_entry: Vec<(u32, u32)> = codes
            .iter()
            .map(|&(code, length, entry)| (entry, code >> (32 - length)))
            .collect();
        by_entry.sort_unstable();
        let expected = [0b00, 0b0100, 0b0101, 0b0110, 0b0111, 0b10, 0b110, 0b111];
        assert_eq!(by_entry, (0..).zip(expected).collect::<Vec<_>>());
        assert!(assign_codes(&[1, 1, 1]).is_err());
    }

    #[test]
    fn numbers_of_the_headers() {
        assert_eq!(unpack_float(1 | 788 << 21), 1.0);
        assert_eq!(unpack_float(1 << 31 | 3 | 787 << 21), -1.5);
        assert_eq!(lattice_side(81, 4), 3);
        assert_eq!(lattice_side(80, 4), 2);
        assert_eq!(lattice_side(7, 1), 7);
    }
}
