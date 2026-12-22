//! Reads bits, and Huffman codes made of them.

use super::Broken;

/// Reads bits from the most significant end. Behind the end there are zeros, and `check` tells that it was reached:
/// all loops over the stream are bounded, so it is enough to look now and then.
#[derive(Clone)]
pub struct Bits<'a> {
    data: &'a [u8],
    position: usize,
    end: usize,
}

impl<'a> Bits<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            position: 0,
            end: data.len() * 8,
        }
    }

    /// The next 32 bits, without going on.
    pub fn peek32(&self) -> u32 {
        let first = self.position / 8;
        let mut bytes = [0u8; 8];
        let rest = self.data.get(first..).unwrap_or(&[]);
        let count = rest.len().min(8);
        bytes[..count].copy_from_slice(&rest[..count]);
        let window = u64::from_be_bytes(bytes) << (self.position % 8);
        (window >> 32) as u32
    }

    pub fn skip(&mut self, count: usize) {
        self.position += count;
    }

    /// Reads up to 32 bits.
    pub fn read(&mut self, count: u32) -> u32 {
        if count == 0 {
            return 0;
        }
        let value = self.peek32() >> (32 - count);
        self.position += count as usize;
        value
    }

    pub fn flag(&mut self) -> bool {
        self.read(1) == 1
    }

    pub fn align(&mut self) {
        self.position = self.position.next_multiple_of(8);
    }

    #[cfg(test)]
    pub fn position(&self) -> usize {
        self.position
    }

    pub fn left(&self) -> usize {
        self.end.saturating_sub(self.position)
    }

    pub fn check(&self) -> Result<(), Broken> {
        if self.position > self.end {
            return Err(Broken("the data ends too early"));
        }
        Ok(())
    }

    /// The next `count` bits as a reader of their own. This reader goes on behind them.
    pub fn split(&mut self, count: usize) -> Result<Self, Broken> {
        let mut part = self.clone();
        self.position += count;
        self.check()?;
        part.end = self.position;
        Ok(part)
    }
}

/// Codes up to this length are found with one look into a table.
const FAST_BITS: u32 = 9;

pub struct Book {
    /// By the next bits: the value and the length of the code, or length 0 when the code is longer than `FAST_BITS`.
    fast: Vec<(i16, u8)>,
    /// All codes in rising order, aligned to the left of 32 bits, with value and length.
    codes: Vec<(u32, i16, u8)>,
}

impl Book {
    /// `entries` holds values and code lengths in the order of the codes. All books are complete, so that every bit
    /// pattern begins with a code.
    pub fn new(entries: &[(i16, u8)]) -> Self {
        let mut fast = vec![(0, 0); 1 << FAST_BITS];
        let mut codes = Vec::with_capacity(entries.len());
        let mut code = 0u64;
        for &(value, length) in entries {
            codes.push((code as u32, value, length));
            if u32::from(length) <= FAST_BITS {
                let first = (code >> (32 - FAST_BITS)) as usize;
                let count = 1 << (FAST_BITS - u32::from(length));
                fast[first..first + count].fill((value, length));
            }
            code += 1 << (32 - u32::from(length));
        }
        debug_assert_eq!(code, 1 << 32);
        Self { fast, codes }
    }

    pub fn read(&self, bits: &mut Bits) -> i32 {
        let window = bits.peek32();
        let (mut value, mut length) = self.fast[(window >> (32 - FAST_BITS)) as usize];
        if length == 0 {
            let index = self.codes.partition_point(|&(code, ..)| code <= window) - 1;
            (_, value, length) = self.codes[index];
        }
        bits.skip(usize::from(length));
        i32::from(value)
    }
}

#[cfg(test)]
mod tests {
    use super::super::tables;
    use super::*;

    #[test]
    fn bits_behind_the_end_are_zero_and_noticed() {
        let mut bits = Bits::new(&[0b1010_0101, 0xff]);
        assert_eq!(bits.read(4), 0b1010);
        assert_eq!(bits.read(12), 0x5ff);
        assert!(bits.check().is_ok());
        assert_eq!(bits.read(32), 0);
        assert!(bits.check().is_err());
        assert_eq!(bits.left(), 0);
    }

    #[test]
    fn every_code_is_read_back() {
        let mut books = tables::SPECTRUM.to_vec();
        books.extend([
            tables::SCALE_FACTOR,
            tables::ENVELOPE_FINE_TIME,
            tables::IID_FINE_FREQ,
        ]);
        for entries in books {
            let book = Book::new(entries);
            for &(code, value, length) in &book.codes {
                let data = code.to_be_bytes();
                let mut bits = Bits::new(&data);
                assert_eq!(book.read(&mut bits), i32::from(value));
                assert_eq!(bits.position(), usize::from(length));
            }
        }
    }
}
