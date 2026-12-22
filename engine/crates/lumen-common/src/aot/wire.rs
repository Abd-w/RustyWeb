//! Byte writer and bounds-checked reader for AOT payloads: LEB128 integers, zigzag signed
//! integers, little-endian floats and length-prefixed byte strings.

use super::read_varint;

#[derive(Default, Debug, Clone)]
pub struct Writer {
    pub bytes: Vec<u8>,
}

impl Writer {
    pub fn new() -> Writer {
        Writer::default()
    }

    pub fn u8(&mut self, v: u8) {
        self.bytes.push(v);
    }

    pub fn bool(&mut self, v: bool) {
        self.bytes.push(v as u8);
    }

    pub fn uv(&mut self, mut v: u64) {
        loop {
            let b = (v & 127) as u8;
            v >>= 7;
            if v == 0 {
                self.bytes.push(b);
                return;
            }
            self.bytes.push(b | 128);
        }
    }

    pub fn usize(&mut self, v: usize) {
        self.uv(v as u64);
    }

    pub fn iv(&mut self, v: i64) {
        self.uv(((v << 1) ^ (v >> 63)) as u64);
    }

    pub fn f64(&mut self, v: f64) {
        self.bytes.extend_from_slice(&v.to_bits().to_le_bytes());
    }

    pub fn u32_le(&mut self, v: u32) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    pub fn u64_le(&mut self, v: u64) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    pub fn bytes(&mut self, b: &[u8]) {
        self.usize(b.len());
        self.bytes.extend_from_slice(b);
    }

    pub fn str(&mut self, s: &str) {
        self.bytes(s.as_bytes());
    }

    pub fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

pub type Result<T> = core::result::Result<T, &'static str>;

impl<'a> Reader<'a> {
    pub fn new(bytes: &'a [u8]) -> Reader<'a> {
        Reader { bytes, pos: 0 }
    }

    pub fn is_empty(&self) -> bool {
        self.pos == self.bytes.len()
    }

    pub fn u8(&mut self) -> Result<u8> {
        let b = *self.bytes.get(self.pos).ok_or("truncated payload")?;
        self.pos += 1;
        Ok(b)
    }

    pub fn bool(&mut self) -> Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err("invalid boolean"),
        }
    }

    pub fn uv(&mut self) -> Result<u64> {
        read_varint(self.bytes, &mut self.pos)
    }

    pub fn usize(&mut self) -> Result<usize> {
        usize::try_from(self.uv()?).map_err(|_| "integer out of range")
    }

    /// A count of items that each take at least one byte: rejects counts past the payload, so a
    /// corrupt count cannot reserve unbounded memory.
    pub fn count(&mut self) -> Result<usize> {
        let n = self.usize()?;
        if n > self.bytes.len() - self.pos {
            return Err("count exceeds payload");
        }
        Ok(n)
    }

    pub fn u32(&mut self) -> Result<u32> {
        u32::try_from(self.uv()?).map_err(|_| "integer out of range")
    }

    pub fn iv(&mut self) -> Result<i64> {
        let u = self.uv()?;
        Ok(((u >> 1) as i64) ^ -((u & 1) as i64))
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.bytes.len()).ok_or("truncated payload")?;
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    pub fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(u64::from_le_bytes(self.take(8)?.try_into().unwrap())))
    }

    pub fn u32_le(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    pub fn u64_le(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    pub fn bytes(&mut self) -> Result<&'a [u8]> {
        let n = self.usize()?;
        self.take(n)
    }

    pub fn str(&mut self) -> Result<&'a str> {
        core::str::from_utf8(self.bytes()?).map_err(|_| "invalid UTF-8")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let mut w = Writer::new();
        w.uv(300);
        w.iv(-5);
        w.iv(i64::MIN);
        w.f64(-1.5);
        w.str("héllo");
        w.bool(true);
        let b = w.finish();
        let mut r = Reader::new(&b);
        assert_eq!(r.uv(), Ok(300));
        assert_eq!(r.iv(), Ok(-5));
        assert_eq!(r.iv(), Ok(i64::MIN));
        assert_eq!(r.f64(), Ok(-1.5));
        assert_eq!(r.str(), Ok("héllo"));
        assert_eq!(r.bool(), Ok(true));
        assert!(r.is_empty());
        assert!(r.u8().is_err());
        assert!(Reader::new(&[5, 1]).bytes().is_err());
    }
}
