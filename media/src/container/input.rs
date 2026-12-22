//! Random access to a source where a jump is expensive, because it is a new HTTP request.

use std::io::{self, SeekFrom};

use super::Source;

const CHUNK: usize = 64 << 10;

/// Reading over this many unwanted bytes is about as fast as a new request.
const READ_THROUGH: u64 = 256 << 10;

/// How much is kept in memory so that tracks that are stored far from each other do not need a jump each time that the
/// reader changes between them.
pub(super) const MAX_KEEP: u64 = 16 << 20;

/// One window of the file that is in memory. An error never loses what was read before it, so every call can simply be
/// repeated.
pub(super) struct Input {
    source: Box<dyn Source>,
    /// Where the source stands, or `None` after a failed seek.
    source_position: Option<u64>,
    window: Vec<u8>,
    window_start: u64,
    keep_from: u64,
    /// How much may be read over to keep the bytes from `keep_from` on.
    read_through: u64,
    chunk: Box<[u8]>,
}

impl Input {
    pub fn new(source: Box<dyn Source>) -> Self {
        Self {
            source,
            source_position: Some(0),
            window: Vec::new(),
            window_start: 0,
            keep_from: u64::MAX,
            read_through: READ_THROUGH,
            chunk: vec![0; CHUNK].into(),
        }
    }

    /// The length of the file, if it is known.
    pub fn len(&self) -> Option<u64> {
        self.source.len()
    }

    /// Tells that the bytes from here on will still be needed when a later part is read. They stay in memory as long
    /// as that does not take too much, and what is between them and the later part is read as well.
    pub fn keep_from(&mut self, position: u64) {
        self.keep_from = position;
        self.read_through = MAX_KEEP;
    }

    /// For a look at something further on, after which reading may go back to this position. The bytes from there on
    /// stay in memory only when that costs little, so that going there and back needs no jump.
    pub fn keep_if_near(&mut self, position: u64) {
        self.keep_from = position;
        self.read_through = READ_THROUGH;
    }

    /// The bytes at `position`. Fails with `UnexpectedEof` when the file ends before them.
    pub fn get(&mut self, position: u64, count: usize) -> io::Result<&[u8]> {
        let bytes = self.peek(position, count)?;
        if bytes.len() < count {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        Ok(bytes)
    }

    /// Like `get`, but gives fewer bytes at the end of the file.
    pub fn peek(&mut self, position: u64, count: usize) -> io::Result<&[u8]> {
        let end = position
            .checked_add(count as u64)
            .ok_or(io::ErrorKind::UnexpectedEof)?;
        self.fill(position, end)?;
        let available = self.buffered(position);
        Ok(&available[..available.len().min(count)])
    }

    /// Everything in memory from `position` on.
    pub fn buffered(&self, position: u64) -> &[u8] {
        position
            .checked_sub(self.window_start)
            .and_then(|start| self.window.get(usize::try_from(start).ok()?..))
            .unwrap_or_default()
    }

    fn window_end(&self) -> u64 {
        self.window_start + self.window.len() as u64
    }

    fn fill(&mut self, position: u64, end: u64) -> io::Result<()> {
        let length = self.source.len().unwrap_or(i64::MAX as u64);
        let end = end.min(length);
        if position >= end || position >= self.window_start && end <= self.window_end() {
            return Ok(());
        }
        let near = |from: u64| end - from <= MAX_KEEP;
        let mut from = position.min(self.keep_from);
        if !near(from) || position.saturating_sub(self.window_end()) > self.read_through {
            from = position;
        }
        if from < self.window_start && position >= self.window_start {
            // What is missing was dropped before. Going back for it would read everything after it twice.
            from = if near(self.window_start) {
                self.window_start
            } else {
                position
            };
        }
        if from < self.window_start || from > self.window_end().saturating_add(READ_THROUGH) {
            self.window.clear();
            self.window_start = from;
        }
        while self.window_end() < end {
            self.drop_before(from);
            let window_end = self.window_end();
            if self.source_position != Some(window_end) {
                self.source_position = None;
                self.source.seek(SeekFrom::Start(window_end))?;
                self.source_position = Some(window_end);
            }
            let count = self.source.read(&mut self.chunk)?.min(CHUNK);
            if count == 0 {
                break;
            }
            self.window.extend_from_slice(&self.chunk[..count]);
            self.source_position = Some(window_end + count as u64);
        }
        Ok(())
    }

    fn drop_before(&mut self, position: u64) {
        let unwanted = position
            .saturating_sub(self.window_start)
            .min(self.window.len() as u64) as usize;
        // Moving the rest to the front only when it is the smaller part keeps this linear in the bytes read.
        if unwanted == self.window.len() || unwanted >= CHUNK && unwanted >= self.window.len() / 2 {
            self.window.drain(..unwanted);
            self.window_start += unwanted as u64;
        }
    }
}
