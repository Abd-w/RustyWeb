//! The sample tables of plain MP4 files.
//!
//! They stay in memory as they are in the file, and a cursor walks through them. That needs no time to unpack when a
//! long video is opened, and a file that claims billions of samples costs nothing.

use crate::container::bytes::table_u32;

/// One packet, before its data is read.
#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub position: u64,
    pub size: u32,
    /// Times are in the timescale of the track, before the edit list.
    pub dts: i64,
    /// What to add to `dts` for the time to show it.
    pub offset: i32,
    pub duration: u32,
    pub keyframe: bool,
    /// Which sample description it needs, counted from 0.
    pub description: u32,
}

impl Sample {
    pub fn pts(&self) -> i64 {
        self.dts.saturating_add(self.offset.into())
    }
}

/// The bodies of the table boxes, without version and flags.
pub struct Tables {
    pub times: Vec<u8>,
    pub offsets: Vec<u8>,
    pub chunks: Vec<u8>,
    pub chunk_positions: Vec<u8>,
    pub wide_positions: bool,
    pub sizes: Vec<u8>,
    pub compact_sizes: bool,
    /// `None` when every sample is a keyframe.
    pub keyframes: Option<Vec<u8>>,
    /// For uncompressed sound, the bytes of a frame. Each frame is usually a sample, so they are read many at once.
    pub pcm_frame: u32,
    pub max_samples: u32,
}

pub struct SampleTable {
    tables: Tables,
    sample_count: u32,
    chunk_count: u32,
    /// The size of every sample, or 0 when there is a table of sizes.
    constant_size: u32,
    /// The bits of each entry in the table of sizes.
    size_bits: u32,
}

/// How many frames of uncompressed sound make a packet: about 20 ms.
pub const PCM_FRAMES: u32 = 1024;

/// A walk through runs of equal values: pairs of a count and a value.
#[derive(Clone, Copy, Debug, Default)]
struct Run {
    next_entry: usize,
    left: u32,
    value: u32,
}

impl Run {
    /// Makes `value` that of the current sample. After the end of the table the last value goes on.
    fn settle(&mut self, table: &[u8]) {
        while self.left == 0 {
            let entry = 1 + 2 * self.next_entry;
            let (Some(count), Some(value)) = (table_u32(table, entry), table_u32(table, entry + 1))
            else {
                self.left = u32::MAX;
                return;
            };
            self.next_entry += 1;
            self.left = count;
            self.value = value;
        }
    }

    fn advance(&mut self, table: &[u8], count: u32) {
        self.left = self.left.saturating_sub(count);
        self.settle(table);
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Cursor {
    /// The number of the sample, from 0.
    index: u32,
    dts: i64,
    time: Run,
    offset: Run,
    chunk: u32,
    /// How many samples of the chunk are left, with the current one.
    chunk_left: u32,
    /// The entry of the chunk table that describes the current chunk.
    chunk_entry: usize,
    position: u64,
    next_keyframe: usize,
}

impl SampleTable {
    pub fn new(mut tables: Tables) -> Self {
        // Boxes may be longer than their tables.
        let position_size = if tables.wide_positions { 8 } else { 4 };
        cut(&mut tables.times, 8);
        cut(&mut tables.offsets, 8);
        cut(&mut tables.chunks, 12);
        cut(&mut tables.chunk_positions, position_size);
        if let Some(keyframes) = &mut tables.keyframes {
            cut(keyframes, 4);
        }
        let first = table_u32(&tables.sizes, 0).unwrap_or(0);
        // Some writers put many frames into each sample, and then this is a table like any other.
        let frame_by_frame = (1..=tables.pcm_frame).contains(&first)
            && !tables.compact_sizes
            && table_u32(&tables.times, 2) == Some(1);
        if !frame_by_frame {
            tables.pcm_frame = 0;
        }
        let count = table_u32(&tables.sizes, 1).unwrap_or(0);
        let (mut constant_size, size_bits) = if tables.compact_sizes {
            (0, first & 0xff)
        } else {
            (first, 32)
        };
        let mut sample_count = count.min(tables.max_samples);
        if tables.pcm_frame > 0 {
            // The size in the file is often wrong for these.
            constant_size = tables.pcm_frame;
        } else if constant_size == 0 {
            let bits = tables.sizes.len().saturating_sub(8) as u64 * 8;
            let entries = bits.checked_div(size_bits.into()).unwrap_or(0);
            sample_count = sample_count.min(entries.try_into().unwrap_or(u32::MAX));
        }
        let chunk_count = (tables.chunk_positions.len().saturating_sub(4) / position_size)
            .try_into()
            .unwrap_or(u32::MAX);
        Self {
            tables,
            sample_count,
            chunk_count,
            constant_size,
            size_bits,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.sample_count == 0 || self.chunk_count == 0
    }

    pub fn start(&self) -> Cursor {
        let mut cursor = Cursor {
            index: 0,
            dts: 0,
            time: Run::default(),
            offset: Run::default(),
            chunk: 0,
            chunk_left: 0,
            chunk_entry: 0,
            position: 0,
            next_keyframe: 0,
        };
        cursor.time.settle(&self.tables.times);
        cursor.offset.settle(&self.tables.offsets);
        self.enter_chunk(&mut cursor);
        cursor
    }

    /// The end of the last sample.
    pub fn end_time(&self) -> i64 {
        let mut run = Run::default();
        let mut left = self.sample_count;
        let mut time = 0i64;
        while left > 0 {
            run.settle(&self.tables.times);
            let count = run.left.min(left);
            time = time.saturating_add(i64::from(count) * i64::from(duration(run.value)));
            left -= count;
            run.left -= count;
        }
        time
    }

    /// How far samples are shown before their decoding time at most, which only newer versions of the format allow.
    pub fn largest_lead(&self) -> i64 {
        (0..self.tables.offsets.len() / 8)
            .filter_map(|entry| table_u32(&self.tables.offsets, 2 + 2 * entry))
            .map(|offset| -i64::from(offset as i32))
            .max()
            .unwrap_or(0)
            .max(0)
    }

    pub fn peek(&self, cursor: &Cursor) -> Option<Sample> {
        if cursor.index >= self.sample_count || cursor.chunk >= self.chunk_count {
            return None;
        }
        let frames = self.step(cursor);
        let keyframe = match &self.tables.keyframes {
            None => true,
            Some(keyframes) => {
                let next = table_u32(keyframes, 1 + cursor.next_keyframe);
                // Decoding must start somewhere, also when the table is empty.
                next == Some(cursor.index + 1) || cursor.index == 0
            }
        };
        Some(Sample {
            position: cursor.position,
            size: self.size(cursor.index)? * frames,
            dts: cursor.dts,
            // Files with negative offsets exist in either version of the box.
            offset: cursor.offset.value as i32,
            duration: duration(cursor.time.value).saturating_mul(frames),
            keyframe,
            description: table_u32(&self.tables.chunks, 3 * cursor.chunk_entry + 3)
                .unwrap_or(1)
                .saturating_sub(1),
        })
    }

    pub fn advance(&self, cursor: &mut Cursor) {
        let frames = self.step(cursor);
        let size = self.size(cursor.index).unwrap_or(0) * frames;
        cursor.position = cursor.position.saturating_add(size.into());
        cursor.dts = cursor
            .dts
            .saturating_add(i64::from(duration(cursor.time.value)) * i64::from(frames));
        cursor.index += frames;
        cursor.time.advance(&self.tables.times, frames);
        cursor.offset.advance(&self.tables.offsets, frames);
        if let Some(keyframes) = &self.tables.keyframes {
            while table_u32(keyframes, 1 + cursor.next_keyframe)
                .is_some_and(|number| number <= cursor.index)
            {
                cursor.next_keyframe += 1;
            }
        }
        cursor.chunk_left = cursor.chunk_left.saturating_sub(frames);
        if cursor.chunk_left == 0 {
            cursor.chunk += 1;
            self.enter_chunk(cursor);
        }
    }

    /// How many samples of the file the cursor takes as one.
    fn step(&self, cursor: &Cursor) -> u32 {
        if self.tables.pcm_frame == 0 {
            return 1;
        }
        PCM_FRAMES
            .min(cursor.chunk_left)
            .min(cursor.time.left)
            .min(self.sample_count.saturating_sub(cursor.index))
            .max(1)
    }

    /// Stands the cursor at the first sample of `cursor.chunk`, or of the next chunk that has any.
    fn enter_chunk(&self, cursor: &mut Cursor) {
        while cursor.chunk < self.chunk_count {
            // Entries tell the first chunk that they are for, counted from 1.
            while table_u32(&self.tables.chunks, 3 * cursor.chunk_entry + 4)
                .is_some_and(|first| first <= cursor.chunk + 1)
            {
                cursor.chunk_entry += 1;
            }
            cursor.chunk_left =
                table_u32(&self.tables.chunks, 3 * cursor.chunk_entry + 2).unwrap_or(0);
            if cursor.chunk_left > 0 {
                let chunk = cursor.chunk as usize;
                let positions = &self.tables.chunk_positions;
                cursor.position = if self.tables.wide_positions {
                    let high = table_u32(positions, 1 + 2 * chunk).unwrap_or(0);
                    let low = table_u32(positions, 2 + 2 * chunk).unwrap_or(0);
                    u64::from(high) << 32 | u64::from(low)
                } else {
                    table_u32(positions, 1 + chunk).unwrap_or(0).into()
                };
                return;
            }
            cursor.chunk += 1;
        }
    }

    fn size(&self, index: u32) -> Option<u32> {
        if self.constant_size != 0 {
            return Some(self.constant_size);
        }
        let sizes = &self.tables.sizes;
        let index = index as usize;
        match self.size_bits {
            32 => table_u32(sizes, 2 + index),
            16 => {
                let start = 8 + 2 * index;
                let bytes = sizes.get(start..start + 2)?;
                Some(u16::from_be_bytes([bytes[0], bytes[1]]).into())
            }
            8 => sizes.get(8 + index).map(|&size| size.into()),
            4 => {
                let byte = sizes.get(8 + index / 2)?;
                Some(u32::from(if index.is_multiple_of(2) {
                    byte >> 4
                } else {
                    byte & 15
                }))
            }
            _ => None,
        }
    }
}

/// Some writers store small negative durations. Time must not run backwards.
fn duration(delta: u32) -> u32 {
    if delta > i32::MAX as u32 { 1 } else { delta }
}

/// Removes what is behind the entries of a table, which starts with their number.
fn cut(table: &mut Vec<u8>, entry_size: usize) {
    let count = table_u32(table, 0).unwrap_or(0) as usize;
    table.truncate(count.saturating_mul(entry_size).saturating_add(4));
}
