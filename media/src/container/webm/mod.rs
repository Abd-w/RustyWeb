//! WebM and Matroska files.

use std::collections::{BTreeMap, VecDeque};
use std::io;

use super::input::Input;
use super::{Demuxer, MAX_PACKET, PREROLL, ParseError, bisect};
use crate::{Micros, Packet, Track};

pub mod elements;

use elements::{Block, BlockHeader, Cue, ElementHeader, Info, Lane, id};

/// The most bytes in one element that describes the file.
pub const MAX_HEADER: u64 = 64 << 20;

/// Without an index, a seek narrows the place down to this much and then reads forward.
const SEARCH_END: u64 = 1 << 20;

/// How much is read from the end of a file that does not tell its length.
const TAIL: u64 = 512 << 10;

/// How far a seek looks for a later keyframe than the one in the index. The player needs these bytes next anyway, and
/// they stay in memory.
const MAX_LOOK: u64 = 8 << 20;

#[derive(Clone, Copy, Debug)]
struct Cluster {
    position: u64,
    /// `None` until its timestamp was read.
    ticks: Option<i64>,
    /// `None` when its size is unknown.
    end: Option<u64>,
}

pub struct WebM {
    input: Input,
    tracks: Vec<Track>,
    lanes: Vec<Lane>,
    info: Info,
    segment_start: u64,
    segment_end: u64,
    /// The next element to read.
    position: u64,
    cluster: Option<Cluster>,
    /// Reading ran into something broken and looks for the next cluster.
    lost: bool,
    /// Frames of the last block that were not handed out yet.
    ready: VecDeque<Packet>,
    /// Where the index is, as long as it was not read.
    cues_position: Option<u64>,
    cues: Vec<Cue>,
    first_cluster: u64,
    /// The clusters seen so far with their times. Seeks without an index start from these.
    clusters: BTreeMap<u64, i64>,
    /// After a seek, what to leave out.
    skip: Vec<Skip>,
}

#[derive(Clone, Copy, Debug)]
enum Skip {
    Nothing,
    /// Blocks that start before this position in the file.
    BeforePosition(u64),
    /// Blocks before this time.
    BeforeTime(Micros),
    /// Blocks up to the first keyframe.
    BeforeKeyframe,
}

/// A block without its frames.
struct Glance {
    position: u64,
    track: u64,
    ticks: i64,
    keyframe: bool,
}

impl WebM {
    pub fn open(mut input: Input) -> io::Result<Self> {
        let mut position = 0;
        let mut segment = None;
        let mut info = Info::default();
        let mut lanes = Vec::new();
        let mut cues = Vec::new();
        let mut cues_position = None;
        let first_cluster = loop {
            let header = ElementHeader::parse(input.peek(position, ElementHeader::MAX)?)?;
            let Some(header) = header else {
                break position;
            };
            let body = position + header.header;
            if header.id == id::SEGMENT {
                let end = header.size.and_then(|size| body.checked_add(size));
                segment = Some((body, end.unwrap_or(u64::MAX)));
                position = body;
                continue;
            }
            if header.id == id::CLUSTER {
                break position;
            }
            let end = header.size.and_then(|size| body.checked_add(size));
            let (Some(size), Some(end)) = (header.size, end) else {
                return Err(ParseError::invalid("a WebM element without a size").into());
            };
            if matches!(header.id, id::INFO | id::TRACKS | id::SEEK_HEAD | id::CUES) {
                if size > MAX_HEADER {
                    return Err(ParseError::invalid("a WebM header is too large").into());
                }
                let bytes = input.get(body, size as usize)?;
                match header.id {
                    id::INFO => info = Info::parse(bytes),
                    id::TRACKS => lanes = elements::parse_tracks(bytes)?,
                    id::CUES => cues = elements::parse_cues(bytes),
                    _ => cues_position = cues_position.or(elements::cues_position(bytes)),
                }
            }
            position = end;
        };
        let (segment_start, segment_end) =
            segment.ok_or_else(|| ParseError::invalid("WebM without a segment"))?;
        if lanes.is_empty() {
            return Err(ParseError::invalid("WebM without tracks").into());
        }
        let mut this = Self {
            input,
            tracks: lanes.iter().map(|lane| Track::clone(&lane.track)).collect(),
            skip: vec![Skip::Nothing; lanes.len()],
            lanes,
            info,
            segment_start,
            segment_end,
            position: first_cluster,
            cluster: None,
            lost: false,
            ready: VecDeque::new(),
            cues_position: cues_position
                .filter(|_| cues.is_empty())
                .and_then(|offset| segment_start.checked_add(offset)),
            cues,
            first_cluster,
            clusters: BTreeMap::new(),
        };
        if this.info.duration.is_none() {
            match this.measure_duration() {
                Err(error) if error.kind() == io::ErrorKind::Interrupted => return Err(error),
                Err(error) => log::debug!("The end of a WebM file is broken: {error}"),
                Ok(()) => (),
            }
            this.start_at(first_cluster);
        }
        Ok(this)
    }

    /// Finds the length of a file that was written as a live stream, from its last cluster.
    fn measure_duration(&mut self) -> io::Result<()> {
        let Some(length) = self.input.len() else {
            return Ok(());
        };
        let start = length.saturating_sub(TAIL).max(self.first_cluster);
        self.input.keep_if_near(self.first_cluster);
        let Some(cluster) = self.find_cluster(start, length)? else {
            return Ok(());
        };
        self.start_at(cluster);
        let mut end = 0;
        while let Some(packet) = self.next_packet()? {
            end = end.max(packet.pts + packet.duration);
        }
        self.info.duration = (end > 0).then_some(end);
        Ok(())
    }

    /// Looks for a cluster that starts in this range.
    fn find_cluster(&mut self, from: u64, to: u64) -> io::Result<Option<u64>> {
        const STEP: usize = 64 << 10;
        let mut position = from;
        while position < to {
            let bytes = self.input.peek(position, STEP)?;
            if let Some(offset) = (0..bytes.len()).find(|&offset| starts_cluster(&bytes[offset..]))
            {
                let found = position + offset as u64;
                return Ok((found < to).then_some(found));
            }
            if bytes.len() < STEP {
                break;
            }
            // A cluster may start in the last bytes and go on behind them.
            position += (STEP - 32) as u64;
        }
        Ok(None)
    }

    fn start_at(&mut self, position: u64) {
        self.position = position;
        self.cluster = None;
        self.lost = false;
        self.ready.clear();
        self.input.keep_if_near(position);
        for lane in &mut self.lanes {
            lane.reset();
        }
        self.skip.fill(Skip::Nothing);
    }

    /// Goes on to the next block and leaves `self.position` there. Returns its header, or `None` at the end.
    fn next_block(&mut self) -> io::Result<Option<ElementHeader>> {
        loop {
            if self.lost {
                let Some(cluster) = self.find_cluster_slowly()? else {
                    return Ok(None);
                };
                self.position = cluster;
                self.cluster = None;
                self.lost = false;
            }
            if let Some(Cluster { end: Some(end), .. }) = self.cluster
                && self.position >= end
            {
                self.cluster = None;
            }
            if self.position >= self.segment_end {
                return Ok(None);
            }
            let bytes = self.input.peek(self.position, ElementHeader::MAX)?;
            let header = match ElementHeader::parse(bytes) {
                Ok(Some(header)) => header,
                Ok(None) => return Ok(None),
                Err(error) => {
                    log::debug!("{error} at {}", self.position);
                    self.lost = true;
                    continue;
                }
            };
            let body = self.position + header.header;
            let end = header.size.and_then(|size| body.checked_add(size));
            if let Some(cluster) = &mut self.cluster {
                match header.id {
                    id::TIMESTAMP if header.size.is_some_and(|size| size <= 8) => {
                        let bytes = self.input.get(body, header.size.unwrap_or(0) as usize);
                        let ticks = elements::unsigned(or_end(bytes)?.unwrap_or_default());
                        let ticks = i64::try_from(ticks).unwrap_or(0).min(i64::MAX / 4);
                        cluster.ticks = Some(ticks);
                        self.clusters.insert(cluster.position, ticks);
                    }
                    id::SIMPLE_BLOCK | id::BLOCK_GROUP => {
                        let inside = cluster.end.is_none_or(|limit| Some(limit) >= end);
                        if end.is_some()
                            && inside
                            && header.size.is_some_and(|size| size <= MAX_PACKET)
                        {
                            return Ok(Some(header));
                        }
                        self.lost = true;
                        continue;
                    }
                    id if elements::is_top_level(id) => {
                        self.cluster = None;
                        continue;
                    }
                    _ => (),
                }
            } else {
                match header.id {
                    id::CLUSTER => {
                        self.cluster = Some(Cluster {
                            position: self.position,
                            ticks: None,
                            end,
                        });
                        self.position = body;
                        continue;
                    }
                    // Another file starts behind this one.
                    id::EBML | id::SEGMENT => return Ok(None),
                    _ => (),
                }
            }
            match end {
                Some(end) => self.position = end,
                None => self.lost = true,
            }
        }
    }

    /// Like `find_cluster` from behind the current position, but an interruption keeps what was done.
    fn find_cluster_slowly(&mut self) -> io::Result<Option<u64>> {
        const STEP: u64 = 32 << 10;
        self.position += 1;
        loop {
            let end = self.position + STEP;
            match self.find_cluster(self.position, end) {
                Ok(None) if self.input.peek(end, 1)?.is_empty() => return Ok(None),
                Ok(None) => self.position = end,
                Ok(found) => return Ok(found),
                Err(error) => {
                    self.position -= 1;
                    return Err(error);
                }
            }
        }
    }

    /// Reads only as much of the next block as is needed for a seek, and goes on behind it.
    fn glance(&mut self) -> io::Result<Option<Glance>> {
        loop {
            let Some(header) = self.next_block()? else {
                return Ok(None);
            };
            let position = self.position;
            let body = position + header.header;
            let size = header.size.unwrap_or(0);
            let cluster_ticks = self.cluster.and_then(|cluster| cluster.ticks).unwrap_or(0);
            let parsed = if header.id == id::SIMPLE_BLOCK {
                let bytes = self.input.peek(body, BlockHeader::MAX.min(size as usize))?;
                BlockHeader::parse(&mut super::bytes::Bytes(bytes))
                    .map(|block| (block.flags & 0x80 != 0, block))
            } else {
                let Some(bytes) = or_end(self.input.get(body, size as usize))? else {
                    return Ok(None);
                };
                Block::parse(header.id, bytes).map(|block| (block.keyframe, block.header))
            };
            self.position = body + size;
            if let Ok((keyframe, block)) = parsed {
                return Ok(Some(Glance {
                    position,
                    track: block.track,
                    ticks: cluster_ticks + i64::from(block.ticks),
                    keyframe,
                }));
            }
        }
    }

    fn load_cues(&mut self) -> io::Result<()> {
        let Some(position) = self.cues_position else {
            return Ok(());
        };
        let header = ElementHeader::parse(self.input.peek(position, ElementHeader::MAX)?);
        if let Ok(Some(header)) = header
            && header.id == id::CUES
            && let Some(size) = header.size.filter(|&size| size <= MAX_HEADER)
        {
            let bytes = self.input.peek(position + header.header, size as usize)?;
            self.cues = elements::parse_cues(bytes);
        }
        self.cues_position = None;
        Ok(())
    }

    /// Finds a cluster that starts at or before `time` and before `limit`, close to them.
    fn cluster_before(&mut self, main: usize, time: Micros, limit: u64) -> io::Result<u64> {
        let number = u64::from(self.tracks[main].id);
        let own = self.cues.iter().any(|cue| cue.track == number);
        let cue = self
            .cues
            .iter()
            .rev()
            .filter(|cue| !own || cue.track == number)
            .find_map(|cue| {
                let position = self.segment_start.checked_add(cue.cluster)?;
                (position < limit && self.lanes[main].micros(&self.info, cue.ticks) <= time)
                    .then_some(position)
            });
        if let Some(position) = cue {
            if self.input.peek(position, 4)? == id::CLUSTER.to_be_bytes() {
                return Ok(position);
            }
            log::debug!("The index of a WebM file is wrong");
            self.cues.clear();
        } else if own {
            return Ok(self.first_cluster);
        }
        self.search_cluster(main, time, limit)
    }

    /// Does the same without an index.
    fn search_cluster(&mut self, main: usize, time: Micros, limit: u64) -> io::Result<u64> {
        let end = self.input.len().unwrap_or(0).min(limit);
        let mut low = (self.first_cluster, 0);
        let mut high = (end, self.info.duration.unwrap_or(0));
        for (&position, &ticks) in &self.clusters {
            let start = self.lanes[main].micros(&self.info, ticks);
            if position >= limit {
                break;
            } else if start <= time {
                low = (position, start);
            } else {
                high = (position, start);
                break;
            }
        }
        let (position, _) = bisect(low, high, time, SEARCH_END, |from, to| {
            self.input.keep_if_near(from);
            let Some(cluster) = self.find_cluster(from, to)? else {
                return Ok(None);
            };
            self.start_at(cluster);
            // A cluster tells its time before its first block.
            if self.next_block()?.is_none() {
                return Ok(None);
            }
            let ticks = self.cluster.and_then(|cluster| cluster.ticks);
            Ok(ticks.map(|ticks| (cluster, self.lanes[main].micros(&self.info, ticks))))
        })?;
        Ok(position)
    }

    /// Looks from the cluster at `start` for the last keyframe at or before `time`.
    fn find_keyframe(
        &mut self,
        main: usize,
        start: u64,
        time: Micros,
        limit: u64,
    ) -> io::Result<Option<(u64, Micros)>> {
        let number = u64::from(self.tracks[main].id);
        self.start_at(start);
        let mut found = None;
        while self.position < limit {
            let Some(block) = self.glance()? else {
                break;
            };
            let pts = self.lanes[main].micros(&self.info, block.ticks);
            let is_main = block.track == number;
            let is_key = block.keyframe || !self.tracks[main].codec.is_video();
            if is_main && is_key {
                if pts > time {
                    break;
                }
                found = Some((block.position, pts));
            }
            // Pictures may come a little before others that are shown earlier.
            if pts > time.saturating_add(1_000_000)
                || found.is_some() && self.position - start > MAX_LOOK
            {
                break;
            }
        }
        Ok(found)
    }
}

/// Whether a cluster starts here. Four bytes alone could be a coincidence, so its first child must fit too.
fn starts_cluster(bytes: &[u8]) -> bool {
    if !bytes.starts_with(&id::CLUSTER.to_be_bytes()) {
        return false;
    }
    let Ok(Some(cluster)) = ElementHeader::parse(bytes) else {
        return false;
    };
    let child = ElementHeader::parse(&bytes[cluster.header as usize..]);
    matches!(
        child,
        Ok(Some(ElementHeader {
            id: id::TIMESTAMP | id::CRC | id::VOID,
            ..
        }))
    )
}

/// The end of the file is not an error where reading can simply stop.
fn or_end(bytes: io::Result<&[u8]>) -> io::Result<Option<&[u8]>> {
    match bytes {
        Ok(bytes) => Ok(Some(bytes)),
        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => Ok(None),
        Err(error) => Err(error),
    }
}

impl Demuxer for WebM {
    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn duration(&self) -> Option<Micros> {
        self.info.duration
    }

    fn next_packet(&mut self) -> io::Result<Option<Packet>> {
        loop {
            if let Some(packet) = self.ready.pop_front() {
                return Ok(Some(packet));
            }
            let Some(header) = self.next_block()? else {
                return Ok(None);
            };
            self.input.keep_from(self.position);
            let body = self.position + header.header;
            let size = header.size.unwrap_or(0);
            let Some(bytes) = or_end(self.input.get(body, size as usize))? else {
                return Ok(None);
            };
            let position = std::mem::replace(&mut self.position, body + size);
            let block = match Block::parse(header.id, bytes) {
                Ok(block) => block,
                Err(error) => {
                    log::debug!("Skipping a WebM block: {error}");
                    continue;
                }
            };
            let index = self
                .lanes
                .iter()
                .position(|lane| u64::from(lane.track.id) == block.header.track);
            let Some(index) = index else {
                continue;
            };
            let lane = &mut self.lanes[index];
            let cluster_ticks = self.cluster.and_then(|cluster| cluster.ticks).unwrap_or(0);
            let ticks = cluster_ticks + i64::from(block.header.ticks);
            let wanted = match self.skip[index] {
                Skip::Nothing => true,
                Skip::BeforePosition(start) => position >= start,
                Skip::BeforeTime(start) => lane.micros(&self.info, ticks) >= start,
                Skip::BeforeKeyframe => block.keyframe,
            };
            if !wanted {
                continue;
            }
            self.skip[index] = Skip::Nothing;
            if let Err(error) = lane.packets(&self.info, ticks, &block, &mut self.ready) {
                log::debug!("Skipping a WebM block: {error}");
            }
        }
    }

    fn seek(&mut self, time: Micros) -> io::Result<Micros> {
        let time = time.clamp(0, i64::MAX / 4);
        match self.load_cues() {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => return Err(error),
            _ => self.cues_position = None,
        }
        let main = self
            .tracks
            .iter()
            .position(|track| track.codec.is_video())
            .unwrap_or(0);
        let video = self.tracks[main].codec.is_video();
        let goal = if video { time } else { time - PREROLL };
        let mut limit = u64::MAX;
        let mut before = goal;
        let mut step = 2_000_000;
        while limit > self.first_cluster {
            let start = self.cluster_before(main, before, limit)?;
            if let Some((position, found)) = self.find_keyframe(main, start, goal, limit)? {
                self.start_at(start);
                for (index, skip) in self.skip.iter_mut().enumerate() {
                    *skip = if index == main {
                        Skip::BeforePosition(position)
                    } else if self.tracks[index].codec.is_video() {
                        Skip::BeforeKeyframe
                    } else {
                        Skip::BeforeTime(found - PREROLL)
                    };
                }
                return Ok(found.max(0));
            }
            // No keyframe there, so go back further, and faster each time.
            limit = start;
            before = before.saturating_sub(step);
            step = step.saturating_mul(2);
        }
        self.start_at(self.first_cluster);
        let mut passed = VecDeque::new();
        let mut found = 0;
        while let Some(packet) = self.next_packet()? {
            let is_main = packet.track == self.tracks[main].id;
            if is_main {
                found = packet.pts.max(0);
            }
            passed.push_back(packet);
            if is_main || passed.len() > 1000 {
                break;
            }
        }
        passed.append(&mut self.ready);
        self.ready = passed;
        Ok(found)
    }
}
