//! MP4, MOV and M4A files, plain and fragmented.

use std::collections::{BTreeMap, VecDeque};
use std::io;
use std::sync::Arc;

use super::input::{Input, MAX_KEEP};
use super::{Demuxer, MAX_PACKET, PREROLL, ParseError, Rising, bisect};
use crate::{Micros, Packet, Track};

pub mod boxes;
mod table;

use boxes::{BoxHeader, Movie};
pub use table::Sample;

/// The index of a day of video fits in this.
pub const MAX_MOOV: u64 = 256 << 20;
pub const MAX_MOOF: u64 = 64 << 20;
const MAX_INDEX: u64 = 64 << 20;

/// Without an index, a seek narrows the place down to this much and then reads forward.
const SEARCH_END: u64 = 1 << 20;

/// How much is read from the end of a fragmented file without an index, to find how long it is. The last fragment is
/// often short.
const TAIL: u64 = 512 << 10;

/// Tracks may run apart by this much before the reader jumps back in the file.
const MAX_LEAD: Micros = 1_000_000;

pub fn looks_like_mp4(start: &[u8]) -> bool {
    matches!(
        start.get(4..8),
        Some(
            b"ftyp"
                | b"moov"
                | b"mdat"
                | b"free"
                | b"skip"
                | b"wide"
                | b"pnot"
                | b"styp"
                | b"moof"
                | b"sidx"
                | b"uuid"
        )
    )
}

/// Where reading stands within one track.
struct Lane {
    /// The place in the sample table, or `None` behind its end.
    cursor: Option<table::Cursor>,
    /// Samples of the fragments that were read already.
    queue: VecDeque<Sample>,
    /// How many of them are not from the newest fragment.
    older: usize,
    /// The end of the last fragment, for the next one if it does not tell its time.
    next_time: i64,
    /// How far samples are shown before their decoding time at most. Decoding times are moved by it.
    lead: i64,
    /// When the last packet ended.
    end: Option<Micros>,
    rising: Rising,
    description: u32,
}

pub struct Mp4 {
    input: Input,
    movie: Movie,
    tracks: Vec<Track>,
    lanes: Vec<Lane>,
    duration: Option<Micros>,
    /// Where the last sample ended.
    last_read: u64,
    /// The next box to look at for fragments. `None` when there are no more.
    scan: Option<u64>,
    first_scan: Option<u64>,
    /// The known fragments, by position, and the time at which each starts.
    fragments: BTreeMap<u64, Micros>,
    /// Whether these come from an index, so that there is no need to search for more.
    indexed: bool,
    /// Whether every fragment so far told its time.
    timed: bool,
}

impl Mp4 {
    pub fn open(mut input: Input) -> io::Result<Self> {
        let mut position = 0;
        let mut movie = None;
        let mut index = Vec::new();
        let mut index_end = None;
        loop {
            // Samples often start near the front, also when the index is at the end.
            input.keep_if_near(0);
            let header = match BoxHeader::parse(input.peek(position, 16)?) {
                Ok(Some(header)) => header,
                // Rubbish after the movie does no harm.
                _ if movie.is_some() => break,
                Ok(None) => return Err(ParseError::invalid("MP4 without a moov box").into()),
                Err(error) => return Err(error.into()),
            };
            if movie.is_some() && matches!(&header.kind, b"moof" | b"mdat") {
                break;
            }
            let end = header.size.and_then(|size| position.checked_add(size));
            let body = position + header.header;
            let read_body = |input: &mut Input, limit: u64| {
                let end = end.or(input.len()).ok_or(io::ErrorKind::UnexpectedEof)?;
                let size = end.saturating_sub(body);
                if size > limit {
                    return Err(ParseError::invalid("an MP4 index is too large").into());
                }
                input.get(body, size as usize).map(<[u8]>::to_vec)
            };
            match &header.kind {
                b"moov" if movie.is_none() => {
                    let parsed = boxes::parse_moov(&read_body(&mut input, MAX_MOOV)?)?;
                    let fragmented = parsed.fragmented;
                    movie = Some(parsed);
                    if !fragmented {
                        break;
                    }
                }
                b"sidx" if end.is_some() => {
                    let body = read_body(&mut input, MAX_INDEX)?;
                    let sidx = boxes::parse_sidx(&body, end.unwrap_or(0))?;
                    // An index may also be for just the next segment. That one is no help.
                    let whole = input.len().is_none_or(|length| sidx.end_position >= length)
                        || sidx.references.len() > 1;
                    if whole {
                        index_end = index_end.max(Some(sidx.end_time));
                        index.extend(sidx.references);
                    }
                }
                b"moof" => {
                    return Err(ParseError::invalid("MP4 fragments without a moov box").into());
                }
                _ => (),
            }
            match end {
                Some(end) => position = end,
                None if movie.is_some() => break,
                None => return Err(ParseError::invalid("MP4 without a moov box").into()),
            }
        }
        let movie = movie.ok_or_else(|| ParseError::invalid("MP4 without a moov box"))?;
        let scan = movie.fragmented.then_some(position);
        let mut this = Self {
            input,
            tracks: movie
                .tracks
                .iter()
                .map(|track| Track::clone(&track.track))
                .collect(),
            lanes: movie
                .tracks
                .iter()
                .map(|track| Lane {
                    cursor: None,
                    queue: VecDeque::new(),
                    older: 0,
                    next_time: 0,
                    lead: track.table.largest_lead(),
                    end: None,
                    rising: Rising::default(),
                    description: track
                        .descriptions
                        .iter()
                        .position(Option::is_some)
                        .unwrap_or(0) as u32,
                })
                .collect(),
            duration: movie.duration,
            movie,
            last_read: 0,
            scan,
            first_scan: scan,
            fragments: index
                .into_iter()
                .map(|reference| (reference.position, reference.time))
                .collect(),
            indexed: false,
            timed: true,
        };
        this.indexed = !this.fragments.is_empty();
        if scan.is_some() && this.duration.is_none() {
            this.duration = index_end.filter(|&end| end > 0);
        }
        if scan.is_some() && (this.duration.is_none() || this.fragments.is_empty()) {
            match this.read_last_index() {
                Err(error) if error.kind() == io::ErrorKind::Interrupted => return Err(error),
                Err(error) => log::debug!("Reading an mfra box failed: {error}"),
                Ok(()) => (),
            }
        }
        this.seek_tables(0);
        Ok(this)
    }

    /// Reads the index that some writers put at the end of a fragmented file.
    fn read_last_index(&mut self) -> io::Result<()> {
        let Some(length) = self.input.len() else {
            return Ok(());
        };
        // The end of the file is read in one piece, because each step back in it would be a request of its own.
        let start = length.saturating_sub(TAIL);
        self.input.keep_if_near(self.first_scan.unwrap_or(0));
        let tail = self.input.get(start, (length - start) as usize)?;
        let mut last = last_moof(tail).map(|offset| start + offset as u64);
        if let Some(mfro) = tail.len().checked_sub(16).map(|mfro| &tail[mfro..])
            && mfro[4..8] == *b"mfro"
        {
            let size = u32::from_be_bytes([mfro[12], mfro[13], mfro[14], mfro[15]]).into();
            if !(8..=MAX_INDEX.min(length)).contains(&size) {
                return Ok(());
            }
            let mfra = self.input.get(length - size, size as usize)?;
            if mfra[4..8] != *b"mfra" {
                return Ok(());
            }
            let references = boxes::parse_mfra(&mfra[8..], &self.movie);
            self.fragments.extend(
                references
                    .into_iter()
                    .filter(|reference| reference.position < length)
                    .map(|reference| (reference.position, reference.time)),
            );
            self.indexed = !self.fragments.is_empty();
            let indexed = self
                .fragments
                .last_key_value()
                .map(|(&position, _)| position);
            last = last.max(indexed);
        }
        if let Some(last) = last.filter(|&last| Some(last) >= self.first_scan)
            && self.duration.is_none()
        {
            self.start_reading_at(last);
            while self.read_fragment()?.is_some() {}
            if !self.timed && !self.indexed {
                // Without the fragments before, there is no telling when this one is.
                self.fragments.clear();
                return Ok(());
            }
            let movie = &self.movie;
            let end = self
                .lanes
                .iter()
                .zip(&movie.tracks)
                .filter(|(lane, _)| !lane.queue.is_empty())
                .map(|(lane, track)| track.micros(lane.next_time))
                .max();
            self.duration = end.filter(|&end| end > 0);
        }
        Ok(())
    }

    /// The next sample of a track, as far as the file was read.
    fn peek(&self, track: usize) -> Option<Sample> {
        let lane = &self.lanes[track];
        match &lane.cursor {
            Some(cursor) => self.peek_table(track, cursor),
            None => lane.queue.front().copied(),
        }
    }

    fn peek_table(&self, track: usize, cursor: &table::Cursor) -> Option<Sample> {
        let track = &self.movie.tracks[track];
        let sample = track.table.peek(cursor)?;
        match track.edit.media_end {
            Some(end) if sample.dts >= end => None,
            _ => Some(sample),
        }
    }

    fn advance(&mut self, track: usize) {
        let lane = &mut self.lanes[track];
        match &mut lane.cursor {
            Some(cursor) => {
                self.movie.tracks[track].table.advance(cursor);
                self.leave_table_at_end(track);
            }
            None => {
                lane.queue.pop_front();
                lane.older = lane.older.saturating_sub(1);
            }
        }
    }

    fn leave_table_at_end(&mut self, track: usize) {
        if let Some(cursor) = &self.lanes[track].cursor
            && self.peek_table(track, cursor).is_none()
        {
            self.lanes[track].cursor = None;
        }
    }

    /// Skips samples that have no data or that no decoder can be set up for.
    fn skip_useless(&mut self) {
        for track in 0..self.lanes.len() {
            while let Some(sample) = self.peek(track) {
                let descriptions = &self.movie.tracks[track].descriptions;
                let playable = descriptions
                    .get(sample.description as usize)
                    .is_none_or(Option::is_some);
                if playable && sample.size > 0 {
                    break;
                }
                self.advance(track);
            }
        }
    }

    /// Chooses the track to go on with: the next one in the file, unless that lets another one fall behind too far.
    /// After a jump back for that other one, it goes on there until that track is ahead by as much. So tracks that are
    /// not interleaved at all need only one jump for each second.
    fn choose(&self) -> Option<(usize, Sample, Micros)> {
        let next: Vec<_> = (0..self.lanes.len())
            .filter_map(|track| {
                let sample = self.peek(track)?;
                Some((track, sample, self.movie.tracks[track].micros(sample.dts)))
            })
            .collect();
        let latest = next.iter().map(|&(.., time)| time).min()? + MAX_LEAD;
        next.into_iter()
            .filter(|&(.., time)| time <= latest)
            .min_by_key(|(_, sample, _)| (sample.position < self.last_read, sample.position))
    }

    /// Whether the next fragment may have packets that should come before this one. That is so when each fragment is
    /// for one track.
    fn should_look_ahead(&self, track: usize, time: Micros, lowest: u64) -> bool {
        let lane = &self.lanes[track];
        lane.cursor.is_none()
            && lane.older == 0
            && self
                .scan
                .is_some_and(|scan| scan.saturating_sub(lowest) <= MAX_KEEP)
            && (0..self.lanes.len()).any(|other| {
                self.peek(other).is_none()
                    && self.lanes[other]
                        .end
                        .is_some_and(|end| time - end > MAX_LEAD)
            })
    }

    fn lowest_position(&self) -> u64 {
        (0..self.lanes.len())
            .filter_map(|track| Some(self.peek(track)?.position))
            .min()
            .unwrap_or(u64::MAX)
    }

    /// Skips boxes without samples as soon as their headers are in memory. When all samples of a fragment are used up,
    /// the header of its `mdat` box is not in memory anymore, and reading it then would need a jump back.
    fn pass_buffered_boxes(&mut self) {
        while let Some(position) = self.scan
            && let Ok(Some(header)) = BoxHeader::parse(self.input.buffered(position))
            && header.kind != *b"moof"
            && let Some(end) = header.size.and_then(|size| position.checked_add(size))
        {
            self.scan = Some(end);
        }
    }

    /// Goes on to the next `moof` box and puts its samples into the queues. Returns where it is, or `None` at the end.
    fn read_fragment(&mut self) -> io::Result<Option<u64>> {
        while let Some(position) = self.scan {
            let header = match BoxHeader::parse(self.input.peek(position, 16)?) {
                Ok(Some(header)) => header,
                _ => break,
            };
            let Some((size, end)) = header
                .size
                .and_then(|size| Some((size, position.checked_add(size)?)))
            else {
                break;
            };
            if header.kind != *b"moof" {
                self.scan = Some(end);
                continue;
            }
            if size > MAX_MOOF {
                return Err(ParseError::invalid("an MP4 fragment has too many samples").into());
            }
            let moof = match self.input.get(position, size as usize) {
                Ok(moof) => &moof[header.header as usize..],
                Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => break,
                Err(error) => return Err(error),
            };
            let times: Vec<i64> = self.lanes.iter().map(|lane| lane.next_time).collect();
            let runs = boxes::parse_moof(moof, position, end, &self.movie, &times, true)?;
            for lane in &mut self.lanes {
                lane.older = lane.queue.len();
            }
            let mut start: Option<Micros> = None;
            for run in runs {
                let lane = &mut self.lanes[run.track];
                lane.next_time = run.end_time;
                self.timed &= run.timed;
                for sample in &run.samples {
                    lane.lead = lane.lead.max(-i64::from(sample.offset));
                }
                if let Some(first) = run.samples.first() {
                    let time = self.movie.tracks[run.track].micros(first.pts());
                    start = Some(start.map_or(time, |start| start.min(time)));
                }
                lane.queue.extend(run.samples);
            }
            if let Some(start) = start {
                self.fragments.entry(position).or_insert(start);
            }
            self.scan = Some(end);
            return Ok(Some(position));
        }
        self.scan = None;
        Ok(None)
    }

    /// The track that decides where a seek ends.
    fn main_track(&self) -> usize {
        self.tracks
            .iter()
            .position(|track| track.codec.is_video())
            .unwrap_or(0)
    }

    fn preroll(&self, track: usize) -> Micros {
        if self.tracks[track].codec.is_video() {
            0
        } else {
            PREROLL
        }
    }

    /// Finds the last keyframe at or before `time` in the sample table, or else the first sample.
    fn find_in_table(&self, track: usize, time: Micros) -> table::Cursor {
        let movie_track = &self.movie.tracks[track];
        let mut cursor = movie_track.table.start();
        let mut found = cursor;
        let length = self.input.len().unwrap_or(u64::MAX);
        while let Some(sample) = self.peek_table(track, &cursor) {
            if sample.position.saturating_add(sample.size.into()) > length {
                // The file is cut off here.
                break;
            }
            if movie_track.micros(sample.dts.saturating_sub(self.lanes[track].lead)) > time {
                break;
            }
            if sample.keyframe {
                if movie_track.micros(sample.pts()) > time {
                    break;
                }
                found = cursor;
            }
            movie_track.table.advance(&mut cursor);
        }
        found
    }

    /// Seeks in the sample tables, and starts with the fragments behind them from the front.
    fn seek_tables(&mut self, time: Micros) -> Micros {
        let main = self.main_track();
        let cursor = self.find_in_table(main, time - self.preroll(main));
        // What an edit list cuts off at the start of a video is only for its decoder. Sound is not needed for it.
        let found = self
            .peek_table(main, &cursor)
            .map_or(0, |sample| self.movie.tracks[main].micros(sample.pts()))
            .max(0);
        for track in 0..self.lanes.len() {
            let cursor = if track == main {
                cursor
            } else {
                self.find_in_table(track, found - self.preroll(track))
            };
            let lane = &mut self.lanes[track];
            lane.queue.clear();
            lane.older = 0;
            lane.next_time = self.movie.tracks[track].table.end_time();
            lane.end = None;
            lane.rising = Rising::default();
            lane.cursor = Some(cursor);
            self.leave_table_at_end(track);
        }
        self.scan = self.first_scan;
        found
    }

    /// Makes `read_fragment` go on at the fragment at `position`.
    fn start_reading_at(&mut self, position: u64) {
        let time = self.fragments.get(&position).copied();
        for (lane, track) in self.lanes.iter_mut().zip(&self.movie.tracks) {
            lane.cursor = None;
            lane.queue.clear();
            lane.older = 0;
            lane.end = None;
            lane.rising = Rising::default();
            lane.next_time = match time {
                // Only for old files whose fragments do not tell their time.
                Some(time) => {
                    super::scale(time - track.edit.offset, track.timescale.into(), 1_000_000)
                        .saturating_add(track.edit.media_start)
                }
                None => track.table.end_time(),
            };
        }
        self.scan = Some(position);
        self.input.keep_if_near(position);
    }

    /// Finds a fragment that starts at or before `time`, close to it.
    fn search_fragment(&mut self, first: u64, time: Micros) -> io::Result<u64> {
        let mut low = (first, 0);
        let mut high = (self.input.len().unwrap_or(0), self.duration.unwrap_or(0));
        for (&position, &start) in &self.fragments {
            if start <= time {
                low = (position, start);
            } else {
                high = (position, start);
                break;
            }
        }
        if self.indexed || !self.timed {
            return Ok(low.0);
        }
        let (position, _) = bisect(low, high, time, SEARCH_END, |from, to| {
            const STEP: usize = 64 << 10;
            self.input.keep_if_near(from);
            let mut position = from;
            while position < to {
                let bytes = self.input.peek(position, STEP)?;
                let end = bytes.len() < STEP;
                let Some(offset) = (0..bytes.len()).find(|&start| starts_moof(&bytes[start..]))
                else {
                    if end {
                        break;
                    }
                    position += (STEP - 16) as u64;
                    continue;
                };
                position += offset as u64;
                self.start_reading_at(position);
                self.read_fragment()?;
                if self.timed
                    && position < to
                    && let Some(&start) = self.fragments.get(&position)
                {
                    return Ok(Some((position, start)));
                }
                if !self.timed {
                    self.fragments.remove(&position);
                    break;
                }
                position += 1;
            }
            Ok(None)
        })?;
        Ok(position)
    }

    /// Finds the fragment with the last keyframe at or before `time`. Returns its position and the keyframe.
    fn find_fragment(&mut self, main: usize, time: Micros) -> io::Result<Option<(u64, Sample)>> {
        let Some(first) = self.first_scan else {
            return Ok(None);
        };
        let mut start = self.search_fragment(first, time)?;
        // An earlier try has looked at everything from here on.
        let mut searched = u64::MAX;
        let mut step = 1;
        loop {
            self.start_reading_at(start);
            let mut found = None;
            while self.scan.is_some_and(|scan| scan < searched) {
                let Some(position) = self.read_fragment()? else {
                    break;
                };
                let mut passed = false;
                for sample in std::mem::take(&mut self.lanes[main].queue) {
                    if self.movie.tracks[main].micros(sample.pts()) > time {
                        passed = true;
                    } else if sample.keyframe {
                        found = Some((position, sample));
                    }
                }
                for lane in &mut self.lanes {
                    lane.queue.clear();
                }
                if passed {
                    break;
                }
            }
            if found.is_some() {
                return Ok(found);
            }
            if start <= first {
                return Ok(None);
            }
            // Keyframes can be many fragments apart, so go back faster each time.
            searched = start;
            start = self
                .fragments
                .range(..start)
                .nth_back(step - 1)
                .map_or(first, |(&position, _)| position.max(first));
            step *= 2;
        }
    }

    /// When fragments are for one track each, the sound for a picture may be in one before that of the picture. This
    /// finds the fragment to start from so that all tracks have packets.
    fn find_companions(&mut self, position: u64) -> io::Result<u64> {
        let mut start = position;
        let mut covered = vec![false; self.lanes.len()];
        for _ in 0..self.lanes.len() {
            self.start_reading_at(start);
            if self.read_fragment()?.is_none() {
                break;
            }
            for (covered, lane) in covered.iter_mut().zip(&self.lanes) {
                *covered |= !lane.queue.is_empty();
            }
            if covered.iter().all(|&covered| covered) {
                return Ok(start);
            }
            match self.fragments.range(..start).next_back() {
                Some((&earlier, _)) => start = earlier,
                None => break,
            }
        }
        Ok(position)
    }
}

impl Demuxer for Mp4 {
    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn duration(&self) -> Option<Micros> {
        self.duration
    }

    fn next_packet(&mut self) -> io::Result<Option<Packet>> {
        loop {
            self.skip_useless();
            let lowest = self.lowest_position();
            self.pass_buffered_boxes();
            // The header of the 'mdat' box stands just before the first sample, and is still needed.
            let scan = self.scan.unwrap_or(u64::MAX);
            let header_first = scan < lowest && lowest - scan <= 16;
            self.input
                .keep_from(if header_first { scan } else { lowest });
            let Some((track, sample, time)) = self.choose() else {
                if self.read_fragment()?.is_none() {
                    return Ok(None);
                }
                continue;
            };
            if self.should_look_ahead(track, time, lowest) && self.read_fragment()?.is_some() {
                continue;
            }
            if u64::from(sample.size) > MAX_PACKET {
                return Err(ParseError::invalid("an MP4 sample is too large").into());
            }
            let data = match self.input.get(sample.position, sample.size as usize) {
                Ok(data) => data.to_vec(),
                Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
                    // The file is cut off. Other tracks may still have something before that.
                    self.lanes[track].cursor = None;
                    self.lanes[track].queue.clear();
                    self.scan = None;
                    continue;
                }
                Err(error) => return Err(error),
            };
            self.last_read = sample.position + u64::from(sample.size);
            self.advance(track);
            let movie_track = &self.movie.tracks[track];
            let lane = &mut self.lanes[track];
            let end = movie_track.micros(sample.dts.saturating_add(sample.duration.into()));
            lane.end = Some(end);
            let dts = movie_track.micros(sample.dts.saturating_sub(lane.lead));
            return Ok(Some(Packet {
                track: movie_track.track.id,
                pts: movie_track.micros(sample.pts()),
                dts: lane.rising.next(dts),
                duration: end - time,
                keyframe: sample.keyframe,
                data,
                new_track: new_description(movie_track, &mut lane.description, sample.description),
            }));
        }
    }

    fn seek(&mut self, time: Micros) -> io::Result<Micros> {
        let time = time.clamp(0, i64::MAX / 4);
        self.last_read = 0;
        let main = self.main_track();
        let table = &self.movie.tracks[main].table;
        let table_end = self.movie.tracks[main].micros(table.end_time());
        if self.first_scan.is_none() || !table.is_empty() && time < table_end {
            return Ok(self.seek_tables(time));
        }
        let goal = time - self.preroll(main);
        let Some((position, keyframe)) = self.find_fragment(main, goal)? else {
            let found = self.seek_tables(time);
            if self.lanes[main].cursor.is_some() {
                return Ok(found);
            }
            while self.lanes[main].queue.is_empty() && self.read_fragment()?.is_some() {}
            let first = self.lanes[main].queue.front();
            return Ok(first.map_or(0, |first| {
                self.movie.tracks[main].micros(first.pts()).max(0)
            }));
        };
        let start = self.find_companions(position)?;
        self.start_reading_at(start);
        while self.read_fragment()?.is_some_and(|read| read < position) {}
        let found = self.movie.tracks[main].micros(keyframe.pts()).max(0);
        for track in 0..self.lanes.len() {
            let limit = found - self.preroll(track);
            let movie_track = &self.movie.tracks[track];
            let lane = &mut self.lanes[track];
            let unwanted = if track == main {
                lane.queue
                    .iter()
                    .position(|sample| sample.position == keyframe.position)
            } else {
                lane.queue.iter().rposition(|sample| {
                    sample.keyframe && movie_track.micros(sample.pts()) <= limit
                })
            };
            lane.queue.drain(..unwanted.unwrap_or(0));
            lane.older = 0;
        }
        Ok(found)
    }
}

/// Whether a `moof` box seems to start here. Its first child is always the same.
fn starts_moof(bytes: &[u8]) -> bool {
    bytes.get(4..8) == Some(b"moof") && bytes.get(12..16) == Some(b"mfhd")
}

/// Finds the last `moof` box in the end of a file.
fn last_moof(tail: &[u8]) -> Option<usize> {
    (0..tail.len()).rev().find(|&start| {
        let bytes = &tail[start..];
        let size = || u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        // The name alone could be a coincidence. Another box must follow.
        starts_moof(bytes)
            && bytes
                .get(size().saturating_add(4)..)
                .and_then(|next| next.get(..4))
                .is_some_and(|kind| kind.iter().all(u8::is_ascii_alphanumeric))
    })
}

/// The new setup when a sample needs another one than the sample before.
pub fn new_description(
    track: &boxes::MovieTrack,
    current: &mut u32,
    wanted: u32,
) -> Option<Arc<Track>> {
    if *current == wanted {
        return None;
    }
    let description = track.descriptions.get(wanted as usize)?.clone()?;
    let same = track.descriptions.get(*current as usize) == Some(&Some(description.clone()));
    *current = wanted;
    (!same).then_some(description)
}
