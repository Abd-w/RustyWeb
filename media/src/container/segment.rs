//! The byte streams of Media Source Extensions: the same formats as in files, but pushed in pieces of any size.

use std::collections::VecDeque;
use std::fmt;

use super::mp4::boxes::{self, BoxHeader, Movie};
use super::mp4::{self, Sample};
use super::webm;
use super::webm::elements::{self, Block, ElementHeader, Info, Lane, id};
use super::{MAX_PACKET, ParseError, Parsed};
use crate::{Micros, Packet, Track};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum SegmentKind {
    /// `video/mp4` and `audio/mp4`: fragmented MP4.
    Mp4,
    /// `video/webm` and `audio/webm`.
    WebM,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SegmentEvent {
    /// An initialization segment is complete. Packets that follow belong to these tracks. Tracks with a codec that is
    /// not supported are left out, but there is always at least one.
    Init {
        tracks: Vec<Track>,
        /// `None` when the segment does not say, which Media Source Extensions treats as an endless stream.
        duration: Option<Micros>,
    },
    /// Packets in file order. Within a track that is the decoding order. Times are those of the stream, with the edit
    /// list or codec delay applied, so the first packets of an AAC or Opus stream usually start before 0.
    Packets(Vec<Packet>),
}

/// The bytes are not what the format allows, or no track in them can be played. This is the append error of the
/// specification.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SegmentError {
    message: String,
}

impl SegmentError {
    pub(super) fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for SegmentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for SegmentError {}

/// Takes the byte stream of a source buffer apart.
///
/// Unlike in files, decoding times may go back from one media segment to the next, because a page can append segments
/// in any order. Within a segment they never go down. They are exactly those of the stream, so that the source buffer
/// can find gaps.
pub struct SegmentParser {
    received: Received,
    format: Format,
    error: Option<SegmentError>,
}

enum Format {
    Mp4(Mp4),
    WebM(WebM),
}

impl SegmentParser {
    pub fn new(kind: SegmentKind) -> Self {
        Self {
            received: Received::default(),
            format: match kind {
                SegmentKind::Mp4 => Format::Mp4(Mp4::default()),
                SegmentKind::WebM => Format::WebM(WebM::default()),
            },
            error: None,
        }
    }

    /// Takes the next bytes of the stream, cut at any place, and returns everything that they complete. After an error
    /// every call fails until `reset`.
    pub fn push(&mut self, bytes: &[u8]) -> Result<Vec<SegmentEvent>, SegmentError> {
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        self.received.push(bytes);
        let mut events = Events::default();
        let result = match &mut self.format {
            Format::Mp4(mp4) => mp4.parse(&mut self.received, &mut events),
            Format::WebM(webm) => webm.parse(&mut self.received, &mut events),
        };
        self.received.drop_used();
        match result {
            Ok(()) => Ok(events.finish()),
            Err(error) => {
                let error = SegmentError::from(error);
                self.error = Some(error.clone());
                Err(error)
            }
        }
    }

    /// Forgets a half received segment, as `abort()` does. The tracks of the last initialization segment stay valid, so
    /// that a media segment can follow.
    pub fn reset(&mut self) {
        self.received = Received::default();
        self.error = None;
        match &mut self.format {
            Format::Mp4(mp4) => mp4.reset(),
            Format::WebM(webm) => webm.reset(),
        }
    }

    /// Whether the parser stands inside a segment, so that the end of the stream here would cut it off. A cluster of
    /// unknown size can end anywhere between two blocks.
    pub fn is_inside_segment(&self) -> bool {
        let inside = match &self.format {
            Format::Mp4(mp4) => mp4.lanes.iter().any(|lane| !lane.queue.is_empty()),
            Format::WebM(webm) => webm
                .cluster
                .is_some_and(|cluster| cluster.end.is_some_and(|end| self.received.next < end)),
        };
        inside || self.received.next != self.received.end()
    }
}

/// The bytes that arrived and are still needed. Positions count from the last reset.
#[derive(Default)]
struct Received {
    bytes: Vec<u8>,
    start: u64,
    /// Where the next box or element starts. It can be behind everything that arrived.
    next: u64,
    /// The first byte that is still needed, when that is before `next`.
    needed: Option<u64>,
}

impl Received {
    fn end(&self) -> u64 {
        self.start + self.bytes.len() as u64
    }

    fn push(&mut self, bytes: &[u8]) {
        self.bytes.extend(bytes);
    }

    /// Everything that arrived from this position on. `None` when that was dropped already.
    fn from(&self, position: u64) -> Option<&[u8]> {
        let start = position.checked_sub(self.start)?;
        let start = usize::try_from(start).unwrap_or(usize::MAX);
        Some(self.bytes.get(start..).unwrap_or_default())
    }

    /// The bytes at this position, or `None` when they did not all arrive yet.
    fn get(&self, position: u64, size: u64) -> Option<&[u8]> {
        self.from(position)?.get(..usize::try_from(size).ok()?)
    }

    fn drop_used(&mut self) {
        let used = self.needed.unwrap_or(u64::MAX).min(self.next);
        let count = used.saturating_sub(self.start).min(self.bytes.len() as u64);
        self.bytes.drain(..count as usize);
        self.start += count;
    }
}

/// Collects packets, so that there is one event for all that follow each other.
#[derive(Default)]
struct Events {
    events: Vec<SegmentEvent>,
    packets: Vec<Packet>,
}

impl Events {
    fn init(&mut self, tracks: Vec<Track>, duration: Option<Micros>) {
        self.flush();
        self.events.push(SegmentEvent::Init { tracks, duration });
    }

    fn flush(&mut self) {
        if !self.packets.is_empty() {
            let packets = std::mem::take(&mut self.packets);
            self.events.push(SegmentEvent::Packets(packets));
        }
    }

    fn finish(mut self) -> Vec<SegmentEvent> {
        self.flush();
        self.events
    }
}

#[derive(Default)]
struct Mp4 {
    movie: Option<Movie>,
    lanes: Vec<Mp4Lane>,
}

#[derive(Default)]
struct Mp4Lane {
    /// Samples whose data did not arrive yet.
    queue: VecDeque<Sample>,
    next_time: i64,
    description: u32,
}

impl Mp4 {
    fn parse(&mut self, received: &mut Received, events: &mut Events) -> Parsed<()> {
        loop {
            self.take_samples(received, events)?;
            let Some(header) = BoxHeader::parse(received.from(received.next).unwrap_or_default())?
            else {
                return Ok(());
            };
            let position = received.next;
            let end = match header.size {
                Some(size) => position.saturating_add(size),
                None if header.kind == *b"mdat" => u64::MAX,
                None => return Err(ParseError::invalid("a box without a size in a segment")),
            };
            let limit = match &header.kind {
                b"moov" => mp4::MAX_MOOV,
                b"moof" => mp4::MAX_MOOF,
                _ => {
                    received.next = end;
                    continue;
                }
            };
            if end - position > limit {
                return Err(ParseError::invalid("an MP4 header is too large"));
            }
            let Some(bytes) = received.get(position, end - position) else {
                return Ok(());
            };
            let body = &bytes[header.header as usize..];
            if self.lanes.iter().any(|lane| !lane.queue.is_empty()) {
                return Err(ParseError::invalid(
                    "an MP4 segment without all of its data",
                ));
            }
            if header.kind == *b"moov" {
                let movie = boxes::parse_moov(body)?;
                self.lanes = movie.tracks.iter().map(|_| Mp4Lane::default()).collect();
                let tracks = movie.tracks.iter().map(|track| Track::clone(&track.track));
                events.init(tracks.collect(), movie.duration);
                self.movie = Some(movie);
            } else {
                let movie = self.movie.as_ref().ok_or_else(|| {
                    ParseError::invalid("a media segment before any initialization segment")
                })?;
                let times: Vec<i64> = self.lanes.iter().map(|lane| lane.next_time).collect();
                for run in boxes::parse_moof(body, position, end, movie, &times, false)? {
                    let lane = &mut self.lanes[run.track];
                    lane.next_time = run.end_time;
                    lane.queue.extend(run.samples);
                }
            }
            received.next = end;
        }
    }

    /// Hands out the samples whose data is complete, in the order of the data.
    fn take_samples(&mut self, received: &mut Received, events: &mut Events) -> Parsed<()> {
        received.needed = None;
        let Some(movie) = &self.movie else {
            return Ok(());
        };
        loop {
            let first = self
                .lanes
                .iter_mut()
                .zip(&movie.tracks)
                .filter_map(|(lane, track)| Some((lane.queue.front()?.position, lane, track)))
                .min_by_key(|(position, ..)| *position);
            let Some((position, lane, track)) = first else {
                received.needed = None;
                return Ok(());
            };
            received.needed = Some(position);
            let Some(available) = received.from(position) else {
                return Err(ParseError::invalid("an MP4 sample outside of its segment"));
            };
            let Some(sample) = lane.queue.front() else {
                return Ok(());
            };
            let Some(data) = available.get(..sample.size as usize) else {
                return Ok(());
            };
            let playable = track
                .descriptions
                .get(sample.description as usize)
                .is_none_or(Option::is_some);
            if playable && sample.size > 0 {
                let pts = track.micros(sample.pts());
                let start = track.micros(sample.dts);
                let end = track.micros(sample.dts.saturating_add(sample.duration.into()));
                events.packets.push(Packet {
                    track: track.track.id,
                    pts,
                    dts: start,
                    duration: end - start,
                    keyframe: sample.keyframe,
                    data: data.to_vec(),
                    new_track: mp4::new_description(
                        track,
                        &mut lane.description,
                        sample.description,
                    ),
                });
            }
            lane.queue.pop_front();
        }
    }

    fn reset(&mut self) {
        for lane in &mut self.lanes {
            lane.queue.clear();
        }
    }
}

#[derive(Default)]
struct WebM {
    info: Info,
    lanes: Vec<Lane>,
    /// The tracks have arrived, but are not reported yet.
    waiting_for_info: bool,
    cluster: Option<Cluster>,
    last_ticks: i64,
}

#[derive(Clone, Copy)]
struct Cluster {
    ticks: i64,
    /// `None` when the size is unknown.
    end: Option<u64>,
}

impl WebM {
    fn parse(&mut self, received: &mut Received, events: &mut Events) -> Parsed<()> {
        loop {
            let position = received.next;
            if let Some(Cluster { end: Some(end), .. }) = self.cluster
                && position >= end
            {
                self.cluster = None;
            }
            let header = received.from(position).unwrap_or_default();
            let Some(header) = ElementHeader::parse(header)? else {
                return Ok(());
            };
            let body = position + header.header;
            let end = header.size.and_then(|size| body.checked_add(size));
            if elements::is_top_level(header.id) {
                self.cluster = None;
            }
            match header.id {
                id::SEGMENT => {
                    received.next = body;
                    continue;
                }
                id::CLUSTER => {
                    if self.lanes.is_empty() {
                        return Err(ParseError::invalid(
                            "a media segment before any initialization segment",
                        ));
                    }
                    self.report_tracks(events);
                    self.cluster = Some(Cluster { ticks: 0, end });
                    received.next = body;
                    continue;
                }
                _ => (),
            }
            let (Some(size), Some(end)) = (header.size, end) else {
                return Err(ParseError::invalid("a WebM element without a size"));
            };
            let limit = match (header.id, &self.cluster) {
                (id::INFO | id::TRACKS, _) => webm::MAX_HEADER,
                (id::TIMESTAMP, Some(_)) => 8,
                (id::SIMPLE_BLOCK | id::BLOCK_GROUP, Some(_)) => MAX_PACKET,
                _ => {
                    if header.id == id::EBML {
                        // Another initialization segment starts.
                        self.info = Info::default();
                    }
                    received.next = end;
                    continue;
                }
            };
            if size > limit {
                return Err(ParseError::invalid("a WebM element is too large"));
            }
            let Some(bytes) = received.get(body, size) else {
                return Ok(());
            };
            match (header.id, &mut self.cluster) {
                (id::INFO, _) => {
                    self.info = Info::parse(bytes);
                    self.report_tracks(events);
                }
                (id::TRACKS, _) => {
                    self.lanes = elements::parse_tracks(bytes)?;
                    self.waiting_for_info = true;
                    // The information nearly always comes first. If not, it is worth waiting for.
                    if self.info.found {
                        self.report_tracks(events);
                    }
                }
                (id::TIMESTAMP, Some(cluster)) => {
                    cluster.ticks = i64::try_from(elements::unsigned(bytes))
                        .unwrap_or(0)
                        .min(i64::MAX / 4);
                    if cluster.ticks <= self.last_ticks {
                        for lane in &mut self.lanes {
                            lane.reset();
                        }
                    }
                    self.last_ticks = cluster.ticks;
                }
                (_, Some(cluster)) => {
                    let block = Block::parse(header.id, bytes)?;
                    let ticks = cluster.ticks + i64::from(block.header.ticks);
                    let lane = self
                        .lanes
                        .iter_mut()
                        .find(|lane| u64::from(lane.track.id) == block.header.track);
                    if let Some(lane) = lane {
                        lane.packets(&self.info, ticks, &block, &mut events.packets)?;
                    }
                }
                _ => (),
            }
            received.next = end;
        }
    }

    fn report_tracks(&mut self, events: &mut Events) {
        if std::mem::take(&mut self.waiting_for_info) {
            let tracks = self.lanes.iter().map(|lane| Track::clone(&lane.track));
            events.init(tracks.collect(), self.info.duration);
        }
    }

    fn reset(&mut self) {
        self.cluster = None;
        self.last_ticks = 0;
        for lane in &mut self.lanes {
            lane.reset();
        }
    }
}
