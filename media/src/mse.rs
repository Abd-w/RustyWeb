//! The engine behind Media Source Extensions: source buffers that a web page fills with pieces of media, and a reader
//! that gives the packets in them to the player.
//!
//! The browser's `MediaSource` and `SourceBuffer` objects call [`MediaSourceBuffers`] on the script thread, and the
//! player reads from another thread. Step numbers in comments are those of <https://www.w3.org/TR/media-source-2/>.
//!
//! Packets are kept as groups that start with a keyframe, sorted by the time of that keyframe. They cannot be sorted
//! by decoding time: where one quality takes over from another, the decoding times of the two overlap.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::io;
use std::ops::Range;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use crate::container::Demuxer;
use crate::container::segment::{SegmentEvent, SegmentKind, SegmentParser};
use crate::{Micros, Packet, Track};

/// How much one source buffer holds, when it has video in it and when it has only sound.
const VIDEO_QUOTA: usize = 100 << 20;
const AUDIO_QUOTA: usize = 12 << 20;

/// What a stored packet costs on top of its data.
const PACKET_OVERHEAD: usize = size_of::<Frame>();

/// A stream that starts a bit after 0, because its first picture or sound does, still plays from 0.
const START_GAP: Micros = 1_000_000;

/// Gaps of up to two packets do not stop playback, but never more than this.
const LONGEST_GAP: Micros = 500_000;

/// How far one track is read ahead of a track that has no data yet. Decoders that reorder pictures need a bit.
const LEAD: Micros = 500_000;

/// The length of a packet when neither the stream nor the packets around it tell.
const UNKNOWN_DURATION: Micros = 20_000;

/// Why a call failed. The names are those of the exceptions that the page gets.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MseError {
    NotSupported,
    QuotaExceeded,
    InvalidState,
    /// The appended bytes cannot be played, which ends the whole stream with a decoding error.
    Append(String),
}

impl fmt::Display for MseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotSupported => f.write_str("the format is not supported"),
            Self::QuotaExceeded => f.write_str("the source buffer is full"),
            Self::InvalidState => f.write_str("not possible in this state"),
            Self::Append(message) => write!(f, "cannot append: {message}"),
        }
    }
}

impl std::error::Error for MseError {}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct BufferId(pub u32);

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum AppendMode {
    /// Packets are placed by the times in the stream.
    #[default]
    Segments,
    /// Every segment is placed right after the one before it.
    Sequence,
}

/// Why a page ended the stream.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EndOfStream {
    /// All data has been appended.
    Complete,
    NetworkError,
    DecodeError,
}

/// How far the data goes from a point in time, for all tracks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Ahead {
    pub micros: Micros,
    /// The data goes on to the end of the stream, and no more will come.
    pub to_end: bool,
}

/// The source buffers of one `MediaSource`. Clones share them.
#[derive(Clone)]
pub struct MediaSourceBuffers {
    shared: Arc<Shared>,
}

struct Shared {
    state: Mutex<State>,
    changed: Condvar,
}

impl Default for MediaSourceBuffers {
    fn default() -> Self {
        Self::new()
    }
}

impl MediaSourceBuffers {
    pub fn new() -> Self {
        Self {
            shared: Arc::new(Shared {
                state: Mutex::new(State {
                    buffers: Vec::new(),
                    next_buffer: 0,
                    next_track: 1,
                    duration: f64::NAN,
                    ended: None,
                    interrupted: false,
                    closed: false,
                }),
                changed: Condvar::new(),
            }),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        // The state stays usable when another thread panicked: every change leaves it consistent enough to read.
        self.shared
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner())
    }

    /// Changes a source buffer. One that is gone gives `InvalidState`.
    fn change<T>(
        &self,
        id: BufferId,
        change: impl FnOnce(&mut Buffer) -> Result<T, MseError>,
    ) -> Result<T, MseError> {
        let result = change(self.lock().buffer(id)?);
        self.shared.changed.notify_all();
        result
    }

    /// `mime_type` is what the page gave to `addSourceBuffer`. Only the container is checked here; whether the codecs
    /// in it can be played is the business of `isTypeSupported`.
    pub fn add_buffer(&self, mime_type: &str) -> Result<BufferId, MseError> {
        let (kind, quota) = kind_and_quota(mime_type).ok_or(MseError::NotSupported)?;
        let mut state = self.lock();
        let id = BufferId(state.next_buffer);
        state.next_buffer += 1;
        state.buffers.push(Buffer::new(id, kind, quota));
        Ok(id)
    }

    pub fn remove_buffer(&self, id: BufferId) {
        self.lock().buffers.retain(|buffer| buffer.id != id);
        self.shared.changed.notify_all();
    }

    /// `changeType()`. The next initialization segment may bring other codecs.
    pub fn change_type(&self, id: BufferId, mime_type: &str) -> Result<(), MseError> {
        let (kind, quota) = kind_and_quota(mime_type).ok_or(MseError::NotSupported)?;
        self.change(id, |buffer| {
            buffer.reset_parser();
            buffer.parser = SegmentParser::new(kind);
            buffer.quota = quota;
            buffer.codecs_may_change = true;
            Ok(())
        })
    }

    /// The coded frame eviction algorithm: makes room for `size` more bytes while playback is at `now`. What has been
    /// played goes first, then what lies apart from both the playback position and the last append.
    pub fn make_room(&self, id: BufferId, size: usize, now: Micros) -> Result<(), MseError> {
        self.change(id, |buffer| buffer.make_room(size, now))
    }

    /// Appends bytes, cut at any place. After an error the page's stream has to end with `DecodeError`.
    pub fn append(&self, id: BufferId, bytes: &[u8]) -> Result<(), MseError> {
        let mut state = self.lock();
        let events = state
            .buffer(id)?
            .parser
            .push(bytes)
            .map_err(|error| MseError::Append(error.to_string()));
        let result = events.and_then(|events| state.process(id, events));
        drop(state);
        self.shared.changed.notify_all();
        result
    }

    /// The reset parser state algorithm, for `abort()` and after an append error.
    pub fn reset_parser(&self, id: BufferId) -> Result<(), MseError> {
        self.change(id, |buffer| {
            buffer.reset_parser();
            Ok(())
        })
    }

    /// The coded frame removal algorithm. The end is `Micros::MAX` for an open end.
    pub fn remove(&self, id: BufferId, range: Range<Micros>) -> Result<(), MseError> {
        self.change(id, |buffer| {
            for track in &mut buffer.tracks {
                track.remove(range.start, range.end);
            }
            Ok(())
        })
    }

    /// Whether the buffer has had an initialization segment, which makes it one of the `activeSourceBuffers`.
    pub fn is_active(&self, id: BufferId) -> bool {
        self.lock()
            .buffer(id)
            .is_ok_and(|buffer| !buffer.tracks.is_empty())
    }

    /// Whether the last append ended inside a segment. The mode and the offset cannot be changed then.
    pub fn is_inside_segment(&self, id: BufferId) -> bool {
        self.lock()
            .buffer(id)
            .is_ok_and(|buffer| buffer.parser.is_inside_segment())
    }

    pub fn set_mode(&self, id: BufferId, mode: AppendMode) -> Result<(), MseError> {
        self.change(id, |buffer| {
            if mode == AppendMode::Sequence {
                buffer.group_start = Some(buffer.group_end);
            }
            buffer.mode = mode;
            Ok(())
        })
    }

    /// In the sequence mode every append moves this.
    pub fn timestamp_offset(&self, id: BufferId) -> Result<Micros, MseError> {
        Ok(self.lock().buffer(id)?.timestamp_offset)
    }

    pub fn set_timestamp_offset(&self, id: BufferId, offset: Micros) -> Result<(), MseError> {
        self.change(id, |buffer| {
            if buffer.mode == AppendMode::Sequence {
                buffer.group_start = Some(offset);
            }
            buffer.timestamp_offset = offset;
            Ok(())
        })
    }

    /// Packets outside of this range are thrown away. The end is `Micros::MAX` for an open end.
    pub fn set_append_window(&self, id: BufferId, window: Range<Micros>) -> Result<(), MseError> {
        self.change(id, |buffer| {
            buffer.window = window;
            Ok(())
        })
    }

    /// `SourceBuffer.buffered`.
    pub fn buffered(&self, id: BufferId) -> Vec<Range<Micros>> {
        let mut state = self.lock();
        let ended = state.ended.is_some();
        state
            .buffer(id)
            .map(|buffer| buffer.ranges(ended))
            .unwrap_or_default()
    }

    /// `HTMLMediaElement.buffered`: what all active source buffers have.
    pub fn buffered_by_all(&self) -> Vec<Range<Micros>> {
        let mut state = self.lock();
        let ended = state.ended.is_some();
        let ranges = state
            .buffers
            .iter_mut()
            .filter(|buffer| !buffer.tracks.is_empty())
            .map(|buffer| buffer.ranges(ended))
            .collect();
        intersect(ranges, ended)
    }

    /// How much can be played from `time` without waiting, or `None` when there is nothing at `time`. This is cheap
    /// enough to call for every picture.
    pub fn ahead(&self, time: Micros) -> Option<Ahead> {
        self.lock().ahead(time)
    }

    /// In seconds, as the page sees it: NaN until it is known, and infinite for a live stream.
    pub fn duration(&self) -> f64 {
        self.lock().duration
    }

    /// The duration change algorithm. Buffered data beyond the new end has to be removed first. Returns the new
    /// duration, which is longer than asked for when the last picture ends later.
    pub fn set_duration(&self, seconds: f64) -> Result<f64, MseError> {
        let mut state = self.lock();
        // Step 1. If the current value of duration is equal to new duration, then return.
        if state.duration != seconds {
            // Step 2. If new duration is less than the highest presentation timestamp of any buffered coded frames,
            // then throw an InvalidStateError.
            let last = state.tracks().filter_map(TrackBuffer::highest_pts).max();
            if last.is_some_and(|last| seconds < to_seconds(last)) {
                return Err(MseError::InvalidState);
            }
            // Step 3. Let highest end time be the largest track buffer ranges end time.
            // Step 4. If new duration is less than highest end time, then update new duration to equal it.
            state.duration = seconds.max(to_seconds(state.highest_end()));
        }
        let duration = state.duration;
        drop(state);
        self.shared.changed.notify_all();
        Ok(duration)
    }

    /// The end of stream algorithm. A complete stream gets the time of its last packet as the duration.
    pub fn end(&self, reason: EndOfStream) {
        let mut state = self.lock();
        state.ended = Some(reason);
        if reason == EndOfStream::Complete {
            state.duration = to_seconds(state.highest_end());
        }
        drop(state);
        self.shared.changed.notify_all();
    }

    /// Goes back from "ended" to "open", which every append does.
    pub fn reopen(&self) {
        self.lock().ended = None;
        self.shared.changed.notify_all();
    }

    /// The tracks of all buffers, or `None` until every buffer has had an initialization segment.
    pub fn tracks(&self) -> Option<Vec<Track>> {
        self.lock().all_tracks()
    }

    /// Makes the reader stop waiting: its current or next wait ends with an `Interrupted` error. A seek clears this.
    pub fn interrupt(&self) {
        self.lock().interrupted = true;
        self.shared.changed.notify_all();
    }

    /// Frees all data. From now on the reader fails with `BrokenPipe` instead of waiting.
    pub fn close(&self) {
        let mut state = self.lock();
        state.closed = true;
        state.buffers.clear();
        drop(state);
        self.shared.changed.notify_all();
    }

    /// Waits until every source buffer has had an initialization segment, and then gives a demuxer for all of them that
    /// stands at 0. There can be only one at a time; an older one must not be used any more.
    pub fn reader(&self) -> io::Result<Reader> {
        let mut state = self.lock();
        loop {
            if let Some(tracks) = state.all_tracks() {
                for track in state.tracks_mut() {
                    let config = track.config.clone();
                    track.cursor = Cursor::at(0, Some(config));
                }
                return Ok(Reader {
                    buffers: self.clone(),
                    tracks,
                });
            }
            state = self.wait(state)?;
        }
    }

    fn wait<'a>(&'a self, mut state: MutexGuard<'a, State>) -> io::Result<MutexGuard<'a, State>> {
        if state.closed {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "the media source was detached",
            ));
        }
        if std::mem::take(&mut state.interrupted) {
            return Err(io::ErrorKind::Interrupted.into());
        }
        Ok(self
            .shared
            .changed
            .wait(state)
            .unwrap_or_else(|error| error.into_inner()))
    }
}

/// Reads the packets of all tracks in the order of their decoding times.
///
/// Packets can lie before the time that was asked for, or before what was read last, when decoding has to start at an
/// earlier keyframe. This happens after a seek and also when a page replaces the data around the playback position. The
/// player has to decode them without showing them.
pub struct Reader {
    buffers: MediaSourceBuffers,
    tracks: Vec<Track>,
}

impl Demuxer for Reader {
    /// The tracks at the time when the reader was made. Later changes come with `Packet::new_track`.
    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn duration(&self) -> Option<Micros> {
        let duration = self.buffers.duration();
        duration.is_finite().then(|| to_micros(duration))
    }

    /// Waits until there is a packet at the current position. `None` comes only after `endOfStream()`, and when the
    /// page appends more after that, the reader can go on.
    fn next_packet(&mut self) -> io::Result<Option<Packet>> {
        let mut state = self.buffers.lock();
        loop {
            match state.next_packet() {
                Next::Packet(packet) => return Ok(Some(packet)),
                Next::End if state.ended == Some(EndOfStream::Complete) => return Ok(None),
                Next::End | Next::Wait => {}
            }
            if let Some(EndOfStream::NetworkError | EndOfStream::DecodeError) = state.ended {
                return Err(io::Error::other("the page ended the stream with an error"));
            }
            state = self.buffers.wait(state)?;
        }
    }

    /// Never waits. When there is no data at `time` yet, `next_packet` waits for it, and this returns `time`.
    fn seek(&mut self, time: Micros) -> io::Result<Micros> {
        let mut state = self.buffers.lock();
        state.interrupted = false;
        let ended = state.ended.is_some();
        let mut start = time;
        for track in state.tracks_mut() {
            let config = track.cursor.config.take();
            track.cursor = Cursor::at(time, config);
            if let Place::At(key, _) = track.find(time, ended)
                && track.config.codec.is_video()
            {
                start = start.min(key);
            }
        }
        Ok(start)
    }
}

struct State {
    buffers: Vec<Buffer>,
    next_buffer: u32,
    /// Tracks of different buffers can have the same number in their files, so each gets a new one.
    next_track: u32,
    duration: f64,
    ended: Option<EndOfStream>,
    interrupted: bool,
    closed: bool,
}

enum Next {
    Packet(Packet),
    Wait,
    End,
}

impl State {
    fn buffer(&mut self, id: BufferId) -> Result<&mut Buffer, MseError> {
        self.buffers
            .iter_mut()
            .find(|buffer| buffer.id == id)
            .ok_or(MseError::InvalidState)
    }

    fn tracks(&self) -> impl Iterator<Item = &TrackBuffer> {
        self.buffers.iter().flat_map(|buffer| &buffer.tracks)
    }

    fn tracks_mut(&mut self) -> impl Iterator<Item = &mut TrackBuffer> {
        self.buffers
            .iter_mut()
            .flat_map(|buffer| &mut buffer.tracks)
    }

    fn all_tracks(&self) -> Option<Vec<Track>> {
        let ready =
            !self.buffers.is_empty() && self.buffers.iter().all(|buffer| !buffer.tracks.is_empty());
        ready.then(|| self.tracks().map(|track| (*track.config).clone()).collect())
    }

    fn highest_end(&self) -> Micros {
        self.tracks()
            .filter_map(TrackBuffer::highest_end)
            .max()
            .unwrap_or(0)
    }

    fn process(&mut self, id: BufferId, events: Vec<SegmentEvent>) -> Result<(), MseError> {
        for event in events {
            match event {
                SegmentEvent::Init { tracks, duration } => {
                    let mut next_track = self.next_track;
                    self.buffer(id)?.start_segment(tracks, &mut next_track)?;
                    self.next_track = next_track;
                    // Initialization segment received, step 1. Update the duration attribute if it currently equals
                    // NaN.
                    if self.duration.is_nan() {
                        self.duration = duration.map_or(f64::INFINITY, to_seconds);
                    }
                }
                SegmentEvent::Packets(packets) => {
                    let buffer = self.buffer(id)?;
                    for packet in packets {
                        buffer.add_packet(packet);
                    }
                    // Coded frame processing, step 5. If the media segment contains data beyond the current duration,
                    // then run the duration change algorithm with new duration set to the maximum of the current
                    // duration and the group end timestamp.
                    let end = to_seconds(buffer.group_end);
                    if self.duration < end {
                        self.duration = end;
                    }
                }
            }
        }
        Ok(())
    }

    fn ahead(&mut self, time: Micros) -> Option<Ahead> {
        let ended = self.ended.is_some();
        let mut ahead: Option<Ahead> = None;
        for track in self.tracks_mut() {
            let next = track.ahead(time, ended)?;
            ahead = Some(match ahead {
                Some(ahead) => Ahead {
                    micros: ahead.micros.min(next.micros),
                    to_end: ahead.to_end && next.to_end,
                },
                None => next,
            });
        }
        // The stream ends with its longest track, whatever the shorter ones have.
        if let Some(ahead) = &mut ahead
            && ahead.to_end
        {
            ahead.micros = (self.highest_end() - time).max(0);
        }
        ahead
    }

    fn next_packet(&mut self) -> Next {
        // A stream that lost a buffer goes on without it, but one that lost all has nothing to read.
        if self.buffers.is_empty() {
            return Next::Wait;
        }
        let ended = self.ended.is_some();
        let mut first: Option<(Micros, &mut TrackBuffer)> = None;
        let mut waiting: Option<Micros> = None;
        for track in self.tracks_mut() {
            match track.poll(ended) {
                Place::At(..) => {
                    let dts = track.next_dts();
                    if first.as_ref().is_none_or(|(first, _)| dts < *first) {
                        first = Some((dts, track));
                    }
                }
                Place::Missing => {
                    let end = track.cursor.end;
                    waiting = Some(waiting.map_or(end, |waiting| waiting.min(end)));
                }
                Place::Finished => {}
            }
        }
        match (first, waiting) {
            // Running ahead with one track would only fill the queues of the player, which has to stop when the other
            // one is missing.
            (Some((dts, _)), Some(waiting)) if dts > waiting + LEAD => Next::Wait,
            (Some((_, track)), _) => Next::Packet(track.take()),
            (None, Some(_)) => Next::Wait,
            (None, None) => Next::End,
        }
    }
}

struct Buffer {
    id: BufferId,
    parser: SegmentParser,
    quota: usize,
    mode: AppendMode,
    timestamp_offset: Micros,
    window: Range<Micros>,
    /// Set in the sequence mode: where the next group of packets has to start.
    group_start: Option<Micros>,
    group_end: Micros,
    /// `changeType()` was called, so the next initialization segment can have other codecs.
    codecs_may_change: bool,
    /// Empty until the first initialization segment. Its number of tracks is final.
    tracks: Vec<TrackBuffer>,
}

impl Buffer {
    fn new(id: BufferId, kind: SegmentKind, quota: usize) -> Self {
        Self {
            id,
            parser: SegmentParser::new(kind),
            quota,
            mode: AppendMode::Segments,
            timestamp_offset: 0,
            window: 0..Micros::MAX,
            group_start: None,
            group_end: 0,
            codecs_may_change: false,
            tracks: Vec::new(),
        }
    }

    /// The initialization segment received algorithm, without the duration.
    fn start_segment(&mut self, tracks: Vec<Track>, next_track: &mut u32) -> Result<(), MseError> {
        // Step 2. If the initialization segment has no audio, video, or text tracks, then run the append error
        // algorithm.
        if tracks.is_empty() {
            return Err(MseError::Append("no track that can be played".into()));
        }

        if self.tracks.is_empty() {
            // Step 5. If the first initialization segment received flag is false, then create a track buffer for each
            // track.
            for track in tracks {
                self.tracks.push(TrackBuffer::new(*next_track, track));
                *next_track += 1;
            }
            self.codecs_may_change = false;
            return Ok(());
        }

        // Step 3. If the first initialization segment received flag is true, then the number of tracks of each kind
        // must match, the codecs must match, and so must the numbers of the tracks when there are several of a kind.
        if tracks.len() != self.tracks.len() {
            return Err(MseError::Append("the number of tracks changed".into()));
        }
        let mut places = Vec::new();
        for track in &tracks {
            let same_kind =
                |other: &TrackBuffer| other.config.codec.is_video() == track.codec.is_video();
            let count = self.tracks.iter().filter(|other| same_kind(other)).count();
            let place = self
                .tracks
                .iter()
                .position(|other| same_kind(other) && (count == 1 || other.file_id == track.id))
                .filter(|place| !places.contains(place))
                .ok_or_else(|| MseError::Append("the kinds of tracks changed".into()))?;
            if !self.codecs_may_change && self.tracks[place].config.codec != track.codec {
                return Err(MseError::Append(
                    "the codec changed without changeType()".into(),
                ));
            }
            places.push(place);
        }
        for (track, place) in tracks.into_iter().zip(places) {
            self.tracks[place].set_config(track);
        }
        self.codecs_may_change = false;
        Ok(())
    }

    /// Unsets what the last packets left behind, so that the next one of each track has to be a keyframe.
    fn start_group(&mut self) {
        for track in &mut self.tracks {
            track.last_dts = None;
            track.last_duration = None;
            track.highest_end = None;
            track.need_keyframe();
        }
    }

    fn reset_parser(&mut self) {
        self.start_group();
        if self.mode == AppendMode::Sequence {
            self.group_start = Some(self.group_end);
        }
        self.parser.reset();
    }

    /// The coded frame processing algorithm, for one packet.
    fn add_packet(&mut self, packet: Packet) {
        let Some(index) = self
            .tracks
            .iter()
            .position(|track| track.file_id == packet.track)
        else {
            return;
        };

        // The second round is for a packet that starts a new group.
        let (pts, dts, duration) = loop {
            let track = &self.tracks[index];
            // Step 1.1. Let presentation timestamp and decode timestamp be those of the coded frame.
            let (mut pts, mut dts) = (packet.pts, packet.dts);
            // Step 1.2. Let frame duration be a double precision floating point representation of the coded frame's
            // duration in seconds.
            let duration = match packet.duration {
                1.. => packet.duration,
                _ => track.last_duration.unwrap_or(UNKNOWN_DURATION),
            };

            // Step 1.3. If mode equals "sequence" and group start timestamp is set, then the group starts there.
            if self.mode == AppendMode::Sequence
                && let Some(start) = self.group_start.take()
            {
                self.timestamp_offset = start - pts;
                self.group_end = start;
                self.tracks.iter_mut().for_each(TrackBuffer::need_keyframe);
            }

            // Step 1.4. If timestampOffset is not 0, then add it to both timestamps.
            pts += self.timestamp_offset;
            dts += self.timestamp_offset;

            // Step 1.6. If the decode timestamp went back, or jumped by more than two packets, then a new group of
            // packets starts here.
            let track = &self.tracks[index];
            if let Some(last) = track.last_dts
                && (dts < last || dts - last > 2 * track.last_duration.unwrap_or(duration))
            {
                match self.mode {
                    AppendMode::Segments => self.group_end = pts,
                    AppendMode::Sequence => self.group_start = Some(self.group_end),
                }
                self.start_group();
                continue;
            }
            break (pts, dts, duration);
        };

        // Step 1.7. Let frame end timestamp equal the sum of presentation timestamp and frame duration.
        let end = pts + duration;
        let track = &mut self.tracks[index];

        // Step 1.8. If presentation timestamp is less than appendWindowStart, then set the need random access point
        // flag to true and drop the coded frame. Sound that only starts before the window is cut instead, as the
        // specification allows: Opus and AAC streams usually start a bit before 0, and dropping the packet would leave
        // a hole.
        let is_cut = !track.config.codec.is_video() && end > self.window.start;
        if pts < self.window.start && !is_cut {
            track.need_keyframe();
            return;
        }
        // Step 1.9. If frame end timestamp is greater than appendWindowEnd, then set the need random access point flag
        // to true and drop the coded frame.
        if end > self.window.end {
            track.need_keyframe();
            return;
        }

        // Step 1.10. If the need random access point flag on track buffer equals true, then drop the coded frame
        // unless it is a random access point.
        if track.appending.is_none() && !packet.keyframe {
            return;
        }

        // Steps 1.13 to 1.19. Set last decode timestamp and last frame duration.
        track.add(Frame {
            pts: pts.max(self.window.start),
            dts,
            end,
            cut: (self.window.start - pts).max(0),
            keyframe: packet.keyframe,
            data: packet.data,
        });
        track.last_dts = Some(dts);
        track.last_duration = Some(duration);

        // Step 1.20. If frame end timestamp is greater than group end timestamp, then set group end timestamp equal to
        // frame end timestamp.
        self.group_end = self.group_end.max(end);
    }

    fn make_room(&mut self, size: usize, now: Micros) -> Result<(), MseError> {
        if size > self.quota {
            return Err(MseError::QuotaExceeded);
        }
        let limit = self.quota - size;
        let mut used: usize = self.tracks.iter().map(|track| track.bytes).sum();
        while used > limit {
            // What was played longest ago, except for the group that is being shown.
            let old = self
                .tracks
                .iter_mut()
                .filter_map(|track| Some((track.oldest_before(now)?, track)))
                .min_by_key(|(key, _)| *key);
            let (key, track) = match old {
                Some(old) => old,
                // A page that went back can have a lot of data ahead that playback will not reach soon.
                None => self
                    .tracks
                    .iter_mut()
                    .filter_map(|track| Some((track.last_apart_from(now)?, track)))
                    .max_by_key(|(key, _)| *key)
                    .ok_or(MseError::QuotaExceeded)?,
            };
            let before = track.bytes;
            track.cut_group(key, 0, None);
            used -= before - track.bytes;
        }
        Ok(())
    }

    fn ranges(&mut self, ended: bool) -> Vec<Range<Micros>> {
        intersect(
            self.tracks
                .iter_mut()
                .map(|track| track.ranges().to_vec())
                .collect(),
            ended,
        )
    }
}

/// One packet. The first one of a group is a keyframe.
#[derive(Clone)]
struct Frame {
    pts: Micros,
    dts: Micros,
    end: Micros,
    /// How much of the sound lies before `pts` and is outside of the append window.
    cut: Micros,
    keyframe: bool,
    data: Vec<u8>,
}

impl Frame {
    fn duration(&self) -> Micros {
        self.end - self.pts
    }

    fn size(&self) -> usize {
        self.data.len() + PACKET_OVERHEAD
    }
}

/// A keyframe and what depends on it, in the order of decoding.
struct Group {
    config: Arc<Track>,
    frames: Vec<Frame>,
    start: Micros,
    end: Micros,
    /// Where the next group is expected. This is after `end` when newer data replaced the last pictures: these are
    /// removed in the order of decoding, which can take a few with them that lie before the newer data.
    reach: Micros,
}

impl Group {
    fn update_times(&mut self) {
        self.start = self.frames.iter().map(|frame| frame.pts).min().unwrap_or(0);
        self.end = self.frames.iter().map(|frame| frame.end).max().unwrap_or(0);
        self.reach = self.end;
    }
}

/// Where the reader stands in a track.
struct Cursor {
    /// The keyframe of the group and the number of the next packet in it. `None` when it has to be searched at `end`.
    place: Option<(Micros, usize)>,
    /// The end of what was read, or the time that was sought.
    end: Micros,
    /// Nothing was read since the last seek.
    fresh: bool,
    last_dts: Micros,
    /// What the decoder is set up for.
    config: Option<Arc<Track>>,
    /// When newer data replaces the group that is being read, the rest of the old group has to be played up to the
    /// next new keyframe, because decoding can only start there.
    rest: VecDeque<Frame>,
    rest_config: Option<Arc<Track>>,
}

impl Cursor {
    fn at(time: Micros, config: Option<Arc<Track>>) -> Self {
        Self {
            place: None,
            end: time,
            fresh: true,
            last_dts: Micros::MIN,
            config,
            rest: VecDeque::new(),
            rest_config: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Place {
    At(Micros, usize),
    /// The data has not been appended yet.
    Missing,
    /// There is no more data in this track, and none will come.
    Finished,
}

struct TrackBuffer {
    /// The number of the track in its segments.
    file_id: u32,
    /// From the last initialization segment, with a number that no other buffer uses.
    config: Arc<Track>,
    groups: BTreeMap<Micros, Group>,
    bytes: usize,
    last_dts: Option<Micros>,
    last_duration: Option<Micros>,
    highest_end: Option<Micros>,
    /// The keyframe of the group that packets are being added to. `None` is the need random access point flag.
    appending: Option<Micros>,
    /// The group that got the last packet.
    last_appended: Option<Micros>,
    longest: Micros,
    /// The buffered ranges, until something changes.
    ranges: Option<Vec<Range<Micros>>>,
    cursor: Cursor,
}

impl TrackBuffer {
    fn new(id: u32, track: Track) -> Self {
        let file_id = track.id;
        let config = Arc::new(Track { id, ..track });
        Self {
            file_id,
            groups: BTreeMap::new(),
            bytes: 0,
            last_dts: None,
            last_duration: None,
            highest_end: None,
            appending: None,
            last_appended: None,
            longest: 0,
            ranges: None,
            cursor: Cursor::at(0, Some(config.clone())),
            config,
        }
    }

    fn set_config(&mut self, track: Track) {
        self.file_id = track.id;
        let track = Track {
            id: self.config.id,
            ..track
        };
        // Pages append the same segment again after every seek, and that must not restart the decoder.
        if track != *self.config {
            self.config = Arc::new(track);
        }
        self.need_keyframe();
    }

    fn need_keyframe(&mut self) {
        self.appending = None;
    }

    /// How far apart two packets can be without a gap between them.
    fn tolerance(&self) -> Micros {
        (2 * self.longest).min(LONGEST_GAP)
    }

    fn highest_end(&self) -> Option<Micros> {
        // The last groups can overlap by the pictures that are shown before their keyframe, but only the last two.
        self.groups
            .values()
            .rev()
            .take(2)
            .map(|group| group.end)
            .max()
    }

    fn highest_pts(&self) -> Option<Micros> {
        let groups = self.groups.values().rev().take(2);
        groups
            .flat_map(|group| &group.frames)
            .map(|frame| frame.pts)
            .max()
    }

    /// The rest of the coded frame processing algorithm, once it is clear that the packet is kept.
    fn add(&mut self, frame: Frame) {
        // Step 1.13. If last decode timestamp is unset, then remove a coded frame that is overlapped by this one.
        // Step 1.14. Remove existing coded frames in track buffer: from presentation timestamp on when highest end
        // timestamp is not set, and else from highest end timestamp on.
        let start = self.highest_end.unwrap_or(frame.pts);
        if start < frame.end {
            self.replace(start, frame.end, frame.duration());
        }

        // Step 1.16. Add the coded frame to the track buffer.
        self.longest = self.longest.max(frame.duration());
        self.bytes += frame.size();
        // Step 1.19. If highest end timestamp is unset or frame end timestamp is greater than it, then set it.
        self.highest_end = Some(self.highest_end.map_or(frame.end, |end| end.max(frame.end)));
        self.ranges = None;

        let key = match self.appending {
            Some(key) if !frame.keyframe => key,
            _ => {
                // Something at the very same time can be left when it is much longer than the new packet.
                self.cut_group(frame.pts, 0, Some(frame.pts));
                frame.pts
            }
        };
        self.appending = Some(key);
        self.last_appended = Some(key);
        let config = &self.config;
        let group = self.groups.entry(key).or_insert_with(|| Group {
            config: config.clone(),
            frames: Vec::new(),
            start: frame.pts,
            end: frame.end,
            reach: frame.end,
        });
        group.start = group.start.min(frame.pts);
        group.end = group.end.max(frame.end);
        group.reach = group.reach.max(group.end);
        group.frames.push(frame);
    }

    /// Removes packets between two times, and all that depend on them, because new ones of the given length take their
    /// place. Times are often rounded to milliseconds, so a packet counts by a point well inside of it.
    fn replace(&mut self, start: Micros, end: Micros, duration: Micros) {
        let is_replaced = |frame: &Frame| {
            let inside = frame.pts + frame.duration().min(duration) / 2;
            start <= inside && inside < end
        };
        for (key, index) in self.first_matches(start, end, is_replaced) {
            self.cut_group(key, index, Some(start));
        }
    }

    /// The coded frame removal algorithm, for one track.
    fn remove(&mut self, start: Micros, end: Micros) {
        // Step 3.2. If this track buffer has a random access point timestamp that is greater than or equal to end, then
        // update remove end timestamp to that timestamp.
        let end = self
            .groups
            .range(end..)
            .next()
            .map_or(Micros::MAX, |(key, _)| *key);
        // Steps 3.3 and 3.4. Remove all media data from start until the end, and what depends on it.
        for (key, index) in
            self.first_matches(start, end, |frame| start <= frame.pts && frame.pts < end)
        {
            self.cut_group(key, index, None);
        }
        if self
            .cursor
            .rest
            .front()
            .is_some_and(|frame| start <= frame.pts && frame.pts < end)
        {
            self.cursor.rest.clear();
        }
    }

    /// For every group near a time range, the first packet in it that matches.
    fn first_matches(
        &self,
        start: Micros,
        end: Micros,
        matches: impl Fn(&Frame) -> bool,
    ) -> Vec<(Micros, usize)> {
        // A group can reach into the range from before, and with pictures shown before its keyframe also from after.
        // Groups do not overlap otherwise, so one more on each side is enough.
        let first = self
            .groups
            .range(..=start)
            .nth_back(1)
            .map_or(Micros::MIN, |(key, _)| *key);
        let mut found = Vec::new();
        let mut last = false;
        for (key, group) in self.groups.range(first..) {
            if let Some(index) = group.frames.iter().position(&matches) {
                found.push((*key, index));
            }
            if *key >= end {
                if last {
                    break;
                }
                last = true;
            }
        }
        found
    }

    /// Removes the packets of a group from a number on. `replaced` is where newer data starts that takes their place;
    /// the reader then keeps what it needs to get there.
    fn cut_group(&mut self, key: Micros, index: usize, replaced: Option<Micros>) {
        let Some(group) = self.groups.get_mut(&key) else {
            return;
        };
        self.ranges = None;
        let old_end = group.reach;
        let removed = group.frames.split_off(index);
        self.bytes -= removed.iter().map(Frame::size).sum::<usize>();
        if self.appending == Some(key) {
            self.appending = None;
        }

        if let Some((place, next)) = self.cursor.place
            && place == key
        {
            if replaced.is_some() {
                // The packets before the cut stay in the group too, so these are copies.
                let kept = group.frames.iter().skip(next).cloned();
                self.cursor.rest = kept
                    .chain(removed.into_iter().skip(next.saturating_sub(index)))
                    .collect();
                self.cursor.rest_config = Some(group.config.clone());
                self.cursor.place = None;
            } else if index == 0 || next > index {
                self.cursor.place = None;
            }
        }

        if index == 0 {
            self.groups.remove(&key);
        } else {
            group.update_times();
            if let Some(replaced) = replaced {
                group.reach = group.end.max(replaced.min(old_end));
            }
        }
    }

    /// The first group that playback has left behind.
    fn oldest_before(&self, now: Micros) -> Option<Micros> {
        let mut keys = self.groups.range(..=now).map(|(key, _)| *key);
        let first = keys.next()?;
        // The last one of these is being shown.
        keys.next().map(|_| first)
    }

    /// The last group in a range that holds neither the playback position nor the last append.
    fn last_apart_from(&mut self, now: Micros) -> Option<Micros> {
        let tolerance = self.tolerance();
        let appended = self.last_appended;
        let holds =
            |range: &Range<Micros>, time| range.start - tolerance <= time && time <= range.end;
        let ranges = self.ranges();
        // After a seek to a place without data, all that is there has to make way.
        let appended = appended.filter(|_| ranges.iter().any(|range| holds(range, now)));
        let is_used = |range: &Range<Micros>| {
            holds(range, now) || appended.is_some_and(|key| holds(range, key))
        };
        let range = ranges.iter().rev().find(|range| !is_used(range))?.clone();
        self.groups.range(range).next_back().map(|(key, _)| *key)
    }

    fn ranges(&mut self) -> &[Range<Micros>] {
        let tolerance = self.tolerance();
        self.ranges.get_or_insert_with(|| {
            let mut ranges: Vec<Range<Micros>> = Vec::new();
            for group in self.groups.values() {
                match ranges.last_mut() {
                    Some(last) if group.start <= last.end + tolerance => {
                        last.end = last.end.max(group.reach)
                    }
                    _ => ranges.push(group.start..group.reach),
                }
            }
            ranges
        })
    }

    fn ahead(&mut self, time: Micros, ended: bool) -> Option<Ahead> {
        let tolerance = self.tolerance();
        let ranges = self.ranges();
        let last = ranges.last().map(|range| range.end);
        // A range that really holds the time is better than one that just begins or ends near it.
        let found = ranges
            .iter()
            .find(|range| range.contains(&time))
            .or_else(|| {
                ranges.iter().rev().find(|range| {
                    (range.start - tolerance <= time && time <= range.end + tolerance)
                        || (range.start <= START_GAP && time <= range.start)
                })
            });
        match found {
            Some(range) if !ended || last != Some(range.end) => Some(Ahead {
                micros: (range.end - time).max(0),
                to_end: false,
            }),
            None if !ended || last.is_some_and(|last| last > time) => None,
            // A track that has all its data does not hold back the others.
            _ => Some(Ahead {
                micros: Micros::MAX,
                to_end: true,
            }),
        }
    }

    /// The packet to start decoding with, so that `time` can be shown.
    fn find(&self, time: Micros, ended: bool) -> Place {
        let before = self.groups.range(..=time).next_back();
        if let Some((key, group)) = before
            && time < group.end
        {
            return Place::At(*key, 0);
        }
        match self.groups.range(time + 1..).next() {
            Some((key, group)) => {
                if group.start <= time + self.tolerance() || (*key <= START_GAP && before.is_none())
                {
                    Place::At(*key, 0)
                } else {
                    Place::Missing
                }
            }
            None if ended => match before {
                // The last picture stays on screen when sound goes on after it, so a seek there has to show it.
                Some((key, _)) if self.cursor.fresh && self.config.codec.is_video() => {
                    Place::At(*key, 0)
                }
                _ => Place::Finished,
            },
            None => Place::Missing,
        }
    }

    /// Moves the cursor to the next packet, if there is one.
    fn poll(&mut self, ended: bool) -> Place {
        let cursor = &mut self.cursor;
        if let Some(frame) = cursor.rest.front() {
            // Newer data takes over with its first keyframe that has not been passed yet. One that is only a rounding
            // error earlier counts too.
            let from = cursor.end - frame.duration() / 2;
            match self.groups.range(from..=frame.pts.max(from)).next() {
                Some((key, _)) => {
                    cursor.rest.clear();
                    cursor.place = Some((*key, 0));
                }
                None => return Place::At(frame.pts, 0),
            }
        }

        if let Some((key, index)) = self.cursor.place
            && let Some(group) = self.groups.get(&key)
        {
            if index < group.frames.len() {
                return Place::At(key, index);
            }
            match self.groups.range(key + 1..).next() {
                Some((next, following)) => {
                    if following.start > group.reach + self.tolerance() {
                        return Place::Missing;
                    }
                    self.cursor.place = Some((*next, 0));
                    return Place::At(*next, 0);
                }
                None if ended => return Place::Finished,
                None => return Place::Missing,
            }
        }

        let place = self.find(self.cursor.end, ended);
        if let Place::At(key, index) = place {
            self.cursor.place = Some((key, index));
        }
        place
    }

    /// The decoding time of the packet that `poll` found.
    fn next_dts(&self) -> Micros {
        if let Some(frame) = self.cursor.rest.front() {
            return frame.dts;
        }
        let frame = self
            .cursor
            .place
            .and_then(|(key, index)| self.groups.get(&key)?.frames.get(index));
        frame.map_or(self.cursor.end, |frame| frame.dts)
    }

    /// Takes the packet that `poll` found.
    fn take(&mut self) -> Packet {
        let cursor = &mut self.cursor;
        let (frame, config) = if let Some(frame) = cursor.rest.pop_front() {
            (frame, cursor.rest_config.as_ref().unwrap_or(&self.config))
        } else {
            let (key, index) = cursor.place.as_mut().expect("poll() found a packet");
            let group = &self.groups[key];
            let frame = group.frames[*index].clone();
            *index += 1;
            (frame, &group.config)
        };

        let is_new = cursor
            .config
            .as_ref()
            .is_none_or(|old| !Arc::ptr_eq(old, config) && old != config);
        if is_new {
            cursor.config = Some(config.clone());
        }
        cursor.fresh = false;
        cursor.end = cursor.end.max(frame.end);
        cursor.last_dts = cursor.last_dts.max(frame.dts);
        Packet {
            track: self.config.id,
            pts: frame.pts - frame.cut,
            dts: cursor.last_dts,
            duration: frame.duration() + frame.cut,
            keyframe: frame.keyframe,
            data: frame.data,
            new_track: is_new.then(|| config.clone()),
        }
    }
}

/// What may be in a source buffer of this type, and how much of it.
fn kind_and_quota(mime_type: &str) -> Option<(SegmentKind, usize)> {
    let essence = mime_type
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    match essence.as_str() {
        "video/mp4" => Some((SegmentKind::Mp4, VIDEO_QUOTA)),
        "audio/mp4" => Some((SegmentKind::Mp4, AUDIO_QUOTA)),
        "video/webm" => Some((SegmentKind::WebM, VIDEO_QUOTA)),
        "audio/webm" => Some((SegmentKind::WebM, AUDIO_QUOTA)),
        _ => None,
    }
}

/// What is in all of the lists. Once the stream has ended, a list that stops before the others counts up to their end.
fn intersect(mut lists: Vec<Vec<Range<Micros>>>, ended: bool) -> Vec<Range<Micros>> {
    if ended {
        let end = lists
            .iter()
            .filter_map(|list| list.last())
            .map(|range| range.end)
            .max();
        for last in lists.iter_mut().filter_map(|list| list.last_mut()) {
            last.end = end.unwrap_or(last.end);
        }
    }
    lists
        .into_iter()
        .reduce(|first, second| {
            let mut both = Vec::new();
            for a in &first {
                for b in &second {
                    let (start, end) = (a.start.max(b.start), a.end.min(b.end));
                    if start < end {
                        both.push(start..end);
                    }
                }
            }
            both
        })
        .unwrap_or_default()
}

pub fn to_seconds(time: Micros) -> f64 {
    time as f64 / 1e6
}

/// Rounds, and turns infinity into `Micros::MAX`.
pub fn to_micros(seconds: f64) -> Micros {
    (seconds * 1e6).round() as Micros
}

#[cfg(test)]
// Lists of buffered ranges often have just one.
#[allow(clippy::single_range_in_vec_init)]
mod tests {
    use std::thread;
    use std::time::Duration;

    use super::*;
    use crate::{Codec, Look};

    const SECOND: Micros = 1_000_000;
    /// 25 pictures and 50 pieces of sound per second.
    const PICTURE: Micros = 40_000;
    const SOUND: Micros = 20_000;

    fn track(id: u32, codec: Codec, height: u32) -> Track {
        Track {
            id,
            codec,
            setup: Vec::new(),
            width: height * 16 / 9,
            height,
            look: Look::default(),
            sample_rate: 0,
            channels: 0,
        }
    }

    fn init(tracks: &[Track]) -> SegmentEvent {
        SegmentEvent::Init {
            tracks: tracks.to_vec(),
            duration: None,
        }
    }

    fn packet(pts: Micros, dts: Micros, duration: Micros, keyframe: bool, mark: u8) -> Packet {
        Packet {
            track: 1,
            pts,
            dts,
            duration,
            keyframe,
            data: vec![mark; 100],
            new_track: None,
        }
    }

    /// Video in whole seconds, with a keyframe at the start of each.
    fn video(seconds: Range<Micros>, mark: u8) -> SegmentEvent {
        let frames = seconds.start * 25..seconds.end * 25;
        SegmentEvent::Packets(
            frames
                .map(|frame| {
                    packet(
                        frame * PICTURE,
                        frame * PICTURE,
                        PICTURE,
                        frame % 25 == 0,
                        mark,
                    )
                })
                .collect(),
        )
    }

    fn sound(seconds: Range<Micros>, mark: u8) -> SegmentEvent {
        let frames = seconds.start * 50..seconds.end * 50;
        SegmentEvent::Packets(
            frames
                .map(|frame| packet(frame * SOUND, frame * SOUND, SOUND, true, mark))
                .collect(),
        )
    }

    struct Fixture {
        buffers: MediaSourceBuffers,
        id: BufferId,
    }

    impl Fixture {
        fn video() -> Self {
            let buffers = MediaSourceBuffers::new();
            let id = buffers.add_buffer("video/mp4; codecs=\"avc1\"").unwrap();
            let fixture = Self { buffers, id };
            fixture.append(init(&[track(1, Codec::H264, 360)]));
            fixture
        }

        fn append(&self, event: SegmentEvent) {
            append(&self.buffers, self.id, event).unwrap();
        }

        fn buffered(&self) -> Vec<Range<Micros>> {
            self.buffers.buffered(self.id)
        }

        fn read(&self, count: usize) -> Vec<Packet> {
            read(&mut self.buffers.reader().unwrap(), count)
        }
    }

    fn append(
        buffers: &MediaSourceBuffers,
        id: BufferId,
        event: SegmentEvent,
    ) -> Result<(), MseError> {
        let result = buffers.lock().process(id, vec![event]);
        buffers.shared.changed.notify_all();
        result
    }

    fn read(reader: &mut Reader, count: usize) -> Vec<Packet> {
        (0..count)
            .map(|_| reader.next_packet().unwrap().unwrap())
            .collect()
    }

    /// Whether the next read would wait.
    fn is_waiting(reader: &mut Reader) -> bool {
        reader.buffers.interrupt();
        match reader.next_packet() {
            Err(error) => error.kind() == io::ErrorKind::Interrupted,
            Ok(_) => false,
        }
    }

    fn times(packets: &[Packet]) -> Vec<Micros> {
        packets.iter().map(|packet| packet.pts / 1000).collect()
    }

    #[test]
    fn plays_what_was_appended() {
        let fixture = Fixture::video();
        fixture.append(video(0..2, 1));
        assert_eq!(fixture.buffered(), [0..2 * SECOND]);
        let mut reader = fixture.buffers.reader().unwrap();
        assert_eq!(reader.tracks().len(), 1);
        assert_eq!(reader.duration(), None);
        let packets = read(&mut reader, 50);
        assert_eq!(packets[49].pts, 2 * SECOND - PICTURE);
        assert!(packets.iter().all(|packet| packet.new_track.is_none()));
        assert_eq!(packets.iter().filter(|packet| packet.keyframe).count(), 2);
        assert!(is_waiting(&mut reader));

        fixture.append(video(2..3, 1));
        assert_eq!(read(&mut reader, 25)[0].pts, 2 * SECOND);
        fixture.buffers.end(EndOfStream::Complete);
        assert_eq!(reader.next_packet().unwrap(), None);
        assert_eq!(reader.duration(), Some(3 * SECOND));

        // A page can go on after the end.
        fixture.buffers.reopen();
        fixture.append(video(3..4, 1));
        assert_eq!(read(&mut reader, 25)[24].pts, 4 * SECOND - PICTURE);
    }

    #[test]
    fn waits_for_data_and_can_be_interrupted() {
        let fixture = Fixture::video();
        let mut reader = fixture.buffers.reader().unwrap();
        let thread = thread::spawn(move || {
            let first = reader.next_packet().map(|packet| packet.unwrap().pts);
            let second = reader.next_packet().map_err(|error| error.kind());
            reader.seek(SECOND).unwrap();
            let third = reader.next_packet().unwrap().unwrap().pts;
            let last = reader.next_packet().map_err(|error| error.kind());
            (
                first.unwrap(),
                second.unwrap_err(),
                third,
                last.unwrap_err(),
            )
        });
        let pause = || thread::sleep(Duration::from_millis(30));
        pause();
        fixture.append(SegmentEvent::Packets(vec![packet(0, 0, PICTURE, true, 1)]));
        pause();
        fixture.buffers.interrupt();
        pause();
        fixture.append(SegmentEvent::Packets(vec![packet(
            SECOND, SECOND, PICTURE, true, 1,
        )]));
        pause();
        fixture.buffers.close();
        assert_eq!(
            thread.join().unwrap(),
            (
                0,
                io::ErrorKind::Interrupted,
                SECOND,
                io::ErrorKind::BrokenPipe
            )
        );
    }

    #[test]
    fn stops_at_a_gap() {
        let fixture = Fixture::video();
        fixture.append(video(0..1, 1));
        fixture.append(video(3..4, 1));
        assert_eq!(fixture.buffered(), [0..SECOND, 3 * SECOND..4 * SECOND]);
        let mut reader = fixture.buffers.reader().unwrap();
        read(&mut reader, 25);
        assert!(is_waiting(&mut reader));
        // Even when the stream has ended, a gap is not its end.
        fixture.buffers.end(EndOfStream::Complete);
        assert!(is_waiting(&mut reader));
        fixture.append(video(1..3, 1));
        assert_eq!(
            read(&mut reader, 75).last().unwrap().pts,
            4 * SECOND - PICTURE
        );
        assert_eq!(reader.next_packet().unwrap(), None);
    }

    #[test]
    fn seeks_to_keyframes() {
        let fixture = Fixture::video();
        fixture.append(video(0..4, 1));
        let mut reader = fixture.buffers.reader().unwrap();
        assert_eq!(reader.seek(2_500_000).unwrap(), 2 * SECOND);
        assert_eq!(read(&mut reader, 1)[0].pts, 2 * SECOND);
        assert_eq!(reader.seek(SECOND).unwrap(), SECOND);
        assert_eq!(read(&mut reader, 1)[0].pts, SECOND);

        // Outside of the data the reader waits, and starts at the keyframe before the place.
        assert_eq!(reader.seek(10_500_000).unwrap(), 10_500_000);
        assert!(is_waiting(&mut reader));
        fixture.append(video(10..11, 1));
        assert_eq!(read(&mut reader, 1)[0].pts, 10 * SECOND);

        // A seek to the end shows the last picture.
        fixture.buffers.end(EndOfStream::Complete);
        assert_eq!(reader.seek(11 * SECOND).unwrap(), 10 * SECOND);
        assert_eq!(read(&mut reader, 25)[24].pts, 11 * SECOND - PICTURE);
        assert_eq!(reader.next_packet().unwrap(), None);
    }

    #[test]
    fn needs_a_keyframe_first() {
        let fixture = Fixture::video();
        let SegmentEvent::Packets(mut packets) = video(0..2, 1) else {
            unreachable!()
        };
        packets.drain(..5);
        fixture.append(SegmentEvent::Packets(packets));
        assert_eq!(fixture.buffered(), [SECOND..2 * SECOND]);
    }

    #[test]
    fn tolerates_rounded_times() {
        // WebM has milliseconds: 30 pictures per second start at 0, 33, 67, 100 and so on.
        let fixture = Fixture::video();
        let frame = |frame: Micros, mark| {
            let pts = (frame * 1000 + 15) / 30 * 1000;
            packet(pts, pts, 33_333, frame % 30 == 0, mark)
        };
        fixture.append(SegmentEvent::Packets(
            (30..60).map(|n| frame(n, 1)).collect(),
        ));
        fixture.append(SegmentEvent::Packets(
            (0..30).map(|n| frame(n, 1)).collect(),
        ));
        assert_eq!(fixture.buffered(), [0..1_967_000 + 33_333]);
        assert_eq!(fixture.read(60).len(), 60);
    }

    #[test]
    fn replaces_overlapping_data() {
        let fixture = Fixture::video();
        fixture.append(video(0..4, 1));
        fixture.append(video(1..3, 2));
        assert_eq!(fixture.buffered(), [0..4 * SECOND]);
        let marks: Vec<u8> = fixture
            .read(100)
            .iter()
            .map(|packet| packet.data[0])
            .collect();
        assert!(marks[..25].iter().all(|mark| *mark == 1));
        assert!(marks[25..75].iter().all(|mark| *mark == 2));
        assert!(marks[75..].iter().all(|mark| *mark == 1));
    }

    #[test]
    fn replacing_the_start_of_a_group_removes_what_depends_on_it() {
        let fixture = Fixture::video();
        fixture.append(video(0..2, 1));
        let start = 10 * PICTURE;
        fixture.append(SegmentEvent::Packets(vec![
            packet(start, start, PICTURE, true, 2),
            packet(start + PICTURE, start + PICTURE, PICTURE, false, 2),
        ]));
        assert_eq!(fixture.buffered(), [0..12 * PICTURE, SECOND..2 * SECOND]);
    }

    #[test]
    fn replaces_reordered_pictures() {
        // Decoded as 0 3 1 2, 6 4 5 and so on. The new keyframe at 5 removes 6, and with it 4.
        let fixture = Fixture::video();
        let order = [0, 3, 1, 2, 6, 4, 5, 9, 7, 8];
        let old = order.iter().enumerate().map(|(index, pts)| {
            packet(
                pts * PICTURE,
                (index as Micros - 1) * PICTURE,
                PICTURE,
                index == 0,
                1,
            )
        });
        fixture.append(SegmentEvent::Packets(old.collect()));
        assert_eq!(fixture.buffered(), [0..10 * PICTURE]);
        let new = (5..12).map(|n| packet(n * PICTURE, n * PICTURE, PICTURE, n == 5, 2));
        fixture.append(SegmentEvent::Packets(new.collect()));
        // The lost picture does not make a hole that would stop playback.
        assert_eq!(fixture.buffered(), [0..12 * PICTURE]);
        assert_eq!(
            times(&fixture.read(11)),
            [0, 120, 40, 80, 200, 240, 280, 320, 360, 400, 440]
        );
    }

    #[test]
    fn plays_the_old_group_until_the_next_new_keyframe() {
        let fixture = Fixture::video();
        fixture.append(video(0..4, 1));
        let mut reader = fixture.buffers.reader().unwrap();
        read(&mut reader, 30);
        // The reader stands inside the second group when another quality replaces it.
        fixture.append(init(&[track(7, Codec::H264, 720)]));
        let SegmentEvent::Packets(packets) = video(1..3, 2) else {
            unreachable!()
        };
        let packets = packets
            .into_iter()
            .map(|packet| Packet { track: 7, ..packet });
        fixture.append(SegmentEvent::Packets(packets.collect()));

        let rest = read(&mut reader, 20);
        assert!(
            rest.iter()
                .all(|packet| packet.data[0] == 1 && packet.new_track.is_none())
        );
        assert_eq!(rest[19].pts, 2 * SECOND - PICTURE);
        let new = read(&mut reader, 25);
        assert_eq!((new[0].pts, new[0].data[0]), (2 * SECOND, 2));
        assert_eq!(new[0].new_track.as_ref().unwrap().height, 720);
        assert_eq!(new[0].track, new[0].new_track.as_ref().unwrap().id);
        assert!(new[1].new_track.is_none());
        // And back to the old quality after it.
        let old = read(&mut reader, 25);
        assert_eq!(old[0].new_track.as_ref().unwrap().height, 360);
    }

    #[test]
    fn the_same_setup_again_does_not_restart_the_decoder() {
        let fixture = Fixture::video();
        fixture.append(video(0..1, 1));
        fixture.append(init(&[track(1, Codec::H264, 360)]));
        fixture.append(video(1..2, 1));
        assert!(
            fixture
                .read(50)
                .iter()
                .all(|packet| packet.new_track.is_none())
        );
    }

    #[test]
    fn decoding_times_never_go_back() {
        // The second quality starts with decoding times before the last one of the first.
        let fixture = Fixture::video();
        fixture.append(video(0..1, 1));
        let new = (0..25).map(|n| {
            let pts = SECOND + n * PICTURE;
            packet(pts, pts - 3 * PICTURE, PICTURE, n == 0, 2)
        });
        fixture.append(SegmentEvent::Packets(new.collect()));
        let packets = fixture.read(50);
        assert!(packets.is_sorted_by_key(|packet| packet.dts));
        assert!(packets.is_sorted_by_key(|packet| packet.pts));
    }

    #[test]
    fn removes_up_to_the_next_keyframe() {
        let fixture = Fixture::video();
        fixture.append(video(0..5, 1));
        fixture
            .buffers
            .remove(fixture.id, 1_200_000..2_400_000)
            .unwrap();
        assert_eq!(fixture.buffered(), [0..1_200_000, 3 * SECOND..5 * SECOND]);
        fixture.buffers.remove(fixture.id, 0..Micros::MAX).unwrap();
        assert!(fixture.buffered().is_empty());
        assert_eq!(fixture.buffers.lock().buffers[0].tracks[0].bytes, 0);
    }

    #[test]
    fn the_reader_waits_where_data_was_removed() {
        let fixture = Fixture::video();
        fixture.append(video(0..3, 1));
        let mut reader = fixture.buffers.reader().unwrap();
        read(&mut reader, 30);
        fixture.buffers.remove(fixture.id, 0..Micros::MAX).unwrap();
        assert!(is_waiting(&mut reader));
        // Decoding has to start again at the keyframe, before what was read last.
        fixture.append(video(1..3, 2));
        let packets = read(&mut reader, 50);
        assert_eq!(packets[0].pts, SECOND);
        assert!(packets.is_sorted_by_key(|packet| packet.dts));
    }

    #[test]
    fn moves_times_by_the_offset() {
        let fixture = Fixture::video();
        fixture
            .buffers
            .set_timestamp_offset(fixture.id, 10 * SECOND)
            .unwrap();
        fixture.append(video(0..1, 1));
        assert_eq!(fixture.buffered(), [10 * SECOND..11 * SECOND]);
        assert_eq!(
            fixture.buffers.timestamp_offset(fixture.id),
            Ok(10 * SECOND)
        );
        assert!(fixture.buffers.duration().is_infinite());
    }

    #[test]
    fn sequence_mode_puts_segments_together() {
        let fixture = Fixture::video();
        fixture
            .buffers
            .set_mode(fixture.id, AppendMode::Sequence)
            .unwrap();
        fixture.append(video(5..6, 1));
        assert_eq!(
            fixture.buffers.timestamp_offset(fixture.id),
            Ok(-5 * SECOND)
        );
        // A jump in the times starts a new group, which is placed after the last one.
        fixture.append(video(20..21, 2));
        fixture.append(video(3..4, 3));
        assert_eq!(fixture.buffered(), [0..3 * SECOND]);
        fixture
            .buffers
            .set_timestamp_offset(fixture.id, 10 * SECOND)
            .unwrap();
        fixture.append(video(0..1, 4));
        assert_eq!(
            fixture.buffered(),
            [0..3 * SECOND, 10 * SECOND..11 * SECOND]
        );
        fixture.buffers.reset_parser(fixture.id).unwrap();
        fixture.append(video(0..1, 5));
        assert_eq!(fixture.buffered()[1], 10 * SECOND..12 * SECOND);
    }

    #[test]
    fn keeps_only_the_append_window() {
        let fixture = Fixture::video();
        let window = SECOND + PICTURE..3 * SECOND - PICTURE;
        fixture
            .buffers
            .set_append_window(fixture.id, window)
            .unwrap();
        fixture.append(video(0..5, 1));
        // The first group starts with a keyframe outside of the window.
        assert_eq!(fixture.buffered(), [2 * SECOND..3 * SECOND - PICTURE]);
    }

    #[test]
    fn sound_before_the_window_is_cut() {
        let buffers = MediaSourceBuffers::new();
        let id = buffers.add_buffer("audio/webm; codecs=opus").unwrap();
        append(&buffers, id, init(&[track(1, Codec::Opus, 0)])).unwrap();
        let packets =
            (0..50).map(|n| packet(n * SOUND - 26_500, n * SOUND - 26_500, SOUND, true, 1));
        append(&buffers, id, SegmentEvent::Packets(packets.collect())).unwrap();
        assert_eq!(buffers.buffered(id), [0..SECOND - 26_500]);
        let first = read(&mut buffers.reader().unwrap(), 1).remove(0);
        assert_eq!((first.pts, first.duration), (-6_500, SOUND));
    }

    fn two_buffers() -> (MediaSourceBuffers, BufferId, BufferId) {
        let buffers = MediaSourceBuffers::new();
        let video = buffers.add_buffer("video/webm").unwrap();
        let sound = buffers.add_buffer("audio/webm").unwrap();
        append(&buffers, video, init(&[track(1, Codec::Vp9, 360)])).unwrap();
        assert!(buffers.tracks().is_none());
        assert!(buffers.is_active(video) && !buffers.is_active(sound));
        append(&buffers, sound, init(&[track(1, Codec::Opus, 0)])).unwrap();
        (buffers, video, sound)
    }

    #[test]
    fn mixes_two_buffers() {
        let (buffers, video_id, sound_id) = two_buffers();
        append(&buffers, video_id, video(0..4, 1)).unwrap();
        append(&buffers, sound_id, sound(0..2, 2)).unwrap();
        assert_eq!(buffers.buffered_by_all(), [0..2 * SECOND]);
        let mut reader = buffers.reader().unwrap();
        let [first, second] = reader.tracks() else {
            panic!("two tracks expected")
        };
        assert_ne!(first.id, second.id);

        // The video stops soon after the sound does.
        let mut packets = Vec::new();
        while !is_waiting_or(&mut reader, &mut packets) {}
        assert!(packets.is_sorted_by_key(|packet| packet.dts));
        assert_eq!(
            packets.iter().filter(|packet| packet.data[0] == 2).count(),
            100
        );
        let last = packets.last().unwrap().pts;
        assert!((2 * SECOND..=2 * SECOND + LEAD).contains(&last), "{last}");

        // After the end the shorter track does not matter any more.
        buffers.end(EndOfStream::Complete);
        assert_eq!(buffers.buffered_by_all(), [0..4 * SECOND]);
        while let Some(packet) = reader.next_packet().unwrap() {
            packets.push(packet);
        }
        assert_eq!(packets.len(), 200);

        // A seek behind the end of the sound finds the video alone.
        assert_eq!(reader.seek(3_500_000).unwrap(), 3 * SECOND);
        assert_eq!(read(&mut reader, 25)[24].pts, 4 * SECOND - PICTURE);
        assert_eq!(reader.next_packet().unwrap(), None);
    }

    fn is_waiting_or(reader: &mut Reader, packets: &mut Vec<Packet>) -> bool {
        reader.buffers.interrupt();
        match reader.next_packet() {
            Ok(packet) => {
                packets.extend(packet);
                false
            }
            Err(_) => true,
        }
    }

    #[test]
    fn tells_how_much_is_ahead() {
        let (buffers, video_id, sound_id) = two_buffers();
        assert_eq!(buffers.ahead(0), None);
        append(&buffers, video_id, video(0..4, 1)).unwrap();
        assert_eq!(buffers.ahead(0), None);
        append(&buffers, sound_id, sound(0..2, 2)).unwrap();
        let ahead = |micros, to_end| Some(Ahead { micros, to_end });
        assert_eq!(buffers.ahead(0), ahead(2 * SECOND, false));
        assert_eq!(buffers.ahead(1_500_000), ahead(500_000, false));
        assert_eq!(buffers.ahead(2 * SECOND), ahead(0, false));
        assert_eq!(buffers.ahead(3 * SECOND), None);
        buffers.end(EndOfStream::Complete);
        assert_eq!(buffers.ahead(0), ahead(4 * SECOND, true));
        assert_eq!(buffers.ahead(3 * SECOND), ahead(SECOND, true));
        assert_eq!(buffers.ahead(4 * SECOND), ahead(0, true));
    }

    #[test]
    fn a_late_start_plays_from_0() {
        let fixture = Fixture::video();
        let start = 300_000;
        let packets = (0..25).map(|n| packet(start + n * PICTURE, n * PICTURE, PICTURE, n == 0, 1));
        fixture.append(SegmentEvent::Packets(packets.collect()));
        assert_eq!(fixture.buffers.ahead(0).unwrap().micros, start + SECOND);
        assert_eq!(fixture.read(1)[0].pts, start);
    }

    #[test]
    fn makes_room() {
        let fixture = Fixture::video();
        fixture.append(video(0..10, 1));
        let size = 25 * (100 + PACKET_OVERHEAD);
        let make_room = |seconds, now| {
            // As much as if the quota was ten seconds.
            fixture.buffers.lock().buffers[0].quota = 10 * size;
            fixture.buffers.make_room(fixture.id, seconds * size, now)
        };
        make_room(0, 5 * SECOND).unwrap();
        assert_eq!(fixture.buffered(), [0..10 * SECOND]);
        make_room(3, 5_500_000).unwrap();
        assert_eq!(fixture.buffered(), [3 * SECOND..10 * SECOND]);
        // The group that is being shown stays, and so does all after it.
        assert_eq!(make_room(7, 5_500_000), Err(MseError::QuotaExceeded));
        assert_eq!(fixture.buffered(), [5 * SECOND..10 * SECOND]);
        assert_eq!(make_room(11, 5_500_000), Err(MseError::QuotaExceeded));

        // After a seek back to a place without data, the last data goes first.
        make_room(7, SECOND).unwrap();
        assert_eq!(fixture.buffered(), [5 * SECOND..8 * SECOND]);
        fixture.append(video(1..2, 1));
        make_room(9, SECOND).unwrap();
        assert_eq!(fixture.buffered(), [SECOND..2 * SECOND]);
    }

    #[test]
    fn duration_follows_the_data() {
        let fixture = Fixture::video();
        assert!(fixture.buffers.duration().is_infinite());
        fixture.append(video(0..3, 1));
        assert_eq!(
            fixture.buffers.set_duration(2.0),
            Err(MseError::InvalidState)
        );
        // The last picture is longer than that.
        assert_eq!(fixture.buffers.set_duration(2.99), Ok(3.0));
        fixture.append(video(3..5, 1));
        assert_eq!(fixture.buffers.duration(), 5.0);
        fixture.buffers.set_duration(9.25).unwrap();
        assert_eq!(fixture.buffers.duration(), 9.25);
        fixture.buffers.end(EndOfStream::Complete);
        assert_eq!(fixture.buffers.duration(), 5.0);
    }

    #[test]
    fn checks_later_initialization_segments() {
        let fixture = Fixture::video();
        let try_init = |tracks: &[Track]| append(&fixture.buffers, fixture.id, init(tracks));
        let video_track = track(1, Codec::H264, 360);
        assert!(try_init(&[]).is_err());
        assert!(try_init(&[video_track.clone(), track(2, Codec::Aac, 0)]).is_err());
        assert!(try_init(&[track(1, Codec::Aac, 0)]).is_err());
        assert!(try_init(&[track(1, Codec::Vp9, 360)]).is_err());
        assert!(try_init(&[track(9, Codec::H264, 720)]).is_ok());
        fixture
            .buffers
            .change_type(fixture.id, "video/webm")
            .unwrap();
        assert!(try_init(&[track(1, Codec::Vp9, 360)]).is_ok());
        assert!(try_init(&[video_track]).is_err());
        assert_eq!(
            fixture.buffers.change_type(fixture.id, "video/ogg"),
            Err(MseError::NotSupported)
        );
    }

    #[test]
    fn a_page_can_end_with_an_error() {
        let fixture = Fixture::video();
        fixture.append(video(0..1, 1));
        let mut reader = fixture.buffers.reader().unwrap();
        fixture.buffers.end(EndOfStream::NetworkError);
        read(&mut reader, 25);
        assert_eq!(
            reader.next_packet().unwrap_err().kind(),
            io::ErrorKind::Other
        );
    }

    #[test]
    fn unknown_types_and_buffers() {
        let buffers = MediaSourceBuffers::new();
        assert_eq!(buffers.add_buffer("audio/ogg"), Err(MseError::NotSupported));
        assert_eq!(
            buffers.append(BufferId(3), &[]),
            Err(MseError::InvalidState)
        );
        let id = buffers.add_buffer(" Video/MP4 ;codecs=x").unwrap();
        buffers.remove_buffer(id);
        assert_eq!(buffers.make_room(id, 1, 0), Err(MseError::InvalidState));
    }

    /// Appends, removals and seeks in random order must never give the decoder a packet without the one before it.
    #[test]
    fn what_is_read_can_always_be_decoded() {
        for seed in 1..60u64 {
            let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut random = |limit: i64| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state % limit as u64) as i64
            };
            let fixture = Fixture::video();
            let mut reader = fixture.buffers.reader().unwrap();
            let mut last: Option<(Vec<u8>, usize)> = None;
            let mut dts = Micros::MIN;
            for step in 0..300 {
                match random(8) {
                    0..=2 => {
                        // Groups of any length, at times that need not fit those before, with pictures out of order.
                        let start = random(400) * PICTURE / 2;
                        let length = 1 + random(30);
                        let reorder = random(2) == 1;
                        let packets = (0..length).map(|index| {
                            let shown = match (reorder, index % 3) {
                                (false, _) | (true, 0) => index,
                                (true, 1) => index + 1,
                                (true, _) => index - 1,
                            };
                            let mut packet = packet(
                                start + shown * PICTURE,
                                start + (index - 1) * PICTURE,
                                PICTURE,
                                index == 0,
                                step as u8,
                            );
                            packet.data = vec![step as u8, (step >> 8) as u8, index as u8];
                            packet
                        });
                        fixture.append(SegmentEvent::Packets(packets.collect()));
                        if random(4) == 0 {
                            fixture.buffers.reset_parser(fixture.id).unwrap();
                        }
                    }
                    3 => {
                        let start = random(200) * PICTURE;
                        let range = start..start + (1 + random(60)) * PICTURE;
                        fixture.buffers.remove(fixture.id, range).unwrap();
                    }
                    4 => {
                        reader.seek(random(200) * PICTURE).unwrap();
                        dts = Micros::MIN;
                    }
                    _ => {
                        for _ in 0..random(40) {
                            fixture.buffers.interrupt();
                            let Ok(Some(packet)) = reader.next_packet() else {
                                break;
                            };
                            let index = usize::from(packet.data[2]);
                            let append = packet.data[..2].to_vec();
                            assert_eq!(packet.keyframe, index == 0);
                            if index > 0 {
                                let before = Some((append.clone(), index - 1));
                                assert_eq!(last, before, "seed {seed}, step {step}");
                            }
                            assert!(packet.dts >= dts);
                            dts = packet.dts;
                            last = Some((append, index));
                        }
                    }
                }
                let lock = fixture.buffers.lock();
                let track = &lock.buffers[0].tracks[0];
                let frames = track.groups.values().flat_map(|group| &group.frames);
                assert_eq!(track.bytes, frames.map(Frame::size).sum::<usize>());
            }

            // Nothing that happened before stops a full replacement from playing.
            fixture.buffers.reset_parser(fixture.id).unwrap();
            fixture.append(video(0..20, 1));
            assert_eq!(fixture.buffered(), [0..20 * SECOND]);
            fixture.buffers.end(EndOfStream::Complete);
            reader.seek(0).unwrap();
            assert_eq!(read(&mut reader, 500)[499].pts, 20 * SECOND - PICTURE);
            assert_eq!(reader.next_packet().unwrap(), None);
        }
    }
}
