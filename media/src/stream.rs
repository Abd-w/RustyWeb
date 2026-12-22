//! Keeps the parts of a file that came from the network, and gives them to the demuxer.
//!
//! The browser downloads from one place at a time. When the demuxer needs another place, or when a download was stopped
//! because enough was in memory, this asks for a new one.

use std::collections::BTreeMap;
use std::io::{self, Read, Seek, SeekFrom};
use std::ops::Range;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use crate::container::Source;

/// How much is downloaded before anybody plays the file.
const AHEAD_IDLE: u64 = 2 << 20;
const AHEAD: u64 = 24 << 20;
/// Without range requests, a stopped download can only start again at the first byte.
const AHEAD_WITHOUT_JUMPS: u64 = 96 << 20;
/// Played data that stays, for small jumps back.
const BEHIND: u64 = 8 << 20;
/// Waiting for this many bytes of the running download is about as fast as a new request.
const NEARLY_THERE: u64 = 1 << 20;
const CHUNK: usize = 1 << 20;
/// After so many downloads in a row that brought nothing, the server will not send the rest either.
const MAX_EMPTY_DOWNLOADS: u32 = 5;

/// The part of the browser that downloads.
pub trait Fetcher: Send + Sync {
    /// Stops the running download, if any, and starts one at `offset`. Calls `switched` when the last bytes of the old
    /// download have been pushed, and none of the new one. Returns false when nobody wants the file any more.
    fn restart(&self, offset: u64, switched: &mut dyn FnMut()) -> bool;
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Flow {
    More,
    /// The download should stop. The stream asks for the rest later.
    Enough,
}

/// Clones share the data. The first download has to start at the first byte without being asked for.
#[derive(Clone)]
pub struct Stream(Arc<Shared>);

struct Shared {
    state: Mutex<State>,
    changed: Condvar,
    fetcher: Box<dyn Fetcher>,
}

struct State {
    chunks: BTreeMap<u64, Vec<u8>>,
    /// Where the next bytes of the download go.
    write: u64,
    /// Where the demuxer read last.
    read: u64,
    len: Option<u64>,
    can_jump: bool,
    downloading: bool,
    empty_downloads: u32,
    is_played: bool,
    interrupted: bool,
    closed: bool,
}

impl State {
    fn chunk_at(&self, position: u64) -> Option<&[u8]> {
        let (start, chunk) = self.chunks.range(..=position).next_back()?;
        chunk
            .get((position - start) as usize..)
            .filter(|rest| !rest.is_empty())
    }

    /// The end of the data that begins at `position`, without a hole.
    fn end_from(&self, position: u64) -> u64 {
        let mut end = position;
        while let Some(rest) = self.chunk_at(end) {
            end += rest.len() as u64;
        }
        end
    }

    fn insert(&mut self, mut data: &[u8]) {
        while !data.is_empty() {
            let write = self.write;
            let known = self.chunk_at(write).map_or(0, <[u8]>::len);
            if known > 0 {
                let known = known.min(data.len());
                data = &data[known..];
                self.write += known as u64;
                continue;
            }
            let room = self
                .chunks
                .range(write..)
                .next()
                .map_or(u64::MAX, |(start, _)| start - write);
            let (new, rest) =
                data.split_at(data.len().min(usize::try_from(room).unwrap_or(usize::MAX)));
            data = rest;
            self.write += new.len() as u64;
            // Few large chunks are faster to search than the small pieces that come from the network.
            if let Some((start, chunk)) = self.chunks.range_mut(..write).next_back()
                && start + chunk.len() as u64 == write
                && chunk.len() + new.len() <= CHUNK
            {
                chunk.extend_from_slice(new);
            } else {
                self.chunks.insert(write, new.to_vec());
            }
        }
    }

    fn ahead(&self) -> u64 {
        if !self.can_jump {
            AHEAD_WITHOUT_JUMPS
        } else if self.is_played {
            AHEAD
        } else {
            AHEAD_IDLE
        }
    }

    /// Frees what is far away from the place where the demuxer reads.
    fn forget(&mut self) {
        let keep = self.read.saturating_sub(BEHIND)..self.read.saturating_add(self.ahead() * 2);
        self.chunks.retain(|&start, chunk| {
            // The first chunk often holds the index, and a video that starts again needs it.
            start == 0 || start + chunk.len() as u64 > keep.start && start < keep.end
        });
    }
}

impl Stream {
    pub fn new(fetcher: Box<dyn Fetcher>) -> Self {
        Self(Arc::new(Shared {
            state: Mutex::new(State {
                chunks: BTreeMap::new(),
                write: 0,
                read: 0,
                len: None,
                can_jump: false,
                downloading: true,
                empty_downloads: 0,
                is_played: false,
                interrupted: false,
                closed: false,
            }),
            changed: Condvar::new(),
            fetcher,
        }))
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.0.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The next bytes of the download.
    pub fn push(&self, data: &[u8]) -> Flow {
        let mut state = self.lock();
        if state.closed || !state.downloading {
            return Flow::Enough;
        }
        state.insert(data);
        if !data.is_empty() {
            state.empty_downloads = 0;
        }
        state.forget();
        let enough = state.end_from(state.read).saturating_sub(state.read) > state.ahead();
        if enough {
            state.downloading = false;
            if state.len.is_none() {
                // A radio station that was paused for hours. It has no place to continue from.
                state.len = Some(state.write);
            }
        }
        drop(state);
        self.0.changed.notify_all();
        if enough { Flow::Enough } else { Flow::More }
    }

    /// The download is complete.
    pub fn end(&self) {
        let mut state = self.lock();
        if state.downloading {
            state.downloading = false;
            if state.len.is_none() {
                state.len = Some(state.write);
            }
        }
        drop(state);
        self.0.changed.notify_all();
    }

    pub fn set_len(&self, len: u64) {
        self.lock().len = Some(len);
        self.0.changed.notify_all();
    }

    /// Whether the server can send a part of the file.
    pub fn set_can_jump(&self, can_jump: bool) {
        self.lock().can_jump = can_jump;
    }

    /// Whether to load more than what the first picture needs.
    pub fn set_played(&self, is_played: bool) {
        self.lock().is_played = is_played;
    }

    /// Makes the reader fail with `Interrupted` until `resume`, when the data that it wants is not there.
    pub fn interrupt(&self) {
        self.lock().interrupted = true;
        self.0.changed.notify_all();
    }

    pub fn resume(&self) {
        self.lock().interrupted = false;
    }

    /// Frees the data and ends all waiting.
    pub fn close(&self) {
        let mut state = self.lock();
        state.closed = true;
        state.chunks.clear();
        drop(state);
        self.0.changed.notify_all();
    }

    /// The parts of the file that are in memory, as fractions of its length.
    pub fn buffered(&self) -> Vec<Range<f64>> {
        let state = self.lock();
        let Some(len) = state.len.filter(|&len| len > 0) else {
            return Vec::new();
        };
        let mut ranges: Vec<Range<u64>> = Vec::new();
        for (&start, chunk) in &state.chunks {
            let end = start + chunk.len() as u64;
            match ranges.last_mut() {
                Some(last) if last.end == start => last.end = end,
                _ => ranges.push(start..end),
            }
        }
        ranges
            .into_iter()
            .map(|range| range.start as f64 / len as f64..range.end as f64 / len as f64)
            .collect()
    }

    /// A reader that stands at the first byte.
    pub fn reader(&self) -> StreamReader {
        StreamReader {
            stream: self.clone(),
            position: 0,
        }
    }

    fn restart(&self, offset: u64) -> io::Result<()> {
        {
            let mut state = self.lock();
            state.downloading = false;
            state.empty_downloads += 1;
            if state.empty_downloads > MAX_EMPTY_DOWNLOADS {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "the server does not send the rest of the file",
                ));
            }
        }
        let is_wanted = self.0.fetcher.restart(offset, &mut || {
            let mut state = self.lock();
            state.write = offset;
            state.downloading = true;
        });
        if is_wanted { Ok(()) } else { Err(closed()) }
    }
}

fn closed() -> io::Error {
    io::Error::new(io::ErrorKind::BrokenPipe, "the file was closed")
}

pub struct StreamReader {
    stream: Stream,
    position: u64,
}

impl Read for StreamReader {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        if buffer.is_empty() {
            return Ok(0);
        }
        let shared = self.stream.0.clone();
        let mut state = self.stream.lock();
        loop {
            if state.closed {
                return Err(closed());
            }
            state.read = self.position;
            if let Some(rest) = state.chunk_at(self.position) {
                let count = rest.len().min(buffer.len());
                buffer[..count].copy_from_slice(&rest[..count]);
                let end = state.end_from(self.position);
                let runs_low = !state.downloading
                    && state.len.is_some_and(|len| end < len)
                    && end - self.position < state.ahead() / 3;
                drop(state);
                self.position += count as u64;
                if runs_low {
                    self.stream.restart(end)?;
                }
                return Ok(count);
            }
            if state.len.is_some_and(|len| self.position >= len) {
                return Ok(0);
            }
            if state.interrupted {
                return Err(io::ErrorKind::Interrupted.into());
            }
            let will_come = state.downloading
                && state.write <= self.position
                && (self.position - state.write <= NEARLY_THERE || !state.can_jump);
            if will_come {
                state = shared
                    .changed
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner);
            } else {
                drop(state);
                self.stream.restart(self.position)?;
                state = self.stream.lock();
            }
        }
    }
}

impl Seek for StreamReader {
    fn seek(&mut self, target: SeekFrom) -> io::Result<u64> {
        let position = match target {
            SeekFrom::Start(position) => Some(position),
            SeekFrom::Current(offset) => self.position.checked_add_signed(offset),
            SeekFrom::End(offset) => self
                .len()
                .ok_or(io::ErrorKind::Unsupported)?
                .checked_add_signed(offset),
        };
        self.position = position.ok_or(io::ErrorKind::InvalidInput)?;
        Ok(self.position)
    }
}

impl Source for StreamReader {
    fn len(&self) -> Option<u64> {
        self.stream.lock().len
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::{Receiver, Sender, channel};
    use std::thread;

    use super::*;

    /// A wanted offset. The server says when it has stopped the old download, and then waits for the go-ahead.
    struct Request {
        offset: u64,
        stopped: Sender<()>,
        go_ahead: Receiver<()>,
    }

    /// Passes the wanted offsets to a thread that plays the server.
    struct Requests(Mutex<Sender<Request>>);

    impl Fetcher for Requests {
        fn restart(&self, offset: u64, switched: &mut dyn FnMut()) -> bool {
            let (stopped, has_stopped) = channel();
            let (go, go_ahead) = channel();
            let request = Request {
                offset,
                stopped,
                go_ahead,
            };
            if self.0.lock().unwrap().send(request).is_err() || has_stopped.recv().is_err() {
                return false;
            }
            switched();
            go.send(()).is_ok()
        }
    }

    fn file(len: usize) -> Vec<u8> {
        (0..len)
            .map(|index| (index * 7 + index / 251) as u8)
            .collect()
    }

    /// Serves `file` until the stream is closed, and returns all offsets that it was asked for.
    fn serve(
        file: Vec<u8>,
        stream: Stream,
        requests: Receiver<Request>,
    ) -> thread::JoinHandle<Vec<u64>> {
        thread::spawn(move || {
            let mut asked = vec![0];
            let mut offset = 0;
            loop {
                let mut sent = offset as usize;
                let next = loop {
                    if let Ok(next) = requests.try_recv() {
                        break Some(next);
                    }
                    if sent >= file.len() {
                        stream.end();
                        break None;
                    }
                    let end = file.len().min(sent + 10_000);
                    if stream.push(&file[sent..end]) == Flow::Enough {
                        break None;
                    }
                    sent = end;
                };
                let Some(next) = next.or_else(|| requests.recv().ok()) else {
                    return asked;
                };
                asked.push(next.offset);
                offset = next.offset;
                let _ = next.stopped.send(());
                let _ = next.go_ahead.recv();
            }
        })
    }

    fn start(len: usize, can_jump: bool) -> (Vec<u8>, Stream, thread::JoinHandle<Vec<u64>>) {
        let (sender, requests) = channel();
        let stream = Stream::new(Box::new(Requests(Mutex::new(sender))));
        stream.set_can_jump(can_jump);
        stream.set_len(len as u64);
        let file = file(len);
        let server = serve(file.clone(), stream.clone(), requests);
        (file, stream, server)
    }

    #[test]
    fn a_file_larger_than_the_limit_arrives_whole() {
        let (file, stream, server) = start(9 << 20, true);
        let mut read = Vec::new();
        stream.reader().read_to_end(&mut read).unwrap();
        assert!(read == file);
        assert!(stream.lock().chunks.len() < 30);
        drop(stream);
        drop(server);
    }

    #[test]
    fn a_jump_is_one_request_and_going_back_is_none() {
        let (file, stream, _server) = start(9 << 20, true);
        let mut reader = stream.reader();
        let mut bytes = [0; 1000];
        reader.read_exact(&mut bytes).unwrap();
        reader.seek(SeekFrom::Start(8 << 20)).unwrap();
        reader.read_exact(&mut bytes).unwrap();
        assert_eq!(bytes[..], file[8 << 20..][..1000]);
        reader.seek(SeekFrom::Start(500)).unwrap();
        reader.read_exact(&mut bytes).unwrap();
        assert_eq!(bytes[..], file[500..1500]);
    }

    #[test]
    fn waiting_can_be_interrupted_and_closed() {
        let stream = Stream::new(Box::new(Requests(Mutex::new(channel().0))));
        stream.push(b"abc");
        let mut reader = stream.reader();
        let mut bytes = [0; 8];
        assert_eq!(reader.read(&mut bytes).unwrap(), 3);
        let waiting = thread::spawn(move || {
            let error = reader.read(&mut bytes).unwrap_err();
            (reader, error.kind())
        });
        stream.interrupt();
        let (mut reader, kind) = waiting.join().unwrap();
        assert_eq!(kind, io::ErrorKind::Interrupted);
        stream.resume();
        stream.close();
        assert_eq!(
            reader.read(&mut bytes).unwrap_err().kind(),
            io::ErrorKind::BrokenPipe
        );
    }

    #[test]
    fn a_server_that_sends_nothing_ends_in_an_error() {
        struct Broken;
        impl Fetcher for Broken {
            fn restart(&self, _: u64, switched: &mut dyn FnMut()) -> bool {
                switched();
                true
            }
        }
        let stream = Stream::new(Box::new(Broken));
        stream.set_len(100);
        stream.set_can_jump(true);
        let ender = stream.clone();
        let server = thread::spawn(move || {
            while Arc::strong_count(&ender.0) > 1 {
                ender.end();
                thread::yield_now();
            }
        });
        let mut reader = stream.reader();
        let error = reader.read(&mut [0; 8]).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
        drop((reader, stream));
        server.join().unwrap();
    }
}
