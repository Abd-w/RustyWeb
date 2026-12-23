//! Calls: pictures, sound and messages between this browser and another one, straight through the network (WebRTC).
//!
//! `str0m` speaks the protocols, without threads or sockets. A `Call` gives it both, and does what a page expects around
//! it: it agrees with the other side about the lines, compresses what is sent and shows what comes. Everything about
//! one call happens in one thread, so the page never waits.

mod address;
mod connection;
mod link;
mod names;
mod receive;
mod relay;
mod send;
mod text;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::{fmt, io};

use connection::{Command, Connection, Input};

use crate::live::{self, Kind, Track};

/// One track to the other side and one track back. Both sides have the same lines.
pub type LineId = u64;
/// Messages go through channels.
pub type ChannelId = u64;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Direction {
    pub sends: bool,
    pub receives: bool,
}

impl Direction {
    pub const BOTH: Self = Self::new(true, true);
    pub const SEND: Self = Self::new(true, false);
    pub const RECEIVE: Self = Self::new(false, true);
    pub const NONE: Self = Self::new(false, false);

    const fn new(sends: bool, receives: bool) -> Self {
        Self { sends, receives }
    }

    /// The same as the other side sees it.
    fn reversed(self) -> Self {
        Self::new(self.receives, self.sends)
    }

    fn and(self, other: Self) -> Self {
        Self::new(self.sends && other.sends, self.receives && other.receives)
    }
}

/// How far both sides are with the agreement.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Signaling {
    #[default]
    Stable,
    HaveLocalOffer,
    HaveRemoteOffer,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Gathering {
    #[default]
    New,
    Gathering,
    Complete,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Connected {
    #[default]
    New,
    Checking,
    Connected,
    /// Nothing came for a while. It can come back.
    Disconnected,
    Failed,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DescriptionKind {
    Offer,
    Answer,
    Rollback,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Description {
    /// Never `Rollback` for one that is set.
    pub kind: DescriptionKind,
    pub text: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CallError {
    /// The page asked for something that does not fit to what happened before.
    State(String),
    /// What the other side sent makes no sense.
    Text(String),
    /// It is right, but not made yet.
    Unsupported(String),
}

impl fmt::Display for CallError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (Self::State(text) | Self::Text(text) | Self::Unsupported(text)) = self;
        formatter.write_str(text)
    }
}

impl std::error::Error for CallError {}

/// Helps both sides to find each other.
#[derive(Clone, Default)]
pub struct Server {
    /// `stun:stun.example.org:3478` tells under which address this network is seen. `turn:` and `turns:` are relays,
    /// which pass everything on when there is no direct way.
    pub url: String,
    /// Only for relays.
    pub user: String,
    pub password: String,
}

#[derive(Clone, Default)]
pub struct Settings {
    pub servers: Vec<Server>,
    /// Whether the page may learn the addresses of this computer in its own network. If not, it gets names instead.
    pub shows_addresses: bool,
    /// Whether the other side must not learn any address of this side. Then everything goes through relays.
    pub only_relays: bool,
}

/// What a page wants to send or receive.
pub struct Wish {
    pub kind: Kind,
    pub direction: Direction,
    pub track: Option<Arc<Track>>,
    /// The name of the track for the other side.
    pub track_name: String,
    /// The names of the streams that the track is in.
    pub streams: Vec<String>,
    /// Whether an offer of the other side may use this line for one of its own.
    pub is_shared: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LineState {
    pub id: LineId,
    pub kind: Kind,
    /// The name of the line in the descriptions.
    pub mid: Option<String>,
    /// What this side wants.
    pub direction: Direction,
    /// What both sides agreed on.
    pub current: Option<Direction>,
    pub is_stopped: bool,
}

/// The state after a description was set.
#[derive(Default)]
pub struct Change {
    pub signaling: Signaling,
    pub local: [Option<Description>; 2],
    pub remote: [Option<Description>; 2],
    pub lines: Vec<LineState>,
    /// Lines that the other side made, with the tracks that come through them.
    pub new_lines: Vec<(LineId, Track)>,
    /// Lines through which something comes from now on, with the names of the streams.
    pub started: Vec<(LineId, Vec<String>)>,
    pub ended: Vec<LineId>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ChannelSettings {
    pub label: String,
    pub protocol: String,
    pub is_ordered: bool,
    /// Milliseconds.
    pub most_time: Option<u16>,
    pub most_tries: Option<u16>,
    /// When both sides made the channel themselves with this number.
    pub number: Option<u16>,
}

#[derive(Debug)]
pub enum Event {
    /// The page has to exchange descriptions, or what it asked for will not happen.
    NegotiationNeeded,
    /// An address to send to the other side, with the description that has all of them so far.
    Candidate {
        candidate: String,
        mid: String,
        ufrag: String,
        local: Option<String>,
    },
    Gathering(Gathering, Option<String>),
    Ice(Connected),
    /// With the keys, so that something can be sent.
    Connection(Connected),
    /// The first sound or picture came through this line, or the first one after a pause.
    Receiving(LineId),
    /// The other side made a channel.
    NewChannel(ChannelId, ChannelSettings, Option<u16>),
    /// With the number that the channel got.
    ChannelOpen(ChannelId, Option<u16>),
    ChannelClosed(ChannelId),
    Message {
        channel: ChannelId,
        is_text: bool,
        data: Vec<u8>,
    },
    /// So many bytes of the messages in this channel went out.
    Sent(ChannelId, usize),
}

/// Called in the thread of the call. It must be quick.
pub type Listener = Box<dyn Fn(Event) + Send>;

type Answer<T> = Box<dyn FnOnce(Result<T, CallError>) + Send>;

/// A number, a text or yes and no, in the names of the W3C.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Number(f64),
    Text(String),
    Bool(bool),
}

/// One part of what is measured.
#[derive(Clone, Debug)]
pub struct Stat {
    pub id: String,
    pub kind: &'static str,
    pub values: Vec<(&'static str, Value)>,
}

/// Goes on until it is dropped.
pub struct Call {
    sender: Sender<Input>,
    is_closed: AtomicBool,
}

fn next_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Fails when the system has too many threads.
fn thread(name: &str, run: impl FnOnce() + Send + 'static) -> io::Result<()> {
    let thread = std::thread::Builder::new().name(name.into());
    thread.spawn(run).map(drop)
}

impl Call {
    pub fn new(settings: Settings, listener: Listener) -> io::Result<Self> {
        let (sender, receiver) = channel();
        let own = sender.clone();
        thread("call", move || {
            Connection::new(settings, listener, own).run(&receiver);
        })?;
        Ok(Self {
            sender,
            is_closed: AtomicBool::new(false),
        })
    }

    pub fn is_closed(&self) -> bool {
        self.is_closed.load(Ordering::Relaxed)
    }

    fn send(&self, command: Command) {
        // Without the thread, the call is over.
        let _ = self.sender.send(Input::Command(command));
    }

    /// Returns the track that will come back.
    pub fn add_line(&self, wish: Wish) -> (LineId, Track) {
        let id = next_id();
        let (feed, track) = live::feed(wish.kind, "");
        self.send(Command::AddLine(id, wish, feed));
        (id, track)
    }

    pub fn set_direction(&self, line: LineId, direction: Direction) {
        self.send(Command::SetDirection(line, direction));
    }

    /// Sends something else, without asking the other side.
    pub fn set_track(&self, line: LineId, track: Option<Arc<Track>>) {
        self.send(Command::SetTrack(line, track));
    }

    pub fn set_streams(&self, line: LineId, streams: Vec<String>) {
        self.send(Command::SetStreams(line, streams));
    }

    /// Sends at most so many bits per second. With 0, nothing is sent.
    pub fn set_limit(&self, line: LineId, most: Option<u32>) {
        self.send(Command::SetLimit(line, most));
    }

    pub fn stop_line(&self, line: LineId) {
        self.send(Command::StopLine(line));
    }

    /// They count until the first description is set.
    pub fn set_settings(&self, settings: Settings) {
        self.send(Command::SetSettings(settings));
    }

    /// The next offer looks for a new way through the network.
    pub fn restart(&self) {
        self.send(Command::Restart);
    }

    /// If it restarts, the offer looks for a new way through the network.
    pub fn create_offer(
        &self,
        restarts: bool,
        done: impl FnOnce(Result<String, CallError>) + Send + 'static,
    ) {
        self.send(Command::CreateOffer(restarts, Box::new(done)));
    }

    pub fn create_answer(&self, done: impl FnOnce(Result<String, CallError>) + Send + 'static) {
        self.send(Command::CreateAnswer(Box::new(done)));
    }

    /// Without a description, it is the one that fits now.
    pub fn set_local(
        &self,
        kind: Option<DescriptionKind>,
        done: impl FnOnce(Result<Change, CallError>) + Send + 'static,
    ) {
        self.send(Command::SetLocal(kind, Box::new(done)));
    }

    pub fn set_remote(
        &self,
        description: Description,
        done: impl FnOnce(Result<Change, CallError>) + Send + 'static,
    ) {
        self.send(Command::SetRemote(description, Box::new(done)));
    }

    /// Adds an address of the other side.
    pub fn add_candidate(
        &self,
        candidate: String,
        done: impl FnOnce(Result<(), CallError>) + Send + 'static,
    ) {
        self.send(Command::AddCandidate(candidate, Box::new(done)));
    }

    pub fn open_channel(&self, settings: ChannelSettings) -> ChannelId {
        let id = next_id();
        self.send(Command::OpenChannel(id, settings));
        id
    }

    pub fn send_message(&self, channel: ChannelId, is_text: bool, data: Vec<u8>) {
        self.send(Command::Message(channel, is_text, data));
    }

    pub fn close_channel(&self, channel: ChannelId) {
        self.send(Command::CloseChannel(channel));
    }

    pub fn measure(&self, done: impl FnOnce(Vec<Stat>) + Send + 'static) {
        self.send(Command::Measure(Box::new(done)));
    }

    /// Ends it now. Nothing is told after this.
    pub fn close(&self) {
        self.is_closed.store(true, Ordering::Relaxed);
        self.send(Command::Close);
    }

    /// Ends it as if the other side had gone, because the user left the page.
    pub fn abandon(&self) {
        self.send(Command::Abandon);
        self.close();
    }
}

impl Drop for Call {
    fn drop(&mut self) {
        self.close();
    }
}
