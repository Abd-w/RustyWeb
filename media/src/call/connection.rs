//! The thread of one call. It owns the connection, the sockets and the agreement with the other side.

use std::collections::{HashMap, HashSet, VecDeque};
use std::net::{SocketAddr, UdpSocket};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

use str0m::bwe::{Bitrate, BweKind};
use str0m::change::{SdpAnswer, SdpOffer, SdpPendingOffer};
use str0m::channel::{ChannelConfig, ChannelId as Inner, Reliability};
use str0m::format::Codec as Format;
use str0m::media::{Frequency, KeyframeRequestKind, MediaData, MediaKind, MediaTime, Mid};
use str0m::net::{Protocol, Receive, Transmit};
use str0m::stats::{MediaEgressStats, MediaIngressStats, PeerStats};
use str0m::{Candidate, IceConnectionState, Input as Step, Output, Rtc, RtcConfig};

use super::address::{Place, Way};
use super::link::Link;
use super::names::{self, Name};
use super::relay::{Heard, Relay};
use super::send::{Sending, wanted_rate};
use super::text::{Section, Text};
use super::*;
use crate::Codec;
use crate::live::{Feed, Piece};

/// How long servers have to tell the address of this network, and how often they are asked.
const SERVER_TIME: Duration = Duration::from_secs(4);
/// Relays have to be asked several times, some of them through a new stream.
const RELAY_TIME: Duration = Duration::from_secs(10);
const ASK_AGAIN: Duration = Duration::from_millis(500);
/// A call that did not start or come back within this time has failed.
const FIRST_TIME: Duration = Duration::from_secs(30);
const RETURN_TIME: Duration = Duration::from_secs(20);
/// Keyframes are large, so they are not asked for more often.
const KEYFRAME_INTERVAL: Duration = Duration::from_millis(400);
const FIRST_RATE: u32 = 1_000_000;
const SOUND_RATE: u32 = 60_000;
const LEAST_RATE: u32 = 100_000;
const MOST_SERVERS: usize = 8;
const PACKET_SIZE: usize = 2000;
/// Addresses that one relay may bring in.
const MOST_HEARD: usize = 64;

pub enum Command {
    AddLine(LineId, Wish, Feed),
    SetDirection(LineId, Direction),
    SetTrack(LineId, Option<Arc<Track>>),
    SetStreams(LineId, Vec<String>),
    SetLimit(LineId, Option<u32>),
    StopLine(LineId),
    SetSettings(Settings),
    Restart,
    CreateOffer(bool, Answer<String>),
    CreateAnswer(Answer<String>),
    SetLocal(Option<DescriptionKind>, Answer<Change>),
    SetRemote(Description, Answer<Change>),
    AddCandidate(String, Answer<()>),
    OpenChannel(ChannelId, ChannelSettings),
    Message(ChannelId, bool, Vec<u8>),
    CloseChannel(ChannelId),
    Measure(Box<dyn FnOnce(Vec<Stat>) + Send>),
    Abandon,
    Close,
}

pub enum Input {
    Command(Command),
    Packet {
        own: SocketAddr,
        from: SocketAddr,
        data: Vec<u8>,
    },
    Servers(Vec<SocketAddr>),
    /// The way to the relay with this number is there, or not.
    RelayFound(u64, std::io::Result<Link>),
    /// A message from this relay, or the end of the way to it.
    RelayMessage(u64, Option<Vec<u8>>),
    Coded(LineId, send::Coded),
    /// The pictures of this line cannot go on without a new keyframe.
    NeedsKeyframe(LineId),
}

struct Line {
    id: LineId,
    kind: Kind,
    mid: Option<Mid>,
    is_shared: bool,
    is_stopped: bool,
    track: Option<Arc<Track>>,
    track_name: String,
    streams: Vec<String>,
    /// What this side wants, and what the other side allows.
    wanted: Direction,
    allowed: Direction,
    /// The most bits per second that the page allows.
    limit: Option<u32>,
    /// What our last description says.
    described: Option<Direction>,
    current: Option<Direction>,
    /// Whether the page knows that something comes.
    has_started: bool,
    /// Whether something came since then.
    is_receiving: bool,
    feed: Feed,
    sending: Option<Sending>,
    sent: Arc<send::Counts>,
    pictures: Option<receive::Pictures>,
    sounds: Option<receive::Sounds>,
    received: Arc<receive::Counts>,
    last_request: Option<Instant>,
    codecs: [Option<&'static str>; 2],
}

/// An offer from here that has no answer yet.
struct Offer {
    text: Text,
    pending: SdpPendingOffer,
    mids: Vec<(LineId, Mid)>,
    channels: Vec<(ChannelId, Inner)>,
}

/// An offer from the other side.
struct Offered {
    text: Text,
    offer: Option<SdpOffer>,
    /// As the library made it.
    answer: Option<Text>,
    /// To go back.
    previous: Vec<(LineId, Option<Mid>, Direction)>,
}

struct Messages {
    settings: ChannelSettings,
    inner: Option<Inner>,
    is_open: bool,
    is_closing: bool,
    waiting: VecDeque<(bool, Vec<u8>)>,
}

struct Question {
    socket: usize,
    server: SocketAddr,
    id: [u8; 12],
}

struct Relayed {
    id: u64,
    url: String,
    relay: Relay,
    link: Option<Link>,
    /// An address is only of use until then.
    until: Instant,
    candidate: Option<Candidate>,
    /// The addresses that it told about, by passing on what they sent.
    heard: HashSet<SocketAddr>,
}

impl Relayed {
    fn next_time(&self) -> Option<Instant> {
        let until = self.relay.address().is_none().then_some(self.until);
        self.relay.next_time().into_iter().chain(until).min()
    }

    fn send(&mut self) {
        for message in self.relay.out.drain(..) {
            if let Some(link) = &self.link {
                link.send(message);
            }
        }
    }
}

pub struct Connection {
    rtc: Rtc,
    settings: Settings,
    listener: Listener,
    sender: Sender<Input>,
    lines: Vec<Line>,
    channels: HashMap<ChannelId, Messages>,
    has_channels: bool,
    made: Option<Offer>,
    /// Whether `made` is our description.
    is_offered: bool,
    offered: Option<Offered>,
    local: Option<(DescriptionKind, Text)>,
    remote: Option<(DescriptionKind, Text)>,
    was_told_to_negotiate: bool,
    wants_restart: bool,
    sockets: Vec<(SocketAddr, Arc<UdpSocket>)>,
    /// Stops the threads that read the sockets.
    is_over: Arc<AtomicBool>,
    names: Vec<Name>,
    candidates: Vec<String>,
    known: Vec<SocketAddr>,
    gathering: Gathering,
    /// Whether servers are being looked up.
    is_finding: bool,
    relays: Vec<Relayed>,
    questions: Vec<Question>,
    ask_at: Option<Instant>,
    gathering_until: Option<Instant>,
    /// The addresses of the other side as the page wrote them, without those that stand behind a name.
    written: HashSet<SocketAddr>,
    /// They came before the library could use them.
    early_candidates: Vec<Candidate>,
    ice: Connected,
    state: Connected,
    has_keys: bool,
    fails_at: Option<Instant>,
    rate: u32,
    peer: Option<PeerStats>,
    incoming: HashMap<Mid, MediaIngressStats>,
    outgoing: HashMap<Mid, MediaEgressStats>,
}

fn state_error<T>(text: &str) -> Result<T, CallError> {
    Err(CallError::State(text.into()))
}

fn bad_address() -> CallError {
    CallError::Text("bad address".into())
}

fn mid_of(section: &Section) -> Option<Mid> {
    section.mid().map(Mid::from)
}

fn to_library(direction: Direction) -> str0m::media::Direction {
    use str0m::media::Direction as Theirs;
    match (direction.sends, direction.receives) {
        (true, true) => Theirs::SendRecv,
        (true, false) => Theirs::SendOnly,
        (false, true) => Theirs::RecvOnly,
        (false, false) => Theirs::Inactive,
    }
}

fn from_library(channel: &ChannelConfig) -> ChannelSettings {
    let (most_time, most_tries) = match channel.reliability {
        Reliability::Reliable => (None, None),
        Reliability::MaxPacketLifetime { lifetime } => (Some(lifetime), None),
        Reliability::MaxRetransmits { retransmits } => (None, Some(retransmits)),
    };
    ChannelSettings {
        label: channel.label.clone(),
        protocol: channel.protocol.clone(),
        is_ordered: channel.ordered,
        most_time,
        most_tries,
        number: channel.negotiated,
    }
}

impl Line {
    fn new(id: LineId, wish: Wish, feed: Feed) -> Self {
        Self {
            id,
            kind: wish.kind,
            mid: None,
            is_shared: wish.is_shared,
            is_stopped: false,
            track: wish.track,
            track_name: wish.track_name,
            streams: wish.streams,
            wanted: wish.direction,
            allowed: Direction::BOTH,
            limit: None,
            described: None,
            current: None,
            has_started: false,
            is_receiving: false,
            feed,
            sending: None,
            sent: Arc::default(),
            pictures: None,
            sounds: None,
            received: Arc::default(),
            last_request: None,
            codecs: [None; 2],
        }
    }

    fn possible(&self) -> Direction {
        if self.is_stopped {
            Direction::NONE
        } else {
            self.wanted.and(self.allowed)
        }
    }

    /// Whether the last description of this side still says what it wants. An offer says all of it, and what the other
    /// side does not want changes nothing. An answer only says what both want.
    fn is_as_described(&self, was_offered: bool) -> bool {
        if was_offered && !self.is_stopped {
            self.described == Some(self.wanted) || self.allowed == self.wanted
        } else {
            self.described == Some(self.possible())
        }
    }

    /// Writes what this side says about the line. The library knows neither the names nor all directions.
    fn dress(&self, section: &mut Section) {
        section.set_direction(self.possible());
        section.set_streams(&self.streams, &self.track_name);
    }
}

impl Drop for Connection {
    /// Also after a panic, so that nothing goes on without the call.
    fn drop(&mut self) {
        for line in &self.lines {
            line.feed.end();
        }
        self.is_over.store(true, Ordering::Relaxed);
        if std::thread::panicking() {
            self.tell(Event::Ice(Connected::Failed));
            self.tell(Event::Connection(Connected::Failed));
        }
    }
}

impl Connection {
    pub fn new(settings: Settings, listener: Listener, sender: Sender<Input>) -> Self {
        let rtc = RtcConfig::new()
            .set_crypto_provider(Arc::new(str0m_rust_crypto::default_provider()))
            .clear_codecs()
            .enable_opus(true, false)
            // In the order of what is easiest for both sides.
            .enable_vp8(true)
            .enable_vp9(true)
            .enable_h264(true)
            .enable_av1(true)
            .enable_bwe(Some(Bitrate::from(u64::from(FIRST_RATE))))
            .set_stats_interval(Some(Duration::from_secs(1)))
            // Sound that comes later than this is not worth to wait for.
            .set_reordering_size_audio(5)
            .set_reordering_timeout_audio(Some(Duration::from_millis(60)))
            .build(Instant::now());
        Self {
            rtc,
            settings,
            listener,
            sender,
            lines: Vec::new(),
            channels: HashMap::new(),
            has_channels: false,
            made: None,
            is_offered: false,
            offered: None,
            local: None,
            remote: None,
            was_told_to_negotiate: false,
            wants_restart: false,
            sockets: Vec::new(),
            is_over: Arc::default(),
            names: Vec::new(),
            candidates: Vec::new(),
            known: Vec::new(),
            gathering: Gathering::New,
            is_finding: false,
            relays: Vec::new(),
            questions: Vec::new(),
            ask_at: None,
            gathering_until: None,
            written: HashSet::new(),
            early_candidates: Vec::new(),
            ice: Connected::New,
            state: Connected::New,
            has_keys: false,
            fails_at: None,
            rate: FIRST_RATE,
            peer: None,
            incoming: HashMap::new(),
            outgoing: HashMap::new(),
        }
    }

    pub fn run(mut self, receiver: &Receiver<Input>) {
        loop {
            let next = self.send_all();
            let timers = [self.ask_at, self.gathering_until, self.fails_at];
            let timers = timers
                .into_iter()
                .chain(self.relays.iter().map(Relayed::next_time));
            let next = timers.flatten().fold(next, Instant::min);
            let wait = next.saturating_duration_since(Instant::now());
            match receiver.recv_timeout(wait.min(Duration::from_secs(1))) {
                Ok(Input::Command(Command::Close)) | Err(RecvTimeoutError::Disconnected) => break,
                Ok(input) => self.take(input),
                Err(RecvTimeoutError::Timeout) => {}
            }
            let now = Instant::now();
            if let Err(error) = self.rtc.handle_input(Step::Timeout(now)) {
                self.fail(&error.to_string());
            }
            self.check_timers(now);
        }
        // Tells the other side, so that it does not have to wait.
        if self.rtc.close().is_ok() {
            self.send_all();
        }
        for relayed in &mut self.relays {
            relayed.relay.close();
            relayed.send();
        }
    }

    fn tell(&self, event: Event) {
        (self.listener)(event);
    }

    fn fail(&mut self, reason: &str) {
        if self.state != Connected::Failed {
            log::warn!("A call failed: {reason}");
        }
        self.fails_at = None;
        self.set_ice(Connected::Failed);
        self.set_state(Connected::Failed);
    }

    /// Sends everything that waits, and returns when the library wants to be asked again.
    fn send_all(&mut self) -> Instant {
        self.send_messages();
        loop {
            match self.rtc.poll_output() {
                Ok(Output::Timeout(time)) => return time,
                Ok(Output::Transmit(packet)) => self.transmit(&packet),
                Ok(Output::Event(event)) => self.library_event(event),
                Err(error) => {
                    self.fail(&error.to_string());
                    return Instant::now() + Duration::from_secs(1);
                }
            }
            if !self.rtc.is_alive() {
                return Instant::now() + Duration::from_secs(1);
            }
        }
    }

    fn transmit(&mut self, packet: &Transmit) {
        let is_from = |relayed: &&mut Relayed| relayed.relay.address() == Some(packet.source);
        if let Some(relayed) = self.relays.iter_mut().find(is_from) {
            let (to, now) = (packet.destination, Instant::now());
            // A relay learns whom it sends to, and can belong to a page that may only know the name of that address.
            if !self.written.contains(&to) && !relayed.heard.contains(&to) {
                return;
            }
            relayed.relay.send(to, &packet.contents, now);
            return relayed.send();
        }
        let socket = self.sockets.iter().find(|(own, _)| *own == packet.source);
        if let Some((_, socket)) = socket
            && let Err(error) = socket.send_to(&packet.contents, packet.destination)
        {
            log::debug!("A packet of a call was not sent: {error}");
        }
    }

    fn take(&mut self, input: Input) {
        match input {
            Input::Command(command) => self.command(command),
            Input::Packet { own, from, data } => self.packet(own, from, &data),
            Input::Servers(servers) => self.ask_servers(&servers),
            Input::RelayFound(id, link) => self.relay_found(id, link),
            Input::RelayMessage(id, message) => self.relay_message(id, message.as_deref()),
            Input::Coded(line, coded) => self.write(line, coded),
            Input::NeedsKeyframe(line) => self.request_keyframe(line),
        }
    }

    fn command(&mut self, command: Command) {
        match command {
            Command::AddLine(id, wish, feed) => self.lines.push(Line::new(id, wish, feed)),
            Command::SetDirection(id, direction) => self.change(id, |line| line.wanted = direction),
            Command::SetTrack(id, track) => self.change(id, |line| {
                line.track = track;
                line.sending = None;
            }),
            Command::SetStreams(id, streams) => self.change(id, |line| line.streams = streams),
            Command::SetLimit(id, most) => {
                self.change(id, |line| line.limit = most);
                self.share_rate();
            }
            Command::SetSettings(settings) => {
                if self.gathering == Gathering::New {
                    self.settings = settings;
                }
            }
            Command::StopLine(id) => self.change(id, |line| {
                line.is_stopped = true;
                line.feed.end();
            }),
            Command::Restart => {
                self.wants_restart = true;
                if !self.is_offered {
                    self.made = None;
                }
            }
            Command::CreateOffer(restarts, done) => done(self.create_offer(restarts)),
            Command::CreateAnswer(done) => done(self.create_answer()),
            Command::SetLocal(kind, done) => {
                let result = self.set_local(kind);
                let gathers = result.is_ok() && self.local_text().is_some();
                // The page has to know the description before the addresses.
                done(result);
                if gathers {
                    self.start_gathering();
                }
            }
            Command::SetRemote(description, done) => done(self.set_remote(description)),
            Command::AddCandidate(candidate, done) => done(self.add_candidate(&candidate)),
            Command::OpenChannel(id, settings) => {
                self.channels.insert(
                    id,
                    Messages {
                        settings,
                        inner: None,
                        is_open: false,
                        is_closing: false,
                        waiting: VecDeque::new(),
                    },
                );
            }
            Command::Message(id, is_text, data) => {
                if let Some(channel) = self.channels.get_mut(&id) {
                    channel.waiting.push_back((is_text, data));
                }
            }
            Command::CloseChannel(id) => {
                if let Some(channel) = self.channels.get_mut(&id) {
                    channel.is_closing = true;
                }
            }
            Command::Measure(done) => done(self.measure()),
            Command::Abandon => {
                self.set_ice(Connected::Failed);
                self.set_state(Connected::Failed);
            }
            Command::Close => {}
        }
        self.settle();
    }

    fn change(&mut self, id: LineId, change: impl FnOnce(&mut Line)) {
        if let Some(line) = self.lines.iter_mut().find(|line| line.id == id) {
            change(line);
        }
    }

    // The agreement.

    fn signaling(&self) -> Signaling {
        if self.offered.is_some() {
            Signaling::HaveRemoteOffer
        } else if self.is_offered {
            Signaling::HaveLocalOffer
        } else {
            Signaling::Stable
        }
    }

    fn create_offer(&mut self, restarts: bool) -> Result<String, CallError> {
        match self.signaling() {
            Signaling::HaveRemoteOffer => {
                return state_error("the offer of the other side has no answer yet");
            }
            Signaling::HaveLocalOffer => {
                let offer = self.made.as_ref().expect("there is one in this state");
                return Ok(offer.text.write());
            }
            Signaling::Stable => {}
        }
        let mut mids = Vec::new();
        let mut channels = Vec::new();
        let mut api = self.rtc.sdp_api();
        for line in &mut self.lines {
            // What the other side allowed was about its own offer.
            line.allowed = Direction::BOTH;
            match line.mid {
                Some(mid) if line.is_stopped => api.stop_media(mid),
                Some(mid) => api.set_direction(mid, to_library(line.wanted)),
                None if line.is_stopped => {}
                None => {
                    let kind = match line.kind {
                        Kind::Picture => MediaKind::Video,
                        Kind::Sound => MediaKind::Audio,
                    };
                    let direction = to_library(line.wanted);
                    mids.push((line.id, api.add_media(kind, direction, None, None, None)));
                }
            }
        }
        if !self.has_channels {
            for (&id, channel) in &self.channels {
                channels.push((id, api.add_channel_with_config(channel.config())));
            }
        }
        if restarts || self.wants_restart || !api.has_changes() {
            // Without any change, this is the only way to get a description again.
            api.ice_restart(true);
        }
        let Some((offer, pending)) = api.apply() else {
            return state_error("there is nothing to offer");
        };
        let mut text = Text::parse(&offer.to_sdp_string());
        text.take_candidates();
        text.allow_trickle();
        for section in &mut text.sections {
            let mid = mid_of(section);
            let new = mids.iter().find(|(_, new)| Some(*new) == mid);
            let line = self.lines.iter().find(|line| match new {
                Some((id, _)) => line.id == *id,
                None => line.mid.is_some() && line.mid == mid,
            });
            if let Some(line) = line {
                line.dress(section);
            }
        }
        let written = text.write();
        self.made = Some(Offer {
            text,
            pending,
            mids,
            channels,
        });
        Ok(written)
    }

    fn add_receiver(&mut self, kind: Kind) -> Track {
        let (feed, track) = live::feed(kind, "");
        let wish = Wish {
            kind,
            direction: Direction::RECEIVE,
            track: None,
            track_name: format!("{:016x}", names::random()),
            streams: Vec::new(),
            is_shared: true,
        };
        self.lines.push(Line::new(next_id(), wish, feed));
        track
    }

    fn create_answer(&mut self) -> Result<String, CallError> {
        let Some(offered) = &mut self.offered else {
            return state_error("there is no offer to answer");
        };
        if let Some(offer) = offered.offer.take() {
            let answer = match self.rtc.sdp_api().accept_offer(offer) {
                Ok(answer) => answer,
                Err(error) => {
                    // The library took the offer. The page can still take it back, or try again.
                    offered.offer = SdpOffer::from_sdp_string(&offered.text.write()).ok();
                    return Err(CallError::Text(error.to_string()));
                }
            };
            let mut answer = Text::parse(&answer.to_sdp_string());
            answer.take_candidates();
            answer.allow_trickle();
            offered.answer = Some(answer);
            for candidate in self.early_candidates.drain(..) {
                self.rtc.add_remote_candidate(candidate);
            }
        }
        let Some(answer) = &mut offered.answer else {
            return state_error("the offer of the other side cannot be answered");
        };
        for section in &mut answer.sections {
            let mid = mid_of(section);
            let line = self
                .lines
                .iter()
                .find(|line| line.mid.is_some() && line.mid == mid);
            if let Some(line) = line {
                line.dress(section);
            }
        }
        Ok(answer.write())
    }

    fn set_local(&mut self, kind: Option<DescriptionKind>) -> Result<Change, CallError> {
        let kind = kind.unwrap_or(match self.signaling() {
            Signaling::HaveRemoteOffer => DescriptionKind::Answer,
            _ => DescriptionKind::Offer,
        });
        match kind {
            DescriptionKind::Offer => {
                if self.signaling() == Signaling::HaveRemoteOffer {
                    return state_error("the offer of the other side has no answer yet");
                }
                if self.made.is_none() {
                    self.create_offer(false)?;
                }
                let made = self.made.as_ref().expect("it was just made");
                for line in &mut self.lines {
                    let new = made.mids.iter().find(|(id, _)| *id == line.id);
                    line.mid = new.map(|(_, mid)| *mid).or(line.mid);
                    let section = made.text.sections.iter();
                    let section = section.clone().find(|section| mid_of(section) == line.mid);
                    line.described = section.map(Section::direction).or(line.described);
                }
                self.is_offered = true;
                self.wants_restart = false;
            }
            DescriptionKind::Answer => {
                self.create_answer()?;
                let offered = self.offered.take().expect("it was just answered");
                let answer = offered.answer.expect("it was just made");
                for section in &answer.sections {
                    let Some(mid) = mid_of(section) else { continue };
                    let mut lines = self.lines.iter_mut();
                    let Some(line) = lines.find(|line| line.mid == Some(mid)) else {
                        continue;
                    };
                    let direction = section.direction();
                    line.described = Some(direction);
                    line.current = Some(direction);
                    let own = to_library(direction);
                    self.rtc.sdp_api().set_direction(mid, own);
                }
                self.local = Some((DescriptionKind::Answer, answer));
                self.remote = Some((DescriptionKind::Offer, offered.text));
                self.agree();
            }
            DescriptionKind::Rollback => {
                if self.signaling() != Signaling::HaveLocalOffer {
                    return state_error("there is no offer to take back");
                }
                self.take_offer_back();
                return Ok(self.changed());
            }
        }
        Ok(self.changed())
    }

    fn take_offer_back(&mut self) {
        self.is_offered = false;
        if let Some(made) = self.made.take() {
            self.forget_lines(&made.mids);
        }
    }

    fn forget_lines(&mut self, offered: &[(LineId, Mid)]) {
        for line in &mut self.lines {
            if offered.iter().any(|(id, _)| *id == line.id) {
                line.mid = None;
                line.described = None;
            }
        }
    }

    /// Finds what is wrong while our offer is still there, because the library takes it before it looks.
    fn check_answer(&self, answer: &Text) -> Result<(), CallError> {
        let made = self.made.as_ref().expect("there is one in this state");
        let offer = &made.text;
        answer
            .check()
            .and_then(|()| answer.check_lines(offer))
            .map_err(|error| CallError::Text(error.into()))?;
        // The other side can only look for a new way when this side does.
        let had = self.remote.as_ref().and_then(|(_, text)| text.ufrag());
        let own = self.local.as_ref().and_then(|(_, text)| text.ufrag());
        if had.is_some() && had != answer.ufrag() && own == offer.ufrag() {
            let text = "the answer starts anew, but the offer does not";
            return Err(CallError::Text(text.into()));
        }
        Ok(())
    }

    fn set_remote(&mut self, description: Description) -> Result<Change, CallError> {
        let mut text = Text::parse(&description.text);
        match description.kind {
            DescriptionKind::Rollback => {
                let Some(offered) = self.offered.take() else {
                    return state_error("there is no offer to take back");
                };
                if offered.answer.is_some() {
                    self.offered = Some(offered);
                    return Err(CallError::Unsupported(
                        "an offer that has an answer cannot be taken back".into(),
                    ));
                }
                for (id, mid, allowed) in offered.previous {
                    self.change(id, |line| (line.mid, line.allowed) = (mid, allowed));
                }
                self.early_candidates.clear();
                Ok(self.changed())
            }
            DescriptionKind::Offer => {
                if self.offered.is_some() {
                    return state_error("the last offer has no answer yet");
                }
                let candidates = text.take_candidates();
                text.check()
                    .map_err(|error| CallError::Text(error.into()))?;
                let offer = SdpOffer::from_sdp_string(&text.write())
                    .map_err(|error| CallError::Text(error.to_string()))?;
                self.take_offer_back();
                self.made = None;
                let mut change = Change::default();
                let previous = self.match_lines(&text, &mut change);
                self.offered = Some(Offered {
                    text,
                    offer: Some(offer),
                    answer: None,
                    previous,
                });
                self.add_candidates(&candidates);
                Ok(self.fill(change))
            }
            DescriptionKind::Answer => {
                if !self.is_offered {
                    return state_error("there is no offer that this could answer");
                }
                let candidates = text.take_candidates();
                self.check_answer(&text)?;
                let answer = SdpAnswer::from_sdp_string(&text.write())
                    .map_err(|error| CallError::Text(error.to_string()))?;
                let made = self.made.take().expect("there is one in this state");
                self.is_offered = false;
                if let Err(error) = self.rtc.sdp_api().accept_answer(made.pending, answer) {
                    // The library took the offer, so only a new one can help.
                    self.forget_lines(&made.mids);
                    return Err(CallError::Text(error.to_string()));
                }
                for (id, inner) in made.channels {
                    if let Some(channel) = self.channels.get_mut(&id) {
                        channel.inner = Some(inner);
                    }
                }
                let mut change = Change::default();
                for section in &text.sections {
                    let mid = mid_of(section);
                    let is_refused = text.is_refused(section);
                    let line = self
                        .lines
                        .iter_mut()
                        .find(|line| line.mid.is_some() && line.mid == mid);
                    let Some(line) = line else { continue };
                    let theirs = if is_refused {
                        Direction::NONE
                    } else {
                        section.direction()
                    };
                    line.allowed = theirs.reversed();
                    line.current =
                        Some(line.described.unwrap_or(Direction::NONE).and(line.allowed));
                    line.note_start(section, theirs.sends, &mut change);
                }
                self.local = Some((DescriptionKind::Offer, made.text));
                self.remote = Some((DescriptionKind::Answer, text));
                self.add_candidates(&candidates);
                for candidate in self.early_candidates.drain(..) {
                    self.rtc.add_remote_candidate(candidate);
                }
                self.agree();
                Ok(self.fill(change))
            }
        }
    }

    /// Finds or makes the line for each line of an offer. Returns what they were before.
    fn match_lines(
        &mut self,
        text: &Text,
        change: &mut Change,
    ) -> Vec<(LineId, Option<Mid>, Direction)> {
        let mut previous = Vec::new();
        for section in &text.sections {
            let kind = match section.kind() {
                "audio" => Kind::Sound,
                "video" => Kind::Picture,
                _ => continue,
            };
            let mid = mid_of(section);
            let known = self
                .lines
                .iter()
                .position(|line| line.mid.is_some() && line.mid == mid);
            if text.is_refused(section) {
                if let Some(known) = known {
                    let line = &mut self.lines[known];
                    line.is_stopped = true;
                    line.current = Some(Direction::NONE);
                    line.note_start(section, false, change);
                    line.feed.end();
                }
                continue;
            }
            let is_free = |line: &Line| {
                line.mid.is_none() && line.is_shared && line.kind == kind && !line.is_stopped
            };
            let index = known
                .or_else(|| self.lines.iter().position(is_free))
                .unwrap_or_else(|| {
                    let track = self.add_receiver(kind);
                    let index = self.lines.len() - 1;
                    change.new_lines.push((self.lines[index].id, track));
                    index
                });
            let line = &mut self.lines[index];
            previous.push((line.id, line.mid, line.allowed));
            line.mid = mid;
            let theirs = section.direction();
            line.allowed = theirs.reversed();
            line.note_start(section, theirs.sends, change);
        }
        previous
    }

    /// Both sides agreed.
    fn agree(&mut self) {
        let is_channel = |section: &Section| section.kind() == "application";
        self.has_channels = self
            .remote
            .as_ref()
            .is_some_and(|(_, text)| text.sections.iter().any(is_channel));
        self.was_told_to_negotiate = false;
        let wanted = self.wanted_rates().map(|(_, rate)| rate).sum::<u32>() + SOUND_RATE;
        self.rtc
            .bwe()
            .set_bitrate(Bitrate::from(0), Bitrate::from(u64::from(wanted)));
    }

    fn changed(&self) -> Change {
        self.fill(Change::default())
    }

    fn fill(&self, change: Change) -> Change {
        let own_offer = self.made.as_ref().filter(|_| self.is_offered);
        let pending_local = own_offer.map(|made| (DescriptionKind::Offer, &made.text));
        let offered = self.offered.as_ref();
        let pending_remote = offered.map(|offered| (DescriptionKind::Offer, &offered.text));
        let current = |set: &Option<(DescriptionKind, Text)>| {
            set.as_ref().map(|(kind, text)| Description {
                kind: *kind,
                text: text.write(),
            })
        };
        let describe = |(kind, text): (DescriptionKind, &Text)| Description {
            kind,
            text: text.write(),
        };
        let local = self.local.as_ref().map(|(kind, text)| Description {
            kind: *kind,
            text: self.with_candidates(text),
        });
        Change {
            signaling: self.signaling(),
            local: [
                local,
                pending_local.map(|(kind, text)| Description {
                    kind,
                    text: self.with_candidates(text),
                }),
            ],
            remote: [current(&self.remote), pending_remote.map(describe)],
            lines: self.lines.iter().map(Line::state).collect(),
            ..change
        }
    }

    fn with_candidates(&self, text: &Text) -> String {
        let mut text = text.clone();
        text.add_candidates(&self.candidates, self.gathering == Gathering::Complete);
        text.write()
    }

    /// Our newest description.
    fn local_text(&self) -> Option<&Text> {
        match &self.made {
            Some(made) if self.is_offered => Some(&made.text),
            _ => self.local.as_ref().map(|(_, text)| text),
        }
    }

    /// Does what follows from the last change.
    fn settle(&mut self) {
        if self.signaling() == Signaling::Stable && self.has_channels {
            // The connection has messages already, so more channels need no agreement.
            for channel in self.channels.values_mut() {
                if channel.inner.is_none() && !channel.is_closing {
                    let mut api = self.rtc.sdp_api();
                    channel.inner = Some(api.add_channel_with_config(channel.config()));
                    let _ = api.apply();
                    self.made = None;
                }
            }
        }
        self.start_sending();
        if self.signaling() != Signaling::Stable {
            return;
        }
        let was_offered = matches!(self.local, Some((DescriptionKind::Offer, _)));
        let needs_text = self.lines.iter().any(|line| match line.mid {
            None => !line.is_stopped,
            Some(_) => !line.is_as_described(was_offered),
        });
        let needs_channels = !self.has_channels && !self.channels.is_empty();
        let is_needed = needs_text || needs_channels || self.wants_restart;
        if is_needed && !self.was_told_to_negotiate {
            self.tell(Event::NegotiationNeeded);
        }
        self.was_told_to_negotiate = is_needed;
    }

    // The network.

    fn start_gathering(&mut self) {
        if self.gathering != Gathering::New {
            return;
        }
        self.gathering = Gathering::Gathering;
        self.tell(Event::Gathering(Gathering::Gathering, None));
        let only_relays = self.settings.only_relays;
        if !only_relays {
            for address in address::local_addresses(self.settings.shows_addresses) {
                if let Err(error) = self.open_socket(address) {
                    log::warn!("The address {address} cannot be used for calls: {error}");
                }
            }
        }
        let mut servers = std::mem::take(&mut self.settings.servers);
        servers.truncate(MOST_SERVERS);
        let mut places = Vec::new();
        for server in servers {
            let Some(place) = Place::read(&server.url) else {
                log::warn!("The server {} cannot be used for calls.", server.url);
                continue;
            };
            // Relays know as well under which address this network is seen.
            if place.way == Way::Packets && !only_relays && place.is_allowed() {
                places.push(place.clone());
            }
            if place.is_relay {
                self.find_relay(server, place);
            }
        }
        if !places.is_empty() {
            let sender = self.sender.clone();
            let find = move || {
                let found = places.iter().flat_map(Place::find);
                let _ = sender.send(Input::Servers(found.collect()));
            };
            match thread("call servers", find) {
                Ok(()) => {
                    self.is_finding = true;
                    self.gathering_until = Some(Instant::now() + SERVER_TIME);
                }
                Err(error) => log::warn!("The servers of a call cannot be asked: {error}"),
            }
        }
        self.check_gathering();
    }

    fn find_relay(&mut self, server: Server, place: Place) {
        let id = next_id();
        let is_stream = place.way != Way::Packets;
        self.relays.push(Relayed {
            id,
            url: server.url,
            relay: Relay::new(server.user, server.password, is_stream),
            link: None,
            until: Instant::now() + RELAY_TIME,
            candidate: None,
            heard: HashSet::new(),
        });
        let (sender, hears) = (self.sender.clone(), self.sender.clone());
        let open = move || {
            let hear = move |message| hears.send(Input::RelayMessage(id, message)).is_ok();
            let link = Link::open(&place, Box::new(hear));
            let _ = sender.send(Input::RelayFound(id, link));
        };
        if let Err(error) = thread("call relay", open) {
            self.lose_relay(id, &error.to_string());
        }
    }

    fn relay_found(&mut self, id: u64, link: std::io::Result<Link>) {
        let Some(relayed) = self.relays.iter_mut().find(|relayed| relayed.id == id) else {
            return;
        };
        match link {
            Ok(link) => {
                relayed.link = Some(link);
                let heard = relayed.relay.start(Instant::now());
                relayed.send();
                if let Heard::Over(reason) = heard {
                    self.lose_relay(id, &reason);
                }
            }
            Err(error) => self.lose_relay(id, &error.to_string()),
        }
    }

    fn relay_message(&mut self, id: u64, message: Option<&[u8]>) {
        let Some(relayed) = self.relays.iter_mut().find(|relayed| relayed.id == id) else {
            return;
        };
        let Some(message) = message else {
            return self.lose_relay(id, "it closed the connection");
        };
        let heard = relayed.relay.receive(message, Instant::now());
        relayed.send();
        match heard {
            Heard::Nothing => {}
            Heard::Ready(address) => {
                let own = relayed.link.as_ref().map_or(address, |link| link.own);
                if let Ok(candidate) = Candidate::relayed(address, own, "udp") {
                    relayed.candidate = Some(candidate.clone());
                    self.add_own_candidate(candidate);
                }
                self.check_gathering();
            }
            Heard::Packet(from, place) => {
                if relayed.heard.len() < MOST_HEARD {
                    relayed.heard.insert(from);
                }
                if let Some(own) = relayed.relay.address() {
                    self.receive(own, from, &message[place]);
                }
            }
            Heard::Over(reason) => self.lose_relay(id, &reason),
        }
    }

    fn lose_relay(&mut self, id: u64, reason: &str) {
        let Some(index) = self.relays.iter().position(|relayed| relayed.id == id) else {
            return;
        };
        let relayed = self.relays.swap_remove(index);
        log::warn!("The relay {} cannot be used: {reason}", relayed.url);
        if let Some(candidate) = relayed.candidate {
            self.rtc.direct_api().invalidate_candidate(&candidate);
        }
        self.check_gathering();
    }

    /// Nothing more comes once every server has answered or had its time.
    fn check_gathering(&mut self) {
        let is_ready = |relayed: &Relayed| relayed.relay.address().is_some();
        if !self.is_finding && self.questions.is_empty() && self.relays.iter().all(is_ready) {
            self.finish_gathering();
        }
    }

    fn open_socket(&mut self, address: std::net::IpAddr) -> Result<(), Box<dyn std::error::Error>> {
        let socket = Arc::new(UdpSocket::bind((address, 0))?);
        let own = socket.local_addr()?;
        let candidate = Candidate::host(own, "udp")?;
        socket.set_read_timeout(Some(Duration::from_millis(500)))?;
        let (reader, sender, is_over) = (socket.clone(), self.sender.clone(), self.is_over.clone());
        thread("call network", move || {
            read_packets(&reader, own, &sender, &is_over);
        })?;
        self.sockets.push((own, socket));
        self.add_own_candidate(candidate);
        Ok(())
    }

    fn add_own_candidate(&mut self, candidate: Candidate) {
        if self.known.contains(&candidate.addr()) {
            return;
        }
        self.known.push(candidate.addr());
        let mut text = candidate.to_sdp_string();
        if !self.settings.shows_addresses {
            let address = candidate.addr().ip();
            let words = text.split(' ').map(str::to_owned);
            let mut words: Vec<String> = words.collect();
            if candidate.kind() == str0m::CandidateKind::Host {
                let name = Name::new(address);
                words[4] = name.text().into();
                self.names.push(name);
            } else if let Some(place) = words.iter().position(|word| word == "raddr")
                && let Some(end) = words.get_mut(place + 1..place + 4)
            {
                (end[0], end[2]) = ("0.0.0.0".into(), "0".into());
            }
            text = words.join(" ");
        }
        self.rtc.add_local_candidate(candidate);
        self.candidates.push(text.clone());
        let Some(local) = self.local_text() else {
            return;
        };
        let mid = local.sections.first().and_then(Section::mid);
        self.tell(Event::Candidate {
            candidate: text,
            mid: mid.unwrap_or_default().into(),
            ufrag: local.ufrag().unwrap_or_default().into(),
            local: Some(self.with_candidates(local)),
        });
    }

    fn ask_servers(&mut self, servers: &[SocketAddr]) {
        // Too late, so nobody waits for the answers.
        if !std::mem::take(&mut self.is_finding) {
            return;
        }
        for (socket, (own, _)) in self.sockets.iter().enumerate() {
            for (index, server) in servers.iter().enumerate() {
                if own.is_ipv4() == server.is_ipv4() && !servers[..index].contains(server) {
                    self.questions.push(Question {
                        socket,
                        server: *server,
                        id: names::random_id(),
                    });
                }
            }
        }
        if !self.questions.is_empty() {
            self.ask_at = Some(Instant::now());
        }
        self.check_gathering();
    }

    fn finish_gathering(&mut self) {
        self.ask_at = None;
        self.gathering_until = None;
        self.questions.clear();
        if self.gathering != Gathering::Complete {
            self.gathering = Gathering::Complete;
            let local = self.local_text().map(|text| self.with_candidates(text));
            self.tell(Event::Gathering(Gathering::Complete, local));
        }
    }

    fn packet(&mut self, own: SocketAddr, from: SocketAddr, data: &[u8]) {
        if let Some(id) = address::answered(data)
            && let Some(index) = self.questions.iter().position(|question| question.id == id)
        {
            self.questions.swap_remove(index);
            if let Some(seen) = address::read_answer(data)
                && let Ok(candidate) = Candidate::server_reflexive(seen, own, "udp")
            {
                self.add_own_candidate(candidate);
            }
            self.check_gathering();
            return;
        }
        self.receive(own, from, data);
    }

    fn receive(&mut self, own: SocketAddr, from: SocketAddr, data: &[u8]) {
        // Anybody can send anything here.
        let Ok(received) = Receive::new(Protocol::Udp, from, own, data) else {
            return;
        };
        let input = Step::Receive(Instant::now(), received);
        if self.rtc.accepts(&input)
            && let Err(error) = self.rtc.handle_input(input)
        {
            log::debug!("A packet of a call was not understood: {error}");
        }
    }

    fn check_timers(&mut self, now: Instant) {
        if self.ask_at.is_some_and(|time| time <= now) {
            self.ask_at = Some(now + ASK_AGAIN);
            for question in &self.questions {
                let _ = self.sockets[question.socket]
                    .1
                    .send_to(&address::question(question.id), question.server);
            }
        }
        if self.gathering_until.is_some_and(|time| time <= now) {
            self.gathering_until = None;
            self.ask_at = None;
            self.is_finding = false;
            self.questions.clear();
            self.check_gathering();
        }
        let mut lost = Vec::new();
        for relayed in &mut self.relays {
            if relayed.relay.address().is_none() && relayed.until <= now {
                lost.push((relayed.id, "it took too long".to_owned()));
            } else if let Heard::Over(reason) = relayed.relay.check_time(now) {
                lost.push((relayed.id, reason));
            }
            relayed.send();
        }
        for (id, reason) in lost {
            self.lose_relay(id, &reason);
        }
        if self.fails_at.is_some_and(|time| time <= now) {
            self.fail("the other side was not reached");
        }
    }

    fn add_candidate(&mut self, candidate: &str) -> Result<(), CallError> {
        if self.offered.is_none() && self.remote.is_none() {
            return state_error("the other side sent no description yet");
        }
        // It says that there are no more.
        if candidate.is_empty() {
            return Ok(());
        }
        let candidate = candidate.strip_prefix("a=").unwrap_or(candidate);
        let mut words: Vec<String> = candidate.split_whitespace().map(str::to_owned).collect();
        if words.len() < 8 {
            return Err(bad_address());
        }
        if !words[2].eq_ignore_ascii_case("udp") {
            return Ok(());
        }
        let is_named = words[4].ends_with(".local");
        if is_named {
            match names::find(&words[4]) {
                Some(address) => words[4] = address.to_string(),
                None => {
                    log::info!("The address {} of a call is not known here.", words[4]);
                    return Ok(());
                }
            }
        }
        words[2] = "udp".into();
        // The error of the library has the address in it, which the page may not know.
        let candidate = Candidate::from_sdp_string(&words.join(" ")).map_err(|_| bad_address())?;
        if !address::can_be_called(candidate.addr()) {
            log::info!("A call does not use port {}.", candidate.addr().port());
            return Ok(());
        }
        if !is_named {
            self.written.insert(candidate.addr());
        }
        if self
            .offered
            .as_ref()
            .is_some_and(|offered| offered.offer.is_some())
        {
            self.early_candidates.push(candidate);
        } else {
            self.rtc.add_remote_candidate(candidate);
        }
        Ok(())
    }

    fn add_candidates(&mut self, candidates: &[String]) {
        for candidate in candidates {
            if let Err(error) = self.add_candidate(candidate) {
                log::debug!("An address of a call was left out: {error}");
            }
        }
    }

    fn library_event(&mut self, event: str0m::Event) {
        use str0m::Event as Theirs;
        match event {
            Theirs::Connected => {
                self.has_keys = true;
                self.update_state();
                self.start_sending();
            }
            Theirs::IceConnectionStateChange(state) => {
                let (state, time) = match state {
                    IceConnectionState::New => (Connected::New, None),
                    IceConnectionState::Checking => (Connected::Checking, Some(FIRST_TIME)),
                    IceConnectionState::Connected | IceConnectionState::Completed => {
                        (Connected::Connected, None)
                    }
                    IceConnectionState::Disconnected => {
                        (Connected::Disconnected, Some(RETURN_TIME))
                    }
                };
                self.fails_at = time.map(|time| Instant::now() + time);
                self.set_ice(state);
                self.update_state();
            }
            Theirs::MediaData(data) => self.media(data),
            Theirs::KeyframeRequest(request) => {
                let line = self.lines.iter().find(|line| line.mid == Some(request.mid));
                if let Some(sending) = line.and_then(|line| line.sending.as_ref()) {
                    sending.send_keyframe();
                }
            }
            Theirs::EgressBitrateEstimate(BweKind::Twcc { estimate, .. }) => {
                self.rate = estimate.as_u64().try_into().unwrap_or(u32::MAX);
                self.share_rate();
            }
            Theirs::ChannelOpen(inner, _) => self.channel_open(inner),
            Theirs::ChannelData(message) => {
                if let Some(channel) = self.channel_of(message.id) {
                    self.tell(Event::Message {
                        channel,
                        is_text: !message.binary,
                        data: message.data,
                    });
                }
            }
            Theirs::ChannelClose(inner) => {
                if let Some(channel) = self.channel_of(inner) {
                    self.channels.remove(&channel);
                    self.tell(Event::ChannelClosed(channel));
                }
            }
            Theirs::PeerStats(stats) => self.peer = Some(stats),
            Theirs::MediaIngressStats(stats) => {
                self.incoming.insert(stats.mid, stats);
            }
            Theirs::MediaEgressStats(stats) => {
                self.outgoing.insert(stats.mid, stats);
            }
            Theirs::Closed => {
                self.has_keys = false;
                self.fails_at = Some(Instant::now() + Duration::from_secs(5));
                self.close_channels();
                self.set_ice(Connected::Disconnected);
                self.set_state(Connected::Disconnected);
            }
            _ => {}
        }
    }

    fn set_ice(&mut self, state: Connected) {
        if self.ice != state {
            self.ice = state;
            self.tell(Event::Ice(state));
        }
    }

    fn set_state(&mut self, state: Connected) {
        if self.state != state {
            self.state = state;
            if state == Connected::Failed {
                self.close_channels();
            }
            self.tell(Event::Connection(state));
        }
    }

    fn update_state(&mut self) {
        self.set_state(match self.ice {
            Connected::Connected if !self.has_keys => Connected::Checking,
            state => state,
        });
    }

    // Pictures and sound.

    fn start_sending(&mut self) {
        let mut has_changed = false;
        for line in &mut self.lines {
            let track = line.track.as_ref().filter(|_| {
                self.has_keys
                    && !line.is_stopped
                    && line.limit != Some(0)
                    && line.current.is_some_and(|now| now.sends)
            });
            let Some(track) = track else {
                has_changed |= line.sending.take().is_some();
                continue;
            };
            if line.sending.is_some() {
                continue;
            }
            if let Some(mid) = line.mid
                && let Some(stream) = self.rtc.direct_api().stream_tx_by_mid(mid, None)
            {
                // By default the library stops to repeat lost packets when it repeats many. It counts those that only
                // measure the network too, so with little to send that happens all the time.
                stream.set_rtx_cache(2000, Duration::from_secs(3), None);
            }
            let (sender, id) = (self.sender.clone(), line.id);
            let out = Arc::new(move |coded| {
                let _ = sender.send(Input::Coded(id, coded));
            });
            match Sending::new(track, FIRST_RATE, line.sent.clone(), out) {
                Ok(sending) => line.sending = Some(sending),
                Err(error) => {
                    log::warn!("A track of a call cannot be sent: {error}");
                    continue;
                }
            }
            has_changed = true;
        }
        if has_changed {
            self.share_rate();
        }
    }

    /// The most that each line with pictures can use.
    fn wanted_rates(&self) -> impl Iterator<Item = (&Line, u32)> {
        let is_sent =
            |line: &&Line| line.kind == Kind::Picture && line.current.is_some_and(|now| now.sends);
        self.lines.iter().filter(is_sent).map(|line| {
            let newest = line.track.as_ref().and_then(|track| track.newest());
            let height = match newest {
                Some(Piece::Picture(picture)) => picture.height,
                _ => 720,
            };
            (
                line,
                wanted_rate(height).min(line.limit.unwrap_or(u32::MAX)),
            )
        })
    }

    /// Gives each line its part of what the network carries.
    fn share_rate(&self) {
        let lines: Vec<_> = self.wanted_rates().collect();
        let all: u64 = lines.iter().map(|(_, wanted)| u64::from(*wanted)).sum();
        let rate = self.rate.saturating_sub(SOUND_RATE);
        for (line, wanted) in lines {
            let part = u64::from(rate) * u64::from(wanted) / all.max(1);
            if let Some(sending) = &line.sending {
                sending.set_rate((part.min(wanted.into()) as u32).max(LEAST_RATE));
            }
        }
    }

    fn write(&mut self, id: LineId, coded: send::Coded) {
        let Some(line) = self.lines.iter_mut().find(|line| line.id == id) else {
            return;
        };
        let Some(writer) = line.mid.and_then(|mid| self.rtc.writer(mid)) else {
            return;
        };
        let (format, name, time) = match line.kind {
            Kind::Picture => {
                let time = MediaTime::new(coded.time, Frequency::NINETY_KHZ);
                (Format::Vp8, "video/VP8", time)
            }
            Kind::Sound => {
                let time = MediaTime::new(coded.time, Frequency::FORTY_EIGHT_KHZ);
                (Format::Opus, "audio/opus", time)
            }
        };
        let number = writer
            .payload_params()
            .find(|params| params.spec().codec == format)
            .map(|params| params.pt());
        let Some(number) = number else {
            if line.codecs[0].is_none() {
                log::warn!("The other side of a call does not understand {name}.");
                line.codecs[0] = Some("");
            }
            return;
        };
        line.codecs[0] = Some(name);
        if let Err(error) = writer.write(number, coded.made, time, coded.data) {
            log::debug!("Something of a call was not sent: {error}");
        }
    }

    fn media(&mut self, data: MediaData) {
        let Some(line) = self
            .lines
            .iter_mut()
            .find(|line| line.mid == Some(data.mid))
        else {
            return;
        };
        if line.has_started && !line.is_receiving {
            line.is_receiving = true;
            (self.listener)(Event::Receiving(line.id));
        }
        let (codec, name) = match data.params.spec().codec {
            Format::Opus => {
                line.codecs[1] = Some("audio/opus");
                let sounds = line
                    .sounds
                    .get_or_insert_with(|| receive::Sounds::new(line.feed.clone()));
                sounds.push(**data.seq_range.start(), &data.data);
                return;
            }
            Format::Vp8 => (Codec::Vp8, "video/VP8"),
            Format::Vp9 => (Codec::Vp9, "video/VP9"),
            Format::H264 => (Codec::H264, "video/H264"),
            Format::Av1 => (Codec::Av1, "video/AV1"),
            _ => return,
        };
        line.codecs[1] = Some(name);
        if line.pictures.is_none() {
            let (sender, id) = (self.sender.clone(), line.id);
            let ask = move || {
                let _ = sender.send(Input::NeedsKeyframe(id));
            };
            match receive::Pictures::new(line.feed.clone(), line.received.clone(), ask) {
                Ok(pictures) => line.pictures = Some(pictures),
                Err(error) => log::warn!("The pictures of a call cannot be shown: {error}"),
            }
        }
        let Some(pictures) = &line.pictures else {
            return;
        };
        pictures.push(receive::Coded {
            codec,
            is_key: data.is_keyframe(),
            has_gap: !data.contiguous,
            data: data.data,
        });
    }

    fn request_keyframe(&mut self, id: LineId) {
        let Some(line) = self.lines.iter_mut().find(|line| line.id == id) else {
            return;
        };
        let now = Instant::now();
        if line
            .last_request
            .is_some_and(|last| now - last < KEYFRAME_INTERVAL)
        {
            return;
        }
        let Some(mut writer) = line.mid.and_then(|mid| self.rtc.writer(mid)) else {
            return;
        };
        match writer.request_keyframe(None, KeyframeRequestKind::Pli) {
            Ok(()) => line.last_request = Some(now),
            Err(error) => log::debug!("No keyframe can be asked for: {error}"),
        }
    }

    // Messages.

    fn channel_of(&self, inner: Inner) -> Option<ChannelId> {
        let mut channels = self.channels.iter();
        let found = channels.find(|(_, channel)| channel.inner == Some(inner));
        found.map(|(&id, _)| id)
    }

    fn channel_open(&mut self, inner: Inner) {
        let number = self.rtc.direct_api().sctp_stream_id_by_channel_id(inner);
        let id = match self.channel_of(inner) {
            Some(id) => id,
            None => {
                let id = next_id();
                let mut library = self.rtc.channel(inner);
                let config = library.as_mut().and_then(|channel| channel.config());
                let settings = config.map(from_library).unwrap_or_default();
                self.channels.insert(
                    id,
                    Messages {
                        settings: settings.clone(),
                        inner: Some(inner),
                        is_open: false,
                        is_closing: false,
                        waiting: VecDeque::new(),
                    },
                );
                self.tell(Event::NewChannel(id, settings, number));
                id
            }
        };
        self.channels.get_mut(&id).expect("it is there").is_open = true;
        self.tell(Event::ChannelOpen(id, number));
    }

    fn send_messages(&mut self) {
        let mut closed = Vec::new();
        let mut sent = Vec::new();
        for (&id, channel) in &mut self.channels {
            let Some(inner) = channel.inner else {
                if channel.is_closing {
                    closed.push(id);
                }
                continue;
            };
            while channel.is_open
                && let Some((is_text, data)) = channel.waiting.front()
                && let Some(mut out) = self.rtc.channel(inner)
            {
                match out.write(!is_text, data) {
                    Ok(true) => {}
                    // There is no room yet.
                    Ok(false) => break,
                    Err(error) => log::warn!("A message was not sent: {error}"),
                }
                sent.push((id, data.len()));
                channel.waiting.pop_front();
            }
            if channel.is_closing && (channel.waiting.is_empty() || !channel.is_open) {
                self.rtc.direct_api().close_data_channel(inner);
                closed.push(id);
            }
        }
        for (id, length) in sent {
            self.tell(Event::Sent(id, length));
        }
        for id in closed {
            self.channels.remove(&id);
            self.tell(Event::ChannelClosed(id));
        }
    }

    fn close_channels(&mut self) {
        for id in std::mem::take(&mut self.channels).into_keys() {
            self.tell(Event::ChannelClosed(id));
        }
    }

    // What is measured.

    fn measure(&self) -> Vec<Stat> {
        let number = |value: u64| Value::Number(value as f64);
        let text = |value: &str| Value::Text(value.into());
        let mut stats = Vec::new();
        if let Some(peer) = &self.peer {
            let mut values = vec![
                ("state", text("succeeded")),
                ("nominated", Value::Bool(true)),
                ("bytesReceived", number(peer.peer_bytes_rx)),
                ("bytesSent", number(peer.peer_bytes_tx)),
                ("availableOutgoingBitrate", number(self.rate.into())),
                ("transportId", text("transport")),
            ];
            let pair = peer.selected_candidate_pair.as_ref();
            if let Some(time) = pair.and_then(|pair| pair.current_round_trip_time) {
                values.push(("currentRoundTripTime", Value::Number(time.as_secs_f64())));
            }
            stats.push(Stat {
                id: "pair".into(),
                kind: "candidate-pair",
                values,
            });
        }
        stats.push(Stat {
            id: "transport".into(),
            kind: "transport",
            values: vec![("selectedCandidatePairId", text("pair"))],
        });
        for line in &self.lines {
            let Some(mid) = line.mid else { continue };
            let kind = match line.kind {
                Kind::Picture => "video",
                Kind::Sound => "audio",
            };
            let common = |codec: Option<&'static str>| {
                let mut values = vec![
                    ("mid", text(&mid)),
                    ("kind", text(kind)),
                    ("mediaType", text(kind)),
                    ("transportId", text("transport")),
                ];
                if let Some(codec) = codec.filter(|codec| !codec.is_empty()) {
                    values.push(("codecId", text(codec)));
                }
                values
            };
            let size = |values: &mut Vec<_>, width: u32, height: u32, name, pictures: u64| {
                if line.kind == Kind::Picture && width > 0 {
                    values.push(("frameWidth", number(width.into())));
                    values.push(("frameHeight", number(height.into())));
                    values.push((name, number(pictures)));
                }
            };
            for codec in line.codecs.into_iter().flatten() {
                if !codec.is_empty() && !stats.iter().any(|stat: &Stat| stat.id == codec) {
                    stats.push(Stat {
                        id: codec.into(),
                        kind: "codec",
                        values: vec![("mimeType", text(codec))],
                    });
                }
            }
            if let Some(coming) = self.incoming.get(&mid) {
                let mut values = common(line.codecs[1]);
                values.push(("bytesReceived", number(coming.bytes)));
                values.push(("packetsReceived", number(coming.packets)));
                values.push(("pliCount", number(coming.plis)));
                values.push(("nackCount", number(coming.nacks)));
                let clock = if line.kind == Kind::Picture {
                    90e3
                } else {
                    48e3
                };
                values.push(("jitter", Value::Number(f64::from(coming.jitter) / clock)));
                let counts = &line.received;
                let read = |count: &std::sync::atomic::AtomicU32| count.load(Ordering::Relaxed);
                let pictures = counts.pictures.load(Ordering::Relaxed);
                let (width, height) = (read(&counts.width), read(&counts.height));
                size(&mut values, width, height, "framesDecoded", pictures);
                stats.push(Stat {
                    id: format!("in-{mid}"),
                    kind: "inbound-rtp",
                    values,
                });
            }
            if let Some(going) = self.outgoing.get(&mid) {
                let mut values = common(line.codecs[0]);
                values.push(("bytesSent", number(going.bytes)));
                values.push(("packetsSent", number(going.packets)));
                values.push(("pliCount", number(going.plis)));
                values.push(("nackCount", number(going.nacks)));
                let counts = &line.sent;
                let read = |count: &std::sync::atomic::AtomicU32| count.load(Ordering::Relaxed);
                let pictures = counts.pictures.load(Ordering::Relaxed);
                let (width, height) = (read(&counts.width), read(&counts.height));
                size(&mut values, width, height, "framesEncoded", pictures);
                stats.push(Stat {
                    id: format!("out-{mid}"),
                    kind: "outbound-rtp",
                    values,
                });
            }
        }
        stats
    }
}

impl Line {
    fn state(&self) -> LineState {
        LineState {
            id: self.id,
            kind: self.kind,
            mid: self.mid.map(|mid| mid.to_string()),
            direction: self.wanted,
            current: self.current,
            is_stopped: self.is_stopped,
        }
    }

    /// Notes for the page when the other side starts or stops to send.
    fn note_start(&mut self, section: &Section, sends: bool, change: &mut Change) {
        if sends && !self.has_started {
            change.started.push((self.id, section.streams().0));
        } else if !sends && self.has_started {
            change.ended.push(self.id);
        }
        self.has_started = sends;
        self.is_receiving &= sends;
    }
}

impl Messages {
    fn config(&self) -> ChannelConfig {
        let settings = &self.settings;
        let reliability = match (settings.most_time, settings.most_tries) {
            (Some(lifetime), _) => Reliability::MaxPacketLifetime { lifetime },
            (None, Some(retransmits)) => Reliability::MaxRetransmits { retransmits },
            (None, None) => Reliability::Reliable,
        };
        ChannelConfig {
            label: settings.label.clone(),
            ordered: settings.is_ordered,
            reliability,
            negotiated: settings.number,
            protocol: settings.protocol.clone(),
        }
    }
}

fn read_packets(socket: &UdpSocket, own: SocketAddr, sender: &Sender<Input>, is_over: &AtomicBool) {
    let mut buffer = [0; PACKET_SIZE];
    while !is_over.load(Ordering::Relaxed) {
        let Ok((length, from)) = socket.recv_from(&mut buffer) else {
            continue;
        };
        let data = buffer[..length].to_vec();
        if sender.send(Input::Packet { own, from, data }).is_err() {
            return;
        }
    }
}
