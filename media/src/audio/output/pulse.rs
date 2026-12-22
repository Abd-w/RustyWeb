//! Speaks the native protocol of PulseAudio, which PipeWire understands too, over its socket.
//!
//! A message has a head of five numbers and a body. Bodies are either samples for a stream, or a command, whose fields
//! each begin with a letter for their type. The server asks for samples when it needs them, and answers to a command
//! carry the number that the command had.

use std::io::{self, Read, Write};
use std::net::Shutdown;
use std::os::unix::fs::MetadataExt;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

use super::super::AudioError;
use super::{Event, Shared};

/// The time from handing samples over to hearing them that we ask for, in milliseconds. The server divides it between
/// its own buffer and that of the device.
const LATENCY: u32 = 80;
/// How much the server should ask for at once, in milliseconds.
const REQUEST: u32 = 20;
/// The version of the protocol that we speak. Later ones only add things that we have no use for.
const VERSION: u32 = 28;
/// The first version that has all that we write.
const OLDEST_VERSION: u32 = 21;

/// How long the server may take for an answer.
const PATIENCE: Duration = Duration::from_millis(1000);

mod command {
    pub const ERROR: u32 = 0;
    pub const REPLY: u32 = 2;
    pub const CREATE_PLAYBACK_STREAM: u32 = 3;
    pub const AUTH: u32 = 8;
    pub const SET_CLIENT_NAME: u32 = 9;
    pub const GET_PLAYBACK_LATENCY: u32 = 14;
    pub const CORK_PLAYBACK_STREAM: u32 = 41;
    pub const FLUSH_PLAYBACK_STREAM: u32 = 42;
    pub const REQUEST: u32 = 61;
    pub const UNDERFLOW: u32 = 63;
    pub const PLAYBACK_STREAM_KILLED: u32 = 64;
    pub const PLAYBACK_STREAM_SUSPENDED: u32 = 76;
    pub const PLAYBACK_STREAM_MOVED: u32 = 78;
}

/// The channel number of commands.
const CONTROL: u32 = u32::MAX;
const NOTHING: u32 = u32::MAX;
const FLOAT_LITTLE_ENDIAN: u8 = 5;
const BYTES: usize = size_of::<f32>();

/// Builds the body of a command.
struct Writer(Vec<u8>);

impl Writer {
    fn new(command: u32, tag: u32) -> Self {
        let mut writer = Self(Vec::new());
        writer.number(command).number(tag);
        writer
    }

    fn number(&mut self, value: u32) -> &mut Self {
        self.0.push(b'L');
        self.0.extend(value.to_be_bytes());
        self
    }

    fn flag(&mut self, value: bool) -> &mut Self {
        self.0.push(if value { b'1' } else { b'0' });
        self
    }

    fn string(&mut self, value: &str) -> &mut Self {
        self.0.push(b't');
        self.0.extend(value.bytes().filter(|&byte| byte != 0));
        self.0.push(0);
        self
    }

    fn no_string(&mut self) -> &mut Self {
        self.0.push(b'N');
        self
    }

    fn bytes(&mut self, value: &[u8]) -> &mut Self {
        self.0.push(b'x');
        self.0.extend((value.len() as u32).to_be_bytes());
        self.0.extend(value);
        self
    }

    fn properties(&mut self, properties: &[(&str, &str)]) -> &mut Self {
        self.0.push(b'P');
        for (name, value) in properties {
            let value: Vec<u8> = value.bytes().filter(|&byte| byte != 0).chain([0]).collect();
            self.string(name).number(value.len() as u32).bytes(&value);
        }
        self.no_string()
    }
}

/// A command from the server.
pub struct Message {
    command: u32,
    tag: u32,
    fields: Fields,
}

/// Reads the body of a command. A field with another type than expected ends it, because the rest is unknown then.
struct Fields {
    data: Vec<u8>,
    position: usize,
}

impl Fields {
    fn take<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let bytes = self.data.get(self.position..).unwrap_or(&[]);
        let bytes = *bytes.first_chunk().ok_or_else(|| wrong("it ends early"))?;
        self.position += N;
        Ok(bytes)
    }

    fn kind(&mut self, expected: u8) -> io::Result<()> {
        if self.take::<1>()? == [expected] {
            Ok(())
        } else {
            Err(wrong("a field has another type"))
        }
    }

    fn number(&mut self) -> io::Result<u32> {
        self.kind(b'L')?;
        self.take().map(u32::from_be_bytes)
    }

    fn flag(&mut self) -> io::Result<bool> {
        match self.take()? {
            [b'1'] => Ok(true),
            [b'0'] => Ok(false),
            _ => Err(wrong("a field has another type")),
        }
    }

    fn micros(&mut self) -> io::Result<u64> {
        self.kind(b'U')?;
        self.take().map(u64::from_be_bytes)
    }

    fn signed(&mut self) -> io::Result<i64> {
        self.kind(b'r')?;
        self.take().map(i64::from_be_bytes)
    }

    fn time(&mut self) -> io::Result<()> {
        self.kind(b'T')?;
        self.take::<8>().map(drop)
    }

    fn string(&mut self) -> io::Result<()> {
        match self.take()? {
            [b'N'] => Ok(()),
            [b't'] => {
                while self.take()? != [0u8] {}
                Ok(())
            }
            _ => Err(wrong("a field has another type")),
        }
    }
}

fn wrong(what: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("the sound server sent something strange: {what}"),
    )
}

/// Reads the next command. Everything else is skipped.
fn read_message(socket: &mut impl Read) -> io::Result<Message> {
    loop {
        let mut head = [0; 20];
        socket.read_exact(&mut head)?;
        let [length, channel, ..] =
            [0, 4, 8, 12, 16].map(|n| u32::from_be_bytes([0, 1, 2, 3].map(|m| head[n + m])));
        // The server itself allows no more than this.
        if length > 16 << 20 {
            return Err(wrong("it is too long"));
        }
        let mut data = Vec::new();
        socket.take(u64::from(length)).read_to_end(&mut data)?;
        if data.len() < length as usize {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        if channel == CONTROL && length > 0 {
            let mut fields = Fields { data, position: 0 };
            let command = fields.number()?;
            let tag = fields.number()?;
            return Ok(Message {
                command,
                tag,
                fields,
            });
        }
    }
}

/// The sockets where a server may listen, best first.
fn find_sockets() -> Vec<PathBuf> {
    let variable = |name: &str| std::env::var(name).ok().filter(|value| !value.is_empty());
    if let Some(servers) = variable("PULSE_SERVER") {
        return servers
            .split_whitespace()
            .filter_map(|server| {
                // It may say for which machine it is.
                let server = server.split_once('}').map_or(server, |(_, server)| server);
                let path = server.strip_prefix("unix:").unwrap_or(server);
                path.starts_with('/').then(|| path.into())
            })
            .collect();
    }
    let mut paths = Vec::new();
    if let Some(directory) = variable("PULSE_RUNTIME_PATH") {
        paths.push(PathBuf::from(directory).join("native"));
    }
    if let Some(directory) = variable("XDG_RUNTIME_DIR") {
        paths.push(PathBuf::from(directory).join("pulse/native"));
    }
    if let Ok(process) = std::fs::metadata("/proc/self") {
        paths.push(format!("/run/user/{}/pulse/native", process.uid()).into());
    }
    paths.push("/run/pulse/native".into());
    paths
}

/// The secret that proves who we are. Servers that know our user from the socket do not need it.
fn read_cookie() -> Vec<u8> {
    const LENGTH: usize = 256;
    let variable = |name: &str| std::env::var_os(name).map(PathBuf::from);
    let home = variable("HOME");
    let paths = [
        variable("PULSE_COOKIE"),
        variable("XDG_CONFIG_HOME").map(|path| path.join("pulse/cookie")),
        home.as_ref().map(|path| path.join(".config/pulse/cookie")),
        home.as_ref().map(|path| path.join(".pulse-cookie")),
    ];
    paths
        .into_iter()
        .flatten()
        .filter_map(|path| std::fs::read(path).ok())
        .find(|cookie| cookie.len() == LENGTH)
        .unwrap_or_else(|| vec![0; LENGTH])
}

/// A connection with one stream.
struct Connection {
    socket: UnixStream,
    next_tag: u32,
    /// The number of the stream.
    stream: u32,
    /// How many bytes the server is waiting for.
    wanted: usize,
}

impl Connection {
    fn open(app_name: &str, rate: u32, channels: u32) -> io::Result<Self> {
        let mut last_error = io::Error::new(io::ErrorKind::NotFound, "there is no sound server");
        for path in find_sockets() {
            let mut result = Self::try_open(&path, Duration::ZERO, app_name, rate, channels);
            // Without a cookie the server has to learn our user from the socket. That fails now and then when we write
            // before it is ready to look, so it gets more time.
            for wait in [20, 100] {
                let denied = io::ErrorKind::PermissionDenied;
                if result.as_ref().is_err_and(|error| error.kind() == denied) {
                    let wait = Duration::from_millis(wait);
                    result = Self::try_open(&path, wait, app_name, rate, channels);
                }
            }
            match result {
                Ok(connection) => return Ok(connection),
                Err(error) => {
                    log::debug!("{}: {error}", path.display());
                    // That a place is empty says less than any other problem.
                    if error.kind() != io::ErrorKind::NotFound {
                        last_error = error;
                    }
                }
            }
        }
        Err(last_error)
    }

    fn try_open(
        path: &Path,
        wait: Duration,
        app_name: &str,
        rate: u32,
        channels: u32,
    ) -> io::Result<Self> {
        let socket = UnixStream::connect(path)?;
        std::thread::sleep(wait);
        Self::greet(socket, app_name, rate, channels)
    }

    fn greet(socket: UnixStream, app_name: &str, rate: u32, channels: u32) -> io::Result<Self> {
        socket.set_read_timeout(Some(PATIENCE))?;
        socket.set_write_timeout(Some(PATIENCE))?;
        let mut connection = Self {
            socket,
            next_tag: 0,
            stream: 0,
            wanted: 0,
        };

        let tag = connection.send(command::AUTH, |body| {
            body.number(VERSION).bytes(&read_cookie());
        })?;
        let version = connection.answer(tag)?.number()? & 0xffff;
        if version < OLDEST_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "the sound server is too old",
            ));
        }
        let process = std::process::id().to_string();
        let tag = connection.send(command::SET_CLIENT_NAME, |body| {
            body.properties(&[
                ("application.name", app_name),
                ("application.process.id", &process),
            ]);
        })?;
        connection.answer(tag)?;
        connection.create_stream(app_name, rate, channels)?;
        connection.socket.set_read_timeout(None)?;
        Ok(connection)
    }

    fn create_stream(&mut self, app_name: &str, rate: u32, channels: u32) -> io::Result<()> {
        let frame = channels * BYTES as u32;
        let bytes = |millis: u32| (rate / 100 * millis / 10).max(1) * frame;
        let tag = self.send(command::CREATE_PLAYBACK_STREAM, |body| {
            body.0.extend([b'a', FLOAT_LITTLE_ENDIAN, channels as u8]);
            body.0.extend(rate.to_be_bytes());
            body.0.extend([b'm', channels as u8]);
            body.0.extend(positions(channels));
            // On the default device, which has neither number nor name here.
            body.number(NOTHING).no_string();
            // The longest buffer is up to the server.
            body.number(NOTHING);
            // Play at once.
            body.flag(false);
            body.number(bytes(LATENCY));
            // After a gap, begin again as soon as there is this much.
            body.number(bytes(REQUEST));
            body.number(bytes(REQUEST));
            // Not in step with another stream.
            body.number(0);
            body.0.extend([b'v', channels as u8]);
            for _ in 0..channels {
                body.0.extend(0x10000u32.to_be_bytes());
            }
            // No remap, no remix, fixed format, rate and channels, no move, variable rate, muted: all no.
            for _ in 0..8 {
                body.flag(false);
            }
            // The latency is for the whole way, not only for the stream.
            body.flag(true);
            body.properties(&[("media.name", app_name)]);
            // The volume above does not count. The server knows what the user chose. Nor is there an early request.
            body.flag(false).flag(false);
            // Whether muted is set, no inhibition of auto suspend, failing on suspend, relative volume, pass through.
            for _ in 0..5 {
                body.flag(false);
            }
            // No other formats.
            body.0.extend([b'B', 0]);
        })?;
        let mut answer = self.answer(tag)?;
        self.stream = answer.number()?;
        let _index = answer.number()?;
        self.wanted = answer.number()? as usize;
        // The sizes of the buffer, which are not exactly what we asked for.
        for _ in 0..4 {
            answer.number()?;
        }
        answer.kind(b'a')?;
        answer.take::<6>()?;
        answer.kind(b'm')?;
        for _ in 0..answer.take::<1>()?[0] {
            answer.take::<1>()?;
        }
        let _device = answer.number()?;
        answer.string()?;
        if answer.flag()? {
            return Err(io::Error::other("the sound device is suspended"));
        }
        Ok(())
    }

    fn send(&mut self, command: u32, body: impl FnOnce(&mut Writer)) -> io::Result<u32> {
        let tag = self.next_tag;
        self.next_tag = self.next_tag.wrapping_add(1);
        let mut writer = Writer::new(command, tag);
        body(&mut writer);
        self.write(CONTROL, &writer.0)?;
        Ok(tag)
    }

    fn write(&mut self, channel: u32, body: &[u8]) -> io::Result<()> {
        let mut message = Vec::with_capacity(20 + body.len());
        // The last three are the place, relative to what was written before, and the kind of that.
        for number in [body.len() as u32, channel, 0, 0, 0] {
            message.extend(number.to_be_bytes());
        }
        message.extend(body);
        self.socket.write_all(&message)
    }

    /// Waits for the answer to a command, before there is a stream.
    fn answer(&mut self, tag: u32) -> io::Result<Fields> {
        let end = Instant::now() + PATIENCE;
        while Instant::now() < end {
            let mut message = read_message(&mut self.socket)?;
            if message.command == command::REPLY && message.tag == tag {
                return Ok(message.fields);
            }
            if message.command == command::ERROR && message.tag == tag {
                return Err(match message.fields.number()? {
                    1 => io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        "the sound server does not let us in",
                    ),
                    5 => io::Error::other("there is no sound device"),
                    code => io::Error::other(format!("the sound server says error {code}")),
                });
            }
        }
        Err(io::ErrorKind::TimedOut.into())
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        // This also ends the thread that reads.
        let _ = self.socket.shutdown(Shutdown::Both);
    }
}

/// The names of the speakers in the order of `audio::mod`, as numbers of PulseAudio.
fn positions(channels: u32) -> Vec<u8> {
    match channels {
        1 => vec![0],
        2 => vec![1, 2],
        4 => vec![1, 2, 5, 6],
        6 => vec![1, 2, 3, 7, 5, 6],
        8 => vec![1, 2, 3, 7, 5, 6, 10, 11],
        // Numbered channels, which go nowhere special.
        _ => (12..).take(channels as usize).collect(),
    }
}

/// Why playing ended.
enum End {
    Closed,
    Lost(io::Error),
}

pub struct Player {
    app_name: String,
    /// Connected before the thread starts, so that the caller knows whether there is sound.
    first: Connection,
}

impl Player {
    pub fn new(app_name: &str, rate: u32, channels: u32) -> Result<Self, AudioError> {
        let first = Connection::open(app_name, rate, channels)
            .map_err(|error| AudioError(format!("cannot play sound: {error}")))?;
        Ok(Self {
            app_name: app_name.to_owned(),
            first,
        })
    }

    /// Plays until the output is closed. While there is no server, time goes on without sound.
    pub fn run(self, shared: &Shared, sender: &Sender<Event>, events: &Receiver<Event>) {
        const FIRST_WAIT: Duration = Duration::from_millis(100);
        const LONGEST_WAIT: Duration = Duration::from_secs(2);

        let mut connection = Some(self.first);
        let mut number = 0;
        let mut wait = FIRST_WAIT;
        loop {
            if let Some(connection) = connection.take() {
                number += 1;
                let begin = Instant::now();
                match Stream::new(connection, number, shared).play(sender, events) {
                    End::Closed => return,
                    End::Lost(error) => log::warn!("lost the sound server: {error}"),
                }
                // A server that throws us out again and again is not asked all the time.
                if begin.elapsed() > LONGEST_WAIT {
                    wait = FIRST_WAIT;
                }
            }
            if !shared.keep_time(events, wait) {
                return;
            }
            wait = (2 * wait).min(LONGEST_WAIT);
            match Connection::open(&self.app_name, shared.rate, shared.channels) {
                Ok(found) => {
                    log::info!("the sound server is back");
                    connection = Some(found);
                }
                Err(error) => log::debug!("still no sound server: {error}"),
            }
        }
    }
}

/// A question for the latency that was sent.
struct Question {
    tag: u32,
    sent: Instant,
    /// How many frames had been handed over then.
    handed: u64,
}

struct Stream<'a> {
    connection: Connection,
    number: u32,
    shared: &'a Shared,
    corked: bool,
    question: Option<Question>,
    next_question: Instant,
    /// The time between two questions, which grows while nothing special happens.
    pause: Duration,
    /// When the server last asked for samples, or could not.
    last_request: Instant,
    /// The longest delay of the device since then. A device that slept may have a lot of silence in front of us.
    delay: Duration,
}

const SHORTEST_PAUSE: Duration = Duration::from_millis(10);
const LONGEST_PAUSE: Duration = Duration::from_millis(500);

impl<'a> Stream<'a> {
    fn new(connection: Connection, number: u32, shared: &'a Shared) -> Self {
        let now = Instant::now();
        Self {
            connection,
            number,
            shared,
            corked: false,
            question: None,
            next_question: now,
            pause: SHORTEST_PAUSE,
            last_request: now,
            delay: Duration::ZERO,
        }
    }

    fn play(mut self, sender: &Sender<Event>, events: &Receiver<Event>) -> End {
        // Nothing of what was handed over before gets to this stream.
        let mut state = self.shared.state();
        let handed = state.handed as f64;
        state.set_heard(handed, Instant::now(), false);
        drop(state);

        let result = self
            .start_reader(sender.clone())
            .and_then(|()| self.try_play(events));
        match result {
            Ok(()) => End::Closed,
            Err(error) => End::Lost(error),
        }
    }

    /// Reading waits, so it has a thread of its own. That ends with the connection.
    fn start_reader(&self, sender: Sender<Event>) -> io::Result<()> {
        let mut socket = self.connection.socket.try_clone()?;
        let number = self.number;
        std::thread::Builder::new()
            .name("sound server".into())
            .spawn(move || {
                while let Ok(message) = read_message(&mut socket) {
                    if sender.send(Event::Message(number, message)).is_err() {
                        return;
                    }
                }
                let _ = sender.send(Event::Closed(number));
            })?;
        Ok(())
    }

    fn try_play(&mut self, events: &Receiver<Event>) -> io::Result<()> {
        let mut samples = Vec::new();
        let mut bytes = Vec::new();
        loop {
            let mut state = self.shared.state();
            if state.stopped {
                return Ok(());
            }
            let paused = state.paused;
            let flush = std::mem::take(&mut state.flush);
            drop(state);

            let stream = self.connection.stream;
            if flush {
                self.connection
                    .send(command::FLUSH_PLAYBACK_STREAM, |body| {
                        body.number(stream);
                    })?;
                self.ask_soon();
            }
            if paused && !self.corked {
                self.cork(true)?;
            }
            if !paused {
                self.hand_over(&mut samples, &mut bytes)?;
                if self.corked {
                    self.cork(false)?;
                    self.last_request = Instant::now();
                }
            }
            self.ask()?;
            self.wait(events, paused)?;
        }
    }

    /// Sends what the server is waiting for.
    fn hand_over(&mut self, samples: &mut Vec<f32>, bytes: &mut Vec<u8>) -> io::Result<()> {
        let frame = self.shared.channels as usize * BYTES;
        while self.connection.wanted >= frame {
            // In pieces, so that `fill` does not need very much at once.
            let most = self.shared.rate as usize / 20;
            let frames = (self.connection.wanted / frame).min(most);
            if !self.shared.take(frames, samples) {
                break;
            }
            bytes.clear();
            bytes.extend(samples.iter().flat_map(|sample| sample.to_le_bytes()));
            self.connection.write(self.connection.stream, bytes)?;
            self.connection.wanted -= frames * frame;
        }
        Ok(())
    }

    fn cork(&mut self, corked: bool) -> io::Result<()> {
        let stream = self.connection.stream;
        self.connection
            .send(command::CORK_PLAYBACK_STREAM, |body| {
                body.number(stream).flag(corked);
            })?;
        self.corked = corked;
        self.ask_soon();
        Ok(())
    }

    /// Forgets the last question for the latency, because its answer would be about another state.
    fn ask_soon(&mut self) {
        self.question = None;
        self.next_question = Instant::now();
        self.pause = SHORTEST_PAUSE;
    }

    /// Asks for the latency, if it is time.
    fn ask(&mut self) -> io::Result<()> {
        let now = Instant::now();
        if self.question.is_some() || now < self.next_question {
            return Ok(());
        }
        let stream = self.connection.stream;
        let handed = self.shared.state().handed;
        let tag = self
            .connection
            .send(command::GET_PLAYBACK_LATENCY, |body| {
                body.number(stream);
                // The server sends this time back, but we remember it ourselves.
                body.0.push(b'T');
                body.0.extend([0; 8]);
            })?;
        self.question = Some(Question {
            tag,
            sent: now,
            handed,
        });
        self.next_question = now + self.pause;
        self.pause = (2 * self.pause).min(LONGEST_PAUSE);
        Ok(())
    }

    fn wait(&mut self, events: &Receiver<Event>, paused: bool) -> io::Result<()> {
        let now = Instant::now();
        // A device can also stop without a word. Then this connection is given up, so that time goes on.
        let patience = PATIENCE + self.delay;
        let mut wait = LONGEST_PAUSE;
        if !paused {
            let rest = (self.last_request + patience).checked_duration_since(now);
            wait = wait.min(rest.ok_or(io::Error::new(
                io::ErrorKind::TimedOut,
                "it does not ask for samples any more",
            ))?);
        }
        if self.question.is_none() {
            wait = wait.min(self.next_question.saturating_duration_since(now));
        }
        let mut event = match events.recv_timeout(wait) {
            Ok(event) => Some(event),
            Err(RecvTimeoutError::Timeout) => None,
            // The owner is gone, and has said so in the state.
            Err(RecvTimeoutError::Disconnected) => None,
        };
        // All that is there, before anything is answered.
        while let Some(next) = event {
            match next {
                Event::Message(number, message) if number == self.number => self.handle(message)?,
                Event::Closed(number) if number == self.number => {
                    return Err(io::ErrorKind::ConnectionReset.into());
                }
                _ => {}
            }
            event = events.try_recv().ok();
        }
        Ok(())
    }

    fn handle(&mut self, mut message: Message) -> io::Result<()> {
        match message.command {
            command::REQUEST => {
                let _stream = message.fields.number()?;
                self.connection.wanted += message.fields.number()? as usize;
                self.last_request = Instant::now();
                self.delay = Duration::ZERO;
            }
            command::REPLY => {
                if self
                    .question
                    .as_ref()
                    .is_some_and(|question| question.tag == message.tag)
                {
                    let question = self.question.take().expect("it was just there");
                    self.learn(&question, &mut message.fields)?;
                }
            }
            command::UNDERFLOW => {
                log::debug!("the sound server ran out of samples");
                self.ask_soon();
            }
            command::PLAYBACK_STREAM_MOVED | command::PLAYBACK_STREAM_SUSPENDED => self.ask_soon(),
            command::PLAYBACK_STREAM_KILLED => {
                return Err(io::Error::other("the stream was closed"));
            }
            command::ERROR => {
                let code = message.fields.number()?;
                return Err(io::Error::other(format!("error {code}")));
            }
            _ => {}
        }
        Ok(())
    }

    /// Sets the clock by the answer to a question.
    fn learn(&mut self, question: &Question, fields: &mut Fields) -> io::Result<()> {
        let device = fields.micros()?;
        self.delay = self
            .delay
            .max(Duration::from_micros(device.min(10_000_000)));
        let _source = fields.micros()?;
        let playing = fields.flag()?;
        fields.time()?;
        fields.time()?;
        let written = fields.signed()?;
        let read = fields.signed()?;

        let rate = f64::from(self.shared.rate);
        let frame = self.shared.channels as usize * BYTES;
        let queued = written.saturating_sub(read).max(0) as f64 / frame as f64;
        // While the stream stands, the device plays nothing of it.
        let device = if self.corked {
            0.0
        } else {
            device as f64 / 1e6 * rate
        };
        let heard = question.handed as f64 - queued - device;
        // The server looked at some time between the question and the answer.
        let at = question.sent + question.sent.elapsed() / 2;

        let mut state = self.shared.state();
        // Something may have changed that the server does not know yet. It is asked again after that.
        if state.flush || state.paused != self.corked {
            return Ok(());
        }
        if !playing || self.corked {
            state.set_heard(heard, at, false);
            if !self.corked {
                // Soon it will play.
                self.pause = SHORTEST_PAUSE;
                self.next_question = Instant::now() + self.pause;
            }
            return Ok(());
        }
        // Answers come sooner or later by chance, so small differences are not taken at once.
        const SMALL: f64 = 0.01;
        const WEIGHT: f64 = 0.2;
        let expected = state.heard_at(at, self.shared.rate);
        let difference = heard - expected;
        let heard = if state.running && difference.abs() < SMALL * rate {
            expected + WEIGHT * difference
        } else {
            heard
        };
        state.set_heard(heard, at, true);
        Ok(())
    }
}
