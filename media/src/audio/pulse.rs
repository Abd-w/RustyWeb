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
use std::time::{Duration, Instant};

/// The version of the protocol that we speak. Later ones only add things that we have no use for.
const VERSION: u32 = 28;
/// The first version that has all that we write.
const OLDEST_VERSION: u32 = 21;

/// How long the server may take for an answer.
pub const PATIENCE: Duration = Duration::from_millis(1000);

pub mod command {
    pub const ERROR: u32 = 0;
    pub const REPLY: u32 = 2;
    pub const CREATE_PLAYBACK_STREAM: u32 = 3;
    pub const CREATE_RECORD_STREAM: u32 = 5;
    pub const AUTH: u32 = 8;
    pub const SET_CLIENT_NAME: u32 = 9;
    pub const GET_PLAYBACK_LATENCY: u32 = 14;
    pub const GET_SERVER_INFO: u32 = 20;
    pub const GET_SOURCE_INFO_LIST: u32 = 24;
    pub const CORK_PLAYBACK_STREAM: u32 = 41;
    pub const FLUSH_PLAYBACK_STREAM: u32 = 42;
    pub const REQUEST: u32 = 61;
    pub const UNDERFLOW: u32 = 63;
    pub const PLAYBACK_STREAM_KILLED: u32 = 64;
    pub const RECORD_STREAM_KILLED: u32 = 65;
    pub const PLAYBACK_STREAM_SUSPENDED: u32 = 76;
    pub const PLAYBACK_STREAM_MOVED: u32 = 78;
}

/// The channel number of commands.
const CONTROL: u32 = u32::MAX;
pub const NOTHING: u32 = u32::MAX;
pub const FLOAT_LITTLE_ENDIAN: u8 = 5;
pub const BYTES: usize = size_of::<f32>();

/// Builds the body of a command.
pub struct Writer(pub Vec<u8>);

impl Writer {
    fn new(command: u32, tag: u32) -> Self {
        let mut writer = Self(Vec::new());
        writer.number(command).number(tag);
        writer
    }

    pub fn number(&mut self, value: u32) -> &mut Self {
        self.0.push(b'L');
        self.0.extend(value.to_be_bytes());
        self
    }

    pub fn flag(&mut self, value: bool) -> &mut Self {
        self.0.push(if value { b'1' } else { b'0' });
        self
    }

    pub fn string(&mut self, value: &str) -> &mut Self {
        self.0.push(b't');
        self.0.extend(value.bytes().filter(|&byte| byte != 0));
        self.0.push(0);
        self
    }

    pub fn no_string(&mut self) -> &mut Self {
        self.0.push(b'N');
        self
    }

    pub fn bytes(&mut self, value: &[u8]) -> &mut Self {
        self.0.push(b'x');
        self.0.extend((value.len() as u32).to_be_bytes());
        self.0.extend(value);
        self
    }

    pub fn properties(&mut self, properties: &[(&str, &str)]) -> &mut Self {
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
    pub command: u32,
    pub tag: u32,
    pub fields: Fields,
}

/// Reads the body of a command. A field with another type than expected ends it, because the rest is unknown then.
pub struct Fields {
    data: Vec<u8>,
    position: usize,
}

impl Fields {
    pub fn take<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let bytes = self.data.get(self.position..).unwrap_or(&[]);
        let bytes = *bytes.first_chunk().ok_or_else(|| wrong("it ends early"))?;
        self.position += N;
        Ok(bytes)
    }

    pub fn kind(&mut self, expected: u8) -> io::Result<()> {
        if self.take::<1>()? == [expected] {
            Ok(())
        } else {
            Err(wrong("a field has another type"))
        }
    }

    pub fn number(&mut self) -> io::Result<u32> {
        self.kind(b'L')?;
        self.take().map(u32::from_be_bytes)
    }

    pub fn flag(&mut self) -> io::Result<bool> {
        match self.take()? {
            [b'1'] => Ok(true),
            [b'0'] => Ok(false),
            _ => Err(wrong("a field has another type")),
        }
    }

    pub fn micros(&mut self) -> io::Result<u64> {
        self.kind(b'U')?;
        self.take().map(u64::from_be_bytes)
    }

    pub fn signed(&mut self) -> io::Result<i64> {
        self.kind(b'r')?;
        self.take().map(i64::from_be_bytes)
    }

    pub fn time(&mut self) -> io::Result<()> {
        self.kind(b'T')?;
        self.take::<8>().map(drop)
    }

    /// A missing string is empty here.
    pub fn string(&mut self) -> io::Result<String> {
        match self.take()? {
            [b'N'] => Ok(String::new()),
            [b't'] => {
                let rest = self.data.get(self.position..).unwrap_or(&[]);
                let end = rest.iter().position(|&byte| byte == 0);
                let end = end.ok_or_else(|| wrong("it ends early"))?;
                self.position += end + 1;
                Ok(String::from_utf8_lossy(&rest[..end]).into_owned())
            }
            _ => Err(wrong("a field has another type")),
        }
    }

    pub fn volume(&mut self) -> io::Result<()> {
        self.kind(b'v')?;
        for _ in 0..self.take::<1>()?[0] {
            self.take::<4>()?;
        }
        Ok(())
    }

    pub fn properties(&mut self) -> io::Result<()> {
        self.kind(b'P')?;
        while self.data.get(self.position) == Some(&b't') {
            self.string()?;
            let _length = self.number()?;
            self.kind(b'x')?;
            let length = u32::from_be_bytes(self.take()?) as usize;
            self.position = self.position.saturating_add(length);
        }
        self.string().map(drop)
    }

    pub fn is_empty(&self) -> bool {
        self.position >= self.data.len()
    }
}

fn wrong(what: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("the sound server sent something strange: {what}"),
    )
}

pub enum Incoming {
    Command(Message),
    /// Sound from the stream with this number.
    Sound(u32, Vec<u8>),
}

/// Reads the next command. Everything else is skipped.
pub fn read_message(socket: &mut impl Read) -> io::Result<Message> {
    loop {
        if let Incoming::Command(message) = read_next(socket)? {
            return Ok(message);
        }
    }
}

pub fn read_next(socket: &mut impl Read) -> io::Result<Incoming> {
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
        if length == 0 {
            continue;
        }
        if channel != CONTROL {
            return Ok(Incoming::Sound(channel, data));
        }
        let mut fields = Fields { data, position: 0 };
        let command = fields.number()?;
        let tag = fields.number()?;
        return Ok(Incoming::Command(Message {
            command,
            tag,
            fields,
        }));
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

/// A connection that the server has accepted.
pub struct Connection {
    pub socket: UnixStream,
    next_tag: u32,
}

impl Connection {
    pub fn open(app_name: &str) -> io::Result<Self> {
        let mut last_error = io::Error::new(io::ErrorKind::NotFound, "there is no sound server");
        for path in find_sockets() {
            let mut result = Self::try_open(&path, Duration::ZERO, app_name);
            // Without a cookie the server has to learn our user from the socket. That fails now and then when we write
            // before it is ready to look, so it gets more time.
            for wait in [20, 100] {
                let denied = io::ErrorKind::PermissionDenied;
                if result.as_ref().is_err_and(|error| error.kind() == denied) {
                    let wait = Duration::from_millis(wait);
                    result = Self::try_open(&path, wait, app_name);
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

    fn try_open(path: &Path, wait: Duration, app_name: &str) -> io::Result<Self> {
        let socket = UnixStream::connect(path)?;
        std::thread::sleep(wait);
        Self::greet(socket, app_name)
    }

    fn greet(socket: UnixStream, app_name: &str) -> io::Result<Self> {
        socket.set_read_timeout(Some(PATIENCE))?;
        socket.set_write_timeout(Some(PATIENCE))?;
        let mut connection = Self {
            socket,
            next_tag: 0,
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
        Ok(connection)
    }

    pub fn send(&mut self, command: u32, body: impl FnOnce(&mut Writer)) -> io::Result<u32> {
        let tag = self.next_tag;
        self.next_tag = self.next_tag.wrapping_add(1);
        let mut writer = Writer::new(command, tag);
        body(&mut writer);
        self.write(CONTROL, &writer.0)?;
        Ok(tag)
    }

    pub fn write(&mut self, channel: u32, body: &[u8]) -> io::Result<()> {
        let mut message = Vec::with_capacity(20 + body.len());
        // The last three are the place, relative to what was written before, and the kind of that.
        for number in [body.len() as u32, channel, 0, 0, 0] {
            message.extend(number.to_be_bytes());
        }
        message.extend(body);
        self.socket.write_all(&message)
    }

    /// Waits for the answer to a command, before there is a stream.
    pub fn answer(&mut self, tag: u32) -> io::Result<Fields> {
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
pub fn positions(channels: u32) -> Vec<u8> {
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
