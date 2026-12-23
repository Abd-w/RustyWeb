//! Plays on a sound server.

use std::io;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

use super::super::AudioError;
use super::super::pulse::{
    BYTES, Connection, FLOAT_LITTLE_ENDIAN, Fields, Message, NOTHING, PATIENCE, command, positions,
    read_message,
};
use super::{Event, Shared};

/// The time from handing samples over to hearing them that we ask for, in milliseconds. The server divides it between
/// its own buffer and that of the device.
const LATENCY: u32 = 80;
/// How much the server should ask for at once, in milliseconds.
const REQUEST: u32 = 20;
/// A connection with one stream.
struct Playing {
    server: Connection,
    /// The number of the stream.
    stream: u32,
    /// How many bytes the server is waiting for.
    wanted: usize,
}

impl Playing {
    fn open(app_name: &str, rate: u32, channels: u32) -> io::Result<Self> {
        let mut server = Connection::open(app_name)?;
        let frame = channels * BYTES as u32;
        let bytes = |millis: u32| (rate / 100 * millis / 10).max(1) * frame;
        let tag = server.send(command::CREATE_PLAYBACK_STREAM, |body| {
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
        let mut answer = server.answer(tag)?;
        let stream = answer.number()?;
        let _index = answer.number()?;
        let wanted = answer.number()? as usize;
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
        server.socket.set_read_timeout(None)?;
        Ok(Self {
            server,
            stream,
            wanted,
        })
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
    first: Playing,
}

impl Player {
    pub fn new(app_name: &str, rate: u32, channels: u32) -> Result<Self, AudioError> {
        let first = Playing::open(app_name, rate, channels)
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
            match Playing::open(&self.app_name, shared.rate, shared.channels) {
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
    connection: Playing,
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
    fn new(connection: Playing, number: u32, shared: &'a Shared) -> Self {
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
        let mut socket = self.connection.server.socket.try_clone()?;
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
                    .server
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
            self.connection
                .server
                .write(self.connection.stream, bytes)?;
            self.connection.wanted -= frames * frame;
        }
        Ok(())
    }

    fn cork(&mut self, corked: bool) -> io::Result<()> {
        let stream = self.connection.stream;
        self.connection
            .server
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
            .server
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
