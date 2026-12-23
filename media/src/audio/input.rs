//! Records from the microphones of the sound server.

use std::io;
use std::net::Shutdown;
use std::os::unix::net::UnixStream;

use super::AudioError;
use super::pulse::{
    BYTES, Connection, FLOAT_LITTLE_ENDIAN, Fields, Incoming, NOTHING, command, positions,
    read_next,
};

/// How much sound comes at once, in milliseconds. Shorter pieces make a call feel closer, and cost more.
const PIECE: u32 = 10;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Microphone {
    /// Stays the same as long as the device has the same place.
    pub id: String,
    /// For people.
    pub name: String,
}

/// Gets interleaved samples in time, and `None` once when the microphone is gone.
pub type TakeSamples = Box<dyn FnMut(Option<&[f32]>) + Send>;

/// Records until it is dropped.
pub struct AudioInput {
    socket: UnixStream,
}

impl Drop for AudioInput {
    fn drop(&mut self) {
        // This ends the thread too.
        let _ = self.socket.shutdown(Shutdown::Both);
    }
}

/// All microphones, the usual one first.
pub fn microphones(app_name: &str) -> Result<Vec<Microphone>, AudioError> {
    list(app_name).map_err(|error| AudioError(format!("cannot look for microphones: {error}")))
}

fn list(app_name: &str) -> io::Result<Vec<Microphone>> {
    let mut server = Connection::open(app_name)?;
    let tag = server.send(command::GET_SERVER_INFO, |_| {})?;
    let mut answer = server.answer(tag)?;
    // The program, its version, the user and the machine.
    for _ in 0..4 {
        answer.string()?;
    }
    sample_format(&mut answer)?;
    let _speaker = answer.string()?;
    let usual = answer.string()?;

    let tag = server.send(command::GET_SOURCE_INFO_LIST, |_| {})?;
    let mut answer = server.answer(tag)?;
    let mut found = Vec::new();
    while !answer.is_empty() {
        let (microphone, is_monitor) = source(&mut answer)?;
        // The sound of a speaker counts as a source too, but it is not a microphone unless the user made it one.
        if !is_monitor || microphone.id == usual {
            found.push(microphone);
        }
    }
    found.sort_by_key(|microphone| microphone.id != usual);
    Ok(found)
}

fn source(fields: &mut Fields) -> io::Result<(Microphone, bool)> {
    let _index = fields.number()?;
    let id = fields.string()?;
    let name = fields.string()?;
    sample_format(fields)?;
    channel_map(fields)?;
    let _module = fields.number()?;
    fields.volume()?;
    let _muted = fields.flag()?;
    let monitored = fields.number()?;
    let _monitored_name = fields.string()?;
    let _latency = fields.micros()?;
    let _driver = fields.string()?;
    let _flags = fields.number()?;
    fields.properties()?;
    let _wanted_latency = fields.micros()?;
    fields.kind(b'V')?;
    fields.take::<4>()?;
    // State, steps of the volume, card.
    for _ in 0..3 {
        fields.number()?;
    }
    for _ in 0..fields.number()? {
        let _name = fields.string()?;
        let _description = fields.string()?;
        let _priority = fields.number()?;
        let _is_plugged_in = fields.number()?;
    }
    let _port = fields.string()?;
    fields.kind(b'B')?;
    for _ in 0..fields.take::<1>()?[0] {
        fields.kind(b'f')?;
        fields.kind(b'B')?;
        fields.take::<1>()?;
        fields.properties()?;
    }
    let name = if name.is_empty() { id.clone() } else { name };
    Ok((Microphone { id, name }, monitored != NOTHING))
}

fn sample_format(fields: &mut Fields) -> io::Result<()> {
    fields.kind(b'a')?;
    fields.take::<6>().map(drop)
}

fn channel_map(fields: &mut Fields) -> io::Result<()> {
    fields.kind(b'm')?;
    for _ in 0..fields.take::<1>()?[0] {
        fields.take::<1>()?;
    }
    Ok(())
}

/// Starts to record. Without an `id`, the sound server chooses the microphone.
pub fn open_input(
    app_name: &str,
    id: Option<&str>,
    rate: u32,
    channels: u32,
    take: TakeSamples,
) -> Result<AudioInput, AudioError> {
    record(app_name, id, rate, channels, take)
        .map_err(|error| AudioError(format!("cannot use the microphone: {error}")))
}

fn record(
    app_name: &str,
    id: Option<&str>,
    rate: u32,
    channels: u32,
    mut take: TakeSamples,
) -> io::Result<AudioInput> {
    let mut server = Connection::open(app_name)?;
    let piece = rate / 100 * PIECE / 10 * channels * BYTES as u32;
    let tag = server.send(command::CREATE_RECORD_STREAM, |body| {
        body.0.extend([b'a', FLOAT_LITTLE_ENDIAN, channels as u8]);
        body.0.extend(rate.to_be_bytes());
        body.0.extend([b'm', channels as u8]);
        body.0.extend(positions(channels));
        body.number(NOTHING);
        match id {
            Some(id) => body.string(id),
            None => body.no_string(),
        };
        // The longest buffer is up to the server. Record at once.
        body.number(NOTHING).flag(false).number(piece);
        // No remap, no remix, fixed format, rate and channels, no move, variable rate, peaks only: all no.
        for _ in 0..8 {
            body.flag(false);
        }
        // The size of a piece is for the whole way, not only for the stream.
        body.flag(true);
        body.properties(&[("media.name", app_name)]);
        // Not what one other stream plays.
        body.number(NOTHING);
        // No early request, no inhibition of auto suspend, no failing on suspend.
        for _ in 0..3 {
            body.flag(false);
        }
        // No other formats.
        body.0.extend([b'B', 0]);
        body.0.extend([b'v', channels as u8]);
        for _ in 0..channels {
            body.0.extend(0x10000u32.to_be_bytes());
        }
        // Muted, whether the volume and muted are set, relative volume, pass through.
        for _ in 0..5 {
            body.flag(false);
        }
    })?;
    let stream = server.answer(tag)?.number()?;
    server.socket.set_read_timeout(None)?;
    // The thread owns the connection. This one is only there to end it.
    let socket = server.socket.try_clone()?;
    std::thread::Builder::new()
        .name("microphone".into())
        .spawn(move || {
            let mut samples = Vec::new();
            loop {
                match read_next(&mut server.socket) {
                    Ok(Incoming::Sound(number, bytes)) if number == stream => {
                        samples.clear();
                        let values = bytes.as_chunks().0.iter().copied().map(f32::from_le_bytes);
                        samples.extend(
                            values.map(|value| if value.is_finite() { value } else { 0.0 }),
                        );
                        take(Some(&samples));
                    }
                    Ok(Incoming::Command(message))
                        if message.command == command::RECORD_STREAM_KILLED =>
                    {
                        break;
                    }
                    Ok(_) => {}
                    Err(error) => {
                        log::debug!("the microphone stopped: {error}");
                        break;
                    }
                }
            }
            take(None);
        })?;
    Ok(AudioInput { socket })
}
