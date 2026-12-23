//! The way to a relay: packets, a stream, or a stream with TLS.

use std::io::{self, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpStream, UdpSocket};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rustls::pki_types::ServerName;
use rustls::{ClientConfig, ClientConnection};
use rustls_platform_verifier::BuilderVerifierExt;

use super::address::{Place, Way};
use super::relay::next_length;
use crate::live::lock;

const CONNECT_TIME: Duration = Duration::from_secs(5);
/// Packets that wait for a slow stream. More would come too late to be of use.
const MOST_WAITING: usize = 128;
const PACKET_SIZE: usize = 2000;
const READ_SIZE: usize = 16 * 1024;

/// Gets each message of the relay, and nothing when the way is gone. Says whether it wants more.
pub type Hear = Box<dyn Fn(Option<Vec<u8>>) -> bool + Send>;

enum Sender {
    Packets(Arc<UdpSocket>),
    Stream(SyncSender<Vec<u8>>),
}

/// The way ends when this is dropped.
pub struct Link {
    /// The address of this computer that the relay sees, or its router.
    pub own: SocketAddr,
    sender: Sender,
    is_over: Arc<AtomicBool>,
}

impl Drop for Link {
    fn drop(&mut self) {
        self.is_over.store(true, Ordering::Relaxed);
    }
}

impl Link {
    /// Finds the relay and connects to it. It can take long.
    pub fn open(place: &Place, hear: Hear) -> io::Result<Self> {
        if !place.is_allowed() {
            return Err(io::Error::other("relays may not use this port"));
        }
        let mut last = io::Error::from(io::ErrorKind::NotFound);
        for address in place.find() {
            let connected = match place.way {
                Way::Packets => reach(address),
                Way::Stream | Way::Secret => {
                    TcpStream::connect_timeout(&address, CONNECT_TIME).map(Connected::Stream)
                }
            };
            match connected {
                Ok(Connected::Packets(socket)) => return Self::with_packets(socket, hear),
                Ok(Connected::Stream(stream)) => return Self::with_stream(stream, place, hear),
                Err(error) => last = error,
            }
        }
        Err(last)
    }

    fn with_packets(socket: UdpSocket, hear: Hear) -> io::Result<Self> {
        socket.set_read_timeout(Some(Duration::from_millis(500)))?;
        let own = socket.local_addr()?;
        let socket = Arc::new(socket);
        let is_over = Arc::new(AtomicBool::new(false));
        let (reader, reader_is_over) = (socket.clone(), is_over.clone());
        start(move || {
            let mut buffer = [0; PACKET_SIZE];
            while !reader_is_over.load(Ordering::Relaxed) {
                // Errors are answers of the network to one packet, such as "nobody is here".
                if let Ok(length) = reader.recv(&mut buffer)
                    && !hear(Some(buffer[..length].to_vec()))
                {
                    return;
                }
            }
        })?;
        Ok(Self {
            own,
            sender: Sender::Packets(socket),
            is_over,
        })
    }

    fn with_stream(mut stream: TcpStream, place: &Place, hear: Hear) -> io::Result<Self> {
        let own = stream.local_addr()?;
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(CONNECT_TIME))?;
        stream.set_write_timeout(Some(CONNECT_TIME))?;
        let secret = match place.way {
            Way::Secret => Some(Arc::new(Mutex::new(shake_hands(&mut stream, &place.host)?))),
            _ => None,
        };
        stream.set_read_timeout(None)?;
        let (sender, waiting) = sync_channel(MOST_WAITING);
        let (writer, writer_secret) = (stream.try_clone()?, secret.clone());
        start(move || {
            if let Err(error) = write_stream(&writer, writer_secret.as_deref(), &waiting) {
                log::debug!("A stream to a relay ended: {error}");
            }
            // The reader stops too.
            let _ = writer.shutdown(Shutdown::Both);
        })?;
        start(move || {
            if let Err(error) = read_stream(stream, secret.as_deref(), &hear) {
                log::debug!("A stream from a relay ended: {error}");
            }
            hear(None);
        })?;
        Ok(Self {
            own,
            sender: Sender::Stream(sender),
            is_over: Arc::default(),
        })
    }

    /// Never waits. What does not fit is lost, as on any network.
    pub fn send(&self, message: Vec<u8>) {
        let is_sent = match &self.sender {
            Sender::Packets(socket) => socket.send(&message).is_ok(),
            Sender::Stream(sender) => sender.try_send(message).is_ok(),
        };
        if !is_sent {
            log::debug!("A packet to a relay was not sent.");
        }
    }
}

enum Connected {
    Packets(UdpSocket),
    Stream(TcpStream),
}

/// Fails when there is no way to this kind of address.
fn reach(address: SocketAddr) -> io::Result<Connected> {
    let own: SocketAddr = if address.is_ipv4() {
        ([0; 4], 0).into()
    } else {
        ([0_u16; 8], 0).into()
    };
    let socket = UdpSocket::bind(own)?;
    socket.connect(address)?;
    Ok(Connected::Packets(socket))
}

fn start(run: impl FnOnce() + Send + 'static) -> io::Result<()> {
    let thread = std::thread::Builder::new().name("call relay".into());
    thread.spawn(run).map(drop)
}

/// The same certificates count as for websites.
fn shake_hands(stream: &mut TcpStream, host: &str) -> io::Result<ClientConnection> {
    let provider = Arc::new(rustls_rustcrypto::provider());
    let config = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .and_then(BuilderVerifierExt::with_platform_verifier)
        .map_err(io::Error::other)?
        .with_no_client_auth();
    let name = ServerName::try_from(host.to_owned()).map_err(io::Error::other)?;
    let mut secret = ClientConnection::new(Arc::new(config), name).map_err(io::Error::other)?;
    while secret.is_handshaking() {
        secret.complete_io(stream)?;
    }
    Ok(secret)
}

fn write_stream(
    mut stream: &TcpStream,
    secret: Option<&Mutex<ClientConnection>>,
    waiting: &Receiver<Vec<u8>>,
) -> io::Result<()> {
    for message in waiting {
        let Some(secret) = secret else {
            stream.write_all(&message)?;
            continue;
        };
        let mut hidden = Vec::new();
        {
            let mut secret = lock(secret);
            secret.writer().write_all(&message)?;
            while secret.wants_write() {
                secret.write_tls(&mut hidden)?;
            }
        }
        // Not while the reader waits for the lock.
        stream.write_all(&hidden)?;
    }
    Ok(())
}

fn read_stream(
    mut stream: TcpStream,
    secret: Option<&Mutex<ClientConnection>>,
    hear: &Hear,
) -> io::Result<()> {
    let mut buffer = vec![0; READ_SIZE];
    let mut messages = Vec::new();
    loop {
        let length = stream.read(&mut buffer)?;
        if length == 0 {
            return Ok(());
        }
        let mut rest = &buffer[..length];
        match secret {
            None => messages.extend(rest),
            Some(secret) => {
                let mut secret = lock(secret);
                while !rest.is_empty() {
                    secret.read_tls(&mut rest)?;
                    let state = secret.process_new_packets().map_err(io::Error::other)?;
                    let start = messages.len();
                    messages.resize(start + state.plaintext_bytes_to_read(), 0);
                    secret.reader().read_exact(&mut messages[start..])?;
                }
            }
        }
        let mut start = 0;
        while let Some(length) = next_length(&messages[start..])
            .map_err(|()| io::Error::from(io::ErrorKind::InvalidData))?
        {
            if !hear(Some(messages[start..start + length].to_vec())) {
                return Ok(());
            }
            start += length;
        }
        messages.drain(..start);
    }
}
