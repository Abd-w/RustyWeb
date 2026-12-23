//! A small relay (TURN) for tests. It was written apart from the client, from the RFCs.
//!
//! The keys beside this file protect nothing: only these tests trust them.

use std::collections::HashMap;
use std::io::{ErrorKind, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, TcpListener, UdpSocket};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hmac::{Hmac, KeyInit, Mac};
use md5::{Digest, Md5};
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use sha1::Sha1;

pub const USER: &str = "somebody";
pub const PASSWORD: &str = "a secret";
const REALM: &str = "tests";
const COOKIE: u32 = 0x2112_a442;

#[derive(Clone, Copy, Eq, PartialEq)]
pub enum Way {
    Udp,
    Tcp,
    Tls,
}

pub struct TestRelay {
    pub url: String,
    /// Packets that were passed on, in both directions.
    pub passed: Arc<AtomicUsize>,
    /// The addresses that clients named.
    pub peers: Peers,
}

type Counters = (Arc<AtomicUsize>, Peers);
type Peers = Arc<Mutex<Vec<SocketAddrV4>>>;

/// One client.
struct Allocation {
    is_stream: bool,
    socket: Option<UdpSocket>,
    channels: HashMap<u16, SocketAddrV4>,
    /// It changes after the first use, as if it was too old.
    nonce: usize,
    passed: Arc<AtomicUsize>,
    peers: Peers,
}

fn attribute(kind: u16, value: &[u8]) -> Vec<u8> {
    let mut all = [kind.to_be_bytes(), (value.len() as u16).to_be_bytes()].concat();
    all.extend(value);
    all.resize(all.len().next_multiple_of(4), 0);
    all
}

fn hidden(address: SocketAddrV4) -> [u8; 8] {
    let number = u64::from(address.port() ^ 0x2112) << 32
        | u64::from(u32::from(*address.ip()) ^ COOKIE)
        | 1 << 48;
    number.to_be_bytes()
}

fn shown(value: &[u8]) -> SocketAddrV4 {
    let number = u64::from_be_bytes(value.try_into().unwrap());
    let ip = Ipv4Addr::from(number as u32 ^ COOKIE);
    SocketAddrV4::new(ip, (number >> 32) as u16 ^ 0x2112)
}

fn proof(covered: &[u8]) -> Vec<u8> {
    let key = Md5::digest(format!("{USER}:{REALM}:{PASSWORD}"));
    let mut hash = Hmac::<Sha1>::new_from_slice(&key).unwrap();
    hash.update(covered);
    hash.finalize().into_bytes().to_vec()
}

fn answer(kind: u16, id: &[u8], body: &[u8], is_proven: bool) -> Vec<u8> {
    let length = body.len() + if is_proven { 24 } else { 0 };
    let mut message = [kind.to_be_bytes(), (length as u16).to_be_bytes()].concat();
    message.extend(COOKIE.to_be_bytes());
    message.extend(id);
    message.extend(body);
    if is_proven {
        let proof = proof(&message);
        message.extend(attribute(8, &proof));
    }
    message
}

impl Allocation {
    fn new(is_stream: bool, (passed, peers): Counters) -> Self {
        Self {
            is_stream,
            socket: None,
            channels: HashMap::new(),
            nonce: 0,
            passed,
            peers,
        }
    }

    fn nonce(&self) -> String {
        format!("nonce {}", self.nonce.min(2))
    }

    fn take(&mut self, message: &[u8]) -> Option<Vec<u8>> {
        let kind = u16::from_be_bytes([message[0], message[1]]);
        let length = usize::from(u16::from_be_bytes([message[2], message[3]]));
        if kind >= 0x4000 {
            let to = self.channels.get(&kind).expect("the channel was asked for");
            let data = &message[4..4 + length];
            // Some addresses of the tests lead nowhere.
            let _ = self.socket.as_ref().unwrap().send_to(data, to);
            self.passed.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        assert_eq!(message.len(), 20 + length);
        let id = &message[8..20];
        let mut parts = HashMap::new();
        let mut at = 20;
        while at < message.len() {
            let part = |at: usize| usize::from(u16::from_be_bytes([message[at], message[at + 1]]));
            let length = part(at + 2);
            parts.insert(part(at), (at, &message[at + 4..at + 4 + length]));
            at += 4 + length.next_multiple_of(4);
        }
        if kind == 1 {
            // Where the client is does not matter here.
            return Some(answer(0x101, id, &[], false));
        }
        let refusal = |code: [u8; 2]| {
            let mut body = attribute(9, &[0, 0, code[0], code[1]]);
            body.extend(attribute(0x14, REALM.as_bytes()));
            body.extend(attribute(0x15, self.nonce().as_bytes()));
            Some(answer(kind | 0x110, id, &body, false))
        };
        let Some((at, given)) = parts.get(&8) else {
            return refusal([4, 1]);
        };
        // The length in the message covers the proof, and nothing comes after it.
        if proof(&message[..*at]) != *given || parts[&6].1 != USER.as_bytes() {
            return refusal([4, 1]);
        }
        if parts[&0x15].1 != self.nonce().as_bytes() {
            return refusal([4, 38]);
        }
        let mut body = Vec::new();
        match kind {
            3 => {
                assert_eq!(parts[&0x19].1, [17, 0, 0, 0]);
                let socket = UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
                socket.set_nonblocking(true).unwrap();
                let SocketAddr::V4(address) = socket.local_addr().unwrap() else {
                    unreachable!("it was bound to IPv4");
                };
                self.socket = Some(socket);
                body.extend(attribute(0x16, &hidden(address)));
                body.extend(attribute(0x0d, &600_u32.to_be_bytes()));
            }
            4 => {
                let time = parts.get(&0x0d).map_or(&[0, 0, 2, 88][..], |part| part.1);
                if time == [0; 4] {
                    self.socket = None;
                }
                body.extend(attribute(0x0d, time));
            }
            9 => {
                let number = parts[&0x0c].1;
                let number = u16::from_be_bytes([number[0], number[1]]);
                assert!((0x4000..0x5000).contains(&number));
                let peer = shown(parts[&0x12].1);
                self.peers.lock().unwrap().push(peer);
                self.channels.insert(number, peer);
            }
            _ => panic!("{kind:x} is not known"),
        }
        self.nonce += 1;
        Some(answer(kind | 0x100, id, &body, true))
    }

    /// What came for the client.
    fn give(&self) -> Vec<Vec<u8>> {
        let mut all = Vec::new();
        let mut buffer = [0; 2000];
        while let Some(socket) = &self.socket
            && let Ok((length, SocketAddr::V4(from))) = socket.recv_from(&mut buffer)
        {
            let data = &buffer[..length];
            let mut channels = self.channels.iter();
            let message = match channels.find(|(_, address)| **address == from) {
                Some((number, _)) => {
                    let mut message = attribute(*number, data);
                    if !self.is_stream {
                        message.truncate(4 + length);
                    }
                    message
                }
                // A real relay looks at the address first, but on this computer all are the same.
                None if self.channels.is_empty() => continue,
                None => {
                    let mut body = attribute(0x12, &hidden(from));
                    body.extend(attribute(0x13, data));
                    answer(0x17, &[9; 12], &body, false)
                }
            };
            self.passed.fetch_add(1, Ordering::Relaxed);
            all.push(message);
        }
        all
    }
}

const PAUSE: Duration = Duration::from_millis(1);

fn serve_packets(socket: &UdpSocket, counters: &Counters) {
    let mut clients = HashMap::new();
    let mut buffer = [0; 2000];
    loop {
        while let Ok((length, from)) = socket.recv_from(&mut buffer) {
            let client = clients
                .entry(from)
                .or_insert_with(|| Allocation::new(false, counters.clone()));
            if let Some(answer) = client.take(&buffer[..length]) {
                let _ = socket.send_to(&answer, from);
            }
        }
        for (address, client) in &clients {
            for message in client.give() {
                let _ = socket.send_to(&message, address);
            }
        }
        std::thread::sleep(PAUSE);
    }
}

fn serve_stream(mut stream: impl Read + Write, counters: Counters) {
    let mut client = Allocation::new(true, counters);
    let mut waiting = Vec::new();
    let mut buffer = [0; 5000];
    loop {
        match stream.read(&mut buffer) {
            Ok(0) => return,
            Ok(length) => waiting.extend(&buffer[..length]),
            Err(error) if error.kind() == ErrorKind::WouldBlock => {}
            Err(_) => return,
        }
        while waiting.len() >= 4 {
            let length = usize::from(u16::from_be_bytes([waiting[2], waiting[3]]));
            let length = if waiting[0] < 0x40 {
                20 + length
            } else {
                4 + length.next_multiple_of(4)
            };
            if waiting.len() < length {
                break;
            }
            let message: Vec<u8> = waiting.drain(..length).collect();
            if let Some(answer) = client.take(&message)
                && stream.write_all(&answer).is_err()
            {
                return;
            }
        }
        for message in client.give() {
            if stream.write_all(&message).is_err() {
                return;
            }
        }
        std::thread::sleep(PAUSE);
    }
}

impl TestRelay {
    pub fn start(way: Way) -> Self {
        let (passed, peers) = Counters::default();
        let counter = (passed.clone(), peers.clone());
        if way == Way::Udp {
            let socket = UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
            socket.set_nonblocking(true).unwrap();
            let url = format!("turn:{}", socket.local_addr().unwrap());
            std::thread::spawn(move || serve_packets(&socket, &counter));
            return Self { url, passed, peers };
        }
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let url = match way {
            Way::Tls => format!("turns:localhost:{port}?transport=tcp"),
            _ => format!("turn:127.0.0.1:{port}?transport=tcp"),
        };
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let (stream, counter) = (stream.unwrap(), counter.clone());
                std::thread::spawn(move || {
                    if way == Way::Tcp {
                        stream.set_nonblocking(true).unwrap();
                        return serve_stream(stream, counter);
                    }
                    let mut stream = rustls::StreamOwned::new(secret(), stream);
                    while stream.conn.is_handshaking() {
                        if stream.conn.complete_io(&mut stream.sock).is_err() {
                            // The client does not trust the certificate.
                            return;
                        }
                    }
                    stream.sock.set_nonblocking(true).unwrap();
                    serve_stream(stream, counter);
                });
            }
        });
        Self { url, passed, peers }
    }
}

fn secret() -> rustls::ServerConnection {
    let certificate = CertificateDer::from_pem_slice(include_bytes!("cert.pem")).unwrap();
    let key = PrivateKeyDer::from_pem_slice(include_bytes!("key.pem")).unwrap();
    let provider = Arc::new(rustls_rustcrypto::provider());
    let config = rustls::ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(vec![certificate], key)
        .unwrap();
    rustls::ServerConnection::new(Arc::new(config)).unwrap()
}
