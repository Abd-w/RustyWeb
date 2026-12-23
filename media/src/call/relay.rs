//! Speaks with a relay (TURN, RFC 8656), which passes packets on when the network allows no direct way.
//!
//! This is only the language, without sockets and clocks. `Relay` collects in `out` what has to be sent to the relay.

use std::net::SocketAddr;
use std::ops::Range;
use std::time::{Duration, Instant};

use hmac::{Hmac, KeyInit, Mac};
use md5::{Digest, Md5};
use sha1::Sha1;

use super::address::{MAGIC, read_address, write_address};
use super::names;

const ALLOCATE: u16 = 0x0003;
const REFRESH: u16 = 0x0004;
const BIND: u16 = 0x0009;
/// A packet from an address that has no channel.
const DATA_INDICATION: u16 = 0x0017;
const SUCCESS: u16 = 0x0100;
const ERROR: u16 = 0x0110;

const USERNAME: u16 = 0x0006;
const INTEGRITY: u16 = 0x0008;
const ERROR_CODE: u16 = 0x0009;
const CHANNEL_NUMBER: u16 = 0x000c;
const LIFETIME: u16 = 0x000d;
const PEER_ADDRESS: u16 = 0x0012;
const DATA: u16 = 0x0013;
const REALM: u16 = 0x0014;
const NONCE: u16 = 0x0015;
const RELAYED_ADDRESS: u16 = 0x0016;
const REQUESTED_TRANSPORT: u16 = 0x0019;

const HEADER: usize = 20;
const UDP: u8 = 17;
const FIRST_CHANNEL: u16 = 0x4000;
/// Other sides that one relay is used for. Each address of the other side counts.
const MOST_PEERS: usize = 64;
/// Packets that wait until the relay allows an address.
const MOST_WAITING: usize = 4;
/// The relay forgets after 5 minutes whom it lets through.
const BIND_AGAIN: Duration = Duration::from_secs(4 * 60);
const FIRST_WAIT: Duration = Duration::from_millis(500);
const LONGEST_WAIT: Duration = Duration::from_secs(4);
const MOST_TRIES: u32 = 7;
/// Through a stream nothing gets lost, so it is asked once.
const STREAM_WAIT: Duration = Duration::from_secs(10);
/// How often a relay may say that the last proof is not enough.
const MOST_REFUSALS: u32 = 3;

/// The most bytes that the standards allow. Without limits, a page could write messages that are too long to send.
const LONGEST_NAME: usize = 508;
const LONGEST_VALUE: usize = 763;

type Id = [u8; 12];

struct Message<'a> {
    kind: u16,
    id: Id,
    parts: Vec<(u16, &'a [u8])>,
    /// Where the proof starts.
    proof: Option<usize>,
    bytes: &'a [u8],
}

impl<'a> Message<'a> {
    fn read(bytes: &'a [u8]) -> Option<Self> {
        let header = bytes.first_chunk::<HEADER>()?;
        let length = usize::from(u16::from_be_bytes([header[2], header[3]]));
        if header[0] >= 0x40 || header[4..8] != MAGIC || bytes.len() < HEADER + length {
            return None;
        }
        let bytes = &bytes[..HEADER + length];
        let mut parts = Vec::new();
        let mut proof = None;
        let mut at = HEADER;
        while let Some(start) = bytes.get(at..at + 4) {
            let kind = u16::from_be_bytes([start[0], start[1]]);
            let length = usize::from(u16::from_be_bytes([start[2], start[3]]));
            let value = bytes.get(at + 4..at + 4 + length)?;
            if kind == INTEGRITY {
                proof = Some(at);
                // Nothing after it is proven.
                break;
            }
            parts.push((kind, value));
            at += 4 + length.next_multiple_of(4);
        }
        Some(Self {
            kind: u16::from_be_bytes([header[0], header[1]]),
            id: header[8..].try_into().expect("12 bytes are left"),
            parts,
            proof,
            bytes,
        })
    }

    fn part(&self, kind: u16) -> Option<&'a [u8]> {
        let mut parts = self.parts.iter();
        parts.find(|(own, _)| *own == kind).map(|(_, value)| *value)
    }

    fn text(&self, kind: u16) -> Option<Vec<u8>> {
        self.part(kind).map(<[u8]>::to_vec)
    }

    fn address(&self, kind: u16) -> Option<SocketAddr> {
        read_address(self.part(kind)?, &self.bytes[4..HEADER])
    }

    fn error(&self) -> u16 {
        match self.part(ERROR_CODE) {
            Some(&[_, _, hundreds, rest, ..]) => u16::from(hundreds & 7) * 100 + u16::from(rest),
            _ => 0,
        }
    }

    /// Whether it was written by somebody who knows the password.
    fn is_proven(&self, key: &[u8]) -> bool {
        let Some(at) = self.proof else {
            return false;
        };
        let Some(proof) = self.bytes.get(at + 4..at + 24) else {
            return false;
        };
        let mut covered = self.bytes[..at].to_vec();
        set_length(&mut covered, at + 24 - HEADER);
        hash(key, &covered).verify_slice(proof).is_ok()
    }
}

fn set_length(message: &mut [u8], length: usize) {
    let length = u16::try_from(length).expect("all parts have a limit");
    message[2..4].copy_from_slice(&length.to_be_bytes());
}

fn hash(key: &[u8], covered: &[u8]) -> Hmac<Sha1> {
    let mut hash = Hmac::<Sha1>::new_from_slice(key).expect("keys can have any length");
    hash.update(covered);
    hash
}

fn write(kind: u16, id: Id, parts: &[(u16, &[u8])], key: Option<&[u8]>) -> Vec<u8> {
    let mut message = kind.to_be_bytes().to_vec();
    message.extend([0, 0]);
    message.extend(MAGIC);
    message.extend(id);
    let add = |message: &mut Vec<u8>, kind: u16, value: &[u8]| {
        message.extend(kind.to_be_bytes());
        let length = u16::try_from(value.len()).expect("all values have a limit");
        message.extend(length.to_be_bytes());
        message.extend(value);
        message.resize(message.len().next_multiple_of(4), 0);
    };
    for (kind, value) in parts {
        add(&mut message, *kind, value);
    }
    if let Some(key) = key {
        // The proof covers a length that includes itself.
        let length = message.len() + 24 - HEADER;
        set_length(&mut message, length);
        let proof = hash(key, &message).finalize().into_bytes();
        add(&mut message, INTEGRITY, &proof);
    }
    let length = message.len() - HEADER;
    set_length(&mut message, length);
    message
}

/// How long the next message in a stream is. Without a value, more has to come first.
pub fn next_length(stream: &[u8]) -> Result<Option<usize>, ()> {
    let Some(start) = stream.first_chunk::<4>() else {
        return Ok(None);
    };
    let length = usize::from(u16::from_be_bytes([start[2], start[3]]));
    let length = match start[0] {
        0..0x40 => HEADER + length,
        0x40..0x50 => 4 + length.next_multiple_of(4),
        _ => return Err(()),
    };
    Ok((stream.len() >= length).then_some(length))
}

/// What proves that this side may use the relay. The relay tells the first two.
struct Access {
    realm: Vec<u8>,
    nonce: Vec<u8>,
    key: [u8; 16],
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Wish {
    Allocate,
    Refresh,
    /// Gives the peer with this index a channel, and lets its packets through.
    Bind(usize),
}

struct Question {
    wish: Wish,
    id: Id,
    message: Vec<u8>,
    tries: u32,
    refusals: u32,
    /// When it is asked again, or was asked for too long.
    next: Instant,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Way {
    New,
    Asked,
    Open,
    /// The relay does not want to send there.
    Refused,
}

struct Peer {
    address: SocketAddr,
    way: Way,
    is_used: bool,
    bind_again: Instant,
    waiting: Vec<Vec<u8>>,
}

#[derive(Debug, Eq, PartialEq)]
pub enum Heard {
    Nothing,
    /// The other side reaches this one under this address of the relay.
    Ready(SocketAddr),
    /// A packet from this address, with its place in what was received.
    Packet(SocketAddr, Range<usize>),
    /// It cannot be used any more.
    Over(String),
}

pub struct Relay {
    user: String,
    password: String,
    is_stream: bool,
    access: Option<Access>,
    address: Option<SocketAddr>,
    refresh_at: Option<Instant>,
    questions: Vec<Question>,
    peers: Vec<Peer>,
    /// What has to go to the relay.
    pub out: Vec<Vec<u8>>,
}

impl Relay {
    pub fn new(user: String, password: String, is_stream: bool) -> Self {
        Self {
            user,
            password,
            is_stream,
            access: None,
            address: None,
            refresh_at: None,
            questions: Vec::new(),
            peers: Vec::new(),
            out: Vec::new(),
        }
    }

    pub fn start(&mut self, now: Instant) -> Heard {
        if self.user.len() > LONGEST_NAME {
            return Heard::Over("the user name is too long".into());
        }
        self.ask(Wish::Allocate, 0, now);
        Heard::Nothing
    }

    /// The address that the other side sends to.
    pub fn address(&self) -> Option<SocketAddr> {
        self.address
    }

    /// Gives the address back.
    pub fn close(&mut self) {
        if self.address.take().is_some() {
            let message = self.message(REFRESH, names::random_id(), &[(LIFETIME, &[0; 4])]);
            self.out.push(message);
        }
    }

    fn message(&self, kind: u16, id: Id, parts: &[(u16, &[u8])]) -> Vec<u8> {
        let mut parts = parts.to_vec();
        if let Some(access) = &self.access {
            parts.push((USERNAME, self.user.as_bytes()));
            parts.push((REALM, &access.realm));
            parts.push((NONCE, &access.nonce));
        }
        let key = self.access.as_ref().map(|access| &access.key[..]);
        write(kind, id, &parts, key)
    }

    fn ask(&mut self, wish: Wish, refusals: u32, now: Instant) {
        let id = names::random_id();
        let message = match wish {
            Wish::Allocate => self.message(ALLOCATE, id, &[(REQUESTED_TRANSPORT, &[UDP, 0, 0, 0])]),
            Wish::Refresh => self.message(REFRESH, id, &[]),
            Wish::Bind(index) => {
                let mut mask = [0; 16];
                mask[..4].copy_from_slice(&MAGIC);
                mask[4..].copy_from_slice(&id);
                let address = write_address(self.peers[index].address, &mask);
                let [high, low] = channel_of(index).to_be_bytes();
                let parts: [(u16, &[u8]); 2] = [
                    (CHANNEL_NUMBER, &[high, low, 0, 0]),
                    (PEER_ADDRESS, &address),
                ];
                self.message(BIND, id, &parts)
            }
        };
        self.out.push(message.clone());
        let wait = if self.is_stream {
            STREAM_WAIT
        } else {
            FIRST_WAIT
        };
        self.questions.push(Question {
            wish,
            id,
            message,
            tries: 1,
            refusals,
            next: now + wait,
        });
    }

    /// Sends a packet to the other side.
    pub fn send(&mut self, to: SocketAddr, data: &[u8], now: Instant) {
        let known = self.peers.iter().position(|peer| peer.address == to);
        let index = match known {
            Some(index) => index,
            None if self.peers.len() < MOST_PEERS => {
                self.peers.push(Peer {
                    address: to,
                    way: Way::New,
                    is_used: true,
                    bind_again: now,
                    waiting: Vec::new(),
                });
                self.peers.len() - 1
            }
            None => return,
        };
        let peer = &mut self.peers[index];
        peer.is_used = true;
        match peer.way {
            Way::Refused => {}
            Way::Open => {
                let packet = self.channel_packet(index, data);
                self.out.extend(packet);
            }
            Way::New | Way::Asked => {
                if peer.waiting.len() == MOST_WAITING {
                    peer.waiting.remove(0);
                }
                peer.waiting.push(data.to_vec());
                if peer.way == Way::New {
                    peer.way = Way::Asked;
                    self.ask(Wish::Bind(index), 0, now);
                }
            }
        }
    }

    fn channel_packet(&self, index: usize, data: &[u8]) -> Option<Vec<u8>> {
        let mut packet = Vec::with_capacity(data.len() + 8);
        packet.extend(channel_of(index).to_be_bytes());
        packet.extend(u16::try_from(data.len()).ok()?.to_be_bytes());
        packet.extend(data);
        if self.is_stream {
            packet.resize(packet.len().next_multiple_of(4), 0);
        }
        Some(packet)
    }

    pub fn receive(&mut self, data: &[u8], now: Instant) -> Heard {
        if let Some(start) = data.first_chunk::<4>()
            && (0x40..0x50).contains(&start[0])
        {
            let index = u16::from_be_bytes([start[0], start[1]]) - FIRST_CHANNEL;
            let end = 4 + usize::from(u16::from_be_bytes([start[2], start[3]]));
            return match self.peers.get(usize::from(index)) {
                Some(peer) if end <= data.len() => Heard::Packet(peer.address, 4..end),
                _ => Heard::Nothing,
            };
        }
        let Some(message) = Message::read(data) else {
            return Heard::Nothing;
        };
        if message.kind == DATA_INDICATION {
            let (Some(from), Some(inner)) = (message.address(PEER_ADDRESS), message.part(DATA))
            else {
                return Heard::Nothing;
            };
            let start = inner.as_ptr() as usize - data.as_ptr() as usize;
            return Heard::Packet(from, start..start + inner.len());
        }
        let mut questions = self.questions.iter();
        let Some(index) = questions.position(|question| question.id == message.id) else {
            return Heard::Nothing;
        };
        let method = match self.questions[index].wish {
            Wish::Allocate => ALLOCATE,
            Wish::Refresh => REFRESH,
            Wish::Bind(_) => BIND,
        };
        if message.kind == method | SUCCESS {
            // Only a relay without passwords answers without a proof.
            let key = self.access.as_ref().map(|access| access.key);
            if key.is_some_and(|key| !message.is_proven(&key)) {
                return Heard::Nothing;
            }
            let question = self.questions.swap_remove(index);
            self.succeed(question.wish, &message, now)
        } else if message.kind == method | ERROR {
            let question = self.questions.swap_remove(index);
            self.refuse(&question, &message, now)
        } else {
            Heard::Nothing
        }
    }

    fn succeed(&mut self, wish: Wish, message: &Message<'_>, now: Instant) -> Heard {
        if let Wish::Bind(index) = wish {
            let peer = &mut self.peers[index];
            peer.way = Way::Open;
            peer.is_used = false;
            peer.bind_again = now + BIND_AGAIN;
            for data in std::mem::take(&mut peer.waiting) {
                let packet = self.channel_packet(index, &data);
                self.out.extend(packet);
            }
            return Heard::Nothing;
        }
        let seconds = message
            .part(LIFETIME)
            .and_then(|value| value.try_into().ok());
        let seconds = u64::from(seconds.map_or(600, u32::from_be_bytes)).clamp(10, 3600);
        let early = (seconds / 2).min(60);
        self.refresh_at = Some(now + Duration::from_secs(seconds - early));
        if wish == Wish::Refresh {
            return Heard::Nothing;
        }
        match message.address(RELAYED_ADDRESS) {
            Some(address) => {
                self.address = Some(address);
                Heard::Ready(address)
            }
            None => Heard::Over("it gave no address".into()),
        }
    }

    fn refuse(&mut self, question: &Question, message: &Message<'_>, now: Instant) -> Heard {
        let error = message.error();
        let is_new = match error {
            // It asks for the password, or got a wrong one.
            401 => self.access.is_none(),
            // The proof is too old.
            438 => true,
            _ => false,
        };
        if is_new
            && question.refusals < MOST_REFUSALS
            && let Some(nonce) = message.text(NONCE)
            && let Some(realm) = message
                .text(REALM)
                .or_else(|| self.access.as_ref().map(|access| access.realm.clone()))
        {
            if realm.len().max(nonce.len()) > LONGEST_VALUE {
                return Heard::Over("its answer is too long".into());
            }
            let mut key = Md5::new();
            for part in [
                self.user.as_bytes(),
                b":",
                &realm,
                b":",
                self.password.as_bytes(),
            ] {
                key.update(part);
            }
            self.access = Some(Access {
                realm,
                nonce,
                key: key.finalize().into(),
            });
            self.ask(question.wish, question.refusals + 1, now);
            return Heard::Nothing;
        }
        if let Wish::Bind(index) = question.wish {
            let peer = &mut self.peers[index];
            log::debug!("A relay does not send to {}: {error}", peer.address);
            peer.way = Way::Refused;
            peer.waiting.clear();
            return Heard::Nothing;
        }
        Heard::Over(match error {
            401 => "the user name or the password is wrong".into(),
            _ => format!("it answered with error {error}"),
        })
    }

    /// When `check_time` has something to do.
    pub fn next_time(&self) -> Option<Instant> {
        let questions = self.questions.iter().map(|question| question.next);
        let open = self.peers.iter().filter(|peer| peer.way == Way::Open);
        questions
            .chain(open.map(|peer| peer.bind_again))
            .chain(self.refresh_at)
            .min()
    }

    pub fn check_time(&mut self, now: Instant) -> Heard {
        let mut index = 0;
        while let Some(question) = self.questions.get_mut(index) {
            if question.next > now {
                index += 1;
            } else if !self.is_stream && question.tries < MOST_TRIES {
                let wait = FIRST_WAIT * 2_u32.pow(question.tries);
                question.next = now + wait.min(LONGEST_WAIT);
                question.tries += 1;
                self.out.push(question.message.clone());
                index += 1;
            } else {
                let question = self.questions.swap_remove(index);
                let Wish::Bind(index) = question.wish else {
                    return Heard::Over("it does not answer".into());
                };
                // The next packet asks again.
                self.peers[index].way = Way::New;
                self.peers[index].waiting.clear();
            }
        }
        if self.refresh_at.is_some_and(|time| time <= now) {
            self.refresh_at = None;
            self.ask(Wish::Refresh, 0, now);
        }
        for index in 0..self.peers.len() {
            let peer = &mut self.peers[index];
            if peer.way != Way::Open || peer.bind_again > now {
                continue;
            }
            if peer.is_used {
                // Packets go on while the relay answers.
                peer.bind_again = now + BIND_AGAIN;
                self.ask(Wish::Bind(index), 0, now);
            } else {
                peer.way = Way::New;
            }
        }
        Heard::Nothing
    }
}

fn channel_of(index: usize) -> u16 {
    FIRST_CHANNEL + u16::try_from(index).expect("there are few")
}

#[cfg(test)]
mod tests {
    use super::*;

    const RELAYED: &str = "192.0.2.9:50000";

    /// Answers the last question of the client, as a relay that knows the password.
    fn answer(relay: &mut Relay, kind: u16, parts: &[(u16, &[u8])], now: Instant) -> Heard {
        let question = relay.out.pop().expect("something was asked");
        let id = Message::read(&question).unwrap().id;
        let key = relay.access.as_ref().map(|access| access.key);
        let is_proven = kind & ERROR != ERROR;
        let key = key.as_ref().map(|key| &key[..]).filter(|_| is_proven);
        let message = write(kind, id, parts, key);
        relay.receive(&message, now)
    }

    fn mask() -> [u8; 16] {
        let mut mask = [0; 16];
        mask[..4].copy_from_slice(&MAGIC);
        mask
    }

    const ASKS: [(u16, &[u8]); 3] = [
        (ERROR_CODE, &[0, 0, 4, 1]),
        (REALM, b"here"),
        (NONCE, b"now"),
    ];

    fn ready(is_stream: bool, now: Instant) -> Relay {
        let mut relay = Relay::new("me".into(), "secret".into(), is_stream);
        relay.start(now);
        assert_eq!(
            answer(&mut relay, ALLOCATE | ERROR, &ASKS, now),
            Heard::Nothing
        );
        let question = relay.out.last().unwrap().clone();
        let address = RELAYED.parse().unwrap();
        // The mask of IPv4 has nothing of the id.
        let value = write_address(address, &mask());
        let parts: [(u16, &[u8]); 2] = [(RELAYED_ADDRESS, &value), (LIFETIME, &[0, 0, 2, 88])];
        let heard = answer(&mut relay, ALLOCATE | SUCCESS, &parts, now);
        assert_eq!(heard, Heard::Ready(address));
        let key = relay.access.as_ref().unwrap().key;
        assert!(Message::read(&question).unwrap().is_proven(&key));
        relay
    }

    #[test]
    fn it_proves_messages_as_in_the_standard() {
        // RFC 5769, 2.4. The password there is written with special characters, so this is what they mean.
        let name = "\u{30de}\u{30c8}\u{30ea}\u{30c3}\u{30af}\u{30b9}";
        let key: [u8; 16] = Md5::digest(format!("{name}:example.org:TheMatrIX")).into();
        let id = [
            0x78, 0xad, 0x34, 0x33, 0xc6, 0xad, 0x72, 0xc0, 0x29, 0xda, 0x41, 0x2e,
        ];
        let nonce = b"f//499k954d6OL34oL9FSTvy64sA";
        let parts: [(u16, &[u8]); 3] = [
            (USERNAME, name.as_bytes()),
            (NONCE, nonce),
            (REALM, b"example.org"),
        ];
        let message = write(1, id, &parts, Some(&key));
        let proof = [
            0xf6, 0x70, 0x24, 0x65, 0x6d, 0xd6, 0x4a, 0x3e, 0x02, 0xb8, 0xe0, 0x71, 0x2e, 0x85,
            0xc9, 0xa2, 0x8c, 0xa8, 0x96, 0x66,
        ];
        assert_eq!(message[message.len() - 20..], proof);
        assert!(Message::read(&message).unwrap().is_proven(&key));
        assert!(!Message::read(&message).unwrap().is_proven(b"other"));
        for length in 0..message.len() {
            assert!(Message::read(&message[..length]).is_none());
        }
    }

    #[test]
    fn packets_wait_until_the_relay_lets_them_through() {
        let now = Instant::now();
        let mut relay = ready(true, now);
        let peer = "192.0.2.1:9".parse().unwrap();
        relay.send(peer, b"first", now);
        relay.send(peer, b"second", now);
        assert_eq!(relay.out.len(), 1);
        // The proof was too old.
        let old: [(u16, &[u8]); 2] = [(ERROR_CODE, &[0, 0, 4, 38]), (NONCE, b"later")];
        assert_eq!(answer(&mut relay, BIND | ERROR, &old, now), Heard::Nothing);
        assert_eq!(answer(&mut relay, BIND | SUCCESS, &[], now), Heard::Nothing);
        let packets = [
            b"\x40\0\0\x05first\0\0\0".to_vec(),
            b"\x40\0\0\x06second\0\0".to_vec(),
        ];
        assert_eq!(relay.out, packets);
        assert_eq!(relay.receive(&packets[0], now), Heard::Packet(peer, 4..9));
        relay.out.clear();
        // It goes on being let through.
        relay.send(peer, b"third", now);
        relay.out.clear();
        assert_eq!(relay.next_time(), Some(now + BIND_AGAIN));
        relay.check_time(now + BIND_AGAIN);
        assert_eq!(Message::read(&relay.out[0]).unwrap().kind, BIND);
    }

    #[test]
    fn it_hears_from_addresses_without_a_channel() {
        let now = Instant::now();
        let mut relay = ready(false, now);
        let peer: SocketAddr = "192.0.2.1:9".parse().unwrap();
        let address = write_address(peer, &mask());
        let parts: [(u16, &[u8]); 2] = [(PEER_ADDRESS, &address), (DATA, b"hello")];
        let message = write(DATA_INDICATION, [0; 12], &parts, None);
        let Heard::Packet(from, place) = relay.receive(&message, now) else {
            panic!("it is a packet");
        };
        assert_eq!((from, &message[place]), (peer, &b"hello"[..]));
    }

    #[test]
    fn it_believes_no_one_without_the_password() {
        let now = Instant::now();
        let mut relay = ready(false, now);
        relay.send("192.0.2.1:9".parse().unwrap(), b"first", now);
        let id = Message::read(&relay.out[0]).unwrap().id;
        relay.out.clear();
        for key in [None, Some(&b"other"[..])] {
            relay.receive(&write(BIND | SUCCESS, id, &[], key), now);
            assert!(relay.out.is_empty());
        }
    }

    #[test]
    fn it_gives_up() {
        let now = Instant::now();
        let mut relay = Relay::new("me".into(), "wrong".into(), false);
        relay.start(now);
        answer(&mut relay, ALLOCATE | ERROR, &ASKS, now);
        let heard = answer(&mut relay, ALLOCATE | ERROR, &ASKS, now);
        assert!(matches!(heard, Heard::Over(_)));

        let mut relay = Relay::new("me".into(), "secret".into(), false);
        relay.start(now);
        let mut time = now;
        while relay.check_time(time) == Heard::Nothing {
            time = relay.next_time().unwrap();
            assert!(time < now + Duration::from_secs(40));
        }
        assert_eq!(relay.out.len(), 7);
    }

    #[test]
    fn everything_in_a_message_has_a_limit() {
        let now = Instant::now();
        let ask = |user: usize, realm: usize, nonce: usize| {
            let mut relay = Relay::new("a".repeat(user), "secret".into(), false);
            if relay.start(now) != Heard::Nothing {
                return None;
            }
            let (realm, nonce) = (vec![b'a'; realm], vec![b'a'; nonce]);
            let parts: [(u16, &[u8]); 3] = [
                (ERROR_CODE, &[0, 0, 4, 1]),
                (REALM, &realm),
                (NONCE, &nonce),
            ];
            let heard = answer(&mut relay, ALLOCATE | ERROR, &parts, now);
            (heard == Heard::Nothing).then_some(relay.out.len())
        };
        assert_eq!(ask(LONGEST_NAME, LONGEST_VALUE, LONGEST_VALUE), Some(1));
        assert_eq!(ask(70_000, 1, 1), None);
        assert_eq!(ask(1, 20_000, 1), None);
        assert_eq!(ask(1, 1, 20_000), None);
    }

    #[test]
    fn it_keeps_its_address_and_gives_it_back() {
        let now = Instant::now();
        let mut relay = ready(false, now);
        let time = relay.next_time().unwrap();
        assert!(time > now + Duration::from_secs(300) && time < now + Duration::from_secs(600));
        relay.check_time(time);
        let heard = answer(
            &mut relay,
            REFRESH | SUCCESS,
            &[(LIFETIME, &[0, 0, 2, 88])],
            time,
        );
        assert_eq!(heard, Heard::Nothing);
        assert!(relay.next_time().unwrap() > time);
        relay.close();
        let last = Message::read(&relay.out[0]).unwrap();
        assert_eq!(
            (last.kind, last.part(LIFETIME)),
            (REFRESH, Some(&[0; 4][..]))
        );
    }

    #[test]
    fn it_finds_the_ends_of_messages_in_a_stream() {
        assert_eq!(next_length(&[0, 1, 0]), Ok(None));
        assert_eq!(next_length(&write(1, [0; 12], &[], None)), Ok(Some(20)));
        assert_eq!(next_length(b"\x40\0\0\x05first"), Ok(None));
        assert_eq!(next_length(b"\x40\0\0\x05first\0\0\0\x40"), Ok(Some(12)));
        assert_eq!(next_length(b"HTTP/1.1"), Ok(None));
        assert_eq!(next_length(b"\xffbad"), Err(()));
    }
}
