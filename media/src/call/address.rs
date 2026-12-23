//! Finds out under which addresses this computer can be reached (RFC 8445, RFC 8489).

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, ToSocketAddrs, UdpSocket};

pub const MAGIC: [u8; 4] = [0x21, 0x12, 0xa4, 0x42];
const MAPPED_ADDRESS: u16 = 0x0001;
const XOR_MAPPED_ADDRESS: u16 = 0x0020;
/// More would only make calls slow to start.
const MOST_ADDRESSES: usize = 8;

/// The addresses to try calls with. Without `all`, only those that lead to the internet, which other sites see anyway
/// or which the page gets under another name.
pub fn local_addresses(all: bool) -> Vec<IpAddr> {
    let mut addresses = if all { interfaces() } else { Vec::new() };
    for address in default_addresses() {
        if !addresses.contains(&address) {
            addresses.push(address);
        }
    }
    addresses.retain(is_useful);
    addresses.truncate(MOST_ADDRESSES);
    if addresses.is_empty() {
        // Without any network, a page can still call itself.
        addresses.push(Ipv4Addr::LOCALHOST.into());
    }
    addresses
}

fn is_useful(address: &IpAddr) -> bool {
    match address {
        IpAddr::V4(address) => {
            !address.is_loopback() && !address.is_link_local() && !address.is_unspecified()
        }
        IpAddr::V6(address) => {
            !address.is_loopback() && !address.is_unicast_link_local() && !address.is_unspecified()
        }
    }
}

/// The addresses that the system would use to reach the internet. Nothing is sent.
fn default_addresses() -> Vec<IpAddr> {
    let targets: [(IpAddr, IpAddr); 2] = [
        // Both are from the ranges for documentation, so that nobody is at the other end.
        (
            Ipv4Addr::UNSPECIFIED.into(),
            Ipv4Addr::new(192, 0, 2, 1).into(),
        ),
        (
            Ipv6Addr::UNSPECIFIED.into(),
            Ipv6Addr::new(0x2001, 0xdb8, 0, 0, 0, 0, 0, 1).into(),
        ),
    ];
    targets
        .into_iter()
        .filter_map(|(own, target)| {
            let socket = UdpSocket::bind((own, 0)).ok()?;
            socket.connect((target, 9)).ok()?;
            Some(socket.local_addr().ok()?.ip())
        })
        .collect()
}

#[cfg(target_os = "linux")]
fn interfaces() -> Vec<IpAddr> {
    let mut addresses = Vec::new();
    let mut first: *mut libc::ifaddrs = std::ptr::null_mut();
    // SAFETY: the list is only read before it is given back, and each address is read as the kind that it says it is.
    unsafe {
        if libc::getifaddrs(&mut first) != 0 {
            return addresses;
        }
        let mut next = first;
        while let Some(interface) = next.as_ref() {
            next = interface.ifa_next;
            let Some(address) = interface.ifa_addr.as_ref() else {
                continue;
            };
            if interface.ifa_flags & libc::IFF_UP as u32 == 0 {
                continue;
            }
            match i32::from(address.sa_family) {
                libc::AF_INET => {
                    let address = &*interface.ifa_addr.cast::<libc::sockaddr_in>();
                    let number = u32::from_be(address.sin_addr.s_addr);
                    addresses.push(Ipv4Addr::from(number).into());
                }
                libc::AF_INET6 => {
                    let address = &*interface.ifa_addr.cast::<libc::sockaddr_in6>();
                    addresses.push(Ipv6Addr::from(address.sin6_addr.s6_addr).into());
                }
                _ => {}
            }
        }
        libc::freeifaddrs(first);
    }
    addresses
}

#[cfg(not(target_os = "linux"))]
fn interfaces() -> Vec<IpAddr> {
    Vec::new()
}

/// How to talk with a server.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Way {
    Packets,
    Stream,
    /// A stream with TLS.
    Secret,
}

/// Where a server for calls is (RFC 7064, RFC 7065).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Place {
    /// Without the brackets of IPv6.
    pub host: String,
    pub port: u16,
    pub way: Way,
    pub is_relay: bool,
}

impl Place {
    /// Reads an address such as `stun:stun.example.org` or `turns:[2001:db8::1]:443?transport=tcp`.
    pub fn read(url: &str) -> Option<Self> {
        let (scheme, rest) = url.split_once(':')?;
        let (place, options) = rest.split_once('?').unwrap_or((rest, ""));
        let transport = options
            .split('&')
            .find_map(|option| option.strip_prefix("transport="))
            .map(str::to_ascii_lowercase);
        let scheme = scheme.to_ascii_lowercase();
        let (is_relay, way) = match (scheme.as_str(), transport.as_deref()) {
            ("stun", None | Some("udp")) => (false, Way::Packets),
            ("turn", None | Some("udp")) => (true, Way::Packets),
            ("turn", Some("tcp")) => (true, Way::Stream),
            ("turns", None | Some("tcp")) => (true, Way::Secret),
            _ => return None,
        };
        let usual_port = if way == Way::Secret { 5349 } else { 3478 };
        let (host, port) = match place.strip_prefix('[') {
            Some(place) => {
                let (host, port) = place.split_once(']')?;
                (host, port.strip_prefix(':'))
            }
            None => match place.rsplit_once(':') {
                Some((host, port)) => (host, Some(port)),
                None => (place, None),
            },
        };
        let port = match port {
            Some(port) => port.parse().ok()?,
            None => usual_port,
        };
        let place = Self {
            host: host.into(),
            port,
            way,
            is_relay,
        };
        (!host.is_empty()).then_some(place)
    }

    /// Looks the server up. It can take long.
    pub fn find(&self) -> Vec<SocketAddr> {
        match (self.host.as_str(), self.port).to_socket_addrs() {
            Ok(found) => found.collect(),
            Err(error) => {
                log::warn!("The server {} for calls was not found: {error}", self.host);
                Vec::new()
            }
        }
    }

    /// Websites must not talk to other servers, such as those for mail, by calling them relays.
    pub fn is_allowed(&self) -> bool {
        matches!(self.port, 53 | 80 | 443) || is_free(self.port)
    }
}

/// From the list of the Fetch Standard. Those below 1024 are never free.
const KNOWN_PORTS: [u16; 19] = [
    1719, 1720, 1723, 2049, 3659, 4045, 4190, 5060, 5061, 6000, 6566, 6665, 6666, 6667, 6668, 6669,
    6679, 6697, 10080,
];

/// Whether no well-known service uses this port, so that anybody can be there.
fn is_free(port: u16) -> bool {
    port >= 1024 && !KNOWN_PORTS.contains(&port)
}

/// Whether the other side of a call can be there. If not, a website may want to reach something else, such as a device
/// in the network of the user. Servers on the internet can have the ports of websites, as in other browsers.
pub fn can_be_called(address: SocketAddr) -> bool {
    let is_web = matches!(address.port(), 80 | 443);
    is_free(address.port()) || is_web && !is_private(address.ip())
}

fn is_private(address: IpAddr) -> bool {
    match address.to_canonical() {
        IpAddr::V4(ip) => {
            let [first, second, ..] = ip.octets();
            // What internet providers use between them and the user.
            let is_shared = first == 100 && (64..128).contains(&second);
            ip.is_private() || ip.is_loopback() || ip.is_link_local() || first == 0 || is_shared
        }
        IpAddr::V6(ip) => {
            ip.is_loopback()
                || ip.is_unspecified()
                || ip.is_unique_local()
                || ip.is_unicast_link_local()
        }
    }
}

/// Asks a server from which address this came.
pub fn question(id: [u8; 12]) -> Vec<u8> {
    let mut message = vec![0, 1, 0, 0];
    message.extend(MAGIC);
    message.extend(id);
    message
}

/// The id of a question that this message answers.
pub fn answered(message: &[u8]) -> Option<[u8; 12]> {
    let header = message.first_chunk::<20>()?;
    let is_answer = header[..2] == [1, 1] && header[4..8] == MAGIC;
    is_answer.then(|| header[8..].try_into().expect("12 bytes are left"))
}

/// The address in an answer.
pub fn read_answer(message: &[u8]) -> Option<SocketAddr> {
    let (header, mut rest) = message.split_first_chunk::<20>()?;
    let mut plain = None;
    while let Some((start, after)) = rest.split_first_chunk::<4>() {
        let kind = u16::from_be_bytes([start[0], start[1]]);
        let length = usize::from(u16::from_be_bytes([start[2], start[3]]));
        let value = after.get(..length)?;
        match kind {
            XOR_MAPPED_ADDRESS => return read_address(value, &header[4..]),
            MAPPED_ADDRESS => plain = read_address(value, &[0; 16]),
            _ => {}
        }
        rest = after.get(length.next_multiple_of(4)..).unwrap_or_default();
    }
    plain
}

pub fn read_address(value: &[u8], mask: &[u8]) -> Option<SocketAddr> {
    let (&[_, family, high, low], address) = value.split_first_chunk::<4>()?;
    let port = u16::from_be_bytes([high ^ mask[0], low ^ mask[1]]);
    let bytes: Vec<u8> = address
        .iter()
        .zip(mask)
        .map(|(byte, mask)| byte ^ mask)
        .collect();
    let ip: IpAddr = match family {
        1 => <[u8; 4]>::try_from(bytes).ok()?.into(),
        2 => <[u8; 16]>::try_from(bytes).ok()?.into(),
        _ => return None,
    };
    Some(SocketAddr::new(ip, port))
}

/// The same as `read_address` the other way round.
pub fn write_address(address: SocketAddr, mask: &[u8; 16]) -> Vec<u8> {
    let (family, ip) = match address.ip() {
        IpAddr::V4(ip) => (1, ip.octets().to_vec()),
        IpAddr::V6(ip) => (2, ip.octets().to_vec()),
    };
    let [high, low] = address.port().to_be_bytes();
    let mut value = vec![0, family, high ^ mask[0], low ^ mask[1]];
    value.extend(ip.iter().zip(mask).map(|(byte, mask)| byte ^ mask));
    value
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_reads_the_answer_of_a_server() {
        // The first example of RFC 5769, 2.2, without the parts that prove who wrote it.
        let id = [
            0xb7, 0xe7, 0xa7, 0x01, 0xbc, 0x34, 0xd6, 0x86, 0xfa, 0x87, 0xdf, 0xae,
        ];
        let mut answer = vec![1, 1, 0, 28, 0x21, 0x12, 0xa4, 0x42];
        answer.extend(id);
        answer.extend([0x80, 0x22, 0, 11]);
        answer.extend(b"test vector ");
        answer.extend([0, 0x20, 0, 8, 0, 1, 0xa1, 0x47, 0xe1, 0x12, 0xa6, 0x43]);
        assert_eq!(answered(&answer), Some(id));
        assert_eq!(read_answer(&answer), "192.0.2.1:32853".parse().ok());
        assert_eq!(answered(&question(id)), None);
        for length in 0..answer.len() {
            read_answer(&answer[..length]);
        }
    }

    #[test]
    fn it_reads_where_servers_are() {
        let read = |url: &str| {
            let place = Place::read(url)?;
            Some((place.host, place.port, place.way, place.is_relay))
        };
        let place = |host: &str, port, way, is_relay| Some((host.to_owned(), port, way, is_relay));
        assert_eq!(
            read("stun:a.org"),
            place("a.org", 3478, Way::Packets, false)
        );
        assert_eq!(
            read("turn:a.org:80"),
            place("a.org", 80, Way::Packets, true)
        );
        assert_eq!(
            read("turn:a.org?transport=tcp"),
            place("a.org", 3478, Way::Stream, true)
        );
        assert_eq!(read("turns:a.org"), place("a.org", 5349, Way::Secret, true));
        assert_eq!(
            read("turns:[2001:db8::1]:443?transport=tcp"),
            place("2001:db8::1", 443, Way::Secret, true)
        );
        for bad in [
            "stuns:a.org",
            "turns:a.org?transport=udp",
            "turn:",
            "turn:a.org:x",
            "turn:[::1",
            "http://a.org",
        ] {
            assert_eq!(read(bad), None, "{bad}");
        }
        let is_allowed = |url| Place::read(url).unwrap().is_allowed();
        assert!(is_allowed("turns:a.org:443"));
        assert!(!is_allowed("turn:a.org:25?transport=tcp"));
        assert!(!is_allowed("turn:a.org:5060"));
    }

    #[test]
    fn calls_do_not_reach_other_services() {
        let can = |address: &str| can_be_called(address.parse().unwrap());
        for good in ["192.168.1.5:50000", "203.0.113.5:443", "[2001:db8::1]:80"] {
            assert!(can(good), "{good}");
        }
        for bad in [
            "192.168.1.5:123",
            "203.0.113.5:53",
            "203.0.113.5:5060",
            "192.168.1.1:80",
            "10.0.0.1:443",
            "100.64.0.1:443",
            "127.0.0.1:80",
            "0.0.0.0:80",
            "[::1]:443",
            "[fd00::1]:443",
            "[fe80::1]:80",
            "[::ffff:192.168.1.1]:80",
            "203.0.113.5:0",
        ] {
            assert!(!can(bad), "{bad}");
        }
    }

    #[test]
    fn it_writes_addresses_that_it_reads() {
        let mask = [7; 16];
        for address in ["192.0.2.1:32853", "[2001:db8::1]:9"] {
            let address = address.parse().unwrap();
            assert_eq!(
                read_address(&write_address(address, &mask), &mask),
                Some(address)
            );
        }
    }

    #[test]
    fn there_is_always_an_address() {
        for all in [false, true] {
            let addresses = local_addresses(all);
            assert!(!addresses.is_empty());
            for address in addresses {
                UdpSocket::bind((address, 0)).unwrap();
            }
        }
    }
}
