//! Finds out under which addresses this computer can be reached (RFC 8445, RFC 8489).

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, ToSocketAddrs, UdpSocket};

const MAGIC: [u8; 4] = [0x21, 0x12, 0xa4, 0x42];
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

/// Looks up a server such as `stun:stun.example.org:3478`. It can take long.
pub fn find_server(url: &str) -> Vec<SocketAddr> {
    let Some(place) = url.strip_prefix("stun:") else {
        return Vec::new();
    };
    let place = place.split('?').next().unwrap_or_default();
    let has_port = place
        .rsplit_once(':')
        .is_some_and(|(host, port)| port.parse::<u16>().is_ok() && !host.ends_with(':'));
    let found = if has_port {
        place.to_socket_addrs()
    } else {
        (place, 3478).to_socket_addrs()
    };
    match found {
        Ok(found) => found.collect(),
        Err(error) => {
            log::warn!("The server {place} for calls was not found: {error}");
            Vec::new()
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

fn read_address(value: &[u8], mask: &[u8]) -> Option<SocketAddr> {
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
