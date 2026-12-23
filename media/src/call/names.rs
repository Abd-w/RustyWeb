//! Names instead of the addresses in the own network, for pages that may not know those (draft-ietf-mmusic-mdns-ice).

use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher, RandomState};
use std::net::IpAddr;
use std::sync::{LazyLock, Mutex};

use crate::live::lock;

static OWN: LazyLock<Mutex<HashMap<String, IpAddr>>> = LazyLock::new(Mutex::default);

/// Not for secrets.
pub fn random() -> u64 {
    // Its keys come from the system.
    RandomState::new().build_hasher().finish()
}

/// For questions to servers.
pub fn random_id() -> [u8; 12] {
    let mut id = [0; 12];
    id[..8].copy_from_slice(&random().to_ne_bytes());
    id[8..].copy_from_slice(&random().to_ne_bytes()[..4]);
    id
}

/// A name that lasts until it is dropped.
pub struct Name(String);

impl Name {
    pub fn new(address: IpAddr) -> Self {
        let (high, low) = (random(), random());
        // A random UUID, version 4.
        let name = format!(
            "{:08x}-{:04x}-4{:03x}-{:04x}-{:012x}.local",
            high >> 32,
            high >> 16 & 0xffff,
            high & 0xfff,
            low >> 48 & 0x3fff | 0x8000,
            low & 0xffff_ffff_ffff
        );
        lock(&OWN).insert(name.clone(), address);
        Self(name)
    }

    pub fn text(&self) -> &str {
        &self.0
    }
}

impl Drop for Name {
    fn drop(&mut self) {
        lock(&OWN).remove(&self.0);
    }
}

/// Finds the address when the name is from another page of this browser.
pub fn find(name: &str) -> Option<IpAddr> {
    lock(&OWN).get(name).copied()
}
