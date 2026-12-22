//! SHA-256 identities of native blobs and of the source set an app was built from.

use crate::hash::{Algo, Hasher};

pub fn hash(blob: &[u8]) -> [u8; 32] {
    let mut digest = Hasher::new(Algo::Sha256);
    digest.update(blob);
    finish_sha256(digest)
}

fn finish_sha256(digest: Hasher) -> [u8; 32] {
    let mut out = [0; 32];
    out.copy_from_slice(&digest.finish());
    out
}

/// Hash the complete source set used to build an installable app.
/// Names are paths relative to the source root, with `/` separators.
pub fn hash_sources(sources: &[(&str, &[u8])]) -> Result<[u8; 32], &'static str> {
    if sources
        .iter()
        .any(|(name, _)| !super::normalized_source_path(name))
    {
        return Err("source names must be relative, normalized slash paths");
    }
    let mut sorted = sources.to_vec();
    sorted.sort_unstable_by(|a, b| a.0.cmp(b.0));
    if sorted.windows(2).any(|pair| pair[0].0 == pair[1].0) {
        return Err("duplicate source name");
    }
    let mut digest = Hasher::new(Algo::Sha256);
    digest.update(b"LUMEN-AOT-SOURCE-SET-1");
    digest.update(&(sorted.len() as u64).to_le_bytes());
    for (name, bytes) in sorted {
        digest.update(&(name.len() as u64).to_le_bytes());
        digest.update(name.as_bytes());
        digest.update(&(bytes.len() as u64).to_le_bytes());
        digest.update(bytes);
    }
    Ok(finish_sha256(digest))
}
