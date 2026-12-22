//! What the two AV1 decoders have in common.

/// The sequence header in an `av1C` record. Files may have it nowhere else.
pub(super) fn sequence_header(record: &[u8]) -> &[u8] {
    match record {
        [0x81, _, _, _, units @ ..] => units,
        _ => &[],
    }
}

/// Whether the packet has a sequence header, which comes with every picture that decoding can start at.
pub(super) fn starts(mut packet: &[u8]) -> bool {
    const SEQUENCE_HEADER: u8 = 1;
    while let Some((&header, rest)) = packet.split_first() {
        if header >> 3 & 15 == SEQUENCE_HEADER {
            return true;
        }
        let has_extension = header & 4 != 0;
        let has_size = header & 2 != 0;
        let next = rest
            .get(usize::from(has_extension)..)
            .filter(|_| has_size)
            .and_then(read_size)
            .and_then(|(size, rest)| rest.get(size..));
        match next {
            Some(next) => packet = next,
            None => return false,
        }
    }
    false
}

fn read_size(bytes: &[u8]) -> Option<(usize, &[u8])> {
    let mut size = 0;
    for (index, &byte) in bytes.iter().take(8).enumerate() {
        size |= u64::from(byte & 127) << (7 * index);
        if byte & 128 == 0 {
            return Some((usize::try_from(size).ok()?, &bytes[index + 1..]));
        }
    }
    None
}

/// How many threads to decode with. More than this hardly help at the sizes that are watched.
pub(super) fn threads() -> usize {
    std::thread::available_parallelism()
        .map_or(1, |count| count.get())
        .min(8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_sequence_header() {
        assert!(starts(&[0x12, 0, 0x0a, 1, 0]));
        assert!(!starts(&[0x12, 0, 0x32, 1, 0]));
        assert!(!starts(&[0x12, 0x80]));
        assert_eq!(sequence_header(&[0x81, 0, 0, 0, 7]), [7]);
        assert!(sequence_header(&[]).is_empty());
    }
}
