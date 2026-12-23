//! Makes a certificate for one call.
//!
//! RustyWeb change: the original crate makes it with `rcgen`, which brings in cryptography in C. This writes the few
//! fields of RFC 5280 by hand, and signs with the same Rust crate as the rest.

use p256::ecdsa::signature::Signer;
use p256::ecdsa::{Signature, SigningKey};
use p256::elliptic_curve::Generate;
use p256::pkcs8::{EncodePrivateKey, EncodePublicKey};
use str0m_proto::crypto::dtls::DtlsCert;
use time::macros::format_description;
use time::{Duration, OffsetDateTime};

const INTEGER: u8 = 0x02;
const BIT_STRING: u8 = 0x03;
const UTF8_STRING: u8 = 0x0c;
const UTC_TIME: u8 = 0x17;
const SEQUENCE: u8 = 0x30;
const SET: u8 = 0x31;
const VERSION: u8 = 0xa0;

/// ecdsa-with-SHA256
const ALGORITHM: &[u8] = &[0x06, 0x08, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x04, 0x03, 0x02];
/// id-at-commonName
const COMMON_NAME: &[u8] = &[0x06, 0x03, 0x55, 0x04, 0x03];

/// One field with its length.
fn field(tag: u8, parts: &[&[u8]]) -> Vec<u8> {
    let length: usize = parts.iter().map(|part| part.len()).sum();
    let mut out = vec![tag];
    if length < 0x80 {
        out.push(length as u8);
    } else {
        let bytes = length.to_be_bytes();
        let skipped = bytes.iter().take_while(|&&byte| byte == 0).count();
        out.push(0x80 | (bytes.len() - skipped) as u8);
        out.extend(&bytes[skipped..]);
    }
    for part in parts {
        out.extend(*part);
    }
    out
}

pub fn generate() -> Option<DtlsCert> {
    let key = SigningKey::try_generate().ok()?;
    let public_key = key.verifying_key().to_public_key_der().ok()?;
    // Other certificates must not have the same number, or Firefox refuses them. A part of the new public key is as
    // random as any number. The first byte keeps it positive.
    let number = &public_key.as_bytes()[public_key.as_bytes().len() - 15..];
    let name = field(
        SEQUENCE,
        &[&field(
            SET,
            &[&field(SEQUENCE, &[COMMON_NAME, &field(UTF8_STRING, &[b"WebRTC"])])],
        )],
    );
    let date = |time: OffsetDateTime| {
        let format = format_description!(
            "[year repr:last_two][month][day][hour][minute][second]Z"
        );
        time.format(format)
            .ok()
            .map(|text| field(UTC_TIME, &[text.as_bytes()]))
    };
    // The clock of the other side can be behind.
    let now = OffsetDateTime::now_utc();
    let dates = field(
        SEQUENCE,
        &[
            &date(now - Duration::days(1))?,
            &date(now + Duration::days(30))?,
        ],
    );
    let algorithm = field(SEQUENCE, &[ALGORITHM]);
    let content = field(
        SEQUENCE,
        &[
            &field(VERSION, &[&field(INTEGER, &[&[2]])]),
            &field(INTEGER, &[&[1], number]),
            &algorithm,
            &name,
            &dates,
            &name,
            public_key.as_bytes(),
        ],
    );
    let signature: Signature = key.sign(&content);
    let certificate = field(
        SEQUENCE,
        &[
            &content,
            &algorithm,
            &field(BIT_STRING, &[&[0], signature.to_der().as_bytes()]),
        ],
    );
    Some(DtlsCert {
        certificate,
        private_key: key.to_pkcs8_der().ok()?.as_bytes().to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use p256::ecdsa::VerifyingKey;
    use p256::ecdsa::signature::Verifier;
    use p256::pkcs8::DecodePublicKey;

    use super::*;

    /// The tag and the content of the first field, and what is after it.
    fn read(data: &[u8]) -> (u8, &[u8], &[u8]) {
        let (length, start) = match data[1] {
            short @ 0..=0x7f => (usize::from(short), 2),
            0x81 => (usize::from(data[2]), 3),
            0x82 => (usize::from(data[2]) << 8 | usize::from(data[3]), 4),
            _ => panic!("a longer field than expected"),
        };
        (data[0], &data[start..start + length], &data[start + length..])
    }

    #[test]
    fn the_certificate_is_signed_with_its_own_key() {
        let first = generate().unwrap();
        let (tag, inside, rest) = read(&first.certificate);
        assert_eq!((tag, rest.len()), (SEQUENCE, 0));
        let (_, mut fields, rest) = read(inside);
        let content = &inside[..inside.len() - rest.len()];
        let (_, _, rest) = read(rest);
        let (tag, signature, _) = read(rest);
        assert_eq!((tag, signature[0]), (BIT_STRING, 0));
        for _ in 0..6 {
            fields = read(fields).2;
        }
        let key = VerifyingKey::from_public_key_der(fields).unwrap();
        let signature = Signature::from_der(&signature[1..]).unwrap();
        key.verify(content, &signature).unwrap();
        assert_ne!(first.certificate, generate().unwrap().certificate);
    }
}
