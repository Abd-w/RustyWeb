//! Bytecode images of the shared VM (`lumen_vm::bytecode`): the format-6 section container
//! with its own codec version, carrying a manifest, the serialized prototype tree and an
//! optional language payload (for example a script's class graph). The prototype and constant
//! encodings belong to `lumen_vm::bytecode::image` and the language; this module only frames
//! them.

use super::wire::{Reader, Writer};
use super::{Container, Header, Language, Section};

/// The format-6 codec version of shared-VM images (JS chunk blobs use their own).
pub const CODEC: u32 = 0x4C56_4D01;
pub const SEC_MANIFEST: u32 = 20;
pub const SEC_PROTOS: u32 = 21;
pub const SEC_LANG: u32 = 22;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Image<'a> {
    pub language: Language,
    /// The bytecode fingerprint: op set, value layout and the language's constant codec.
    pub fingerprint: u64,
    pub lumen_version: [u8; 16],
    /// The name the entry chunk loads under (a script path, a chunk name).
    pub entry: &'a str,
    pub protos: &'a [u8],
    pub lang: &'a [u8],
}

pub fn language_tag(l: Language) -> u32 {
    l as u32
}

pub fn language_from_tag(tag: u32) -> Option<Language> {
    Some(match tag {
        1 => Language::JavaScript,
        2 => Language::Python,
        3 => Language::Luau,
        4 => Language::GDScript,
        _ => return None,
    })
}

pub fn encode(img: &Image<'_>) -> Result<Vec<u8>, &'static str> {
    let mut m = Writer::new();
    m.u32_le(language_tag(img.language));
    m.str(img.entry);
    let manifest = m.finish();
    let mut sections = vec![
        Section { kind: SEC_MANIFEST, flags: 0, data: &manifest },
        Section { kind: SEC_PROTOS, flags: 0, data: img.protos },
    ];
    if !img.lang.is_empty() {
        sections.push(Section { kind: SEC_LANG, flags: 0, data: img.lang });
    }
    super::encode(
        Header {
            codec_version: CODEC,
            layout_fp: img.fingerprint,
            lumen_version: img.lumen_version,
        },
        &sections,
    )
}

/// Whether `bytes` is a shared-VM image (as opposed to a JS chunk blob).
pub fn is_image(bytes: &[u8]) -> bool {
    Container::parse(bytes).is_ok_and(|c| c.header.codec_version == CODEC)
}

/// The language of an AOT image: a bytecode image's manifest, a native image's header, else
/// `None` (a JavaScript bytecode blob or no image).
pub fn image_language(bytes: &[u8]) -> Option<Language> {
    match parse(bytes) {
        Ok(img) => Some(img.language),
        Err(_) => super::NativeContainer::parse(bytes).ok().map(|c| c.language),
    }
}

/// Whether `bytes` is an image the shared VM runs: a bytecode image, or a native image of a
/// language other than JavaScript.
pub fn is_vm_image(bytes: &[u8]) -> bool {
    image_language(bytes).is_some_and(|l| l != Language::JavaScript)
}

pub fn parse(bytes: &[u8]) -> Result<Image<'_>, &'static str> {
    let c = Container::parse(bytes)?;
    if c.header.codec_version != CODEC {
        return Err("not a shared-VM bytecode image");
    }
    let one = |kind: u32| -> Result<Option<&[u8]>, &'static str> {
        let mut it = c.sections.iter().filter(|s| s.kind == kind);
        let first = it.next();
        if it.next().is_some() {
            return Err("duplicate image section");
        }
        match first {
            Some(s) if s.flags != 0 => Err("unsupported image section flags"),
            Some(s) => Ok(Some(s.data)),
            None => Ok(None),
        }
    };
    let manifest = one(SEC_MANIFEST)?.ok_or("image without a manifest")?;
    let protos = one(SEC_PROTOS)?.ok_or("image without prototypes")?;
    let lang = one(SEC_LANG)?.unwrap_or(&[]);
    let mut r = Reader::new(manifest);
    let language = language_from_tag(r.u32_le()?).ok_or("unknown image language")?;
    let entry = r.str()?;
    if !r.is_empty() {
        return Err("trailing manifest bytes");
    }
    Ok(Image {
        language,
        fingerprint: c.header.layout_fp,
        lumen_version: c.header.lumen_version,
        entry,
        protos,
        lang,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let img = Image {
            language: Language::Luau,
            fingerprint: 7,
            lumen_version: super::super::version_bytes("1.0"),
            entry: "@main.luau",
            protos: b"protos",
            lang: b"",
        };
        let b = encode(&img).unwrap();
        assert!(is_image(&b));
        assert_eq!(parse(&b).unwrap(), img);
        for n in 0..b.len() {
            assert!(parse(&b[..n]).is_err());
        }
    }
}
