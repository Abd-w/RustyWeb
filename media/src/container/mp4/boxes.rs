//! The boxes of MP4 that describe tracks and fragments.

use std::sync::Arc;

use super::table::{PCM_FRAMES, Sample, SampleTable, Tables};
use crate::container::bytes::Bytes;
use crate::container::{MAX_PACKET, ParseError, Parsed, codec, scale, to_micros};
use crate::{Codec, Look, Micros, PcmFormat, Track, Transfer, Turn};

/// The most samples that one fragment may describe. The boxes can claim any number of samples without a byte for each,
/// so something must bound the memory. This is more than an hour of video and sound.
const MAX_FRAGMENT_SAMPLES: usize = 1 << 20;

/// The most samples in a run that gives nothing for each of them.
const MAX_EQUAL_SAMPLES: u32 = 1 << 16;

/// The most tracks in one file. Some steps look at all of them for each packet.
const MAX_TRACKS: usize = 256;

/// The most samples in one track. This is days of sound, and still counted through in well under a second.
const MAX_SAMPLES: u32 = 20_000_000;

pub struct BoxHeader {
    pub kind: [u8; 4],
    /// The length of this header.
    pub header: u64,
    /// The length with the header, or `None` when the box goes on to the end of the file.
    pub size: Option<u64>,
}

impl BoxHeader {
    /// Parses the header at the front of `bytes`. `None` means that more bytes are needed, at most 16.
    pub fn parse(bytes: &[u8]) -> Parsed<Option<Self>> {
        let mut rest = Bytes(bytes);
        let (Ok(size), Ok(kind)) = (rest.u32(), rest.array()) else {
            return Ok(None);
        };
        let (header, size) = match size {
            0 => (8, None),
            1 => match rest.u64() {
                Ok(size) => (16, Some(size)),
                Err(_) => return Ok(None),
            },
            size => (8, Some(size.into())),
        };
        if size.is_some_and(|size| size < header) {
            return Err(ParseError::invalid("an MP4 box is smaller than its header"));
        }
        Ok(Some(Self { kind, header, size }))
    }
}

/// Goes over the boxes in `bytes`. A box that is larger than its parent is cut off, as other players do it.
fn children(mut bytes: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    std::iter::from_fn(move || {
        let header = BoxHeader::parse(bytes).ok()??;
        let size = header
            .size
            .and_then(|size| usize::try_from(size).ok())
            .unwrap_or(usize::MAX)
            .min(bytes.len());
        let (this, rest) = bytes.split_at(size);
        bytes = rest;
        Some((header.kind, this.get(header.header as usize..)?))
    })
}

fn child<'a>(bytes: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    children(bytes).find_map(|(found, body)| (found == *kind).then_some(body))
}

/// Takes the version and flags that start many boxes.
fn full_box(bytes: &mut Bytes) -> Parsed<(u8, u32)> {
    let value = bytes.u32()?;
    Ok(((value >> 24) as u8, value & 0xff_ffff))
}

/// What a `moov` box says.
pub struct Movie {
    pub tracks: Vec<MovieTrack>,
    pub fragmented: bool,
    /// The length of the whole movie where that is stated, for example in `mehd`.
    pub duration: Option<Micros>,
}

pub struct MovieTrack {
    pub track: Arc<Track>,
    /// One setup for each sample description. The bitstream may change between them within a track. `None` stands for a
    /// description that cannot be played.
    pub descriptions: Vec<Option<Arc<Track>>>,
    pub timescale: u32,
    pub edit: Edit,
    pub table: SampleTable,
    defaults: Defaults,
}

impl MovieTrack {
    /// Puts a time of the track on the timeline of the movie.
    pub fn micros(&self, time: i64) -> Micros {
        self.edit.offset + to_micros(time.saturating_sub(self.edit.media_start), self.timescale)
    }
}

/// The part of a track that is shown. Only the first real entry of an edit list counts: further ones are cuts inside
/// the track, and almost no file on the web has them.
#[derive(Clone, Copy, Debug, Default)]
pub struct Edit {
    /// How long after the start of the movie the track starts.
    pub offset: Micros,
    pub media_start: i64,
    pub media_end: Option<i64>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Defaults {
    description: u32,
    duration: u32,
    size: u32,
    flags: u32,
}

pub fn parse_moov(moov: &[u8]) -> Parsed<Movie> {
    let mut timescale = 0;
    let mut duration = 0;
    if let Some(mvhd) = child(moov, b"mvhd") {
        (timescale, duration) = parse_mvhd(mvhd)?;
    }
    let mvex = child(moov, b"mvex");
    if child(moov, b"cmov").is_some() {
        return Err(ParseError::unsupported("MP4 with a compressed index"));
    }
    let mut tracks: Vec<MovieTrack> = Vec::new();
    let mut problem: Option<ParseError> = None;
    for (kind, body) in children(moov) {
        if kind != *b"trak" || tracks.len() >= MAX_TRACKS {
            continue;
        }
        match parse_trak(body, timescale, mvex.is_some()) {
            Ok(Some(track)) if tracks.iter().all(|other| other.track.id != track.track.id) => {
                tracks.push(track);
            }
            Ok(_) => (),
            Err(error) => {
                log::warn!("Skipping an MP4 track: {error}");
                // The first problem is usually that of the video, and the most helpful one.
                problem.get_or_insert(error);
            }
        }
    }
    if tracks.is_empty() {
        return Err(
            problem.unwrap_or_else(|| ParseError::unsupported("MP4 without video or sound"))
        );
    }
    let mut movie = Movie {
        tracks,
        fragmented: mvex.is_some(),
        duration: None,
    };
    if let Some(mvex) = mvex {
        for (kind, body) in children(mvex) {
            if kind == *b"trex" {
                let (id, defaults) = parse_trex(body)?;
                for track in &mut movie.tracks {
                    if track.track.id == id {
                        track.defaults = defaults;
                    }
                }
            }
        }
        let whole = child(mvex, b"mehd").and_then(|mehd| parse_mehd(mehd).ok());
        // A movie whose first part is in the usual tables gives the length of only that part here.
        let empty = movie.tracks.iter().all(|track| track.table.is_empty());
        movie.duration = whole
            .filter(|&whole| whole > 0)
            .or((empty && duration > 0).then_some(duration))
            .map(|duration| to_micros(duration, timescale));
    } else {
        movie.duration = movie
            .tracks
            .iter()
            .filter_map(|track| {
                let edit = &track.edit;
                let end = track.table.end_time();
                let end = edit.media_end.map_or(end, |cut| end.min(cut));
                (end > edit.media_start).then(|| track.micros(end))
            })
            .max()
            .or((duration > 0).then(|| to_micros(duration, timescale)));
    }
    Ok(movie)
}

/// Returns timescale and duration. The duration is 0 when it is unknown.
fn parse_mvhd(mvhd: &[u8]) -> Parsed<(u32, i64)> {
    let mut bytes = Bytes(mvhd);
    let wide = full_box(&mut bytes)?.0 == 1;
    bytes.take(if wide { 16 } else { 8 })?;
    let timescale = bytes.u32()?;
    Ok((timescale, parse_duration(&mut bytes, wide)?))
}

fn parse_duration(bytes: &mut Bytes, wide: bool) -> Parsed<i64> {
    let duration = bytes.u32_or_u64(wide)?;
    let unknown = if wide { u64::MAX } else { u32::MAX.into() };
    Ok(if duration == unknown {
        0
    } else {
        i64::try_from(duration).unwrap_or(0)
    })
}

fn parse_mehd(mehd: &[u8]) -> Parsed<i64> {
    let mut bytes = Bytes(mehd);
    let wide = full_box(&mut bytes)?.0 == 1;
    parse_duration(&mut bytes, wide)
}

fn parse_trex(trex: &[u8]) -> Parsed<(u32, Defaults)> {
    let mut bytes = Bytes(trex);
    full_box(&mut bytes)?;
    let id = bytes.u32()?;
    let defaults = Defaults {
        description: bytes.u32()?,
        duration: bytes.u32()?,
        size: bytes.u32()?,
        flags: bytes.u32()?,
    };
    Ok((id, defaults))
}

/// `None` for a track that is neither video nor sound.
fn parse_trak(trak: &[u8], movie_timescale: u32, fragmented: bool) -> Parsed<Option<MovieTrack>> {
    let missing = || ParseError::invalid("an MP4 track is incomplete");
    let mut tkhd = Bytes(child(trak, b"tkhd").ok_or_else(missing)?);
    let wide = full_box(&mut tkhd)?.0 == 1;
    tkhd.take(if wide { 16 } else { 8 })?;
    let id = tkhd.u32()?;
    tkhd.take(if wide { 12 } else { 8 } + 16)?;
    let turn = parse_turn(tkhd.take(36)?)?;
    // These are 16.16 fixed-point numbers.
    let size = (tkhd.u32()?, tkhd.u32()?);

    let mdia = child(trak, b"mdia").ok_or_else(missing)?;
    let handler = child(mdia, b"hdlr").and_then(|hdlr| hdlr.get(8..12));
    let video = match handler {
        Some(b"vide") => true,
        Some(b"soun") => false,
        _ => return Ok(None),
    };
    let mut mdhd = Bytes(child(mdia, b"mdhd").ok_or_else(missing)?);
    let wide = full_box(&mut mdhd)?.0 == 1;
    mdhd.take(if wide { 16 } else { 8 })?;
    let timescale = mdhd.u32()?.max(1);

    let stbl = child(mdia, b"minf")
        .and_then(|minf| child(minf, b"stbl"))
        .ok_or_else(missing)?;
    let mut stsd = Bytes(child(stbl, b"stsd").ok_or_else(missing)?);
    full_box(&mut stsd)?;
    stsd.u32()?;
    let mut descriptions = Vec::new();
    let mut problem = None;
    let mut pcm_frame = 0;
    for (kind, entry) in children(stsd.0).take(1024) {
        let entry = if video {
            parse_video_entry(kind, entry, id, size, turn)
        } else {
            parse_sound_entry(kind, entry, id)
        };
        descriptions.push(match entry {
            Ok(entry) => {
                pcm_frame = entry.pcm_frame;
                Some(Arc::new(entry.track))
            }
            Err(error) => {
                problem.get_or_insert(error);
                None
            }
        });
    }
    let track = match descriptions.iter().flatten().next() {
        Some(track) => track.clone(),
        None => return Err(problem.unwrap_or_else(missing)),
    };

    let table = |kind| -> Parsed<Vec<u8>> {
        let mut body = Bytes(child(stbl, kind).unwrap_or(&[0; 4]));
        full_box(&mut body)?;
        Ok(body.0.to_vec())
    };
    let wide_offsets = child(stbl, b"co64").is_some();
    let sizes = if child(stbl, b"stsz").is_some() {
        table(b"stsz")?
    } else {
        table(b"stz2")?
    };
    let table = SampleTable::new(Tables {
        times: table(b"stts")?,
        offsets: table(b"ctts")?,
        chunks: table(b"stsc")?,
        chunk_positions: table(if wide_offsets { b"co64" } else { b"stco" })?,
        wide_positions: wide_offsets,
        sizes,
        compact_sizes: child(stbl, b"stsz").is_none(),
        // Without this box every sample is a keyframe. That holds for sound in any case.
        keyframes: (video && child(stbl, b"stss").is_some())
            .then(|| table(b"stss"))
            .transpose()?,
        pcm_frame,
        max_samples: MAX_SAMPLES,
    });
    let mut edit = child(trak, b"edts")
        .and_then(|edts| child(edts, b"elst"))
        .map(|elst| parse_elst(elst, movie_timescale, timescale))
        .transpose()?
        .unwrap_or_default();
    if fragmented {
        // The list was written before the length was known.
        edit.media_end = None;
    }
    Ok(Some(MovieTrack {
        track,
        descriptions,
        timescale,
        edit,
        table,
        defaults: Defaults::default(),
    }))
}

fn parse_elst(elst: &[u8], movie_timescale: u32, timescale: u32) -> Parsed<Edit> {
    let mut bytes = Bytes(elst);
    let wide = full_box(&mut bytes)?.0 == 1;
    let count = bytes.u32()?;
    let mut edit = Edit::default();
    let mut found = false;
    for _ in 0..count {
        let Ok(duration) = bytes.u32_or_u64(wide) else {
            break;
        };
        let start = if wide {
            bytes.u64()? as i64
        } else {
            i64::from(bytes.u32()? as i32)
        };
        bytes.u32()?;
        let duration = i64::try_from(duration).unwrap_or(0);
        if found {
            if start >= 0 {
                // There are cuts. Showing everything from the first one on loses nothing.
                edit.media_end = None;
            }
            break;
        }
        if start < 0 {
            edit.offset = edit
                .offset
                .saturating_add(to_micros(duration, movie_timescale))
                .min(i64::MAX / 4);
        } else {
            found = true;
            edit.media_start = start;
            let length = scale(duration, timescale.into(), movie_timescale.into());
            edit.media_end = (duration > 0).then(|| start.saturating_add(length));
        }
    }
    Ok(edit)
}

struct Entry {
    track: Track,
    /// The bytes that one frame of uncompressed sound takes. 0 for compressed formats.
    pcm_frame: u32,
}

fn name(kind: [u8; 4]) -> String {
    kind.escape_ascii().to_string()
}

/// Reads the direction out of a transformation matrix. Anything else that it does is left out, as in other browsers.
fn parse_turn(matrix: &[u8]) -> Parsed<Turn> {
    let mut bytes = Bytes(matrix);
    let mut next = || bytes.u32().map(|value| (value as i32).signum());
    let (a, b, _, c, d) = (next()?, next()?, next()?, next()?, next()?);
    Ok(match (a, b, c, d) {
        (0, 1, -1, 0) => Turn::Right,
        (-1, 0, 0, -1) => Turn::Half,
        (0, -1, 1, 0) => Turn::Left,
        _ => Turn::None,
    })
}

/// The transfer function in a `colr` box, or in the `vpcC` box of VP9.
fn parse_transfer(boxes: &[u8]) -> Transfer {
    let colr = child(boxes, b"colr").and_then(|colr| match colr {
        [b'n', b'c', b'l', b'x' | b'c', _, _, high, low, ..] => {
            Some(u16::from_be_bytes([*high, *low]).into())
        }
        _ => None,
    });
    // After the version, the flags, the profile, the level, the depth and the primaries.
    let vpcc = || child(boxes, b"vpcC").and_then(|vpcc| vpcc.get(8).map(|&code| code.into()));
    Transfer::from_code(colr.or_else(vpcc).unwrap_or(0))
}

fn parse_video_entry(
    kind: [u8; 4],
    entry: &[u8],
    id: u32,
    size: (u32, u32),
    turn: Turn,
) -> Parsed<Entry> {
    let codec = match &kind {
        b"avc1" | b"avc3" => Codec::H264,
        b"vp08" => Codec::Vp8,
        b"vp09" => Codec::Vp9,
        b"av01" => Codec::Av1,
        b"encv" => return Err(ParseError::unsupported("encrypted video")),
        b"hvc1" | b"hev1" | b"dvh1" | b"dvhe" => {
            return Err(ParseError::unsupported("HEVC video is not supported"));
        }
        _ => {
            return Err(ParseError::unsupported(format!(
                "video format \"{}\" is not supported",
                name(kind)
            )));
        }
    };
    let mut bytes = Bytes(entry);
    bytes.take(24)?;
    let coded = (u32::from(bytes.u16()?), u32::from(bytes.u16()?));
    bytes.take(50)?;
    let boxes = bytes.0;
    let setup = match codec {
        Codec::H264 => child(boxes, b"avcC")
            .ok_or_else(|| ParseError::invalid("H.264 without avcC"))?
            .to_vec(),
        Codec::Av1 => child(boxes, b"av1C").unwrap_or_default().to_vec(),
        _ => Vec::new(),
    };
    let (width, height) = turn.apply(display_size(coded, size, child(boxes, b"pasp"))?);
    Ok(Entry {
        track: Track {
            id,
            codec,
            setup,
            width,
            height,
            look: Look {
                turn,
                transfer: parse_transfer(boxes),
            },
            sample_rate: 0,
            channels: 0,
        },
        pcm_frame: 0,
    })
}

/// The height stays that of the picture, and the width follows from the shape that the file asks for.
fn display_size(
    (width, height): (u32, u32),
    header: (u32, u32),
    pasp: Option<&[u8]>,
) -> Parsed<(u32, u32)> {
    let mut wanted = width;
    let mut stretch = |value: u32, across: u32, down: u32| {
        if across > 0 && down > 0 {
            wanted = scale(value.into(), across.into(), down.into()).clamp(1, 1 << 16) as u32;
        }
    };
    if let Some(pasp) = pasp {
        let mut pasp = Bytes(pasp);
        stretch(width, pasp.u32()?, pasp.u32()?);
    } else {
        stretch(height, header.0, header.1);
        if wanted.abs_diff(width) <= 1 {
            // Only the rounding of the numbers in the track header.
            wanted = width;
        }
    }
    Ok((wanted, height))
}

/// Whether sound descriptions of version 1 go on with boxes at once, as in MP4, or with more fields, as in QuickTime.
fn starts_with_box(bytes: &[u8]) -> bool {
    BoxHeader::parse(bytes).is_ok_and(|header| {
        header.is_some_and(|header| header.kind.iter().all(u8::is_ascii_alphanumeric))
    })
}

fn parse_sound_entry(kind: [u8; 4], entry: &[u8], id: u32) -> Parsed<Entry> {
    if kind == *b"enca" {
        return Err(ParseError::unsupported("encrypted sound"));
    }
    let mut bytes = Bytes(entry);
    bytes.take(8)?;
    let version = bytes.u16()?;
    bytes.take(6)?;
    let mut channels = u32::from(bytes.u16()?);
    let mut bits = u32::from(bytes.u16()?);
    bytes.take(4)?;
    let mut sample_rate = bytes.u32()? >> 16;
    let mut lpcm_flags = 0;
    // QuickTime has longer versions of this.
    match version {
        1 if !starts_with_box(bytes.0) => {
            bytes.take(16)?;
        }
        2 => {
            bytes.u32()?;
            let rate = f64::from_bits(bytes.u64()?);
            // The cast saturates.
            sample_rate = rate as u32;
            channels = bytes.u32()?;
            bytes.u32()?;
            bits = bytes.u32()?;
            lpcm_flags = bytes.u32()?;
            bytes.take(8)?;
        }
        _ => (),
    }
    let boxes = bytes.0;
    let mut setup = Vec::new();
    let mut codec = None;
    let mut pcm = None;
    match &kind {
        b"mp4a" => {
            let esds = child(boxes, b"esds")
                .or_else(|| child(child(boxes, b"wave")?, b"esds"))
                .ok_or_else(|| ParseError::invalid("AAC without esds"))?;
            let (object, config) = parse_esds(esds)?;
            match object {
                0x40 | 0x66..=0x68 => {
                    let config =
                        config.ok_or_else(|| ParseError::invalid("AAC without a config"))?;
                    let (rate, count) = codec::aac_config(config)
                        .ok_or_else(|| ParseError::invalid("broken AAC config"))?;
                    sample_rate = rate;
                    if count > 0 {
                        channels = count;
                    }
                    setup = config.to_vec();
                    codec = Some(Codec::Aac);
                }
                0x69 | 0x6b => codec = Some(Codec::Mp3),
                _ => {
                    return Err(ParseError::unsupported(format!(
                        "sound format {object:#x} in MP4 is not supported"
                    )));
                }
            }
        }
        b".mp3" => codec = Some(Codec::Mp3),
        b"Opus" => {
            let dops =
                child(boxes, b"dOps").ok_or_else(|| ParseError::invalid("Opus without dOps"))?;
            setup = codec::opus_head_from_dops(dops)?;
            channels = codec::opus_head(&setup)?.1;
            sample_rate = 48_000;
            codec = Some(Codec::Opus);
        }
        b"fLaC" => {
            let blocks = child(boxes, b"dfLa")
                .and_then(|dfla| dfla.get(4..))
                .ok_or_else(|| ParseError::invalid("FLAC without dfLa"))?;
            setup = codec::flac_stream_info(blocks)?.to_vec();
            let info = codec::FlacInfo::parse(&setup)?;
            sample_rate = info.sample_rate;
            channels = info.channels;
            codec = Some(Codec::Flac);
        }
        b"raw " => pcm = Some(PcmFormat::U8),
        // Signed bytes. There is no format for them here, and hardly any file.
        b"sowt" | b"twos" if bits == 8 => (),
        b"sowt" => pcm = Some(PcmFormat::S16Le),
        b"twos" => pcm = Some(PcmFormat::S16Be),
        b"alaw" => pcm = Some(PcmFormat::ALaw),
        b"ulaw" => pcm = Some(PcmFormat::MuLaw),
        b"in24" | b"in32" | b"fl32" => {
            let little = child(boxes, b"wave")
                .and_then(|wave| child(wave, b"enda"))
                .is_some_and(|enda| enda.get(1) == Some(&1));
            let (width, float) = match &kind {
                b"in24" => (24, false),
                b"in32" => (32, false),
                _ => (32, true),
            };
            pcm = pcm_format(width, float, !little);
        }
        b"lpcm" => pcm = pcm_format(bits, lpcm_flags & 1 != 0, lpcm_flags & 2 != 0),
        b"ipcm" | b"fpcm" => {
            let pcmc = child(boxes, b"pcmC").unwrap_or_default();
            let little = pcmc.get(4).is_some_and(|flags| flags & 1 == 1);
            let width = pcmc.get(5).map_or(bits, |&width| width.into());
            pcm = pcm_format(width, kind == *b"fpcm", !little);
        }
        _ => (),
    }
    let codec = match (codec, pcm) {
        (Some(codec), _) => codec,
        (None, Some(pcm)) => Codec::Pcm(pcm),
        (None, None) => {
            return Err(ParseError::unsupported(format!(
                "sound format \"{}\" is not supported",
                name(kind)
            )));
        }
    };
    let pcm_frame = pcm.map_or(0, |pcm| codec::pcm_bytes(pcm).saturating_mul(channels));
    if pcm.is_some() && !(1..=1024).contains(&pcm_frame) {
        return Err(ParseError::invalid(
            "PCM with an impossible number of channels",
        ));
    }
    Ok(Entry {
        track: Track {
            id,
            codec,
            setup,
            width: 0,
            height: 0,
            look: Look::default(),
            sample_rate,
            channels,
        },
        pcm_frame,
    })
}

fn pcm_format(bits: u32, float: bool, big_endian: bool) -> Option<PcmFormat> {
    Some(match (bits, float, big_endian) {
        (16, false, false) => PcmFormat::S16Le,
        (16, false, true) => PcmFormat::S16Be,
        (24, false, false) => PcmFormat::S24Le,
        (24, false, true) => PcmFormat::S24Be,
        (32, false, false) => PcmFormat::S32Le,
        (32, false, true) => PcmFormat::S32Be,
        (32, true, false) => PcmFormat::F32Le,
        (32, true, true) => PcmFormat::F32Be,
        (64, true, false) => PcmFormat::F64Le,
        _ => return None,
    })
}

/// Returns the kind of the stream and its setup data.
fn parse_esds(esds: &[u8]) -> Parsed<(u8, Option<&[u8]>)> {
    fn descriptor<'a>(bytes: &mut Bytes<'a>) -> Parsed<(u8, &'a [u8])> {
        let tag = bytes.u8()?;
        let mut size = 0usize;
        for _ in 0..4 {
            let byte = bytes.u8()?;
            size = size << 7 | usize::from(byte & 0x7f);
            if byte & 0x80 == 0 {
                break;
            }
        }
        // Some files claim more than there is.
        Ok((tag, bytes.take(size.min(bytes.0.len()))?))
    }
    let missing = || ParseError::invalid("broken esds");
    let mut bytes = Bytes(esds);
    full_box(&mut bytes)?;
    let (tag, body) = descriptor(&mut bytes)?;
    let mut stream = Bytes(body);
    if tag == 3 {
        stream.u16()?;
        let flags = stream.u8()?;
        if flags & 0x80 != 0 {
            stream.u16()?;
        }
        if flags & 0x40 != 0 {
            let length = stream.u8()?;
            stream.take(length.into())?;
        }
        if flags & 0x20 != 0 {
            stream.u16()?;
        }
    } else {
        stream = Bytes(esds.get(4..).ok_or_else(missing)?);
    }
    while !stream.0.is_empty() {
        let (tag, body) = descriptor(&mut stream)?;
        if tag != 4 {
            continue;
        }
        let mut config = Bytes(body);
        let object = config.u8()?;
        config.take(12)?;
        while !config.0.is_empty() {
            let (tag, body) = descriptor(&mut config)?;
            if tag == 5 {
                return Ok((object, Some(body)));
            }
        }
        return Ok((object, None));
    }
    Err(missing())
}

/// The samples that one `moof` box adds to one track.
pub struct FragmentRun {
    /// The index of the track in `Movie::tracks`.
    pub track: usize,
    pub samples: Vec<Sample>,
    /// Where the next fragment continues when it does not say so itself.
    pub end_time: i64,
    /// Whether the fragment tells its time. If not, it was put behind the one before.
    pub timed: bool,
}

/// Parses the body of a `moof` box. `next_times` has the end of the fragment before for each track.
///
/// `moof_start` is where the box starts. Positions of samples count from the same origin.
pub fn parse_moof(
    moof: &[u8],
    moof_start: u64,
    moof_end: u64,
    movie: &Movie,
    next_times: &[i64],
    allow_file_offsets: bool,
) -> Parsed<Vec<FragmentRun>> {
    let mut runs: Vec<FragmentRun> = Vec::new();
    let mut count = 0;
    // Where the data goes on after the previous track fragment.
    let mut data_end = moof_start;
    for (kind, traf) in children(moof) {
        if kind != *b"traf" {
            continue;
        }
        let tfhd = child(traf, b"tfhd").ok_or_else(|| ParseError::invalid("traf without tfhd"))?;
        let mut tfhd = Bytes(tfhd);
        let (_, flags) = full_box(&mut tfhd)?;
        let id = tfhd.u32()?;
        let index = movie.tracks.iter().position(|track| track.track.id == id);
        let base = if flags & 1 != 0 {
            if !allow_file_offsets {
                return Err(ParseError::invalid(
                    "a media segment with absolute file offsets",
                ));
            }
            tfhd.u64()?
        } else if flags & 0x2_0000 != 0 {
            moof_start
        } else {
            data_end
        };
        let mut defaults = index.map_or(Defaults::default(), |index| movie.tracks[index].defaults);
        if flags & 2 != 0 {
            defaults.description = tfhd.u32()?;
        }
        if flags & 8 != 0 {
            defaults.duration = tfhd.u32()?;
        }
        if flags & 0x10 != 0 {
            defaults.size = tfhd.u32()?;
        }
        if flags & 0x20 != 0 {
            defaults.flags = tfhd.u32()?;
        }
        let earlier = runs.iter().rposition(|run| Some(run.track) == index);
        let mut time = match (earlier, index) {
            (Some(earlier), _) => runs[earlier].end_time,
            (None, Some(index)) => next_times.get(index).copied().unwrap_or(0),
            (None, None) => 0,
        };
        let tfdt = child(traf, b"tfdt");
        if let Some(tfdt) = tfdt {
            let mut tfdt = Bytes(tfdt);
            let wide = full_box(&mut tfdt)?.0 == 1;
            time = i64::try_from(tfdt.u32_or_u64(wide)?).unwrap_or(0);
        }
        let mut samples = Vec::new();
        let video = index.is_some_and(|index| movie.tracks[index].track.codec.is_video());
        let description = defaults.description.saturating_sub(1);
        for (kind, trun) in children(traf) {
            if kind != *b"trun" {
                continue;
            }
            let mut trun = Bytes(trun);
            let (_, flags) = full_box(&mut trun)?;
            let run_count = trun.u32()?;
            if flags & 1 != 0 {
                let offset = i64::from(trun.u32()? as i32);
                data_end = base.saturating_add_signed(offset);
            } else if samples.is_empty() {
                // The data cannot be in the 'moof' box itself. It must be in the 'mdat' box behind it.
                data_end = if base == moof_start {
                    moof_end.saturating_add(8)
                } else {
                    base
                };
            }
            let first_flags = if flags & 4 != 0 {
                Some(trun.u32()?)
            } else {
                None
            };
            let fields = (flags >> 8 & 15).count_ones() as usize;
            if fields > 0 && trun.0.len() / (4 * fields) < run_count as usize {
                return Err(ParseError::invalid("a trun box is cut off"));
            }
            let pcm_frame = match index.map(|index| &*movie.tracks[index].track) {
                Some(Track {
                    codec: Codec::Pcm(format),
                    channels,
                    ..
                }) => codec::pcm_bytes(*format) * (*channels).clamp(1, 1024),
                _ => 0,
            };
            if fields == 0 && pcm_frame > 0 && defaults.size == pcm_frame {
                // Each frame is a sample here, so they are read many at once.
                let mut left = run_count;
                while left > 0 && samples.len() < MAX_FRAGMENT_SAMPLES {
                    let frames = left.min(PCM_FRAMES);
                    left -= frames;
                    let sample = Sample {
                        position: data_end,
                        size: pcm_frame * frames,
                        dts: time,
                        offset: 0,
                        duration: defaults.duration.saturating_mul(frames),
                        keyframe: true,
                        description,
                    };
                    data_end = data_end.saturating_add(sample.size.into());
                    time = time.saturating_add(sample.duration.into());
                    samples.push(sample);
                }
                continue;
            }
            if fields == 0 && (defaults.size == 0 || run_count > MAX_EQUAL_SAMPLES) {
                return Err(ParseError::invalid(
                    "an MP4 fragment with impossible samples",
                ));
            }
            count += run_count as usize;
            if count > MAX_FRAGMENT_SAMPLES {
                return Err(ParseError::invalid("too many samples in one MP4 fragment"));
            }
            for number in 0..run_count {
                let mut field = |flag: u32, default: u32| {
                    if flags & flag != 0 {
                        trun.u32()
                    } else {
                        Ok(default)
                    }
                };
                let duration = field(0x100, defaults.duration)?;
                let size = field(0x200, defaults.size)?;
                let sample_flags = field(0x400, defaults.flags)?;
                let offset = field(0x800, 0)? as i32;
                let sample_flags = match first_flags {
                    Some(first) if number == 0 => first,
                    _ => sample_flags,
                };
                // Not a sync sample, or it depends on others.
                let keyframe = !video || sample_flags & 0x0101_0000 == 0;
                if u64::from(size) > MAX_PACKET {
                    return Err(ParseError::invalid("an MP4 sample is too large"));
                }
                if index.is_some() {
                    samples.push(Sample {
                        position: data_end,
                        size,
                        dts: time,
                        offset,
                        duration,
                        keyframe,
                        description,
                    });
                }
                data_end = data_end.saturating_add(size.into());
                time = time.saturating_add(duration.into());
            }
        }
        if let Some(track) = index {
            runs.push(FragmentRun {
                track,
                samples,
                end_time: time,
                timed: tfdt.is_some() || earlier.is_some_and(|earlier| runs[earlier].timed),
            });
        }
    }
    Ok(runs)
}

/// One entry of a segment index.
pub struct Reference {
    pub position: u64,
    pub time: Micros,
}

pub struct SegmentIndex {
    pub references: Vec<Reference>,
    pub end_time: Micros,
    pub end_position: u64,
}

/// Parses the body of a `sidx` box, which counts positions from the end of the box. Times are not yet shifted by edit
/// lists.
pub fn parse_sidx(sidx: &[u8], box_end: u64) -> Parsed<SegmentIndex> {
    let mut bytes = Bytes(sidx);
    let wide = full_box(&mut bytes)?.0 != 0;
    bytes.u32()?;
    let timescale = bytes.u32()?;
    let mut time = i64::try_from(bytes.u32_or_u64(wide)?).unwrap_or(0);
    let mut position = box_end.saturating_add(bytes.u32_or_u64(wide)?);
    bytes.u16()?;
    let count = bytes.u16()?;
    let mut references = Vec::new();
    for _ in 0..count {
        let Ok(size) = bytes.u32() else { break };
        let duration = bytes.u32()?;
        bytes.u32()?;
        references.push(Reference {
            position,
            time: to_micros(time, timescale),
        });
        // The highest bit tells that this points to another index. A seek finds that one when it reads on from here.
        position = position.saturating_add((size & 0x7fff_ffff).into());
        time = time.saturating_add(duration.into());
    }
    Ok(SegmentIndex {
        references,
        end_time: to_micros(time, timescale),
        end_position: position,
    })
}

/// Parses the body of an `mfra` box, the index at the end of some fragmented files.
pub fn parse_mfra(mfra: &[u8], movie: &Movie) -> Vec<Reference> {
    fn parse_tfra(tfra: &[u8], movie: &Movie, references: &mut Vec<Reference>) -> Parsed<()> {
        let mut bytes = Bytes(tfra);
        let wide = full_box(&mut bytes)?.0 == 1;
        let id = bytes.u32()?;
        let Some(track) = movie.tracks.iter().find(|track| track.track.id == id) else {
            return Ok(());
        };
        let sizes = bytes.u32()?;
        let numbers = (0..3)
            .map(|field| (sizes >> (2 * field) & 3) as usize + 1)
            .sum();
        for _ in 0..bytes.u32()? {
            let time = bytes.u32_or_u64(wide)?;
            let position = bytes.u32_or_u64(wide)?;
            bytes.take(numbers)?;
            references.push(Reference {
                position,
                time: track.micros(i64::try_from(time).unwrap_or(0)),
            });
        }
        Ok(())
    }
    let mut references = Vec::new();
    for (kind, tfra) in children(mfra) {
        if kind == *b"tfra" && parse_tfra(tfra, movie, &mut references).is_err() {
            log::debug!("The mfra box is cut off");
        }
    }
    references
}
