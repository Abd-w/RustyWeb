//! Tells pages which formats play here.

use servo_media::SupportsMediaType;

/// The answer to `canPlayType()` and, without the "maybe" for a codec, to `MediaSource.isTypeSupported()`.
pub fn can_play(media_type: &str) -> SupportsMediaType {
    let mut parts = media_type.split(';').map(str::trim);
    let container = parts.next().unwrap_or_default().to_ascii_lowercase();
    let is_known = matches!(
        container.as_str(),
        "video/mp4"
            | "video/x-m4v"
            | "video/quicktime"
            | "video/webm"
            | "video/x-matroska"
            | "audio/mp4"
            | "audio/x-m4a"
            | "audio/m4a"
            | "audio/webm"
            | "audio/mpeg"
            | "audio/mp3"
            | "audio/aac"
            | "audio/ogg"
            | "application/ogg"
            | "audio/flac"
            | "audio/x-flac"
            | "audio/wav"
            | "audio/wave"
            | "audio/x-wav"
    );
    if !is_known {
        return SupportsMediaType::No;
    }
    let codecs = parts.find_map(|part| {
        let (name, value) = part.split_once('=')?;
        name.trim()
            .eq_ignore_ascii_case("codecs")
            .then(|| value.trim().trim_matches('"'))
    });
    let Some(codecs) = codecs.filter(|codecs| !codecs.is_empty()) else {
        // These hold only one codec.
        return match container.as_str() {
            "audio/mpeg" | "audio/mp3" | "audio/aac" | "audio/flac" | "audio/x-flac" => {
                SupportsMediaType::Probably
            }
            _ => SupportsMediaType::Maybe,
        };
    };
    let answers: Vec<_> = codecs
        .split(',')
        .map(|codec| codec_support(codec.trim()))
        .collect();
    if answers.contains(&SupportsMediaType::No) {
        SupportsMediaType::No
    } else if answers.contains(&SupportsMediaType::Maybe) {
        SupportsMediaType::Maybe
    } else {
        SupportsMediaType::Probably
    }
}

fn codec_support(codec: &str) -> SupportsMediaType {
    let codec = codec.to_ascii_lowercase();
    let mut parts = codec.split('.');
    let name = parts.next().unwrap_or_default();
    let detail = parts.next().unwrap_or_default();
    let is_supported = match name {
        // The first two digits are the profile. F4 and 2C are 4:4:4, which the decoders do not have.
        "avc1" | "avc3" => !detail.starts_with("f4") && !detail.starts_with("2c"),
        "vp8" | "vp08" | "vp9" | "vp09" | "opus" | "vorbis" | "flac" | "mp3" | "1" => true,
        "mp4a" => match detail {
            // AAC-LC, and with SBR and PS.
            "40" => matches!(
                parts.next(),
                None | Some("2" | "02" | "5" | "05" | "29" | "34")
            ),
            // AAC and MP3 from the time of MPEG-2.
            "67" | "69" | "6b" | "" => true,
            _ => false,
        },
        // It plays, but in high resolutions the decoder is too slow.
        "av01" => return SupportsMediaType::Maybe,
        _ => false,
    };
    if is_supported {
        SupportsMediaType::Probably
    } else {
        SupportsMediaType::No
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answers_match_what_plays() {
        for (media_type, answer) in [
            ("video/mp4", SupportsMediaType::Maybe),
            (
                r#"video/mp4; codecs="avc1.640028, mp4a.40.2""#,
                SupportsMediaType::Probably,
            ),
            (
                r#"Video/WebM;codecs="vp9,opus";width=1920"#,
                SupportsMediaType::Probably,
            ),
            (
                r#"video/webm; codecs="vp09.00.51.08.01.01.01.01.00""#,
                SupportsMediaType::Probably,
            ),
            (
                r#"video/mp4; codecs="av01.0.08M.08""#,
                SupportsMediaType::Maybe,
            ),
            (
                r#"video/mp4; codecs="hvc1.1.6.L93.B0""#,
                SupportsMediaType::No,
            ),
            (r#"video/mp4; codecs="avc1.F4001E""#, SupportsMediaType::No),
            (r#"audio/mp4; codecs="mp4a.40.42""#, SupportsMediaType::No),
            ("audio/mpeg", SupportsMediaType::Probably),
            ("audio/wav; codecs=1", SupportsMediaType::Probably),
            ("video/ogg", SupportsMediaType::No),
            ("application/octet-stream", SupportsMediaType::No),
            ("", SupportsMediaType::No),
        ] {
            assert_eq!(can_play(media_type), answer, "{media_type}");
        }
    }
}
