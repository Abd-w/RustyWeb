//! Connects Servo's Media Source Extensions to the media engine.

use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

use rustyweb_media::mse::{
    AppendMode, BufferId, EndOfStream, MediaSourceBuffers, MseError, to_micros, to_seconds,
};
use rustyweb_media::player::Player;
use servo_media::player::media_source::{
    BufferedAhead, MediaSourceBackend, MediaSourceEndOfStreamError, MediaSourceError,
    SourceBufferAppendMode, SourceBufferId,
};
use servo_media::player::metadata::Metadata;

pub struct SourceBuffers {
    pub buffers: MediaSourceBuffers,
    pub player: Arc<Player>,
}

fn error(error: MseError) -> MediaSourceError {
    match error {
        MseError::NotSupported => MediaSourceError::NotSupported,
        MseError::QuotaExceeded => MediaSourceError::QuotaExceeded,
        MseError::InvalidState => MediaSourceError::InvalidState,
        MseError::Append(message) => MediaSourceError::Append(message),
    }
}

fn seconds(ranges: Vec<Range<i64>>) -> Vec<Range<f64>> {
    ranges
        .into_iter()
        .map(|range| to_seconds(range.start)..to_seconds(range.end))
        .collect()
}

fn micros(range: Range<f64>) -> Range<i64> {
    to_micros(range.start)..to_micros(range.end)
}

/// The calls whose only error is a source buffer that is gone, which the browser does not make.
fn ignore(result: Result<(), MseError>) {
    if let Err(error) = result {
        log::error!("source buffer: {error}");
    }
}

impl MediaSourceBackend for SourceBuffers {
    fn add_source_buffer(&self, mime_type: &str) -> Result<SourceBufferId, MediaSourceError> {
        let id = self.buffers.add_buffer(mime_type).map_err(error)?;
        Ok(SourceBufferId(id.0))
    }

    fn remove_source_buffer(&self, id: SourceBufferId) {
        self.buffers.remove_buffer(BufferId(id.0));
    }

    fn change_type(&self, id: SourceBufferId, mime_type: &str) -> Result<(), MediaSourceError> {
        self.buffers
            .change_type(BufferId(id.0), mime_type)
            .map_err(error)
    }

    fn evict(
        &self,
        id: SourceBufferId,
        size: usize,
        current_time: f64,
    ) -> Result<(), MediaSourceError> {
        self.buffers
            .make_room(BufferId(id.0), size, to_micros(current_time))
            .map_err(error)
    }

    fn append(&self, id: SourceBufferId, data: &[u8]) -> Result<(), MediaSourceError> {
        self.buffers.append(BufferId(id.0), data).map_err(error)
    }

    fn reset_parser_state(&self, id: SourceBufferId) {
        ignore(self.buffers.reset_parser(BufferId(id.0)));
    }

    fn remove(&self, id: SourceBufferId, range: Range<f64>) {
        ignore(self.buffers.remove(BufferId(id.0), micros(range)));
    }

    fn is_active(&self, id: SourceBufferId) -> bool {
        self.buffers.is_active(BufferId(id.0))
    }

    fn is_parsing_media_segment(&self, id: SourceBufferId) -> bool {
        self.buffers.is_inside_segment(BufferId(id.0))
    }

    fn set_mode(&self, id: SourceBufferId, mode: SourceBufferAppendMode) {
        let mode = match mode {
            SourceBufferAppendMode::Segments => AppendMode::Segments,
            SourceBufferAppendMode::Sequence => AppendMode::Sequence,
        };
        ignore(self.buffers.set_mode(BufferId(id.0), mode));
    }

    fn timestamp_offset(&self, id: SourceBufferId) -> f64 {
        to_seconds(self.buffers.timestamp_offset(BufferId(id.0)).unwrap_or(0))
    }

    fn set_timestamp_offset(&self, id: SourceBufferId, offset: f64) {
        ignore(
            self.buffers
                .set_timestamp_offset(BufferId(id.0), to_micros(offset)),
        );
    }

    fn set_append_window(&self, id: SourceBufferId, window: Range<f64>) {
        ignore(
            self.buffers
                .set_append_window(BufferId(id.0), micros(window)),
        );
    }

    fn buffered(&self, id: SourceBufferId) -> Vec<Range<f64>> {
        seconds(self.buffers.buffered(BufferId(id.0)))
    }

    fn buffered_by_all(&self) -> Vec<Range<f64>> {
        seconds(self.buffers.buffered_by_all())
    }

    fn buffered_ahead(&self, position: f64) -> Option<BufferedAhead> {
        let ahead = self.buffers.ahead(to_micros(position))?;
        Some(BufferedAhead {
            seconds: to_seconds(ahead.micros),
            to_end: ahead.to_end,
        })
    }

    fn duration(&self) -> f64 {
        self.buffers.duration()
    }

    fn set_duration(&self, duration: f64) -> Result<(), MediaSourceError> {
        self.buffers.set_duration(duration).map(drop).map_err(error)
    }

    fn end_of_stream(&self, error: Option<MediaSourceEndOfStreamError>) {
        self.buffers.end(match error {
            None => EndOfStream::Complete,
            Some(MediaSourceEndOfStreamError::Network) => EndOfStream::NetworkError,
            Some(MediaSourceEndOfStreamError::Decode) => EndOfStream::DecodeError,
        });
    }

    fn reopen(&self) {
        self.buffers.reopen();
        self.player.reopen();
    }

    fn metadata(&self) -> Option<Metadata> {
        let tracks = self.buffers.tracks()?;
        let names = |is_video: bool| {
            tracks
                .iter()
                .filter(|track| track.codec.is_video() == is_video)
                .map(|track| format!("{:?}", track.codec))
                .collect::<Vec<_>>()
        };
        let video = tracks.iter().find(|track| track.codec.is_video());
        let duration = self.buffers.duration();
        Some(Metadata {
            duration: duration
                .is_finite()
                .then(|| Duration::from_secs_f64(duration)),
            width: video.map_or(0, |track| track.width),
            height: video.map_or(0, |track| track.height),
            format: String::new(),
            is_seekable: true,
            video_tracks: names(true),
            audio_tracks: names(false),
            is_live: false,
            title: None,
        })
    }

    fn close(&self) {
        self.player.close();
    }
}
