/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

//! What a media backend has to provide for [Media Source Extensions][mse].
//!
//! The `MediaSource` and `SourceBuffer` DOM objects check the arguments and the state that scripts
//! can see, queue the events and drive the `readyState` of the media element. The backend parses
//! and stores the media data. All calls are made on the script thread and must not wait for the
//! playback.
//!
//! Times are in seconds on the media timeline, as they are in the DOM. The end of a range can be
//! infinite.
//!
//! [mse]: https://w3c.github.io/media-source/

use std::ops::Range;

use crate::metadata::Metadata;

/// Identifies a source buffer among those of one [`MediaSourceBackend`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct SourceBufferId(pub u32);

#[derive(Clone, Debug, PartialEq)]
pub enum MediaSourceError {
    /// The type of the media is not supported.
    NotSupported,
    /// There is no room for more data, even after eviction.
    QuotaExceeded,
    /// The operation is not possible now, or the source buffer does not exist.
    InvalidState,
    /// The appended bytes are not valid or cannot be played.
    Append(String),
}

/// <https://w3c.github.io/media-source/#dom-appendmode>
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SourceBufferAppendMode {
    Segments,
    Sequence,
}

/// <https://w3c.github.io/media-source/#dom-endofstreamerror>
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MediaSourceEndOfStreamError {
    Network,
    Decode,
}

/// How far the playback can go on from some position without waiting for data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BufferedAhead {
    pub seconds: f64,
    /// Whether all data until the end of the media is there, after `end_of_stream()`.
    pub to_end: bool,
}

/// The media data of one `MediaSource`.
pub trait MediaSourceBackend: Send + Sync {
    fn add_source_buffer(&self, mime_type: &str) -> Result<SourceBufferId, MediaSourceError>;

    fn remove_source_buffer(&self, id: SourceBufferId);

    /// Resets the parser and expects data of another type from now on.
    fn change_type(&self, id: SourceBufferId, mime_type: &str) -> Result<(), MediaSourceError>;

    /// <https://w3c.github.io/media-source/#sourcebuffer-coded-frame-eviction>
    ///
    /// Makes room for an append of `size` bytes, or fails with
    /// [`MediaSourceError::QuotaExceeded`].
    fn evict(
        &self,
        id: SourceBufferId,
        size: usize,
        current_time: f64,
    ) -> Result<(), MediaSourceError>;

    /// <https://w3c.github.io/media-source/#sourcebuffer-segment-parser-loop>
    ///
    /// Processes the bytes before it returns. This includes updating the duration of the media.
    fn append(&self, id: SourceBufferId, data: &[u8]) -> Result<(), MediaSourceError>;

    /// <https://w3c.github.io/media-source/#sourcebuffer-reset-parser-state>
    fn reset_parser_state(&self, id: SourceBufferId);

    /// <https://w3c.github.io/media-source/#sourcebuffer-coded-frame-removal>
    fn remove(&self, id: SourceBufferId, range: Range<f64>);

    /// Whether the source buffer received an initialization segment, so that it belongs to
    /// `MediaSource.activeSourceBuffers`.
    fn is_active(&self, id: SourceBufferId) -> bool;

    /// Whether the append state is `PARSING_MEDIA_SEGMENT`.
    fn is_parsing_media_segment(&self, id: SourceBufferId) -> bool;

    fn set_mode(&self, id: SourceBufferId, mode: SourceBufferAppendMode);

    /// The timestamp offset, which appending changes in [`SourceBufferAppendMode::Sequence`].
    fn timestamp_offset(&self, id: SourceBufferId) -> f64;

    fn set_timestamp_offset(&self, id: SourceBufferId, offset: f64);

    fn set_append_window(&self, id: SourceBufferId, window: Range<f64>);

    /// <https://w3c.github.io/media-source/#dom-sourcebuffer-buffered>
    fn buffered(&self, id: SourceBufferId) -> Vec<Range<f64>>;

    /// What is buffered in all active source buffers at once.
    ///
    /// <https://w3c.github.io/media-source/#htmlmediaelement-extensions-buffered>
    fn buffered_by_all(&self) -> Vec<Range<f64>>;

    /// `None` when there is no data for the given position. The playback reports its position often,
    /// and each time this is called.
    fn buffered_ahead(&self, position: f64) -> Option<BufferedAhead>;

    /// NaN before the first initialization segment, and infinite for an endless stream.
    fn duration(&self) -> f64;

    /// <https://w3c.github.io/media-source/#duration-change-algorithm>
    fn set_duration(&self, duration: f64) -> Result<(), MediaSourceError>;

    /// <https://w3c.github.io/media-source/#end-of-stream-algorithm>
    ///
    /// Without an error, the duration becomes the end of the buffered data.
    fn end_of_stream(&self, error: Option<MediaSourceEndOfStreamError>);

    /// The `MediaSource` goes from "ended" back to "open", and more data will follow.
    fn reopen(&self);

    /// `None` until every source buffer received an initialization segment.
    fn metadata(&self) -> Option<Metadata>;

    /// The `MediaSource` was detached from the media element. The data can be freed, and the player
    /// must not wait for more.
    fn close(&self);
}
