/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

//! The side of the media element in Media Source Extensions: attaching to a `MediaSource`, and a
//! `readyState` that follows the buffered data.

use js::context::JSContext;
use servo_url::ServoUrl;

use super::{HTMLMediaElement, ReadyState, Resource, SrcObject};
use crate::dom::bindings::codegen::Bindings::MediaErrorBinding::MediaErrorConstants::*;
use crate::dom::bindings::codegen::Bindings::MediaSourceBinding::{
    EndOfStreamError, MediaSourceMethods,
};
use crate::dom::bindings::refcounted::Trusted;
use crate::dom::bindings::root::DomRoot;
use crate::dom::element::attributes::storage::AttrRef;
use crate::dom::media::mediasource::MediaSource;
use crate::dom::node::NodeTraits;

/// With less than this, the playback does not start, and does not go on after it had to stop. The
/// unit is seconds, as below.
const FUTURE_DATA_THRESHOLD: f64 = 0.25;

/// With this much the playback can probably go on until the end, because scripts append the next
/// segments before these are played.
const ENOUGH_DATA_THRESHOLD: f64 = 3.0;

impl HTMLMediaElement {
    /// Looks up the `MediaSource` for a new value of the `src` attribute. This is done early,
    /// because scripts can revoke the URL before the resource selection algorithm goes on.
    pub(super) fn resolve_media_source_url(&self, attr: AttrRef<'_>) {
        let window = self.owner_window();
        let media_source = ServoUrl::parse(attr.value().trim())
            .ok()
            .and_then(|url| window.media_source_urls().get(&url));
        self.media_source_from_url.set(media_source.as_deref());
    }

    /// The `MediaSource` to attach to, if the resource is one.
    pub(super) fn media_source_for_resource(
        &self,
        resource: &Resource,
    ) -> Option<DomRoot<MediaSource>> {
        match resource {
            Resource::Object => match *self.src_object.borrow() {
                Some(SrcObject::MediaSource(ref media_source)) => Some(media_source.as_rooted()),
                _ => None,
            },
            Resource::Url(url) if url.scheme() == "blob" => {
                // The attribute of the element does not matter for the URL of a source child.
                if self.current_source_child.get().is_none() {
                    self.media_source_from_url.get()
                } else {
                    self.owner_window().media_source_urls().get(url)
                }
            },
            Resource::Url(_) => None,
        }
    }

    /// <https://w3c.github.io/media-source/#mediasource-attach>
    pub(super) fn attach_media_source(&self, cx: &JSContext, media_source: &MediaSource) {
        // > If readyState is NOT set to "closed", then run the "If the media data cannot be fetched
        // > at all, due to network errors, causing the user agent to give up trying to fetch the
        // > resource" steps of the resource fetch algorithm's media data processing steps list.
        if !media_source.is_closed() {
            return self.media_data_processing_failure_steps(cx);
        }

        let backend = self
            .player
            .borrow()
            .as_ref()
            .map(|player| player.lock().unwrap().media_source());
        let backend = match backend {
            Some(Ok(backend)) => backend,
            Some(Err(error)) => {
                error!("Could not attach media source: {error:?}");
                return self.media_data_processing_failure_steps(cx);
            },
            None => return self.media_data_processing_failure_steps(cx),
        };

        // There is nothing to fetch. What is left of the resource before this one must not be used.
        *self.resource_url.borrow_mut() = None;
        *self.blob_url.borrow_mut() = None;

        // > Set the media element's delaying-the-load-event-flag to false.
        let this = Trusted::new(self);
        let generation_id = self.generation_id.get();
        self.owner_global()
            .task_manager()
            .media_element_task_source()
            .queue(task!(media_source_delay_load_event: move |cx| {
                let this = this.root();
                if generation_id == this.generation_id.get() {
                    this.delay_load_event(cx, false);
                }
            }));

        self.media_source.set(Some(media_source));
        media_source.attach(self, backend);
    }

    /// <https://w3c.github.io/media-source/#mediasource-detach>
    pub(super) fn detach_media_source(&self) {
        if let Some(media_source) = self.media_source.take() {
            media_source.detach();
        }
    }

    pub(super) fn has_media_source(&self) -> bool {
        self.media_source.get().is_some()
    }

    pub(crate) fn has_media_source_metadata(&self) -> bool {
        self.ready_state.get() != ReadyState::HaveNothing
    }

    pub(crate) fn has_media_source_error(&self) -> bool {
        self.in_error_state()
    }

    /// The position that data must not be evicted at. This is the new one while seeking.
    pub(crate) fn media_source_position(&self) -> f64 {
        self.current_playback_position.get()
    }

    /// <https://w3c.github.io/media-source/#duration-change-algorithm>
    pub(crate) fn media_source_duration_changed(&self) {
        // Step 6. Run the HTMLMediaElement duration change algorithm.
        if let Some(media_source) = self.media_source.get() {
            let duration = media_source.Duration();
            if !duration.is_nan() {
                self.change_duration(duration);
            }
        }
    }

    /// The end of stream algorithm with an error.
    ///
    /// <https://w3c.github.io/media-source/#end-of-stream-algorithm>
    pub(crate) fn media_source_failed(&self, cx: &mut JSContext, error: EndOfStreamError) {
        if self.in_error_state() {
            return;
        }
        if self.ready_state.get() == ReadyState::HaveNothing {
            // > If the HTMLMediaElement's readyState attribute equals HAVE_NOTHING, run the "If the
            // > media data cannot be fetched at all, due to network errors..." or "If the media data
            // > can be fetched but is found by inspection to be in an unsupported format..." steps.
            self.media_data_processing_failure_steps(cx);
        } else {
            // > If the HTMLMediaElement's readyState attribute is greater than HAVE_NOTHING, run the
            // > "If the connection is interrupted after some media data has been received..." or "If
            // > the media data is corrupted" steps.
            let error = match error {
                EndOfStreamError::Network => MEDIA_ERR_NETWORK,
                EndOfStreamError::Decode => MEDIA_ERR_DECODE,
            };
            self.media_data_processing_fatal_steps(cx, error);
        }
    }

    /// Data was added or removed, or the stream has ended.
    pub(crate) fn media_source_data_changed(&self, cx: &mut JSContext) {
        let Some(media_source) = self.media_source.get() else {
            return;
        };

        // <https://w3c.github.io/media-source/#sourcebuffer-init-segment-received>
        // > If each object in sourceBuffers of the parent media source has [[first initialization
        // > segment received flag]] equal to true, then ... if the HTMLMediaElement's readyState
        // > attribute is HAVE_NOTHING, set it to HAVE_METADATA.
        if self.ready_state.get() == ReadyState::HaveNothing &&
            !self.in_error_state() &&
            let Some(metadata) = media_source.metadata()
        {
            self.playback_metadata_updated(cx, &metadata);
        }
        self.media_source_duration_changed();
        self.update_media_source_ready_state(cx, /* stalled */ false);
    }

    /// Like `media_source_data_changed`, for where scripts must not run or the state must not change
    /// at once.
    pub(crate) fn queue_media_source_data_changed(&self) {
        if !self.has_media_source() {
            return;
        }
        let this = Trusted::new(self);
        let generation_id = self.generation_id.get();
        self.owner_global()
            .task_manager()
            .media_element_task_source()
            .queue(task!(media_source_data_changed: move |cx| {
                let this = this.root();
                if generation_id == this.generation_id.get() {
                    this.media_source_data_changed(cx);
                }
            }));
    }

    /// <https://w3c.github.io/media-source/#buffer-monitoring>
    ///
    /// `stalled` means that the player had to stop because of missing data.
    pub(super) fn update_media_source_ready_state(&self, cx: &mut JSContext, stalled: bool) {
        let old = self.ready_state.get();
        if old == ReadyState::HaveNothing || self.in_error_state() {
            return;
        }
        let Some(media_source) = self.media_source.get() else {
            return;
        };

        let position = self.current_playback_position.get();
        let new = match media_source.buffered_ahead(position) {
            // > If HTMLMediaElement's buffered does not contain a TimeRanges for the current playback
            // > position: Set the HTMLMediaElement's readyState attribute to HAVE_METADATA.
            None => ReadyState::HaveMetadata,
            // > If HTMLMediaElement's buffered contains a TimeRanges that includes the current
            // > playback position and enough data to ensure uninterrupted playback: Set the
            // > HTMLMediaElement's readyState attribute to HAVE_ENOUGH_DATA.
            Some(ahead)
                if ahead.seconds >= ENOUGH_DATA_THRESHOLD ||
                    (ahead.to_end && ahead.seconds > 0.) =>
            {
                ReadyState::HaveEnoughData
            },
            // > If HTMLMediaElement's buffered contains a TimeRanges that includes the current
            // > playback position and some time beyond the current playback position, then: Set the
            // > HTMLMediaElement's readyState attribute to HAVE_FUTURE_DATA.
            // It does not go down from HAVE_ENOUGH_DATA to this, which would repeat the
            // canplaythrough event for each segment.
            Some(ahead)
                if ahead.seconds >= FUTURE_DATA_THRESHOLD && old != ReadyState::HaveEnoughData =>
            {
                ReadyState::HaveFutureData
            },
            Some(ahead)
                if old >= ReadyState::HaveFutureData &&
                    (ahead.seconds >= FUTURE_DATA_THRESHOLD || (ahead.seconds > 0. && !stalled)) =>
            {
                old
            },
            // > If HTMLMediaElement's buffered contains a TimeRanges that ends at the current
            // > playback position and does not have a range covering the time immediately after the
            // > current position: Set the HTMLMediaElement's readyState attribute to
            // > HAVE_CURRENT_DATA.
            Some(_) => ReadyState::HaveCurrentData,
        };
        self.change_ready_state(cx, new);
    }

    /// The player reached the end of the media.
    pub(super) fn media_source_playback_end(&self) -> bool {
        match self.media_source.get() {
            None => true,
            // The script has appended more in the meantime.
            Some(media_source) if !media_source.is_ended() => false,
            Some(_) => {
                // The player stops with its last sample, which can be a bit before the duration, but
                // the playback only counts as ended there.
                self.current_playback_position.set(self.duration.get());
                self.official_playback_position.set(self.duration.get());
                true
            },
        }
    }
}
