/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::cell::Cell;
use std::ops::Range;
use std::sync::Arc;

use dom_struct::dom_struct;
use js::context::JSContext;
use js::rust::HandleObject;
use net_traits::blob_url_store::parse_blob_url;
use script_bindings::cell::DomRefCell;
use script_bindings::reflector::reflect_dom_object_with_proto;
use servo_media::player::media_source::{
    BufferedAhead, MediaSourceBackend, MediaSourceEndOfStreamError, MediaSourceError,
};
use servo_media::player::metadata::Metadata;
use servo_media::{ServoMedia, SupportsMediaType};
use servo_url::ServoUrl;
use stylo_atoms::Atom;
use uuid::Uuid;

use crate::dom::bindings::codegen::Bindings::MediaSourceBinding::{
    EndOfStreamError, MediaSourceMethods, MediaSourceReadyState,
};
use crate::dom::bindings::error::{Error, ErrorResult, Fallible};
use crate::dom::bindings::inheritance::Castable;
use crate::dom::bindings::num::Finite;
use crate::dom::bindings::reflector::DomGlobal;
use crate::dom::bindings::root::{Dom, DomRoot, MutNullableDom};
use crate::dom::bindings::str::DOMString;
use crate::dom::eventtarget::EventTarget;
use crate::dom::html::htmlmediaelement::HTMLMediaElement;
use crate::dom::media::sourcebuffer::SourceBuffer;
use crate::dom::media::sourcebufferlist::SourceBufferList;
use crate::dom::window::Window;

/// <https://w3c.github.io/media-source/#mediasource>
#[dom_struct]
pub(crate) struct MediaSource {
    eventtarget: EventTarget,
    /// <https://w3c.github.io/media-source/#dom-mediasource-sourcebuffers>
    source_buffers: Dom<SourceBufferList>,
    /// <https://w3c.github.io/media-source/#dom-mediasource-activesourcebuffers>
    active_source_buffers: Dom<SourceBufferList>,
    /// <https://w3c.github.io/media-source/#dom-mediasource-readystate>
    ready_state: Cell<MediaSourceReadyState>,
    /// <https://w3c.github.io/media-source/#dfn-live-seekable-range>
    live_seekable_range: Cell<Option<(f64, f64)>>,
    /// The media element that this object is attached to.
    media_element: MutNullableDom<HTMLMediaElement>,
    /// Where the player of the media element takes its data from. Set while this object is attached.
    #[ignore_malloc_size_of = "servo_media"]
    #[no_trace]
    backend: DomRefCell<Option<Arc<dyn MediaSourceBackend>>>,
}

impl MediaSource {
    fn new_inherited(
        source_buffers: &SourceBufferList,
        active_source_buffers: &SourceBufferList,
    ) -> MediaSource {
        MediaSource {
            eventtarget: EventTarget::new_inherited(),
            source_buffers: Dom::from_ref(source_buffers),
            active_source_buffers: Dom::from_ref(active_source_buffers),
            ready_state: Cell::new(MediaSourceReadyState::Closed),
            live_seekable_range: Default::default(),
            media_element: Default::default(),
            backend: Default::default(),
        }
    }

    fn new(
        cx: &mut JSContext,
        window: &Window,
        proto: Option<HandleObject>,
    ) -> DomRoot<MediaSource> {
        let source_buffers = SourceBufferList::new(cx, window);
        let active_source_buffers = SourceBufferList::new(cx, window);
        reflect_dom_object_with_proto(
            cx,
            Box::new(MediaSource::new_inherited(
                &source_buffers,
                &active_source_buffers,
            )),
            window,
            proto,
        )
    }

    fn queue_event(&self, name: &str) {
        self.global()
            .task_manager()
            .media_element_task_source()
            .queue_simple_event(self.upcast(), Atom::from(name));
    }

    pub(crate) fn media_element(&self) -> Option<DomRoot<HTMLMediaElement>> {
        self.media_element.get()
    }

    /// Clones the handle, so that no borrow is held while the backend or the media element works.
    fn backend(&self) -> Option<Arc<dyn MediaSourceBackend>> {
        self.backend.borrow().clone()
    }

    pub(crate) fn is_closed(&self) -> bool {
        self.ready_state.get() == MediaSourceReadyState::Closed
    }

    pub(crate) fn is_open(&self) -> bool {
        self.ready_state.get() == MediaSourceReadyState::Open
    }

    pub(crate) fn is_ended(&self) -> bool {
        self.ready_state.get() == MediaSourceReadyState::Ended
    }

    /// <https://w3c.github.io/media-source/#mediasource-attach>
    ///
    /// The caller checks that the `readyState` is "closed".
    pub(crate) fn attach(&self, element: &HTMLMediaElement, backend: Arc<dyn MediaSourceBackend>) {
        self.media_element.set(Some(element));
        *self.backend.borrow_mut() = Some(backend);
        self.live_seekable_range.set(None);

        // > Set the readyState attribute to "open".
        self.ready_state.set(MediaSourceReadyState::Open);

        // > Queue a task to fire an event named sourceopen at the MediaSource.
        self.queue_event("sourceopen");
    }

    /// <https://w3c.github.io/media-source/#mediasource-detach>
    pub(crate) fn detach(&self) {
        // Step 3. Set the readyState attribute to "closed".
        self.ready_state.set(MediaSourceReadyState::Closed);

        // Step 4. Update duration to NaN.
        // Done by dropping the backend.

        // Step 5. Remove all the SourceBuffer objects from activeSourceBuffers.
        // Step 6. Queue a task to fire an event named removesourcebuffer at activeSourceBuffers.
        self.active_source_buffers.clear();

        // Step 7. Remove all the SourceBuffer objects from sourceBuffers.
        // Step 8. Queue a task to fire an event named removesourcebuffer at sourceBuffers.
        for source_buffer in self.source_buffers.iter() {
            source_buffer.detach();
        }
        self.source_buffers.clear();

        // Step 9. Queue a task to fire an event named sourceclose at the MediaSource.
        self.queue_event("sourceclose");

        self.media_element.set(None);
        if let Some(backend) = self.backend.borrow_mut().take() {
            backend.close();
        }
    }

    /// > If the readyState attribute of the parent media source is in the "ended" state, then set it
    /// > to "open" and queue a task to fire an event named sourceopen at the parent media source.
    pub(crate) fn reopen_if_ended(&self) {
        if !self.is_ended() {
            return;
        }
        self.ready_state.set(MediaSourceReadyState::Open);
        if let Some(backend) = self.backend() {
            backend.reopen();
        }
        self.queue_event("sourceopen");
    }

    /// <https://w3c.github.io/media-source/#end-of-stream-algorithm>
    pub(crate) fn end_of_stream(&self, cx: &mut JSContext, error: Option<EndOfStreamError>) {
        // Step 1. Change the readyState attribute value to "ended".
        self.ready_state.set(MediaSourceReadyState::Ended);

        // Step 2. Queue a task to fire an event named sourceended at the MediaSource.
        self.queue_event("sourceended");

        // Step 3.
        // => "If error is not set"
        // Step 3.1. Run the duration change algorithm with new duration set to the largest track
        // buffer ranges end time across all the track buffers across all SourceBuffer objects in
        // sourceBuffers.
        // Step 3.2. Notify the media element that it now has all of the media data.
        if let Some(backend) = self.backend() {
            backend.end_of_stream(error.map(|error| match error {
                EndOfStreamError::Network => MediaSourceEndOfStreamError::Network,
                EndOfStreamError::Decode => MediaSourceEndOfStreamError::Decode,
            }));
        }
        let Some(element) = self.media_element() else {
            return;
        };
        match error {
            None => element.media_source_data_changed(cx),
            // => "If error is set to "network""
            // => "If error is set to "decode""
            Some(error) => element.media_source_failed(cx, error),
        }
    }

    /// <https://w3c.github.io/media-source/#mediasource-type-is-supported>
    pub(crate) fn is_type_supported(type_: &str) -> bool {
        // Step 1. If type is an empty string, then return false.
        // Step 2. If type does not contain a valid MIME type string, then return false.
        // Step 3. If type contains a media type or media subtype that the MediaSource does not
        // support, then return false.
        let essence = type_.split(';').next().unwrap_or_default().trim();
        if !["video/mp4", "audio/mp4", "video/webm", "audio/webm"]
            .iter()
            .any(|supported| supported.eq_ignore_ascii_case(essence))
        {
            return false;
        }

        // Step 4. If type contains a codec that the MediaSource does not support, then return false.
        // Step 5. If the MediaSource does not support the specified combination of media type,
        // media subtype, and codecs then return false.
        // Step 6. Return true.
        // The backend answers "maybe" to a codec that it decodes too slowly. Scripts ask this to
        // choose between several formats, so they should take another one.
        match ServoMedia::get().can_play_type(type_) {
            SupportsMediaType::Probably => true,
            SupportsMediaType::Maybe => !type_.to_ascii_lowercase().contains("codecs"),
            SupportsMediaType::No => false,
        }
    }

    /// <https://w3c.github.io/media-source/#sourcebuffer-init-segment-received>
    ///
    /// The step that adds the source buffer to `activeSourceBuffers`.
    pub(crate) fn activate(&self, source_buffer: &SourceBuffer) {
        if self.active_source_buffers.contains(source_buffer) {
            return;
        }
        // > activeSourceBuffers has the same order as sourceBuffers.
        let index = self
            .source_buffers
            .iter()
            .take_while(|other| &**other != source_buffer)
            .filter(|other| self.active_source_buffers.contains(other))
            .count();
        self.active_source_buffers.insert(index, source_buffer);
    }

    /// What the playback can use from the given position on.
    pub(crate) fn buffered_ahead(&self, position: f64) -> Option<BufferedAhead> {
        self.backend()?.buffered_ahead(position)
    }

    pub(crate) fn metadata(&self) -> Option<Metadata> {
        self.backend()?.metadata()
    }

    /// <https://w3c.github.io/media-source/#htmlmediaelement-extensions-buffered>
    pub(crate) fn buffered(&self) -> Vec<Range<f64>> {
        self.backend()
            .map(|backend| backend.buffered_by_all())
            .unwrap_or_default()
    }

    /// <https://w3c.github.io/media-source/#htmlmediaelement-extensions-seekable>
    pub(crate) fn seekable(&self) -> Option<Range<f64>> {
        let duration = self.Duration();

        // => "If duration equals NaN"
        // > Return an empty TimeRanges object.
        if duration.is_nan() {
            return None;
        }

        // => "If duration equals positive Infinity"
        if duration.is_infinite() {
            let buffered = self.buffered();
            let buffered_end = buffered.last().map(|range| range.end);
            return match self.live_seekable_range.get() {
                // > If live seekable range is not empty, let union ranges be the union of live
                // > seekable range and the buffered attribute, and return a single range with a
                // > start time equal to the earliest start time in union ranges and an end time
                // > equal to the highest end time in union ranges.
                Some((start, end)) => {
                    let buffered_start = buffered.first().map_or(start, |range| range.start);
                    Some(start.min(buffered_start)..end.max(buffered_end.unwrap_or(end)))
                },
                // > If the buffered attribute returns an empty TimeRanges object, then return an
                // > empty TimeRanges object.
                // > Return a single range with a start time of 0 and an end time equal to the
                // > highest end time reported by the buffered attribute.
                None => buffered_end.map(|end| 0.0..end),
            };
        }

        // => "Otherwise"
        // > Return a single range with a start time of 0 and an end time equal to duration.
        Some(0.0..duration)
    }

    fn is_any_source_buffer_updating(&self) -> bool {
        self.source_buffers
            .iter()
            .any(|source_buffer| source_buffer.is_updating())
    }
}

/// Turn an error of the backend into the exception for scripts.
pub(crate) fn exception_for(error: MediaSourceError) -> Error {
    match error {
        MediaSourceError::NotSupported => {
            Error::NotSupported(Some("The media type is not supported".into()))
        },
        MediaSourceError::QuotaExceeded => Error::QuotaExceeded {
            quota: None,
            requested: None,
        },
        MediaSourceError::InvalidState => Error::InvalidState(None),
        MediaSourceError::Append(message) => Error::Operation(Some(message)),
    }
}

impl MediaSourceMethods<crate::DomTypeHolder> for MediaSource {
    /// <https://w3c.github.io/media-source/#dom-mediasource-constructor>
    fn Constructor(
        cx: &mut JSContext,
        window: &Window,
        proto: Option<HandleObject>,
    ) -> Fallible<DomRoot<MediaSource>> {
        Ok(MediaSource::new(cx, window, proto))
    }

    /// <https://w3c.github.io/media-source/#dom-mediasource-istypesupported>
    fn IsTypeSupported(_: &Window, type_: DOMString) -> bool {
        MediaSource::is_type_supported(&type_.str())
    }

    /// <https://w3c.github.io/media-source/#dom-mediasource-sourcebuffers>
    fn SourceBuffers(&self) -> DomRoot<SourceBufferList> {
        self.source_buffers.as_rooted()
    }

    /// <https://w3c.github.io/media-source/#dom-mediasource-activesourcebuffers>
    fn ActiveSourceBuffers(&self) -> DomRoot<SourceBufferList> {
        self.active_source_buffers.as_rooted()
    }

    /// <https://w3c.github.io/media-source/#dom-mediasource-readystate>
    fn ReadyState(&self) -> MediaSourceReadyState {
        self.ready_state.get()
    }

    /// <https://w3c.github.io/media-source/#dom-mediasource-duration>
    fn Duration(&self) -> f64 {
        // > If the readyState attribute is "closed" then return NaN and abort these steps.
        self.backend()
            .map_or(f64::NAN, |backend| backend.duration())
    }

    /// <https://w3c.github.io/media-source/#dom-mediasource-duration>
    fn SetDuration(&self, value: f64) -> ErrorResult {
        // Step 1. If the value being set is negative or NaN then throw a TypeError exception and
        // abort these steps.
        if value.is_nan() || value < 0.0 {
            return Err(Error::Type(c"The duration must not be negative".to_owned()));
        }

        // Step 2. If the readyState attribute is not "open" then throw an InvalidStateError
        // exception and abort these steps.
        // Step 3. If the updating attribute equals true on any SourceBuffer in sourceBuffers, then
        // throw an InvalidStateError exception and abort these steps.
        if !self.is_open() || self.is_any_source_buffer_updating() {
            return Err(Error::InvalidState(None));
        }
        let Some(backend) = self.backend() else {
            return Err(Error::InvalidState(None));
        };

        // Step 4. Run the duration change algorithm with new duration set to the value being
        // assigned to this attribute.
        backend.set_duration(value).map_err(exception_for)?;
        if let Some(element) = self.media_element() {
            element.media_source_duration_changed();
        }
        Ok(())
    }

    // https://w3c.github.io/media-source/#dom-mediasource-onsourceopen
    event_handler!(sourceopen, GetOnsourceopen, SetOnsourceopen);

    // https://w3c.github.io/media-source/#dom-mediasource-onsourceended
    event_handler!(sourceended, GetOnsourceended, SetOnsourceended);

    // https://w3c.github.io/media-source/#dom-mediasource-onsourceclose
    event_handler!(sourceclose, GetOnsourceclose, SetOnsourceclose);

    /// <https://w3c.github.io/media-source/#dom-mediasource-addsourcebuffer>
    fn AddSourceBuffer(
        &self,
        cx: &mut JSContext,
        type_: DOMString,
    ) -> Fallible<DomRoot<SourceBuffer>> {
        // Step 1. If type is an empty string then throw a TypeError exception and abort these steps.
        if type_.is_empty() {
            return Err(Error::Type(c"The type must not be empty".to_owned()));
        }

        // Step 2. If type contains a MIME type that is not supported or contains a MIME type that
        // is not supported with the types specified for the other SourceBuffer objects in
        // sourceBuffers, then throw a NotSupportedError exception and abort these steps.
        if !MediaSource::is_type_supported(&type_.str()) {
            return Err(exception_for(MediaSourceError::NotSupported));
        }

        // Step 3. If the user agent can't handle any more SourceBuffer objects or if creating a
        // SourceBuffer based on type would result in an unsupported SourceBuffer configuration,
        // then throw a QuotaExceededError exception and abort these steps.
        // Note that the tracks of the player are fixed once the metadata is known.
        let element = self.media_element();
        if element.is_some_and(|element| element.has_media_source_metadata()) {
            return Err(exception_for(MediaSourceError::QuotaExceeded));
        }

        // Step 4. If the readyState attribute is not in the "open" state then throw an
        // InvalidStateError exception and abort these steps.
        let backend = self
            .backend()
            .filter(|_| self.is_open())
            .ok_or(Error::InvalidState(None))?;

        // Step 5. Let buffer be a new instance of a ManagedSourceBuffer if this is a
        // ManagedMediaSource, or a SourceBuffer otherwise, with their respective associated
        // resources.
        // Step 6. Set buffer's [[generate timestamps flag]] to the value in the "Generate Timestamps
        // Flag" column of the Media Source Extensions Byte Stream Format Registry entry that is
        // associated with type.
        // Step 7. If buffer's [[generate timestamps flag]] is true, set buffer's mode to "sequence".
        // Otherwise, set buffer's mode to "segments".
        // Note that the flag is false for all types that are supported.
        let id = backend
            .add_source_buffer(&type_.str())
            .map_err(exception_for)?;
        let buffer = SourceBuffer::new(cx, self.global().as_window(), self, id, backend);

        // Step 8. Append buffer to this's sourceBuffers.
        // Step 9. Queue a task to fire an event named addsourcebuffer at this's sourceBuffers.
        self.source_buffers
            .insert(self.source_buffers.len(), &buffer);

        // Step 10. Return buffer.
        Ok(buffer)
    }

    /// <https://w3c.github.io/media-source/#dom-mediasource-removesourcebuffer>
    fn RemoveSourceBuffer(&self, source_buffer: &SourceBuffer) -> ErrorResult {
        // Step 1. If sourceBuffer specifies an object that is not in sourceBuffers then throw a
        // NotFoundError exception and abort these steps.
        if !self.source_buffers.contains(source_buffer) {
            return Err(Error::NotFound(None));
        }

        // Step 2. If the sourceBuffer.updating attribute equals true, then run the following steps:
        // Step 2.1. Abort the buffer append algorithm if it is running.
        // Step 2.2. Set the sourceBuffer.updating attribute to false.
        // Step 2.3. Queue a task to fire an event named abort at sourceBuffer.
        // Step 2.4. Queue a task to fire an event named updateend at sourceBuffer.
        source_buffer.abort_update();

        // TODO Steps 3-8. Remove the tracks from the lists of the media element.

        // Step 9. If sourceBuffer is in activeSourceBuffers, then remove sourceBuffer from
        // activeSourceBuffers and queue a task to fire an event named removesourcebuffer at the
        // SourceBufferList returned by activeSourceBuffers.
        self.active_source_buffers.remove(source_buffer);

        // Step 10. Remove sourceBuffer from sourceBuffers and queue a task to fire an event named
        // removesourcebuffer at the SourceBufferList returned by sourceBuffers.
        self.source_buffers.remove(source_buffer);

        // Step 11. Destroy all resources for sourceBuffer.
        source_buffer.detach();

        // What is buffered in all of the rest can be more than before.
        if let Some(element) = self.media_element() {
            element.queue_media_source_data_changed();
        }
        Ok(())
    }

    /// <https://w3c.github.io/media-source/#dom-mediasource-endofstream>
    fn EndOfStream(&self, cx: &mut JSContext, error: Option<EndOfStreamError>) -> ErrorResult {
        // Step 1. If the readyState attribute is not in the "open" state then throw an
        // InvalidStateError exception and abort these steps.
        // Step 2. If the updating attribute equals true on any SourceBuffer in sourceBuffers, then
        // throw an InvalidStateError exception and abort these steps.
        if !self.is_open() || self.is_any_source_buffer_updating() {
            return Err(Error::InvalidState(None));
        }

        // Step 3. Run the end of stream algorithm with the error parameter set to error.
        self.end_of_stream(cx, error);
        Ok(())
    }

    /// <https://w3c.github.io/media-source/#dom-mediasource-setliveseekablerange>
    fn SetLiveSeekableRange(&self, start: Finite<f64>, end: Finite<f64>) -> ErrorResult {
        // Step 1. If the readyState attribute is not "open" then throw an InvalidStateError
        // exception and abort these steps.
        if !self.is_open() {
            return Err(Error::InvalidState(None));
        }

        // Step 2. If start is negative or greater than end, then throw a TypeError exception and
        // abort these steps.
        if *start < 0.0 || *start > *end {
            return Err(Error::Type(c"The range is not valid".to_owned()));
        }

        // Step 3. Set live seekable range to be a new normalized TimeRanges object containing a
        // single range whose start position is start and end position is end.
        self.live_seekable_range.set(Some((*start, *end)));
        Ok(())
    }

    /// <https://w3c.github.io/media-source/#dom-mediasource-clearliveseekablerange>
    fn ClearLiveSeekableRange(&self) -> ErrorResult {
        // Step 1. If the readyState attribute is not "open" then throw an InvalidStateError
        // exception and abort these steps.
        if !self.is_open() {
            return Err(Error::InvalidState(None));
        }

        // Step 2. If live seekable range contains a range, then set live seekable range to be a new
        // empty TimeRanges object.
        self.live_seekable_range.set(None);
        Ok(())
    }
}

#[derive(JSTraceable, MallocSizeOf)]
#[cfg_attr(crown, crown::unrooted_must_root_lint::must_root)]
struct MediaSourceUrl {
    /// The identifier in the URL.
    id: String,
    media_source: Dom<MediaSource>,
}

/// The `MediaSource` objects in the [blob URL store][store] of one `Window`. The blobs are in the
/// network process, but these objects can only be used by the script thread.
///
/// [store]: https://w3c.github.io/FileAPI/#BlobURLStore
#[derive(Default, JSTraceable, MallocSizeOf)]
pub(crate) struct MediaSourceUrlStore {
    entries: DomRefCell<Vec<MediaSourceUrl>>,
}

impl MediaSourceUrlStore {
    pub(crate) fn add(&self, media_source: &MediaSource) -> Uuid {
        let id = Uuid::new_v4();
        self.entries.borrow_mut().push(MediaSourceUrl {
            id: id.to_string(),
            media_source: Dom::from_ref(media_source),
        });
        id
    }

    pub(crate) fn get(&self, url: &ServoUrl) -> Option<DomRoot<MediaSource>> {
        if url.scheme() != "blob" {
            return None;
        }
        let id = parse_blob_url(url).ok()?.to_string();
        self.entries
            .borrow()
            .iter()
            .find(|entry| entry.id == id)
            .map(|entry| entry.media_source.as_rooted())
    }

    /// Returns whether the store had this entry.
    pub(crate) fn remove(&self, id: &Uuid) -> bool {
        let id = id.to_string();
        let mut entries = self.entries.borrow_mut();
        let length = entries.len();
        entries.retain(|entry| entry.id != id);
        entries.len() != length
    }
}
