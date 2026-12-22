/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::cell::Cell;
use std::sync::Arc;

use dom_struct::dom_struct;
use js::context::JSContext;
use script_bindings::reflector::reflect_dom_object;
use servo_media::player::media_source::{
    MediaSourceBackend, MediaSourceError, SourceBufferAppendMode, SourceBufferId,
};
use stylo_atoms::Atom;

use crate::dom::bindings::buffer_source::get_buffer_source_copy;
use crate::dom::bindings::codegen::Bindings::MediaSourceBinding::{
    EndOfStreamError, MediaSourceMethods,
};
use crate::dom::bindings::codegen::Bindings::SourceBufferBinding::{
    AppendMode, SourceBufferMethods,
};
use crate::dom::bindings::codegen::UnionTypes::ArrayBufferViewOrArrayBuffer;
use crate::dom::bindings::error::{Error, ErrorResult, Fallible};
use crate::dom::bindings::inheritance::Castable;
use crate::dom::bindings::num::Finite;
use crate::dom::bindings::refcounted::Trusted;
use crate::dom::bindings::reflector::DomGlobal;
use crate::dom::bindings::root::{DomRoot, MutNullableDom};
use crate::dom::bindings::str::DOMString;
use crate::dom::eventtarget::EventTarget;
use crate::dom::media::mediasource::{MediaSource, exception_for};
use crate::dom::timeranges::{TimeRanges, TimeRangesContainer};
use crate::dom::window::Window;

/// What runs while the `updating` attribute is true.
#[derive(Clone, Copy, Debug, JSTraceable, MallocSizeOf, PartialEq)]
enum Update {
    /// <https://w3c.github.io/media-source/#sourcebuffer-buffer-append>
    Append,
    /// <https://w3c.github.io/media-source/#sourcebuffer-range-removal>
    Remove,
}

/// <https://w3c.github.io/media-source/#sourcebuffer>
#[dom_struct]
pub(crate) struct SourceBuffer {
    eventtarget: EventTarget,
    /// The parent media source, until this object is removed from its `sourceBuffers`.
    media_source: MutNullableDom<MediaSource>,
    #[no_trace]
    #[ignore_malloc_size_of = "servo_media"]
    id: SourceBufferId,
    #[ignore_malloc_size_of = "servo_media"]
    #[no_trace]
    backend: Arc<dyn MediaSourceBackend>,
    /// <https://w3c.github.io/media-source/#dom-sourcebuffer-mode>
    mode: Cell<AppendMode>,
    /// <https://w3c.github.io/media-source/#dom-sourcebuffer-updating>
    update: Cell<Option<Update>>,
    /// Incremented when an update is aborted, so that its task does nothing.
    generation_id: Cell<u32>,
    /// <https://w3c.github.io/media-source/#dom-sourcebuffer-timestampoffset>
    timestamp_offset: Cell<f64>,
    /// <https://w3c.github.io/media-source/#dom-sourcebuffer-appendwindowstart>
    append_window_start: Cell<f64>,
    /// <https://w3c.github.io/media-source/#dom-sourcebuffer-appendwindowend>
    append_window_end: Cell<f64>,
}

impl SourceBuffer {
    fn new_inherited(
        media_source: &MediaSource,
        id: SourceBufferId,
        backend: Arc<dyn MediaSourceBackend>,
    ) -> SourceBuffer {
        SourceBuffer {
            eventtarget: EventTarget::new_inherited(),
            media_source: MutNullableDom::new(Some(media_source)),
            id,
            backend,
            mode: Cell::new(AppendMode::Segments),
            update: Cell::new(None),
            generation_id: Cell::new(0),
            timestamp_offset: Cell::new(0.0),
            append_window_start: Cell::new(0.0),
            append_window_end: Cell::new(f64::INFINITY),
        }
    }

    pub(crate) fn new(
        cx: &mut JSContext,
        window: &Window,
        media_source: &MediaSource,
        id: SourceBufferId,
        backend: Arc<dyn MediaSourceBackend>,
    ) -> DomRoot<SourceBuffer> {
        reflect_dom_object(
            cx,
            Box::new(SourceBuffer::new_inherited(media_source, id, backend)),
            window,
        )
    }

    fn queue_event(&self, name: &str) {
        self.global()
            .task_manager()
            .media_element_task_source()
            .queue_simple_event(self.upcast(), Atom::from(name));
    }

    pub(crate) fn is_updating(&self) -> bool {
        self.update.get().is_some()
    }

    /// > If this object has been removed from the sourceBuffers attribute of the parent media
    /// > source, then throw an InvalidStateError exception and abort these steps.
    fn parent(&self) -> Fallible<DomRoot<MediaSource>> {
        self.media_source.get().ok_or_else(|| {
            Error::InvalidState(Some("The source buffer was removed from its source".into()))
        })
    }

    /// The above, and:
    /// > If the updating attribute equals true, then throw an InvalidStateError exception and abort
    /// > these steps.
    fn parent_if_not_updating(&self) -> Fallible<DomRoot<MediaSource>> {
        let media_source = self.parent()?;
        if self.is_updating() {
            return Err(Error::InvalidState(Some(
                "The source buffer is still updating".into(),
            )));
        }
        Ok(media_source)
    }

    /// Frees the media data. After this the object is no longer in the `sourceBuffers` of its parent.
    pub(crate) fn detach(&self) {
        self.cancel_update();
        self.media_source.set(None);
        self.backend.remove_source_buffer(self.id);
    }

    fn cancel_update(&self) {
        self.generation_id
            .set(self.generation_id.get().wrapping_add(1));
        self.update.set(None);
    }

    /// If the `updating` attribute equals true, abort what is running, set the attribute to false,
    /// and queue the `abort` and `updateend` events.
    pub(crate) fn abort_update(&self) {
        if !self.is_updating() {
            return;
        }
        self.cancel_update();
        self.queue_event("abort");
        self.queue_event("updateend");
    }

    /// Set the `updating` attribute to true, queue the `updatestart` event, and then run `steps`
    /// asynchronously, unless this gets aborted.
    fn start_update<F>(&self, update: Update, steps: F)
    where
        F: FnOnce(&SourceBuffer, &mut JSContext) + Send + 'static,
    {
        self.update.set(Some(update));
        self.queue_event("updatestart");

        let this = Trusted::new(self);
        let generation_id = self.generation_id.get();
        self.global()
            .task_manager()
            .media_element_task_source()
            .queue(task!(source_buffer_update: move |cx| {
                let this = this.root();
                if generation_id != this.generation_id.get() {
                    return;
                }
                steps(&this, cx);
            }));
    }

    /// Set the `updating` attribute to false, and queue the `update` and `updateend` events.
    fn finish_update(&self) {
        self.update.set(None);
        self.queue_event("update");
        self.queue_event("updateend");
    }

    /// <https://w3c.github.io/media-source/#sourcebuffer-prepare-append>
    fn prepare_append(&self, size: usize) -> ErrorResult {
        // Step 1. If the SourceBuffer has been removed from the sourceBuffers attribute of the
        // parent media source then throw an InvalidStateError exception and abort these steps.
        // Step 2. If the updating attribute equals true, then throw an InvalidStateError exception
        // and abort these steps.
        let media_source = self.parent_if_not_updating()?;

        // Step 3. Let recent element error be determined as follows: ... true if the
        // HTMLMediaElement's error attribute is not null.
        // Step 4. If recent element error is true, then throw an InvalidStateError exception and
        // abort these steps.
        let element = media_source
            .media_element()
            .filter(|element| !element.has_media_source_error())
            .ok_or_else(|| {
                Error::InvalidState(Some("The media element is in an error state".into()))
            })?;

        // Step 5. If the readyState attribute of the parent media source is in the "ended" state
        // then set it to "open" and queue a task to fire an event named sourceopen at it.
        media_source.reopen_if_ended();

        // Step 6. Run the coded frame eviction algorithm.
        // Step 7. If the [[buffer full flag]] equals true, then throw a QuotaExceededError exception
        // and abort these steps.
        self.backend
            .evict(self.id, size, element.media_source_position())
            .map_err(exception_for)
    }

    /// <https://w3c.github.io/media-source/#sourcebuffer-buffer-append>
    fn buffer_append(&self, cx: &mut JSContext, data: &[u8]) {
        let Some(media_source) = self.media_source.get() else {
            return;
        };

        // Step 1. Run the segment parser loop algorithm.
        // Step 2. If the segment parser loop algorithm in the previous step was aborted, then abort
        // this algorithm.
        let result = self.backend.append(self.id, data);

        if self.mode.get() == AppendMode::Sequence {
            self.timestamp_offset
                .set(self.backend.timestamp_offset(self.id));
        }
        if self.backend.is_active(self.id) {
            media_source.activate(self);
        }
        if let Some(element) = media_source.media_element() {
            element.media_source_data_changed(cx);
        }

        if let Err(error) = result {
            return self.append_error(cx, &media_source, &error);
        }

        // Step 3. Set the updating attribute to false.
        // Step 4. Queue a task to fire an event named update at this SourceBuffer object.
        // Step 5. Queue a task to fire an event named updateend at this SourceBuffer object.
        self.finish_update();
    }

    /// <https://w3c.github.io/media-source/#sourcebuffer-append-error>
    fn append_error(
        &self,
        cx: &mut JSContext,
        media_source: &MediaSource,
        error: &MediaSourceError,
    ) {
        warn!("Could not append to source buffer: {error:?}");

        // Step 1. Run the reset parser state algorithm.
        self.backend.reset_parser_state(self.id);

        // Step 2. Set the updating attribute to false.
        self.update.set(None);

        // Step 3. Queue a task to fire an event named error at this SourceBuffer object.
        self.queue_event("error");

        // Step 4. Queue a task to fire an event named updateend at this SourceBuffer object.
        self.queue_event("updateend");

        // Step 5. Run the end of stream algorithm with the error parameter set to "decode".
        media_source.end_of_stream(cx, Some(EndOfStreamError::Decode));
    }

    /// The steps that the setters of `mode` and `timestampOffset` have in common.
    fn prepare_timestamp_change(&self) -> ErrorResult {
        // > If this object has been removed from the sourceBuffers attribute of the parent media
        // > source, then throw an InvalidStateError exception and abort these steps.
        // > If the updating attribute equals true, then throw an InvalidStateError exception and
        // > abort these steps.
        let media_source = self.parent_if_not_updating()?;

        // > If the readyState attribute of the parent media source is in the "ended" state then set
        // > it to "open" and queue a task to fire an event named sourceopen at it.
        media_source.reopen_if_ended();

        // > If the [[append state]] equals PARSING_MEDIA_SEGMENT, then throw an InvalidStateError
        // > and abort these steps.
        if self.backend.is_parsing_media_segment(self.id) {
            return Err(Error::InvalidState(Some(
                "The source buffer is in the middle of a media segment".into(),
            )));
        }
        Ok(())
    }

    fn update_append_window(&self) {
        self.backend.set_append_window(
            self.id,
            self.append_window_start.get()..self.append_window_end.get(),
        );
    }
}

impl SourceBufferMethods<crate::DomTypeHolder> for SourceBuffer {
    /// <https://w3c.github.io/media-source/#dom-sourcebuffer-mode>
    fn Mode(&self) -> AppendMode {
        self.mode.get()
    }

    /// <https://w3c.github.io/media-source/#dom-sourcebuffer-mode>
    fn SetMode(&self, value: AppendMode) -> ErrorResult {
        // Steps 1-6.
        // Note that the [[generate timestamps flag]] is false for all types that are supported.
        self.prepare_timestamp_change()?;

        // Step 7. If the new mode equals "sequence", then set the [[group start timestamp]] to the
        // [[group end timestamp]].
        self.backend.set_mode(
            self.id,
            match value {
                AppendMode::Segments => SourceBufferAppendMode::Segments,
                AppendMode::Sequence => SourceBufferAppendMode::Sequence,
            },
        );

        // Step 8. Update the attribute to new mode.
        self.mode.set(value);
        Ok(())
    }

    /// <https://w3c.github.io/media-source/#dom-sourcebuffer-updating>
    fn Updating(&self) -> bool {
        self.is_updating()
    }

    /// <https://w3c.github.io/media-source/#dom-sourcebuffer-buffered>
    fn GetBuffered(&self, cx: &mut JSContext) -> Fallible<DomRoot<TimeRanges>> {
        // Step 1. If this object has been removed from the sourceBuffers attribute of the parent
        // media source then throw an InvalidStateError exception and abort these steps.
        self.parent()?;

        // Steps 2-6.
        let mut buffered = TimeRangesContainer::default();
        for range in self.backend.buffered(self.id) {
            let _ = buffered.add(range.start, range.end);
        }
        Ok(TimeRanges::new(cx, self.global().as_window(), buffered))
    }

    /// <https://w3c.github.io/media-source/#dom-sourcebuffer-timestampoffset>
    fn TimestampOffset(&self) -> Finite<f64> {
        Finite::wrap(self.timestamp_offset.get())
    }

    /// <https://w3c.github.io/media-source/#dom-sourcebuffer-timestampoffset>
    fn SetTimestampOffset(&self, value: Finite<f64>) -> ErrorResult {
        // Steps 1-5.
        self.prepare_timestamp_change()?;

        // Step 6. If the mode attribute equals "sequence", then set the [[group start timestamp]] to
        // new timestamp offset.
        self.backend.set_timestamp_offset(self.id, *value);

        // Step 7. Update the attribute to new timestamp offset.
        self.timestamp_offset.set(*value);
        Ok(())
    }

    /// <https://w3c.github.io/media-source/#dom-sourcebuffer-appendwindowstart>
    fn AppendWindowStart(&self) -> Finite<f64> {
        Finite::wrap(self.append_window_start.get())
    }

    /// <https://w3c.github.io/media-source/#dom-sourcebuffer-appendwindowstart>
    fn SetAppendWindowStart(&self, value: Finite<f64>) -> ErrorResult {
        // Steps 1-2.
        self.parent_if_not_updating()?;

        // Step 3. If the new value is less than 0 or greater than or equal to appendWindowEnd then
        // throw a TypeError exception and abort these steps.
        if *value < 0.0 || *value >= self.append_window_end.get() {
            return Err(Error::Type(c"The append window is not valid".to_owned()));
        }

        // Step 4. Update the attribute to the new value.
        self.append_window_start.set(*value);
        self.update_append_window();
        Ok(())
    }

    /// <https://w3c.github.io/media-source/#dom-sourcebuffer-appendwindowend>
    fn AppendWindowEnd(&self) -> f64 {
        self.append_window_end.get()
    }

    /// <https://w3c.github.io/media-source/#dom-sourcebuffer-appendwindowend>
    fn SetAppendWindowEnd(&self, value: f64) -> ErrorResult {
        // Steps 1-2.
        self.parent_if_not_updating()?;

        // Step 3. If the new value equals NaN, then throw a TypeError and abort these steps.
        // Step 4. If the new value is less than or equal to appendWindowStart then throw a TypeError
        // exception and abort these steps.
        if value.is_nan() || value <= self.append_window_start.get() {
            return Err(Error::Type(c"The append window is not valid".to_owned()));
        }

        // Step 5. Update the attribute to the new value.
        self.append_window_end.set(value);
        self.update_append_window();
        Ok(())
    }

    // https://w3c.github.io/media-source/#dom-sourcebuffer-onupdatestart
    event_handler!(updatestart, GetOnupdatestart, SetOnupdatestart);

    // https://w3c.github.io/media-source/#dom-sourcebuffer-onupdate
    event_handler!(update, GetOnupdate, SetOnupdate);

    // https://w3c.github.io/media-source/#dom-sourcebuffer-onupdateend
    event_handler!(updateend, GetOnupdateend, SetOnupdateend);

    // https://w3c.github.io/media-source/#dom-sourcebuffer-onerror
    event_handler!(error, GetOnerror, SetOnerror);

    // https://w3c.github.io/media-source/#dom-sourcebuffer-onabort
    event_handler!(abort, GetOnabort, SetOnabort);

    /// <https://w3c.github.io/media-source/#dom-sourcebuffer-appendbuffer>
    fn AppendBuffer(&self, data: ArrayBufferViewOrArrayBuffer) -> ErrorResult {
        // Step 1. Run the prepare append algorithm.
        // The state is checked before the data is copied, which can be large.
        self.parent_if_not_updating()?;
        let data = get_buffer_source_copy((&data).into());
        self.prepare_append(data.len())?;

        // Step 2. Add data to the end of the [[input buffer]].
        // Step 3. Set the updating attribute to true.
        // Step 4. Queue a task to fire an event named updatestart at this SourceBuffer object.
        // Step 5. Asynchronously run the buffer append algorithm.
        self.start_update(Update::Append, move |this, cx| {
            this.buffer_append(cx, &data);
        });
        Ok(())
    }

    /// <https://w3c.github.io/media-source/#dom-sourcebuffer-abort>
    fn Abort(&self) -> ErrorResult {
        // Step 1. If this object has been removed from the sourceBuffers attribute of the parent
        // media source then throw an InvalidStateError exception and abort these steps.
        let media_source = self.parent()?;

        // Step 2. If the readyState attribute of the parent media source is not in the "open" state
        // then throw an InvalidStateError exception and abort these steps.
        // Step 3. If the range removal algorithm is running, then throw an InvalidStateError
        // exception and abort these steps.
        if !media_source.is_open() || self.update.get() == Some(Update::Remove) {
            return Err(Error::InvalidState(None));
        }

        // Step 4. If the updating attribute equals true, then run the following steps:
        // Step 4.1. Abort the buffer append algorithm if it is running.
        // Step 4.2. Set the updating attribute to false.
        // Step 4.3. Queue a task to fire an event named abort at this SourceBuffer object.
        // Step 4.4. Queue a task to fire an event named updateend at this SourceBuffer object.
        self.abort_update();

        // Step 5. Run the reset parser state algorithm.
        self.backend.reset_parser_state(self.id);

        // Step 6. Set appendWindowStart to the presentation start time.
        // Step 7. Set appendWindowEnd to positive Infinity.
        self.append_window_start.set(0.0);
        self.append_window_end.set(f64::INFINITY);
        self.update_append_window();
        Ok(())
    }

    /// <https://w3c.github.io/media-source/#dom-sourcebuffer-changetype>
    fn ChangeType(&self, type_: DOMString) -> ErrorResult {
        // Step 1. If type is an empty string then throw a TypeError exception and abort these steps.
        if type_.is_empty() {
            return Err(Error::Type(c"The type must not be empty".to_owned()));
        }

        // Steps 2-3.
        let media_source = self.parent_if_not_updating()?;

        // Step 4. If type contains a MIME type that is not supported or contains a MIME type that is
        // not supported with the types specified for the other SourceBuffer objects in the
        // sourceBuffers attribute of the parent media source, then throw a NotSupportedError
        // exception and abort these steps.
        if !MediaSource::is_type_supported(&type_.str()) {
            return Err(exception_for(MediaSourceError::NotSupported));
        }

        // Step 5. If the readyState attribute of the parent media source is in the "ended" state
        // then set it to "open" and queue a task to fire an event named sourceopen at it.
        media_source.reopen_if_ended();

        // Step 6. Run the reset parser state algorithm.
        // Steps 7-8. Update the [[generate timestamps flag]], and the mode if it is true.
        // Step 9. Set the [[pending initialization segment for changeType flag]] to true.
        self.backend
            .change_type(self.id, &type_.str())
            .map_err(exception_for)
    }

    /// <https://w3c.github.io/media-source/#dom-sourcebuffer-remove>
    fn Remove(&self, start: Finite<f64>, end: f64) -> ErrorResult {
        // Steps 1-2.
        let media_source = self.parent_if_not_updating()?;

        // Step 3. If duration equals NaN, then throw a TypeError exception and abort these steps.
        // Step 4. If start is negative or greater than duration, then throw a TypeError exception
        // and abort these steps.
        // Step 5. If end is less than or equal to start or end equals NaN, then throw a TypeError
        // exception and abort these steps.
        let duration = media_source.Duration();
        if duration.is_nan() ||
            *start < 0.0 ||
            *start > duration ||
            end.is_nan() ||
            end <= *start
        {
            return Err(Error::Type(c"The range is not valid".to_owned()));
        }

        // Step 6. If the readyState attribute of the parent media source is in the "ended" state
        // then set it to "open" and queue a task to fire an event named sourceopen at it.
        media_source.reopen_if_ended();

        // Step 7. Run the range removal algorithm with start and end as the start and end of the
        // removal range.
        // <https://w3c.github.io/media-source/#sourcebuffer-range-removal>
        // Step 7.1. Let start equal the starting presentation timestamp for the removal range.
        // Step 7.2. Let end equal the end presentation timestamp for the removal range.
        // Step 7.3. Set the updating attribute to true.
        // Step 7.4. Queue a task to fire an event named updatestart at this SourceBuffer object.
        // Step 7.5. Return control to the caller and run the rest of the steps asynchronously.
        let range = *start..end;
        self.start_update(Update::Remove, move |this, cx| {
            // Step 7.6. Run the coded frame removal algorithm with start and end as the start and
            // end of the removal range.
            this.backend.remove(this.id, range);
            if let Some(element) = this
                .media_source
                .get()
                .and_then(|media_source| media_source.media_element())
            {
                element.media_source_data_changed(cx);
            }

            // Step 7.7. Set the updating attribute to false.
            // Step 7.8. Queue a task to fire an event named update at this SourceBuffer object.
            // Step 7.9. Queue a task to fire an event named updateend at this SourceBuffer object.
            this.finish_update();
        });
        Ok(())
    }
}
