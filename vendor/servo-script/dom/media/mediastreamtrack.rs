/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, Weak};

use dom_struct::dom_struct;
use js::context::JSContext;
use js::realm::CurrentRealm;
use script_bindings::cell::DomRefCell;
use script_bindings::domstring::TracedDOMString;
use script_bindings::num::Finite;
use script_bindings::reflector::reflect_dom_object;
use rustyweb_media::call::Call;
use rustyweb_media::live::questions;
use servo_base::id::PipelineId;
use servo_media::streams::capture::MediaTrackConstraintSet;
use servo_media::streams::live::LiveStream;
use servo_media::streams::registry::{
    MediaStreamId, get_stream, register_stream, unregister_stream,
};
use servo_media::streams::{MediaStream, MediaStreamType, StreamSettings};
use stylo_atoms::Atom;

use crate::dom::bindings::codegen::Bindings::MediaDevicesBinding::MediaTrackConstraints;
use crate::dom::bindings::codegen::Bindings::MediaStreamTrackBinding::{
    MediaStreamTrackMethods, MediaStreamTrackState, MediaTrackSettings,
};
use crate::dom::bindings::inheritance::Castable;
use crate::dom::bindings::refcounted::Trusted;
use crate::dom::bindings::reflector::DomGlobal;
use crate::dom::bindings::root::DomRoot;
use crate::dom::bindings::str::DOMString;
use crate::dom::eventtarget::EventTarget;
use crate::dom::globalscope::GlobalScope;
use crate::dom::media::mediadevices::{Wish, constraints_for_page};
use crate::dom::media::overconstrainederror::OverconstrainedError;
use crate::dom::promise::{Promise, RootedPromise};

/// The streams and calls of a page, so that they stop when the user leaves it. The page itself can stay in memory for
/// a quick way back.
#[derive(Default)]
struct PageStreams {
    /// Since the user opened the page, or came back to it.
    visit: questions::Visit,
    ids: Vec<MediaStreamId>,
    calls: Vec<Weak<Call>>,
    /// Whether the user let this page use a camera or a microphone.
    has_devices: bool,
}

static PAGES: LazyLock<Mutex<HashMap<PipelineId, PageStreams>>> = LazyLock::new(Mutex::default);

/// Something of a page that asked for a device. It is no longer valid when the user left the page since.
#[derive(Clone)]
pub(crate) struct Visit {
    page: PipelineId,
    now: questions::Visit,
}

impl Visit {
    pub(crate) fn new(page: PipelineId) -> Self {
        let mut pages = PAGES.lock().unwrap();
        Self {
            page,
            now: pages.entry(page).or_default().visit.clone(),
        }
    }

    pub(crate) fn is_over(&self) -> bool {
        self.now.is_over()
    }

    /// For the browser, which asks the user.
    pub(crate) fn shared(&self) -> questions::Visit {
        self.now.clone()
    }

    /// Stops the stream when the user leaves the page, or right now if that has already happened.
    pub(crate) fn add(&self, id: MediaStreamId) {
        let mut pages = PAGES.lock().unwrap();
        match pages.get_mut(&self.page) {
            Some(page) if !self.is_over() => {
                page.ids.push(id);
                page.has_devices = true;
            },
            _ => {
                drop(pages);
                stop(&id);
            },
        }
    }
}

fn stop(id: &MediaStreamId) {
    if let Some(stream) = get_stream(id) {
        stream.lock().unwrap().stop();
    }
}

/// Every call has threads, so pages must not start them without end. The first is for one page, the second for all.
const MOST_CALLS: usize = 200;
const MOST_CALLS_OF_ALL: usize = 400;

/// Makes a call that ends when the user leaves the page, unless there are too many already.
pub(crate) fn add_call(
    page: PipelineId,
    make: impl FnOnce() -> std::io::Result<Call>,
) -> Result<Arc<Call>, String> {
    let goes_on = |call: &Weak<Call>| call.upgrade().is_some_and(|call| !call.is_closed());
    let mut pages = PAGES.lock().unwrap();
    for streams in pages.values_mut() {
        streams.calls.retain(goes_on);
    }
    let all: usize = pages.values().map(|streams| streams.calls.len()).sum();
    let calls = &mut pages.entry(page).or_default().calls;
    if calls.len() >= MOST_CALLS {
        return Err("This page has too many calls.".into());
    }
    if all >= MOST_CALLS_OF_ALL {
        return Err("The browser has too many calls.".into());
    }
    let call = make().map_err(|error| format!("The system cannot start a call: {error}"))?;
    let call = Arc::new(call);
    calls.push(Arc::downgrade(&call));
    Ok(call)
}

/// Whether the page has, or had, a camera or a microphone.
pub(crate) fn has_devices(page: PipelineId) -> bool {
    let pages = PAGES.lock().unwrap();
    pages.get(&page).is_some_and(|page| page.has_devices)
}

/// Stops the cameras, microphones and calls of a page, because the user left it.
pub(crate) fn stop_streams_of_page(page: PipelineId, is_gone: bool) {
    let mut pages = PAGES.lock().unwrap();
    let Some(streams) = pages.get_mut(&page) else {
        return;
    };
    let visit = std::mem::take(&mut streams.visit);
    let ids = std::mem::take(&mut streams.ids);
    let calls = std::mem::take(&mut streams.calls);
    if is_gone {
        pages.remove(&page);
    }
    // Before another thread can add a stream to it.
    visit.end();
    drop(pages);
    ids.iter().for_each(stop);
    for call in calls.iter().filter_map(Weak::upgrade) {
        call.abandon();
    }
}

/// Lets go of the stream together with the object of the page.
#[derive(JSTraceable, MallocSizeOf)]
struct DroppableStream {
    #[no_trace]
    id: MediaStreamId,
    #[no_trace]
    page: PipelineId,
}

impl Drop for DroppableStream {
    fn drop(&mut self) {
        unregister_stream(&self.id);
        if let Ok(mut pages) = PAGES.lock() &&
            let Some(page) = pages.get_mut(&self.page)
        {
            page.ids.retain(|id| *id != self.id);
        }
    }
}

#[dom_struct]
pub(crate) struct MediaStreamTrack {
    eventtarget: EventTarget,
    #[no_trace]
    ty: MediaStreamType,
    stream: DroppableStream,
    /// Whether the page is told when the device goes away.
    is_captured: bool,
    is_enabled: Cell<bool>,
    is_stopped: Cell<bool>,
    /// Whether nothing comes from the other side of a call at the moment.
    is_muted: Cell<bool>,
    device_id: TracedDOMString,
    #[ignore_malloc_size_of = "small"]
    #[no_trace]
    constraints: DomRefCell<MediaTrackConstraintSet>,
}

impl MediaStreamTrack {
    fn create(
        cx: &mut JSContext,
        global: &GlobalScope,
        id: MediaStreamId,
        ty: MediaStreamType,
        captured: Option<(DOMString, MediaTrackConstraintSet)>,
    ) -> DomRoot<MediaStreamTrack> {
        let is_captured = captured.is_some();
        let (device_id, constraints) = captured.unwrap_or_default();
        let is_enabled = get_stream(&id).is_none_or(|stream| stream.lock().unwrap().is_enabled());
        let track = MediaStreamTrack {
            eventtarget: EventTarget::new_inherited(),
            ty,
            stream: DroppableStream {
                id,
                page: global.pipeline_id(),
            },
            is_captured,
            is_enabled: Cell::new(is_enabled),
            is_stopped: Cell::new(false),
            is_muted: Cell::new(false),
            device_id: device_id.traced(),
            constraints: DomRefCell::new(constraints),
        };
        reflect_dom_object(cx, Box::new(track), global)
    }

    pub(crate) fn new(
        cx: &mut JSContext,
        global: &GlobalScope,
        id: MediaStreamId,
        ty: MediaStreamType,
    ) -> DomRoot<MediaStreamTrack> {
        Self::create(cx, global, id, ty, None)
    }

    /// A track of a camera or a microphone.
    pub(crate) fn new_captured(
        cx: &mut JSContext,
        global: &GlobalScope,
        id: MediaStreamId,
        ty: MediaStreamType,
        device_id: DOMString,
        constraints: MediaTrackConstraintSet,
    ) -> DomRoot<MediaStreamTrack> {
        let track = Self::create(cx, global, id, ty, Some((device_id, constraints)));
        // The object cannot be collected before the track was stopped, or the user left the page.
        let this = Trusted::new(&*track);
        let task_source = global
            .task_manager()
            .media_element_task_source()
            .to_sendable();
        if let Some(stream) = get_stream(&id) {
            stream.lock().unwrap().on_ended(Box::new(move || {
                task_source.queue(task!(media_track_ended: move |cx| {
                    let this = this.root();
                    this.upcast::<EventTarget>().fire_event(cx, atom!("ended"));
                }));
            }));
        }
        track
    }

    /// A track of the other side of a call.
    pub(crate) fn new_remote(
        cx: &mut JSContext,
        global: &GlobalScope,
        track: rustyweb_media::live::Track,
    ) -> DomRoot<MediaStreamTrack> {
        let id = LiveStream::register(track);
        let ty = get_stream(&id).map(|stream| stream.lock().unwrap().ty());
        let track = Self::new(cx, global, id, ty.unwrap_or(MediaStreamType::Video));
        track.is_muted.set(true);
        track
    }

    pub(crate) fn set_muted(&self, cx: &mut JSContext, is_muted: bool) {
        if self.is_muted.replace(is_muted) != is_muted && !self.has_ended() {
            let name = Atom::from(if is_muted { "mute" } else { "unmute" });
            self.upcast::<EventTarget>().fire_event(cx, name);
        }
    }

    /// Ends it without a word to the page.
    pub(crate) fn end(&self) {
        self.is_stopped.set(true);
    }

    pub(crate) fn id(&self) -> MediaStreamId {
        self.stream.id
    }

    pub(crate) fn ty(&self) -> MediaStreamType {
        self.ty
    }

    fn with_stream<T>(&self, act: impl FnOnce(&mut dyn MediaStream) -> T) -> Option<T> {
        let stream = get_stream(&self.stream.id)?;
        Some(act(&mut *stream.lock().unwrap()))
    }

    pub(crate) fn has_ended(&self) -> bool {
        self.is_stopped.get() || self.with_stream(|stream| stream.has_ended()).unwrap_or(false)
    }

    fn settings(&self) -> StreamSettings {
        self.with_stream(|stream| stream.settings())
            .unwrap_or_default()
    }

    pub(crate) fn split(&self, cx: &mut JSContext) -> DomRoot<MediaStreamTrack> {
        let global = self.global();
        // Some streams of Servo's own cannot be split. Then both objects are the same track.
        let id = match self.with_stream(|stream| stream.split()).flatten() {
            Some(stream) => register_stream(stream),
            None => match get_stream(&self.stream.id) {
                Some(stream) => register_stream(Arc::clone(&stream)),
                None => MediaStreamId::new(),
            },
        };
        let track = if self.is_captured {
            Visit::new(global.pipeline_id()).add(id);
            let constraints = self.constraints.borrow().clone();
            let device_id = self.device_id.clone().root();
            Self::new_captured(cx, &global, id, self.ty, device_id, constraints)
        } else {
            Self::new(cx, &global, id, self.ty)
        };
        track.is_enabled.set(self.is_enabled.get());
        track.is_stopped.set(self.has_ended());
        track.is_muted.set(self.is_muted.get());
        track
    }
}

impl MediaStreamTrackMethods<crate::DomTypeHolder> for MediaStreamTrack {
    /// <https://w3c.github.io/mediacapture-main/#dom-mediastreamtrack-kind>
    fn Kind(&self) -> DOMString {
        match self.ty {
            MediaStreamType::Video => DOMString::from_static("video"),
            MediaStreamType::Audio => DOMString::from_static("audio"),
        }
    }

    /// <https://w3c.github.io/mediacapture-main/#dom-mediastreamtrack-id>
    fn Id(&self) -> DOMString {
        self.stream.id.id().to_string().into()
    }

    /// <https://w3c.github.io/mediacapture-main/#dom-mediastreamtrack-label>
    fn Label(&self) -> DOMString {
        self.with_stream(|stream| stream.label())
            .unwrap_or_default()
            .into()
    }

    /// <https://w3c.github.io/mediacapture-main/#dom-mediastreamtrack-enabled>
    fn Enabled(&self) -> bool {
        self.is_enabled.get()
    }

    /// <https://w3c.github.io/mediacapture-main/#dom-mediastreamtrack-enabled>
    fn SetEnabled(&self, enabled: bool) {
        self.is_enabled.set(enabled);
        self.with_stream(|stream| stream.set_enabled(enabled));
    }

    /// <https://w3c.github.io/mediacapture-main/#dom-mediastreamtrack-muted>
    fn Muted(&self) -> bool {
        self.is_muted.get()
    }

    // https://w3c.github.io/mediacapture-main/#dom-mediastreamtrack-onmute
    event_handler!(mute, GetOnmute, SetOnmute);

    // https://w3c.github.io/mediacapture-main/#dom-mediastreamtrack-onunmute
    event_handler!(unmute, GetOnunmute, SetOnunmute);

    /// <https://w3c.github.io/mediacapture-main/#dom-mediastreamtrack-readystate>
    fn ReadyState(&self) -> MediaStreamTrackState {
        if self.has_ended() {
            MediaStreamTrackState::Ended
        } else {
            MediaStreamTrackState::Live
        }
    }

    // https://w3c.github.io/mediacapture-main/#dom-mediastreamtrack-onended
    event_handler!(ended, GetOnended, SetOnended);

    /// <https://w3c.github.io/mediacapture-main/#dom-mediastreamtrack-clone>
    fn Clone(&self, cx: &mut JSContext) -> DomRoot<MediaStreamTrack> {
        self.split(cx)
    }

    /// <https://w3c.github.io/mediacapture-main/#dom-mediastreamtrack-stop>
    fn Stop(&self) {
        self.is_stopped.set(true);
        self.with_stream(|stream| stream.stop());
    }

    /// <https://w3c.github.io/mediacapture-main/#dom-mediastreamtrack-getconstraints>
    fn GetConstraints(&self) -> MediaTrackConstraints {
        constraints_for_page(&self.constraints.borrow(), &self.device_id.clone().root())
    }

    /// <https://w3c.github.io/mediacapture-main/#dom-mediastreamtrack-getsettings>
    fn GetSettings(&self) -> MediaTrackSettings {
        let settings = self.settings();
        let device_id = self.is_captured.then(|| self.device_id.clone().root());
        MediaTrackSettings {
            width: settings.width,
            height: settings.height,
            aspectRatio: settings
                .width
                .zip(settings.height)
                .and_then(|(width, height)| Finite::new(f64::from(width) / f64::from(height))),
            frameRate: settings.frame_rate.and_then(Finite::new),
            sampleRate: settings.sample_rate,
            echoCancellation: settings.echo_cancellation,
            autoGainControl: settings.auto_gain_control,
            noiseSuppression: settings.noise_suppression,
            channelCount: settings.channels,
            groupId: device_id.clone().map(|_| DOMString::new()),
            deviceId: device_id,
        }
    }

    /// <https://w3c.github.io/mediacapture-main/#dom-mediastreamtrack-applyconstraints>
    ///
    /// The device goes on as it was opened. This only checks if that is good enough.
    fn ApplyConstraints(
        &self,
        cx: &mut CurrentRealm,
        constraints: &MediaTrackConstraints,
    ) -> RootedPromise {
        let promise = Promise::new_in_realm(cx);
        let set = Wish::new(constraints).set;
        match set.broken_by(&self.settings()) {
            Some(constraint) => {
                let error = OverconstrainedError::new(cx, &self.global(), constraint);
                promise.reject_native(cx, &error);
            },
            None => {
                *self.constraints.borrow_mut() = set;
                promise.resolve_native(cx, &());
            },
        }
        promise
    }
}
