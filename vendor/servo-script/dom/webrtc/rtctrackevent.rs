/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use dom_struct::dom_struct;
use js::context::JSContext;
use js::rust::{HandleObject, MutableHandleValue};
use script_bindings::reflector::reflect_dom_object_with_proto;
use stylo_atoms::Atom;

use crate::dom::bindings::codegen::Bindings::EventBinding::{EventInit, EventMethods};
use crate::dom::bindings::codegen::Bindings::RTCTrackEventBinding::{
    RTCTrackEventInit, RTCTrackEventMethods,
};
use crate::dom::bindings::error::Fallible;
use crate::dom::bindings::frozenarray::CachedFrozenArray;
use crate::dom::bindings::inheritance::Castable;
use crate::dom::bindings::root::{Dom, DomRoot};
use crate::dom::bindings::str::DOMString;
use crate::dom::event::Event;
use crate::dom::mediastream::MediaStream;
use crate::dom::mediastreamtrack::MediaStreamTrack;
use crate::dom::rtcrtpreceiver::RTCRtpReceiver;
use crate::dom::rtcrtptransceiver::RTCRtpTransceiver;
use crate::dom::window::Window;

#[dom_struct]
pub(crate) struct RTCTrackEvent {
    event: Event,
    receiver: Dom<RTCRtpReceiver>,
    track: Dom<MediaStreamTrack>,
    streams: Vec<Dom<MediaStream>>,
    frozen_streams: CachedFrozenArray,
    transceiver: Dom<RTCRtpTransceiver>,
}

impl RTCTrackEvent {
    /// The other side sends something new.
    pub(crate) fn new(
        cx: &mut JSContext,
        window: &Window,
        transceiver: &RTCRtpTransceiver,
        streams: &[DomRoot<MediaStream>],
    ) -> DomRoot<RTCTrackEvent> {
        let init = RTCTrackEventInit {
            parent: EventInit::empty(),
            receiver: Dom::from_ref(transceiver.receiver()),
            track: Dom::from_ref(transceiver.receiver().track()),
            streams: streams
                .iter()
                .map(|stream| Dom::from_ref(&**stream))
                .collect(),
            transceiver: Dom::from_ref(transceiver),
        };
        Self::new_with_proto(cx, window, None, atom!("track"), &init)
    }

    fn new_with_proto(
        cx: &mut JSContext,
        window: &Window,
        proto: Option<HandleObject>,
        type_: Atom,
        init: &RTCTrackEventInit,
    ) -> DomRoot<RTCTrackEvent> {
        let event = RTCTrackEvent {
            event: Event::new_inherited(),
            receiver: init.receiver.clone(),
            track: init.track.clone(),
            streams: init.streams.clone(),
            frozen_streams: CachedFrozenArray::new(),
            transceiver: init.transceiver.clone(),
        };
        let trackevent = reflect_dom_object_with_proto(cx, Box::new(event), window, proto);
        let event = trackevent.upcast::<Event>();
        event.init_event(type_, init.parent.bubbles, init.parent.cancelable);
        trackevent
    }
}

impl RTCTrackEventMethods<crate::DomTypeHolder> for RTCTrackEvent {
    /// <https://w3c.github.io/webrtc-pc/#dom-rtctrackevent-constructor>
    fn Constructor(
        cx: &mut JSContext,
        window: &Window,
        proto: Option<HandleObject>,
        type_: DOMString,
        init: &RTCTrackEventInit,
    ) -> Fallible<DomRoot<RTCTrackEvent>> {
        Ok(RTCTrackEvent::new_with_proto(
            cx,
            window,
            proto,
            Atom::from(type_),
            init,
        ))
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtctrackevent-receiver>
    fn Receiver(&self) -> DomRoot<RTCRtpReceiver> {
        DomRoot::from_ref(&*self.receiver)
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtctrackevent-streams>
    fn Streams(&self, cx: &mut JSContext, retval: MutableHandleValue) {
        let streams = || {
            let streams = self.streams.iter();
            streams.map(|stream| DomRoot::from_ref(&**stream)).collect()
        };
        self.frozen_streams.get_or_init(cx, streams, retval);
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtctrackevent-transceiver>
    fn Transceiver(&self) -> DomRoot<RTCRtpTransceiver> {
        DomRoot::from_ref(&*self.transceiver)
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtctrackevent-track>
    fn Track(&self) -> DomRoot<MediaStreamTrack> {
        DomRoot::from_ref(&*self.track)
    }

    /// <https://dom.spec.whatwg.org/#dom-event-istrusted>
    fn IsTrusted(&self) -> bool {
        self.event.IsTrusted()
    }
}
