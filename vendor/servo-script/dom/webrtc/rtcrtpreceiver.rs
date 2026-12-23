/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use dom_struct::dom_struct;
use js::context::JSContext;
use rustyweb_media::call::LineId;
use script_bindings::reflector::{Reflector, reflect_dom_object};

use crate::dom::RootedPromise;
use crate::dom::bindings::codegen::Bindings::RTCRtpReceiverBinding::{
    RTCRtpReceiveParameters, RTCRtpReceiverMethods,
};
use crate::dom::bindings::codegen::Bindings::RTCRtpSenderBinding::RTCRtpCapabilities;
use crate::dom::bindings::root::{Dom, DomRoot};
use crate::dom::bindings::str::DOMString;
use crate::dom::globalscope::GlobalScope;
use crate::dom::mediastreamtrack::MediaStreamTrack;
use crate::dom::rtcpeerconnection::{RTCPeerConnection, StatsOf};
use crate::dom::rtcrtpsender::{capabilities, parameters};
use crate::dom::window::Window;

/// RustyWeb's addition: one track of the other side.
#[dom_struct]
pub(crate) struct RTCRtpReceiver {
    reflector_: Reflector,
    connection: Dom<RTCPeerConnection>,
    line: LineId,
    track: Dom<MediaStreamTrack>,
}

impl RTCRtpReceiver {
    pub(crate) fn new(
        cx: &mut JSContext,
        global: &GlobalScope,
        connection: &RTCPeerConnection,
        line: LineId,
        track: &MediaStreamTrack,
    ) -> DomRoot<Self> {
        let receiver = Self {
            reflector_: Reflector::new(),
            connection: Dom::from_ref(connection),
            line,
            track: Dom::from_ref(track),
        };
        reflect_dom_object(cx, Box::new(receiver), global)
    }

    pub(crate) fn track(&self) -> &MediaStreamTrack {
        &self.track
    }
}

impl RTCRtpReceiverMethods<crate::DomTypeHolder> for RTCRtpReceiver {
    /// <https://w3c.github.io/webrtc-pc/#dom-rtcrtpreceiver-track>
    fn Track(&self) -> DomRoot<MediaStreamTrack> {
        DomRoot::from_ref(&*self.track)
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcrtpreceiver-getcapabilities>
    fn GetCapabilities(_: &Window, kind: DOMString) -> Option<RTCRtpCapabilities> {
        capabilities(kind, false)
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcrtpreceiver-getparameters>
    fn GetParameters(&self) -> RTCRtpReceiveParameters {
        RTCRtpReceiveParameters {
            parent: parameters(self.track.ty(), false),
        }
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcrtpreceiver-getstats>
    fn GetStats(&self, cx: &mut JSContext) -> RootedPromise {
        self.connection.stats(cx, StatsOf::Receiver(self.line))
    }
}
