/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::cell::Cell;

use dom_struct::dom_struct;
use js::context::JSContext;
use rustyweb_media::call::LineId;
use script_bindings::cell::DomRefCell;
use script_bindings::reflector::{Reflector, reflect_dom_object};
use servo_media::streams::MediaStreamType;
use servo_media::streams::live;
use uuid::Uuid;

use crate::dom::bindings::codegen::Bindings::MediaStreamBinding::MediaStreamMethods;
use crate::dom::bindings::codegen::Bindings::RTCPeerConnectionBinding::{
    RTCRtpCodingParameters, RTCRtpEncodingParameters,
};
use crate::dom::bindings::codegen::Bindings::RTCRtpSenderBinding::{
    RTCRtcpParameters, RTCRtpCapabilities, RTCRtpCodecCapability, RTCRtpCodecParameters,
    RTCRtpParameters, RTCRtpSendParameters, RTCRtpSenderMethods,
};
use crate::dom::bindings::error::Error;
use crate::dom::bindings::reflector::DomGlobal;
use crate::dom::bindings::root::{Dom, DomRoot, MutNullableDom};
use crate::dom::bindings::str::DOMString;
use crate::dom::globalscope::GlobalScope;
use crate::dom::mediastream::MediaStream;
use crate::dom::mediastreamtrack::MediaStreamTrack;
use crate::dom::rtcpeerconnection::{RTCPeerConnection, StatsOf};
use crate::dom::window::Window;
use crate::dom::{Promise, RootedPromise};

/// The formats that one side can use, in the order in which it prefers them.
pub(crate) fn codecs(ty: MediaStreamType, is_sent: bool) -> Vec<RTCRtpCodecCapability> {
    let codec = |name, clock, channels, settings: Option<&'static str>| RTCRtpCodecCapability {
        mimeType: DOMString::from_static(name),
        clockRate: clock,
        channels,
        sdpFmtpLine: settings.map(DOMString::from_static),
    };
    if ty == MediaStreamType::Audio {
        let settings = Some("minptime=10;useinbandfec=1");
        return vec![codec("audio/opus", 48_000, Some(2), settings)];
    }
    let mut codecs = vec![codec("video/VP8", 90_000, None, None)];
    if !is_sent {
        let h264 = "level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=42e01f";
        codecs.push(codec("video/VP9", 90_000, None, Some("profile-id=0")));
        codecs.push(codec("video/H264", 90_000, None, Some(h264)));
        codecs.push(codec("video/AV1", 90_000, None, None));
    }
    codecs
}

pub(crate) fn capabilities(kind: DOMString, is_sent: bool) -> Option<RTCRtpCapabilities> {
    let ty = if kind == "audio" {
        MediaStreamType::Audio
    } else if kind == "video" {
        MediaStreamType::Video
    } else {
        return None;
    };
    Some(RTCRtpCapabilities {
        codecs: codecs(ty, is_sent),
        headerExtensions: vec![],
    })
}

pub(crate) fn parameters(ty: MediaStreamType, is_sent: bool) -> RTCRtpParameters {
    let codecs = codecs(ty, is_sent).into_iter().zip(96..);
    RTCRtpParameters {
        headerExtensions: vec![],
        rtcp: RTCRtcpParameters {
            cname: None,
            reducedSize: Some(true),
        },
        codecs: codecs
            .map(|(codec, number)| RTCRtpCodecParameters {
                payloadType: number,
                mimeType: codec.mimeType,
                clockRate: codec.clockRate,
                channels: codec.channels,
                sdpFmtpLine: codec.sdpFmtpLine,
            })
            .collect(),
    }
}

/// What the page said about how to send. Only one encoding is sent.
#[derive(Clone, Copy, Debug, JSTraceable, MallocSizeOf, PartialEq)]
pub(crate) struct Encoding {
    is_active: bool,
    most_rate: Option<u32>,
}

impl Encoding {
    /// The page may want the same pictures in many sizes. This is the one with the largest size.
    pub(crate) fn largest(encodings: &[RTCRtpEncodingParameters]) -> Self {
        let scale = |encoding: &RTCRtpEncodingParameters| {
            encoding.scaleResolutionDownBy.map_or(1., |scale| *scale)
        };
        let largest = encodings.iter().filter(|encoding| encoding.active);
        let largest = largest.min_by(|one, two| scale(one).total_cmp(&scale(two)));
        Self {
            is_active: largest.is_some() || encodings.is_empty(),
            most_rate: largest.and_then(|encoding| encoding.maxBitrate),
        }
    }

    fn limit(self) -> Option<u32> {
        if self.is_active {
            self.most_rate
        } else {
            Some(0)
        }
    }
}

#[dom_struct]
pub(crate) struct RTCRtpSender {
    reflector_: Reflector,
    connection: Dom<RTCPeerConnection>,
    line: LineId,
    #[no_trace]
    ty: MediaStreamType,
    track: MutNullableDom<MediaStreamTrack>,
    encoding: Cell<Encoding>,
    /// Which parameters the page has seen, because it can only change the newest ones.
    transaction: DomRefCell<Option<String>>,
}

impl RTCRtpSender {
    pub(crate) fn new(
        cx: &mut JSContext,
        global: &GlobalScope,
        connection: &RTCPeerConnection,
        line: LineId,
        ty: MediaStreamType,
        track: Option<&MediaStreamTrack>,
        encoding: Encoding,
    ) -> DomRoot<Self> {
        let sender = Self {
            reflector_: Reflector::new(),
            connection: Dom::from_ref(connection),
            line,
            ty,
            track: MutNullableDom::new(track),
            encoding: Cell::new(encoding),
            transaction: DomRefCell::new(None),
        };
        if encoding.limit().is_some() {
            connection.call().set_limit(line, encoding.limit());
        }
        reflect_dom_object(cx, Box::new(sender), global)
    }

    pub(crate) fn line(&self) -> LineId {
        self.line
    }

    pub(crate) fn connection(&self) -> &RTCPeerConnection {
        &self.connection
    }

    pub(crate) fn track(&self) -> Option<DomRoot<MediaStreamTrack>> {
        self.track.get()
    }

    /// Sends this from now on.
    pub(crate) fn set_track(&self, track: Option<&MediaStreamTrack>) {
        self.track.set(track);
        let live = track.and_then(|track| live::track(&track.id()));
        self.connection.call().set_track(self.line, live);
    }

    pub(crate) fn set_streams(&self, streams: &[&MediaStream]) {
        let names = streams.iter().map(|stream| stream.Id().to_string());
        self.connection
            .call()
            .set_streams(self.line, names.collect());
    }
}

impl RTCRtpSenderMethods<crate::DomTypeHolder> for RTCRtpSender {
    /// <https://w3c.github.io/webrtc-pc/#dom-rtcrtpsender-track>
    fn GetTrack(&self) -> Option<DomRoot<MediaStreamTrack>> {
        self.track.get()
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcrtpsender-getcapabilities>
    fn GetCapabilities(_: &Window, kind: DOMString) -> Option<RTCRtpCapabilities> {
        capabilities(kind, true)
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcrtpsender-getparameters>
    fn GetParameters(&self) -> RTCRtpSendParameters {
        let encoding = self.encoding.get();
        let mut transaction = self.transaction.borrow_mut();
        let transaction = transaction.get_or_insert_with(|| Uuid::new_v4().to_string());
        RTCRtpSendParameters {
            parent: parameters(self.ty, true),
            transactionId: transaction.clone().into(),
            encodings: vec![RTCRtpEncodingParameters {
                parent: RTCRtpCodingParameters { rid: None },
                active: encoding.is_active,
                maxBitrate: encoding.most_rate,
                scaleResolutionDownBy: None,
            }],
        }
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcrtpsender-setparameters>
    fn SetParameters(
        &self,
        cx: &mut JSContext,
        parameters: &RTCRtpSendParameters,
    ) -> RootedPromise {
        let promise = Promise::new(cx, &self.global());
        // They are only good for one change.
        let transaction = self.transaction.borrow_mut().take();
        if self.connection.is_closed() || transaction.is_none() {
            promise.reject_error(cx, Error::InvalidState(None));
        } else if parameters.encodings.len() != 1 ||
            transaction != Some(parameters.transactionId.to_string())
        {
            promise.reject_error(cx, Error::InvalidModification(None));
        } else {
            let encoding = Encoding::largest(&parameters.encodings);
            self.encoding.set(encoding);
            self.connection
                .call()
                .set_limit(self.line, encoding.limit());
            promise.resolve_native(cx, &());
        }
        promise
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcrtpsender-replacetrack>
    fn ReplaceTrack(
        &self,
        cx: &mut JSContext,
        track: Option<&MediaStreamTrack>,
    ) -> RootedPromise {
        let promise = Promise::new(cx, &self.global());
        if track.is_some_and(|track| track.ty() != self.ty) {
            let text = c"the new track must be of the same kind".to_owned();
            promise.reject_error(cx, Error::Type(text));
        } else if self.connection.is_closed() || self.connection.is_stopped(self.line) {
            promise.reject_error(cx, Error::InvalidState(None));
        } else {
            self.set_track(track);
            promise.resolve_native(cx, &());
        }
        promise
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcrtpsender-setstreams>
    fn SetStreams(&self, streams: &[&MediaStream]) {
        if !self.connection.is_closed() {
            self.set_streams(streams);
        }
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcrtpsender-getstats>
    fn GetStats(&self, cx: &mut JSContext) -> RootedPromise {
        self.connection.stats(cx, StatsOf::Sender(self.line))
    }
}
