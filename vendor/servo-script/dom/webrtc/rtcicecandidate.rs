/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use dom_struct::dom_struct;
use js::context::JSContext;
use js::rust::HandleObject;
use script_bindings::domstring::TracedDOMString;
use script_bindings::reflector::{Reflector, reflect_dom_object_with_proto};

use crate::dom::bindings::codegen::Bindings::RTCIceCandidateBinding::{
    RTCIceCandidateInit, RTCIceCandidateMethods, RTCIceCandidateType, RTCIceComponent,
    RTCIceProtocol, RTCIceTcpCandidateType,
};
use crate::dom::bindings::error::{Error, Fallible};
use crate::dom::bindings::root::DomRoot;
use crate::dom::bindings::str::DOMString;
use crate::dom::window::Window;

#[dom_struct]
pub(crate) struct RTCIceCandidate {
    reflector: Reflector,
    candidate: TracedDOMString,
    sdp_m_id: Option<TracedDOMString>,
    sdp_m_line_index: Option<u16>,
    username_fragment: Option<TracedDOMString>,
}

impl RTCIceCandidate {
    pub(crate) fn new_inherited(
        candidate: DOMString,
        sdp_m_id: Option<DOMString>,
        sdp_m_line_index: Option<u16>,
        username_fragment: Option<DOMString>,
    ) -> RTCIceCandidate {
        RTCIceCandidate {
            reflector: Reflector::new(),
            candidate: candidate.traced(),
            sdp_m_id: sdp_m_id.map(|domstring| domstring.traced()),
            sdp_m_line_index,
            username_fragment: username_fragment.map(|domstring| domstring.traced()),
        }
    }

    pub(crate) fn new(
        cx: &mut JSContext,
        window: &Window,
        candidate: DOMString,
        sdp_m_id: Option<DOMString>,
        sdp_m_line_index: Option<u16>,
        username_fragment: Option<DOMString>,
    ) -> DomRoot<RTCIceCandidate> {
        Self::new_with_proto(
            cx,
            window,
            None,
            candidate,
            sdp_m_id,
            sdp_m_line_index,
            username_fragment,
        )
    }

    fn new_with_proto(
        cx: &mut JSContext,
        window: &Window,
        proto: Option<HandleObject>,
        candidate: DOMString,
        sdp_m_id: Option<DOMString>,
        sdp_m_line_index: Option<u16>,
        username_fragment: Option<DOMString>,
    ) -> DomRoot<RTCIceCandidate> {
        reflect_dom_object_with_proto(
            cx,
            Box::new(RTCIceCandidate::new_inherited(
                candidate,
                sdp_m_id,
                sdp_m_line_index,
                username_fragment,
            )),
            window,
            proto,
        )
    }

    /// A part of the text, which looks like `candidate:1 1 udp 2130706431 192.0.2.1 50000 typ host`.
    fn word(&self, place: usize) -> Option<String> {
        let text = self.candidate.clone().root().to_string();
        let text = text.strip_prefix("candidate:")?;
        text.split_ascii_whitespace().nth(place).map(str::to_owned)
    }

    fn word_after(&self, name: &str) -> Option<String> {
        let text = self.candidate.clone().root().to_string();
        let mut words = text.split_ascii_whitespace().skip(6);
        words.find(|word| *word == name)?;
        words.next().map(str::to_owned)
    }
}

impl RTCIceCandidateMethods<crate::DomTypeHolder> for RTCIceCandidate {
    /// <https://w3c.github.io/webrtc-pc/#dom-rtcicecandidate-constructor>
    fn Constructor(
        cx: &mut JSContext,
        window: &Window,
        proto: Option<HandleObject>,
        config: &RTCIceCandidateInit,
    ) -> Fallible<DomRoot<RTCIceCandidate>> {
        if config.sdpMid.is_none() && config.sdpMLineIndex.is_none() {
            return Err(Error::Type(
                c"one of sdpMid and sdpMLineIndex must be set".to_owned(),
            ));
        }
        Ok(RTCIceCandidate::new_with_proto(
            cx,
            window,
            proto,
            config.candidate.clone(),
            config.sdpMid.clone(),
            config.sdpMLineIndex,
            config.usernameFragment.clone(),
        ))
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcicecandidate-candidate>
    fn Candidate(&self) -> DOMString {
        self.candidate.clone().root()
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcicecandidate-sdpmid>
    fn GetSdpMid(&self) -> Option<DOMString> {
        self.sdp_m_id.clone().map(|domstring| domstring.root())
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcicecandidate-sdpmlineindex>
    fn GetSdpMLineIndex(&self) -> Option<u16> {
        self.sdp_m_line_index
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcicecandidate-foundation>
    fn GetFoundation(&self) -> Option<DOMString> {
        self.word(0).map(DOMString::from)
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcicecandidate-component>
    fn GetComponent(&self) -> Option<RTCIceComponent> {
        match self.word(1)?.as_str() {
            "1" => Some(RTCIceComponent::Rtp),
            "2" => Some(RTCIceComponent::Rtcp),
            _ => None,
        }
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcicecandidate-priority>
    fn GetPriority(&self) -> Option<u32> {
        self.word(3)?.parse().ok()
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcicecandidate-address>
    fn GetAddress(&self) -> Option<DOMString> {
        self.word(4).map(DOMString::from)
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcicecandidate-protocol>
    fn GetProtocol(&self) -> Option<RTCIceProtocol> {
        match self.word(2)?.to_ascii_lowercase().as_str() {
            "udp" => Some(RTCIceProtocol::Udp),
            "tcp" => Some(RTCIceProtocol::Tcp),
            _ => None,
        }
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcicecandidate-port>
    fn GetPort(&self) -> Option<u16> {
        self.word(5)?.parse().ok()
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcicecandidate-type>
    fn GetType(&self) -> Option<RTCIceCandidateType> {
        match self.word_after("typ")?.as_str() {
            "host" => Some(RTCIceCandidateType::Host),
            "srflx" => Some(RTCIceCandidateType::Srflx),
            "prflx" => Some(RTCIceCandidateType::Prflx),
            "relay" => Some(RTCIceCandidateType::Relay),
            _ => None,
        }
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcicecandidate-tcptype>
    fn GetTcpType(&self) -> Option<RTCIceTcpCandidateType> {
        match self.word_after("tcptype")?.as_str() {
            "active" => Some(RTCIceTcpCandidateType::Active),
            "passive" => Some(RTCIceTcpCandidateType::Passive),
            "so" => Some(RTCIceTcpCandidateType::So),
            _ => None,
        }
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcicecandidate-relatedaddress>
    fn GetRelatedAddress(&self) -> Option<DOMString> {
        self.word_after("raddr").map(DOMString::from)
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcicecandidate-relatedport>
    fn GetRelatedPort(&self) -> Option<u16> {
        self.word_after("rport")?.parse().ok()
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcicecandidate-usernamefragment>
    fn GetUsernameFragment(&self) -> Option<DOMString> {
        self.username_fragment
            .clone()
            .map(|domstring| domstring.root())
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcicecandidate-tojson>
    fn ToJSON(&self) -> RTCIceCandidateInit {
        RTCIceCandidateInit {
            candidate: self.candidate.clone().root(),
            sdpMid: self.sdp_m_id.clone().map(|domstring| domstring.root()),
            sdpMLineIndex: self.sdp_m_line_index,
            usernameFragment: self
                .username_fragment
                .clone()
                .map(|domstring| domstring.root()),
        }
    }
}
