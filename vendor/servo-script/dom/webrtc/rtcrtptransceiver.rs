/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::cell::Cell;

use dom_struct::dom_struct;
use js::context::JSContext;
use rustyweb_media::call::{Direction, LineId, LineState};
use script_bindings::cell::DomRefCell;
use script_bindings::reflector::{Reflector, reflect_dom_object};

use crate::dom::bindings::codegen::Bindings::RTCRtpSenderBinding::RTCRtpCodecCapability;
use crate::dom::bindings::codegen::Bindings::RTCRtpTransceiverBinding::{
    RTCRtpTransceiverDirection, RTCRtpTransceiverMethods,
};
use crate::dom::bindings::error::{Error, ErrorResult, Fallible};
use crate::dom::bindings::root::{Dom, DomRoot};
use crate::dom::bindings::str::DOMString;
use crate::dom::globalscope::GlobalScope;
use crate::dom::rtcrtpreceiver::RTCRtpReceiver;
use crate::dom::rtcrtpsender::RTCRtpSender;

/// Returns nothing for a line that is stopped.
pub(crate) fn to_media(direction: RTCRtpTransceiverDirection) -> Option<Direction> {
    match direction {
        RTCRtpTransceiverDirection::Sendrecv => Some(Direction::BOTH),
        RTCRtpTransceiverDirection::Sendonly => Some(Direction::SEND),
        RTCRtpTransceiverDirection::Recvonly => Some(Direction::RECEIVE),
        RTCRtpTransceiverDirection::Inactive => Some(Direction::NONE),
        RTCRtpTransceiverDirection::Stopped => None,
    }
}

pub(crate) fn from_media(direction: Direction) -> RTCRtpTransceiverDirection {
    match (direction.sends, direction.receives) {
        (true, true) => RTCRtpTransceiverDirection::Sendrecv,
        (true, false) => RTCRtpTransceiverDirection::Sendonly,
        (false, true) => RTCRtpTransceiverDirection::Recvonly,
        (false, false) => RTCRtpTransceiverDirection::Inactive,
    }
}

#[dom_struct]
pub(crate) struct RTCRtpTransceiver {
    reflector_: Reflector,
    sender: Dom<RTCRtpSender>,
    receiver: Dom<RTCRtpReceiver>,
    direction: Cell<RTCRtpTransceiverDirection>,
    current_direction: Cell<Option<RTCRtpTransceiverDirection>>,
    mid: DomRefCell<Option<String>>,
    /// Whether something was ever sent through it. Then it is not used for another track.
    has_sent: Cell<bool>,
}

impl RTCRtpTransceiver {
    pub(crate) fn new(
        cx: &mut JSContext,
        global: &GlobalScope,
        direction: Direction,
        sender: &RTCRtpSender,
        receiver: &RTCRtpReceiver,
    ) -> DomRoot<Self> {
        let transceiver = Self {
            reflector_: Reflector::new(),
            sender: Dom::from_ref(sender),
            receiver: Dom::from_ref(receiver),
            direction: Cell::new(from_media(direction)),
            current_direction: Cell::new(None),
            mid: DomRefCell::new(None),
            has_sent: Cell::new(false),
        };
        reflect_dom_object(cx, Box::new(transceiver), global)
    }

    pub(crate) fn line(&self) -> LineId {
        self.sender.line()
    }

    pub(crate) fn mid(&self) -> Option<String> {
        self.mid.borrow().clone()
    }

    pub(crate) fn sender(&self) -> &RTCRtpSender {
        &self.sender
    }

    pub(crate) fn receiver(&self) -> &RTCRtpReceiver {
        &self.receiver
    }

    pub(crate) fn has_sent(&self) -> bool {
        self.has_sent.get()
    }

    pub(crate) fn is_stopped(&self) -> bool {
        self.direction.get() == RTCRtpTransceiverDirection::Stopped
    }

    /// Changes whether it sends. The rest stays.
    pub(crate) fn set_sends(&self, sends: bool) {
        if let Some(direction) = to_media(self.direction.get()) {
            self.set_media_direction(Direction { sends, ..direction });
        }
    }

    pub(crate) fn receives(&self) -> bool {
        to_media(self.direction.get()).is_some_and(|direction| direction.receives)
    }

    pub(crate) fn stop_receiving(&self) {
        if let Some(direction) = to_media(self.direction.get()) {
            self.set_media_direction(Direction {
                receives: false,
                ..direction
            });
        }
    }

    fn set_media_direction(&self, direction: Direction) {
        self.direction.set(from_media(direction));
        let call = self.sender.connection().call();
        call.set_direction(self.line(), direction);
    }

    /// Takes over what both sides agreed on. Returns whether the other side stopped it.
    pub(crate) fn update(&self, state: &LineState) -> bool {
        *self.mid.borrow_mut() = state.mid.clone();
        self.current_direction.set(state.current.map(from_media));
        if state.current.is_some_and(|current| current.sends) {
            self.has_sent.set(true);
        }
        if !state.is_stopped {
            return false;
        }
        if state.mid.is_none() || state.current == Some(Direction::NONE) {
            self.current_direction
                .set(Some(RTCRtpTransceiverDirection::Stopped));
        }
        let was_running = !self.is_stopped();
        self.end();
        was_running
    }

    /// Whether both sides know that it is over.
    pub(crate) fn is_over(&self) -> bool {
        self.current_direction.get() == Some(RTCRtpTransceiverDirection::Stopped)
    }

    pub(crate) fn end(&self) {
        self.direction.set(RTCRtpTransceiverDirection::Stopped);
        self.receiver.track().end();
    }
}

impl RTCRtpTransceiverMethods<crate::DomTypeHolder> for RTCRtpTransceiver {
    /// <https://w3c.github.io/webrtc-pc/#dom-rtcrtptransceiver-mid>
    fn GetMid(&self) -> Option<DOMString> {
        self.mid().map(DOMString::from)
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcrtptransceiver-sender>
    fn Sender(&self) -> DomRoot<RTCRtpSender> {
        DomRoot::from_ref(&*self.sender)
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcrtptransceiver-receiver>
    fn Receiver(&self) -> DomRoot<RTCRtpReceiver> {
        DomRoot::from_ref(&*self.receiver)
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcrtptransceiver-direction>
    fn Direction(&self) -> RTCRtpTransceiverDirection {
        self.direction.get()
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcrtptransceiver-direction>
    fn SetDirection(&self, direction: RTCRtpTransceiverDirection) -> ErrorResult {
        if self.sender.connection().is_closed() || self.is_stopped() {
            return Err(Error::InvalidState(None));
        }
        let Some(direction) = to_media(direction) else {
            return Err(Error::Type(c"only stop() stops it".to_owned()));
        };
        self.set_media_direction(direction);
        Ok(())
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcrtptransceiver-currentdirection>
    fn GetCurrentDirection(&self) -> Option<RTCRtpTransceiverDirection> {
        self.current_direction.get()
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcrtptransceiver-stop>
    fn Stop(&self) -> Fallible<()> {
        if self.sender.connection().is_closed() {
            return Err(Error::InvalidState(None));
        }
        if !self.is_stopped() {
            self.end();
            self.sender.connection().call().stop_line(self.line());
        }
        Ok(())
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcrtptransceiver-setcodecpreferences>
    ///
    /// This side sends in only one format and reads all that it knows, so the order changes nothing.
    fn SetCodecPreferences(&self, _: Vec<RTCRtpCodecCapability>) {}
}
