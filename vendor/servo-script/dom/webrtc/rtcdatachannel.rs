/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::cell::Cell;
use std::ptr;

use dom_struct::dom_struct;
use js::context::JSContext;
use js::conversions::ToJSValConvertible;
use js::jsapi::JSObject;
use js::jsval::UndefinedValue;
use js::realm::CurrentRealm;
use js::rust::CustomAutoRooterGuard;
use js::typedarray::{ArrayBuffer, ArrayBufferU8, ArrayBufferView};
use rustyweb_media::call::{ChannelId, ChannelSettings};
use script_bindings::cell::DomRefCell;
use script_bindings::domstring::TracedDOMString;
use script_bindings::reflector::reflect_dom_object;
use servo_constellation_traits::BlobImpl;
use stylo_atoms::Atom;

use crate::dom::bindings::buffer_source::create_buffer_source;
use crate::dom::bindings::codegen::Bindings::RTCDataChannelBinding::{
    RTCDataChannelMethods, RTCDataChannelState,
};
use crate::dom::bindings::error::{Error, Fallible};
use crate::dom::bindings::inheritance::Castable;
use crate::dom::bindings::reflector::DomGlobal;
use crate::dom::bindings::root::{Dom, DomRoot};
use crate::dom::bindings::str::{DOMString, USVString};
use crate::dom::blob::Blob;
use crate::dom::eventtarget::EventTarget;
use crate::dom::globalscope::GlobalScope;
use crate::dom::messageevent::MessageEvent;
use crate::dom::rtcpeerconnection::RTCPeerConnection;

/// The largest message that other browsers take too.
const MOST_BYTES: usize = 256 * 1024;

#[dom_struct]
pub(crate) struct RTCDataChannel {
    eventtarget: EventTarget,
    label: USVString,
    ordered: bool,
    max_packet_life_time: Option<u16>,
    max_retransmits: Option<u16>,
    protocol: USVString,
    negotiated: bool,
    /// Not known before the channel is open.
    number: Cell<Option<u16>>,
    ready_state: Cell<RTCDataChannelState>,
    binary_type: DomRefCell<TracedDOMString>,
    buffered_amount: Cell<usize>,
    buffered_amount_low_threshold: Cell<u32>,
    peer_connection: Dom<RTCPeerConnection>,
    channel: ChannelId,
}

impl RTCDataChannel {
    pub(crate) fn new(
        cx: &mut JSContext,
        global: &GlobalScope,
        peer_connection: &RTCPeerConnection,
        channel: ChannelId,
        settings: &ChannelSettings,
        number: Option<u16>,
    ) -> DomRoot<RTCDataChannel> {
        let channel = RTCDataChannel {
            eventtarget: EventTarget::new_inherited(),
            label: USVString(settings.label.clone()),
            ordered: settings.is_ordered,
            max_packet_life_time: settings.most_time,
            max_retransmits: settings.most_tries,
            protocol: USVString(settings.protocol.clone()),
            negotiated: settings.number.is_some(),
            number: Cell::new(number),
            ready_state: Cell::new(RTCDataChannelState::Connecting),
            binary_type: DomRefCell::new(DOMString::from_static("arraybuffer").traced()),
            buffered_amount: Cell::new(0),
            buffered_amount_low_threshold: Cell::new(0),
            peer_connection: Dom::from_ref(peer_connection),
            channel,
        };
        reflect_dom_object(cx, Box::new(channel), global)
    }

    fn fire(&self, cx: &mut JSContext, name: &str) {
        self.upcast::<EventTarget>()
            .fire_event(cx, Atom::from(name));
    }

    pub(crate) fn set_open(&self, number: Option<u16>) {
        self.number.set(number.or(self.number.get()));
        if self.ready_state.get() == RTCDataChannelState::Connecting {
            self.ready_state.set(RTCDataChannelState::Open);
        }
    }

    pub(crate) fn on_open(&self, cx: &mut JSContext, number: Option<u16>) {
        self.set_open(number);
        if self.ready_state.get() == RTCDataChannelState::Open {
            self.fire(cx, "open");
        }
    }

    pub(crate) fn on_close(&self, cx: &mut JSContext) {
        if self.ready_state.get() == RTCDataChannelState::Open {
            self.ready_state.set(RTCDataChannelState::Closing);
            self.fire(cx, "closing");
        }
        self.end();
        self.fire(cx, "close");
    }

    /// Ends it without a word to the page.
    pub(crate) fn end(&self) {
        self.ready_state.set(RTCDataChannelState::Closed);
    }

    pub(crate) fn on_sent(&self, cx: &mut JSContext, bytes: usize) {
        let low = self.buffered_amount_low_threshold.get() as usize;
        let before = self.buffered_amount.get();
        let after = before.saturating_sub(bytes);
        self.buffered_amount.set(after);
        if before > low && after <= low {
            self.fire(cx, "bufferedamountlow");
        }
    }

    pub(crate) fn on_message(&self, cx: &mut CurrentRealm, is_text: bool, data: Vec<u8>) {
        if self.ready_state.get() != RTCDataChannelState::Open {
            return;
        }
        let global = self.global();
        rooted!(&in(cx) let mut message = UndefinedValue());
        if is_text {
            String::from_utf8_lossy(&data).to_jsval(cx, message.handle_mut());
        } else if *self.binary_type.borrow() == "blob" {
            let blob = BlobImpl::new_from_bytes(data, String::new());
            Blob::new(cx, &global, blob).to_jsval(cx, message.handle_mut());
        } else {
            rooted!(&in(cx) let mut array_buffer = ptr::null_mut::<JSObject>());
            let made = create_buffer_source::<ArrayBufferU8>(cx, &data, array_buffer.handle_mut());
            if made.is_err() {
                return;
            }
            (*array_buffer).to_jsval(cx, message.handle_mut());
        }
        MessageEvent::dispatch_jsval(
            cx,
            self.upcast(),
            &global,
            message.handle(),
            Some(global.origin().immutable().ascii_serialization().as_ref()),
            None,
            vec![],
        );
    }

    fn send(&self, source: &SendSource) -> Fallible<()> {
        if self.ready_state.get() != RTCDataChannelState::Open {
            return Err(Error::InvalidState(None));
        }
        let (is_text, data) = match source {
            SendSource::String(string) => (true, string.0.clone().into_bytes()),
            SendSource::Blob(blob) => (false, blob.get_bytes().unwrap_or_default()),
            SendSource::ArrayBuffer(array) => (false, array.to_vec().unwrap_or_default()),
            SendSource::ArrayBufferView(array) => (false, array.to_vec().unwrap_or_default()),
        };
        if data.len() > MOST_BYTES {
            return Err(Error::Type(c"the message is too large".to_owned()));
        }
        self.buffered_amount
            .set(self.buffered_amount.get() + data.len());
        self.peer_connection
            .call()
            .send_message(self.channel, is_text, data);
        Ok(())
    }
}

enum SendSource<'a, 'b> {
    String(&'a USVString),
    Blob(&'a Blob),
    ArrayBuffer(CustomAutoRooterGuard<'b, ArrayBuffer>),
    ArrayBufferView(CustomAutoRooterGuard<'b, ArrayBufferView>),
}

impl RTCDataChannelMethods<crate::DomTypeHolder> for RTCDataChannel {
    // https://www.w3.org/TR/webrtc/#dom-rtcdatachannel-onopen
    event_handler!(open, GetOnopen, SetOnopen);
    // https://www.w3.org/TR/webrtc/#dom-rtcdatachannel-onbufferedamountlow
    event_handler!(
        bufferedamountlow,
        GetOnbufferedamountlow,
        SetOnbufferedamountlow
    );
    // https://www.w3.org/TR/webrtc/#dom-rtcdatachannel-onerror
    event_handler!(error, GetOnerror, SetOnerror);
    // https://www.w3.org/TR/webrtc/#dom-rtcdatachannel-onclosing
    event_handler!(closing, GetOnclosing, SetOnclosing);
    // https://www.w3.org/TR/webrtc/#dom-rtcdatachannel-onclose
    event_handler!(close, GetOnclose, SetOnclose);
    // https://www.w3.org/TR/webrtc/#dom-rtcdatachannel-onmessage
    event_handler!(message, GetOnmessage, SetOnmessage);

    /// <https://www.w3.org/TR/webrtc/#dom-datachannel-label>
    fn Label(&self) -> USVString {
        self.label.clone()
    }
    /// <https://www.w3.org/TR/webrtc/#dom-datachannel-ordered>
    fn Ordered(&self) -> bool {
        self.ordered
    }

    /// <https://www.w3.org/TR/webrtc/#dom-datachannel-maxpacketlifetime>
    fn GetMaxPacketLifeTime(&self) -> Option<u16> {
        self.max_packet_life_time
    }

    /// <https://www.w3.org/TR/webrtc/#dom-datachannel-maxretransmits>
    fn GetMaxRetransmits(&self) -> Option<u16> {
        self.max_retransmits
    }

    /// <https://www.w3.org/TR/webrtc/#dom-datachannel-protocol>
    fn Protocol(&self) -> USVString {
        self.protocol.clone()
    }

    /// <https://www.w3.org/TR/webrtc/#dom-datachannel-negotiated>
    fn Negotiated(&self) -> bool {
        self.negotiated
    }

    /// <https://www.w3.org/TR/webrtc/#dom-rtcdatachannel-id>
    fn GetId(&self) -> Option<u16> {
        self.number.get()
    }

    /// <https://www.w3.org/TR/webrtc/#dom-datachannel-readystate>
    fn ReadyState(&self) -> RTCDataChannelState {
        self.ready_state.get()
    }

    /// <https://www.w3.org/TR/webrtc/#dom-datachannel-bufferedamount>
    fn BufferedAmount(&self) -> u32 {
        self.buffered_amount.get().try_into().unwrap_or(u32::MAX)
    }

    /// <https://www.w3.org/TR/webrtc/#dom-datachannel-bufferedamountlowthreshold>
    fn BufferedAmountLowThreshold(&self) -> u32 {
        self.buffered_amount_low_threshold.get()
    }

    /// <https://www.w3.org/TR/webrtc/#dom-datachannel-bufferedamountlowthreshold>
    fn SetBufferedAmountLowThreshold(&self, value: u32) {
        self.buffered_amount_low_threshold.set(value);
    }

    /// <https://www.w3.org/TR/webrtc/#dom-rtcdatachannel-close>
    fn Close(&self) {
        let state = self.ready_state.get();
        if matches!(
            state,
            RTCDataChannelState::Connecting | RTCDataChannelState::Open
        ) {
            self.ready_state.set(RTCDataChannelState::Closing);
            self.peer_connection.call().close_channel(self.channel);
        }
    }

    /// <https://www.w3.org/TR/webrtc/#dom-datachannel-binarytype>
    fn BinaryType(&self) -> DOMString {
        self.binary_type.borrow().clone().root()
    }

    /// <https://www.w3.org/TR/webrtc/#dom-datachannel-binarytype>
    fn SetBinaryType(&self, value: DOMString) -> Fallible<()> {
        // Other values are ignored, as in web sockets.
        if value == "blob" || value == "arraybuffer" {
            *self.binary_type.borrow_mut() = value.traced();
        }
        Ok(())
    }

    /// <https://www.w3.org/TR/webrtc/#dom-rtcdatachannel-send>
    fn Send(&self, data: USVString) -> Fallible<()> {
        self.send(&SendSource::String(&data))
    }

    /// <https://www.w3.org/TR/webrtc/#dom-rtcdatachannel-send!overload-1>
    fn Send_(&self, data: &Blob) -> Fallible<()> {
        self.send(&SendSource::Blob(data))
    }

    /// <https://www.w3.org/TR/webrtc/#dom-rtcdatachannel-send!overload-2>
    fn Send__(&self, data: CustomAutoRooterGuard<ArrayBuffer>) -> Fallible<()> {
        self.send(&SendSource::ArrayBuffer(data))
    }

    /// <https://www.w3.org/TR/webrtc/#dom-rtcdatachannel-send!overload-3>
    fn Send___(&self, data: CustomAutoRooterGuard<ArrayBufferView>) -> Fallible<()> {
        self.send(&SendSource::ArrayBufferView(data))
    }
}
