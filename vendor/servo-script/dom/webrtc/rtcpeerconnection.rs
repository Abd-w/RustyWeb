/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

//! RustyWeb's own version: `rustyweb_media::call` does the work, and this shows it to pages.

use std::cell::{Cell, OnceCell};
use std::collections::HashMap;
use std::ffi::CString;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use dom_struct::dom_struct;
use js::context::JSContext;
use js::conversions::ToJSValConvertible;
use js::jsval::{ObjectValue, UndefinedValue};
use js::realm::CurrentRealm;
use js::rust::HandleObject;
use js::rust::wrappers2::{MapSet, NewMapObject};
use rustyweb_media::call::{
    Call, CallError, Change, ChannelId, ChannelSettings, Connected, Description, DescriptionKind,
    Direction, Event as CallEvent, Gathering, LineId, Server as CallServer, Settings, Signaling,
    Stat, Value, Wish,
};
use rustyweb_media::live::{Kind, Track};
use script_bindings::cell::DomRefCell;
use script_bindings::js::{JS_DefineProperty, JS_NewObject, PropertyFlags};
use script_bindings::match_domstring_ascii;
use script_bindings::reflector::reflect_dom_object_with_proto;
use servo_media::streams::{MediaStreamType, live};
use servo_url::ServoUrl;
use stylo_atoms::Atom;

use crate::dom::bindings::codegen::Bindings::MediaStreamBinding::MediaStreamMethods;
use crate::dom::bindings::codegen::Bindings::MediaStreamTrackBinding::MediaStreamTrackMethods;
use crate::dom::bindings::codegen::Bindings::RTCDataChannelBinding::RTCDataChannelInit;
use crate::dom::bindings::codegen::Bindings::RTCIceCandidateBinding::RTCIceCandidateInit;
use crate::dom::bindings::codegen::Bindings::RTCPeerConnectionBinding::{
    RTCAnswerOptions, RTCBundlePolicy, RTCConfiguration, RTCIceConnectionState,
    RTCIceCredentialType, RTCIceGatheringState, RTCIceServer, RTCIceTransportPolicy,
    RTCOfferOptions, RTCPeerConnectionMethods, RTCPeerConnectionState, RTCRtcpMuxPolicy,
    RTCRtpTransceiverInit, RTCSignalingState,
};
use crate::dom::bindings::codegen::Bindings::RTCSessionDescriptionBinding::{
    RTCLocalSessionDescriptionInit, RTCSdpType, RTCSessionDescriptionInit,
    RTCSessionDescriptionMethods,
};
use crate::dom::bindings::codegen::Bindings::WindowBinding::WindowMethods;
use crate::dom::bindings::codegen::UnionTypes::{MediaStreamTrackOrString, StringOrStringSequence};
use crate::dom::bindings::error::{Error, ErrorResult, Fallible};
use crate::dom::bindings::inheritance::Castable;
use crate::dom::bindings::refcounted::{Trusted, TrustedPromise};
use crate::dom::bindings::reflector::DomGlobal;
use crate::dom::bindings::root::{Dom, DomRoot, MutNullableDom};
use crate::dom::bindings::str::{DOMString, USVString};
use crate::dom::event::Event;
use crate::dom::eventtarget::EventTarget;
use crate::dom::media::mediastreamtrack::{add_call, has_devices};
use crate::dom::mediastream::MediaStream;
use crate::dom::mediastreamtrack::MediaStreamTrack;
use crate::dom::rtcdatachannel::RTCDataChannel;
use crate::dom::rtcdatachannelevent::RTCDataChannelEvent;
use crate::dom::rtcicecandidate::RTCIceCandidate;
use crate::dom::rtcpeerconnectioniceevent::RTCPeerConnectionIceEvent;
use crate::dom::rtcrtpreceiver::RTCRtpReceiver;
use crate::dom::rtcrtpsender::{Encoding, RTCRtpSender};
use crate::dom::rtcrtptransceiver::{RTCRtpTransceiver, to_media};
use crate::dom::rtcsessiondescription::RTCSessionDescription;
use crate::dom::rtctrackevent::RTCTrackEvent;
use crate::dom::window::Window;
use crate::dom::{Promise, RootedPromise};
use crate::realms::enter_auto_realm;
use crate::tasks::task_source::SendableTaskSource;

/// What a page wants to know the numbers of.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum StatsOf {
    All,
    Sender(LineId),
    Receiver(LineId),
}

/// What the page configured, without types that belong to JavaScript.
#[derive(Clone, JSTraceable, MallocSizeOf)]
struct Configuration {
    servers: Vec<Server>,
    ice_transport: RTCIceTransportPolicy,
    bundle: RTCBundlePolicy,
    rtcp_mux: RTCRtcpMuxPolicy,
    pool_size: u8,
}

#[derive(Clone, JSTraceable, MallocSizeOf)]
struct Server {
    urls: Vec<String>,
    username: Option<String>,
    credential: Option<String>,
}

impl Configuration {
    /// <https://w3c.github.io/webrtc-pc/#set-the-configuration>
    fn read(configuration: &RTCConfiguration) -> Fallible<Self> {
        let servers = configuration.iceServers.iter().flatten();
        Ok(Self {
            servers: servers.map(Server::read).collect::<Fallible<_>>()?,
            ice_transport: configuration.iceTransportPolicy,
            bundle: configuration.bundlePolicy,
            rtcp_mux: configuration.rtcpMuxPolicy,
            pool_size: configuration.iceCandidatePoolSize,
        })
    }

    fn write(&self) -> RTCConfiguration {
        let servers = self.servers.iter().map(|server| RTCIceServer {
            urls: StringOrStringSequence::StringSequence(
                server.urls.iter().cloned().map(DOMString::from).collect(),
            ),
            username: server.username.clone().map(DOMString::from),
            credential: server.credential.clone().map(DOMString::from),
            credentialType: RTCIceCredentialType::Password,
        });
        RTCConfiguration {
            iceServers: Some(servers.collect()),
            iceTransportPolicy: self.ice_transport,
            bundlePolicy: self.bundle,
            rtcpMuxPolicy: self.rtcp_mux,
            iceCandidatePoolSize: self.pool_size,
            peerIdentity: None,
        }
    }
}

impl Server {
    fn read(server: &RTCIceServer) -> Fallible<Self> {
        let urls: Vec<String> = match &server.urls {
            StringOrStringSequence::String(url) => vec![url.to_string()],
            StringOrStringSequence::StringSequence(urls) => {
                urls.iter().map(|url| url.to_string()).collect()
            },
        };
        if urls.is_empty() {
            return Err(Error::Syntax(Some("a server has no address".into())));
        }
        for url in &urls {
            let parsed = ServoUrl::parse(url)
                .map_err(|_| Error::Syntax(Some(format!("{url} is no address"))))?;
            match parsed.scheme() {
                "stun" | "stuns" => {},
                "turn" | "turns" => {
                    if server.username.is_none() || server.credential.is_none() {
                        let text = "a relay needs a user name and a password";
                        return Err(Error::InvalidAccess(Some(text.into())));
                    }
                },
                _ => {
                    let text = format!("{url} is no server for calls");
                    return Err(Error::Syntax(Some(text)));
                },
            }
        }
        Ok(Self {
            urls,
            username: server.username.as_ref().map(|text| text.to_string()),
            credential: server.credential.as_ref().map(|text| text.to_string()),
        })
    }
}

fn page_error(error: CallError) -> Error {
    let text = Some(error.to_string());
    match error {
        CallError::State(_) => Error::InvalidState(text),
        CallError::Text(_) => Error::Operation(text),
        CallError::Unsupported(_) => Error::NotSupported(text),
    }
}

fn from_page(kind: RTCSdpType) -> Fallible<DescriptionKind> {
    match kind {
        RTCSdpType::Offer => Ok(DescriptionKind::Offer),
        RTCSdpType::Answer => Ok(DescriptionKind::Answer),
        RTCSdpType::Rollback => Ok(DescriptionKind::Rollback),
        RTCSdpType::Pranswer => {
            let text = "Provisional answers do not work yet.".into();
            Err(Error::NotSupported(Some(text)))
        },
    }
}

fn to_page(kind: DescriptionKind) -> RTCSdpType {
    match kind {
        DescriptionKind::Offer => RTCSdpType::Offer,
        DescriptionKind::Answer => RTCSdpType::Answer,
        DescriptionKind::Rollback => RTCSdpType::Rollback,
    }
}

/// The current description and the one that waits for the other side.
#[derive(JSTraceable, MallocSizeOf)]
#[cfg_attr(crown, crown::unrooted_must_root_lint::must_root)]
struct Descriptions {
    current: MutNullableDom<RTCSessionDescription>,
    pending: MutNullableDom<RTCSessionDescription>,
}

impl Descriptions {
    fn new() -> Self {
        Self {
            current: Default::default(),
            pending: Default::default(),
        }
    }

    fn newest(&self) -> Option<DomRoot<RTCSessionDescription>> {
        self.pending.get().or_else(|| self.current.get())
    }

    fn set(&self, cx: &mut JSContext, window: &Window, new: [Option<Description>; 2]) {
        for (place, new) in [&self.current, &self.pending].into_iter().zip(new) {
            let new = new.map(|new| {
                let kind = to_page(new.kind);
                RTCSessionDescription::new(cx, window, None, kind, new.text.into())
            });
            place.set(new.as_deref());
        }
    }

    /// The newest one has more addresses now.
    fn set_text(&self, cx: &mut JSContext, window: &Window, text: Option<String>) {
        let Some(text) = text else { return };
        let place = if self.pending.get().is_some() {
            &self.pending
        } else {
            &self.current
        };
        if let Some(old) = place.get() {
            let new = RTCSessionDescription::new(cx, window, None, old.Type(), text.into());
            place.set(Some(&new));
        }
    }
}

#[dom_struct]
pub(crate) struct RTCPeerConnection {
    eventtarget: EventTarget,
    /// Set right after this object was made.
    #[no_trace]
    #[ignore_malloc_size_of = "It has its own thread"]
    call: OnceCell<Arc<Call>>,
    is_closed: Cell<bool>,
    configuration: DomRefCell<Configuration>,
    local: Descriptions,
    remote: Descriptions,
    gathering_state: Cell<RTCIceGatheringState>,
    ice_connection_state: Cell<RTCIceConnectionState>,
    connection_state: Cell<RTCPeerConnectionState>,
    signaling_state: Cell<RTCSignalingState>,
    transceivers: DomRefCell<Vec<Dom<RTCRtpTransceiver>>>,
    /// The streams that the other side has its tracks in.
    remote_streams: DomRefCell<Vec<Dom<MediaStream>>>,
    #[ignore_malloc_size_of = "small"]
    data_channels: DomRefCell<HashMap<ChannelId, Dom<RTCDataChannel>>>,
}

/// Brings what the call tells to the thread of the page.
#[derive(Clone)]
struct Messenger {
    connection: Trusted<RTCPeerConnection>,
    task_source: SendableTaskSource,
}

impl Messenger {
    /// Does nothing if the call was closed, so promises stay open then, as the standard wants it.
    fn queue(&self, act: impl FnOnce(&mut CurrentRealm, &RTCPeerConnection) + Send + 'static) {
        let connection = self.connection.clone();
        self.task_source.queue(task!(news_of_call: move |cx| {
            let connection = connection.root();
            if connection.is_closed() {
                return;
            }
            let global = connection.global();
            let mut realm = enter_auto_realm(cx, &*global);
            act(&mut realm.current_realm(), &connection);
        }));
    }

    /// Something that settles a promise when the call is done with it.
    fn settle<T: Send + 'static>(
        self,
        promise: &RootedPromise,
        act: impl FnOnce(&mut CurrentRealm, &RTCPeerConnection, T, &RootedPromise) + Send + 'static,
    ) -> impl FnOnce(Result<T, CallError>) + Send + 'static {
        let promise = TrustedPromise::new(promise);
        move |result| {
            self.queue(move |cx, connection| {
                let promise = promise.root(cx);
                match result {
                    Ok(value) => act(cx, connection, value, &promise),
                    Err(error) => promise.reject_error(cx, page_error(error)),
                }
            });
        }
    }
}

impl RTCPeerConnection {
    fn new(
        cx: &mut JSContext,
        window: &Window,
        proto: Option<HandleObject>,
        configuration: Configuration,
    ) -> Fallible<DomRoot<RTCPeerConnection>> {
        let connection = RTCPeerConnection {
            eventtarget: EventTarget::new_inherited(),
            call: OnceCell::new(),
            is_closed: Cell::new(false),
            configuration: DomRefCell::new(configuration),
            local: Descriptions::new(),
            remote: Descriptions::new(),
            gathering_state: Cell::new(RTCIceGatheringState::New),
            ice_connection_state: Cell::new(RTCIceConnectionState::New),
            connection_state: Cell::new(RTCPeerConnectionState::New),
            signaling_state: Cell::new(RTCSignalingState::Stable),
            transceivers: DomRefCell::new(vec![]),
            remote_streams: DomRefCell::new(vec![]),
            data_channels: DomRefCell::new(HashMap::new()),
        };
        let this = reflect_dom_object_with_proto(cx, Box::new(connection), window, proto);
        // The call keeps this object until it is closed, or the user leaves the page.
        let messenger = this.messenger();
        let listener = move |event| {
            messenger.queue(move |cx, connection| connection.tell(cx, event));
        };
        let settings = this.settings();
        let make = move || Call::new(settings, Box::new(listener));
        match add_call(window.pipeline_id(), make) {
            Ok(call) => {
                let _ = this.call.set(call);
                Ok(this)
            },
            Err(text) => {
                // The page never gets this object.
                this.is_closed.set(true);
                Err(Error::Operation(Some(text)))
            },
        }
    }

    pub(crate) fn call(&self) -> &Call {
        self.call.get().expect("it was set in the beginning")
    }

    pub(crate) fn is_closed(&self) -> bool {
        self.is_closed.get()
    }

    fn check_open(&self) -> ErrorResult {
        if self.is_closed() {
            return Err(Error::InvalidState(Some("The call was closed.".into())));
        }
        Ok(())
    }

    fn messenger(&self) -> Messenger {
        let global = self.global();
        Messenger {
            connection: Trusted::new(self),
            task_source: global.task_manager().networking_task_source().into(),
        }
    }

    fn settings(&self) -> Settings {
        let configuration = self.configuration.borrow();
        let servers = configuration.servers.iter().flat_map(|server| {
            server.urls.iter().map(|url| CallServer {
                url: url.clone(),
                user: server.username.clone().unwrap_or_default(),
                password: server.credential.clone().unwrap_or_default(),
            })
        });
        Settings {
            servers: servers.collect(),
            shows_addresses: has_devices(self.global().pipeline_id()),
            only_relays: configuration.ice_transport == RTCIceTransportPolicy::Relay,
        }
    }

    fn fire(&self, cx: &mut JSContext, name: &str) {
        self.upcast::<EventTarget>()
            .fire_event(cx, Atom::from(name));
    }

    /// The transceivers that still do something.
    fn transceivers(&self) -> Vec<DomRoot<RTCRtpTransceiver>> {
        let transceivers = self.transceivers.borrow();
        transceivers
            .iter()
            .filter(|transceiver| !transceiver.is_over())
            .map(|transceiver| DomRoot::from_ref(&**transceiver))
            .collect()
    }

    fn transceiver(&self, line: LineId) -> Option<DomRoot<RTCRtpTransceiver>> {
        let transceivers = self.transceivers.borrow();
        let mut transceivers = transceivers.iter();
        transceivers
            .find(|transceiver| transceiver.line() == line)
            .map(|transceiver| DomRoot::from_ref(&**transceiver))
    }

    pub(crate) fn is_stopped(&self, line: LineId) -> bool {
        self.transceiver(line)
            .is_none_or(|transceiver| transceiver.is_stopped())
    }

    fn add_transceiver(
        &self,
        cx: &mut JSContext,
        (line, coming): (LineId, Track),
        direction: Direction,
        track: Option<&MediaStreamTrack>,
        encoding: Encoding,
    ) -> DomRoot<RTCRtpTransceiver> {
        let global = self.global();
        let coming = MediaStreamTrack::new_remote(cx, &global, coming);
        let sender = RTCRtpSender::new(cx, &global, self, line, coming.ty(), track, encoding);
        let receiver = RTCRtpReceiver::new(cx, &global, self, line, &coming);
        let transceiver = RTCRtpTransceiver::new(cx, &global, direction, &sender, &receiver);
        self.transceivers
            .borrow_mut()
            .push(Dom::from_ref(&*transceiver));
        transceiver
    }

    /// Asks the call for a new line with this track.
    fn add_line(
        &self,
        cx: &mut JSContext,
        ty: MediaStreamType,
        track: Option<&MediaStreamTrack>,
        direction: Direction,
        streams: Vec<String>,
        encoding: Option<Encoding>,
    ) -> DomRoot<RTCRtpTransceiver> {
        let line = self.call().add_line(Wish {
            kind: match ty {
                MediaStreamType::Video => Kind::Picture,
                MediaStreamType::Audio => Kind::Sound,
            },
            direction,
            track: track.and_then(|track| live::track(&track.id())),
            track_name: track.map_or_else(
                || uuid::Uuid::new_v4().to_string(),
                |track| track.Id().to_string(),
            ),
            streams,
            // Only lines of `addTrack` may be used for an offer of the other side.
            is_shared: encoding.is_none(),
        });
        let encoding = encoding.unwrap_or(Encoding::largest(&[]));
        self.add_transceiver(cx, line, direction, track, encoding)
    }

    /// Something happened in the call.
    fn tell(&self, cx: &mut CurrentRealm, event: CallEvent) {
        let global = self.global();
        let window = global.as_window();
        match event {
            CallEvent::NegotiationNeeded => {
                if self.signaling_state.get() == RTCSignalingState::Stable {
                    self.fire(cx, "negotiationneeded");
                }
            },
            CallEvent::Candidate {
                candidate,
                mid,
                ufrag,
                local,
            } => {
                self.local.set_text(cx, window, local);
                let mid = Some(mid.into());
                let ufrag = Some(ufrag.into());
                // Everything goes through the way of the first line.
                let candidate =
                    RTCIceCandidate::new(cx, window, candidate.into(), mid, Some(0), ufrag);
                self.fire_candidate(cx, Some(&candidate));
            },
            CallEvent::Gathering(state, local) => {
                self.local.set_text(cx, window, local);
                let state = match state {
                    Gathering::New => RTCIceGatheringState::New,
                    Gathering::Gathering => RTCIceGatheringState::Gathering,
                    Gathering::Complete => RTCIceGatheringState::Complete,
                };
                if self.gathering_state.replace(state) == state {
                    return;
                }
                self.fire(cx, "icegatheringstatechange");
                if state == RTCIceGatheringState::Complete && !self.is_closed() {
                    self.fire_candidate(cx, None);
                }
            },
            CallEvent::Ice(state) => {
                let state = match state {
                    Connected::New => RTCIceConnectionState::New,
                    Connected::Checking => RTCIceConnectionState::Checking,
                    Connected::Connected => RTCIceConnectionState::Connected,
                    Connected::Disconnected => RTCIceConnectionState::Disconnected,
                    Connected::Failed => RTCIceConnectionState::Failed,
                };
                if self.ice_connection_state.replace(state) != state {
                    self.fire(cx, "iceconnectionstatechange");
                }
            },
            CallEvent::Connection(state) => {
                let state = match state {
                    Connected::New => RTCPeerConnectionState::New,
                    Connected::Checking => RTCPeerConnectionState::Connecting,
                    Connected::Connected => RTCPeerConnectionState::Connected,
                    Connected::Disconnected => RTCPeerConnectionState::Disconnected,
                    Connected::Failed => RTCPeerConnectionState::Failed,
                };
                if self.connection_state.replace(state) != state {
                    self.fire(cx, "connectionstatechange");
                }
            },
            CallEvent::Receiving(line) => {
                if let Some(transceiver) = self.transceiver(line) {
                    transceiver.receiver().track().set_muted(cx, false);
                }
            },
            CallEvent::NewChannel(id, settings, number) => {
                let channel = RTCDataChannel::new(cx, &global, self, id, &settings, number);
                self.add_channel(id, &channel);
                // Pages send something right away.
                channel.set_open(number);
                let name = atom!("datachannel");
                let event = RTCDataChannelEvent::new(cx, window, name, false, false, &channel);
                event.upcast::<Event>().fire(cx, self.upcast());
            },
            CallEvent::ChannelOpen(id, number) => {
                if let Some(channel) = self.channel(id) {
                    channel.on_open(cx, number);
                }
            },
            CallEvent::ChannelClosed(id) => {
                if let Some(channel) = self.channel(id) {
                    self.data_channels.borrow_mut().remove(&id);
                    channel.on_close(cx);
                }
            },
            CallEvent::Message {
                channel,
                is_text,
                data,
            } => {
                if let Some(channel) = self.channel(channel) {
                    channel.on_message(cx, is_text, data);
                }
            },
            CallEvent::Sent(id, bytes) => {
                if let Some(channel) = self.channel(id) {
                    channel.on_sent(cx, bytes);
                }
            },
        }
    }

    fn fire_candidate(&self, cx: &mut JSContext, candidate: Option<&RTCIceCandidate>) {
        let global = self.global();
        let window = global.as_window();
        let name = atom!("icecandidate");
        let event = RTCPeerConnectionIceEvent::new(cx, window, name, candidate, None, true);
        event.upcast::<Event>().fire(cx, self.upcast());
    }

    fn add_channel(&self, id: ChannelId, channel: &RTCDataChannel) {
        self.data_channels
            .borrow_mut()
            .insert(id, Dom::from_ref(channel));
    }

    fn channel(&self, id: ChannelId) -> Option<DomRoot<RTCDataChannel>> {
        let channels = self.data_channels.borrow();
        channels.get(&id).map(|channel| DomRoot::from_ref(&**channel))
    }

    fn remote_streams(&self) -> Vec<DomRoot<MediaStream>> {
        let streams = self.remote_streams.borrow();
        let streams = streams.iter();
        streams.map(|stream| DomRoot::from_ref(&**stream)).collect()
    }

    /// The stream of the other side with this name.
    fn remote_stream(&self, cx: &mut JSContext, name: String) -> DomRoot<MediaStream> {
        let name = DOMString::from(name);
        let mut known = self.remote_streams().into_iter();
        let known = known.find(|stream| stream.Id() == name);
        if let Some(known) = known {
            return known;
        }
        let stream = MediaStream::new_remote(cx, &self.global(), name);
        self.remote_streams
            .borrow_mut()
            .push(Dom::from_ref(&*stream));
        stream
    }

    /// Shows the page what a description changed.
    ///
    /// <https://w3c.github.io/webrtc-pc/#set-the-session-description>
    fn apply(&self, cx: &mut CurrentRealm, change: Change, promise: &RootedPromise) {
        let global = self.global();
        let window = global.as_window();
        self.local.set(cx, window, change.local);
        self.remote.set(cx, window, change.remote);
        for (line, track) in change.new_lines {
            let encoding = Encoding::largest(&[]);
            self.add_transceiver(cx, (line, track), Direction::RECEIVE, None, encoding);
        }
        let mut stopped = Vec::new();
        for state in &change.lines {
            if let Some(transceiver) = self.transceiver(state.id) &&
                transceiver.update(state)
            {
                stopped.push(transceiver);
            }
        }
        let signaling = match change.signaling {
            Signaling::Stable => RTCSignalingState::Stable,
            Signaling::HaveLocalOffer => RTCSignalingState::Have_local_offer,
            Signaling::HaveRemoteOffer => RTCSignalingState::Have_remote_offer,
        };
        let has_changed = self.signaling_state.replace(signaling) != signaling;

        // Everything is as the page may expect it before the first event.
        let mut started = Vec::new();
        for (line, names) in change.started {
            let Some(transceiver) = self.transceiver(line) else {
                continue;
            };
            let names = names.into_iter();
            let streams: Vec<_> = names.map(|name| self.remote_stream(cx, name)).collect();
            started.push((transceiver, streams));
        }
        if has_changed {
            self.fire(cx, "signalingstatechange");
        }
        for transceiver in stopped {
            let track = transceiver.receiver().track();
            track
                .upcast::<EventTarget>()
                .fire_event(cx, atom!("ended"));
        }
        for transceiver in change.ended.iter().filter_map(|line| self.transceiver(*line)) {
            let track = transceiver.receiver().track();
            track.set_muted(cx, true);
            for stream in self.remote_streams() {
                stream.change_track(cx, track, false);
            }
        }
        for (transceiver, streams) in &started {
            for stream in streams {
                stream.change_track(cx, transceiver.receiver().track(), true);
            }
        }
        for (transceiver, streams) in &started {
            if self.is_closed() {
                return;
            }
            let event = RTCTrackEvent::new(cx, window, transceiver, streams);
            event.upcast::<Event>().fire(cx, self.upcast());
        }
        if !self.is_closed() {
            promise.resolve_native(cx, &());
        }
    }

    pub(crate) fn stats(&self, cx: &mut JSContext, of: StatsOf) -> RootedPromise {
        let promise = Promise::new(cx, &self.global());
        if self.is_closed() {
            // What was measured is gone.
            resolve_with_stats(cx, &promise, &[]);
            return promise;
        }
        let messenger = self.messenger();
        let waiting = TrustedPromise::new(&promise);
        self.call().measure(move |mut stats| {
            messenger.queue(move |cx, connection| {
                let (line, other) = match of {
                    StatsOf::All => (None, ""),
                    StatsOf::Sender(line) => (Some(line), "inbound-rtp"),
                    StatsOf::Receiver(line) => (Some(line), "outbound-rtp"),
                };
                if let Some(line) = line {
                    let mid = connection.transceiver(line).and_then(|line| line.mid());
                    stats.retain(|stat| stat.kind != other && belongs_to(stat, mid.as_deref()));
                }
                let promise = waiting.root(cx);
                resolve_with_stats(cx, &promise, &stats);
            });
        });
        promise
    }
}

/// Whether it is about this line, or about all.
fn belongs_to(stat: &Stat, mid: Option<&str>) -> bool {
    let own = stat.values.iter().find(|(name, _)| *name == "mid");
    match own {
        Some((_, Value::Text(own))) => Some(own.as_str()) == mid,
        _ => true,
    }
}

/// <https://w3c.github.io/webrtc-pc/#rtcstatsreport-object>
///
/// The report is a `Map`, which has all that pages use of the real thing.
#[expect(unsafe_code)]
fn resolve_with_stats(cx: &mut JSContext, promise: &RootedPromise, stats: &[Stat]) {
    let time = SystemTime::now().duration_since(UNIX_EPOCH);
    let time = time.map_or(0., |time| time.as_secs_f64() * 1e3);
    rooted!(&in(cx) let map = unsafe { NewMapObject(cx) });
    if map.is_null() {
        return promise.reject_error(cx, Error::Operation(None));
    }
    for stat in stats {
        rooted!(&in(cx) let object = JS_NewObject(cx, None));
        if object.is_null() {
            return promise.reject_error(cx, Error::Operation(None));
        }
        rooted!(&in(cx) let mut value = UndefinedValue());
        let common = [
            ("id", Value::Text(stat.id.clone())),
            ("type", Value::Text(stat.kind.into())),
            ("timestamp", Value::Number(time)),
        ];
        for (name, content) in common.iter().chain(&stat.values) {
            match content {
                Value::Number(number) => number.to_jsval(cx, value.handle_mut()),
                Value::Text(text) => text.to_jsval(cx, value.handle_mut()),
                Value::Bool(is_so) => is_so.to_jsval(cx, value.handle_mut()),
            }
            let name = CString::new(*name).expect("the names are ours");
            let flags = PropertyFlags::ENUMERABLE |
                PropertyFlags::WRITABLE |
                PropertyFlags::CONFIGURABLE;
            JS_DefineProperty(cx, object.handle(), &name, value.handle(), flags);
        }
        rooted!(&in(cx) let mut key = UndefinedValue());
        stat.id.to_jsval(cx, key.handle_mut());
        rooted!(&in(cx) let entry = ObjectValue(object.get()));
        if !unsafe { MapSet(cx, map.handle(), key.handle(), entry.handle()) } {
            return promise.reject_error(cx, Error::Operation(None));
        }
    }
    rooted!(&in(cx) let map = ObjectValue(map.get()));
    promise.resolve(cx, map.handle());
}

impl RTCPeerConnectionMethods<crate::DomTypeHolder> for RTCPeerConnection {
    /// <https://w3c.github.io/webrtc-pc/#dom-peerconnection>
    fn Constructor(
        cx: &mut JSContext,
        window: &Window,
        proto: Option<HandleObject>,
        configuration: &RTCConfiguration,
    ) -> Fallible<DomRoot<RTCPeerConnection>> {
        if !window.Document().is_fully_active() {
            return Err(Error::InvalidState(None));
        }
        RTCPeerConnection::new(cx, window, proto, Configuration::read(configuration)?)
    }

    // https://w3c.github.io/webrtc-pc/#dom-rtcpeerconnection-icecandidate
    event_handler!(icecandidate, GetOnicecandidate, SetOnicecandidate);

    // https://w3c.github.io/webrtc-pc/#dom-rtcpeerconnection-onicecandidateerror
    event_handler!(
        icecandidateerror,
        GetOnicecandidateerror,
        SetOnicecandidateerror
    );

    // https://www.w3.org/TR/webrtc/#dom-rtcpeerconnection-ontrack
    event_handler!(track, GetOntrack, SetOntrack);

    // https://w3c.github.io/webrtc-pc/#dom-rtcpeerconnection-iceconnectionstatechange
    event_handler!(
        iceconnectionstatechange,
        GetOniceconnectionstatechange,
        SetOniceconnectionstatechange
    );

    // https://w3c.github.io/webrtc-pc/#dom-rtcpeerconnection-onconnectionstatechange
    event_handler!(
        connectionstatechange,
        GetOnconnectionstatechange,
        SetOnconnectionstatechange
    );

    // https://w3c.github.io/webrtc-pc/#dom-rtcpeerconnection-icegatheringstatechange
    event_handler!(
        icegatheringstatechange,
        GetOnicegatheringstatechange,
        SetOnicegatheringstatechange
    );

    // https://w3c.github.io/webrtc-pc/#dom-rtcpeerconnection-onnegotiationneeded
    event_handler!(
        negotiationneeded,
        GetOnnegotiationneeded,
        SetOnnegotiationneeded
    );

    // https://w3c.github.io/webrtc-pc/#dom-rtcpeerconnection-signalingstatechange
    event_handler!(
        signalingstatechange,
        GetOnsignalingstatechange,
        SetOnsignalingstatechange
    );

    // https://www.w3.org/TR/webrtc/#dom-rtcpeerconnection-ondatachannel
    event_handler!(datachannel, GetOndatachannel, SetOndatachannel);

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcpeerconnection-addicecandidate>
    fn AddIceCandidate(
        &self,
        cx: &mut CurrentRealm,
        candidate: &RTCIceCandidateInit,
    ) -> RootedPromise {
        let promise = Promise::new_in_realm(cx);
        if let Err(error) = self.check_open() {
            promise.reject_error(cx, error);
            return promise;
        }
        let text = candidate.candidate.to_string();
        if text.is_empty() {
            // There are no more. New ones could come at any time, so this changes nothing.
            promise.resolve_native(cx, &());
            return promise;
        }
        if candidate.sdpMid.is_none() && candidate.sdpMLineIndex.is_none() {
            let text = c"one of sdpMid and sdpMLineIndex must be set".to_owned();
            promise.reject_error(cx, Error::Type(text));
            return promise;
        }
        let done = self
            .messenger()
            .settle(&promise, |cx, _, (), promise| promise.resolve_native(cx, &()));
        self.call().add_candidate(text, done);
        promise
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcpeerconnection-createoffer>
    fn CreateOffer(&self, cx: &mut CurrentRealm, options: &RTCOfferOptions) -> RootedPromise {
        let promise = Promise::new_in_realm(cx);
        if let Err(error) = self.check_open() {
            promise.reject_error(cx, error);
            return promise;
        }
        // Old ways to say what this side wants to receive.
        for (ty, wish) in [
            (MediaStreamType::Audio, options.offerToReceiveAudio),
            (MediaStreamType::Video, options.offerToReceiveVideo),
        ] {
            let transceivers = self.transceivers().into_iter();
            let receiving: Vec<_> = transceivers
                .filter(|transceiver| {
                    transceiver.receiver().track().ty() == ty && transceiver.receives()
                })
                .collect();
            if wish == Some(true) && receiving.is_empty() {
                self.add_line(cx, ty, None, Direction::RECEIVE, vec![], None);
            } else if wish == Some(false) {
                for transceiver in receiving {
                    transceiver.stop_receiving();
                }
            }
        }
        let done = self
            .messenger()
            .settle(&promise, |cx, _, text: String, promise| {
                let offer = RTCSessionDescriptionInit {
                    type_: RTCSdpType::Offer,
                    sdp: text.into(),
                };
                promise.resolve_native(cx, &offer);
            });
        self.call().create_offer(options.iceRestart, done);
        promise
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcpeerconnection-createanswer>
    fn CreateAnswer(&self, cx: &mut CurrentRealm, _: &RTCAnswerOptions) -> RootedPromise {
        let promise = Promise::new_in_realm(cx);
        if let Err(error) = self.check_open() {
            promise.reject_error(cx, error);
            return promise;
        }
        let done = self
            .messenger()
            .settle(&promise, |cx, _, text: String, promise| {
                let answer = RTCSessionDescriptionInit {
                    type_: RTCSdpType::Answer,
                    sdp: text.into(),
                };
                promise.resolve_native(cx, &answer);
            });
        self.call().create_answer(done);
        promise
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcpeerconnection-setlocaldescription>
    ///
    /// The text of the page is not read: only what this side made itself can be set.
    fn SetLocalDescription(
        &self,
        cx: &mut CurrentRealm,
        description: &RTCLocalSessionDescriptionInit,
    ) -> RootedPromise {
        let promise = Promise::new_in_realm(cx);
        let kind = self
            .check_open()
            .and_then(|()| description.type_.map(from_page).transpose());
        match kind {
            Ok(kind) => {
                // The user can have allowed a camera since the last time.
                self.call().set_settings(self.settings());
                let done = self
                    .messenger()
                    .settle(&promise, |cx, connection, change, promise| {
                        connection.apply(cx, change, promise);
                    });
                self.call().set_local(kind, done);
            },
            Err(error) => promise.reject_error(cx, error),
        }
        promise
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcpeerconnection-setremotedescription>
    fn SetRemoteDescription(
        &self,
        cx: &mut CurrentRealm,
        description: &RTCSessionDescriptionInit,
    ) -> RootedPromise {
        let promise = Promise::new_in_realm(cx);
        let kind = self
            .check_open()
            .and_then(|()| from_page(description.type_));
        match kind {
            Ok(kind) => {
                let text = description.sdp.to_string();
                let done = self
                    .messenger()
                    .settle(&promise, |cx, connection, change, promise| {
                        connection.apply(cx, change, promise);
                    });
                self.call().set_remote(Description { kind, text }, done);
            },
            Err(error) => promise.reject_error(cx, error),
        }
        promise
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-peerconnection-localdescription>
    fn GetLocalDescription(&self) -> Option<DomRoot<RTCSessionDescription>> {
        self.local.newest()
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-peerconnection-currentlocaldescription>
    fn GetCurrentLocalDescription(&self) -> Option<DomRoot<RTCSessionDescription>> {
        self.local.current.get()
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-peerconnection-pendinglocaldescription>
    fn GetPendingLocalDescription(&self) -> Option<DomRoot<RTCSessionDescription>> {
        self.local.pending.get()
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-peerconnection-remotedescription>
    fn GetRemoteDescription(&self) -> Option<DomRoot<RTCSessionDescription>> {
        self.remote.newest()
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-peerconnection-currentremotedescription>
    fn GetCurrentRemoteDescription(&self) -> Option<DomRoot<RTCSessionDescription>> {
        self.remote.current.get()
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-peerconnection-pendingremotedescription>
    fn GetPendingRemoteDescription(&self) -> Option<DomRoot<RTCSessionDescription>> {
        self.remote.pending.get()
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcpeerconnection-cantrickleicecandidates>
    fn GetCanTrickleIceCandidates(&self) -> Option<bool> {
        let remote = self.remote.newest()?;
        Some(remote.Sdp().to_string().contains("a=ice-options:trickle"))
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcpeerconnection-restartice>
    fn RestartIce(&self) {
        self.call().restart();
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcpeerconnection-getconfiguration>
    fn GetConfiguration(&self) -> RTCConfiguration {
        self.configuration.borrow().write()
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcpeerconnection-setconfiguration>
    fn SetConfiguration(&self, configuration: &RTCConfiguration) -> ErrorResult {
        self.check_open()?;
        let new = Configuration::read(configuration)?;
        let old = self.configuration.borrow().clone();
        if new.bundle != old.bundle || new.rtcp_mux != old.rtcp_mux {
            return Err(Error::InvalidModification(None));
        }
        *self.configuration.borrow_mut() = new;
        self.call().set_settings(self.settings());
        Ok(())
    }

    /// <https://www.w3.org/TR/webrtc/#dom-rtcpeerconnection-icegatheringstate>
    fn IceGatheringState(&self) -> RTCIceGatheringState {
        self.gathering_state.get()
    }

    /// <https://www.w3.org/TR/webrtc/#dom-rtcpeerconnection-iceconnectionstate>
    fn IceConnectionState(&self) -> RTCIceConnectionState {
        self.ice_connection_state.get()
    }

    /// <https://www.w3.org/TR/webrtc/#dom-peerconnection-connection-state>
    fn ConnectionState(&self) -> RTCPeerConnectionState {
        self.connection_state.get()
    }

    /// <https://www.w3.org/TR/webrtc/#dom-rtcpeerconnection-signalingstate>
    fn SignalingState(&self) -> RTCSignalingState {
        self.signaling_state.get()
    }

    /// <https://www.w3.org/TR/webrtc/#dom-rtcpeerconnection-close>
    fn Close(&self, _: &mut JSContext) {
        if self.is_closed.replace(true) {
            return;
        }
        self.call().close();
        self.signaling_state.set(RTCSignalingState::Closed);
        for transceiver in self.transceivers.borrow().iter() {
            transceiver.end();
        }
        for (_, channel) in self.data_channels.borrow_mut().drain() {
            channel.end();
        }
        self.ice_connection_state.set(RTCIceConnectionState::Closed);
        self.connection_state.set(RTCPeerConnectionState::Closed);
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcpeerconnection-getsenders>
    fn GetSenders(&self) -> Vec<DomRoot<RTCRtpSender>> {
        let transceivers = self.transceivers().into_iter();
        transceivers
            .map(|transceiver| DomRoot::from_ref(transceiver.sender()))
            .collect()
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcpeerconnection-getreceivers>
    fn GetReceivers(&self) -> Vec<DomRoot<RTCRtpReceiver>> {
        let transceivers = self.transceivers().into_iter();
        transceivers
            .map(|transceiver| DomRoot::from_ref(transceiver.receiver()))
            .collect()
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcpeerconnection-gettransceivers>
    fn GetTransceivers(&self) -> Vec<DomRoot<RTCRtpTransceiver>> {
        self.transceivers()
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcpeerconnection-addtrack>
    fn AddTrack(
        &self,
        cx: &mut JSContext,
        track: &MediaStreamTrack,
        streams: &[&MediaStream],
    ) -> Fallible<DomRoot<RTCRtpSender>> {
        self.check_open()?;
        let transceivers = self.transceivers();
        let is_sent = |transceiver: &DomRoot<RTCRtpTransceiver>| {
            let known = transceiver.sender().track();
            known.is_some_and(|known| *known == *track)
        };
        if transceivers.iter().any(is_sent) {
            let text = "This track is sent already.".into();
            return Err(Error::InvalidAccess(Some(text)));
        }
        let free = transceivers.iter().find(|transceiver| {
            transceiver.sender().track().is_none() &&
                transceiver.receiver().track().ty() == track.ty() &&
                !transceiver.is_stopped() &&
                !transceiver.has_sent()
        });
        let transceiver = match free {
            Some(free) => {
                free.sender().set_track(Some(track));
                free.sender().set_streams(streams);
                free.set_sends(true);
                free.clone()
            },
            None => {
                let names = streams.iter().map(|stream| stream.Id().to_string());
                let names = names.collect();
                self.add_line(cx, track.ty(), Some(track), Direction::BOTH, names, None)
            },
        };
        Ok(DomRoot::from_ref(transceiver.sender()))
    }

    /// Old pages use it instead of `addTrack`.
    fn AddStream(&self, cx: &mut JSContext, stream: &MediaStream) -> ErrorResult {
        self.check_open()?;
        for track in stream.GetTracks() {
            match self.AddTrack(cx, &track, &[stream]) {
                Ok(_) | Err(Error::InvalidAccess(_)) => {},
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcpeerconnection-removetrack>
    fn RemoveTrack(&self, sender: &RTCRtpSender) -> ErrorResult {
        self.check_open()?;
        if *sender.connection() != *self {
            let text = "The sender belongs to another call.".into();
            return Err(Error::InvalidAccess(Some(text)));
        }
        let Some(transceiver) = self.transceiver(sender.line()) else {
            return Ok(());
        };
        if sender.track().is_some() && !transceiver.is_stopped() {
            sender.set_track(None);
            transceiver.set_sends(false);
        }
        Ok(())
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcpeerconnection-addtransceiver>
    fn AddTransceiver(
        &self,
        cx: &mut JSContext,
        track_or_kind: MediaStreamTrackOrString,
        init: &RTCRtpTransceiverInit,
    ) -> Fallible<DomRoot<RTCRtpTransceiver>> {
        let (ty, track) = match track_or_kind {
            MediaStreamTrackOrString::MediaStreamTrack(track) => (track.ty(), Some(track)),
            MediaStreamTrackOrString::String(kind) => {
                let ty = match_domstring_ascii!(kind,
                    "audio" => MediaStreamType::Audio,
                    "video" => MediaStreamType::Video,
                    _ => return Err(Error::Type(c"the kind must be audio or video".to_owned())),
                );
                (ty, None)
            },
        };
        self.check_open()?;
        let Some(direction) = to_media(init.direction) else {
            return Err(Error::Type(c"it cannot be stopped from the start".to_owned()));
        };
        let names = init.streams.iter().map(|stream| stream.Id().to_string());
        let names = names.collect();
        let encoding = Some(Encoding::largest(&init.sendEncodings));
        Ok(self.add_line(cx, ty, track.as_deref(), direction, names, encoding))
    }

    /// <https://w3c.github.io/webrtc-pc/#dom-rtcpeerconnection-getstats>
    fn GetStats(&self, cx: &mut JSContext, selector: Option<&MediaStreamTrack>) -> RootedPromise {
        let Some(track) = selector else {
            return self.stats(cx, StatsOf::All);
        };
        let of = self.transceivers().iter().find_map(|transceiver| {
            let line = transceiver.line();
            let sent = transceiver.sender().track();
            if sent.is_some_and(|sent| *sent == *track) {
                Some(StatsOf::Sender(line))
            } else if *transceiver.receiver().track() == *track {
                Some(StatsOf::Receiver(line))
            } else {
                None
            }
        });
        match of {
            Some(of) => self.stats(cx, of),
            None => {
                let promise = Promise::new(cx, &self.global());
                promise.reject_error(cx, Error::InvalidAccess(None));
                promise
            },
        }
    }

    /// <https://www.w3.org/TR/webrtc/#dom-peerconnection-createdatachannel>
    fn CreateDataChannel(
        &self,
        cx: &mut JSContext,
        label: USVString,
        init: &RTCDataChannelInit,
    ) -> Fallible<DomRoot<RTCDataChannel>> {
        self.check_open()?;
        let wrong = |text: &std::ffi::CStr| Err(Error::Type(text.to_owned()));
        if label.0.len() > 65535 || init.protocol.0.len() > 65535 {
            return wrong(c"the names are too long");
        }
        if init.negotiated && init.id.is_none() {
            return wrong(c"a negotiated channel needs an id");
        }
        if init.maxPacketLifeTime.is_some() && init.maxRetransmits.is_some() {
            return wrong(c"only one of maxPacketLifeTime and maxRetransmits can be set");
        }
        if init.id == Some(65535) {
            return wrong(c"the id is too large");
        }
        let settings = ChannelSettings {
            label: label.0,
            protocol: init.protocol.0.clone(),
            is_ordered: init.ordered,
            most_time: init.maxPacketLifeTime,
            most_tries: init.maxRetransmits,
            number: init.id.filter(|_| init.negotiated),
        };
        let id = self.call().open_channel(settings.clone());
        let number = settings.number;
        let channel = RTCDataChannel::new(cx, &self.global(), self, id, &settings, number);
        self.add_channel(id, &channel);
        Ok(channel)
    }
}
