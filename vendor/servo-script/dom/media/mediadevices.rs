/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::hash::{BuildHasher, RandomState};
use std::sync::{Arc, LazyLock, Mutex};

use dom_struct::dom_struct;
use embedder_traits::AllowOrDeny;
use js::context::JSContext;
use js::realm::CurrentRealm;
use script_bindings::num::Finite;
use script_bindings::reflector::reflect_dom_object;
use servo_base::generic_channel::GenericCallback;
use servo_media::ServoMedia;
use servo_media::streams::MediaStreamType;
use servo_media::streams::capture::{Constrain, ConstrainRange, MediaTrackConstraintSet};
use servo_media::streams::device_monitor::{
    MediaDeviceInfo as Device, MediaDeviceKind as DeviceKind,
};
use servo_media::streams::registry::{MediaStreamId, get_stream, unregister_stream};

use crate::conversions::Convert;
use crate::dom::bindings::codegen::Bindings::MediaDevicesBinding::{
    ConstrainBooleanParameters, ConstrainDOMStringParameters, ConstrainDoubleRange, ConstrainULongRange, DoubleRange,
    MediaDevicesMethods, MediaStreamConstraints, MediaTrackConstraintSet as PageConstraintSet,
    MediaTrackConstraints, MediaTrackSupportedConstraints, ULongRange,
};
use crate::dom::bindings::codegen::Bindings::PermissionStatusBinding::{
    PermissionName, PermissionState,
};
use crate::dom::bindings::codegen::Bindings::WindowBinding::WindowMethods;
use crate::dom::bindings::codegen::UnionTypes::{
    BooleanOrConstrainBooleanParameters as ConstrainBoolean, BooleanOrMediaTrackConstraints, ClampedUnsignedLongOrConstrainULongRange as ConstrainULong,
    DoubleOrConstrainDoubleRange as ConstrainDouble, StringOrStringSequence,
    StringOrStringSequenceOrConstrainDOMStringParameters as ConstrainString,
};
use crate::dom::bindings::error::Error;
use crate::dom::bindings::refcounted::{Trusted, TrustedPromise};
use crate::dom::bindings::reflector::DomGlobal;
use crate::dom::bindings::root::DomRoot;
use crate::dom::bindings::str::DOMString;
use crate::dom::eventtarget::EventTarget;
use crate::dom::globalscope::GlobalScope;
use crate::dom::media::mediadeviceinfo::MediaDeviceInfo;
use crate::dom::media::mediastream::MediaStream;
use crate::dom::media::mediastreamtrack::{MediaStreamTrack, Visit};
use crate::dom::media::overconstrainederror::OverconstrainedError;
use crate::dom::permissions::{
    AsyncPermissionRequest, descriptor_permission_state, record_permission_request_result,
    request_permission_to_use_async,
};
use crate::dom::promise::{Promise, RootedPromise};

#[dom_struct]
pub(crate) struct MediaDevices {
    eventtarget: EventTarget,
}

/// What a page wants from one camera or microphone.
#[derive(Clone, Default)]
pub(crate) struct Wish {
    pub(crate) set: MediaTrackConstraintSet,
    /// Devices by the names that the page knows. The first one that is there is taken.
    ids: Vec<String>,
    /// Whether another device will not do.
    is_id_exact: bool,
    /// Whether the camera has to look in a certain direction, which is not known of any here.
    is_facing_exact: bool,
}

/// A call of `getUserMedia()` on its way.
struct Request {
    devices: Trusted<MediaDevices>,
    promise: TrustedPromise,
    visit: Visit,
    audio: Option<Wish>,
    video: Option<Wish>,
    /// The names for people and for the page of all devices.
    names: Vec<(String, String)>,
}

enum Refusal {
    Error(Error),
    /// The name of the constraint.
    Overconstrained(&'static str),
}

/// A track that a page gets.
struct Opened {
    id: MediaStreamId,
    ty: MediaStreamType,
    wish: Wish,
}

impl MediaDevices {
    pub(crate) fn new_inherited() -> MediaDevices {
        MediaDevices {
            eventtarget: EventTarget::new_inherited(),
        }
    }

    pub(crate) fn new(cx: &mut JSContext, global: &GlobalScope) -> DomRoot<MediaDevices> {
        reflect_dom_object(cx, Box::new(MediaDevices::new_inherited()), global)
    }

    /// The question to the user names the site of the tab, so frames of other sites must not ask.
    fn may_ask(&self) -> bool {
        let global = self.global();
        let window = global.as_window();
        if window.is_top_level() {
            return true;
        }
        let document = window.Document();
        window.top_level_document_if_local().is_some_and(|top| {
            top.origin().same_origin(&*document.origin())
        })
    }

    /// Looks for the devices, which takes too long for the thread of the page, and hands them to a task.
    fn find_devices(
        &self,
        act: impl FnOnce(&mut JSContext, Vec<Device>) + Send + 'static,
    ) {
        let task_source = self
            .global()
            .task_manager()
            .media_element_task_source()
            .to_sendable();
        in_parallel(move || {
            let found = ServoMedia::get().get_device_monitor().enumerate_devices();
            let found = found.unwrap_or_default();
            task_source.queue(task!(found_media_devices: move |cx| { act(cx, found) }));
        });
    }

    /// The name of a device for pages. The real one can contain a serial number, by which sites could recognize the
    /// user. So each site gets other names, which change when the browser starts again.
    fn page_id(&self, device_id: &str) -> String {
        static KEYS: LazyLock<[RandomState; 2]> = LazyLock::new(|| [(); 2].map(|_| RandomState::new()));
        let global = self.global();
        let origin = global.origin();
        let origin = origin.immutable().ascii_serialization();
        let [first, second] = &*KEYS;
        let name = (origin, device_id);
        format!("{:016x}{:016x}", first.hash_one(&name), second.hash_one(&name))
    }
}

fn in_parallel(act: impl FnOnce() + Send + 'static) {
    let started = std::thread::Builder::new()
        .name("MediaDevices".into())
        .spawn(act);
    if let Err(error) = started {
        warn!("Could not start a thread for media devices: {error}");
    }
}

impl Request {
    fn refuse(self, cx: &mut JSContext, refusal: Refusal) {
        let global = self.devices.root().global();
        let promise = self.promise.root(cx);
        match refusal {
            Refusal::Error(error) => promise.reject_error(cx, error),
            Refusal::Overconstrained(constraint) => {
                let error = OverconstrainedError::new(cx, &global, constraint);
                promise.reject_native(cx, &error);
            },
        }
    }

    fn refuse_after_visit(self, cx: &mut JSContext) {
        let text = "The user has left the page since.".into();
        self.refuse(cx, Refusal::Error(Error::NotAllowed(Some(text))));
    }

    /// Takes the devices that fit best. The user is only asked when there are some.
    fn choose(mut self, cx: &mut JSContext, found: &[Device]) {
        let devices = self.devices.root();
        let choose = |wish: &mut Option<Wish>, is_kind: fn(&DeviceKind) -> bool, name: &str| {
            let Some(wish) = wish else {
                return Ok(());
            };
            let ids: Vec<_> = found
                .iter()
                .filter(|device| is_kind(&device.kind))
                .map(|device| (&device.device_id, devices.page_id(&device.device_id)))
                .collect();
            if ids.is_empty() {
                let text = format!("There is no {name}.");
                return Err(Refusal::Error(Error::NotFound(Some(text))));
            }
            if wish.is_facing_exact {
                return Err(Refusal::Overconstrained("facingMode"));
            }
            let chosen = (wish.ids.iter()).find_map(|id| ids.iter().find(|(_, own)| own == id));
            if chosen.is_none() && wish.is_id_exact {
                return Err(Refusal::Overconstrained("deviceId"));
            }
            wish.set.device_id = chosen.map(|(id, _)| (*id).clone());
            Ok(())
        };
        let is_camera = |kind: &DeviceKind| matches!(kind, DeviceKind::VideoInput);
        let is_microphone = |kind: &DeviceKind| matches!(kind, DeviceKind::AudioInput);
        let chosen = choose(&mut self.video, is_camera, "camera")
            .and_then(|_| choose(&mut self.audio, is_microphone, "microphone"));
        self.names = (found.iter())
            .map(|device| (device.label.clone(), devices.page_id(&device.device_id)))
            .collect();
        match chosen {
            Ok(()) => self.ask_for_camera(cx),
            Err(refusal) => self.refuse(cx, refusal),
        }
    }

    fn ask_for_camera(self, cx: &mut JSContext) {
        if self.video.is_some() {
            self.ask(cx, PermissionName::Camera, Self::ask_for_microphone);
        } else {
            self.ask_for_microphone(cx);
        }
    }

    fn ask_for_microphone(self, cx: &mut JSContext) {
        if self.audio.is_some() {
            self.ask(cx, PermissionName::Microphone, Self::open);
        } else {
            self.open(cx);
        }
    }

    fn ask(self, cx: &mut JSContext, name: PermissionName, next: fn(Self, &mut JSContext)) {
        if self.visit.is_over() {
            return self.refuse_after_visit(cx);
        }
        let global = self.devices.root().global();
        let task_source = global
            .task_manager()
            .media_element_task_source()
            .to_sendable();
        let go_on = move |this: Self, cx: &mut JSContext, state| {
            if state == PermissionState::Granted {
                next(this, cx);
            } else {
                let text = "The user or the browser does not allow it.".into();
                this.refuse(cx, Refusal::Error(Error::NotAllowed(Some(text))));
            }
        };
        // Only the callback has it while the user is asked.
        let waiting = Arc::new(Mutex::new(Some(self)));
        let own = waiting.clone();
        let callback = GenericCallback::new(move |answer: Result<AllowOrDeny, _>| {
            let Some(this) = own.lock().unwrap().take() else {
                return;
            };
            task_source.queue(task!(media_permission_response: move |cx| {
                // The page runs again when the user comes back to it, but this was about the visit before.
                if this.visit.is_over() {
                    return this.refuse_after_visit(cx);
                }
                let global = this.devices.root().global();
                let state = match answer {
                    Ok(answer) => record_permission_request_result(name, &global, answer),
                    Err(_) => PermissionState::Denied,
                };
                go_on(this, cx, state);
            }));
        })
        .expect("Could not create callback in script.");
        if let AsyncPermissionRequest::Settled(state) =
            request_permission_to_use_async(name, &global, callback)
        {
            let this = waiting.lock().unwrap().take();
            if let Some(this) = this {
                go_on(this, cx, state);
            }
        }
    }

    fn open(self, _: &mut JSContext) {
        let task_source = self
            .devices
            .root()
            .global()
            .task_manager()
            .media_element_task_source()
            .to_sendable();
        in_parallel(move || {
            let mut opened = Vec::new();
            let mut refusal = None;
            let wishes = [
                (&self.audio, MediaStreamType::Audio),
                (&self.video, MediaStreamType::Video),
            ];
            for (wish, ty) in wishes {
                let Some(wish) = wish else {
                    continue;
                };
                match open(wish, ty) {
                    Ok(id) => {
                        self.visit.add(id);
                        let wish = wish.clone();
                        opened.push(Opened { id, ty, wish });
                    },
                    Err(reason) => {
                        refusal = Some(reason);
                        break;
                    },
                }
            }
            if refusal.is_some() {
                opened.drain(..).for_each(|opened| close(&opened.id));
            }
            task_source.queue(task!(opened_media_devices: move |cx| {
                match refusal {
                    Some(refusal) => self.refuse(cx, refusal),
                    None => self.resolve(cx, opened),
                }
            }));
        });
    }

    fn resolve(self, cx: &mut JSContext, opened: Vec<Opened>) {
        let devices = self.devices.root();
        let global = devices.global();
        let stream = MediaStream::new(cx, &global);
        for Opened { id, ty, wish } in opened {
            let device_id = match &wish.set.device_id {
                Some(id) => devices.page_id(id),
                // It was up to the browser. Only its name says which one it took.
                None => {
                    let label = get_stream(&id).map(|stream| stream.lock().unwrap().label());
                    let name = self.names.iter().find(|(name, _)| Some(name) == label.as_ref());
                    name.map(|(_, id)| id.clone()).unwrap_or_default()
                },
            };
            let track =
                MediaStreamTrack::new_captured(cx, &global, id, ty, device_id.into(), wish.set);
            stream.add_track(&track);
        }
        self.promise.root(cx).resolve_native(cx, &stream);
    }
}

fn open(wish: &Wish, ty: MediaStreamType) -> Result<MediaStreamId, Refusal> {
    let media = ServoMedia::get();
    let (id, name) = match ty {
        MediaStreamType::Audio => (media.create_audioinput_stream(wish.set.clone()), "microphone"),
        MediaStreamType::Video => (media.create_videoinput_stream(wish.set.clone()), "camera"),
    };
    let id = id.ok_or_else(|| {
        let text = format!("The {name} does not work, or another program uses it.");
        Refusal::Error(Error::NotReadable(Some(text)))
    })?;
    let settings = get_stream(&id).map(|stream| stream.lock().unwrap().settings());
    match settings.and_then(|settings| wish.set.broken_by(&settings)) {
        Some(constraint) => {
            close(&id);
            Err(Refusal::Overconstrained(constraint))
        },
        None => Ok(id),
    }
}

fn close(id: &MediaStreamId) {
    if let Some(stream) = get_stream(id) {
        stream.lock().unwrap().stop();
    }
    unregister_stream(id);
}

impl MediaDevicesMethods<crate::DomTypeHolder> for MediaDevices {
    /// <https://w3c.github.io/mediacapture-main/#dom-mediadevices-getsupportedconstraints>
    fn GetSupportedConstraints(&self) -> MediaTrackSupportedConstraints {
        MediaTrackSupportedConstraints {
            width: true,
            height: true,
            aspectRatio: true,
            frameRate: true,
            facingMode: true,
            deviceId: true,
            echoCancellation: true,
            autoGainControl: true,
            noiseSuppression: true,
        }
    }

    /// <https://w3c.github.io/mediacapture-main/#dom-mediadevices-getusermedia>
    fn GetUserMedia(
        &self,
        cx: &mut CurrentRealm,
        constraints: &MediaStreamConstraints,
    ) -> RootedPromise {
        let promise = Promise::new_in_realm(cx);
        let audio = Wish::from_page(&constraints.audio);
        let video = Wish::from_page(&constraints.video);
        if audio.is_none() && video.is_none() {
            let text = c"at least one of audio and video must be requested".to_owned();
            promise.reject_error(cx, Error::Type(text));
            return promise;
        }
        let global = self.global();
        if !global.as_window().Document().is_fully_active() {
            promise.reject_error(cx, Error::InvalidState(None));
            return promise;
        }
        if !self.may_ask() {
            let text = "Only the site of the tab can use cameras and microphones.".into();
            promise.reject_error(cx, Error::NotAllowed(Some(text)));
            return promise;
        }
        let request = Request {
            devices: Trusted::new(self),
            promise: TrustedPromise::new(&promise),
            visit: Visit::new(global.pipeline_id()),
            audio,
            video,
            names: Vec::new(),
        };
        self.find_devices(move |cx, found| request.choose(cx, &found));
        promise
    }

    /// <https://w3c.github.io/mediacapture-main/#dom-mediadevices-enumeratedevices>
    fn EnumerateDevices(&self, cx: &mut JSContext) -> RootedPromise {
        let mut realm = CurrentRealm::assert(cx);
        let promise = Promise::new_in_realm(&mut realm);
        let trusted_promise = TrustedPromise::new(&promise);
        let this = Trusted::new(self);
        self.find_devices(move |cx, found| {
            let this = this.root();
            let global = this.global();
            let is_allowed = |name| {
                this.may_ask() &&
                    descriptor_permission_state(name, Some(&global)) == PermissionState::Granted
            };
            let camera = is_allowed(PermissionName::Camera);
            let microphone = is_allowed(PermissionName::Microphone);
            let mut kinds = Vec::new();
            let mut result = Vec::new();
            for device in found {
                let kind = device.kind.convert();
                let is_known = match device.kind {
                    DeviceKind::VideoInput => camera,
                    DeviceKind::AudioInput | DeviceKind::AudioOutput => microphone,
                };
                // Without permission a page only learns which kinds there are.
                if !is_known && kinds.contains(&kind) {
                    continue;
                }
                kinds.push(kind);
                let (id, label) = if is_known {
                    (this.page_id(&device.device_id), device.label)
                } else {
                    Default::default()
                };
                result.push(MediaDeviceInfo::new(cx, &global, &id, kind, &label, ""));
            }
            trusted_promise.root(cx).resolve_native(cx, &result);
        });
        promise
    }
}

impl Wish {
    fn from_page(constraints: &BooleanOrMediaTrackConstraints) -> Option<Self> {
        match constraints {
            BooleanOrMediaTrackConstraints::Boolean(false) => None,
            BooleanOrMediaTrackConstraints::Boolean(true) => Some(Self::default()),
            BooleanOrMediaTrackConstraints::MediaTrackConstraints(constraints) => {
                Some(Self::new(constraints))
            },
        }
    }

    pub(crate) fn new(constraints: &MediaTrackConstraints) -> Self {
        let basic = &constraints.parent;
        let (mut ids, is_id_exact) = basic.deviceId.as_ref().map(strings).unwrap_or_default();
        // Pages use these names for whatever the user chose in the system's settings.
        let is_any = |id: &String| id.is_empty() || id == "default";
        let is_id_exact = is_id_exact && !ids.iter().any(is_any);
        ids.retain(|id| !is_any(id));
        Self {
            set: MediaTrackConstraintSet {
                device_id: None,
                height: basic.height.as_ref().and_then(convert_culong),
                width: basic.width.as_ref().and_then(convert_culong),
                aspect: basic.aspectRatio.as_ref().and_then(convert_cdouble),
                frame_rate: basic.frameRate.as_ref().and_then(convert_cdouble),
                sample_rate: basic.sampleRate.as_ref().and_then(convert_culong),
                echo_cancellation: basic.echoCancellation.as_ref().map(convert_cboolean),
                noise_suppression: basic.noiseSuppression.as_ref().map(convert_cboolean),
                auto_gain_control: basic.autoGainControl.as_ref().map(convert_cboolean),
            },
            is_id_exact: is_id_exact && !ids.is_empty(),
            ids,
            is_facing_exact: basic
                .facingMode
                .as_ref()
                .is_some_and(|facing| strings(facing).1),
        }
    }
}

/// The strings that a page wants, and whether nothing else will do.
fn strings(constraint: &ConstrainString) -> (Vec<String>, bool) {
    let convert = |list: &[DOMString]| list.iter().map(|text| text.str().to_string()).collect();
    let one_or_more = |strings: &StringOrStringSequence| match strings {
        StringOrStringSequence::String(text) => vec![text.str().to_string()],
        StringOrStringSequence::StringSequence(list) => convert(list),
    };
    match constraint {
        ConstrainString::String(text) => (vec![text.str().to_string()], false),
        ConstrainString::StringSequence(list) => (convert(list), false),
        ConstrainString::ConstrainDOMStringParameters(ConstrainDOMStringParameters {
            exact,
            ideal,
        }) => match (exact, ideal) {
            (Some(exact), _) => (one_or_more(exact), true),
            (None, Some(ideal)) => (one_or_more(ideal), false),
            (None, None) => Default::default(),
        },
    }
}

fn convert_culong(js: &ConstrainULong) -> Option<Constrain<u32>> {
    match js {
        ConstrainULong::ClampedUnsignedLong(val) => Some(Constrain::Value(*val)),
        ConstrainULong::ConstrainULongRange(range) => Some(Constrain::Range(ConstrainRange {
            min: range.exact.or(range.parent.min),
            max: range.exact.or(range.parent.max),
            ideal: range.exact.or(range.ideal),
        })),
    }
}

fn convert_cdouble(js: &ConstrainDouble) -> Option<Constrain<f64>> {
    match js {
        ConstrainDouble::Double(val) => Some(Constrain::Value(**val)),
        ConstrainDouble::ConstrainDoubleRange(range) => Some(Constrain::Range(ConstrainRange {
            min: range.exact.or(range.parent.min).map(|x| *x),
            max: range.exact.or(range.parent.max).map(|x| *x),
            ideal: range.exact.or(range.ideal).map(|x| *x),
        })),
    }
}

fn convert_cboolean(js: &ConstrainBoolean) -> Constrain<bool> {
    match js {
        ConstrainBoolean::Boolean(value) => Constrain::Value(*value),
        ConstrainBoolean::ConstrainBooleanParameters(wish) => Constrain::Range(ConstrainRange {
            min: wish.exact,
            max: wish.exact,
            ideal: wish.exact.or(wish.ideal),
        }),
    }
}

/// What a page gets back of its own wishes.
pub(crate) fn constraints_for_page(
    set: &MediaTrackConstraintSet,
    device_id: &DOMString,
) -> MediaTrackConstraints {
    let whole = |constraint: &Option<Constrain<u32>>| {
        constraint.as_ref().map(|constraint| match constraint {
            Constrain::Value(value) => ConstrainULong::ClampedUnsignedLong(*value),
            Constrain::Range(range) => ConstrainULong::ConstrainULongRange(ConstrainULongRange {
                parent: ULongRange {
                    min: range.min,
                    max: range.max,
                },
                exact: None,
                ideal: range.ideal,
            }),
        })
    };
    let real = |constraint: &Option<Constrain<f64>>| {
        let finite = |value: Option<f64>| value.and_then(Finite::new);
        constraint.as_ref().map(|constraint| match constraint {
            Constrain::Value(value) => ConstrainDouble::Double(Finite::wrap(*value)),
            Constrain::Range(range) => ConstrainDouble::ConstrainDoubleRange(ConstrainDoubleRange {
                parent: DoubleRange {
                    min: finite(range.min),
                    max: finite(range.max),
                },
                exact: None,
                ideal: finite(range.ideal),
            }),
        })
    };
    let switch = |constraint: &Option<Constrain<bool>>| {
        constraint.as_ref().map(|constraint| match constraint {
            Constrain::Value(value) => ConstrainBoolean::Boolean(*value),
            Constrain::Range(range) => {
                ConstrainBoolean::ConstrainBooleanParameters(ConstrainBooleanParameters {
                    exact: range.min,
                    ideal: range.ideal,
                })
            },
        })
    };
    let has_device = set.device_id.is_some() && !device_id.is_empty();
    MediaTrackConstraints {
        parent: PageConstraintSet {
            width: whole(&set.width),
            height: whole(&set.height),
            aspectRatio: real(&set.aspect),
            frameRate: real(&set.frame_rate),
            sampleRate: whole(&set.sample_rate),
            echoCancellation: switch(&set.echo_cancellation),
            noiseSuppression: switch(&set.noise_suppression),
            autoGainControl: switch(&set.auto_gain_control),
            deviceId: has_device.then(|| ConstrainString::String(device_id.clone())),
            facingMode: None,
        },
        advanced: None,
    }
}
