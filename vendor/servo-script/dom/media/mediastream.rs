/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::sync::{Arc, Mutex, Weak};

use dom_struct::dom_struct;
use js::rust::HandleObject;
use script_bindings::cell::{DomRefCell, Ref};
use script_bindings::domstring::TracedDOMString;
use script_bindings::reflector::{reflect_dom_object, reflect_dom_object_with_proto};
use servo_media::player::{Player, PlayerError};
use servo_media::streams::MediaStreamType;
use servo_media::streams::registry::MediaStreamId;

use crate::dom::bindings::codegen::Bindings::MediaStreamBinding::MediaStreamMethods;
use crate::dom::bindings::error::Fallible;
use crate::dom::bindings::inheritance::Castable;
use crate::dom::bindings::reflector::DomGlobal;
use crate::dom::bindings::root::{Dom, DomRoot};
use crate::dom::bindings::str::DOMString;
use crate::dom::event::Event;
use crate::dom::eventtarget::EventTarget;
use crate::dom::globalscope::GlobalScope;
use crate::dom::media::mediastreamtrack::MediaStreamTrack;
use crate::dom::media::mediastreamtrackevent::MediaStreamTrackEvent;
use crate::dom::window::Window;

#[dom_struct]
pub(crate) struct MediaStream {
    eventtarget: EventTarget,
    #[no_trace]
    id: MediaStreamId,
    /// The id that the other side of a call gave it.
    remote_id: Option<TracedDOMString>,
    tracks: DomRefCell<Vec<Dom<MediaStreamTrack>>>,
    /// The elements that show this stream. They have to know about later changes.
    #[ignore_malloc_size_of = "the elements count them"]
    #[no_trace]
    players: DomRefCell<Vec<Weak<Mutex<dyn Player>>>>,
}

impl MediaStream {
    pub(crate) fn new_inherited() -> MediaStream {
        MediaStream {
            eventtarget: EventTarget::new_inherited(),
            id: MediaStreamId::new(),
            remote_id: None,
            tracks: DomRefCell::new(vec![]),
            players: DomRefCell::new(vec![]),
        }
    }

    pub(crate) fn new(
        cx: &mut js::context::JSContext,
        global: &GlobalScope,
    ) -> DomRoot<MediaStream> {
        Self::new_with_proto(cx, global, None)
    }

    fn new_with_proto(
        cx: &mut js::context::JSContext,
        global: &GlobalScope,
        proto: Option<HandleObject>,
    ) -> DomRoot<MediaStream> {
        reflect_dom_object_with_proto(cx, Box::new(MediaStream::new_inherited()), global, proto)
    }

    /// A stream of the other side of a call.
    pub(crate) fn new_remote(
        cx: &mut js::context::JSContext,
        global: &GlobalScope,
        id: DOMString,
    ) -> DomRoot<MediaStream> {
        let mut stream = Self::new_inherited();
        stream.remote_id = Some(id.traced());
        reflect_dom_object(cx, Box::new(stream), global)
    }

    /// The browser itself adds or removes a track, so it tells the page.
    pub(crate) fn change_track(
        &self,
        cx: &mut js::context::JSContext,
        track: &MediaStreamTrack,
        is_added: bool,
    ) {
        let has_it = self.tracks.borrow().iter().any(|x| x == &track);
        if has_it == is_added {
            return;
        }
        let name = if is_added {
            self.add_track(track);
            atom!("addtrack")
        } else {
            self.RemoveTrack(track);
            atom!("removetrack")
        };
        let global = self.global();
        let event = MediaStreamTrackEvent::new(cx, global.as_window(), name, false, false, track);
        event.upcast::<Event>().fire(cx, self.upcast());
    }

    pub(crate) fn new_single(
        cx: &mut js::context::JSContext,
        global: &GlobalScope,
        id: MediaStreamId,
        ty: MediaStreamType,
    ) -> DomRoot<MediaStream> {
        let this = Self::new(cx, global);
        let track = MediaStreamTrack::new(cx, global, id, ty);
        this.AddTrack(&track);
        this
    }

    pub(crate) fn get_tracks(&self) -> Ref<'_, [Dom<MediaStreamTrack>]> {
        Ref::map(self.tracks.borrow(), |tracks| &**tracks)
    }

    pub(crate) fn add_track(&self, track: &MediaStreamTrack) {
        self.tracks.borrow_mut().push(Dom::from_ref(track));
        for player in self.players() {
            if let Err(error) = player.lock().unwrap().set_stream(&track.id(), false) {
                warn!("Could not play an added track: {error:?}");
            }
        }
    }

    fn players(&self) -> Vec<Arc<Mutex<dyn Player>>> {
        let mut players = self.players.borrow_mut();
        players.retain(|player| player.strong_count() > 0);
        players.iter().filter_map(Weak::upgrade).collect()
    }

    /// Plays all tracks, and those that the page adds later.
    pub(crate) fn play_in(&self, player: &Arc<Mutex<dyn Player>>) -> Result<(), PlayerError> {
        self.players.borrow_mut().push(Arc::downgrade(player));
        let tracks = self.tracks.borrow();
        let player = player.lock().unwrap();
        for (index, track) in tracks.iter().enumerate() {
            player.set_stream(&track.id(), index == tracks.len() - 1)?;
        }
        Ok(())
    }
}

impl MediaStreamMethods<crate::DomTypeHolder> for MediaStream {
    /// <https://w3c.github.io/mediacapture-main/#dom-mediastream-constructor>
    fn Constructor(
        cx: &mut js::context::JSContext,
        global: &Window,
        proto: Option<HandleObject>,
    ) -> Fallible<DomRoot<MediaStream>> {
        Ok(MediaStream::new_with_proto(cx, &global.global(), proto))
    }

    /// <https://w3c.github.io/mediacapture-main/#dom-mediastream-constructor>
    fn Constructor_(
        cx: &mut js::context::JSContext,
        _: &Window,
        proto: Option<HandleObject>,
        stream: &MediaStream,
    ) -> Fallible<DomRoot<MediaStream>> {
        // Unlike with `clone()`, both have the same tracks.
        let new = MediaStream::new_with_proto(cx, &stream.global(), proto);
        for track in &*stream.tracks.borrow() {
            new.add_track(track)
        }
        Ok(new)
    }

    /// <https://w3c.github.io/mediacapture-main/#dom-mediastream-constructor>
    fn Constructor__(
        cx: &mut js::context::JSContext,
        global: &Window,
        proto: Option<HandleObject>,
        tracks: Vec<DomRoot<MediaStreamTrack>>,
    ) -> Fallible<DomRoot<MediaStream>> {
        let new = MediaStream::new_with_proto(cx, &global.global(), proto);
        for track in tracks {
            // this is quadratic, but shouldn't matter much
            // if this becomes a problem we can use a hash map
            new.AddTrack(&track)
        }
        Ok(new)
    }

    /// <https://w3c.github.io/mediacapture-main/#dom-mediastream-id>
    fn Id(&self) -> DOMString {
        match &self.remote_id {
            Some(id) => id.clone().root(),
            None => self.id.id().to_string().into(),
        }
    }

    /// <https://w3c.github.io/mediacapture-main/#dom-mediastream-active>
    fn Active(&self) -> bool {
        self.tracks.borrow().iter().any(|track| !track.has_ended())
    }

    // https://w3c.github.io/mediacapture-main/#dom-mediastream-onaddtrack
    event_handler!(addtrack, GetOnaddtrack, SetOnaddtrack);

    // https://w3c.github.io/mediacapture-main/#dom-mediastream-onremovetrack
    event_handler!(removetrack, GetOnremovetrack, SetOnremovetrack);

    /// <https://w3c.github.io/mediacapture-main/#dom-mediastream-gettracks>
    fn GetTracks(&self) -> Vec<DomRoot<MediaStreamTrack>> {
        self.tracks
            .borrow()
            .iter()
            .map(|x| DomRoot::from_ref(&**x))
            .collect()
    }

    /// <https://w3c.github.io/mediacapture-main/#dom-mediastream-getaudiotracks>
    fn GetAudioTracks(&self) -> Vec<DomRoot<MediaStreamTrack>> {
        self.tracks
            .borrow()
            .iter()
            .filter(|x| x.ty() == MediaStreamType::Audio)
            .map(|x| DomRoot::from_ref(&**x))
            .collect()
    }

    /// <https://w3c.github.io/mediacapture-main/#dom-mediastream-getvideotracks>
    fn GetVideoTracks(&self) -> Vec<DomRoot<MediaStreamTrack>> {
        self.tracks
            .borrow()
            .iter()
            .filter(|x| x.ty() == MediaStreamType::Video)
            .map(|x| DomRoot::from_ref(&**x))
            .collect()
    }

    /// <https://w3c.github.io/mediacapture-main/#dom-mediastream-gettrackbyid>
    fn GetTrackById(&self, id: DOMString) -> Option<DomRoot<MediaStreamTrack>> {
        self.tracks
            .borrow()
            .iter()
            .find(|x| x.id().id().to_string() == id)
            .map(|x| DomRoot::from_ref(&**x))
    }

    /// <https://w3c.github.io/mediacapture-main/#dom-mediastream-addtrack>
    fn AddTrack(&self, track: &MediaStreamTrack) {
        let existing = self.tracks.borrow().iter().any(|x| x == &track);

        if existing {
            return;
        }
        self.add_track(track)
    }

    /// <https://w3c.github.io/mediacapture-main/#dom-mediastream-removetrack>
    fn RemoveTrack(&self, track: &MediaStreamTrack) {
        self.tracks.borrow_mut().retain(|x| *x != track);
        for player in self.players() {
            player.lock().unwrap().remove_stream(&track.id());
        }
    }

    /// <https://w3c.github.io/mediacapture-main/#dom-mediastream-clone>
    fn Clone(&self, cx: &mut js::context::JSContext) -> DomRoot<MediaStream> {
        let new = MediaStream::new(cx, &self.global());
        for track in self.GetTracks() {
            let track = track.split(cx);
            new.add_track(&track)
        }
        new
    }
}
