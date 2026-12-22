/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use dom_struct::dom_struct;
use js::context::JSContext;
use script_bindings::cell::DomRefCell;
use script_bindings::reflector::reflect_dom_object;
use stylo_atoms::Atom;

use crate::dom::bindings::codegen::Bindings::SourceBufferListBinding::SourceBufferListMethods;
use crate::dom::bindings::inheritance::Castable;
use crate::dom::bindings::reflector::DomGlobal;
use crate::dom::bindings::root::{Dom, DomRoot};
use crate::dom::eventtarget::EventTarget;
use crate::dom::media::sourcebuffer::SourceBuffer;
use crate::dom::window::Window;

/// <https://w3c.github.io/media-source/#sourcebufferlist>
#[dom_struct]
pub(crate) struct SourceBufferList {
    eventtarget: EventTarget,
    source_buffers: DomRefCell<Vec<Dom<SourceBuffer>>>,
}

impl SourceBufferList {
    fn new_inherited() -> SourceBufferList {
        SourceBufferList {
            eventtarget: EventTarget::new_inherited(),
            source_buffers: Default::default(),
        }
    }

    pub(crate) fn new(cx: &mut JSContext, window: &Window) -> DomRoot<SourceBufferList> {
        reflect_dom_object(cx, Box::new(SourceBufferList::new_inherited()), window)
    }

    fn queue_event(&self, name: &str) {
        self.global()
            .task_manager()
            .media_element_task_source()
            .queue_simple_event(self.upcast(), Atom::from(name));
    }

    pub(crate) fn len(&self) -> usize {
        self.source_buffers.borrow().len()
    }

    /// The objects that are in the list now. Changing the list does not disturb the iteration.
    pub(crate) fn iter(&self) -> impl Iterator<Item = DomRoot<SourceBuffer>> + use<> {
        let source_buffers: Vec<_> = self
            .source_buffers
            .borrow()
            .iter()
            .map(|source_buffer| source_buffer.as_rooted())
            .collect();
        source_buffers.into_iter()
    }

    pub(crate) fn contains(&self, source_buffer: &SourceBuffer) -> bool {
        self.source_buffers
            .borrow()
            .iter()
            .any(|other| &**other == source_buffer)
    }

    /// Adds an object and queues a task to fire `addsourcebuffer`.
    pub(crate) fn insert(&self, index: usize, source_buffer: &SourceBuffer) {
        self.source_buffers
            .borrow_mut()
            .insert(index, Dom::from_ref(source_buffer));
        self.queue_event("addsourcebuffer");
    }

    /// Removes an object, if it is in the list, and queues a task to fire `removesourcebuffer`.
    pub(crate) fn remove(&self, source_buffer: &SourceBuffer) {
        if self.contains(source_buffer) {
            self.source_buffers
                .borrow_mut()
                .retain(|other| &**other != source_buffer);
            self.queue_event("removesourcebuffer");
        }
    }

    /// Removes all objects, if there are any, and queues a task to fire `removesourcebuffer`.
    pub(crate) fn clear(&self) {
        if self.len() != 0 {
            self.source_buffers.borrow_mut().clear();
            self.queue_event("removesourcebuffer");
        }
    }
}

impl SourceBufferListMethods<crate::DomTypeHolder> for SourceBufferList {
    /// <https://w3c.github.io/media-source/#dom-sourcebufferlist-length>
    fn Length(&self) -> u32 {
        self.len() as u32
    }

    // https://w3c.github.io/media-source/#dom-sourcebufferlist-onaddsourcebuffer
    event_handler!(addsourcebuffer, GetOnaddsourcebuffer, SetOnaddsourcebuffer);

    // https://w3c.github.io/media-source/#dom-sourcebufferlist-onremovesourcebuffer
    event_handler!(
        removesourcebuffer,
        GetOnremovesourcebuffer,
        SetOnremovesourcebuffer
    );

    /// <https://w3c.github.io/media-source/#dfn-sourcebufferlist-getter>
    fn IndexedGetter(&self, index: u32) -> Option<DomRoot<SourceBuffer>> {
        self.source_buffers
            .borrow()
            .get(index as usize)
            .map(|source_buffer| source_buffer.as_rooted())
    }
}
