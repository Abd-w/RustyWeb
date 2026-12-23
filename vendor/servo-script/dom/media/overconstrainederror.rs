/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use dom_struct::dom_struct;
use js::context::JSContext;
use js::gc::HandleObject;
use script_bindings::codegen::GenericBindings::OverconstrainedErrorBinding::OverconstrainedErrorMethods;
use script_bindings::domstring::TracedDOMString;
use script_bindings::reflector::{reflect_dom_object, reflect_dom_object_with_proto};
use script_bindings::root::DomRoot;
use script_bindings::str::DOMString;

use crate::dom::bindings::error::Error;
use crate::dom::bindings::reflector::DomGlobal;
use crate::dom::types::{DOMException, GlobalScope};
use crate::dom::window::Window;

/// <https://w3c.github.io/mediacapture-main/#overconstrainederror-interface>
#[dom_struct]
pub(crate) struct OverconstrainedError {
    dom_exception: DOMException,
    constraint: TracedDOMString,
}

impl OverconstrainedError {
    fn new_inherited(constraint: DOMString, message: DOMString) -> Self {
        Self {
            dom_exception: DOMException::new_inherited(
                message,
                DOMString::from_static("OverconstrainedError"),
            ),
            constraint: constraint.traced(),
        }
    }

    pub(crate) fn new(
        cx: &mut JSContext,
        global: &GlobalScope,
        constraint: &'static str,
    ) -> DomRoot<Self> {
        let message = format!("No device can keep the limit for {constraint}.");
        let error = Self::new_inherited(DOMString::from_static(constraint), message.into());
        reflect_dom_object(cx, Box::new(error), global)
    }
}

impl OverconstrainedErrorMethods<crate::DomTypeHolder> for OverconstrainedError {
    /// <https://w3c.github.io/mediacapture-main/#dom-overconstrainederror-constructor>
    fn Constructor(
        cx: &mut JSContext,
        window: &Window,
        proto: Option<HandleObject>,
        constraint: DOMString,
        message: DOMString,
    ) -> Result<DomRoot<Self>, Error> {
        let error = Self::new_inherited(constraint, message);
        Ok(reflect_dom_object_with_proto(
            cx,
            Box::new(error),
            &*window.global(),
            proto,
        ))
    }

    /// <https://w3c.github.io/mediacapture-main/#dom-overconstrainederror-constraint>
    fn Constraint(&self) -> DOMString {
        self.constraint.clone().root()
    }
}
