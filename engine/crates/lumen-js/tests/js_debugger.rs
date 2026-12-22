//! `debugger;` on the shared loop stops in the attached debugger, with the frame's locals.
#![cfg(feature = "compiler")]

use std::cell::RefCell;
use std::rc::Rc;

use lumen_js::bytecode::JsLang;
use lumen_js::Engine;
use lumen_vm::bytecode::debug::{Action, Debugger, Event};
use lumen_vm::bytecode::{Lang, Thread};

struct Rec(Rc<RefCell<Vec<String>>>);

impl Debugger<JsLang> for Rec {
    fn event(&mut self, lang: &mut JsLang, th: &mut Thread<JsLang>, ev: Event<'_, <JsLang as Lang>::Value>) -> Action {
        if matches!(ev, Event::Trap) {
            let top = th.debug_frames()[0].line;
            let mut s = format!("stop@{top}:");
            for l in th.frame_locals(0) {
                s += &format!(" {}={}", l.name, lang.debug_repr(&l.value));
            }
            self.0.borrow_mut().push(s);
        }
        Action::Continue
    }
}

#[test]
fn debugger_statement_stops_with_locals() {
    let log = Rc::new(RefCell::new(Vec::new()));
    let mut e = Engine::new();
    e.set_tier(lumen_js::bytecode::Tier::Bytecode);
    e.set_tier_threshold(0);
    e.js_debug_slot().attach(Box::new(Rec(log.clone())));
    e.eval("function f(a) { let x = a + 1; debugger; return x; }\nf(41); f(1);", false).unwrap();
    let log = log.borrow();
    assert_eq!(log.len(), 2, "{log:?}");
    assert!(log[0].contains("a=41") && log[0].contains("x=42"), "{log:?}");
    assert!(log[1].contains("a=1") && log[1].contains("x=2"), "{log:?}");
}
