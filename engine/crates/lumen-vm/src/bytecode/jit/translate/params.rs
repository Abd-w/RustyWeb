//! Parameter guards at the pc-0 entry (`Proto::set_param_guards`): a parameter whose tag is not
//! in its mask sends the call to the interpreter at pc 0, before anything ran.

use super::Tr;
use crate::bytecode::Lang;
use crate::exec::tier::{exit, EXIT_RESUME};

impl<L: Lang> Tr<'_, '_, L> {
    pub(super) fn param_guards(&mut self) {
        let masks = self.p.jit.hint.params.borrow().clone();
        if masks.iter().all(|&m| m == 0) {
            return;
        }
        let fail = self.fb.create_block();
        let mut conts = Vec::new();
        for (r, &mask) in masks.iter().enumerate() {
            if mask == 0 {
                continue;
            }
            let t = self.tag(r);
            let ok = self.in_mask(mask, t);
            let cont = self.fb.create_block();
            self.fb.brif(ok, cont, &[], fail, &[]);
            self.fb.switch_to_block(cont);
            conts.push(cont);
        }
        self.fb.switch_to_block(fail);
        self.fb.mark_cold();
        let w = self.i64c(exit(0, EXIT_RESUME) as i64);
        self.ret_word(w);
        if let Some(&b) = conts.last() {
            self.fb.switch_to_block(b);
        }
    }
}
