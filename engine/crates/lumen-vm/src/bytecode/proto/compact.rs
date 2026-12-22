//! Close a hole before a block of scratch registers without changing instruction PCs.

use super::{decode, insn, Builder, Insn, Lang, Op};

/// Number of consecutive register fields starting at A, and the width of
/// the range based at A. Keep all other fields (immediates, counts, branch
/// offsets and auxiliary words) unchanged. Decline unmodelled layouts.
fn layout(i: &Insn) -> Option<(usize, usize)> {
    use Op::*;
    Some(match i.op()?.untyped() {
        Nop | Jump | JumpBack | JumpX => (0, 0),
        LoadNil => (1, i.b() + 1),
        ForNPrep | ForNLoop => (1, 3),
        LoadBool | LoadInt | LoadK | LoadKX | GetUpval | GetUpvalCell | SetUpvalCell
        | JumpIf | JumpIfNot => (1, 1),
        Move | NewCell | GetCell | SetCell | Neg | Not | Len
        | AddK | SubK | MulK | DivK | IDivK | ModK | PowK => (2, 1),
        Add | Sub | Mul | Div | IDiv | Mod | Pow | Eq | Ne | Lt | Le | Gt | Ge => (3, 1),
        Call if i.b() != 0 && i.c() != 0 => (1, i.b().max(i.c() - 1)),
        Return if i.b() != 0 => (1, (i.b() - 1).max(1)),
        _ => return None,
    })
}

impl<L: Lang> Builder<L> {
    /// Move the register suffix beginning at `start` down over an unused gap.
    /// Returns the number of slots saved, or zero with no changes if the
    /// layout cannot be proven safe. Call this after emitting the entire body.
    ///
    /// The caller must reserve any implicit prefix (including registers used
    /// by frame hooks) and guarantee that the suffix is private scratch space.
    /// Extensions must be independent of the stack top and use only registers
    /// below the exclusive bound returned by `ext_regs`. Return `usize::MAX`
    /// for unknown operations. Their instruction words are never rewritten.
    pub fn compact_window(&mut self, start: u8, ext_regs: impl Fn(&Insn) -> usize) -> usize {
        let start = start as usize;
        let mut end = self.reserve as usize;
        for local in &self.locals {
            end = end.max(local.reg as usize + 1);
        }
        if self.vararg || self.bind || end >= start {
            return 0;
        }

        // Prove the gap is unused before changing a single operand. Any range
        // straddling the cut pushes end up to start and rejects the rewrite.
        let mut pc = 0;
        let mut used = false;
        while pc < self.code.len() {
            let Some(i) = decode::<L>(&self.code, pc) else { return 0 };
            pc += i.len as usize;
            match i.op() {
                None => end = end.max(ext_regs(&i)),
                // Pin both comparison operands, including the register in
                // the auxiliary word alongside the negation flag.
                Some(Op::JumpIfEq | Op::JumpIfNe | Op::JumpIfLt | Op::JumpIfLe | Op::JumpIfGt | Op::JumpIfGe) => {
                    end = end.max(i.a() + 1).max((i.aux & 0xff) as usize + 1);
                }
                Some(_) => {
                    let Some((fields, width)) = layout(&i) else { return 0 };
                    for (r, span) in [(i.a(), width), (i.b(), 1), (i.c(), 1)].into_iter().take(fields) {
                        if r < start {
                            end = end.max(r + span);
                        } else {
                            used = true;
                        }
                    }
                }
            }
            if end >= start {
                return 0;
            }
        }
        if !used {
            return 0;
        }

        // The same translation for every high operand preserves aliasing
        // and contiguous call windows. Only the leading register fields move.
        let shift = start - end;
        pc = 0;
        while pc < self.code.len() {
            let i = decode::<L>(&self.code, pc).unwrap();
            if let Some((fields, _)) = layout(&i) {
                let reg = |field, r| (if field <= fields && r >= start { r - shift } else { r }) as u8;
                self.code[pc] = insn::abc(i.opcode(), reg(1, i.a()), reg(2, i.b()), reg(3, i.c()));
            }
            pc += i.len as usize;
        }
        shift
    }
}
