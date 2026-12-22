//! Translation-time substitution of small, statically bound leaf functions.

use super::{decode, insn, Builder, Insn, Lang, Op};
use std::ops::Range;

/// Register operands of an extension instruction that can be copied into a caller.
/// Other operands and auxiliary words must be independent of the callee's frame,
/// constants, instruction addresses and inline caches.
#[derive(Clone, Copy)]
pub enum LeafOp {
    /// A = op(B)
    Unary,
    /// A = op(B, C)
    Binary,
    /// op(A)
    Effect,
    /// op(A, B)
    Store,
}

impl<L: Lang> Builder<L> {
    /// Substitute a straight-line function with a fixed return at the current pc.
    /// The front end must know the exact target and allow eliding the call frame
    /// (including entry hooks, debugging and argument binding). Arguments are
    /// read-only aliases. Scratch registers are caller-provided, initially dead,
    /// and remain clobbered. The result may overwrite an argument.
    ///
    /// Declines without changing the caller for unsupported code or a shortage
    /// of scratch registers. The resulting stream still goes through verification.
    /// Returns the indexes of the body's constants that were copied to the end of the
    /// caller's pool, in order.
    pub fn inline_leaf(
        &mut self,
        body: &Builder<L>,
        args: &[u8],
        result: Option<u8>,
        scratch: Range<u8>,
        extension: impl Fn(&Insn) -> Option<LeafOp>,
    ) -> Option<Vec<u32>> {
        self.substitute(body, args, result, scratch, extension, false)
    }

    /// Like `inline_leaf`, but permit one final fixed-arity call whose single
    /// result is returned unchanged. The front end must also allow eliding
    /// the wrapper around a call (including exception and stack semantics).
    /// The inner call remains an ordinary call with its own dispatch guards.
    pub fn inline_expression(
        &mut self,
        body: &Builder<L>,
        args: &[u8],
        result: u8,
        scratch: Range<u8>,
        extension: impl Fn(&Insn) -> Option<LeafOp>,
    ) -> Option<Vec<u32>> {
        self.substitute(body, args, Some(result), scratch, extension, true)
    }

    fn substitute(
        &mut self,
        body: &Builder<L>,
        args: &[u8],
        result: Option<u8>,
        mut scratch: Range<u8>,
        extension: impl Fn(&Insn) -> Option<LeafOp>,
        allow_call: bool,
    ) -> Option<Vec<u32>> {
        if body.vararg || body.bind || body.nupvals != 0 || body.nparams as usize != args.len()
            || body.code.len() > 48 || args.iter().any(|r| scratch.contains(r))
            || result.is_some_and(|r| scratch.contains(&r))
        {
            return None;
        }
        let Some((&ret, code)) = body.code.split_last() else { return None };
        if insn::op_of(ret) != Op::Return as u8 || insn::b_of(ret) != 1 + usize::from(result.is_some()) {
            return None;
        }
        let start = scratch.start;
        let mut regs = [None; 256];
        for (reg, arg) in regs.iter_mut().zip(args) {
            *reg = Some(*arg);
        }

        // Stage the rewrite. In particular a rejected instruction must not
        // leave new constants, line entries or a larger frame in the caller.
        let mut words = Vec::with_capacity(code.len() + 1);
        let mut constants = Vec::new();
        let mut copied = Vec::new();
        let mut pc = 0;
        while pc < code.len() {
            let Some(i) = decode::<L>(code, pc) else { return None };
            pc += i.len as usize;
            let (a, b, c) = (i.a(), i.b(), i.c());
            let mut word = i.word;
            let operands = match i.op().map(Op::untyped) {
                Some(Op::LoadK) => {
                    let Some(v) = body.consts.get(i.du()) else { return None };
                    let Ok(k) = i16::try_from(self.consts.len() + constants.len()) else { return None };
                    constants.push(v.clone());
                    copied.push(i.du() as u32);
                    word = insn::ad(i.opcode(), 0, k);
                    None
                }
                Some(Op::Call) if allow_call && b > 0 && c == 2 => {
                    let Some(dst) = result else { return None };
                    let Some(first) = regs[a] else { return None };
                    // A nested call clears its window and everything above.
                    // It may only touch scratch, never a caller argument or
                    // the caller's result slot. No values are live after it.
                    if first < start || args.iter().any(|&r| r >= first) || dst >= first
                        || a + b > regs.len() || (0..b).any(|j| regs[a+j].map(usize::from) != Some(first as usize + j))
                    {
                        return None;
                    }
                    match &code[pc..] {
                        [] if insn::a_of(ret) == a => {}
                        [mv] if insn::op_of(*mv) == Op::Move as u8 && insn::b_of(*mv) == a
                            && insn::a_of(*mv) == insn::a_of(ret) => {}
                        _ => return None,
                    }
                    words.push(insn::abc(i.opcode(), first, b as u8, 2));
                    regs[insn::a_of(ret)] = Some(first);
                    break;
                }
                Some(Op::LoadInt) => None,
                Some(Op::LoadBool) if c == 0 => None,
                Some(Op::LoadNil) if b == 0 => None,
                Some(Op::Move | Op::Neg | Op::Not) => Some(LeafOp::Unary),
                Some(Op::Add | Op::Sub | Op::Mul | Op::Div | Op::IDiv | Op::Mod | Op::Pow
                    | Op::Eq | Op::Ne | Op::Lt | Op::Le | Op::Gt | Op::Ge) => Some(LeafOp::Binary),
                None => {
                    let shape = extension(&i)?;
                    Some(shape)
                },
                _ => return None,
            };
            // Resolve inputs before assigning the output, including for a
            // read-modify-write instruction with repeated register operands.
            if let Some(LeafOp::Binary) = operands {
                let Some(r) = regs[c] else { return None };
                word = (word & 0x00ff_ffff) | (r as u32) << 24;
            }
            if matches!(operands, Some(LeafOp::Unary | LeafOp::Binary | LeafOp::Store)) {
                let Some(r) = regs[b] else { return None };
                word = (word & 0xff00_ffff) | (r as u32) << 16;
            }
            let dst = if matches!(operands, Some(LeafOp::Effect | LeafOp::Store)) {
                let Some(r) = regs[a] else { return None };
                r
            } else {
                if a < args.len() {
                    return None;
                }
                let final_dst = result.filter(|_| pc == code.len() && insn::a_of(ret) == a);
                let Some(r) = final_dst.or(regs[a]).or_else(|| scratch.next()) else { return None };
                regs[a] = Some(r);
                r
            };
            words.push((word & 0xffff_00ff) | (dst as u32) << 8);
            words.extend_from_slice(&code[pc - i.len as usize + 1..pc]);
        }
        if let Some(dst) = result {
            let Some(src) = regs[insn::a_of(ret)] else { return None };
            if src != dst {
                words.push(insn::abc(Op::Move as u8, dst, src, 0));
            }
        }
        self.consts.extend(constants);
        for w in words {
            self.word(w);
        }
        // Extension registers do not participate in the core verifier's
        // maximum-register calculation.
        if scratch.start != start {
            self.reserve(scratch.start);
        }
        let high = args.iter().copied().chain(result).max();
        if let Some(r) = high {
            self.reserve_wide(r as usize + 1);
        }
        Some(copied)
    }
}
