//! Trap instrumentation: the one mechanism for tracing (`sys.settrace`, line / call events) and
//! debugging (breakpoints, stepping, frame inspection) on the shared loop.
//!
//! A prototype is never patched in place. [`instrument`] builds a *twin*: the same code with a
//! one-word extension instruction (the language's trap op) inserted before every instruction
//! the caller selects (line starts for a line tracer or stepper, chosen pcs for breakpoints).
//! Branch offsets, handler offsets, absolute targets of extension ops
//! ([`Lang::ext_target_aux`]) and the line table are relocated so control flow is unchanged.
//! The language swaps the twin in for the frames it wants observed (its callee hook returns the
//! twin's closure while tracing or debugging is on); nothing else changes, so the plain
//! prototype carries no cost when no one is watching.
//!
//! The trap op runs through `Lang::ext` like any extension op: it sees the frame through
//! [`ExtCtx`](super::ExtCtx) (prototype, closure, register base, pc) and the thread
//! ([`Thread::frames`](super::Thread::frames) for the stack), can read and write registers,
//! raise, or suspend. A JIT compiles a twin like any prototype (`Lang::jit_ext` decides how the
//! trap runs in native code).

use super::insn::{self, Insn, D_MAX, D_MIN, E_MAX, E_MIN};
use super::op::{Format, Op, EXT_BASE};
use super::{Lang, Proto, VerifyError};

/// A twin of `p` with the extension word `trap` inserted before every instruction `at(pc,
/// insn)` selects. `data` builds the twin's language data from the pc map: `map[old] = new` for
/// every instruction start of `p` (a trapped instruction maps to its trap, so a branch to it
/// runs the trap), and `map[p.code.len()] = ` the twin's length.
///
/// Panics if `trap` is not a one-word extension instruction.
pub fn instrument<L: Lang>(
    p: &Proto<L>,
    trap: u32,
    mut at: impl FnMut(usize, &Insn) -> bool,
    data: impl FnOnce(&[usize]) -> L::ProtoData,
) -> Result<Proto<L>, VerifyError> {
    let top = insn::op_of(trap);
    assert!(top >= EXT_BASE && L::ext_len(top, trap) <= 1, "trap must be a one-word extension op");
    let n = p.code.len();
    let mut map = vec![usize::MAX; n + 1];
    let mut insns: Vec<(usize, Insn, bool)> = Vec::new();
    let mut pc = 0;
    let mut out_len = 0;
    while pc < n {
        let i = p.insn(pc).ok_or_else(|| VerifyError {
            pc,
            msg: "undecodable instruction".into(),
        })?;
        // Capture words belong to the `NewClosure` before them: nothing goes in between.
        let trapped = i.op() != Some(Op::Capture) && at(pc, &i);
        map[pc] = out_len;
        out_len += trapped as usize + i.len as usize;
        insns.push((pc, i, trapped));
        pc += i.len as usize;
    }
    map[n] = out_len;
    let mut code = Vec::with_capacity(out_len);
    for &(pc, i, trapped) in &insns {
        if trapped {
            code.push(trap);
        }
        let new_pc = code.len();
        let mut words: Vec<u32> = p.code[pc..pc + i.len as usize].to_vec();
        words[0] = i.word;
        let far = |pc: usize| VerifyError {
            pc,
            msg: "branch out of range after instrumentation".into(),
        };
        if let Some(t) = i.target(pc) {
            let nt = *map.get(t).filter(|&&m| m != usize::MAX).ok_or_else(|| far(pc))? as i64;
            let off = nt - (new_pc + i.len as usize) as i64;
            let op = i.op().expect("core op");
            words[0] = match op {
                Op::LoadBool => {
                    if !(0..=255).contains(&off) {
                        return Err(far(pc));
                    }
                    (words[0] & 0x00ff_ffff) | (off as u32) << 24
                }
                _ if op.info().format == Format::E => {
                    if off < E_MIN as i64 || off > E_MAX as i64 {
                        return Err(far(pc));
                    }
                    insn::e(op as u8, off as i32)
                }
                _ => {
                    if off < D_MIN as i64 || off > D_MAX as i64 {
                        return Err(far(pc));
                    }
                    (words[0] & 0xffff) | ((off as i16 as u16) as u32) << 16
                }
            };
        } else if i.is_ext() {
            if let Some(k) = L::ext_target_aux(&i).filter(|&k| k >= 1 && k < i.len as usize) {
                let t = words[k] as usize;
                let nt = *map.get(t).filter(|&&m| m != usize::MAX).ok_or_else(|| far(pc))?;
                words[k] = nt as u32;
            }
        }
        code.extend_from_slice(&words);
    }
    let mut lines: Vec<(u32, u32)> = Vec::with_capacity(p.lines.len());
    for &(lpc, line) in p.lines.iter() {
        let m = map.get(lpc as usize).copied().filter(|&m| m != usize::MAX).unwrap_or(out_len);
        lines.push((m as u32, line));
    }
    let d = data(&map);
    let mut twin = p.with_code(code, lines, d)?;
    twin.debug = p.debug.remapped(&map);
    Ok(twin)
}
