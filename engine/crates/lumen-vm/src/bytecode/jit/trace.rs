//! OSR traces. Keep only the instructions on supported paths from the hot
//! header back to itself. An edge to anything else is a precise side exit.
//! The whole prototype still participates in liveness analysis, so each exit
//! writes back exactly what its interpreter continuation can observe.

use super::{analyze, flags, leaf_op, ArithOp, CmpOp, ExtJit, Lang, Op, Proto};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Action {
    Skip,
    Emit,
    Exit,
}

/// The calls a cycle may make.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Calls {
    Never,
    /// When the work between them outweighs them.
    Paid,
    Any,
}

pub(super) struct Region {
    pub header: usize,
    pub back: usize,
    pub actions: Vec<Action>,
}

impl Region {
    pub fn select<L: Lang>(p: &Proto<L>, header: usize, exits: &[u32]) -> Option<Self> {
        let back = Self::back(p, header)?;
        if exits.iter().any(|&pc| (header..=back).contains(&(pc as usize))) {
            return None;
        }
        // Prefer a cycle with no calls. A call on a cold branch should
        // still be a side exit rather than extending a cheap leaf trace.
        Self::cycle(p, header, back, Calls::Never).or_else(|| Self::cycle(p, header, back, Calls::Paid))
    }

    /// The loop at `header` with everything in it, unless native code keeps leaving it at one of
    /// `exits`.
    pub fn whole<L: Lang>(p: &Proto<L>, header: usize, exits: &[u32]) -> Option<Self> {
        let back = Self::back(p, header)?;
        if exits.iter().any(|&pc| (header..=back).contains(&(pc as usize))) {
            return None;
        }
        Self::cycle(p, header, back, Calls::Any)
    }

    /// Whether a part of the loop itself is left out.
    pub fn partial(&self) -> bool {
        self.actions[self.header..=self.back].contains(&Action::Exit)
    }

    /// The end of the loop at `header`.
    fn back<L: Lang>(p: &Proto<L>, header: usize) -> Option<usize> {
        p.insns()
            .filter(|(pc, i)| i.op().is_some_and(|op| op.has(flags::BACK)) && i.target(*pc) == Some(header))
            .map(|(pc, _)| pc)
            .last()
            .filter(|&back| back >= header)
    }

    fn cycle<L: Lang>(p: &Proto<L>, header: usize, back: usize, calls: Calls) -> Option<Self> {
        // Only fixed windows and helpers with a known continuation can
        // remain inside a call-bearing trace. The normal method lowering
        // synchronizes live registers and propagates throw/suspend/deopt.
        let mut pred = vec![Vec::new(); back - header + 1];
        let mut actions = vec![Action::Skip; p.code.len()];
        let mut work = vec![header];
        while let Some(pc) = work.pop() {
            if !(header..=back).contains(&pc) || actions[pc] != Action::Skip {
                continue;
            }
            actions[pc] = Action::Exit;
            let i = p.insn(pc)?;
            if calls != Calls::Any && !leaf_op::<L>(&i) {
                let allowed = calls == Calls::Paid && match i.op() {
                    Some(Op::Call) => i.b() != 0 && i.c() != 0 && L::jit_helper(Op::Call),
                    None => matches!(L::jit_ext(&i), ExtJit::Call { branch: None, .. }),
                    _ => false,
                };
                if !allowed {
                    continue;
                }
            }
            let (succ, ends) = analyze::flow(p, pc, &i);
            if ends {
                continue;
            }
            for s in succ {
                if (header..=back).contains(&s) {
                    pred[s - header].push(pc);
                    work.push(s);
                }
            }
        }
        // No complete native iteration would mean a transition on every turn.
        if pred[0].is_empty() {
            return None;
        }
        actions.fill(Action::Skip);
        work.push(header);
        while let Some(pc) = work.pop() {
            if actions[pc] == Action::Emit {
                continue;
            }
            actions[pc] = Action::Emit;
            work.extend_from_slice(&pred[pc - header]);
            // Branch targets outside the cycle get a small exit stub, even
            // when the target precedes the header in bytecode order.
            for s in analyze::flow(p, pc, &p.insn(pc)?).0 {
                let action = actions.get_mut(s)?;
                if *action == Action::Skip {
                    *action = Action::Exit;
                }
            }
        }
        if calls == Calls::Paid {
            // Charge for every transition on the cycle, excluding side
            // exits and unrelated setup outside the loop.
            let (mut work, mut cost) = (0, 6);
            for (pc, i) in p.insns() {
                if actions[pc] != Action::Emit { continue; }
                match i.op() {
                    Some(Op::Call) => cost += 2,
                    Some(op) if ArithOp::of(op).is_some() || CmpOp::of(op).is_some() => work += 1,
                    None if L::jit_memory(&i).is_some() || L::jit_scalar(&i).is_some() => work += 1,
                    None if matches!(L::jit_ext(&i), ExtJit::Call { .. }) => cost += 2,
                    _ => {}
                }
            }
            if work < cost { return None; }
        }
        Some(Self { header, back, actions })
    }
}
