//! Small, fixed-arity field getters, setters and constructors. Resolve only
//! addresses and scalar inputs before the final guard. Defer the actual stores
//! and copies so a miss can execute the original call exactly once.
use super::*;
use super::super::memory::payload;
use super::super::{Action, Region};
use crate::bytecode::jit::{Frame, MemoryBase, MemoryOp, MemWidth};
use crate::exec::native::PTR_MEM;

#[derive(Clone, Copy)]
enum Slot {
    Arg(usize),
    Address(V, u8, usize),
    Scalar(V, u8, MemWidth),
}

enum Write {
    Store(V, i32, V, MemWidth),
    Copy { dst: V, offset: i32, src: Option<(V, i32)>, bytes: u8 },
}

fn scalar(wide: bool) -> MemKind {
    if wide { MemKind::I64 } else { MemKind::I32 }
}

impl<L: Lang> Tr<'_, '_, L> {
    /// Fixed-size plans, no branches, no managed stores, no hidden frame state.
    fn memory_target(&self, pc: usize, a: usize, n: usize, c: usize) -> Option<(Rc<Proto<L>>, bool)> {
        if self.aot || self.outer.is_some() || !matches!(c, 1 | 2) || n == 0 || n > 8
            || L::FRAME_HOOKS || L::CALL_RECEIVER || L::JIT_FRAME_VISIBLE
            || self.inlined.len() >= MAX_INLINE_SITES
        {
            return None;
        }
        let Callee::Closure(cl) = self.constant_callee(pc, a)? else { return None };
        let q = &cl.proto;
        if q.debug.locked() || q.vararg || q.bind || q.nparams as usize != n
            || q.nupvals != 0 || q.max_stack > 32 || q.code.len() > 20
        {
            return None;
        }
        let mut writes = 0;
        let mut reads = 0;
        let mut pin = false;
        for (at, i) in q.insns() {
            if pin && i.op() != Some(Op::Return) {
                return None;
            }
            match i.op() {
                Some(Op::Return) if i.b() == c && at + 1 == q.code.len() => {
                    return match (c, writes, reads, pin) {
                        (1, 1..=4, _, false) | (2, 0, 1, false) | (2, 0, 0, true) => Some((q.clone(), pin)),
                        _ => None,
                    };
                }
                Some(Op::Move | Op::Nop) => {}
                None if L::jit_pin_operand(&i).is_some() => pin = true,
                None => match L::jit_memory(&i)? {
                    MemoryOp::Address { .. } => {}
                    MemoryOp::Load { .. } if writes == 0 => reads += 1,
                    MemoryOp::Store { .. } => writes += 1,
                    MemoryOp::Copy { bytes, .. } if bytes > 0 && bytes <= 32 && bytes % 4 == 0 => writes += 1,
                    _ => return None,
                },
                _ => return None,
            }
        }
        None
    }

    /// The pointer must be checked before accessing any object header. A
    /// derived address is still checked for null at each dereference.
    fn inline_base(
        &mut self,
        env: &[Option<Slot>],
        checked: &mut Vec<(usize, MemoryBase, V)>,
        b: MemoryBase,
        miss: Block,
    ) -> Option<V> {
        let base = env.get(b.reg as usize).copied()??;
        let p = match base {
            Slot::Arg(r) => {
                // All writes are deferred. Fields of one constructor receiver
                // can share the same pointer, tag and object-header checks.
                if let Some((_, _, ptr)) = checked.iter().find(|(slot, prev, _)| {
                    *slot == r && prev.tag == b.tag && prev.header == b.header
                }) {
                    return Some(*ptr);
                }
                if self.facts.tags[r] != Some(b.tag) {
                    let tag = self.tag(r);
                    let ok = self.is_tag(tag, b.tag);
                    self.guard_or(ok, miss);
                }
                let s = self.slots();
                self.fb.load(PTR_MEM, s, Self::roff(r) + PAYLOAD)
            }
            Slot::Address(p, tag, _) if tag == b.tag && b.header.is_none() => p,
            _ => return None,
        };
        let zero = self.ptrc(0);
        let valid = self.fb.icmp(IntCC::Ne, p, zero);
        self.guard_or(valid, miss);
        if let Some((ty, flags, mask)) = b.header {
            let mt = self.fb.load(PTR_MEM, p, ty);
            let valid = self.fb.icmp(IntCC::Ne, mt, zero);
            let bits = self.fb.load(MemKind::I32, p, flags);
            let mask = self.i32c(mask as i64);
            let set = self.fb.binary(BinaryOp::Band, bits, mask);
            let zero = self.i32c(0);
            let clear = self.fb.icmp(IntCC::Eq, set, zero);
            let ok = self.fb.binary(BinaryOp::Band, valid, clear);
            self.guard_or(ok, miss);
        }
        if let Slot::Arg(r) = base {
            checked.push((r, b, p));
        }
        Some(p)
    }

    fn inline_writes(&mut self, writes: Vec<Write>) {
        for write in writes {
            match write {
                Write::Store(p, offset, v, width) => self.store_width(p, offset, v, width),
                Write::Copy { dst, offset, src, bytes } => {
                    // Snapshot one copy, not the whole constructor. A later
                    // copy may read the destination of an earlier one.
                    let mut chunks = Vec::new();
                    for i in (0..bytes as i32).step_by(8) {
                        let wide = bytes as i32 - i >= 8;
                        let kind = scalar(wide);
                        let v = match src {
                            Some((p, off)) => self.fb.load(kind, p, off + i),
                            None if wide => self.i64c(0),
                            None => self.i32c(0),
                        };
                        chunks.push((kind, v, i));
                    }
                    for (kind, v, i) in chunks {
                        self.fb.store(kind, dst, v, offset + i);
                    }
                }
            }
        }
    }

    fn emit_memory_call(&mut self, q: &Proto<L>, a: usize, miss: Block, adopt: Option<u8>) -> Option<V> {
        let mut env = vec![None; q.max_stack as usize];
        for i in 0..q.nparams as usize {
            env[i] = Some(Slot::Arg(a + 1 + i));
        }
        let mut writes = Vec::new();
        let mut checked = Vec::new();
        let mut pin = None;
        for (_, i) in q.insns() {
            match i.op() {
                Some(Op::Nop) => continue,
                Some(Op::Move) => env[i.a()] = env[i.b()],
                Some(Op::Return) => {
                    let result = if i.b() == 2 {
                        match env[i.a()]? {
                            Slot::Scalar(v, tag, width) if pin.is_none() => Some((v, tag, payload(width))),
                            Slot::Address(v, tag, owner) if pin == Some(owner) => Some((v, tag, PTR_MEM)),
                            _ => return None,
                        }
                    } else {
                        None
                    };
                    // No more guards. Keep all owners live through the last
                    // memory access, then release the original call window.
                    self.inline_writes(writes);
                    let finish = self.helper(finish::<L> as *const () as usize, &[PTR, Type::I32], Some(Type::I32));
                    // Call slot, 7-bit extent + result bit, one-based owner and adoption slots.
                    let owner = pin.map_or(0, |r| r - a);
                    let dst = adopt.map_or(0, |r| r as u32 + 1);
                    let window = (a as u32) | ((q.max_stack as u32) << 8)
                        | ((result.is_some() as u32) << 15) | ((owner as u32) << 16) | (dst << 24);
                    let w = self.i32c(window as i32 as i64);
                    let adopted = self.fb.call_fn(finish, &[self.frame, w])[0];
                    if let Some((v, tag, kind)) = result {
                        let s = self.slots();
                        self.fb.store(kind, s, v, Self::roff(a) + PAYLOAD);
                        self.store_tag(a, tag);
                    }
                    return Some(adopted);
                }
                None if L::jit_pin_operand(&i).is_some() => {
                    let reg = L::jit_pin_operand(&i)? as usize;
                    let Slot::Arg(owner) = env.get(reg).copied()?? else { return None };
                    pin = Some(owner);
                }
                None => match L::jit_memory(&i)? {
                    MemoryOp::Address { base, dst, tag, .. } => {
                        let owner = match env.get(base.reg as usize).copied()?? {
                            Slot::Arg(r) | Slot::Address(_, _, r) => r,
                            _ => return None,
                        };
                        let p = self.inline_base(&env, &mut checked, base, miss)?;
                        let off = self.ptrc(base.offset as i64);
                        let addr = self.fb.binary(BinaryOp::Iadd, p, off);
                        *env.get_mut(dst as usize)? = Some(Slot::Address(addr, tag, owner));
                    }
                    MemoryOp::Load { base, dst, tag, width } => {
                        let p = self.inline_base(&env, &mut checked, base, miss)?;
                        let v = self.load_width(p, base.offset, width);
                        *env.get_mut(dst as usize)? = Some(Slot::Scalar(v, tag, width));
                    }
                    MemoryOp::Store { base, src, tag, width } => {
                        let p = self.inline_base(&env, &mut checked, base, miss)?;
                        let v = match env.get(src as usize).copied()?? {
                            Slot::Arg(r) => {
                                if self.facts.tags[r] != Some(tag) {
                                    let t = self.tag(r);
                                    let ok = self.is_tag(t, tag);
                                    self.guard_or(ok, miss);
                                }
                                let s = self.slots();
                                self.fb.load(payload(width), s, Self::roff(r) + PAYLOAD)
                            }
                            Slot::Scalar(v, t, w) if t == tag && payload(w) == payload(width) => v,
                            _ => return None,
                        };
                        writes.push(Write::Store(p, base.offset, v, width));
                    }
                    MemoryOp::Copy { dst, src, bytes } => {
                        let d = self.inline_base(&env, &mut checked, dst, miss)?;
                        let src = match src {
                            Some(b) => Some((self.inline_base(&env, &mut checked, b, miss)?, b.offset)),
                            None => None,
                        };
                        writes.push(Write::Copy { dst: d, offset: dst.offset, src, bytes });
                    }
                    MemoryOp::LoadHandle { .. } | MemoryOp::Is { .. } | MemoryOp::Element { .. } => return None,
                },
                _ => return None,
            }
        }
        None
    }

    fn next_adoption(&self, a: usize, region: Option<&Region>) -> Option<u8> {
        let k = self.cur + 1;
        let &(pc, i) = self.an.insns.get(k)?;
        let (here, call) = self.an.insns[self.cur];
        if pc != here + call.len as usize || !i.is_ext() || !self.an.reachable[k]
            || self.an.leader[k] || region.is_some_and(|r| r.actions[pc] != Action::Emit)
        {
            return None;
        }
        let dst = L::jit_adopt_dst(&i)?;
        if dst as usize >= a || dst as usize >= self.n()
            || self.an.kind_def(k, dst as usize) != Kind::Boxed
            || !matches!(L::jit_ext(&i), ExtJit::Call { writes: Some((r, 1)), branch: None } if r == dst)
        {
            return None;
        }
        Some(dst)
    }

    pub(in crate::bytecode::jit::translate) fn inline_memory_call(
        &mut self, pc: usize, a: usize, n: usize, c: usize, region: Option<&Region>,
    ) -> Result<bool, String> {
        let Some((q, pin)) = self.memory_target(pc, a, n, c) else { return Ok(false) };
        let adopt = if pin { self.next_adoption(a, region) } else { None };
        let mut pending = None;
        let miss = self.fb.create_block();
        let join = self.fb.create_block();
        self.inlined.push(Rc::downgrade(&q));
        let target = self.ptrc(Rc::as_ptr(&q) as i64);
        let generation = self.i32c(q.tier.generation.get() as i64);
        let slot = self.i32c(a as i64);
        let check = self.helper(ready::<L> as *const () as usize, &[PTR, Type::I32, PTR, Type::I32], Some(Type::I32));
        let ok = self.fb.call_fn(check, &[self.frame, slot, target, generation])[0];
        self.guard_or(ok, miss);
        if let Some(adopted) = self.emit_memory_call(&q, a, miss, adopt) {
            if crate::bytecode::jit::log_enabled() {
                let suffix = if adopt.is_some() { " + adopt" } else { "" };
                crate::bytecode::jit::log(format_args!("{}@{pc}: inline memory {}{suffix}", self.p.name, q.name));
            }
            if let Some(dst) = adopt {
                let slow = self.fb.create_block();
                self.fb.brif(adopted, join, &[], slow, &[]);
                pending = Some((slow, dst));
            } else {
                self.fb.jump(join, &[]);
            }
        } else {
            self.fb.jump(miss, &[]);
        }
        self.fb.switch_to_block(miss);
        self.fb.mark_cold();
        let st = self.call_pc(super::super::helpers::h_call::<L> as super::super::helpers::H1<L> as usize, pc, None);
        self.status(st, pc);
        if let Some((slow, dst)) = pending {
            // A real call or an earlier pending pin must run the full adoption
            // once, with its own exception PC and live register state.
            self.fb.jump(slow, &[]);
            self.fb.switch_to_block(slow);
            self.fb.mark_cold();
            self.begin(self.cur + 1);
            let (at, i) = self.an.insns[self.cur];
            self.ext_call(at, &i, Some((dst, 1)), None)?;
        }
        self.fb.jump(join, &[]);
        self.fb.switch_to_block(join);
        Ok(true)
    }
}

// SAFETY: the JIT frame and fixed call slot are live. The weak target only
// identifies the prototype and is never dereferenced.
unsafe extern "C-unwind" fn ready<L: Lang>(frame: *mut Frame<L>, slot: u32, target: *const Proto<L>, generation: u32) -> u32 {
    let (lang, th) = (&*(*(*frame).interp).lang, &*(*(*frame).interp).th);
    if th.attention != 0 || th.frames.len() + 1 >= th.limit as usize || (L::SAFEPOINTS && th.entry_budget <= 1) {
        return 0;
    }
    let func = th.frames.last().unwrap_unchecked().base as usize + slot as usize;
    let Callee::Closure(c) = lang.callee_in(&th.stack[func]) else { return 0 };
    (std::ptr::eq(Rc::as_ptr(&c.proto), target)
        && c.proto.tier.generation.get() == generation && !c.proto.debug.locked()) as u32
}

// SAFETY: called once on the successful path after all guards. No callee
// frame was pushed, so clear the same slots as a real fixed-count return.
unsafe extern "C-unwind" fn finish<L: Lang>(frame: *mut Frame<L>, window: u32) -> u32 {
    let th = &mut *(*(*frame).interp).th;
    if L::SAFEPOINTS {
        th.entry_budget -= 1;
    }
    let base = th.frames.last().unwrap_unchecked().base as usize;
    let func = base + (window & 255) as usize;
    let extent = ((window >> 8) & 127) as usize;
    let owner = ((window >> 16) & 255) as usize;
    let dst = (window >> 24) as usize;
    let mut adopted = None;
    if owner != 0 {
        let lang = &mut *(*(*frame).interp).lang;
        let pin = &mut th.stack[func + owner];
        if dst != 0 && lang.jit_can_adopt_pin(pin) {
            adopted = Some(std::mem::take(pin));
        } else {
            lang.jit_transfer_pin(pin);
        }
    }
    th.clear(func, (func + 1 + extent).max(th.top).min(th.stack.len()));
    th.top = func + ((window >> 15) & 1) as usize;
    if let Some(pin) = adopted {
        th.stack[base + dst - 1] = pin;
        return 1;
    }
    0
}
