//! Guarded field and by-reference operations. A guard may only fail before
//! the first side effect, so the op's leaf or helper can do the whole operation instead.
use super::facts::Facts;
use super::*;
use crate::bytecode::jit::{ArrayLayout, ElementOp, ExtJit, FixedSlot, MemoryBase, MemoryOp, MemWidth};

/// The payload of a register holding a value of this width.
pub(super) fn payload(width: MemWidth) -> MemKind {
    match width {
        MemWidth::I8 | MemWidth::U8 | MemWidth::I16 | MemWidth::U16 | MemWidth::Word => MemKind::I32,
        MemWidth::Wide | MemWidth::Length => MemKind::I64,
        MemWidth::Pointer => PTR_MEM,
    }
}

impl<L: Lang> Tr<'_, '_, L> {
    pub(super) fn load_width(&mut self, p: V, offset: i32, width: MemWidth) -> V {
        let kind = match width {
            MemWidth::I8 => MemKind::I32S8,
            MemWidth::U8 => MemKind::I32U8,
            MemWidth::I16 => MemKind::I32S16,
            MemWidth::U16 => MemKind::I32U16,
            MemWidth::Length => MemKind::I64U32,
            MemWidth::Word | MemWidth::Wide | MemWidth::Pointer => payload(width),
        };
        self.fb.load(kind, p, offset)
    }

    pub(super) fn store_width(&mut self, p: V, offset: i32, v: V, width: MemWidth) {
        let (kind, v) = match width {
            MemWidth::I8 | MemWidth::U8 => (MemKind::I32U8, v),
            MemWidth::I16 | MemWidth::U16 => (MemKind::I32U16, v),
            MemWidth::Word => (MemKind::I32, v),
            MemWidth::Pointer if PTR != Type::I64 => (MemKind::I64, self.fb.convert(ConvOp::Uext, Type::I64, v)),
            MemWidth::Wide | MemWidth::Pointer | MemWidth::Length => (MemKind::I64, v),
        };
        self.fb.store(kind, p, v, offset);
    }

    /// The payload of register `r`, which must hold a value of `tag`.
    pub(super) fn source(&mut self, r: usize, tag: u8, kind: MemKind, miss: Block) -> V {
        if self.facts.tags[r] != Some(tag) {
            let t = self.tag(r);
            let matches = self.is_tag(t, tag);
            self.guard_or(matches, miss);
            self.facts.tags[r] = Some(tag);
        }
        if let Some(v) = self.held(r, kind) {
            return v;
        }
        let slots = self.slots();
        let v = self.fb.load(kind, slots, Self::roff(r) + PAYLOAD);
        self.hold(r, v, kind, false);
        v
    }

    fn loaded(&mut self, p: V, offset: i32, dst: u8, tag: u8, width: MemWidth) {
        let value = self.load_width(p, offset, width);
        self.memory_result(dst, tag, payload(width), value);
    }

    /// Load the counted handle stored at `p + offset` into `dst`, counting it.
    fn load_handle(&mut self, p: V, offset: i32, dst: u8, tag: u8, bias: i32) {
        let r = dst as usize;
        let word = self.fb.load(PTR_MEM, p, offset);
        let zero = self.ptrc(0);
        let some = self.fb.icmp(IntCC::Ne, word, zero);
        let (full, nil, done) = (self.fb.create_block(), self.fb.create_block(), self.fb.create_block());
        self.fb.brif(some, full, &[], nil, &[]);
        self.fb.switch_to_block(full);
        let bias = self.ptrc(bias as i64);
        let target = self.fb.binary(BinaryOp::Isub, word, bias);
        self.rc_inc_ptr(target);
        self.drop_reg(r);
        self.store_tag(r, tag);
        let slots = self.slots();
        self.fb.store(PTR_MEM, slots, target, Self::roff(r) + PAYLOAD);
        self.fb.jump(done, &[]);
        self.fb.switch_to_block(nil);
        self.drop_reg(r);
        self.store_tag(r, self.spec.nil_tag);
        self.fb.jump(done, &[]);
        self.fb.switch_to_block(done);
        self.facts.forget(r);
    }

    /// The address of element `index` (a register and its tag), `size` bytes each or as the
    /// array's type says.
    fn element_address(&mut self, array: V, index: (u8, u8), layout: ArrayLayout, size: Option<u32>, miss: Block) -> V {
        let i = self.source(index.0 as usize, index.1, MemKind::I32, miss);
        let len = self.fb.load(MemKind::I32, array, layout.len);
        let inside = self.fb.icmp(IntCC::Ult, i, len);
        self.guard_or(inside, miss);
        let flags = self.fb.load(MemKind::I32, array, layout.outside.0);
        let mask = self.i32c(layout.outside.1 as i64);
        let outside = self.fb.binary(BinaryOp::Band, flags, mask);
        let data = self.ptrc(layout.data as i64);
        let inline = self.fb.binary(BinaryOp::Iadd, array, data);
        let elsewhere = self.fb.load(PTR_MEM, array, layout.data);
        let data = self.fb.select(outside, elsewhere, inline);
        let size = match size {
            Some(n) => self.i32c(n as i64),
            None => {
                let ty = self.fb.load(PTR_MEM, array, layout.size.0);
                self.fb.load(MemKind::I32U16, ty, layout.size.1)
            }
        };
        let (mut i, mut size) = (i, size);
        if PTR == Type::I64 {
            i = self.fb.convert(ConvOp::Uext, Type::I64, i);
            size = self.fb.convert(ConvOp::Uext, Type::I64, size);
        }
        let offset = self.fb.binary(BinaryOp::Imul, i, size);
        self.fb.binary(BinaryOp::Iadd, data, offset)
    }

    /// `addr` in the object at `p`, or the same byte of its body where that is elsewhere: the
    /// pointer to it is behind the object's header, which ends `start` says where (a byte of the
    /// type), counted from `bias` behind `p`.
    fn outside_address(&mut self, p: V, addr: V, (ty, flags, mask): (i32, i32, u32), start: i32, bias: i32) -> V {
        let done = self.fb.create_block();
        let out = self.fb.append_block_param(done, PTR);
        let elsewhere = self.fb.create_block();
        let bits = self.fb.load(MemKind::I32, p, flags);
        let mask = self.i32c(mask as i64);
        let set = self.fb.binary(BinaryOp::Band, bits, mask);
        self.fb.brif(set, elsewhere, &[], done, &[addr]);
        self.fb.switch_to_block(elsewhere);
        let mt = self.fb.load(PTR_MEM, p, ty);
        let mut d = self.fb.load(MemKind::I32U8, mt, start);
        if PTR == Type::I64 {
            d = self.fb.convert(ConvOp::Uext, Type::I64, d);
        }
        // Everything before the body stays in the object.
        let head = self.fb.binary(BinaryOp::Iadd, p, d);
        let (b, seven, align) = (self.ptrc(bias as i64), self.ptrc(7), self.ptrc(-8));
        let head = self.fb.binary(BinaryOp::Iadd, head, b);
        let up = self.fb.binary(BinaryOp::Iadd, d, seven);
        let up = self.fb.binary(BinaryOp::Band, up, align);
        let at = self.fb.binary(BinaryOp::Iadd, p, up);
        let body = self.fb.load(PTR_MEM, at, bias);
        let off = self.fb.binary(BinaryOp::Isub, addr, head);
        let moved = self.fb.binary(BinaryOp::Iadd, body, off);
        let inside = self.fb.icmp(IntCC::Ult, addr, head);
        let found = self.fb.select(inside, addr, moved);
        self.fb.jump(done, &[found]);
        self.fb.switch_to_block(done);
        out
    }

    /// The address in register `r` and whether it is proven not to be null: a value of `tag`, or
    /// of `integer`, the tag of 64-bit integers that are addresses just as well.
    pub(super) fn address(&mut self, r: usize, tag: u8, integer: Option<u8>, miss: Block) -> (V, bool) {
        let known = self.facts.tags[r];
        let held = self.facts.held[r].filter(|h| h.kind == PTR_MEM);
        match integer {
            // Checked before, without learning which of the two it is.
            Some(_) if known.is_none() && held.is_some() => {}
            Some(int) if known.is_none() => {
                let t = self.tag(r);
                let matches = self.in_mask(1 << tag | 1 << int, t);
                self.guard_or(matches, miss);
            }
            Some(_) if known == integer => {}
            _ if known != Some(tag) => {
                let t = self.tag(r);
                let matches = self.is_tag(t, tag);
                self.guard_or(matches, miss);
                self.facts.tags[r] = Some(tag);
            }
            _ => {}
        }
        if let Some(h) = held {
            return (h.v, h.nonnull);
        }
        let slots = self.slots();
        let p = self.fb.load(PTR_MEM, slots, Self::roff(r) + PAYLOAD);
        // Not where the payload is known to be more than its low half.
        if known.is_none() || known != integer {
            self.hold(r, p, PTR_MEM, false);
        }
        (p, false)
    }

    fn memory_base(&mut self, b: MemoryBase, miss: Block) -> V {
        let reg = b.reg as usize;
        let (p, checked) = self.address(reg, b.tag, b.integer, miss);
        let zero = self.ptrc(0);
        if !checked {
            let valid = self.fb.icmp(IntCC::Ne, p, zero);
            self.guard_or(valid, miss);
            if let Some(h) = &mut self.facts.held[reg] {
                h.nonnull |= h.kind == PTR_MEM;
            }
        }
        if let Some((ty, flags, mask)) = b.header {
            let mt = self.fb.load(PTR_MEM, p, ty);
            let valid = self.fb.icmp(IntCC::Ne, mt, zero);
            if mask == 0 {
                self.guard_or(valid, miss);
                return p;
            }
            let bits = self.fb.load(MemKind::I32, p, flags);
            let mask = self.i32c(mask as i64);
            let set = self.fb.binary(BinaryOp::Band, bits, mask);
            let zero = self.i32c(0);
            let clear = self.fb.icmp(IntCC::Eq, set, zero);
            let inline = self.fb.binary(BinaryOp::Band, valid, clear);
            self.guard_or(inline, miss);
        }
        p
    }

    pub(super) fn memory_result(&mut self, dst: u8, tag: u8, kind: MemKind, value: V) {
        let r = dst as usize;
        if !self.known_trivial(r) {
            self.drop_reg(r);
        }
        if self.facts.tags[r] != Some(tag) {
            self.store_tag(r, tag);
        }
        self.facts.tags[r] = Some(tag);
        self.hold(r, value, kind, false);
        let slots = self.slots();
        self.fb.store(kind, slots, value, Self::roff(r) + PAYLOAD);
    }

    pub(super) fn memory(&mut self, pc: usize, insn: &Insn, op: MemoryOp) -> Result<bool, String> {
        use MemoryOp::*;
        let boxed = match op {
            Address { base, dst, .. } | Load { base, dst, .. } | LoadHandle { base, dst, .. } | Is { base, dst, .. } =>
                self.var(base.reg as usize).is_none() && self.boxed(dst as usize).is_ok(),
            Store { base, src, .. } =>
                self.var(base.reg as usize).is_none() && self.var(src as usize).is_none(),
            Copy { dst, src, bytes } => bytes > 0 && bytes <= 128 && bytes % 4 == 0
                && self.var(dst.reg as usize).is_none() && src.is_none_or(|b| self.var(b.reg as usize).is_none()),
            Element { array, index, op, .. } => self.var(array.reg as usize).is_none() && self.var(index.0 as usize).is_none()
                && match op {
                    ElementOp::Address { dst, .. } | ElementOp::Load { dst, .. } | ElementOp::LoadHandle { dst, .. } =>
                        self.boxed(dst as usize).is_ok(),
                    ElementOp::Store { src, .. } => self.var(src as usize).is_none(),
                },
        };
        let (ExtJit::Leaf { writes, leaf }, true) = (L::jit_ext(insn), boxed) else {
            return Ok(false);
        };
        let before = self.facts.clone();
        let miss = self.fb.create_block();
        let scalar = |wide| if wide { MemKind::I64 } else { MemKind::I32 };
        match op {
            Address { base, dst, tag, body } => {
                let outside = base.header.zip(body);
                let p = self.memory_base(MemoryBase { header: base.header.map(|(t, f, m)| (t, f, if body.is_some() { 0 } else { m })), ..base }, miss);
                let off = self.ptrc(base.offset as i64);
                let mut addr = self.fb.binary(BinaryOp::Iadd, p, off);
                if let Some(((ty, flags, mask), (start, bias))) = outside {
                    addr = self.outside_address(p, addr, (ty, flags, mask), start, bias);
                }
                self.memory_result(dst, tag, PTR_MEM, addr);
                // Only an unchanged address inherits the non-null proof.
                self.hold(dst as usize, addr, PTR_MEM, base.offset == 0);
            }
            Load { base, dst, tag, width } => {
                let p = self.memory_base(base, miss);
                self.loaded(p, base.offset, dst, tag, width);
            }
            LoadHandle { base, dst, tag, bias } => {
                let p = self.memory_base(base, miss);
                self.load_handle(p, base.offset, dst, tag, bias);
            }
            Store { base, src, tag, width } => {
                let p = self.memory_base(base, miss);
                let value = self.source(src as usize, tag, payload(width), miss);
                self.store_width(p, base.offset, value, width);
            }
            Is { base, through, word, dst, tag } => {
                let p = self.memory_base(base, miss);
                let ty = self.fb.load(PTR_MEM, p, through.0);
                let id = self.fb.load(MemKind::I32, ty, through.1);
                let word = self.i32c(word as i32 as i64);
                let same = self.fb.icmp(IntCC::Eq, id, word);
                self.memory_result(dst, tag, MemKind::I32, same);
            }
            Element { array, index, layout, op } => {
                let array = self.memory_base(array, miss);
                let bytes = |width| match width {
                    MemWidth::I8 | MemWidth::U8 => 1,
                    MemWidth::I16 | MemWidth::U16 => 2,
                    MemWidth::Word | MemWidth::Length => 4,
                    MemWidth::Wide | MemWidth::Pointer => 8,
                };
                match op {
                    ElementOp::Address { dst, tag } => {
                        let p = self.element_address(array, index, layout, None, miss);
                        self.memory_result(dst, tag, PTR_MEM, p);
                        self.hold(dst as usize, p, PTR_MEM, true);
                    }
                    ElementOp::Load { dst, tag, width } => {
                        let p = self.element_address(array, index, layout, Some(bytes(width)), miss);
                        self.loaded(p, 0, dst, tag, width);
                    }
                    ElementOp::LoadHandle { dst, tag, bias } => {
                        let p = self.element_address(array, index, layout, Some(8), miss);
                        self.load_handle(p, 0, dst, tag, bias);
                    }
                    ElementOp::Store { src, tag, width } => {
                        let value = self.source(src as usize, tag, payload(width), miss);
                        let p = self.element_address(array, index, layout, Some(bytes(width)), miss);
                        self.store_width(p, 0, value, width);
                    }
                }
            }
            Copy { dst, src, bytes } => {
                let d = self.memory_base(dst, miss);
                let source = src.map(|b| (self.memory_base(b, miss), b.offset));
                // Read the full range before writing, including for partial overlap.
                let mut chunks = Vec::new();
                for i in (0..bytes as i32).step_by(8) {
                    let wide = bytes as i32 - i >= 8;
                    let kind = scalar(wide);
                    let value = match source {
                        Some((s, off)) => self.fb.load(kind, s, off + i),
                        None if wide => self.i64c(0),
                        None => self.i32c(0),
                    };
                    chunks.push((kind, value, i));
                }
                for (kind, value, i) in chunks {
                    self.fb.store(kind, d, value, dst.offset + i);
                }
            }
        }
        let next = pc + insn.len as usize;
        self.memory_join(miss, next, before, |t| t.ext_slow(pc, insn, writes, leaf))?;
        self.keep_tags = true;
        Ok(true)
    }

    pub(super) fn fixed_slot(&self, pc: usize) -> Option<FixedSlot> {
        let k = self.fixed.binary_search_by_key(&pc, |&(at, _)| at).ok()?;
        Some(self.fixed[k].1)
    }

    /// Copy between register `A` of `insn` and a variable at a fixed address.
    pub(super) fn fixed_copy(&mut self, pc: usize, insn: &Insn, slot: FixedSlot) -> Result<bool, String> {
        let ExtJit::Leaf { writes, leaf } = L::jit_ext(insn) else { return Ok(false) };
        let r = insn.a();
        if self.var(r).is_some() || (!slot.store && self.boxed(r).is_err()) || (slot.store && slot.tag.is_none()) {
            return Ok(false);
        }
        let before = self.facts.clone();
        let miss = self.fb.create_block();
        let at = self.ptrc(slot.addr as i64);
        let t = self.fb.load(MemKind::I32U8, at, 0);
        match slot.tag {
            Some(tag) => {
                let ok = self.is_tag(t, tag);
                self.guard_or(ok, miss);
                if slot.store {
                    if self.facts.tags[r] != Some(tag) {
                        let t = self.tag(r);
                        let ok = self.is_tag(t, tag);
                        self.guard_or(ok, miss);
                        self.facts.tags[r] = Some(tag);
                    }
                    let slots = self.slots();
                    let v = self.fb.load(MemKind::I64, slots, Self::roff(r) + PAYLOAD);
                    self.fb.store(MemKind::I64, at, v, PAYLOAD);
                } else {
                    let kind = Self::payload_kind(tag);
                    let v = self.fb.load(kind, at, PAYLOAD);
                    self.memory_result(r as u8, tag, kind, v);
                }
            }
            None => {
                let copy = self.fb.create_block();
                let counted = self.fb.create_block();
                let trivial = self.in_mask(self.spec.trivial, t);
                self.fb.brif(trivial, copy, &[], counted, &[]);
                self.fb.switch_to_block(counted);
                match self.spec.rc {
                    Some(rc) => {
                        let ok = self.in_mask(rc.tags & !(1 << slot.moved), t);
                        self.guard_or(ok, miss);
                        self.rc_inc(at, 0);
                        self.fb.jump(copy, &[]);
                    }
                    None => self.fb.jump(miss, &[]),
                }
                self.fb.switch_to_block(copy);
                self.copy_boxed(r, Src::Mem(at, 0));
                self.facts.forget(r);
            }
        }
        let next = pc + insn.len as usize;
        self.memory_join(miss, next, before, |t| t.ext_slow(pc, insn, writes, leaf))?;
        self.keep_tags = true;
        Ok(true)
    }

    /// Join the inline path with `slow` in block `miss`. What the inline path learned about the
    /// registers since `before` is checked after `slow`, which leaves at `next` when it differs.
    pub(super) fn memory_join(
        &mut self,
        miss: Block,
        next: usize,
        before: Facts,
        slow: impl FnOnce(&mut Self) -> Result<(), String>,
    ) -> Result<(), String> {
        // `slow` writes the same registers, other values among them.
        let wrote: Vec<bool> = (0..self.n()).map(|r| self.may_write(self.cur, r)).collect();
        let after = self.facts.clone();
        if self.aot || self.outer.is_some() || self.loose.contains(&(next as u32)) {
            let done = self.fb.create_block();
            self.fb.jump(done, &[]);
            self.fb.switch_to_block(miss);
            self.fb.mark_cold();
            self.facts = before.clone();
            slow(self)?;
            if !self.fb.is_filled() {
                self.fb.jump(done, &[]);
            }
            self.fb.switch_to_block(done);
            self.facts = before;
            for r in (0..wrote.len()).filter(|&r| wrote[r]) {
                self.facts.forget(r);
            }
            return Ok(());
        }
        let fresh = |r: &usize| {
            after.held[*r].is_some_and(|h| wrote[*r] || before.held[*r].is_none_or(|b| (b.v, b.kind) != (h.v, h.kind)))
        };
        let moved: Vec<usize> = (0..after.held.len()).filter(fresh).collect();
        let done = self.fb.create_block();
        let mut args = Vec::new();
        for h in moved.iter().filter_map(|&r| after.held[r]) {
            self.fb.append_block_param(done, h.kind.ty());
            args.push(h.v);
        }
        self.fb.jump(done, &args);

        self.fb.switch_to_block(miss);
        self.fb.mark_cold();
        self.facts = before.clone();
        slow(self)?;
        if !self.fb.is_filled() {
            // `slow` wrote to the slots behind the facts' back.
            self.facts.clear();
            let mut fine: Option<V> = None;
            let mut also = |t: &mut Self, ok: V| {
                fine = Some(match fine {
                    Some(f) => t.fb.binary(BinaryOp::Band, f, ok),
                    None => ok,
                });
            };
            for r in (0..after.tags.len()).filter(|&r| wrote[r] || after.tags[r] != before.tags[r]) {
                let Some(tag) = after.tags[r] else { continue };
                let t = self.tag(r);
                let ok = self.is_tag(t, tag);
                also(self, ok);
            }
            let mut args = Vec::new();
            for r in 0..after.held.len() {
                let Some(h) = after.held[r] else { continue };
                let new = moved.contains(&r);
                let v = if new {
                    let slots = self.slots();
                    let v = self.fb.load(h.kind, slots, Self::roff(r) + PAYLOAD);
                    args.push(v);
                    v
                } else {
                    h.v
                };
                if h.nonnull && (new || !before.held[r].is_some_and(|b| b.nonnull)) {
                    let zero = self.ptrc(0);
                    let ok = self.fb.icmp(IntCC::Ne, v, zero);
                    also(self, ok);
                }
            }
            match fine {
                Some(ok) => {
                    let leave = self.fb.create_block();
                    self.fb.brif(ok, done, &args, leave, &[]);
                    self.fb.switch_to_block(leave);
                    self.fb.mark_cold();
                    self.exit(next, EXIT_RESUME);
                    self.fact_exits.push(next as u32);
                }
                None => self.fb.jump(done, &args),
            }
        }
        self.fb.switch_to_block(done);
        self.facts = after;
        for (k, &r) in moved.iter().enumerate() {
            if let Some(h) = &mut self.facts.held[r] {
                h.v = self.fb.block_params(done)[k];
            }
        }
        Ok(())
    }
}
