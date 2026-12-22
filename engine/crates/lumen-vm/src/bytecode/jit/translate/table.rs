//! Inline table access (`Lang::JIT_TABLE`, see [`TableSpec`]): `GetIndex` / `SetIndex` with a
//! key inside the array part and `Len`. Every guard (tag, key, bounds, borrow state, the spec's
//! zero fields) branches to the op's helper, which runs the interpreter's semantics; nothing is
//! written before the last guard passed.

use lumen_codegen::{BinaryOp, Block, ConvOp, FloatCC, IntCC, MemFlags, MemKind, Type, Value as V};

use super::{Sym, Tr, PAYLOAD, RC_CLASS, VS};
use crate::bytecode::insn::Insn;
use crate::bytecode::op::Op;
use crate::bytecode::jit::analyze::{self, Kind};
use crate::bytecode::jit::{helpers, off, ArraySpec, FieldSpec, PackFns, SlotLayout, SlotSpec, TableSpec, Width, Zero};
use crate::bytecode::Lang;
use crate::exec::native::{HANDLE_AS_I64, PTR, PTR_MEM, U32_AS_PTR};
use crate::heap::BORROW_MUT;
use crate::table::packed_vec::{PACKED_FLAT, PACKED_LEN, PACKED_PLAIN, PACKED_PTR};
use crate::value::{PackLayoutInfo, VmValue};


fn array_spec<L: Lang>() -> Option<(TableSpec, ArraySpec)> {
    let t = L::JIT_TABLE?;
    let a = t.array?;
    (a.words.layout.word_size == 8).then_some((t, a))
}

impl<L: Lang> Tr<'_, '_, L> {
    /// Whether register `r` can hold an array key on the inline path.
    fn key_kind_ok(&self, r: usize) -> bool {
        match self.kind(r) {
            Kind::Num | Kind::Boxed => true,
            Kind::Int => self.spec.int_tag.is_some() || self.spec.num_ints,
            _ => false,
        }
    }

    /// `GetIndex` / `SetIndex` read an unboxed integer key as one.
    pub(super) fn index_takes_int(&self) -> bool {
        array_spec::<L>().is_some()
    }

    pub(super) fn get_index_inlines(&self, insn: &Insn) -> bool {
        array_spec::<L>().is_some() && self.kind(insn.b()) == Kind::Boxed && self.key_kind_ok(insn.c())
    }

    pub(super) fn set_index_inlines(&self, insn: &Insn) -> bool {
        array_spec::<L>().is_some()
            && self.kind(insn.b()) == Kind::Boxed
            && self.key_kind_ok(insn.c())
            && matches!(self.kind(insn.a()), Kind::Num | Kind::Bool | Kind::Boxed)
    }

    pub(super) fn len_inlines(&self, insn: &Insn) -> bool {
        L::JIT_TABLE.is_some_and(|t| t.len.is_some()) && self.kind(insn.b()) == Kind::Boxed
    }

    /// The handle of the table in register `r` (else to `slow`).
    fn table_handle(&mut self, ts: &TableSpec, r: usize, slow: Block) -> V {
        let t = self.tag(r);
        let ok = self.is_tag(t, ts.tag);
        self.guard_or(ok, slow);
        let s = self.slots();
        self.fb.load(PTR_MEM, s, Self::roff(r) + PAYLOAD)
    }

    fn borrow_ok(&mut self, ts: &TableSpec, h: V, write: bool, slow: Block) {
        let Some(at) = ts.borrow else { return };
        let b = self.fb.load(MemKind::I32U16, h, at());
        let ok = if write {
            let z = self.i32c(0);
            self.fb.icmp(IntCC::Eq, b, z)
        } else {
            let m = self.i32c(BORROW_MUT as i64);
            self.fb.icmp(IntCC::Ult, b, m)
        };
        self.guard_or(ok, slow);
    }

    fn zeros_ok(&mut self, h: V, zs: &[Zero], slow: Block) {
        for z in zs {
            let (mk, ty) = match z.width {
                Width::U8 => (MemKind::I32U8, Type::I32),
                Width::U32 => (MemKind::I32, Type::I32),
                Width::U64 => (MemKind::I64, Type::I64),
            };
            let v = self.fb.load(mk, h, (z.offset)());
            let zero = self.fb.iconst(ty, 0);
            let ok = self.fb.icmp(IntCC::Eq, v, zero);
            self.guard_or(ok, slow);
        }
    }

    /// The array element index (I64) key register `r` names: an integer, or a number with an
    /// integral value, minus the array's base key (else to `slow`).
    fn array_index(&mut self, r: usize, base: i64, slow: Block) -> V {
        let b = self.i64c(base);
        match (self.var(r), self.kind(r)) {
            (Some(var), Kind::Int) => {
                let i = self.fb.use_var(var);
                self.fb.binary(BinaryOp::Isub, i, b)
            }
            (Some(var), _) => {
                let n = self.fb.use_var(var);
                self.num_index(n, b, slow)
            }
            (None, _) => {
                let join = self.fb.create_block();
                let res = self.fb.append_block_param(join, Type::I64);
                let t = self.tag(r);
                if let Some(it) = self.spec.int_tag {
                    let is_i = self.is_tag(t, it);
                    let ib = self.fb.create_block();
                    let next = self.fb.create_block();
                    self.fb.brif(is_i, ib, &[], next, &[]);
                    self.fb.switch_to_block(ib);
                    let i = self.payload_i64(r);
                    let k = self.fb.binary(BinaryOp::Isub, i, b);
                    self.fb.jump(join, &[k]);
                    self.fb.switch_to_block(next);
                }
                let is_n = self.is_tag(t, self.spec.num_tag);
                self.guard_or(is_n, slow);
                let n = self.payload_f64(r);
                let k = self.num_index(n, b, slow);
                self.fb.jump(join, &[k]);
                self.fb.switch_to_block(join);
                res
            }
        }
    }

    fn num_index(&mut self, n: V, base: V, slow: Block) -> V {
        let i = self.fb.convert(ConvOp::ToSintSat, Type::I64, n);
        let back = self.fb.convert(ConvOp::FromSint, Type::F64, i);
        let exact = self.fb.fcmp(FloatCC::Eq, back, n);
        self.guard_or(exact, slow);
        self.fb.binary(BinaryOp::Isub, i, base)
    }

    /// The address of element `idx` of the array part of table `h` (else, out of bounds, to
    /// `slow`).
    fn element(&mut self, a: &ArraySpec, h: V, idx: V, slow: Block) -> V {
        let vec = (a.vec)();
        let len = self.fb.load(MemKind::I64U32, h, vec + PACKED_LEN as i32);
        let inb = self.fb.icmp(IntCC::Ult, idx, len);
        self.guard_or(inb, slow);
        let elems = self.fb.load(PTR_MEM, h, vec + PACKED_PTR as i32);
        let idx = self.i64_to_ptr(idx);
        let three = self.ptrc(3);
        let off = self.fb.binary(BinaryOp::Ishl, idx, three);
        self.fb.binary(BinaryOp::Iadd, elems, off)
    }

    /// Whether word `w` holds a number (its bits above the payload are no tag).
    pub(super) fn word_is_num(&mut self, lay: PackLayoutInfo, w: V) -> V {
        let sh = self.i64c(lay.tag_shift as i64);
        let hi = self.fb.binary(BinaryOp::Ushr, w, sh);
        let m = self.i64c(0x7fff);
        let hi = self.fb.binary(BinaryOp::Band, hi, m);
        let canon = self.i64c(((lay.canon_nan >> lay.tag_shift) & 0x7fff) as i64);
        self.fb.icmp(IntCC::Ule, hi, canon)
    }

    /// The word of the number `v` (NaN canonicalized).
    fn num_word(&mut self, a: &ArraySpec, v: V) -> V {
        self.num_word_of(a.words.layout, v)
    }

    pub(super) fn scratch_addr(&mut self) -> V {
        let o = self.fb.iconst(PTR, off::SCRATCH as i64);
        self.fb.binary(BinaryOp::Iadd, self.frame, o)
    }

    pub(super) fn slot_addr(&mut self, r: usize) -> V {
        let s = self.slots();
        let o = self.fb.iconst(PTR, Self::roff(r) as i64);
        self.fb.binary(BinaryOp::Iadd, s, o)
    }

    /// `GetIndex a, b, c` with the element read inline: a number or the hole converted here,
    /// anything else through the encoding's `unpack`.
    pub(super) fn get_index_inline(&mut self, pc: usize, insn: &Insn) -> Result<(), String> {
        let (ts, arr) = array_spec::<L>().ok_or("no array spec")?;
        let (a, b, c) = (insn.a(), insn.b(), insn.c());
        self.boxed(a)?;
        let slow = self.fb.create_block();
        let join = self.fb.create_block();
        let h = self.table_handle(&ts, b, slow);
        let idx = self.array_index(c, arr.base, slow);
        self.borrow_ok(&ts, h, false, slow);
        let addr = self.element(&arr, h, idx, slow);
        let w = self.fb.load(MemKind::I64, addr, 0);

        let numb = self.fb.create_block();
        let other = self.fb.create_block();
        let isn = self.word_is_num(arr.words.layout, w);
        self.fb.brif(isn, numb, &[], other, &[]);
        self.fb.switch_to_block(numb);
        self.num_word_to(a, w, join)?;

        self.fb.switch_to_block(other);
        if self.typed.is_some_and(|(t, _)| t == a) {
            self.fb.mark_cold();
        }
        let hole = self.i64c(arr.words.layout.hole as i64);
        let is_hole = self.fb.icmp(IntCC::Eq, w, hole);
        let holeb = self.fb.create_block();
        let unb = self.fb.create_block();
        self.fb.brif(is_hole, holeb, &[], unb, &[]);
        self.fb.switch_to_block(holeb);
        self.zeros_ok(h, ts.miss_ok, slow);
        self.drop_reg(a);
        self.store_tag(a, self.spec.nil_tag);
        self.fb.jump(join, &[]);

        self.fb.switch_to_block(unb);
        self.store_word(arr.words, a, w, join);

        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        self.generic(pc, insn)?;
        if !self.fb.is_filled() {
            self.fb.jump(join, &[]);
        }
        self.fb.switch_to_block(join);
        Ok(())
    }

    /// The word of a clone of the boxed value in register `r`: numbers, the empty value,
    /// booleans and counted handles inline, the rest through the encoding's `pack`.
    fn pack_boxed(&mut self, arr: &ArraySpec, r: usize) -> V {
        let lay = arr.words.layout;
        let join = self.fb.create_block();
        let res = self.fb.append_block_param(join, Type::I64);
        let t = self.tag(r);

        let next = self.fb.create_block();
        let nb = self.fb.create_block();
        let is_n = self.is_tag(t, self.spec.num_tag);
        self.fb.brif(is_n, nb, &[], next, &[]);
        self.fb.switch_to_block(nb);
        let x = self.payload_f64(r);
        let w = self.num_word(arr, x);
        self.fb.jump(join, &[w]);
        self.fb.switch_to_block(next);

        let nil = self.spec.nil_tag;
        if let Some(&nw) = lay.by_tag.get(nil as usize) {
            let next = self.fb.create_block();
            let is_nil = self.is_tag(t, nil);
            let w = self.i64c(nw as i64);
            self.fb.brif(is_nil, join, &[w], next, &[]);
            self.fb.switch_to_block(next);
        }
        let bt = <L::Value as VmValue>::BOOL_TAG;
        if let Some(&bw) = lay.by_tag.get(bt as usize) {
            let next = self.fb.create_block();
            let bb = self.fb.create_block();
            let is_b = self.is_tag(t, bt);
            self.fb.brif(is_b, bb, &[], next, &[]);
            self.fb.switch_to_block(bb);
            let s = self.slots();
            let byte = self.fb.load(MemKind::I64U8, s, Self::roff(r) + Self::BOOL);
            let tagw = self.i64c(bw as i64);
            let w = self.fb.binary(BinaryOp::Bor, tagw, byte);
            self.fb.jump(join, &[w]);
            self.fb.switch_to_block(next);
        }
        let handles = self.inline_handles(arr);
        if handles != 0 {
            let next = self.fb.create_block();
            let hb = self.fb.create_block();
            let is_h = self.in_mask(handles, t);
            self.fb.brif(is_h, hb, &[], next, &[]);
            self.fb.switch_to_block(hb);
            let w = self.handle_word(lay, r, t);

            let s = self.slots();
            self.rc_inc(s, Self::roff(r));
            self.fb.jump(join, &[w]);
            self.fb.switch_to_block(next);
        }
        let sa = self.slot_addr(r);
        let f = self.helper(arr.words.pack as usize, &[PTR], Some(Type::I64));
        let w = self.fb.call_fn(f, &[sa])[0];
        self.fb.jump(join, &[w]);
        self.fb.switch_to_block(join);
        res
    }

    /// Value tags (bit `t`) of counted handles whose word is their `by_tag` word with the
    /// handle's pointer as payload.
    fn inline_handles(&self, arr: &ArraySpec) -> u64 {
        self.inline_handles_of(arr.words.layout)
    }

    pub(super) fn inline_handles_of(&self, lay: PackLayoutInfo) -> u64 {
        let Some(rc) = self.spec.rc else { return 0 };
        let by = lay.by_tag;
        let mut m = 0;
        for (t, &w) in by.iter().enumerate().take(64) {
            let unique = by.iter().filter(|&&x| x == w).count() == 1;
            if rc.tags >> t & 1 != 0 && w != 0 && unique && w != lay.hole {
                m |= 1 << t;
            }
        }
        m
    }

    /// Store a clone of the borrowed word `w` (not the hole) in boxed register `a`, releasing
    /// what `a` held: payload-free trivial values, booleans and counted handles inline (the
    /// count taken before `a` is released, which may own the word's container), anything else
    /// through the encoding's `unpack`. Continues at `join`.
    pub(super) fn store_word(&mut self, words: PackFns, a: usize, w: V, join: Block) {
        let lay = words.layout;
        let handles = self.inline_handles_of(lay);
        let bt = <L::Value as VmValue>::BOOL_TAG;
        let npm = self.i64c(!lay.payload_mask as i64);
        let hi = self.fb.binary(BinaryOp::Band, w, npm);
        let pm = self.i64c(lay.payload_mask as i64);
        let pay = self.fb.binary(BinaryOp::Band, w, pm);
        // The tags that store a tag and a payload release the register's old value at one place.
        let mut commit: Option<Block> = None;
        for (t, &bw) in lay.by_tag.iter().enumerate().take(64) {
            let unique = lay.by_tag.iter().filter(|&&x| x == bw).count() == 1;
            if t as u8 == lay.num_tag || bw == lay.hole || !unique {
                continue;
            }
            let (triv, handle) = (self.spec.trivial >> t & 1 != 0, handles >> t & 1 != 0);
            if !triv && !handle {
                continue;
            }
            let c = self.i64c(bw as i64);
            let eq = if triv && t as u8 != bt {
                self.fb.icmp(IntCC::Eq, w, c)
            } else {
                self.fb.icmp(IntCC::Eq, hi, c)
            };
            let hit = self.fb.create_block();
            let next = self.fb.create_block();
            self.fb.brif(eq, hit, &[], next, &[]);
            self.fb.switch_to_block(hit);
            if t as u8 == bt {
                self.drop_reg(a);
                let s = self.slots();
                let byte = self.fb.convert(ConvOp::Wrap, Type::I32, pay);
                self.fb.store(MemKind::I32U8, s, byte, Self::roff(a) + Self::BOOL);
                self.store_tag(a, t as u8);
                self.fb.jump(join, &[]);
            } else {
                if handle {
                    let ptr = if PTR == Type::I64 { pay } else { self.fb.convert(ConvOp::Wrap, PTR, pay) };
                    self.rc_inc_ptr(ptr);
                }
                let cb = match commit {
                    Some(cb) => cb,
                    None => {
                        let cb = self.fb.create_block();
                        self.fb.append_block_param(cb, Type::I32);
                        self.fb.append_block_param(cb, Type::I64);
                        commit = Some(cb);
                        cb
                    }
                };
                let tv = self.i32c(t as i64);
                self.fb.jump(cb, &[tv, pay]);
            }
            self.fb.switch_to_block(next);
        }
        self.fb.mark_cold();
        let sc = self.scratch_addr();
        let f = self.helper(words.unpack as usize, &[Type::I64, PTR], None);
        self.fb.call_fn(f, &[w, sc]);
        self.drop_reg(a);
        let w0 = self.fb.load(MemKind::I64, self.frame, off::SCRATCH);
        let w1 = self.fb.load(MemKind::I64, self.frame, off::SCRATCH + 8);
        let s = self.slots();
        self.fb.store(MemKind::I64, s, w0, Self::roff(a));
        self.fb.store(MemKind::I64, s, w1, Self::roff(a) + 8);
        self.fb.jump(join, &[]);
        if let Some(cb) = commit {
            self.fb.switch_to_block(cb);
            let tv = self.fb.block_params(cb)[0];
            let pv = self.fb.block_params(cb)[1];
            self.drop_reg(a);
            let s = self.slots();
            self.fb.store(MemKind::I64, s, pv, Self::roff(a) + PAYLOAD);
            self.fb.store(MemKind::I32U8, s, tv, Self::roff(a));
            self.fb.jump(join, &[]);
        }
    }

    /// `SetIndex a, b, c` with the element written inline (the old word released after).
    pub(super) fn set_index_inline(&mut self, pc: usize, insn: &Insn) -> Result<(), String> {
        let (ts, arr) = array_spec::<L>().ok_or("no array spec")?;
        let (a, b, c) = (insn.a(), insn.b(), insn.c());
        let lay = arr.words.layout;
        let slow = self.fb.create_block();
        let join = self.fb.create_block();
        let h = self.table_handle(&ts, b, slow);
        let idx = self.array_index(c, arr.base, slow);
        self.borrow_ok(&ts, h, true, slow);
        self.zeros_ok(h, ts.write_ok, slow);
        let addr = self.element(&arr, h, idx, slow);

        let kind = self.kind(a);
        let w = match (self.var(a), kind) {
            (Some(var), Kind::Num) => {
                let v = self.fb.use_var(var);
                self.num_word(&arr, v)
            }
            (Some(var), Kind::Bool) => {
                let v = self.fb.use_var(var);
                let v = self.fb.convert(ConvOp::Uext, Type::I64, v);
                let bw = lay.by_tag.get(<L::Value as VmValue>::BOOL_TAG as usize).copied().ok_or("bool word")?;
                let tagw = self.i64c(bw as i64);
                self.fb.binary(BinaryOp::Bor, tagw, v)
            }
            (None, _) => self.pack_boxed(&arr, a),
            _ => return Err(format!("register {a}: no inline array store")),
        };
        let old = self.fb.load(MemKind::I64, addr, 0);
        self.fb.store(MemKind::I64, addr, w, 0);
        if kind == Kind::Boxed {
            let vec = (arr.vec)();
            let z = self.i32c(0);
            self.fb.store(MemKind::I32U8, h, z, vec + PACKED_PLAIN as i32);
            self.fb.store(MemKind::I32U8, h, z, vec + PACKED_FLAT as i32);
        }

        let rel = self.fb.create_block();
        let not_num = self.fb.create_block();
        let isn = self.word_is_num(arr.words.layout, old);
        self.fb.brif(isn, join, &[], not_num, &[]);
        self.fb.switch_to_block(not_num);
        let hole = self.i64c(lay.hole as i64);
        let is_hole = self.fb.icmp(IntCC::Eq, old, hole);
        let not_hole = self.fb.create_block();
        self.fb.brif(is_hole, join, &[], not_hole, &[]);
        self.fb.switch_to_block(not_hole);
        if let Some(&bw) = lay.by_tag.get(<L::Value as VmValue>::BOOL_TAG as usize) {
            let m = self.i64c(!(lay.payload_mask as i64));
            let tagbits = self.fb.binary(BinaryOp::Band, old, m);
            let bwv = self.i64c(bw as i64);
            let is_b = self.fb.icmp(IntCC::Eq, tagbits, bwv);
            self.fb.brif(is_b, join, &[], rel, &[]);
        } else {
            self.fb.jump(rel, &[]);
        }
        self.fb.switch_to_block(rel);
        let f = self.helper(arr.words.release as usize, &[Type::I64], None);
        self.fb.call_fn(f, &[old]);
        self.fb.jump(join, &[]);

        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        self.generic(pc, insn)?;
        if !self.fb.is_filled() {
            self.fb.jump(join, &[]);
        }
        self.fb.switch_to_block(join);
        Ok(())
    }

    /// `Len a, b` of a table through the spec's `len`.
    pub(super) fn len_inline(&mut self, pc: usize, insn: &Insn) -> Result<(), String> {
        let ts = L::JIT_TABLE.ok_or("no table spec")?;
        let ls = ts.len.ok_or("no len spec")?;
        let (a, b) = (insn.a(), insn.b());
        self.boxed(a)?;
        let slow = self.fb.create_block();
        let join = self.fb.create_block();
        let h = self.table_handle(&ts, b, slow);
        self.borrow_ok(&ts, h, false, slow);
        self.zeros_ok(h, ls.ok, slow);
        let f = self.helper(ls.len as usize, &[PTR], Some(Type::I64));
        let n = self.fb.call_fn(f, &[h])[0];
        let z = self.i64c(0);
        let ok = self.fb.icmp(IntCC::Sge, n, z);
        self.guard_or(ok, slow);
        self.drop_reg(a);
        if self.spec.int_tag.is_some() {
            self.raw_int(a, n);
        } else {
            let x = self.fb.convert(ConvOp::FromSint, Type::F64, n);
            self.raw_num(a, x);
        }
        self.fb.jump(join, &[]);

        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        self.generic(pc, insn)?;
        if !self.fb.is_filled() {
            self.fb.jump(join, &[]);
        }
        self.fb.switch_to_block(join);
        Ok(())
    }

    /// The field spec and the site's cache cell address when `GetField` / `SetField` `insn`
    /// can run inline.
    fn field_site(&self, insn: &Insn) -> Option<(TableSpec, FieldSpec)> {
        let ts = L::JIT_TABLE?;
        let fs = ts.field?;
        let rc = self.spec.rc?;
        if std::mem::size_of::<L::Ic>() != 4 || self.kind(insn.b()) != Kind::Boxed {
            return None;
        }
        let k = &self.p.consts[insn.k()];
        // SAFETY: the layout contract: the tag byte first.
        let tag = unsafe { *(k as *const L::Value as *const u8) };
        if rc.tags >> tag & 1 == 0 {
            return None;
        }
        Some((ts, fs))
    }

    pub(super) fn get_field_inlines(&self, insn: &Insn) -> bool {
        self.field_site(insn).is_some()
    }

    pub(super) fn set_field_inlines(&self, insn: &Insn) -> bool {
        self.field_site(insn).is_some() && matches!(self.kind(insn.a()), Kind::Num | Kind::Bool | Kind::Boxed)
    }

    /// The address of the entry of table `h` the site's cache names, when it holds the
    /// constant key `k` (else to `slow`).
    fn field_entry(&mut self, fs: &FieldSpec, insn: &Insn, h: V, slow: Block) -> V {
        let k = insn.k();
        let icp = self.sym(Sym::Ic(insn.ic() as u32), self.p.ic(insn.ic()) as *const _ as i64);
        let hint = self.fb.load(U32_AS_PTR, icp, 0);
        let one = self.ptrc(1);

        let idx = self.fb.binary(BinaryOp::Isub, hint, one);
        let cnt = self.fb.load(PTR_MEM, h, (fs.count)());
        let inb = self.fb.icmp(IntCC::Ult, idx, cnt);
        self.guard_or(inb, slow);
        let base = self.fb.load(PTR_MEM, h, (fs.entries)());
        let sz = self.ptrc(fs.entry_size as i64);
        let off = self.fb.binary(BinaryOp::Imul, idx, sz);
        let ent = self.fb.binary(BinaryOp::Iadd, base, off);
        let kv = &self.p.consts[k];
        // SAFETY: the layout contract: the tag byte first, the handle word at the payload offset.
        let (ktag, kword) = unsafe {
            let p = kv as *const L::Value as *const u8;
            (*p, *(p.add(PAYLOAD as usize) as *const usize) as u64)
        };
        let t = self.fb.load(MemKind::I32U8, ent, fs.key);
        let tok = self.is_tag(t, ktag);
        self.guard_or(tok, slow);
        let w = self.fb.load(HANDLE_AS_I64, ent, fs.key + PAYLOAD);
        let kw = if self.aot {
            self.fb.load(HANDLE_AS_I64, self.consts, k as i32 * VS + PAYLOAD)
        } else {
            self.i64c(kword as i64)
        };

        let wok = self.fb.icmp(IntCC::Eq, w, kw);
        self.guard_or(wok, slow);
        ent
    }

    /// `GetField a, b, k` through the site's cache.
    pub(super) fn get_field_inline(&mut self, pc: usize, insn: &Insn) -> Result<(), String> {
        let (ts, fs) = self.field_site(insn).ok_or("no field spec")?;
        let rc = self.spec.rc.ok_or("no rc spec")?;
        let (a, b) = (insn.a(), insn.b());
        self.boxed(a)?;
        let slow = self.fb.create_block();
        let join = self.fb.create_block();
        let h = self.table_handle(&ts, b, slow);
        self.borrow_ok(&ts, h, false, slow);
        let ent = self.field_entry(&fs, insn, h, slow);
        let vt = self.fb.load(MemKind::I32U8, ent, fs.val);

        let copy = self.fb.create_block();
        let nilb = self.fb.create_block();
        let some = self.fb.create_block();
        let is_nil = self.is_tag(vt, self.spec.nil_tag);
        self.fb.brif(is_nil, nilb, &[], some, &[]);
        // A nil entry copies like any trivial value once the table is known to miss for it.
        self.fb.switch_to_block(nilb);
        self.zeros_ok(h, ts.miss_ok, slow);
        self.fb.jump(copy, &[]);

        self.fb.switch_to_block(some);
        let other = self.fb.create_block();
        let triv = self.in_mask(self.spec.trivial, vt);
        self.fb.brif(triv, copy, &[], other, &[]);
        self.fb.switch_to_block(other);
        let is_rc = self.in_mask(rc.tags, vt);
        self.guard_or(is_rc, slow);
        self.rc_inc(ent, fs.val);
        self.fb.jump(copy, &[]);
        self.fb.switch_to_block(copy);
        let w0 = self.fb.load(MemKind::I64, ent, fs.val);
        let w1 = self.fb.load(MemKind::I64, ent, fs.val + 8);
        self.drop_reg(a);
        let s = self.slots();
        self.fb.store(MemKind::I64, s, w0, Self::roff(a));
        self.fb.store(MemKind::I64, s, w1, Self::roff(a) + 8);
        self.fb.jump(join, &[]);

        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        self.generic(pc, insn)?;
        if !self.fb.is_filled() {
            self.fb.jump(join, &[]);
        }
        self.fb.switch_to_block(join);
        Ok(())
    }

    /// `SetField a, b, k` through the site's cache (the old value released after the store).
    pub(super) fn set_field_inline(&mut self, pc: usize, insn: &Insn) -> Result<(), String> {
        let (ts, fs) = self.field_site(insn).ok_or("no field spec")?;
        let rc = self.spec.rc.ok_or("no rc spec")?;
        let (a, b) = (insn.a(), insn.b());
        let slow = self.fb.create_block();
        let join = self.fb.create_block();
        let h = self.table_handle(&ts, b, slow);
        self.borrow_ok(&ts, h, true, slow);
        self.zeros_ok(h, ts.write_ok, slow);
        let ent = self.field_entry(&fs, insn, h, slow);
        let o0 = self.fb.load(MemKind::I64, ent, fs.val);
        let o1 = self.fb.load(MemKind::I64, ent, fs.val + 8);
        match (self.var(a), self.kind(a)) {
            (Some(var), Kind::Num) => {
                let v = self.fb.use_var(var);
                self.fb.store(MemKind::F64, ent, v, fs.val + PAYLOAD);
                let t = self.i32c(self.spec.num_tag as i64);
                self.fb.store(MemKind::I32U8, ent, t, fs.val);
            }
            (Some(var), Kind::Bool) => {
                let v = self.fb.use_var(var);
                self.fb.store(MemKind::I32U8, ent, v, fs.val + Self::BOOL);
                let t = self.i32c(<L::Value as VmValue>::BOOL_TAG as i64);
                self.fb.store(MemKind::I32U8, ent, t, fs.val);
            }
            (None, _) => {
                let t = self.tag(a);
                let copy = self.fb.create_block();
                let other = self.fb.create_block();
                let triv = self.in_mask(self.spec.trivial, t);
                self.fb.brif(triv, copy, &[], other, &[]);
                self.fb.switch_to_block(other);
                let is_rc = self.in_mask(rc.tags, t);
                self.guard_or(is_rc, slow);
                let s = self.slots();
                self.rc_inc(s, Self::roff(a));
                self.fb.jump(copy, &[]);
                self.fb.switch_to_block(copy);
                let s = self.slots();
                let w0 = self.fb.load(MemKind::I64, s, Self::roff(a));
                let w1 = self.fb.load(MemKind::I64, s, Self::roff(a) + 8);
                self.fb.store(MemKind::I64, ent, w0, fs.val);
                self.fb.store(MemKind::I64, ent, w1, fs.val + 8);
            }
            _ => return Err(format!("register {a}: no inline field store")),
        }
        for z in fs.write_clear {
            let (mk, ty) = match z.width {
                Width::U8 => (MemKind::I32U8, Type::I32),
                Width::U32 => (MemKind::I32, Type::I32),
                Width::U64 => (MemKind::I64, Type::I64),
            };
            let zero = self.fb.iconst(ty, 0);
            self.fb.store(mk, h, zero, (z.offset)());
        }

        // Release the old value: nothing for a trivial tag, a decrement unless it was the last
        // (or a sticky) reference, else drop it in Rust.
        let m = self.i64c(0xff);
        let ot = self.fb.binary(BinaryOp::Band, o0, m);
        let ot = self.fb.convert(ConvOp::Wrap, Type::I32, ot);
        let not_triv = self.fb.create_block();
        let call = self.fb.create_block();
        let triv = self.in_mask(self.spec.trivial, ot);
        self.fb.brif(triv, join, &[], not_triv, &[]);
        self.fb.switch_to_block(not_triv);
        let rcb = self.fb.create_block();
        let is_rc = self.in_mask(rc.tags, ot);
        self.fb.brif(is_rc, rcb, &[], call, &[]);
        self.fb.switch_to_block(rcb);
        let (mk, ty) = if rc.wide { (MemKind::I64, Type::I64) } else { (MemKind::I32, Type::I32) };
        let optr = self.i64_to_ptr(o1);
        let n = self.fb.load(mk, optr, rc.offset);
        let one = self.fb.iconst(ty, 1);
        let mut last = self.fb.icmp(IntCC::Ule, n, one);
        if rc.sticky {
            let max = self.fb.iconst(ty, -1);
            let stuck = self.fb.icmp(IntCC::Eq, n, max);
            last = self.fb.binary(BinaryOp::Bor, last, stuck);
        }
        let dec = self.fb.create_block();
        self.fb.brif(last, call, &[], dec, &[]);
        self.fb.switch_to_block(dec);
        let n1 = self.fb.binary(BinaryOp::Isub, n, one);
        self.fb.store(mk, optr, n1, rc.offset);
        self.fb.jump(join, &[]);
        self.fb.switch_to_block(call);
        let f = self.helper(
            helpers::h_drop_words::<L> as helpers::HDropWords as usize,
            &[Type::I64, Type::I64],
            None,
        );
        self.fb.call_fn(f, &[o0, o1]);
        self.fb.jump(join, &[]);

        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        self.generic(pc, insn)?;
        if !self.fb.is_filled() {
            self.fb.jump(join, &[]);
        }
        self.fb.switch_to_block(join);
        Ok(())
    }

    // ---- reads typed as numbers (see `analyze::num_reader`) --------------------------------

    /// A `GetIndex` / `GetField` whose result web is `Num`: the read runs as usual into its
    /// slot, then a number is taken into the register's variable; anything else exits after
    /// the read (the value stays boxed in the slot) and counts toward widening the read.
    pub(super) fn typed_read(&mut self, pc: usize, insn: &Insn, next: usize) -> Result<(), String> {
        if self.num_field_inlines(insn) {
            return self.num_field_get(pc, insn, next);
        }
        let a = insn.a();
        let done = self.fb.create_block();
        self.typed = Some((a, done));
        let r = match insn.op() {
            Some(Op::GetIndex) if self.get_index_inlines(insn) => self.get_index_inline(pc, insn),
            Some(Op::GetIndex) if self.get_index_elem_inlines(insn) => self.get_index_elem(pc, insn),
            Some(Op::GetField) if self.get_field_inlines(insn) => self.get_field_inline(pc, insn),
            Some(Op::GetField) if self.ic_field_inlines(insn) => self.ic_field_get(pc, insn),
            Some(Op::GetField) if self.slot_field_inlines(insn) => self.slot_field_get(pc, insn),
            _ => self.generic(pc, insn),
        };
        self.typed = None;
        r?;
        if !self.fb.is_filled() {
            self.typed_tail(pc, a, next)?;
            self.fb.jump(done, &[]);
        }
        self.fb.switch_to_block(done);
        Ok(())
    }

    /// The number word `w` read for `R(a)`: into its variable when the read is typed (then to
    /// the typed read's end), else stored boxed; continues at `join`.
    fn num_word_to(&mut self, a: usize, w: V, join: Block) -> Result<(), String> {
        if let Some((r, done)) = self.typed {
            if r == a {
                let x = self.fb.convert(ConvOp::Bitcast, Type::F64, w);
                self.def_unboxed(a, Kind::Num, x)?;
                self.fb.jump(done, &[]);
                return Ok(());
            }
        }
        self.drop_reg(a);
        let s = self.slots();
        self.fb.store(MemKind::I64, s, w, Self::roff(a) + PAYLOAD);
        self.store_tag(a, self.spec.num_tag);
        self.fb.jump(join, &[]);
        Ok(())
    }

    /// After a typed read wrote `R(a)` boxed: take a number into the variable, else exit after
    /// the read.
    fn typed_tail(&mut self, pc: usize, a: usize, next: usize) -> Result<(), String> {
        let t = self.tag(a);
        let isn = self.is_tag(t, self.spec.num_tag);
        let ok = self.fb.create_block();
        let bad = self.fb.create_block();
        self.fb.brif(isn, ok, &[], bad, &[]);
        self.fb.switch_to_block(bad);
        self.fb.mark_cold();
        let mut sig = self.an.sig_after(self.cur, next);
        sig.retain(|&(r, _)| r as usize != a);
        let tail = self.exit_tail(sig);
        let w = self.i64c(crate::exec::tier::exit(next, crate::exec::tier::EXIT_RESUME) as i64);
        self.fb.jump(tail, &[w]);
        let insn = self.p.insn(pc).ok_or("typed read: no instruction")?;
        let reader = analyze::num_reader(self.p, pc, &insn, self.p.max_stack as usize).unwrap_or(pc);
        self.read_guards.push((next as u32, pc as u32, reader as u32));
        self.fb.switch_to_block(ok);
        let x = self.payload_f64(a);
        let var = self.var_of(a, Kind::Num).ok_or("typed read: no Num variable")?;
        self.fb.def_var(var, x);
        Ok(())
    }

    pub(super) fn num_field_inlines(&self, insn: &Insn) -> bool {
        insn.op() == Some(Op::GetField)
            && self.kind(insn.b()) == Kind::Boxed
            && L::JIT_FIELD
                .and_then(|f| f.num)
                .is_some_and(|n| (n.key)(self.p as *const crate::bytecode::Proto<L> as *const u8, insn.k()))
    }

    /// `GetField` of a key the language computes as a number (`FieldNum`).
    pub(super) fn num_field_get(&mut self, pc: usize, insn: &Insn, next: usize) -> Result<(), String> {
        let num = L::JIT_FIELD.and_then(|f| f.num).ok_or("no field number")?;
        let a = insn.a();
        let typed = self.def_kind(a) == Kind::Num;
        if !typed {
            self.boxed(a)?;
        }
        let slow = self.fb.create_block();
        let join = self.fb.create_block();
        let obj = self.slot_addr(insn.b());
        let x = (num.get)(&mut self.fb, obj, slow);
        if typed {
            let var = self.var_of(a, Kind::Num).ok_or("field number: no Num variable")?;
            self.fb.def_var(var, x);
        } else {
            self.drop_reg(a);
            self.raw_num(a, x);
        }
        self.fb.jump(join, &[]);
        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        if typed {
            self.typed = Some((a, join));
            let r = self.generic(pc, insn);
            self.typed = None;
            r?;
            if !self.fb.is_filled() {
                self.typed_tail(pc, a, next)?;
            }
        } else {
            self.generic(pc, insn)?;
        }
        if !self.fb.is_filled() {
            self.fb.jump(join, &[]);
        }
        self.fb.switch_to_block(join);
        Ok(())
    }

    // ---- element access the language emits (`Lang::JIT_ELEM`) ----------------------------

    pub(super) fn get_index_elem_inlines(&self, insn: &Insn) -> bool {
        L::JIT_ELEM.is_some_and(|e| e.words.layout.word_size == 8)
            && array_spec::<L>().is_none()
            && self.kind(insn.b()) == Kind::Boxed
            && matches!(self.kind(insn.c()), Kind::Num | Kind::Boxed)
    }

    pub(super) fn set_index_elem_inlines(&self, insn: &Insn) -> bool {
        L::JIT_ELEM.is_some_and(|e| e.set_num.is_some())
            && array_spec::<L>().is_none()
            && self.kind(insn.b()) == Kind::Boxed
            && matches!(self.kind(insn.c()), Kind::Num | Kind::Boxed)
            && matches!(self.kind(insn.a()), Kind::Num | Kind::Boxed)
    }

    /// The `F64` number in register `r` (unboxed, or boxed with the number tag; else to `slow`).
    pub(super) fn num_or(&mut self, r: usize, slow: Block) -> V {
        match self.var(r) {
            Some(var) => self.fb.use_var(var),
            None => {
                let t = self.tag(r);
                let ok = self.is_tag(t, self.spec.num_tag);
                self.guard_or(ok, slow);
                self.payload_f64(r)
            }
        }
    }

    /// `GetIndex a, b, c` through the language's element emitter: a number element converted
    /// here, anything else through the encoding's `unpack`.
    pub(super) fn get_index_elem(&mut self, pc: usize, insn: &Insn) -> Result<(), String> {
        let es = L::JIT_ELEM.ok_or("no elem spec")?;
        let (a, b, c) = (insn.a(), insn.b(), insn.c());
        self.boxed(a)?;
        let slow = self.fb.create_block();
        let join = self.fb.create_block();
        let idx = self.num_or(c, slow);
        let obj = self.slot_addr(b);
        let get = es.get_fn(self.aot);
        let w = get(&mut self.fb, obj, idx, slow);
        self.finish_word(pc, insn, a, w, es.words, slow, join)
    }

    /// The end of a read whose fast path produced the borrowed word `w` (encoding `words`) for
    /// `R(a)`: a number stored here, a hole to `slow`, anything else cloned through `unpack`;
    /// `slow` runs the op's helper. Both continue at `join`.
    #[allow(clippy::too_many_arguments)]
    fn finish_word(
        &mut self,
        pc: usize,
        insn: &Insn,
        a: usize,
        w: V,
        words: PackFns,
        slow: Block,
        join: Block,
    ) -> Result<(), String> {
        self.word_to(a, w, words, slow, join)?;
        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        self.generic(pc, insn)?;
        if !self.fb.is_filled() {
            self.fb.jump(join, &[]);
        }
        self.fb.switch_to_block(join);
        Ok(())
    }

    /// Word `w` (encoding `words`, borrowed) into `R(a)`, then to `join`; a hole to `slow`.
    pub(super) fn word_to(&mut self, a: usize, w: V, words: PackFns, slow: Block, join: Block) -> Result<(), String> {
        let lay = words.layout;
        let numb = self.fb.create_block();
        let other = self.fb.create_block();
        let isn = self.word_is_num(lay, w);
        self.fb.brif(isn, numb, &[], other, &[]);
        self.fb.switch_to_block(numb);
        self.num_word_to(a, w, join)?;

        self.fb.switch_to_block(other);
        if self.typed.is_some_and(|(t, _)| t == a) {
            self.fb.mark_cold();
        }
        let hole = self.i64c(lay.hole as i64);
        let not_hole = self.fb.icmp(IntCC::Ne, w, hole);
        self.guard_or(not_hole, slow);
        self.store_word(words, a, w, join);
        Ok(())
    }

    // ---- field reads the language emits from the site's cache (`Lang::JIT_FIELD`) ----------

    pub(super) fn ic_field_inlines(&self, insn: &Insn) -> bool {
        !self.aot && L::JIT_FIELD.is_some_and(|f| f.words.layout.word_size == 8) && self.kind(insn.b()) == Kind::Boxed
    }

    /// `GetField a, b, k` through the language's emitter for the site's cache state; the
    /// helper when the cache holds nothing to inline.
    pub(super) fn ic_field_get(&mut self, pc: usize, insn: &Insn) -> Result<(), String> {
        let fs = L::JIT_FIELD.ok_or("no field spec")?;
        let (a, b) = (insn.a(), insn.b());
        let cells = self.p.ic(insn.ic()) as *const std::cell::Cell<L::Ic>;
        self.boxed(a)?;
        let slow = self.fb.create_block();
        let obj = self.slot_addr(b);
        let Some(w) = (fs.get)(&mut self.fb, cells, obj, slow) else {
            self.fb.jump(slow, &[]);
            self.fb.switch_to_block(slow);
            return self.generic(pc, insn);
        };
        let join = self.fb.create_block();
        self.finish_word(pc, insn, a, w, fs.words, slow, join)
    }

    pub(super) fn ic_field_set_inlines(&self, insn: &Insn) -> bool {
        !self.aot && L::JIT_FIELD.is_some_and(|f| f.set.is_some() && f.words.layout.word_size == 8)
            && self.kind(insn.b()) == Kind::Boxed
            && matches!(self.kind(insn.a()), Kind::Num | Kind::Bool | Kind::Boxed)
    }

    /// `SetField a, b, k` through the language's store emitters (a number overwriting a field,
    /// then a creation the cache recorded); the helper otherwise.
    pub(super) fn ic_field_set(&mut self, pc: usize, insn: &Insn) -> Result<(), String> {
        let fs = L::JIT_FIELD.ok_or("no field spec")?;
        let set = fs.set.ok_or("no field store")?;
        let (a, b) = (insn.a(), insn.b());
        let cells = self.p.ic(insn.ic()) as *const std::cell::Cell<L::Ic>;
        let join = self.fb.create_block();
        let obj = self.slot_addr(b);
        let kind = self.kind(a);
        if matches!(kind, Kind::Num | Kind::Boxed) {
            let miss = self.fb.create_block();
            let n = self.num_or(a, miss);
            match (set.plain_ref)(&mut self.fb, cells, obj, miss) {
                Some(at) => {
                    let w = self.num_word_of(fs.words.layout, n);
                    (set.plain_put)(&mut self.fb, at, w);
                    self.fb.jump(join, &[]);
                }
                None => self.fb.jump(miss, &[]),
            }
            self.fb.switch_to_block(miss);
        }
        if let Some(spec) = L::JIT_SLOT_FIELD.filter(|s| s.set.is_some()) {
            let miss = self.fb.create_block();
            let name = &self.p.consts[insn.k()] as *const L::Value as *const u8;
            match spec.set.and_then(|f| f(&mut self.fb, cells, name, obj, miss)) {
                Some(at) => self.slot_store(spec, at, a, miss, join)?,
                None => self.fb.jump(miss, &[]),
            }
            self.fb.switch_to_block(miss);
        }
        let miss = self.fb.create_block();
        let w = self.word_borrowed(fs.words, a, miss);
        if (set.create)(&mut self.fb, cells, obj, w, miss) {
            self.retain_borrowed(fs.words, a);
            self.fb.jump(join, &[]);
        } else {
            self.fb.jump(miss, &[]);
        }
        self.fb.switch_to_block(miss);
        self.fb.mark_cold();
        self.generic(pc, insn)?;
        if !self.fb.is_filled() {
            self.fb.jump(join, &[]);
        }
        self.fb.switch_to_block(join);
        Ok(())
    }

    /// Take the reference the stored word [`Tr::word_borrowed`] made of `R(r)` holds.
    fn retain_borrowed(&mut self, words: PackFns, r: usize) {
        if self.kind(r) != Kind::Boxed {
            return;
        }
        let handles = self.inline_handles_of(words.layout);
        let t = self.tag(r);
        let is_h = self.in_mask(handles, t);
        let inc = self.fb.create_block();
        let cont = self.fb.create_block();
        self.fb.brif(is_h, inc, &[], cont, &[]);
        self.fb.switch_to_block(inc);
        let s = self.slots();
        self.rc_inc(s, Self::roff(r));
        self.fb.jump(cont, &[]);
        self.fb.switch_to_block(cont);
    }
    /// Release the value the overwritten word `old` held and continue at `join`: nothing for a
    /// number, the hole, a boolean or a payload-free tag, an inline decrement of a shared
    /// counted handle, else the encoding's `release`.
    fn release_word(&mut self, old: V, words: PackFns, join: Block) {
        let lay = words.layout;
        let not_num = self.fb.create_block();
        let isn = self.word_is_num(lay, old);
        self.fb.brif(isn, join, &[], not_num, &[]);
        self.fb.switch_to_block(not_num);
        let pm = self.i64c(lay.payload_mask as i64);
        let ptr = self.fb.binary(BinaryOp::Band, old, pm);
        let hi = self.fb.binary(BinaryOp::Bxor, old, ptr);
        let rel = self.fb.create_block();
        let handles = self.inline_handles_of(lay);
        let bt = <L::Value as VmValue>::BOOL_TAG;
        let mut seen: Vec<u64> = Vec::new();
        let mut handle_dec: Option<Block> = None;
        for pass in 0..2 {
            for t in 0..lay.by_tag.len().min(64) {
                let tagw = lay.by_tag[t];
                let is_handle = handles >> t & 1 != 0;
                let free = t as u8 == bt
                    || tagw == lay.hole
                    || (t as u8 != self.spec.num_tag && self.spec.trivial >> t & 1 != 0 && tagw != 0);
                if (pass == 0) != is_handle || !(is_handle || free) || seen.contains(&tagw) {
                    continue;
                }
                seen.push(tagw);
                let next = self.fb.create_block();
                let tw = self.i64c(tagw as i64);
                let is = self.fb.icmp(IntCC::Eq, hi, tw);
                if !is_handle {
                    self.fb.brif(is, join, &[], next, &[]);
                    self.fb.switch_to_block(next);
                    continue;
                }
                let hd = match handle_dec {
                    Some(b) => b,
                    None => {
                        let b = self.fb.create_block();
                        handle_dec = Some(b);
                        b
                    }
                };
                self.fb.brif(is, hd, &[], next, &[]);
                self.fb.switch_to_block(next);
            }
        }
        self.fb.jump(rel, &[]);
        if let Some(hd) = handle_dec {
            // Every counted handle tag shares the decrement.
            self.fb.switch_to_block(hd);
            let rc = self.spec.rc.expect("rc spec");
            let (mk, ty) = if rc.wide { (MemKind::I64, Type::I64) } else { (MemKind::I32, Type::I32) };
            let ptr = self.i64_to_ptr(ptr);
            let n = self.fb.load_with(mk, ptr, rc.offset, lumen_codegen::MemFlags::new(super::RC_CLASS));
            let one = self.fb.iconst(ty, 1);
            let mut last = self.fb.icmp(IntCC::Ule, n, one);
            if rc.sticky {
                let max = self.fb.iconst(ty, -1);
                let stuck = self.fb.icmp(IntCC::Eq, n, max);
                last = self.fb.binary(BinaryOp::Bor, last, stuck);
            }
            let dec = self.fb.create_block();
            self.fb.brif(last, rel, &[], dec, &[]);
            self.fb.switch_to_block(dec);
            let n1 = self.fb.binary(BinaryOp::Isub, n, one);
            self.fb.store_with(mk, ptr, n1, rc.offset, lumen_codegen::MemFlags::new(super::RC_CLASS));
            self.fb.jump(join, &[]);
        }
        self.fb.switch_to_block(rel);
        let f = self.helper(words.release as usize, &[Type::I64], None);
        self.fb.call_fn(f, &[old]);
        self.fb.jump(join, &[]);
    }

    /// The word (encoding `words`) of `R(r)` without taking a reference: a number, nil, a
    /// boolean or an inline counted handle; anything else to `miss`.
    fn word_borrowed(&mut self, words: PackFns, r: usize, miss: Block) -> V {
        let lay = words.layout;
        let bt = <L::Value as VmValue>::BOOL_TAG;
        match (self.var(r), self.kind(r)) {
            (Some(var), Kind::Num) => {
                let v = self.fb.use_var(var);
                return self.num_word_of(lay, v);
            }
            (Some(var), Kind::Bool) => {
                let Some(&bw) = lay.by_tag.get(bt as usize) else {
                    self.fb.jump(miss, &[]);
                    let dead = self.fb.create_block();
                    self.fb.switch_to_block(dead);
                    return self.i64c(0);
                };
                let v = self.fb.use_var(var);
                let v = self.fb.convert(ConvOp::Uext, Type::I64, v);
                let tagw = self.i64c(bw as i64);
                return self.fb.binary(BinaryOp::Bor, tagw, v);
            }
            _ => {}
        }
        let join = self.fb.create_block();
        let res = self.fb.append_block_param(join, Type::I64);
        let t = self.tag(r);
        let next = self.fb.create_block();
        let nb = self.fb.create_block();
        let is_n = self.is_tag(t, self.spec.num_tag);
        self.fb.brif(is_n, nb, &[], next, &[]);
        self.fb.switch_to_block(nb);
        let x = self.payload_f64(r);
        let w = self.num_word_of(lay, x);
        self.fb.jump(join, &[w]);
        self.fb.switch_to_block(next);
        let nil = self.spec.nil_tag;
        if let Some(&nw) = lay.by_tag.get(nil as usize) {
            let next = self.fb.create_block();
            let is_nil = self.is_tag(t, nil);
            let w = self.i64c(nw as i64);
            self.fb.brif(is_nil, join, &[w], next, &[]);
            self.fb.switch_to_block(next);
        }
        if let Some(&bw) = lay.by_tag.get(bt as usize) {
            let next = self.fb.create_block();
            let bb = self.fb.create_block();
            let is_b = self.is_tag(t, bt);
            self.fb.brif(is_b, bb, &[], next, &[]);
            self.fb.switch_to_block(bb);
            let s = self.slots();
            let byte = self.fb.load(MemKind::I64U8, s, Self::roff(r) + Self::BOOL);
            let tagw = self.i64c(bw as i64);
            let w = self.fb.binary(BinaryOp::Bor, tagw, byte);
            self.fb.jump(join, &[w]);
            self.fb.switch_to_block(next);
        }
        let handles = self.inline_handles_of(lay);
        let is_h = self.in_mask(handles, t);
        let hb = self.fb.create_block();
        self.fb.brif(is_h, hb, &[], miss, &[]);
        self.fb.switch_to_block(hb);
        let w = self.handle_word(lay, r, t);

        self.fb.jump(join, &[w]);
        self.fb.switch_to_block(join);
        res
    }

    /// The word of the counted handle in boxed register `r` with tag `t` (no reference taken):
    /// its `by_tag` word with the handle's pointer as payload.
    fn handle_word(&mut self, lay: PackLayoutInfo, r: usize, t: V) -> V {
        let tp = self.i32_to_ptr(t);
        let three = self.ptrc(3);
        let o = self.fb.binary(BinaryOp::Ishl, tp, three);
        let tbl = self.static_addr(lay.by_tag.as_ptr() as usize);
        let at = self.fb.binary(BinaryOp::Iadd, tbl, o);
        let tagw = self.fb.load(MemKind::I64, at, 0);
        let s = self.slots();
        let p = self.fb.load(HANDLE_AS_I64, s, Self::roff(r) + PAYLOAD);
        self.fb.binary(BinaryOp::Bor, tagw, p)
    }

    pub(super) fn num_word_of(&mut self, lay: PackLayoutInfo, v: V) -> V {
        let bits = self.fb.convert(ConvOp::Bitcast, Type::I64, v);
        let ord = self.fb.fcmp(FloatCC::Eq, v, v);
        let canon = self.i64c(lay.canon_nan as i64);
        self.fb.select(ord, bits, canon)
    }

    /// `SetIndex a, b, c` of a number through the language's element emitter.
    pub(super) fn set_index_elem(&mut self, pc: usize, insn: &Insn) -> Result<(), String> {
        let es = L::JIT_ELEM.ok_or("no elem spec")?;
        let set = es.set_num_fn(self.aot).ok_or("no elem store")?;
        let (a, b, c) = (insn.a(), insn.b(), insn.c());
        let slow = self.fb.create_block();
        let join = self.fb.create_block();
        let idx = self.num_or(c, slow);
        let n = self.num_or(a, slow);
        let obj = self.slot_addr(b);
        set(&mut self.fb, obj, idx, n, slow);
        self.fb.jump(join, &[]);

        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        self.generic(pc, insn)?;
        if !self.fb.is_filled() {
            self.fb.jump(join, &[]);
        }
        self.fb.switch_to_block(join);
        Ok(())
    }
}

impl<L: Lang> Tr<'_, '_, L> {
    // ---- memory the language finds from the site cache (`SlotSpec`) -----------------------

    fn slot_layout_ok(&self, layout: SlotLayout) -> bool {
        match layout {
            SlotLayout::Value => self.spec.rc.is_some(),
            SlotLayout::Word(words) => words.layout.word_size == 8,
        }
    }

    pub(super) fn slot_field_inlines(&self, insn: &Insn) -> bool {
        !self.aot && L::JIT_SLOT_FIELD.is_some_and(|s| s.get.is_some() && self.slot_layout_ok(s.layout)) && self.kind(insn.b()) == Kind::Boxed
    }

    pub(super) fn slot_field_set_inlines(&self, insn: &Insn) -> bool {
        if self.aot {
            return false;
        }
        let Some(s) = L::JIT_SLOT_FIELD.filter(|s| s.set.is_some() && self.slot_layout_ok(s.layout)) else {
            return false;
        };
        let int = matches!(s.layout, SlotLayout::Value) && self.kind(insn.a()) == Kind::Int;
        self.kind(insn.b()) == Kind::Boxed && (int || matches!(self.kind(insn.a()), Kind::Num | Kind::Bool | Kind::Boxed))
    }

    pub(super) fn slot_global_inlines(&self) -> bool {
        !self.aot && L::JIT_SLOT_GLOBAL.is_some_and(|s| s.get.is_some() && self.slot_layout_ok(s.layout))
    }

    /// `GetField a, b, k` through the language's emitter: the value it finds copied into `R(a)`.
    pub(super) fn slot_field_get(&mut self, pc: usize, insn: &Insn) -> Result<(), String> {
        let spec = L::JIT_SLOT_FIELD.ok_or("no slot field spec")?;
        let obj = self.slot_addr(insn.b());
        self.slot_get(pc, insn, spec, obj)
    }

    /// `GetGlobal a, k` through the language's emitter over the closure's upvalues.
    pub(super) fn slot_global_get(&mut self, pc: usize, insn: &Insn) -> Result<(), String> {
        let spec = L::JIT_SLOT_GLOBAL.ok_or("no slot global spec")?;
        let obj = self.upvals;
        self.slot_get(pc, insn, spec, obj)
    }

    fn slot_get(&mut self, pc: usize, insn: &Insn, spec: SlotSpec<L::Ic>, obj: V) -> Result<(), String> {
        let get = spec.get.ok_or("no slot read")?;
        let a = insn.a();
        let cells = self.p.ic(insn.ic()) as *const std::cell::Cell<L::Ic>;
        let name = &self.p.consts[insn.k()] as *const L::Value as *const u8;
        self.boxed(a)?;
        let slow = self.fb.create_block();
        let Some(at) = get(&mut self.fb, cells, name, obj, slow) else {
            self.fb.jump(slow, &[]);
            self.fb.switch_to_block(slow);
            return self.generic(pc, insn);
        };
        let join = self.fb.create_block();
        self.slot_load(spec, at, a, slow, join)?;
        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        self.generic(pc, insn)?;
        if !self.fb.is_filled() {
            self.fb.jump(join, &[]);
        }
        self.fb.switch_to_block(join);
        Ok(())
    }

    /// The value at `at` (in `layout`) copied into boxed `R(a)`, then to `join`; to `slow`
    /// before anything is written when native code does not copy it inline.
    fn slot_load(&mut self, spec: SlotSpec<L::Ic>, at: V, a: usize, slow: Block, join: Block) -> Result<(), String> {
        match spec.layout {
            SlotLayout::Word(words) => {
                let w = self.fb.load_with(MemKind::I64, at, 0, MemFlags::new(spec.class));
                return self.word_to(a, w, words, slow, join);
            }
            SlotLayout::Value => {
                self.spec.rc.ok_or("no rc spec")?;
                self.value_to(a, at, MemFlags::DEFAULT, slow, join);
            }
        }
        Ok(())
    }

    /// `SetField a, b, k` through the language's emitter: `R(a)` stored over the value it finds.
    pub(super) fn slot_field_set(&mut self, pc: usize, insn: &Insn) -> Result<(), String> {
        let spec = L::JIT_SLOT_FIELD.ok_or("no slot field spec")?;
        let set = spec.set.ok_or("no slot field store")?;
        let (a, b) = (insn.a(), insn.b());
        let cells = self.p.ic(insn.ic()) as *const std::cell::Cell<L::Ic>;
        let name = &self.p.consts[insn.k()] as *const L::Value as *const u8;
        let slow = self.fb.create_block();
        let obj = self.slot_addr(b);
        let Some(at) = set(&mut self.fb, cells, name, obj, slow) else {
            self.fb.jump(slow, &[]);
            self.fb.switch_to_block(slow);
            return self.generic(pc, insn);
        };
        let join = self.fb.create_block();
        self.slot_store(spec, at, a, slow, join)?;
        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        self.generic(pc, insn)?;
        if !self.fb.is_filled() {
            self.fb.jump(join, &[]);
        }
        self.fb.switch_to_block(join);
        Ok(())
    }

    /// `R(a)` stored over the value at `at` (in `layout`), then to `join`; to `slow` before
    /// anything is written when native code cannot store it inline. A word's old value is
    /// released after the store (its last reference through the encoding's `release`); a VM
    /// value's must keep a reference (the helper runs otherwise), so nothing runs code.
    pub(super) fn slot_store(&mut self, spec: SlotSpec<L::Ic>, at: V, a: usize, slow: Block, join: Block) -> Result<(), String> {
        match spec.layout {
            SlotLayout::Word(words) => {
                let w = self.word_borrowed(words, a, slow);
                let class = MemFlags::new(spec.class);
                let old = self.fb.load_with(MemKind::I64, at, 0, class);
                self.fb.store_with(MemKind::I64, at, w, 0, class);
                self.retain_borrowed(words, a);
                self.release_word(old, words, join);
            }
            SlotLayout::Value => {
                self.value_store(a, at, MemFlags::DEFAULT, slow)?;
                self.fb.jump(join, &[]);
            }
        }
        Ok(())
    }
    /// A clone of `R(a)` stored over the VM value at `at` (accessed with flags `fl`), whose
    /// release is a decrement; to `slow`, nothing written, when it would drop the old value or
    /// either value is neither trivial nor a counted handle.
    pub(super) fn value_store(&mut self, a: usize, at: V, fl: MemFlags, slow: Block) -> Result<(), String> {
        let rc = self.spec.rc.ok_or("no rc spec")?;
        let done = self.fb.create_block();
        let o0 = self.fb.load_with(MemKind::I64, at, 0, fl);
        let o1 = self.fb.load_with(MemKind::I64, at, 8, fl);
        let m = self.i64c(0xff);
        let ot = self.fb.binary(BinaryOp::Band, o0, m);
        let ot = self.fb.convert(ConvOp::Wrap, Type::I32, ot);
        let (mk, ty) = if rc.wide { (MemKind::I64, Type::I64) } else { (MemKind::I32, Type::I32) };
        // The old value: trivial, or a handle with a reference left after this one.
        let old_rc = self.fb.create_block();
        let checked = self.fb.create_block();
        let was_rc = self.fb.append_block_param(checked, Type::I32);
        let triv = self.in_mask(self.spec.trivial, ot);
        let zero = self.fb.iconst(Type::I32, 0);
        let one32 = self.fb.iconst(Type::I32, 1);
        self.fb.brif(triv, checked, &[zero], old_rc, &[]);
        self.fb.switch_to_block(old_rc);
        let is_rc = self.in_mask(rc.tags, ot);
        self.guard_or(is_rc, slow);
        let optr = if PTR == Type::I64 { o1 } else { self.fb.convert(ConvOp::Wrap, PTR, o1) };
        let n = self.fb.load_with(mk, optr, rc.offset, MemFlags::new(RC_CLASS));
        let one = self.fb.iconst(ty, 1);
        let more = self.fb.icmp(IntCC::Ugt, n, one);
        self.guard_or(more, slow);
        if rc.sticky {
            let max = self.fb.iconst(ty, -1);
            let stuck = self.fb.icmp(IntCC::Ne, n, max);
            self.guard_or(stuck, slow);
        }
        self.fb.jump(checked, &[one32]);
        self.fb.switch_to_block(checked);

        match (self.var(a), self.kind(a)) {
            (Some(var), Kind::Num) => {
                let v = self.fb.use_var(var);
                self.fb.store_with(MemKind::F64, at, v, PAYLOAD, fl);
                let t = self.i32c(self.spec.num_tag as i64);
                self.fb.store_with(MemKind::I32U8, at, t, 0, fl);
            }
            (Some(var), Kind::Int) => {
                let v = self.fb.use_var(var);
                self.fb.store_with(MemKind::I64, at, v, PAYLOAD, fl);
                let t = self.i32c(self.int_tag() as i64);
                self.fb.store_with(MemKind::I32U8, at, t, 0, fl);
            }
            (Some(var), Kind::Bool) => {
                let v = self.fb.use_var(var);
                self.fb.store_with(MemKind::I32U8, at, v, Self::BOOL, fl);
                let t = self.i32c(<L::Value as VmValue>::BOOL_TAG as i64);
                self.fb.store_with(MemKind::I32U8, at, t, 0, fl);
            }
            (None, _) => {
                let t = self.tag(a);
                let copy = self.fb.create_block();
                let other = self.fb.create_block();
                let triv = self.in_mask(self.spec.trivial, t);
                self.fb.brif(triv, copy, &[], other, &[]);
                self.fb.switch_to_block(other);
                let is_rc = self.in_mask(rc.tags, t);
                let inc = self.fb.create_block();
                // Not counted inline: nothing is written yet, so the helper can still run.
                self.fb.brif(is_rc, inc, &[], slow, &[]);
                self.fb.switch_to_block(inc);
                let s = self.slots();
                self.rc_inc(s, Self::roff(a));
                self.fb.jump(copy, &[]);
                self.fb.switch_to_block(copy);
                let s = self.slots();
                let w0 = self.fb.load(MemKind::I64, s, Self::roff(a));
                let w1 = self.fb.load(MemKind::I64, s, Self::roff(a) + 8);
                self.fb.store_with(MemKind::I64, at, w0, 0, fl);
                self.fb.store_with(MemKind::I64, at, w1, 8, fl);
            }
            _ => return Err(format!("register {a}: no inline field store")),
        }
        let dec = self.fb.create_block();
        self.fb.brif(was_rc, dec, &[], done, &[]);
        self.fb.switch_to_block(dec);
        let n = self.fb.load_with(mk, optr, rc.offset, MemFlags::new(RC_CLASS));
        let one = self.fb.iconst(ty, 1);
        let n1 = self.fb.binary(BinaryOp::Isub, n, one);
        self.fb.store_with(mk, optr, n1, rc.offset, MemFlags::new(RC_CLASS));
        self.fb.jump(done, &[]);
        self.fb.switch_to_block(done);
        Ok(())
    }

}

const _: () = assert!(VS == 16);
