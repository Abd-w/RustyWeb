//! Guarded conversions, arithmetic and comparisons on boxed scalars. Tag mismatches use the
//! original leaf, including its normal helper fallback.

use super::*;
use crate::bytecode::jit::{ExtLeaf, F32Op, IntOperand, IntWidth, MemWidth, ScalarOp};

impl<L: Lang> Tr<'_, '_, L> {
    pub(super) fn scalar_leaf(
        &mut self,
        pc: usize,
        i: &Insn,
        writes: Option<(u8, u8)>,
        leaf: ExtLeaf,
        op: ScalarOp,
    ) -> Result<(), String> {
        let (Some(int), Some(float)) = (L::JIT_I32, L::JIT_F32) else {
            return self.ext_leaf_branch(pc, i, writes, leaf, None);
        };
        let (dst, x, y) = (i.a(), i.b(), i.c());
        let binary = match op {
            ScalarOp::I32ToF32 { .. } | ScalarOp::F32ToI32 { .. } | ScalarOp::IntConvert { .. } => false,
            ScalarOp::F32 { op } => op.binary(),
            ScalarOp::F32Compare { .. } | ScalarOp::HandleCompare { .. } | ScalarOp::IntCompare { .. } | ScalarOp::Int { .. } => true,
        };
        if writes != Some((dst as u8, 1)) || dst >= self.n()
            || x >= self.n() || self.var(x).is_some()
            || (binary && (y >= self.n() || self.var(y).is_some()))
        {
            return self.ext_leaf_branch(pc, i, writes, leaf, None);
        }
        self.boxed(dst)?;
        let before = self.facts.clone();
        let miss = self.fb.create_block();
        let (tag, kind, z) = match op {
            ScalarOp::I32ToF32 { unsigned } => {
                let v = self.source(x, int, MemKind::I32, miss);
                let convert = if unsigned { ConvOp::FromUint } else { ConvOp::FromSint };
                (float, MemKind::F32, self.fb.convert(convert, Type::F32, v))
            }
            ScalarOp::F32ToI32 { unsigned } => {
                let v = self.source(x, float, MemKind::F32, miss);
                let convert = if unsigned { ConvOp::ToUintSat } else { ConvOp::ToSintSat };
                (int, MemKind::I32, self.fb.convert(convert, Type::I32, v))
            }
            ScalarOp::F32Compare { op, negate } => {
                let a = self.source(x, float, MemKind::F32, miss);
                let b = self.source(y, float, MemKind::F32, miss);
                let mut z = self.fb.fcmp(fcc(op), a, b);
                if negate {
                    let one = self.i32c(1);
                    z = self.fb.binary(BinaryOp::Bxor, z, one);
                }
                (int, MemKind::I32, z)
            }
            ScalarOp::F32 { op } => {
                let a = self.source(x, float, MemKind::F32, miss);
                let b = if op.binary() { self.source(y, float, MemKind::F32, miss) } else { a };
                let z = match op {
                    F32Op::Call(f) => {
                        let bits = self.fb.convert(ConvOp::Bitcast, Type::I32, a);
                        let f = self.helper(f as usize, &[Type::I32], Some(Type::I32));
                        let z = self.fb.call_fn(f, &[bits])[0];
                        self.fb.convert(ConvOp::Bitcast, Type::F32, z)
                    }
                    F32Op::Call2(none) => match none {},
                    _ => self.math_inline(&op, a, b).expect("an operation of its own"),
                };
                if matches!(op, F32Op::Min | F32Op::Max) {
                    // Which NaN comes out is up to the machine.
                    let number = self.fb.fcmp(FloatCC::Eq, z, z);
                    self.guard_or(number, miss);
                }
                (float, MemKind::F32, z)
            }
            ScalarOp::HandleCompare { op, tags, nil } => {
                let a = self.handle(x, tags, nil, miss);
                let b = self.handle(y, tags, nil, miss);
                (int, MemKind::I32, self.fb.icmp(int_cc(op), a, b))
            }
            ScalarOp::IntCompare { op, x: kx, y: ky } => {
                let ty = match (Self::int_type(kx.width), Self::int_type(ky.width)) {
                    _ if kx.width == IntWidth::Pointer || ky.width == IntWidth::Pointer => PTR,
                    (Type::I32, Type::I32) => Type::I32,
                    _ => Type::I64,
                };
                let a = self.int_source(x, kx, ty, miss);
                let b = self.int_source(y, ky, ty, miss);
                (int, MemKind::I32, self.fb.icmp(int_cc(op), a, b))
            }
            ScalarOp::Int { op, x: kx, y: ky, to } => {
                let bop = match op {
                    I32Op::Add => BinaryOp::Iadd,
                    I32Op::Sub => BinaryOp::Isub,
                    I32Op::Mul => BinaryOp::Imul,
                    I32Op::And => BinaryOp::Band,
                    I32Op::Or => BinaryOp::Bor,
                    I32Op::Xor => BinaryOp::Bxor,
                    _ => return self.ext_leaf_branch(pc, i, writes, leaf, None),
                };
                // The low half of the result takes only the low halves of the operands.
                let ty = Self::int_type(to.width);
                let a = self.int_source(x, kx, ty, miss);
                let b = self.int_source(y, ky, ty, miss);
                let z = self.fb.binary(bop, a, b);
                let (kind, z) = self.int_result(z, to.width);
                (to.tag, kind, z)
            }
            ScalarOp::IntConvert { from, to } => {
                let a = self.int_source(x, from, Self::int_type(to.width), miss);
                let (kind, z) = self.int_result(a, to.width);
                (to.tag, kind, z)
            }
        };
        self.memory_result(dst as u8, tag, kind, z);
        self.memory_join(miss, pc + i.len as usize, before, |t| t.ext_slow(pc, i, writes, leaf))?;
        self.keep_tags = true;
        Ok(())
    }

    /// The handle in register `r`, or zero for `nil`.
    fn handle(&mut self, r: usize, tags: u64, nil: u8, miss: Block) -> V {
        let known = self.facts.tags[r];
        if known == Some(nil) {
            return self.ptrc(0);
        }
        let t = self.tag(r);
        let matches = self.in_mask(tags | 1 << nil, t);
        self.guard_or(matches, miss);
        let v = match self.held(r, PTR_MEM) {
            Some(v) => v,
            None => {
                let slots = self.slots();
                self.fb.load(PTR_MEM, slots, Self::roff(r) + PAYLOAD)
            }
        };
        if known.is_some() {
            return v;
        }
        let is_nil = self.is_tag(t, nil);
        let zero = self.ptrc(0);
        self.fb.select(is_nil, zero, v)
    }

    /// The type an integer of this width is computed in.
    fn int_type(w: IntWidth) -> Type {
        match w {
            IntWidth::I64 => Type::I64,
            IntWidth::Pointer => PTR,
            _ => Type::I32,
        }
    }

    /// Integer register `r` as `ty`: extended as its width says, or cut.
    fn int_source(&mut self, r: usize, from: IntOperand, ty: Type, miss: Block) -> V {
        let (kind, extend) = match from.width {
            IntWidth::I64 => (MemKind::I64, ConvOp::Uext),
            IntWidth::Pointer => (PTR_MEM, ConvOp::Uext),
            IntWidth::U8 | IntWidth::U16 | IntWidth::U32 => (MemKind::I32, ConvOp::Uext),
            IntWidth::I8 | IntWidth::I16 | IntWidth::I32 => (MemKind::I32, ConvOp::Sext),
        };
        let v = match from.width {
            IntWidth::Pointer => self.address(r, from.tag, from.integer, miss).0,
            _ => self.source(r, from.tag, kind, miss),
        };
        match (kind.ty(), ty) {
            (a, b) if a == b => v,
            (Type::I64, _) => self.fb.convert(ConvOp::Wrap, Type::I32, v),
            _ => self.fb.convert(extend, Type::I64, v),
        }
    }

    /// The 64-bit integer `v` cut to `w` and extended again.
    pub(super) fn narrow64(&mut self, v: V, w: IntWidth) -> V {
        let extend = match w {
            IntWidth::I64 => return v,
            IntWidth::I8 | IntWidth::I16 | IntWidth::I32 => ConvOp::Sext,
            IntWidth::U8 | IntWidth::U16 | IntWidth::U32 | IntWidth::Pointer => ConvOp::Uext,
        };
        if w == IntWidth::Pointer && PTR == Type::I64 {
            return v;
        }
        let low = self.fb.convert(ConvOp::Wrap, Type::I32, v);
        let low = match w {
            IntWidth::Pointer => low,
            w => self.int_result(low, w).1,
        };
        self.fb.convert(extend, Type::I64, low)
    }

    /// `v` narrowed to `w`, as a payload.
    fn int_result(&mut self, v: V, w: IntWidth) -> (MemKind, V) {
        let mask = |t: &mut Self, m: i64| {
            let m = t.i32c(m);
            t.fb.binary(BinaryOp::Band, v, m)
        };
        match w {
            IntWidth::I8 => (MemKind::I32, self.fb.unary(UnaryOp::Sext8, v)),
            IntWidth::I16 => (MemKind::I32, self.fb.unary(UnaryOp::Sext16, v)),
            IntWidth::U8 => (MemKind::I32, mask(self, 0xff)),
            IntWidth::U16 => (MemKind::I32, mask(self, 0xffff)),
            IntWidth::I32 | IntWidth::U32 => (MemKind::I32, v),
            IntWidth::I64 => (MemKind::I64, v),
            IntWidth::Pointer => (super::memory::payload(MemWidth::Pointer), v),
        }
    }
}
