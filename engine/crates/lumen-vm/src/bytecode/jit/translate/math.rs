//! Math operations, and the calls of a language's math functions as the operation itself
//! (`Lang::math_call`): where the interpreter saw a call site call one function, native code
//! compares the called value with it and computes the result in place.

use super::*;
use crate::bytecode::math::{IntArgs, IntMath, MathFn, MathOp, INT_MIN};

/// What is known of an argument before the call.
#[derive(Clone, Copy)]
enum Arg {
    /// An unboxed number, or an integer that stands for one.
    Num(V),
    Int(V),
    Boxed(usize),
}

impl<L: Lang> Tr<'_, '_, L> {
    /// `op` on floats of either width; `None` for the forms that call a function.
    pub(super) fn math_inline<A, B>(&mut self, op: &MathOp<A, B>, x: V, y: V) -> Option<V> {
        Some(match *op {
            MathOp::Copy => x,
            MathOp::Abs => self.fb.unary(UnaryOp::Fabs, x),
            MathOp::Sqrt => self.fb.unary(UnaryOp::Sqrt, x),
            MathOp::Floor => self.fb.unary(UnaryOp::Floor, x),
            MathOp::Ceil => self.fb.unary(UnaryOp::Ceil, x),
            MathOp::Trunc => self.fb.unary(UnaryOp::Trunc, x),
            MathOp::Min => self.fb.binary(BinaryOp::Fmin, x, y),
            MathOp::Max => self.fb.binary(BinaryOp::Fmax, x, y),
            MathOp::Select { op, swap } => {
                let (x, y) = if swap { (y, x) } else { (x, y) };
                let first = self.fb.fcmp(fcc(op), x, y);
                self.fb.select(first, x, y)
            }
            MathOp::Call(_) | MathOp::Call2(_) => return None,
        })
    }

    /// The call at `pc` of the value in `R(a)` with `n` arguments for one result, when the site
    /// called one math function so far; `used` are the registers a call reads.
    pub(super) fn math_call(&mut self, pc: usize, a: usize, n: usize, used: &RegSet) -> bool {
        if self.aot || !L::MATH {
            return false;
        }
        let Some(site) = self.p.jit.math_at(pc) else { return false };
        let (f, at) = (site.call.f, site.call.at as usize);
        if n != at + 1 + f.op.binary() as usize || self.var(a).is_some() || self.var(a + at).is_some() {
            return false;
        }
        let first = a + 1 + at;
        let mut args = Vec::with_capacity(2);
        for r in first..a + 1 + n {
            let arg = match (self.var(r), self.kind(r)) {
                (None, _) => Arg::Boxed(r),
                (Some(v), Kind::Num) => Arg::Num(self.fb.use_var(v)),
                (Some(v), Kind::Int) => {
                    let i = self.int_val(r, v);
                    if self.spec.num_ints || f.ints == IntArgs::Float {
                        Arg::Num(self.fb.convert(ConvOp::FromSint, Type::F64, i))
                    } else {
                        Arg::Int(i)
                    }
                }
                _ => return false,
            };
            args.push(arg);
        }
        let own = match f.ints {
            IntArgs::Own(op) if !args.iter().any(|x| matches!(x, Arg::Num(_))) => self.spec.int_tag.map(|t| (op, t)),
            _ => None,
        };
        let floats = !args.iter().any(|x| matches!(x, Arg::Int(_)));
        if !floats && own.is_none() {
            return false;
        }

        let slow = self.fb.create_block();
        let join = self.fb.create_block();
        for (r, (tag, word)) in [a, a + at].into_iter().zip(site.words).take(1 + (at != 0) as usize) {
            let t = self.tag(r);
            let same = self.is_tag(t, tag);
            self.guard_or(same, slow);
            let s = self.slots();
            let have = self.fb.load(HANDLE_AS_I64, s, Self::roff(r) + PAYLOAD);
            let want = self.i64c(word as i64);
            let same = self.fb.icmp(IntCC::Eq, have, want);
            self.guard_or(same, slow);
        }
        self.pins.push(site.pin);

        if floats {
            let miss = if own.is_some() { self.fb.create_block() } else { slow };
            let num = self.spec.num_tag;
            let (x, y) = self.math_args(&args, num, MemKind::F64, miss);
            self.math_floats(&f, x, y, a, first, n, slow);
            self.fb.jump(join, &[]);
            if own.is_some() {
                self.fb.switch_to_block(miss);
            }
        }
        if let Some((op, tag)) = own {
            let (x, y) = self.math_args(&args, tag, MemKind::I64, slow);
            let z = self.math_ints(op, x, y, slow);
            self.math_window(a, first, n);
            self.raw_int(a, z);
            self.fb.jump(join, &[]);
        }

        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        self.sync_set(used);
        let st = self.call_pc(helpers::h_call::<L> as helpers::H1<L> as usize, pc, None);
        self.status(st, pc);
        self.fb.jump(join, &[]);
        self.fb.switch_to_block(join);
        true
    }

    /// The operands of the call, the boxed ones checked to have `tag` (the first twice for a
    /// unary operation).
    fn math_args(&mut self, args: &[Arg], tag: u8, kind: MemKind, miss: Block) -> (V, V) {
        let mut out = Vec::with_capacity(2);
        for &arg in args {
            out.push(match arg {
                Arg::Num(v) | Arg::Int(v) => v,
                Arg::Boxed(r) => {
                    let t = self.tag(r);
                    let ok = self.is_tag(t, tag);
                    self.guard_or(ok, miss);
                    let s = self.slots();
                    self.fb.load(kind, s, Self::roff(r) + PAYLOAD)
                }
            });
        }
        (out[0], out[out.len() - 1])
    }

    /// Compute `f` and store its result in `R(a)`; `slow` before anything is written.
    #[allow(clippy::too_many_arguments)]
    fn math_floats(&mut self, f: &MathFn, x: V, y: V, a: usize, first: usize, n: usize, slow: Block) {
        let z = match f.op {
            MathOp::Call(g) => {
                let g = self.helper(g as usize, &[Type::F64], Some(Type::F64));
                self.fb.call_fn(g, &[x])[0]
            }
            MathOp::Call2(g) => {
                let g = self.helper(g as usize, &[Type::F64, Type::F64], Some(Type::F64));
                self.fb.call_fn(g, &[x, y])[0]
            }
            _ => self.math_inline(&f.op, x, y).expect("an operation of its own"),
        };
        if f.finite {
            // Zero for a finite number, else NaN.
            let d = self.fb.binary(BinaryOp::Fsub, z, z);
            let ok = self.fb.fcmp(FloatCC::Eq, d, d);
            self.guard_or(ok, slow);
        }
        if f.to_int {
            let (lo, hi) = (self.fb.f64const(INT_MIN), self.fb.f64const(-INT_MIN));
            let above = self.fb.fcmp(FloatCC::Ge, z, lo);
            let below = self.fb.fcmp(FloatCC::Lt, z, hi);
            let ok = self.fb.binary(BinaryOp::Band, above, below);
            self.guard_or(ok, slow);
            let i = self.fb.convert(ConvOp::ToSintSat, Type::I64, z);
            self.math_window(a, first, n);
            self.raw_int(a, i);
        } else {
            self.math_window(a, first, n);
            self.raw_num(a, z);
        }
    }

    fn math_ints(&mut self, op: IntMath, x: V, y: V, slow: Block) -> V {
        match op {
            IntMath::Same => x,
            IntMath::Abs => {
                let zero = self.i64c(0);
                let min = self.i64c(i64::MIN);
                let fits = self.fb.icmp(IntCC::Ne, x, min);
                self.guard_or(fits, slow);
                let minus = self.fb.binary(BinaryOp::Isub, zero, x);
                let below = self.fb.icmp(IntCC::Slt, x, zero);
                self.fb.select(below, minus, x)
            }
            IntMath::Min | IntMath::Max => {
                let cc = if op == IntMath::Min { IntCC::Slt } else { IntCC::Sgt };
                let second = self.fb.icmp(cc, y, x);
                self.fb.select(second, y, x)
            }
        }
    }

    /// Clear the call window, as the return from a call does. The slots from `first` on hold
    /// numbers, which need no release.
    fn math_window(&mut self, a: usize, first: usize, n: usize) {
        let nil = self.spec.nil_tag;
        for r in a..=a + n {
            if r < first {
                self.drop_reg(r);
            }
            self.store_tag(r, nil);
        }
    }
}
