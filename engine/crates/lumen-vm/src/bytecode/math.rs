//! Pure math functions of a language (`abs`, `floor`, `sin`, ...) run without its native call
//! protocol.
//!
//! The language says which function values compute what ([`Lang::math_call`]). A call of one with
//! plain numbers is evaluated by the dispatch loop, and native code compiles a call site that
//! called one as the operation itself, behind a check that the site still calls that very
//! function. Everything else (other arguments, results the language treats specially) is an
//! ordinary call.

use std::convert::Infallible;

use super::{CmpOp, Lang};
use crate::numeric::Extremum;

/// A math operation on floats of one width. `U` and `B` are its unary and binary functions.
#[derive(Clone, Copy, Debug)]
pub enum MathOp<U, B> {
    Copy,
    Abs,
    Sqrt,
    Floor,
    Ceil,
    Trunc,
    /// A pure function.
    Call(U),
    /// NaN if either is, and -0 below +0.
    Min,
    Max,
    /// `x` when `x op y` holds, else `y`. With `swap`, `y` when `y op x` holds, else `x`.
    Select { op: CmpOp, swap: bool },
    /// A pure function of two operands.
    Call2(B),
}

impl<U, B> MathOp<U, B> {
    pub fn binary(&self) -> bool {
        matches!(self, MathOp::Min | MathOp::Max | MathOp::Select { .. } | MathOp::Call2(_))
    }
}

/// Single precision; functions take and return the bits.
pub type F32Op = MathOp<extern "C-unwind" fn(u32) -> u32, Infallible>;
/// Double precision.
pub type F64Op = MathOp<extern "C-unwind" fn(f64) -> f64, extern "C-unwind" fn(f64, f64) -> f64>;

impl F64Op {
    /// The result for `x` (and `y`, unused by a unary operation).
    #[inline]
    pub fn eval(&self, x: f64, y: f64) -> f64 {
        match *self {
            MathOp::Copy => x,
            MathOp::Abs => x.abs(),
            MathOp::Sqrt => x.sqrt(),
            MathOp::Floor => x.floor(),
            MathOp::Ceil => x.ceil(),
            MathOp::Trunc => x.trunc(),
            MathOp::Call(f) => f(x),
            MathOp::Min => Extremum::Min.ieee_f64(x, y),
            MathOp::Max => Extremum::Max.ieee_f64(x, y),
            MathOp::Select { op, swap: false } => if op.num(x, y) { x } else { y },
            MathOp::Select { op, swap: true } => if op.num(y, x) { y } else { x },
            MathOp::Call2(f) => f(x, y),
        }
    }
}

/// What a function makes of integers, all its arguments being integers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntMath {
    /// The argument itself.
    Same,
    Abs,
    Min,
    Max,
}

impl IntMath {
    /// `None` on overflow.
    #[inline]
    pub fn eval(self, x: i64, y: i64) -> Option<i64> {
        Some(match self {
            IntMath::Same => x,
            IntMath::Abs => return x.checked_abs(),
            IntMath::Min => x.min(y),
            IntMath::Max => x.max(y),
        })
    }
}

/// How a function takes the integers of a language that has them ([`Lang::HAS_INT`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntArgs {
    /// By an ordinary call.
    Call,
    /// Converted to a float.
    Float,
    /// With an operation of its own when every argument is one, else by an ordinary call.
    Own(IntMath),
}

/// A pure math function.
#[derive(Clone, Copy, Debug)]
pub struct MathFn {
    pub op: F64Op,
    pub ints: IntArgs,
    /// The result is cut to an integer of the language; one out of range takes the ordinary call.
    pub to_int: bool,
    /// A result that is not finite takes the ordinary call (which may raise).
    pub finite: bool,
}

impl MathFn {
    /// `op` on floats, its result as it is; integers take the ordinary call.
    pub const fn new(op: F64Op) -> MathFn {
        MathFn { op, ints: IntArgs::Call, to_int: false, finite: false }
    }
    pub const fn ints(self, ints: IntArgs) -> MathFn {
        MathFn { ints, ..self }
    }
    pub const fn to_int(self) -> MathFn {
        MathFn { to_int: true, ..self }
    }
    pub const fn finite(self) -> MathFn {
        MathFn { finite: true, ..self }
    }

    /// The result for `args`, or `None` when only the ordinary call gives it.
    #[inline]
    pub fn eval<L: Lang>(&self, args: &[L::Value]) -> Option<L::Value> {
        let (a, b) = match args {
            [a] if !self.op.binary() => (a, a),
            [a, b] if self.op.binary() => (a, b),
            _ => return None,
        };
        let num = |v: &L::Value| match L::num(v) {
            None if L::HAS_INT && self.ints == IntArgs::Float => L::int(v).map(|i| i as f64),
            n => n,
        };
        if let (true, IntArgs::Own(op)) = (L::HAS_INT, self.ints) {
            if let (Some(x), Some(y)) = (L::int(a), L::int(b)) {
                return op.eval(x, y).map(L::from_int);
            }
        }
        let z = self.op.eval(num(a)?, num(b)?);
        if self.finite && !z.is_finite() {
            return None;
        }
        if !self.to_int {
            return Some(L::from_num(z));
        }
        (INT_MIN..-INT_MIN).contains(&z).then(|| L::from_int(z as i64))
    }
}

/// The least integer as a float; its negation is the first float past the greatest.
pub(super) const INT_MIN: f64 = i64::MIN as f64;

/// A call [`Lang::math_call`] recognised.
#[derive(Clone, Copy, Debug)]
pub struct MathCall {
    pub f: MathFn,
    /// Where the function is: 0 for the called value, else that argument (counted from 1), the
    /// called value being a marker that stands for it.
    pub at: u8,
}

/// A language's math functions by the address of their native code.
pub type MathTable = FnTable<MathFn>;

/// Something known about native functions, by the address of their code.
pub struct FnTable<T> {
    /// Open addressing; the length is a power of two.
    slots: Box<[(usize, Option<T>)]>,
}

impl<T: Copy> FnTable<T> {
    pub fn new(fns: &[(usize, T)]) -> FnTable<T> {
        let mut slots: Box<[(usize, Option<T>)]> = vec![(0, None); (fns.len() * 4).next_power_of_two()].into();
        for &(addr, f) in fns {
            let mut k = Self::start(addr, slots.len());
            while slots[k].1.is_some() && slots[k].0 != addr {
                k = (k + 1) & (slots.len() - 1);
            }
            slots[k] = (addr, Some(f));
        }
        FnTable { slots }
    }

    #[inline(always)]
    fn start(addr: usize, len: usize) -> usize {
        (addr >> 4 ^ addr >> 11) & (len - 1)
    }

    #[inline]
    pub fn get(&self, addr: usize) -> Option<&T> {
        let mut k = Self::start(addr, self.slots.len());
        loop {
            match &self.slots[k] {
                (_, None) => return None,
                (a, Some(f)) if *a == addr => return Some(f),
                _ => k = (k + 1) & (self.slots.len() - 1),
            }
        }
    }
}
