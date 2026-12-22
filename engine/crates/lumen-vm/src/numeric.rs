//! Primitive min/max operations. The caller chooses how to handle ties and
//! unordered operands, and owns argument coercion and error handling.

use crate::bytecode::Lang;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Extremum {
    Min,
    Max,
}

macro_rules! ieee {
    ($name:ident, $ty:ty) => {
        /// Propagate the first NaN with its payload and order -0 before +0.
        #[inline(always)]
        pub fn $name(self, x: $ty, y: $ty) -> $ty {
            if x.is_nan() {
                x
            } else if y.is_nan() || (x == y && y.is_sign_negative() == (self == Self::Min)) {
                y
            } else {
                self.ordered(x, y)
            }
        }
    };
}

impl Extremum {
    ieee!(ieee_f32, f32);
    ieee!(ieee_f64, f64);

    /// Update a running extremum only on a strict improvement. The first
    /// value wins ties (including signed zeros) and unordered comparisons.
    #[inline(always)]
    pub fn ordered<T: PartialOrd>(self, current: T, next: T) -> T {
        let replace = match self {
            Self::Min => next < current,
            Self::Max => next > current,
        };
        if replace {
            next
        } else {
            current
        }
    }

    /// Fast path for a homogeneous argument list of primitive integers or
    /// floats. Mixed values and objects need the language's comparison rules.
    #[inline]
    pub fn ordered_args<L: Lang>(self, args: &[L::Value]) -> Option<L::Value> {
        if L::HAS_INT {
            if let Some(n) = self.reduce(args, L::int) {
                return Some(L::from_int(n));
            }
        }
        self.reduce(args, L::num).map(L::from_num)
    }

    #[inline]
    fn reduce<T: PartialOrd, V>(self, args: &[V], unbox: impl Fn(&V) -> Option<T>) -> Option<T> {
        let (first, rest) = args.split_first()?;
        let mut best = unbox(first)?;
        for v in rest {
            best = self.ordered(best, unbox(v)?);
        }
        Some(best)
    }
}

#[cfg(test)]
mod tests {
    use super::Extremum::{Max, Min};

    #[test]
    fn zero_ties_and_nan_payloads() {
        let nan = f64::from_bits(0xfff8_0000_0000_1234);
        for op in [Min, Max] {
            for (x, y) in [(-0.0, 0.0), (0.0, -0.0)] {
                assert_eq!(op.ieee_f64(x, y).is_sign_negative(), op == Min);
                assert_eq!(
                    op.ieee_f32(x as f32, y as f32).is_sign_negative(),
                    op == Min
                );
                assert_eq!(op.ordered(x, y).to_bits(), x.to_bits());
            }
            assert_eq!(op.ieee_f64(nan, f64::NAN).to_bits(), nan.to_bits());
            assert_eq!(op.ieee_f64(1.0, nan).to_bits(), nan.to_bits());
            assert_eq!(op.ordered(nan, 1.0).to_bits(), nan.to_bits());
            assert_eq!(op.ordered(1.0, nan), 1.0);
        }
    }

    #[test]
    fn checked_reduction() {
        let ints = [Some(i64::MAX), Some(i64::MIN), Some(3)];
        assert_eq!(Min.reduce(&ints, |x| *x), Some(i64::MIN));
        assert_eq!(Max.reduce(&ints, |x| *x), Some(i64::MAX));
        assert_eq!(Max.reduce(&ints[..0], |x| *x), None);
        assert_eq!(Min.reduce(&[Some(1), None], |x| *x), None);
    }
}
