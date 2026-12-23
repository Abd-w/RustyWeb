//! Split out of builtins/mod.rs (behavior-preserving move).

use std::sync::OnceLock;

use lumen_vm::bytecode::{F64Op, MathFn, MathTable};
use lumen_vm::numeric::Extremum;

use super::*;

macro_rules! unary_fn {
    ($name:ident, $f:expr) => {
        fn $name(i: &mut Interp, _this: Value, a: &[Value]) -> Result<Value, Value> {
            let x = ab(i.to_number(&arg(a, 0)))?;
            Ok(Value::Num($f(x)))
        }
    };
}

/// A function and its native (of `unary_fn`).
macro_rules! pure_fn {
    ($($name:ident, $native:ident, $f:expr;)*) => {$(
        extern "C-unwind" fn $name(x: f64) -> f64 {
            $f(x)
        }
        unary_fn!($native, $name);
    )*};
}
unary_fn!(nf_math_sqrt, f64::sqrt);
unary_fn!(nf_math_abs, f64::abs);
unary_fn!(nf_math_floor, f64::floor);
unary_fn!(nf_math_ceil, f64::ceil);
unary_fn!(nf_math_trunc, f64::trunc);
unary_fn!(nf_math_f16round, lumen_common::buffer::format::f16_round);
pure_fn! {
    // Ties go toward +Inf and [-0.5, 0) keeps its sign. Computed from floor(x) (not
    // floor(x + 0.5), which wrongly rounds up e.g. 0.5 - ε/4 and some large odd integers).
    round, nf_math_round, |x: f64| {
        if x.is_nan() || x.is_infinite() || x == 0.0 {
            x
        } else {
            let f = x.floor();
            let r = if x - f >= 0.5 { f + 1.0 } else { f };
            if r == 0.0 && x < 0.0 { -0.0 } else { r }
        }
    };
    sign, nf_math_sign, |x: f64| if x.is_nan() || x == 0.0 { x } else { x.signum() };
    clz32, nf_math_clz32, |x: f64| to_uint32(x).leading_zeros() as f64;
    fround, nf_math_fround, |x: f64| x as f32 as f64;
    cbrt, nf_math_cbrt, f64::cbrt;
    expm1, nf_math_expm1, f64::exp_m1;
    log1p, nf_math_log1p, f64::ln_1p;
    sinh, nf_math_sinh, f64::sinh;
    cosh, nf_math_cosh, f64::cosh;
    tanh, nf_math_tanh, f64::tanh;
    asinh, nf_math_asinh, lumen_common::float::asinh;
    acosh, nf_math_acosh, lumen_common::float::acosh;
    atanh, nf_math_atanh, lumen_common::float::atanh;
    log, nf_math_log, f64::ln;
    log2, nf_math_log2, f64::log2;
    log10, nf_math_log10, f64::log10;
    exp, nf_math_exp, f64::exp;
    sin, nf_math_sin, f64::sin;
    cos, nf_math_cos, f64::cos;
    tan, nf_math_tan, f64::tan;
    asin, nf_math_asin, f64::asin;
    acos, nf_math_acos, f64::acos;
    atan, nf_math_atan, f64::atan;
}

macro_rules! pure_fn2 {
    ($($name:ident, $native:ident, $f:expr;)*) => {$(
        extern "C-unwind" fn $name(x: f64, y: f64) -> f64 {
            $f(x, y)
        }
        fn $native(i: &mut Interp, _this: Value, a: &[Value]) -> Result<Value, Value> {
            let x = ab(i.to_number(&arg(a, 0)))?;
            let y = ab(i.to_number(&arg(a, 1)))?;
            Ok(Value::Num($name(x, y)))
        }
    )*};
}
pure_fn2! {
    imul, nf_math_imul, |x, y| (to_uint32(x) as i32).wrapping_mul(to_uint32(y) as i32) as f64;
    // Number::exponentiate special cases Rust's powf doesn't share: a NaN exponent is NaN even
    // for base 1, and a base of ±1 with an infinite exponent is NaN.
    pow, nf_math_pow, |x: f64, y: f64| {
        if y.is_nan() || (x.abs() == 1.0 && y.is_infinite()) { f64::NAN } else { x.powf(y) }
    };
    atan2, nf_math_atan2, f64::atan2;
}

/// The math operation of the native at address `f`, if it is one of the `Math` functions that
/// compute a Number from one or two Numbers and nothing else.
#[inline]
pub(crate) fn math_fn(f: usize) -> Option<&'static MathFn> {
    static TABLE: OnceLock<MathTable> = OnceLock::new();
    TABLE.get_or_init(math_table).get(f)
}

fn math_table() -> MathTable {
    let ops: &[(NativeFn, F64Op)] = &[
        (nf_math_abs, F64Op::Abs),
        (nf_math_sqrt, F64Op::Sqrt),
        (nf_math_floor, F64Op::Floor),
        (nf_math_ceil, F64Op::Ceil),
        (nf_math_trunc, F64Op::Trunc),
        (nf_math_min, F64Op::Min),
        (nf_math_max, F64Op::Max),
        (nf_math_round, F64Op::Call(round)),
        (nf_math_sign, F64Op::Call(sign)),
        (nf_math_clz32, F64Op::Call(clz32)),
        (nf_math_fround, F64Op::Call(fround)),
        (nf_math_cbrt, F64Op::Call(cbrt)),
        (nf_math_expm1, F64Op::Call(expm1)),
        (nf_math_log1p, F64Op::Call(log1p)),
        (nf_math_sinh, F64Op::Call(sinh)),
        (nf_math_cosh, F64Op::Call(cosh)),
        (nf_math_tanh, F64Op::Call(tanh)),
        (nf_math_asinh, F64Op::Call(asinh)),
        (nf_math_acosh, F64Op::Call(acosh)),
        (nf_math_atanh, F64Op::Call(atanh)),
        (nf_math_log, F64Op::Call(log)),
        (nf_math_log2, F64Op::Call(log2)),
        (nf_math_log10, F64Op::Call(log10)),
        (nf_math_exp, F64Op::Call(exp)),
        (nf_math_sin, F64Op::Call(sin)),
        (nf_math_cos, F64Op::Call(cos)),
        (nf_math_tan, F64Op::Call(tan)),
        (nf_math_asin, F64Op::Call(asin)),
        (nf_math_acos, F64Op::Call(acos)),
        (nf_math_atan, F64Op::Call(atan)),
        (nf_math_imul, F64Op::Call2(imul)),
        (nf_math_pow, F64Op::Call2(pow)),
        (nf_math_atan2, F64Op::Call2(atan2)),
    ];
    let fns: Vec<(usize, MathFn)> = ops.iter().map(|&(f, op)| (f as usize, MathFn::new(op))).collect();
    MathTable::new(&fns)
}

#[inline]
fn math_extremum(i: &mut Interp, args: &[Value], op: Extremum) -> Result<Value, Value> {
    let result = if let [Value::Num(x), Value::Num(y)] = args {
        op.ieee_f64(*x, *y)
    } else {
        // ToNumber every argument in order, even after a NaN.
        let mut best = match op {
            Extremum::Min => f64::INFINITY,
            Extremum::Max => f64::NEG_INFINITY,
        };
        for v in args {
            let n = match v {
                Value::Num(n) => *n,
                _ => ab(i.to_number(v))?,
            };
            best = op.ieee_f64(best, n);
        }
        best
    };
    Ok(Value::Num(if result.is_nan() { f64::NAN } else { result }))
}

fn nf_math_max(i: &mut Interp, _this: Value, a: &[Value]) -> Result<Value, Value> {
    math_extremum(i, a, Extremum::Max)
}

fn nf_math_min(i: &mut Interp, _this: Value, a: &[Value]) -> Result<Value, Value> {
    math_extremum(i, a, Extremum::Min)
}

pub(super) fn install_math(it: &mut Interp) {
    let math = it.new_object();
    // The Math constants are { writable:false, enumerable:false, configurable:false }.
    for (name, val) in [
        ("E", std::f64::consts::E),
        ("LN10", std::f64::consts::LN_10),
        ("LN2", std::f64::consts::LN_2),
        ("LOG10E", std::f64::consts::LOG10_E),
        ("LOG2E", std::f64::consts::LOG2_E),
        ("PI", std::f64::consts::PI),
        ("SQRT1_2", std::f64::consts::FRAC_1_SQRT_2),
        ("SQRT2", std::f64::consts::SQRT_2),
    ] {
        math.borrow_mut()
            .props
            .insert(name, Property::data(Value::Num(val), false, false, false));
    }
    // Math[@@toStringTag] = "Math" (non-writable, non-enumerable, configurable).
    if let Some(key) = well_known_key(it, "toStringTag") {
        math.borrow_mut()
            .props
            .insert(key, Property::data(Value::str("Math"), false, false, true));
    }
    it.def_method(&math, "abs", 1, nf_math_abs);
    it.def_method(&math, "floor", 1, nf_math_floor);
    it.def_method(&math, "ceil", 1, nf_math_ceil);
    it.def_method(&math, "round", 1, nf_math_round);
    it.def_method(&math, "trunc", 1, nf_math_trunc);
    it.def_method(&math, "sqrt", 1, nf_math_sqrt);
    it.def_method(&math, "cbrt", 1, nf_math_cbrt);
    it.def_method(&math, "sign", 1, nf_math_sign);
    it.def_method(&math, "expm1", 1, nf_math_expm1);
    it.def_method(&math, "log1p", 1, nf_math_log1p);
    it.def_method(&math, "sinh", 1, nf_math_sinh);
    it.def_method(&math, "cosh", 1, nf_math_cosh);
    it.def_method(&math, "tanh", 1, nf_math_tanh);
    it.def_method(&math, "asinh", 1, nf_math_asinh);
    it.def_method(&math, "acosh", 1, nf_math_acosh);
    it.def_method(&math, "atanh", 1, nf_math_atanh);
    it.def_method(&math, "fround", 1, nf_math_fround);
    it.def_method(&math, "f16round", 1, nf_math_f16round);
    it.def_method(&math, "clz32", 1, nf_math_clz32);
    it.def_method(&math, "sumPrecise", 1, |i, _t, a| {
        // Iterate the argument, requiring every element to be a Number; compute the correctly
        // rounded sum. Infinities dominate (mixed signs → NaN), any NaN → NaN, empty → -0.
        let (iter, next) = ab(i.get_iterator(&arg(a, 0)))?;
        let mut finite: Vec<f64> = Vec::new();
        let (mut pos_inf, mut neg_inf, mut nan) = (false, false, false);
        loop {
            let item = match ab(i.iterator_step(&iter, &next))? {
                Some(v) => v,
                None => break,
            };
            match item {
                Value::Num(n) => {
                    if n.is_nan() {
                        nan = true;
                    } else if n.is_infinite() {
                        if n > 0.0 {
                            pos_inf = true;
                        } else {
                            neg_inf = true;
                        }
                    } else {
                        finite.push(n);
                    }
                }
                _ => {
                    i.iterator_close(&iter);
                    return Err(i.make_error("TypeError", "Math.sumPrecise: not a number"));
                }
            }
        }
        let result = if pos_inf && neg_inf || nan {
            f64::NAN
        } else if pos_inf {
            f64::INFINITY
        } else if neg_inf {
            f64::NEG_INFINITY
        } else if finite.iter().all(|x| *x == 0.0 && x.is_sign_negative()) {
            -0.0
        } else {
            match lumen_common::float::fsum(&finite) {
                Ok(s) => s,
                Err(_) => {
                    // The exact-summation partials transiently overflowed. Retry on values scaled
                    // by a power of two (exact, so the correctly rounded result is unchanged)
                    // centred near 2^500, then scale back: a genuine overflow becomes ±Infinity.
                    let max_abs = finite.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
                    let scale_exp = max_abs.log2().floor() as i32 - 500;
                    let down = 2f64.powi(-scale_exp);
                    let up = 2f64.powi(scale_exp);
                    let scaled: Vec<f64> = finite.iter().map(|&x| x * down).collect();
                    lumen_common::float::fsum(&scaled).unwrap_or(f64::NAN) * up
                }
            }
        };
        Ok(Value::Num(result))
    });
    it.def_method(&math, "hypot", 2, |i, _t, a| {
        // Every argument is coerced (in order) before any is inspected.
        let mut coords = Vec::with_capacity(a.len());
        for v in a {
            coords.push(ab(i.to_number(v))?);
        }
        Ok(Value::Num(lumen_common::float::hypot(&mut coords)))
    });
    it.def_method(&math, "imul", 2, nf_math_imul);
    it.def_method(&math, "random", 0, |_i, _t, _a| {
        Ok(Value::Num(next_random()))
    });
    it.def_method(&math, "log", 1, nf_math_log);
    it.def_method(&math, "log2", 1, nf_math_log2);
    it.def_method(&math, "log10", 1, nf_math_log10);
    it.def_method(&math, "exp", 1, nf_math_exp);
    it.def_method(&math, "sin", 1, nf_math_sin);
    it.def_method(&math, "cos", 1, nf_math_cos);
    it.def_method(&math, "tan", 1, nf_math_tan);
    it.def_method(&math, "atan", 1, nf_math_atan);
    it.def_method(&math, "asin", 1, nf_math_asin);
    it.def_method(&math, "acos", 1, nf_math_acos);
    it.def_method(&math, "pow", 2, nf_math_pow);
    it.def_method(&math, "atan2", 2, nf_math_atan2);
    it.def_method(&math, "max", 2, nf_math_max);
    it.def_method(&math, "min", 2, nf_math_min);
    set_to_string_tag(it, &math, "Math");
    set_builtin(&it.global, "Math", Value::Obj(math));
}
