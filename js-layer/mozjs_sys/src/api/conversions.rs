//! Conversions of values, as the language defines them.

use lumen_js::embed::Value;

use crate::cells::from_js;
use crate::context::Cx;
use crate::jsapi::{JSContext, JSString, JS};
use crate::jsval::{BooleanValue, DoubleValue, Int32Value, NullValue};

pub unsafe fn ToBooleanSlow(value: JS::HandleValue) -> bool {
    match from_js(*value) {
        Value::Undefined | Value::Empty | Value::Null => false,
        Value::Bool(b) => b,
        Value::Num(n) => n != 0.0 && !n.is_nan(),
        Value::Str(text) => !text.as_str().is_empty(),
        Value::BigInt(n) => !n.is_zero(),
        // TODO: `document.all` is false.
        Value::Sym(_) | Value::Obj(_) => true,
    }
}

unsafe fn to_number(cx: *mut JSContext, value: JS::HandleValue) -> Option<f64> {
    let (cx, value) = (Cx::of(cx), from_js(*value));
    let result = cx.with(|ctx| ctx.coerce_number(&value));
    cx.check(result)
}

/// The integer part of `n` modulo 2^64.
fn modulo_u64(n: f64) -> u64 {
    if !n.is_finite() {
        return 0;
    }
    const TWO_64: f64 = 18446744073709551616.0;
    let rest = n.trunc() % TWO_64;
    if rest < 0.0 { (-rest as u64).wrapping_neg() } else { rest as u64 }
}

unsafe fn store<T>(value: Option<T>, out: *mut T) -> bool {
    match value {
        Some(value) => {
            *out = value;
            true
        }
        None => false,
    }
}

pub unsafe fn ToNumberSlow(cx: *mut JSContext, value: JS::HandleValue, out: *mut f64) -> bool {
    store(to_number(cx, value), out)
}

pub unsafe fn ToInt32Slow(cx: *mut JSContext, value: JS::HandleValue, out: *mut i32) -> bool {
    store(to_number(cx, value).map(|n| modulo_u64(n) as i32), out)
}

pub unsafe fn ToUint32Slow(cx: *mut JSContext, value: JS::HandleValue, out: *mut u32) -> bool {
    store(to_number(cx, value).map(|n| modulo_u64(n) as u32), out)
}

pub unsafe fn ToUint16Slow(cx: *mut JSContext, value: JS::HandleValue, out: *mut u16) -> bool {
    store(to_number(cx, value).map(|n| modulo_u64(n) as u16), out)
}

pub unsafe fn ToInt64Slow(cx: *mut JSContext, value: JS::HandleValue, out: *mut i64) -> bool {
    store(to_number(cx, value).map(|n| modulo_u64(n) as i64), out)
}

pub unsafe fn ToUint64Slow(cx: *mut JSContext, value: JS::HandleValue, out: *mut u64) -> bool {
    store(to_number(cx, value).map(modulo_u64), out)
}

pub unsafe fn ToStringSlow(cx: *mut JSContext, value: JS::HandleValue) -> *mut JSString {
    let (cx, value) = (Cx::of(cx), from_js(*value));
    cx.safe_point();
    let result = cx.with(|ctx| ctx.coerce_string(&value));
    match cx.check(result) {
        Some(text) => (*cx.0).cells.string(Value::str(&*text)),
        None => std::ptr::null_mut(),
    }
}

pub unsafe fn JS_ValueSetBoolean(value: *mut JS::Value, x: bool) {
    *value = BooleanValue(x);
}

pub unsafe fn JS_ValueSetDouble(value: *mut JS::Value, x: f64) {
    *value = DoubleValue(x);
}

pub unsafe fn JS_ValueSetInt32(value: *mut JS::Value, x: i32) {
    *value = Int32Value(x);
}

pub unsafe fn JS_ValueSetNull(value: *mut JS::Value) {
    *value = NullValue();
}

pub unsafe fn JS_ValueIsBoolean(value: *const JS::Value) -> bool {
    (*value).is_boolean()
}

pub unsafe fn JS_ValueIsDouble(value: *const JS::Value) -> bool {
    (*value).is_double()
}

pub unsafe fn JS_ValueIsInt32(value: *const JS::Value) -> bool {
    (*value).is_int32()
}

pub unsafe fn JS_ValueIsNumber(value: *const JS::Value) -> bool {
    (*value).is_number()
}

pub unsafe fn JS_ValueIsNull(value: *const JS::Value) -> bool {
    (*value).is_null()
}

pub unsafe fn JS_ValueIsUndefined(value: *const JS::Value) -> bool {
    (*value).is_undefined()
}

pub unsafe fn JS_ValueToBoolean(value: *const JS::Value) -> bool {
    (*value).to_boolean()
}

pub unsafe fn JS_ValueToDouble(value: *const JS::Value) -> f64 {
    (*value).to_double()
}

pub unsafe fn JS_ValueToInt32(value: *const JS::Value) -> i32 {
    (*value).to_int32()
}

pub unsafe fn JS_ValueToNumber(value: *const JS::Value) -> f64 {
    (*value).to_number()
}
