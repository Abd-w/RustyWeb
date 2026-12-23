//! Dates, regular expressions, JSON, and what kind of object an object is.

use std::ffi::c_void;

use lumen_js::embed::{from_units, units, CloneBrand, PrimitiveHint, Value};

use crate::cells::{class_of, default_class, from_js, object_value, string_cell};
use crate::context::Cx;
use crate::jsapi::js::ESClass;
use crate::jsapi::{JSContext, JSONWriteCallback, JSObject, JSString, JSType, JS};
use crate::jsval::{BooleanValue, NullValue};

/// The UTF-16 text at `chars` as an engine string.
pub(super) unsafe fn wide_text(chars: *const u16, length: usize) -> String {
    from_units(if length == 0 { &[] } else { std::slice::from_raw_parts(chars, length) })
}

pub unsafe fn GetBuiltinClass(cx: *mut JSContext, object: JS::Handle<*mut JSObject>, class: *mut ESClass) -> bool {
    let value = object_value(*object);
    let ctx = Cx::of(cx).engine();
    *class = match ctx.clone_brand(&value) {
        CloneBrand::Date(_) => ESClass::Date,
        CloneBrand::RegExp { .. } => ESClass::RegExp,
        CloneBrand::Boolean(_) => ESClass::Boolean,
        CloneBrand::Number(_) => ESClass::Number,
        CloneBrand::String(_) => ESClass::String,
        CloneBrand::BigInt(_) => ESClass::BigInt,
        CloneBrand::Error if class_of(*object) == default_class(&value) => ESClass::Error,
        CloneBrand::Error => ESClass::Other,
        CloneBrand::Array => ESClass::Array,
        CloneBrand::Map => ESClass::Map,
        CloneBrand::Set => ESClass::Set,
        CloneBrand::ArrayBuffer { .. } => ESClass::ArrayBuffer,
        CloneBrand::SharedArrayBuffer => ESClass::SharedArrayBuffer,
        CloneBrand::Uncloneable("Function") => ESClass::Function,
        CloneBrand::Uncloneable("Promise") => ESClass::Promise,
        CloneBrand::TypedArray { .. } | CloneBrand::DataView { .. } | CloneBrand::Uncloneable(_) => ESClass::Other,
        CloneBrand::Ordinary if ctx.is_arguments_object(&value) => ESClass::Arguments,
        // Not one of Servo's own.
        CloneBrand::Ordinary if class_of(*object) == default_class(&value) => ESClass::Object,
        CloneBrand::Ordinary => ESClass::Other,
    };
    true
}

pub unsafe fn IsArgumentsObject(object: JS::HandleObject) -> bool {
    Cx::current().engine().is_arguments_object(&object_value(*object))
}

pub unsafe fn SameValue(_cx: *mut JSContext, a: JS::Handle<JS::Value>, b: JS::Handle<JS::Value>, same: *mut bool) -> bool {
    *same = lumen_js::embed::same_value(&from_js(*a), &from_js(*b));
    true
}

pub unsafe fn ToPrimitive(cx: *mut JSContext, object: JS::HandleObject, hint: JSType, value: JS::MutableHandleValue) -> bool {
    let object = object_value(*object);
    let hint = match hint {
        JSType::JSTYPE_STRING => PrimitiveHint::String,
        JSType::JSTYPE_NUMBER => PrimitiveHint::Number,
        _ => PrimitiveHint::Default,
    };
    Cx::of(cx).eval(value, |ctx| ctx.to_primitive_value(&object, hint))
}

pub unsafe fn JS_ValueToSource(cx: *mut JSContext, value: JS::Handle<JS::Value>) -> *mut JSString {
    let (cx, value) = (Cx::of(cx), from_js(*value));
    let source = cx.with(|ctx| ctx.source_of(&value));
    (*cx.0).cells.string(Value::from_string(source))
}

pub unsafe fn JS_IsIdentifier(_cx: *mut JSContext, string: JS::HandleString, is_identifier: *mut bool) -> bool {
    *is_identifier = lumen_js::embed::is_identifier(string_cell(*string).text());
    true
}

/// Freeze an object that is not a proxy.
pub unsafe fn JS_FreezeObject(cx: *mut JSContext, object: JS::Handle<*mut JSObject>) -> bool {
    Cx::of(cx).engine().freeze_native_object(&object_value(*object));
    true
}

pub unsafe fn NewDateObject(cx: *mut JSContext, time: JS::ClippedTime) -> *mut JSObject {
    let cx = Cx::of(cx);
    let date = cx.with(|ctx| ctx.new_date_value(time.t));
    cx.object(&date)
}

pub unsafe fn ObjectIsDate(cx: *mut JSContext, object: JS::Handle<*mut JSObject>, is_date: *mut bool) -> bool {
    *is_date = Cx::of(cx).engine().date_value(&object_value(*object)).is_some();
    true
}

/// The time of a Date, or NaN for another object.
pub unsafe fn DateGetMsecSinceEpoch(cx: *mut JSContext, object: JS::HandleObject, time: *mut f64) -> bool {
    *time = Cx::of(cx).engine().date_value(&object_value(*object)).unwrap_or(f64::NAN);
    true
}

fn flags(flags: JS::RegExpFlags) -> String {
    [
        (JS::RegExpFlag_HasIndices, 'd'),
        (JS::RegExpFlag_Global, 'g'),
        (JS::RegExpFlag_IgnoreCase, 'i'),
        (JS::RegExpFlag_Multiline, 'm'),
        (JS::RegExpFlag_DotAll, 's'),
        (JS::RegExpFlag_Unicode, 'u'),
        (JS::RegExpFlag_UnicodeSets, 'v'),
        (JS::RegExpFlag_Sticky, 'y'),
    ]
    .into_iter()
    .filter_map(|(flag, letter)| (flags.flags_ & flag != 0).then_some(letter))
    .collect()
}

pub unsafe fn NewUCRegExpObject(cx: *mut JSContext, chars: *const u16, length: usize, of: JS::RegExpFlags) -> *mut JSObject {
    let (cx, source) = (Cx::of(cx), wide_text(chars, length));
    let regexp = cx.with(|ctx| ctx.new_regexp_value(&source, &flags(of)));
    cx.check(regexp).map_or(std::ptr::null_mut(), |regexp| cx.object(&regexp))
}

/// Whether a regular expression can be compiled: `error` is undefined, or the SyntaxError.
pub unsafe fn CheckRegExpSyntax(
    cx: *mut JSContext,
    chars: *const u16,
    length: usize,
    of: JS::RegExpFlags,
    error: JS::MutableHandle<JS::Value>,
) -> bool {
    let (cx, source) = (Cx::of(cx), wide_text(chars, length));
    let checked = cx.with(|ctx| ctx.new_regexp_value(&source, &flags(of)));
    *error.ptr = cx.to_js(&checked.err().unwrap_or(Value::Undefined));
    true
}

pub unsafe fn ObjectIsRegExp(cx: *mut JSContext, object: JS::Handle<*mut JSObject>, is_regexp: *mut bool) -> bool {
    let brand = Cx::of(cx).engine().clone_brand(&object_value(*object));
    *is_regexp = matches!(brand, CloneBrand::RegExp { .. });
    true
}

/// Search from `*index`, and move it behind the match. The result is null without a match, and
/// otherwise `true` for a test or an array like that of `exec`.
pub unsafe fn ExecuteRegExpNoStatics(
    cx: *mut JSContext,
    regexp: JS::Handle<*mut JSObject>,
    chars: *const u16,
    length: usize,
    index: *mut usize,
    test: bool,
    result: JS::MutableHandle<JS::Value>,
) -> bool {
    let (cx, regexp, text) = (Cx::of(cx), object_value(*regexp), wide_text(chars, length));
    let found = cx.with(|ctx| ctx.regexp_find(&regexp, &text, *index));
    let Some(found) = cx.check(found) else { return false };
    let Some((start, end)) = found.as_ref().and_then(|groups| groups[0]) else {
        *result.ptr = NullValue();
        return true;
    };
    *index = end;
    if test {
        *result.ptr = BooleanValue(true);
        return true;
    }
    let text_units = units(&text);
    let groups = found.unwrap_or_default().into_iter().map(|group| match group {
        Some((start, end)) => Value::from_string(from_units(&text_units[start..end])),
        None => Value::Undefined,
    });
    let array = cx.with(|ctx| {
        let array = ctx.make_array(groups.collect());
        ctx.create_data_property(&array, "index", Value::Num(start as f64))?;
        ctx.create_data_property(&array, "input", Value::from_string(text))?;
        Ok(array)
    });
    cx.finish(array, result)
}

pub unsafe fn JS_ParseJSON(cx: *mut JSContext, chars: *const u16, length: u32, value: JS::MutableHandle<JS::Value>) -> bool {
    let text = wide_text(chars, length as usize);
    Cx::of(cx).eval(value, |ctx| ctx.json_parse(&text))
}

unsafe fn stringify(
    cx: *mut JSContext,
    value: JS::Value,
    replacer: *mut JSObject,
    space: JS::Value,
    absent: Option<&str>,
    callback: JSONWriteCallback,
    data: *mut c_void,
) -> bool {
    let (cx, value, replacer, space) = (Cx::of(cx), from_js(value), object_value(replacer), from_js(space));
    let result = cx.with(|ctx| ctx.json_stringify(value, replacer, space));
    let units = match cx.check(result) {
        Some(Value::Str(text)) => units(&text),
        Some(_) => match absent {
            Some(text) => units(text),
            None => return true,
        },
        None => return false,
    };
    callback.expect("a callback")(units.as_ptr(), units.len() as u32, data)
}

/// `JSON.stringify` that says "null" where that returns undefined.
pub unsafe fn JS_Stringify(
    cx: *mut JSContext,
    value: JS::MutableHandle<JS::Value>,
    replacer: JS::Handle<*mut JSObject>,
    space: JS::Handle<JS::Value>,
    callback: JSONWriteCallback,
    data: *mut c_void,
) -> bool {
    stringify(cx, *value.ptr, *replacer, *space, Some("null"), callback, data)
}

/// `JSON.stringify` that does not call `callback` where that returns undefined.
pub unsafe fn ToJSON(
    cx: *mut JSContext,
    value: JS::Handle<JS::Value>,
    replacer: JS::Handle<*mut JSObject>,
    space: JS::Handle<JS::Value>,
    callback: JSONWriteCallback,
    data: *mut c_void,
) -> bool {
    stringify(cx, *value, *replacer, *space, None, callback, data)
}
