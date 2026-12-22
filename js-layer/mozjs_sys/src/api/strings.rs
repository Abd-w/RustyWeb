//! Strings, symbols and property keys.

use std::ffi::{c_char, c_void, CStr};

use lumen_js::embed::Value;

use crate::cells::{string_cell, ValueCell};
use crate::context::Cx;
use crate::glue::{EncodedStringCallback, JSExternalStringCallbacksTraps, RustJSExternalStringCallbacks};
use crate::jsapi::{jsid, JSContext, JSExternalStringCallbacks, JSLinearString, JSString, JS};
use crate::jsval::{Int32Value, StringValue, SymbolValue};

/// A name that Servo wrote as a C string, one byte for each character.
pub(super) unsafe fn text(name: *const c_char) -> String {
    latin1(CStr::from_ptr(name).to_bytes())
}

fn latin1(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(text) if text.is_ascii() => text.to_owned(),
        _ => bytes.iter().map(|b| *b as char).collect(),
    }
}

unsafe fn bytes<'a>(at: *const u8, length: usize) -> &'a [u8] {
    if length == 0 { &[] } else { std::slice::from_raw_parts(at, length) }
}

pub unsafe fn JS_NewStringCopyN(cx: *mut JSContext, chars: *const c_char, length: usize) -> *mut JSString {
    let text = latin1(bytes(chars as *const u8, length));
    Cx::of(cx).safe_point();
    (*Cx::of(cx).0).cells.string(Value::from_string(text))
}

pub unsafe fn JS_NewStringCopyUTF8N(cx: *mut JSContext, chars: *const JS::UTF8Chars) -> *mut JSString {
    let range = &(*chars)._base;
    let (start, end) = (range.mStart.mPtr, range.mEnd.mPtr);
    let bytes = bytes(start, end as usize - start as usize);
    let value = Value::from_valid_utf8(bytes).unwrap_or_else(|| {
        // Characters that the engine writes differently, or bytes that are no text.
        let units: Vec<u16> = String::from_utf8_lossy(bytes).encode_utf16().collect();
        Value::from_string(lumen_js::embed::from_units(&units))
    });
    Cx::of(cx).safe_point();
    (*Cx::of(cx).0).cells.string(value)
}

pub unsafe fn JS_AtomizeAndPinString(cx: *mut JSContext, chars: *const c_char) -> *mut JSString {
    let atom = (*Cx::of(cx).0).cells.atom(&text(chars));
    string_cell(atom).pinned.set(true);
    atom
}

pub unsafe fn JS_AtomizeStringN(cx: *mut JSContext, chars: *const c_char, length: usize) -> *mut JSString {
    (*Cx::of(cx).0).cells.atom(&latin1(bytes(chars as *const u8, length)))
}

pub unsafe fn JS_GetEmptyString(cx: *mut JSContext) -> *mut JSString {
    (*Cx::of(cx).0).cells.atom("")
}

pub unsafe fn JS_GetStringLength(string: *mut JSString) -> usize {
    let cell = string_cell(string);
    if cell.is_narrow() { cell.text().len() } else { cell.units().len() }
}

pub unsafe fn JS_DeprecatedStringHasLatin1Chars(string: *mut JSString) -> bool {
    string_cell(string).is_narrow()
}

pub unsafe fn JS_GetLatin1StringCharsAndLength(
    _cx: *mut JSContext,
    _nogc: *const JS::AutoRequireNoGC,
    string: *mut JSString,
    length: *mut usize,
) -> *const JS::Latin1Char {
    let cell = string_cell(string);
    assert!(cell.is_narrow(), "the string has wide characters");
    *length = cell.text().len();
    cell.text().as_ptr()
}

pub unsafe fn JS_GetTwoByteStringCharsAndLength(
    _cx: *mut JSContext,
    _nogc: *const JS::AutoRequireNoGC,
    string: *mut JSString,
    length: *mut usize,
) -> *const u16 {
    let units = string_cell(string).units();
    *length = units.len();
    units.as_ptr()
}

pub unsafe fn JS_StringEqualsAscii(_cx: *mut JSContext, string: *mut JSString, ascii: *const c_char, equal: *mut bool) -> bool {
    *equal = string_cell(string).text().as_bytes() == CStr::from_ptr(ascii).to_bytes();
    true
}

pub unsafe fn EncodeStringToUTF8(_cx: *mut JSContext, string: JS::HandleString, callback: EncodedStringCallback) {
    let text = string_cell(*string).text();
    // Units without a partner become U+FFFD.
    let mut bytes = if text.is_ascii() {
        text.as_bytes().to_vec()
    } else {
        String::from_utf16_lossy(string_cell(*string).units()).into_bytes()
    };
    bytes.push(0);
    callback(bytes.as_ptr() as *const c_char);
}

pub unsafe fn JS_StringToId(cx: *mut JSContext, string: JS::HandleString, id: JS::MutableHandleId) -> bool {
    *id.ptr = (*Cx::of(cx).0).cells.string_id(string_cell(*string).text());
    true
}

pub unsafe fn RUST_INTERNED_STRING_TO_JSID(cx: *mut JSContext, string: *mut JSString, id: JS::MutableHandleId) {
    *id.ptr = (*Cx::of(cx).0).cells.string_id(string_cell(string).text());
}

pub unsafe fn RUST_SYMBOL_TO_JSID(symbol: *mut JS::Symbol, id: JS::MutableHandleId) {
    *id.ptr = crate::jsid::SymbolId(symbol);
}

pub unsafe fn RUST_JSID_IS_VOID(id: JS::HandleId) -> bool {
    id.is_void()
}

pub unsafe fn RUST_JSID_IS_INT(id: JS::HandleId) -> bool {
    id.is_int()
}

pub unsafe fn RUST_JSID_TO_INT(id: JS::HandleId) -> i32 {
    id.to_int()
}

pub unsafe fn RUST_JSID_IS_STRING(id: JS::HandleId) -> bool {
    id.is_string()
}

pub unsafe fn RUST_JSID_TO_STRING(id: JS::HandleId) -> *mut JSString {
    id.to_string()
}

pub unsafe fn JS_IndexToId(cx: *mut JSContext, index: u32, id: JS::MutableHandleId) -> bool {
    *id.ptr = (*Cx::of(cx).0).cells.string_id(&index.to_string());
    true
}

pub unsafe fn int_to_jsid(int: i32, id: JS::MutableHandleId) {
    *id.ptr = crate::jsid::IntId(int);
}

pub unsafe fn JS_IdToValue(_cx: *mut JSContext, id: jsid, value: JS::MutableHandle<JS::Value>) -> bool {
    *value.ptr = if id.is_int() {
        Int32Value(id.to_int())
    } else if id.is_symbol() {
        SymbolValue(&*id.to_symbol())
    } else {
        StringValue(&*id.to_string())
    };
    true
}

/// The symbol `Symbol.<name>` for its code.
pub(super) unsafe fn well_known(cx: Cx, code: usize) -> Value {
    const NAMES: [&str; 15] = [
        "isConcatSpreadable",
        "iterator",
        "match",
        "replace",
        "search",
        "species",
        "hasInstance",
        "split",
        "toPrimitive",
        "toStringTag",
        "unscopables",
        "asyncIterator",
        "matchAll",
        "dispose",
        "asyncDispose",
    ];
    cx.with(|ctx| ctx.well_known_symbol(NAMES[code])).expect("the engine has the well-known symbols")
}

pub unsafe fn GetWellKnownSymbol(cx: *mut JSContext, which: JS::SymbolCode) -> *mut JS::Symbol {
    let cx = Cx::of(cx);
    let symbol = well_known(cx, which as usize);
    (*cx.0).cells.symbol(&symbol)
}

pub unsafe fn GetSymbolDescription(cx: *mut JSContext, symbol: JS::Handle<*mut JS::Symbol>) -> *mut JSString {
    match &(*(*symbol as *const ValueCell)).value {
        Value::Sym(data) => match &data.description {
            Some(text) => (*Cx::of(cx).0).cells.string(Value::str(&**text)),
            None => std::ptr::null_mut(),
        },
        _ => unreachable!("a symbol cell holds a symbol"),
    }
}

/// The index that a string of `length` characters spells, if it is an array index.
unsafe fn array_index(units: &[u16], index: *mut u32) -> bool {
    let text: Option<String> = units.iter().map(|u| u8::try_from(*u).ok().map(|b| b as char)).collect();
    match text.and_then(|text| lumen_js::embed::array_index(&text)) {
        Some(found) => {
            *index = found;
            true
        }
        None => false,
    }
}

pub unsafe fn StringIsArrayIndex(string: *const crate::jsapi::JSLinearString, index: *mut u32) -> bool {
    match lumen_js::embed::array_index(string_cell(string as *mut JSString).text()) {
        Some(found) => {
            *index = found;
            true
        }
        None => false,
    }
}

pub unsafe fn StringIsArrayIndex1(units: *const u16, length: u32, index: *mut u32) -> bool {
    length != 0 && array_index(std::slice::from_raw_parts(units, length as usize), index)
}

/// The Latin-1 bytes of as many characters as fit into the buffer.
pub unsafe fn JS_EncodeStringToBuffer(
    _cx: *mut JSContext,
    string: *mut JSString,
    buffer: *mut c_char,
    length: usize,
) -> bool {
    for (at, unit) in string_cell(string).units().iter().take(length).enumerate() {
        *buffer.add(at) = *unit as c_char;
    }
    true
}

/// Every string is linear here: the engine has no parts to join.
pub unsafe fn AtomToLinearString(atom: *mut crate::jsapi::JSAtom) -> *mut JSLinearString {
    atom as *mut JSLinearString
}

pub unsafe fn GetLinearStringLength(string: *mut JSLinearString) -> usize {
    JS_GetStringLength(string as *mut JSString)
}

pub unsafe fn GetLinearStringCharAt(string: *mut JSLinearString, index: usize) -> u16 {
    let cell = string_cell(string as *mut JSString);
    if cell.is_narrow() { cell.text().as_bytes()[index] as u16 } else { cell.units()[index] }
}

// Strings whose characters Servo owns. The engine keeps its own copy, so Servo may free them as
// soon as the string is made.

pub unsafe fn CreateJSExternalStringCallbacks(
    traps: *const JSExternalStringCallbacksTraps,
    data: *mut c_void,
) -> *mut JSExternalStringCallbacks {
    let callbacks = RustJSExternalStringCallbacks {
        vtable_: std::ptr::null(),
        mTraps: std::ptr::read(traps),
        privateData: data,
    };
    Box::into_raw(Box::new(callbacks)) as *mut JSExternalStringCallbacks
}

pub unsafe fn JS_NewExternalStringLatin1(
    cx: *mut JSContext,
    chars: *const JS::Latin1Char,
    length: usize,
    callbacks: *const JSExternalStringCallbacks,
) -> *mut JSString {
    let string = JS_NewStringCopyN(cx, chars as *const c_char, length);
    let callbacks = callbacks as *const RustJSExternalStringCallbacks;
    if let Some(finalize) = (*callbacks).mTraps.latin1Finalize {
        finalize((*callbacks).privateData, chars as *mut JS::Latin1Char);
    }
    string
}

pub unsafe fn JS_NewExternalUCString(
    cx: *mut JSContext,
    chars: *const u16,
    length: usize,
    callbacks: *const JSExternalStringCallbacks,
) -> *mut JSString {
    let text = super::builtins::wide_text(chars, length);
    Cx::of(cx).safe_point();
    let string = (*Cx::of(cx).0).cells.string(Value::from_string(text));
    let callbacks = callbacks as *const RustJSExternalStringCallbacks;
    if let Some(finalize) = (*callbacks).mTraps.utf16Finalize {
        finalize((*callbacks).privateData, chars as *mut u16);
    }
    string
}
