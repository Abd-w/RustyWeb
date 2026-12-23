//! `wasm:js-string`: functions on JavaScript strings that WebAssembly calls without a script in
//! between, for modules that ask for them.

use lumen_js::embed::{from_units, Ctx, Value};
use wasmtime::{ArrayRef, ArrayType, Caller, ExternRef, FieldType, Func, FuncType, HeapType, Mutability, RefType, Rooted, StorageType, Trap, Val, ValType};

use crate::machine::{engine, Data, Machine, ScriptError};

/// The name that modules import them from.
pub(crate) const MODULE: &str = "wasm:js-string";
/// The name that scripts ask for them with.
pub(crate) const SET: &str = "js-string";

type Text = Option<Rooted<ExternRef>>;
type NewText = wasmtime::Result<Rooted<ExternRef>>;

/// The type of a constant string.
pub(crate) fn constant() -> ValType {
    ValType::Ref(RefType::new(false, HeapType::Extern))
}

/// The type of the function called `name`, if there is one.
pub(crate) fn signature(name: &str) -> Option<FuncType> {
    let text = || ValType::EXTERNREF;
    let units = || {
        let array = ArrayType::new(engine(), FieldType::new(Mutability::Var, StorageType::I16));
        ValType::Ref(RefType::new(true, HeapType::ConcreteArray(array)))
    };
    let number = || ValType::I32;
    let (parameters, result) = match name {
        "test" | "length" => (vec![text()], number()),
        "cast" => (vec![text()], constant()),
        "fromCharCodeArray" => (vec![units(), number(), number()], constant()),
        "intoCharCodeArray" => (vec![text(), units(), number()], number()),
        "fromCharCode" | "fromCodePoint" => (vec![number()], constant()),
        "charCodeAt" | "codePointAt" => (vec![text(), number()], number()),
        "concat" => (vec![text(), text()], constant()),
        "substring" => (vec![text(), number(), number()], constant()),
        "equals" | "compare" => (vec![text(), text()], number()),
        _ => return None,
    };
    Some(FuncType::new(engine(), parameters, [result]))
}

/// The function called `name`.
pub(crate) fn function(machine: &Machine, name: &str) -> Func {
    machine.with(|store| match name {
        "test" => Func::wrap(store, |caller: Caller<'_, Data>, value: Text| {
            let (machine, _) = around(&caller);
            let value = value.and_then(|value| machine.extern_value(&caller, &value));
            i32::from(matches!(value, Some(Value::Str(_))))
        }),
        "length" => Func::wrap(store, |caller: Caller<'_, Data>, value: Text| {
            let text = string(&caller, value)?;
            Ok(length(&caller, &text) as i32)
        }),
        "cast" => Func::wrap(store, |caller: Caller<'_, Data>, value: Text| -> NewText {
            string(&caller, value)?;
            value.ok_or_else(not_a_string)
        }),
        // Rust types cannot name the type of the array, and the type of a function has to be the same.
        "fromCharCodeArray" => Func::new(store, signature(name).expect("a built-in"), |mut caller, arguments, out| {
            let array = array(&mut caller, &arguments[0])?;
            let (start, count) = (arguments[1].unwrap_i32() as u32, arguments[2].unwrap_i32() as u32);
            if !fits(start, count as usize, array.len(&caller)?) {
                return Err(outside());
            }
            let mut units = vec![0; count as usize];
            array.copy_to_u16_slice(&mut caller, start, &mut units)?;
            out[0] = text(&mut caller, Value::from_string(from_units(&units)))?.into();
            Ok(())
        }),
        "intoCharCodeArray" => Func::new(store, signature(name).expect("a built-in"), |mut caller, arguments, out| {
            let value = arguments[0].unwrap_externref().map(|value| value.to_rooted(&mut caller)).transpose()?;
            let text = string(&caller, value)?;
            let array = array(&mut caller, &arguments[1])?;
            let start = arguments[2].unwrap_i32() as u32;
            let units = around(&caller).1.string_units(&text);
            if !fits(start, units.len(), array.len(&caller)?) {
                return Err(outside());
            }
            array.copy_from_u16_slice(&mut caller, start, &units)?;
            out[0] = Val::I32(units.len() as i32);
            Ok(())
        }),
        "fromCharCode" => Func::wrap(store, |mut caller: Caller<'_, Data>, unit: i32| -> NewText {
            let value = around(&caller).1.string_from_unit(unit as u16);
            text(&mut caller, value)
        }),
        "fromCodePoint" => Func::wrap(store, |mut caller: Caller<'_, Data>, point: i32| -> NewText {
            let point = point as u32;
            let value = match (u16::try_from(point), char::from_u32(point)) {
                (Ok(unit), _) => around(&caller).1.string_from_unit(unit),
                (_, Some(point)) => Value::from_string(from_units(point.encode_utf16(&mut [0; 2]))),
                _ => return Err(ScriptError("invalid code point").into()),
            };
            text(&mut caller, value)
        }),
        "charCodeAt" => Func::wrap(store, |caller: Caller<'_, Data>, value: Text, at: i32| {
            let text = string(&caller, value)?;
            let unit = around(&caller).1.string_unit(&text, at as u32 as usize);
            unit.map(i32::from).ok_or_else(outside)
        }),
        "codePointAt" => Func::wrap(store, |caller: Caller<'_, Data>, value: Text, at: i32| {
            let text = string(&caller, value)?;
            let (at, ctx) = (at as u32 as usize, around(&caller).1);
            let first = ctx.string_unit(&text, at).ok_or_else(outside)?;
            if !(0xd800..0xdc00).contains(&first) {
                return Ok(i32::from(first));
            }
            let second = ctx.string_unit(&text, at + 1).filter(|unit| (0xdc00..0xe000).contains(unit));
            let pair = |second| 0x10000 + ((i32::from(first) - 0xd800) << 10) + (i32::from(second) - 0xdc00);
            Ok(second.map_or(i32::from(first), pair))
        }),
        "concat" => Func::wrap(store, |mut caller: Caller<'_, Data>, a: Text, b: Text| -> NewText {
            let parts = [string(&caller, a)?, string(&caller, b)?];
            let whole = around(&caller).1.string_concat(&parts).ok_or(ScriptError("Invalid string length"))?;
            text(&mut caller, whole)
        }),
        "substring" => Func::wrap(store, |mut caller: Caller<'_, Data>, value: Text, start: i32, end: i32| -> NewText {
            let whole = string(&caller, value)?;
            let length = length(&caller, &whole);
            let (start, end) = (start as u32 as usize, (end as u32 as usize).min(length));
            let part = if start < end { around(&caller).1.string_slice(&whole, start, end) } else { Value::str("") };
            text(&mut caller, part)
        }),
        "equals" => Func::wrap(store, |caller: Caller<'_, Data>, a: Text, b: Text| {
            let a = a.map(|a| string(&caller, Some(a))).transpose()?;
            let b = b.map(|b| string(&caller, Some(b))).transpose()?;
            Ok(i32::from(match (a, b) {
                (Some(Value::Str(a)), Some(Value::Str(b))) => a == b,
                (a, b) => a.is_none() && b.is_none(),
            }))
        }),
        "compare" => Func::wrap(store, |caller: Caller<'_, Data>, a: Text, b: Text| {
            let (a, b) = (string(&caller, a)?, string(&caller, b)?);
            Ok(around(&caller).1.string_compare(&a, &b) as i32)
        }),
        _ => unreachable!("the name has a signature"),
    })
}

/// The machine that calls, and its script engine. Do not use the store through this machine.
fn around<'a>(caller: &Caller<'a, Data>) -> (&'a Machine, &'a mut Ctx) {
    caller.data().around()
}

fn length(caller: &Caller<'_, Data>, text: &Value) -> usize {
    around(caller).1.string_length(text)
}

/// The script's string in `value`.
fn string(caller: &Caller<'_, Data>, value: Text) -> wasmtime::Result<Value> {
    let value = value.and_then(|value| around(caller).0.extern_value(caller, &value));
    value.filter(|value| matches!(value, Value::Str(_))).ok_or_else(not_a_string)
}

fn text(caller: &mut Caller<'_, Data>, value: Value) -> NewText {
    around(caller).0.extern_ref(&mut *caller, value)
}

fn array(caller: &mut Caller<'_, Data>, value: &Val) -> wasmtime::Result<Rooted<ArrayRef>> {
    let array = value.unwrap_anyref().ok_or(Trap::NullReference)?;
    array.to_rooted(&mut *caller)?.unwrap_array(&*caller)?.to_rooted(caller)
}

fn fits(start: u32, count: usize, length: u32) -> bool {
    start as usize + count <= length as usize
}

fn not_a_string() -> wasmtime::Error {
    ScriptError("the value is not a string").into()
}

fn outside() -> wasmtime::Error {
    ScriptError("index out of bounds").into()
}
