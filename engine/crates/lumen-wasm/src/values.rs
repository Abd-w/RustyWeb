//! ToJSValue and ToWebAssemblyValue.

use std::rc::Rc;

use lumen_js::embed::{from_units, Ctx, Value};
use wasmtime::{
    AnyRef, AsContextMut, ExnRef, ExnRefPre, ExnType, ExternRef, Func, HeapType, OwnedRooted, RefType, Rooted, Tag, Val, ValType, I31,
};

use crate::api::GcObject;
use crate::link;
use crate::machine::{function_of, Kind, Machine};

/// A value between scripts and WebAssembly. Wasmtime's own references are only good inside a scope,
/// and scripts run outside of those.
pub(crate) enum Held {
    /// A number, a function or null.
    Plain(Val),
    /// An `externref` with a script's value.
    Extern(Value),
    /// A WebAssembly object, or a script's value that is an `anyref`.
    Any(OwnedRooted<AnyRef>),
    AnyExtern(Value),
    Exception(OwnedRooted<ExnRef>),
}

/// Whether scripts can neither give nor get values of this type.
pub(crate) fn is_hidden(ty: &ValType) -> bool {
    match ty {
        ValType::V128 => true,
        ValType::Ref(ty) => matches!(ty.heap_type(), HeapType::Exn | HeapType::NoExn),
        _ => false,
    }
}

pub(crate) fn hidden_error(ctx: &Ctx) -> Value {
    ctx.make_error("TypeError", "WebAssembly values of type v128 and exnref cannot pass to or from JavaScript")
}

impl Held {
    /// Take `value` out of its scope.
    pub(crate) fn take(mut store: impl AsContextMut, machine: &Machine, value: &Val) -> wasmtime::Result<Held> {
        Ok(match value {
            Val::ExternRef(Some(reference)) => {
                let reference = reference.to_rooted(&mut store)?;
                match machine.extern_value(&store, &reference) {
                    Some(value) => Held::Extern(value),
                    None => {
                        let reference = AnyRef::convert_extern(&mut store, reference)?;
                        Held::Any(reference.to_owned_rooted(&mut store)?)
                    }
                }
            }
            Val::AnyRef(Some(reference)) => {
                let reference = reference.to_rooted(&mut store)?;
                if let Some(number) = reference.as_i31(&store)? {
                    return Ok(Held::Plain(Val::I32(number.get_i32())));
                }
                if !reference.is_struct(&store)? && !reference.is_array(&store)? {
                    let outside = ExternRef::convert_any(&mut store, reference)?;
                    if let Some(value) = machine.extern_value(&store, &outside) {
                        return Ok(Held::Extern(value));
                    }
                }
                Held::Any(reference.to_owned_rooted(&mut store)?)
            }
            Val::ExnRef(Some(reference)) => Held::Exception(reference.to_rooted(&mut store)?.to_owned_rooted(&mut store)?),
            Val::ExternRef(None) | Val::AnyRef(None) | Val::ExnRef(None) | Val::ContRef(_) => Held::Plain(Val::FuncRef(None)),
            value => Held::Plain(*value),
        })
    }

    /// ToJSValue.
    pub(crate) fn to_js(self, ctx: &mut Ctx, machine: &Rc<Machine>) -> Result<Value, Value> {
        Ok(match self {
            Held::Plain(Val::I32(number)) => Value::Num(f64::from(number)),
            Held::Plain(Val::I64(number)) => Value::bigint_from_i64(number),
            Held::Plain(Val::F32(bits)) => Value::Num(number(f64::from(f32::from_bits(bits)))),
            Held::Plain(Val::F64(bits)) => Value::Num(number(f64::from_bits(bits))),
            Held::Plain(Val::FuncRef(Some(function))) => return link::function_object(ctx, machine, function, None),
            Held::Plain(Val::V128(_)) | Held::Exception(_) => return Err(hidden_error(ctx)),
            Held::Plain(_) => Value::Null,
            Held::Extern(value) | Held::AnyExtern(value) => value,
            Held::Any(reference) => return gc_object(ctx, machine, reference),
        })
    }

    /// ToWebAssemblyValue.
    pub(crate) fn from_js(ctx: &mut Ctx, machine: &Rc<Machine>, value: &Value, ty: &ValType) -> Result<Held, Value> {
        Ok(Held::Plain(match ty {
            ValType::I32 => Val::I32(match value {
                Value::Num(number) if f64::from(*number as i32) == *number => *number as i32,
                value => to_int32(ctx.coerce_number(value)?),
            }),
            ValType::I64 => Val::I64(ctx.coerce_bigint(value)?.bigint_as_i64().unwrap_or(0)),
            ValType::F32 => Val::F32((ctx.coerce_number(value)? as f32).to_bits()),
            ValType::F64 => Val::F64(ctx.coerce_number(value)?.to_bits()),
            ValType::V128 => return Err(hidden_error(ctx)),
            ValType::Ref(ty) => return reference_from_js(ctx, machine, value, ty),
        }))
    }

    /// The value for WebAssembly to use, in the current scope.
    pub(crate) fn place(self, mut store: impl AsContextMut, machine: &Machine, ty: &ValType) -> wasmtime::Result<Val> {
        Ok(match self {
            Held::Plain(Val::FuncRef(None)) => match ty {
                ValType::Ref(ty) => Val::null_ref(ty.heap_type()),
                _ => Val::FuncRef(None),
            },
            Held::Plain(value) => value,
            Held::Extern(value) => machine.extern_ref(&mut store, value)?.into(),
            Held::AnyExtern(value) => {
                let reference = machine.extern_ref(&mut store, value)?;
                AnyRef::convert_extern(&mut store, reference)?.into()
            }
            Held::Any(reference) => {
                let reference = reference.to_rooted(&mut store);
                match ty {
                    ValType::Ref(ty) if ty.heap_type().is_extern() => ExternRef::convert_any(&mut store, reference)?.into(),
                    _ => reference.into(),
                }
            }
            Held::Exception(reference) => reference.to_rooted(&mut store).into(),
        })
    }
}

/// Scripts see one NaN.
fn number(value: f64) -> f64 {
    if value.is_nan() {
        f64::NAN
    } else {
        value
    }
}

/// The engine's own form of `text`, which can also hold half of a surrogate pair.
pub(crate) fn name(text: &str) -> String {
    // Only characters that start with this byte differ.
    if text.as_bytes().contains(&0xf4) {
        from_units(&text.encode_utf16().collect::<Vec<u16>>())
    } else {
        text.to_owned()
    }
}

/// ToInt32 of a number.
fn to_int32(value: f64) -> i32 {
    if !value.is_finite() {
        return 0;
    }
    value.trunc().rem_euclid(4_294_967_296.0) as u32 as i32
}

fn reference_from_js(ctx: &mut Ctx, machine: &Rc<Machine>, value: &Value, ty: &RefType) -> Result<Held, Value> {
    let heap = ty.heap_type();
    if matches!(heap, HeapType::Exn | HeapType::NoExn) {
        return Err(hidden_error(ctx));
    }
    if matches!(value, Value::Null) && ty.is_nullable() {
        return Ok(Held::Plain(Val::FuncRef(None)));
    }
    machine.check_thread(ctx)?;
    let wrong = |ctx: &Ctx| Err(ctx.make_error("TypeError", format!("the value is not of the WebAssembly type {ty}")));
    match heap {
        HeapType::Extern if !matches!(value, Value::Null) => Ok(match gc_reference(ctx, machine, value) {
            Some(reference) => Held::Any(reference),
            None => Held::Extern(value.clone()),
        }),
        HeapType::Func | HeapType::ConcreteFunc(_) => match function_of(ctx, value) {
            Some((of, function)) if Rc::ptr_eq(&of, machine) && machine.with(|store| function.matches_heap(&store, heap)) => {
                Ok(Held::Plain(Val::FuncRef(Some(function))))
            }
            _ => wrong(ctx),
        },
        HeapType::Extern | HeapType::NoExtern | HeapType::NoFunc | HeapType::Cont | HeapType::NoCont | HeapType::ConcreteCont(_) => wrong(ctx),
        heap => {
            if matches!(value, Value::Null) {
                return wrong(ctx);
            }
            if let Value::Num(number) = value {
                let small = I31::new_i32(*number as i32).filter(|_| f64::from(*number as i32) == *number && !(*number == 0.0 && number.is_sign_negative()));
                if let Some(small) = small.filter(|_| HeapType::I31.matches(heap)) {
                    return machine
                        .scoped(|mut store| AnyRef::from_i31(&mut store, small).to_owned_rooted(&mut store))
                        .map(Held::Any)
                        .or_else(|_| wrong(ctx));
                }
            }
            if let Some(reference) = gc_reference(ctx, machine, value) {
                let fits = machine.scoped(|mut store| reference.to_rooted(&mut store).matches_ty(&store, heap).unwrap_or(false));
                return if fits { Ok(Held::Any(reference)) } else { wrong(ctx) };
            }
            match heap {
                HeapType::Any => Ok(Held::AnyExtern(value.clone())),
                _ => wrong(ctx),
            }
        }
    }
}

/// Whether a function is of a type; `Func::matches_ty` for any function type.
trait MatchesHeap {
    fn matches_heap(&self, store: impl wasmtime::AsContext, heap: &HeapType) -> bool;
}

impl MatchesHeap for Func {
    fn matches_heap(&self, store: impl wasmtime::AsContext, heap: &HeapType) -> bool {
        match heap {
            HeapType::ConcreteFunc(ty) => self.ty(store).matches(ty),
            _ => true,
        }
    }
}

/// The script object of a WebAssembly struct or array: an identity without properties.
fn gc_object(ctx: &mut Ctx, machine: &Rc<Machine>, reference: OwnedRooted<AnyRef>) -> Result<Value, Value> {
    // An object stays in its place as long as it lives, and it lives as long as the script object.
    let id = machine.scoped(|mut store| reference.to_rooted(&mut store).to_raw(&mut store));
    let id = (0, u64::from(id.map_err(|error| ctx.make_error("RuntimeError", error.to_string()))?));
    if let Some(object) = machine.object(Kind::Struct, id) {
        return Ok(object);
    }
    let object = ctx.new_object_with_proto(&Value::Null);
    ctx.attach_native_data(&object, GcObject { machine: machine.clone(), reference }).map_err(|error| error.to_value(ctx))?;
    machine.set_object(ctx, Kind::Struct, id, &object)?;
    ctx.freeze_native_object(&object);
    Ok(object)
}

fn gc_reference(ctx: &Ctx, machine: &Rc<Machine>, value: &Value) -> Option<OwnedRooted<AnyRef>> {
    let object = ctx.instance_data::<GcObject>(value)?;
    let object = object.borrow();
    Rc::ptr_eq(&object.machine, machine).then(|| object.reference.clone())
}

/// A new exception of `tag`.
pub(crate) fn new_exception(mut store: impl AsContextMut, tag: Tag, fields: &[Val]) -> wasmtime::Result<Rooted<ExnRef>> {
    let ty = ExnType::from_tag_type(&tag.ty(&store))?;
    let allocator = ExnRefPre::new(&mut store, ty);
    ExnRef::new(&mut store, &allocator, &tag, fields)
}
