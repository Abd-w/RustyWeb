//! Reading the imports, making an instance and its exports, and calling exported functions.

use std::rc::Rc;

use lumen_js::embed::{Ctx, Value};
use wasmtime::{Extern, ExternType, Func, Global, Instance, Mutability, RefType, Table, Val, ValType};

use crate::api::{GlobalObject, MemoryObject, TableObject, TagObject};
use crate::binary::{Compiled, Source};
use crate::machine::{function_of, set_function, Failure, Kind, Machine};
use crate::values::{self, Held};

/// The error of a script for a call of WebAssembly that failed.
pub(crate) fn error_of(ctx: &mut Ctx, machine: &Rc<Machine>, failure: Failure, class: &str) -> Value {
    match failure {
        Failure::Script(value) => value,
        Failure::Exception(exception) => match crate::api::exception_object(ctx, machine, exception) {
            Ok(object) | Err(object) => object,
        },
        Failure::StackOverflow => ctx.make_error("RangeError", "Maximum call stack size exceeded"),
        Failure::Trap(message) => ctx.make_error("RuntimeError", message),
        Failure::Other(message) => ctx.make_error(class, message),
    }
}

/// The script object of an exported function; `index` is its number in its module, if known.
pub(crate) fn function_object(ctx: &mut Ctx, machine: &Rc<Machine>, function: Func, index: Option<u32>) -> Result<Value, Value> {
    let (code, instance) = machine.with(|store| function.identity(&store));
    let id = (code as u64, instance as u64);
    if let Some(object) = machine.object(Kind::Function, id) {
        return Ok(object);
    }
    let ty = machine.with(|store| function.ty(&store));
    let parameters: Vec<ValType> = ty.params().collect();
    let results: Vec<ValType> = ty.results().collect();
    let hidden = parameters.iter().chain(&results).any(values::is_hidden);
    let arity = parameters.len();
    let owner = Rc::downgrade(machine);
    let call = move |ctx: &mut Ctx, _this: Value, arguments: &[Value]| {
        if hidden {
            return Err(values::hidden_error(ctx));
        }
        // The function object keeps the machine.
        let Some(machine) = owner.upgrade() else { return Ok(Value::Undefined) };
        if ctx.is_off_driver() {
            let (parameters, results, arguments) = (parameters.clone(), results.len(), arguments.to_vec());
            return ctx.on_driver(move |ctx| call(ctx, &machine, function, &parameters, results, &arguments));
        }
        call(ctx, &machine, function, &parameters, results.len(), arguments)
    };
    let name = index.unwrap_or(0).to_string();
    let object = ctx.new_native_fn(&name, arity, Rc::new(call));
    set_function(ctx, &object, machine, function)?;
    machine.set_object(ctx, Kind::Function, id, &object)?;
    Ok(object)
}

fn call(ctx: &mut Ctx, machine: &Rc<Machine>, function: Func, parameters: &[ValType], results: usize, arguments: &[Value]) -> Result<Value, Value> {
    let mut held = Vec::with_capacity(parameters.len());
    for (at, ty) in parameters.iter().enumerate() {
        held.push(Held::from_js(ctx, machine, arguments.get(at).unwrap_or(&Value::Undefined), ty)?);
    }
    let result = machine.run(ctx, |mut store| {
        let mut arguments = Vec::with_capacity(held.len());
        for (held, ty) in held.into_iter().zip(parameters) {
            arguments.push(held.place(&mut store, machine, ty)?);
        }
        let mut values = vec![Val::I32(0); results];
        function.call(&mut store, &arguments, &mut values)?;
        values.iter().map(|value| Held::take(&mut store, machine, value)).collect::<wasmtime::Result<Vec<Held>>>()
    });
    let mut values = result.map_err(|failure| error_of(ctx, machine, failure, "RuntimeError"))?;
    match values.len() {
        0 => Ok(Value::Undefined),
        1 => values.remove(0).to_js(ctx, machine),
        _ => {
            let values = values.into_iter().map(|value| value.to_js(ctx, machine)).collect::<Result<Vec<Value>, Value>>()?;
            Ok(ctx.make_array(values))
        }
    }
}

/// The one script object of each thing that a script can get at.
pub(crate) fn extern_object(ctx: &mut Ctx, machine: &Rc<Machine>, thing: Extern, index: Option<u32>) -> Result<Value, Value> {
    let (kind, id) = match &thing {
        Extern::Func(function) => return function_object(ctx, machine, *function, index),
        Extern::Memory(memory) => (Kind::Memory, (0, memory.debug_index_in_store())),
        Extern::Table(table) => (Kind::Table, (0, table.debug_index_in_store())),
        Extern::Global(global) => (Kind::Global, (0, global.debug_index_in_store())),
        Extern::Tag(tag) => (Kind::Tag, (0, tag.debug_index_in_store())),
        _ => return Err(ctx.make_error("TypeError", "WebAssembly memories that threads share are not supported")),
    };
    if let Some(object) = machine.object(kind, id) {
        return Ok(object);
    }
    let owner = machine.clone();
    let object = match thing {
        Extern::Memory(memory) => ctx.new_instance(MemoryObject { machine: owner, memory }),
        Extern::Table(table) => ctx.new_instance(TableObject { machine: owner, table }),
        Extern::Global(global) => ctx.new_instance(GlobalObject { machine: owner, global }),
        Extern::Tag(tag) => ctx.new_instance(TagObject { machine: owner, tag }),
        _ => unreachable!("answered above"),
    };
    machine.set_object(ctx, kind, id, &object)?;
    Ok(object)
}

pub(crate) fn is_object(value: &Value) -> bool {
    matches!(value, Value::Obj(_))
}

/// "Read the imports": what the module gets, all checked before it starts.
pub(crate) fn read_imports(ctx: &mut Ctx, machine: &Rc<Machine>, compiled: &Compiled, imports: &Value) -> Result<Vec<Extern>, Value> {
    let wanted: Vec<_> = compiled.imports().collect();
    if wanted.iter().any(|(_, source)| matches!(source, Source::Script)) && !is_object(imports) {
        return Err(ctx.make_error("TypeError", "the module has imports, so the import object must be an object"));
    }
    let mut found = Vec::with_capacity(wanted.len());
    for ((module, name, ty), source) in wanted {
        let value = match source {
            Source::Script => {
                let namespace = ctx.member_get(imports, &module)?;
                if !is_object(&namespace) {
                    return Err(ctx.make_error("TypeError", format!("import \"{module}\" is not an object")));
                }
                ctx.member_get(&namespace, &name)?
            }
            Source::Builtin => {
                found.push(machine.string_function(&name).into());
                continue;
            }
            Source::Constant => Value::str(&name),
        };
        let wrong = |ctx: &Ctx, what: &str| Err(ctx.make_error("LinkError", format!("import \"{module}\" \"{name}\" {what}")));
        found.push(match ty {
            ExternType::Func(ty) => {
                if !value.is_callable() {
                    return wrong(ctx, "is not a function");
                }
                match function_of(ctx, &value) {
                    Some((of, function)) if Rc::ptr_eq(&of, machine) => {
                        if !machine.with(|store| function.ty(&store).matches(&ty)) {
                            return wrong(ctx, "is a WebAssembly function of another type");
                        }
                        function.into()
                    }
                    _ => machine.import(ctx, value, ty).into(),
                }
            }
            ExternType::Memory(_) => match own(ctx, machine, &value, |object: &MemoryObject| (&object.machine, object.memory)) {
                Some(memory) => memory.into(),
                None => return wrong(ctx, "is not a WebAssembly.Memory of this page"),
            },
            ExternType::Table(_) => match own(ctx, machine, &value, |object: &TableObject| (&object.machine, object.table)) {
                Some(table) => table.into(),
                None => return wrong(ctx, "is not a WebAssembly.Table of this page"),
            },
            ExternType::Tag(_) => match own(ctx, machine, &value, |object: &TagObject| (&object.machine, object.tag)) {
                Some(tag) => tag.into(),
                None => return wrong(ctx, "is not a WebAssembly.Tag of this page"),
            },
            ExternType::Global(ty) => {
                if let Some(global) = own(ctx, machine, &value, |object: &GlobalObject| (&object.machine, object.global)) {
                    found.push(global.into());
                    continue;
                }
                let fits = match ty.content() {
                    ValType::I64 => matches!(value, Value::BigInt(_)),
                    ValType::I32 | ValType::F32 | ValType::F64 => matches!(value, Value::Num(_)),
                    ValType::V128 => false,
                    ValType::Ref(_) => true,
                };
                if !fits || ty.mutability() == Mutability::Var {
                    return wrong(ctx, "is not a value or WebAssembly.Global for the module's global");
                }
                let Ok(held) = Held::from_js(ctx, machine, &value, ty.content()) else {
                    return wrong(ctx, "is not a value for the module's global");
                };
                let global = machine.scoped(|mut store| {
                    let value = held.place(&mut store, machine, ty.content())?;
                    Global::new(&mut store, ty, value)
                });
                match global {
                    Ok(global) => global.into(),
                    Err(error) => return wrong(ctx, &error.to_string()),
                }
            }
        });
    }
    Ok(found)
}

/// What `value` stands for, if it is a `T` of this machine.
pub(crate) fn own<T: lumen_bind::Class, R>(
    ctx: &Ctx,
    machine: &Rc<Machine>,
    value: &Value,
    read: impl for<'a> Fn(&'a T) -> (&'a Rc<Machine>, R),
) -> Option<R> {
    let object = ctx.instance_data::<T>(value)?;
    let object = object.borrow();
    let (of, thing) = read(&object);
    Rc::ptr_eq(of, machine).then_some(thing)
}

/// Make an instance, run its start function, and return its `exports` object.
pub(crate) fn instantiate(ctx: &mut Ctx, machine: &Rc<Machine>, compiled: &Compiled, imports: &[Extern]) -> Result<Value, Value> {
    if ctx.is_off_driver() {
        let (machine, compiled, imports) = (machine.clone(), compiled.clone(), imports.to_vec());
        return ctx.on_driver(move |ctx| instantiate(ctx, &machine, &compiled, &imports));
    }
    let made = machine.run(ctx, |store| Instance::new(store, &compiled.module, imports));
    let instance = made.map_err(|failure| error_of(ctx, machine, failure, "LinkError"))?;
    let mut functions = compiled.exported_functions().into_iter();
    let exported: Vec<(String, Extern)> =
        machine.with(|mut store| instance.exports(&mut store).map(|export| (values::name(export.name()), export.into_extern())).collect());
    let exports = ctx.new_object_with_proto(&Value::Null);
    for (name, thing) in exported {
        let index = if matches!(thing, Extern::Func(_)) { functions.next() } else { None };
        let object = extern_object(ctx, machine, thing, index)?;
        ctx.create_data_property(&exports, &name, object)?;
    }
    ctx.freeze_native_object(&exports);
    Ok(exports)
}

/// The value that a table or global starts with if the script gives none.
pub(crate) fn default_value(ty: &ValType) -> Option<Held> {
    match ty {
        ValType::Ref(ty) if ty.heap_type().is_extern() => Some(Held::Extern(Value::Undefined)),
        ValType::Ref(ty) => ty.is_nullable().then_some(Held::Plain(Val::FuncRef(None))),
        ty => ty.default_value().map(Held::Plain),
    }
}

pub(crate) fn element_type(table: &Table, machine: &Machine) -> RefType {
    machine.with(|store| table.ty(&store).element().clone())
}

