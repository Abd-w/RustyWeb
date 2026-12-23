//! The classes and functions of the `WebAssembly` object.

use std::cell::Cell;
use std::rc::Rc;

use lumen_js::embed::{Ctx, JsHost, OpError, OpResult, This, Value};
use wasmtime::{AnyRef, ExnRef, FuncType, GlobalType, MemoryTypeBuilder, Mutability, OwnedRooted, Ref, RefType, TagType, ValType};

use crate::binary::{Compiled, Options, Source};
use crate::host::{self, Host};
use crate::link::{self, default_value, element_type, own};
use crate::machine::{engine, Kind, Machine};
use crate::values::{self, Held};

pub(crate) use api::{ExceptionObject, FunctionHandle, GcObject, GlobalObject, Home, MemoryObject, ModuleObject, TableObject, TagObject};

/// The private slot of an instance's `exports`.
const EXPORTS_SLOT: &str = "#\u{0}wasm_exports";
/// The private slot of an exception's `stack`.
const STACK_SLOT: &str = "#\u{0}wasm_stack";

/// Give the realm its `WebAssembly` object, made when a script first looks at it. All realms have the
/// same host.
pub fn install(ctx: &mut Ctx, host: Rc<dyn Host>) {
    host::set(ctx, host);
    ctx.install_lazy_global_group(
        &["WebAssembly"],
        Rc::new(|ctx, global| {
            if ctx.has_own_property_value(global, &Value::str("WebAssembly"))? {
                return Ok(());
            }
            let namespace = Value::Obj(ctx.new_object());
            Machine::attach(ctx, &namespace)?;
            ctx.install_module::<api::Module>(&namespace)?;
            define(ctx, global, Value::str("WebAssembly"), namespace, true)
        }),
    );
}

/// The module that `value` is.
pub fn module_of(ctx: &Ctx, value: &Value) -> Option<Compiled> {
    ctx.instance_data::<ModuleObject>(value).map(|module| module.borrow().compiled.clone())
}

/// A `WebAssembly.Module` of the current realm.
pub fn module_object(ctx: &mut Ctx, compiled: Compiled) -> Value {
    ctx.new_instance(ModuleObject { compiled })
}

/// Define a property that is not enumerable.
fn define(ctx: &mut Ctx, target: &Value, key: Value, value: Value, writable: bool) -> Result<(), Value> {
    let descriptor = ctx.new_object_with_proto(&Value::Null);
    for (name, value) in [("value", value), ("writable", Value::Bool(writable)), ("configurable", Value::Bool(true))] {
        ctx.member_set(&descriptor, name, value)?;
    }
    ctx.define_property_value(target, key, &descriptor)
}

/// What a constructor returns: the new object, once `finish` is done with it.
struct Made<T> {
    value: T,
    #[allow(clippy::type_complexity)]
    finish: Box<dyn FnOnce(&mut Ctx, &Value) -> Result<(), Value>>,
}

impl<T: lumen_bind::Class> lumen_bind::CtorRet<JsHost, T> for Made<T> {
    fn into_ctor(self, cx: &<JsHost as lumen_bind::Host>::Cx<'_>) -> Result<Value, Value> {
        let object = <JsHost as lumen_bind::Host>::construct(cx, self.value)?;
        <JsHost as lumen_bind::Host>::with_ctx(cx, |ctx: &mut Ctx| (self.finish)(ctx, &object))?;
        Ok(object)
    }
}

/// `value` is the script object of thing `id` from now on.
fn made<T>(machine: Rc<Machine>, kind: Kind, id: u64, value: T) -> Made<T> {
    Made { value, finish: Box::new(move |ctx, object| machine.set_object(ctx, kind, (0, id), object)) }
}

fn type_error(message: impl Into<std::borrow::Cow<'static, str>>) -> OpError {
    OpError::type_error(message)
}

fn range_error(message: impl Into<std::borrow::Cow<'static, str>>) -> OpError {
    OpError::range_error(message)
}

fn failed(error: wasmtime::Error) -> OpError {
    range_error(format!("{error:#}"))
}

fn dictionary(value: &Value) -> OpResult<()> {
    match value {
        Value::Obj(_) => Ok(()),
        _ => Err(type_error("the descriptor is not an object")),
    }
}

/// A dictionary's member; `None` if it has none.
fn member(ctx: &mut Ctx, object: &Value, name: &str) -> OpResult<Option<Value>> {
    let value = ctx.member_get(object, name).map_err(OpError::thrown)?;
    Ok(if matches!(value, Value::Undefined) { None } else { Some(value) })
}

fn string(ctx: &mut Ctx, value: &Value) -> OpResult<Rc<str>> {
    ctx.coerce_string(value).map_err(OpError::thrown)
}

/// Whether addresses are 64-bit numbers, from a descriptor's `address`.
fn is_64(ctx: &mut Ctx, descriptor: &Value) -> OpResult<bool> {
    match member(ctx, descriptor, "address")? {
        None => Ok(false),
        Some(value) => match &*string(ctx, &value)? {
            "i32" => Ok(false),
            "i64" => Ok(true),
            _ => Err(type_error("an address type is \"i32\" or \"i64\"")),
        },
    }
}

/// AddressValueToU64.
fn address(ctx: &mut Ctx, value: &Value, is_64: bool) -> OpResult<u64> {
    let outside = || type_error("the number is outside of the range of addresses");
    if is_64 {
        let value = ctx.coerce_bigint(value).map_err(OpError::thrown)?;
        return match value.bigint_words() {
            Some((_, [])) => Ok(0),
            Some((false, [word, rest @ ..])) if rest.iter().all(|&word| word == 0) => Ok(*word),
            _ => Err(outside()),
        };
    }
    let number = ctx.coerce_number(value).map_err(OpError::thrown)?;
    let whole = number.trunc();
    if number.is_finite() && (0.0..=f64::from(u32::MAX)).contains(&whole) {
        Ok(whole as u64)
    } else {
        Err(outside())
    }
}

/// U64ToAddressValue.
fn from_address(value: u64, is_64: bool) -> Value {
    if is_64 {
        Value::bigint_from_u64(value)
    } else {
        Value::Num(value as f64)
    }
}

/// `initial` and `maximum` of a descriptor.
fn limits(ctx: &mut Ctx, descriptor: &Value, is_64: bool) -> OpResult<(u64, Option<u64>)> {
    let initial = member(ctx, descriptor, "initial")?.ok_or_else(|| type_error("the descriptor has no initial size"))?;
    let initial = address(ctx, &initial, is_64)?;
    let maximum = member(ctx, descriptor, "maximum")?;
    let maximum = maximum.map(|maximum| address(ctx, &maximum, is_64)).transpose()?;
    Ok((initial, maximum))
}

fn check_limits(initial: u64, maximum: Option<u64>) -> OpResult<()> {
    if maximum.is_some_and(|maximum| maximum < initial) {
        return Err(range_error("the maximum size is smaller than the initial size"));
    }
    Ok(())
}

/// A value type by the name that scripts use.
fn value_type(ctx: &mut Ctx, value: &Value) -> OpResult<ValType> {
    Ok(match &*string(ctx, value)? {
        "i32" => ValType::I32,
        "i64" => ValType::I64,
        "f32" => ValType::F32,
        "f64" => ValType::F64,
        "v128" => ValType::V128,
        "externref" => ValType::EXTERNREF,
        "anyfunc" => ValType::FUNCREF,
        name => return Err(type_error(format!("\"{name}\" is not a WebAssembly value type"))),
    })
}

/// The page's policy can forbid WebAssembly.
fn check_policy(ctx: &mut Ctx) -> OpResult<()> {
    if host::get(ctx).allows(ctx).map_err(OpError::thrown)? {
        return Ok(());
    }
    Err(OpError::thrown(ctx.make_error("CompileError", "the page's Content Security Policy does not allow WebAssembly")))
}

/// The options that a script gives with a module.
fn options(ctx: &mut Ctx, value: &Value) -> OpResult<Options> {
    match value {
        Value::Undefined | Value::Null => return Ok(Options::default()),
        Value::Obj(_) => {}
        _ => return Err(type_error("the options are not an object")),
    }
    let mut options = Options::default();
    if let Some(sets) = member(ctx, value, "builtins")? {
        if !matches!(sets, Value::Obj(_)) {
            return Err(type_error("the option builtins is not a list"));
        }
        for set in ctx.iterable_to_list(&sets, 1000)? {
            options.builtins.push(string(ctx, &set)?.to_string());
        }
    }
    options.string_constants = match member(ctx, value, "importedStringConstants")? {
        None | Some(Value::Null) => None,
        Some(name) => Some(string(ctx, &name)?.to_string()),
    };
    Ok(options)
}

fn compile(ctx: &mut Ctx, source: &Value, options: &Options) -> OpResult<Compiled> {
    check_policy(ctx)?;
    let compiled = ctx.with_buffer_source_bytes(source, |bytes| Compiled::new(bytes, options)).ok_or_else(|| type_error("the module is not a buffer of bytes"))?;
    compiled.map_err(|message| OpError::thrown(ctx.make_error("CompileError", message)))
}

fn import_object(imports: &Value) -> OpResult<()> {
    match imports {
        Value::Undefined | Value::Obj(_) => Ok(()),
        _ => Err(type_error("the import object is not an object")),
    }
}

fn instance(ctx: &mut Ctx, machine: &Rc<Machine>, compiled: &Compiled, imports: &[wasmtime::Extern]) -> Result<Value, Value> {
    let exports = link::instantiate(ctx, machine, compiled, imports)?;
    let instance = ctx.new_instance(api::InstanceObject);
    ctx.define_native_private_value_slot(&instance, EXPORTS_SLOT, exports)?;
    Ok(instance)
}

type Finish = Box<dyn FnOnce(&mut Ctx, Compiled) -> Result<Value, Value>>;

/// Settle `promise` as `result` says.
fn settle(ctx: &mut Ctx, promise: &Value, result: Result<Value, Value>) {
    match result {
        Ok(value) => ctx.resolve_promise_value(promise, value),
        Err(error) => ctx.reject_promise_value(promise, error),
    }
}

fn promise_of(ctx: &mut Ctx, start: impl FnOnce(&mut Ctx, &Value) -> OpResult<()>) -> Value {
    let promise = ctx.new_pending_promise();
    if let Err(error) = start(ctx, &promise) {
        let error = error.to_value(ctx);
        ctx.reject_promise_value(&promise, error);
    }
    promise
}

/// Compile `bytes` while the script goes on, and settle `promise` with what `finish` makes of it.
fn compile_later(ctx: &mut Ctx, bytes: Vec<u8>, options: Options, promise: &Value, finish: Finish) {
    let promise = promise.clone();
    let done = move |ctx: &mut Ctx, compiled: Result<Compiled, String>| {
        let result = match compiled {
            Ok(compiled) => finish(ctx, compiled),
            Err(message) => Err(ctx.make_error("CompileError", message)),
        };
        settle(ctx, &promise, result);
    };
    host::get(ctx).compile(ctx, bytes, options, Box::new(done));
}

/// [`compile_later`] with a script's buffer.
fn compile_buffer(ctx: &mut Ctx, source: &Value, options: Options, promise: &Value, finish: Finish) -> OpResult<()> {
    check_policy(ctx)?;
    let bytes = ctx.with_buffer_source_bytes(source, <[u8]>::to_vec).ok_or_else(|| type_error("the module is not a buffer of bytes"))?;
    compile_later(ctx, bytes, options, promise, finish);
    Ok(())
}

/// [`compile_later`] with the body of a `Response`, or of what a promise gives.
fn compile_response(ctx: &mut Ctx, source: Value, options: Options, promise: &Value, finish: Finish) -> OpResult<()> {
    check_policy(ctx)?;
    let source = ctx.promise_resolved_with(source).map_err(OpError::thrown)?;
    let finish = Cell::new(Some((finish, options)));
    let of_response = promise.clone();
    let arrived = move |ctx: &mut Ctx, _: Value, arguments: &[Value]| {
        let (Some(response), Some((finish, options))) = (arguments.first(), finish.take()) else { return Ok(Value::Undefined) };
        let promise = of_response.clone();
        let read = Box::new(move |ctx: &mut Ctx, bytes: Result<Vec<u8>, Value>| match bytes {
            Ok(bytes) => compile_later(ctx, bytes, options, &promise, finish),
            Err(error) => ctx.reject_promise_value(&promise, error),
        });
        if let Err(error) = host::get(ctx).read(ctx, response, read) {
            ctx.reject_promise_value(&of_response, error);
        }
        Ok(Value::Undefined)
    };
    let of_failure = promise.clone();
    let failed = move |ctx: &mut Ctx, _: Value, arguments: &[Value]| {
        ctx.reject_promise_value(&of_failure, arguments.first().cloned().unwrap_or(Value::Undefined));
        Ok(Value::Undefined)
    };
    let arrived = ctx.new_native_fn("", 1, Rc::new(arrived));
    let failed = ctx.new_native_fn("", 1, Rc::new(failed));
    ctx.promise_then_value(&source, arrived, failed);
    Ok(())
}

fn finish_module() -> Finish {
    Box::new(|ctx, compiled| Ok(module_object(ctx, compiled)))
}

fn finish_instance(imports: Value) -> Finish {
    Box::new(move |ctx, compiled| {
        let machine = Machine::current(ctx);
        let imports = link::read_imports(ctx, &machine, &compiled, &imports)?;
        let instance = instance(ctx, &machine, &compiled, &imports)?;
        let module = module_object(ctx, compiled);
        Ok(ctx.plain_object(&[("module", module), ("instance", instance)]))
    })
}

/// The arguments of the functions that give a promise, which rejects for wrong ones too.
fn argument(arguments: &[Value], at: usize) -> Value {
    arguments.get(at).cloned().unwrap_or(Value::Undefined)
}

/// The exception that `value` stands for: scripts can catch it and throw it again.
pub(crate) fn exception_of(ctx: &Ctx, machine: &Rc<Machine>, value: &Value) -> Option<OwnedRooted<ExnRef>> {
    own(ctx, machine, value, |object: &ExceptionObject| (&object.machine, object.exception.clone()))
}

/// The script object of an exception that left WebAssembly.
pub(crate) fn exception_object(ctx: &mut Ctx, machine: &Rc<Machine>, exception: OwnedRooted<ExnRef>) -> Result<Value, Value> {
    // It stays in its place as long as the script object keeps it.
    let id = machine.scoped(|mut store| exception.to_rooted(&mut store).to_raw(&mut store));
    let id = (0, u64::from(id.map_err(|error| ctx.make_error("RuntimeError", error.to_string()))?));
    if let Some(object) = machine.object(Kind::Exception, id) {
        return Ok(object);
    }
    let object = ctx.new_instance(ExceptionObject { machine: machine.clone(), exception });
    machine.set_object(ctx, Kind::Exception, id, &object)?;
    Ok(object)
}

/// A value as a table's element.
fn element(ctx: &mut Ctx, machine: &Rc<Machine>, ty: &RefType, value: Option<&Value>) -> OpResult<Held> {
    let ty = ValType::Ref(ty.clone());
    match value {
        Some(value) => Held::from_js(ctx, machine, value, &ty).map_err(OpError::thrown),
        None => default_value(&ty).ok_or_else(|| type_error("the table's type has no default value")),
    }
}

/// Use `held` as an element of type `ty`.
fn with_element<R>(machine: &Rc<Machine>, ty: &RefType, held: Held, f: impl FnOnce(wasmtime::StoreContextMut<'_, crate::machine::Data>, Ref) -> wasmtime::Result<R>) -> wasmtime::Result<R> {
    machine.scoped(|mut store| {
        let value = held.place(&mut store, machine, &ValType::Ref(ty.clone()))?;
        let value = value.ref_().ok_or_else(|| wasmtime::Error::msg("not a reference"))?;
        f(store, value)
    })
}

fn error_class(ctx: &mut Ctx, namespace: &Value, name: &'static str, construct: lumen_js::embed::NativeFn) -> OpResult<()> {
    let class = ctx.new_error_class(name, construct);
    define(ctx, namespace, Value::str(name), class, true).map_err(OpError::thrown)
}

#[lumen_bind::module(name = "WebAssembly")]
pub(crate) mod api {
    use super::*;

    /// What the scripts' objects of one machine keep together; the collector sees through it.
    #[class(name = "WebAssemblyHome")]
    pub struct Home {
        pub(crate) machine: Rc<Machine>,
        /// The functions that WebAssembly imports.
        pub(crate) functions: Vec<Value>,
        /// The values that WebAssembly has as `externref`.
        pub(crate) externs: Vec<Option<Value>>,
        /// Each memory's `buffer`, which stays the same until the memory grows.
        pub(crate) buffers: Vec<Value>,
    }

    /// The function of an exported function's object.
    #[class(name = "WebAssemblyFunction")]
    pub struct FunctionHandle {
        pub(crate) machine: Rc<Machine>,
        pub(crate) function: wasmtime::Func,
    }

    /// A struct or array.
    #[class(name = "WebAssemblyObject")]
    pub struct GcObject {
        pub(crate) machine: Rc<Machine>,
        pub(crate) reference: OwnedRooted<AnyRef>,
    }

    #[class(name = "Module", hint(js(webidl, invalid_this)))]
    pub struct ModuleObject {
        pub(crate) compiled: Compiled,
    }

    #[class(name = "Instance", hint(js(webidl, invalid_this)))]
    pub struct InstanceObject;

    #[class(name = "Memory", hint(js(webidl, invalid_this)))]
    pub struct MemoryObject {
        pub(crate) machine: Rc<Machine>,
        pub(crate) memory: wasmtime::Memory,
    }

    #[class(name = "Table", hint(js(webidl, invalid_this)))]
    pub struct TableObject {
        pub(crate) machine: Rc<Machine>,
        pub(crate) table: wasmtime::Table,
    }

    #[class(name = "Global", hint(js(webidl, invalid_this)))]
    pub struct GlobalObject {
        pub(crate) machine: Rc<Machine>,
        pub(crate) global: wasmtime::Global,
    }

    #[class(name = "Tag", hint(js(webidl, invalid_this)))]
    pub struct TagObject {
        pub(crate) machine: Rc<Machine>,
        pub(crate) tag: wasmtime::Tag,
    }

    #[class(name = "Exception", hint(js(webidl, invalid_this)))]
    pub struct ExceptionObject {
        pub(crate) machine: Rc<Machine>,
        pub(crate) exception: OwnedRooted<ExnRef>,
    }

    #[methods]
    impl Home {}

    #[methods]
    impl FunctionHandle {}

    #[methods]
    impl GcObject {}

    #[methods]
    impl ModuleObject {
        #[constructor]
        fn constructor(ctx: &mut Ctx, bytes: Value, #[default(Value::Undefined)] given: Value) -> OpResult<ModuleObject> {
            let options = options(ctx, &given)?;
            Ok(ModuleObject { compiled: compile(ctx, &bytes, &options)? })
        }

        fn exports(ctx: &mut Ctx, module: &ModuleObject) -> Value {
            let exports = module.compiled.module.exports();
            let list = exports.map(|export| {
                ctx.plain_object(&[("name", Value::from_string(values::name(export.name()))), ("kind", kind_of(&export.ty()))])
            });
            let list = list.collect();
            ctx.make_array(list)
        }

        fn imports(ctx: &mut Ctx, module: &ModuleObject) -> Value {
            let imports = module.compiled.imports().filter(|(_, source)| matches!(source, Source::Script));
            let list = imports.map(|((module, name, ty), _)| {
                ctx.plain_object(&[("module", Value::from_string(module)), ("name", Value::from_string(name)), ("kind", kind_of(&ty))])
            });
            let list = list.collect();
            ctx.make_array(list)
        }

        fn custom_sections(ctx: &mut Ctx, module: &ModuleObject, name: Value) -> OpResult<Value> {
            if matches!(name, Value::Undefined) {
                return Err(type_error("the name of the sections is missing"));
            }
            let name = string(ctx, &name)?;
            let list = module.compiled.custom_sections(&name).into_iter().map(|bytes| ctx.make_array_buffer_from(bytes.to_vec()));
            let list = list.collect();
            Ok(ctx.make_array(list))
        }
    }

    #[methods]
    impl InstanceObject {
        #[constructor]
        fn constructor(ctx: &mut Ctx, module: &ModuleObject, #[default(Value::Undefined)] imports: Value) -> OpResult<Made<InstanceObject>> {
            import_object(&imports)?;
            let machine = Machine::current(ctx);
            let imports = link::read_imports(ctx, &machine, &module.compiled, &imports).map_err(OpError::thrown)?;
            let exports = link::instantiate(ctx, &machine, &module.compiled, &imports).map_err(OpError::thrown)?;
            let finish = move |ctx: &mut Ctx, object: &Value| ctx.define_native_private_value_slot(object, EXPORTS_SLOT, exports);
            Ok(Made { value: InstanceObject, finish: Box::new(finish) })
        }

        #[getter]
        fn exports(this: This<Value>, ctx: &mut Ctx) -> OpResult<Value> {
            ctx.native_private_value_slot(&this, EXPORTS_SLOT).ok_or_else(|| type_error("Illegal invocation"))
        }
    }

    #[methods]
    impl MemoryObject {
        #[constructor]
        fn constructor(ctx: &mut Ctx, descriptor: Value) -> OpResult<Made<MemoryObject>> {
            dictionary(&descriptor)?;
            let is_64 = is_64(ctx, &descriptor)?;
            let (initial, maximum) = limits(ctx, &descriptor, is_64)?;
            let shared = member(ctx, &descriptor, "shared")?.is_some_and(|shared| ctx.to_boolean(&shared));
            check_limits(initial, maximum)?;
            if shared {
                return Err(type_error("WebAssembly memories that threads share are not supported"));
            }
            let pages: u64 = if is_64 { 1 << 48 } else { 1 << 16 };
            if initial > pages || maximum.is_some_and(|maximum| maximum > pages) {
                return Err(range_error("the memory is too large"));
            }
            let ty = MemoryTypeBuilder::new().memory64(is_64).min(initial).max(maximum).build().map_err(failed)?;
            let machine = Machine::current(ctx);
            let memory = machine.with(|store| wasmtime::Memory::new(store, ty)).map_err(failed)?;
            Ok(made(machine.clone(), Kind::Memory, memory.debug_index_in_store(), MemoryObject { machine, memory }))
        }

        #[getter]
        fn buffer(&self, ctx: &mut Ctx) -> Value {
            self.machine.buffer(ctx, self.memory)
        }

        fn grow(&self, ctx: &mut Ctx, delta: Value) -> OpResult<Value> {
            let is_64 = self.machine.with(|store| self.memory.ty(&store).is_64());
            let delta = address(ctx, &delta, is_64)?;
            let before = self.machine.with(|store| self.memory.grow(store, delta)).map_err(failed)?;
            self.machine.detach_buffer(ctx, self.memory);
            Ok(from_address(before, is_64))
        }
    }

    #[methods]
    impl TableObject {
        #[constructor]
        fn constructor(ctx: &mut Ctx, descriptor: Value, #[varargs] value: &[Value]) -> OpResult<Made<TableObject>> {
            dictionary(&descriptor)?;
            // The members in the order of their names.
            let is_64 = is_64(ctx, &descriptor)?;
            let kind = member(ctx, &descriptor, "element")?.ok_or_else(|| type_error("the descriptor has no element type"))?;
            let ty = match &*string(ctx, &kind)? {
                "anyfunc" => RefType::FUNCREF,
                "externref" => RefType::EXTERNREF,
                name => return Err(type_error(format!("a table cannot have elements of type \"{name}\""))),
            };
            let (initial, maximum) = limits(ctx, &descriptor, is_64)?;
            check_limits(initial, maximum)?;
            let machine = Machine::current(ctx);
            let held = element(ctx, &machine, &ty, value.first())?;
            if initial > MAX_TABLE {
                return Err(range_error("the table is too large"));
            }
            let table = if is_64 {
                wasmtime::TableType::new64(ty.clone(), initial, maximum)
            } else {
                wasmtime::TableType::new(ty.clone(), initial as u32, maximum.map(|maximum| maximum as u32))
            };
            let table = table.and_then(|table| with_element(&machine, &ty, held, |store, value| wasmtime::Table::new(store, table, value))).map_err(failed)?;
            Ok(made(machine.clone(), Kind::Table, table.debug_index_in_store(), TableObject { machine, table }))
        }

        #[getter]
        fn length(&self) -> Value {
            self.machine.with(|store| from_address(self.table.size(&store), self.table.ty(&store).is_64()))
        }

        fn grow(&self, ctx: &mut Ctx, delta: Value, #[varargs] value: &[Value]) -> OpResult<Value> {
            let is_64 = self.machine.with(|store| self.table.ty(&store).is_64());
            let delta = address(ctx, &delta, is_64)?;
            let ty = element_type(&self.table, &self.machine);
            let held = element(ctx, &self.machine, &ty, value.first())?;
            let size = self.machine.with(|store| self.table.size(&store));
            if size.saturating_add(delta) > MAX_TABLE {
                return Err(range_error("the table is too large"));
            }
            let before = with_element(&self.machine, &ty, held, |store, value| self.table.grow(store, delta, value)).map_err(failed)?;
            Ok(from_address(before, is_64))
        }

        fn get(&self, ctx: &mut Ctx, index: Value) -> OpResult<Value> {
            let is_64 = self.machine.with(|store| self.table.ty(&store).is_64());
            let index = address(ctx, &index, is_64)?;
            if values::is_hidden(&ValType::Ref(element_type(&self.table, &self.machine))) {
                return Err(OpError::thrown(values::hidden_error(ctx)));
            }
            let held = self.machine.scoped(|mut store| {
                self.table.get(&mut store, index).map(|value| Held::take(&mut store, &self.machine, &value.into()))
            });
            let held = held.ok_or_else(|| range_error("the index is outside of the table"))?.map_err(failed)?;
            held.to_js(ctx, &self.machine).map_err(OpError::thrown)
        }

        fn set(&self, ctx: &mut Ctx, index: Value, #[varargs] value: &[Value]) -> OpResult<()> {
            let is_64 = self.machine.with(|store| self.table.ty(&store).is_64());
            let index = address(ctx, &index, is_64)?;
            let ty = element_type(&self.table, &self.machine);
            let held = element(ctx, &self.machine, &ty, value.first())?;
            with_element(&self.machine, &ty, held, |store, value| self.table.set(store, index, value))
                .map_err(|_| range_error("the index is outside of the table"))
        }
    }

    #[methods]
    impl GlobalObject {
        #[constructor]
        fn constructor(ctx: &mut Ctx, descriptor: Value, #[default(Value::Undefined)] value: Value) -> OpResult<Made<GlobalObject>> {
            dictionary(&descriptor)?;
            let mutable = member(ctx, &descriptor, "mutable")?.is_some_and(|mutable| ctx.to_boolean(&mutable));
            let ty = member(ctx, &descriptor, "value")?.ok_or_else(|| type_error("the descriptor has no value type"))?;
            let ty = value_type(ctx, &ty)?;
            if values::is_hidden(&ty) {
                return Err(OpError::thrown(values::hidden_error(ctx)));
            }
            let machine = Machine::current(ctx);
            let held = match (&value, default_value(&ty)) {
                (Value::Undefined, Some(held)) => held,
                _ => Held::from_js(ctx, &machine, &value, &ty).map_err(OpError::thrown)?,
            };
            let mutability = if mutable { Mutability::Var } else { Mutability::Const };
            let global = machine.scoped(|mut store| {
                let value = held.place(&mut store, &machine, &ty)?;
                wasmtime::Global::new(&mut store, GlobalType::new(ty, mutability), value)
            });
            let global = global.map_err(failed)?;
            Ok(made(machine.clone(), Kind::Global, global.debug_index_in_store(), GlobalObject { machine, global }))
        }

        #[getter]
        fn value(&self, ctx: &mut Ctx) -> OpResult<Value> {
            let held = self.machine.scoped(|mut store| {
                let value = self.global.get(&mut store);
                Held::take(&mut store, &self.machine, &value)
            });
            held.map_err(failed)?.to_js(ctx, &self.machine).map_err(OpError::thrown)
        }

        #[setter]
        fn set_value(&self, ctx: &mut Ctx, value: Value) -> OpResult<()> {
            let ty = self.machine.with(|store| self.global.ty(&store));
            if ty.mutability() == Mutability::Const {
                return Err(type_error("the global is immutable"));
            }
            let held = Held::from_js(ctx, &self.machine, &value, ty.content()).map_err(OpError::thrown)?;
            let set = self.machine.scoped(|mut store| {
                let value = held.place(&mut store, &self.machine, ty.content())?;
                self.global.set(&mut store, value)
            });
            set.map_err(failed)
        }

        fn value_of(&self, ctx: &mut Ctx) -> OpResult<Value> {
            self.value(ctx)
        }
    }

    #[methods]
    impl TagObject {
        #[constructor]
        fn constructor(ctx: &mut Ctx, descriptor: Value) -> OpResult<Made<TagObject>> {
            dictionary(&descriptor)?;
            let parameters = member(ctx, &descriptor, "parameters")?.ok_or_else(|| type_error("the descriptor has no parameters"))?;
            let mut types = Vec::new();
            for name in ctx.iterable_to_list(&parameters, MAX_PARAMETERS)? {
                types.push(value_type(ctx, &name)?);
            }
            let machine = Machine::current(ctx);
            let ty = TagType::new(FuncType::new(engine(), types, []));
            let tag = machine.with(|store| wasmtime::Tag::new(store, &ty)).map_err(failed)?;
            Ok(made(machine.clone(), Kind::Tag, tag.debug_index_in_store(), TagObject { machine, tag }))
        }
    }

    #[methods]
    impl ExceptionObject {
        #[constructor]
        fn constructor(
            ctx: &mut Ctx,
            tag: &TagObject,
            payload: Value,
            #[default(Value::Undefined)] options: Value,
        ) -> OpResult<Made<ExceptionObject>> {
            let machine = tag.machine.clone();
            machine.check_thread(ctx).map_err(OpError::thrown)?;
            let trace = match &options {
                Value::Undefined | Value::Null => false,
                Value::Obj(_) => member(ctx, &options, "traceStack")?.is_some_and(|trace| ctx.to_boolean(&trace)),
                _ => return Err(type_error("the options are not an object")),
            };
            let payload = ctx.iterable_to_list(&payload, MAX_PARAMETERS)?;
            let (is_script_tag, ty) =
                machine.with(|mut store| (wasmtime::Tag::eq(&tag.tag, &machine.script_tag(&mut store), &store), tag.tag.ty(&store)));
            if is_script_tag {
                return Err(type_error("WebAssembly.JSTag is not for exceptions that scripts make"));
            }
            let types: Vec<ValType> = ty.ty().params().collect();
            if types.len() != payload.len() {
                return Err(type_error("the exception has another number of values than its tag"));
            }
            let mut held = Vec::with_capacity(types.len());
            for (value, ty) in payload.iter().zip(&types) {
                held.push(Held::from_js(ctx, &machine, value, ty).map_err(OpError::thrown)?);
            }
            let exception = machine.scoped(|mut store| {
                let mut fields = Vec::with_capacity(held.len());
                for (held, ty) in held.into_iter().zip(&types) {
                    fields.push(held.place(&mut store, &machine, ty)?);
                }
                let exception = values::new_exception(&mut store, tag.tag, &fields)?;
                Ok((exception.to_raw(&mut store)?, exception.to_owned_rooted(&mut store)?))
            });
            let (id, exception) = exception.map_err(failed)?;
            let owner = machine.clone();
            let finish = move |ctx: &mut Ctx, object: &Value| {
                if trace {
                    let error = ctx.make_error("Error", "");
                    let stack = ctx.member_get(&error, "stack")?;
                    ctx.define_native_private_value_slot(object, STACK_SLOT, stack)?;
                }
                owner.set_object(ctx, Kind::Exception, (0, u64::from(id)), object)
            };
            Ok(Made { value: ExceptionObject { machine, exception }, finish: Box::new(finish) })
        }

        fn get_arg(&self, ctx: &mut Ctx, tag: &TagObject, index: Value) -> OpResult<Value> {
            let index = address(ctx, &index, false)?;
            if !self.is(tag) {
                return Err(type_error("the exception has another tag"));
            }
            let held = self.machine.scoped(|mut store| {
                let exception = self.exception.to_rooted(&mut store);
                let fields = exception.ty(&store)?.fields().len() as u64;
                if index >= fields {
                    return Ok(None);
                }
                let value = exception.field(&mut store, index as usize)?;
                Held::take(&mut store, &self.machine, &value).map(Some)
            });
            let held = held.map_err(failed)?.ok_or_else(|| range_error("the exception has no such value"))?;
            held.to_js(ctx, &self.machine).map_err(OpError::thrown)
        }

        fn is(&self, tag: &TagObject) -> bool {
            Rc::ptr_eq(&self.machine, &tag.machine)
                && self.machine.scoped(|mut store| {
                    let of = self.exception.to_rooted(&mut store).tag(&store);
                    of.is_ok_and(|of| wasmtime::Tag::eq(&of, &tag.tag, &store))
                })
        }

        #[getter]
        fn stack(this: This<Value>, ctx: &mut Ctx) -> Value {
            ctx.native_private_value_slot(&this, STACK_SLOT).unwrap_or(Value::Undefined)
        }
    }

    #[init]
    fn init(ctx: &mut Ctx, namespace: &Value) -> OpResult<()> {
        error_class(ctx, namespace, "CompileError", |ctx, _, arguments| ctx.construct_error("CompileError", arguments))?;
        error_class(ctx, namespace, "LinkError", |ctx, _, arguments| ctx.construct_error("LinkError", arguments))?;
        error_class(ctx, namespace, "RuntimeError", |ctx, _, arguments| ctx.construct_error("RuntimeError", arguments))?;
        let tag = ctx.well_known_symbol("toStringTag").expect("a symbol of the language");
        define(ctx, namespace, tag.clone(), Value::str("WebAssembly"), false).map_err(OpError::thrown)?;
        for (class, name) in [
            (ctx.class_constructor::<ModuleObject>(), "WebAssembly.Module"),
            (ctx.class_constructor::<InstanceObject>(), "WebAssembly.Instance"),
            (ctx.class_constructor::<MemoryObject>(), "WebAssembly.Memory"),
            (ctx.class_constructor::<TableObject>(), "WebAssembly.Table"),
            (ctx.class_constructor::<GlobalObject>(), "WebAssembly.Global"),
            (ctx.class_constructor::<TagObject>(), "WebAssembly.Tag"),
            (ctx.class_constructor::<ExceptionObject>(), "WebAssembly.Exception"),
        ] {
            let prototype = ctx.member_get(&class, "prototype").map_err(OpError::thrown)?;
            define(ctx, &prototype, tag.clone(), Value::str(name), false).map_err(OpError::thrown)?;
        }
        for name in ["WebAssemblyHome", "WebAssemblyFunction", "WebAssemblyObject"] {
            ctx.delete_member(namespace, name).map_err(OpError::thrown)?;
        }
        if !host::get(ctx).can_read() {
            for name in ["compileStreaming", "instantiateStreaming"] {
                ctx.delete_member(namespace, name).map_err(OpError::thrown)?;
            }
        }
        let machine = Machine::current(ctx);
        let tag = machine.with(|store| machine.script_tag(store));
        let tag = link::extern_object(ctx, &machine, tag.into(), None).map_err(OpError::thrown)?;
        define(ctx, namespace, Value::str("JSTag"), tag, false).map_err(OpError::thrown)
    }

    #[op(hint(js(webidl)))]
    fn validate(ctx: &mut Ctx, bytes: Value, #[default(Value::Undefined)] given: Value) -> OpResult<bool> {
        let options = options(ctx, &given)?;
        ctx.with_buffer_source_bytes(&bytes, |bytes| Compiled::is_valid(bytes, &options)).ok_or_else(|| type_error("the module is not a buffer of bytes"))
    }

    #[op(name = "compile", hint(js(webidl, length = "1")))]
    fn compile_op(ctx: &mut Ctx, #[varargs] arguments: &[Value]) -> Value {
        promise_of(ctx, |ctx, promise| {
            let options = options(ctx, &argument(arguments, 1))?;
            compile_buffer(ctx, &argument(arguments, 0), options, promise, finish_module())
        })
    }

    #[op(hint(js(webidl, length = "1")))]
    fn instantiate(ctx: &mut Ctx, #[varargs] arguments: &[Value]) -> Value {
        let (source, imports) = (argument(arguments, 0), argument(arguments, 1));
        promise_of(ctx, |ctx, promise| {
            import_object(&imports)?;
            let options = options(ctx, &argument(arguments, 2))?;
            let Some(compiled) = module_of(ctx, &source) else {
                return compile_buffer(ctx, &source, options, promise, finish_instance(imports));
            };
            let machine = Machine::current(ctx);
            let imports = link::read_imports(ctx, &machine, &compiled, &imports).map_err(OpError::thrown)?;
            let promise = promise.clone();
            host::soon(ctx, move |ctx| {
                let result = instance(ctx, &machine, &compiled, &imports);
                settle(ctx, &promise, result);
            });
            Ok(())
        })
    }

    #[op(name = "compileStreaming", hint(js(webidl, length = "1")))]
    fn compile_streaming(ctx: &mut Ctx, #[varargs] arguments: &[Value]) -> Value {
        promise_of(ctx, |ctx, promise| {
            let options = options(ctx, &argument(arguments, 1))?;
            compile_response(ctx, argument(arguments, 0), options, promise, finish_module())
        })
    }

    #[op(name = "instantiateStreaming", hint(js(webidl, length = "1")))]
    fn instantiate_streaming(ctx: &mut Ctx, #[varargs] arguments: &[Value]) -> Value {
        let imports = argument(arguments, 1);
        promise_of(ctx, |ctx, promise| {
            import_object(&imports)?;
            let options = options(ctx, &argument(arguments, 2))?;
            compile_response(ctx, argument(arguments, 0), options, promise, finish_instance(imports))
        })
    }
}

/// The largest table, as in the other browsers.
const MAX_TABLE: u64 = 10_000_000;
/// The most values of a function or exception, as in the other browsers.
const MAX_PARAMETERS: usize = 1000;

fn kind_of(ty: &wasmtime::ExternType) -> Value {
    Value::str(match ty {
        wasmtime::ExternType::Func(_) => "function",
        wasmtime::ExternType::Memory(_) => "memory",
        wasmtime::ExternType::Table(_) => "table",
        wasmtime::ExternType::Global(_) => "global",
        wasmtime::ExternType::Tag(_) => "tag",
    })
}
