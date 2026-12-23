//! One Wasmtime store per realm and what belongs to it.

use std::any::Any;
use std::cell::{Cell, RefCell, UnsafeCell};
use std::collections::HashMap;
use std::rc::{Rc, Weak};
use std::sync::OnceLock;

use lumen_common::stack;
use lumen_js::embed::{object_identity, Ctx, Value, WeakValue};
use wasmtime::{
    AsContextMut, Caller, Config, Engine, ExnRef, ExternRef, Func, FuncType, Memory, RootScope, Rooted, Store, StoreContextMut, Tag,
    TagType, Trap, ValType,
};

use crate::api::{FunctionHandle, Home};
use crate::strings;
use crate::values::{self, Held};

/// The private slot that keeps the realm's [`Home`] alive with each object made for it.
const HOME_SLOT: &str = "#\u{0}wasm_home";
/// The private slot of an exported function's [`FunctionHandle`].
const FUNCTION_SLOT: &str = "#\u{0}wasm_function";
/// The private slot of the `WebAssembly` object with the realm's [`Home`].
const REALM_SLOT: &str = "#\u{0}wasm_realm";

/// How much of the stack WebAssembly may take, over what the scripts took.
const STACK: usize = 1 << 20;

/// The compiler and its settings, one for the process: a module can then go to another thread.
pub(crate) fn engine() -> &'static Engine {
    static ENGINE: OnceLock<Engine> = OnceLock::new();
    ENGINE.get_or_init(|| {
        let mut config = Config::new();
        config.wasm_function_references(true).wasm_gc(true).wasm_exceptions(true).wasm_memory64(true);
        // Scripts see traps as errors with a message; the engine takes the stack itself.
        config.wasm_backtrace_max_frames(None);
        config.max_wasm_stack(STACK);
        Engine::new(&config).expect("Wasmtime supports this computer")
    })
}

/// The kinds of things that have one script object each.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Kind {
    Function,
    Memory,
    Table,
    Global,
    Tag,
    Struct,
    Exception,
}

/// What tells the things of one kind apart.
pub(crate) type Id = (u64, u64);

/// A `memory.buffer` that a script has seen.
struct View {
    memory: Memory,
    buffer: WeakValue,
    address: *mut u8,
    length: usize,
}

pub(crate) struct Data {
    machine: *const Machine,
    /// The script engine, while WebAssembly runs.
    ctx: *mut Ctx,
    /// What a script ended with that is no exception (the page goes away, say).
    ended: Option<Value>,
}

impl Data {
    /// The machine that owns the store and, for functions that WebAssembly calls, the script engine.
    pub(crate) fn around<'a>(&self) -> (&'a Machine, &'a mut Ctx) {
        // SAFETY: the machine lives as long as its store, `run` set the engine, and a function that
        // WebAssembly calls has it for itself until it returns.
        unsafe { (&*self.machine, &mut *self.ctx) }
    }
}

pub(crate) struct Machine {
    store: UnsafeCell<Store<Data>>,
    /// While WebAssembly is in a function that it imports: the way to the store.
    caller: Cell<*mut Caller<'static, Data>>,
    home: RefCell<Weak<RefCell<Home>>>,
    home_object: RefCell<Option<WeakValue>>,
    objects: RefCell<HashMap<(Kind, Id), WeakValue>>,
    sweep_at: Cell<usize>,
    views: RefCell<Vec<View>>,
    /// Places in [`Home::externs`] that WebAssembly has let go of; their values are still there.
    released: Rc<RefCell<Vec<usize>>>,
    /// Places without a value.
    free: RefCell<Vec<usize>>,
    script_error: Cell<Option<Tag>>,
    /// The functions of [`strings`], by name.
    strings: RefCell<HashMap<String, Func>>,
}

/// What an `externref` holds: the place of the script's value in [`Home::externs`].
struct Extern {
    place: usize,
    released: Rc<RefCell<Vec<usize>>>,
}

// SAFETY: Wasmtime asks for these because a store can move between threads. This one never leaves
// its `Machine`, which is neither.
unsafe impl Send for Extern {}
unsafe impl Sync for Extern {}

impl Drop for Extern {
    fn drop(&mut self) {
        self.released.borrow_mut().push(self.place);
    }
}

/// What a function of ours that WebAssembly called has to say; scripts see it as a trap's message.
#[derive(Debug)]
pub(crate) struct ScriptError(pub(crate) &'static str);

impl std::fmt::Display for ScriptError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for ScriptError {}

/// How a call of WebAssembly failed.
pub(crate) enum Failure {
    /// A script's value, thrown or (see [`Data::ended`]) final.
    Script(Value),
    Exception(wasmtime::OwnedRooted<ExnRef>),
    StackOverflow,
    Trap(String),
    /// Wasmtime did not start: what it was given does not fit.
    Other(String),
}

impl Machine {
    /// The machine of the current realm, and the object that everything made for it has to keep
    /// (see [`Machine::keep`]).
    pub(crate) fn current(ctx: &mut Ctx) -> Rc<Machine> {
        let realm = object_identity(&ctx.global_object());
        if !ctx.op_state().has::<Machines>() {
            ctx.op_state().put(Machines::default());
        }
        let machines = &mut ctx.op_state().get_mut::<Machines>().expect("just made").0;
        if let Some(machine) = machines.get(&realm).and_then(Weak::upgrade) {
            return machine;
        }
        machines.retain(|_, machine| machine.strong_count() != 0);
        let store = Store::new(engine(), Data { machine: std::ptr::null(), ctx: std::ptr::null_mut(), ended: None });
        let machine = Rc::new(Machine {
            store: UnsafeCell::new(store),
            caller: Cell::new(std::ptr::null_mut()),
            home: RefCell::default(),
            home_object: RefCell::default(),
            objects: RefCell::default(),
            sweep_at: Cell::new(256),
            views: RefCell::default(),
            released: Rc::default(),
            free: RefCell::default(),
            script_error: Cell::new(None),
            strings: RefCell::default(),
        });
        machines.insert(realm, Rc::downgrade(&machine));
        machine.with(|mut store| store.data_mut().machine = Rc::as_ptr(&machine));
        machine
    }

    /// Keep the current realm's machine as long as `namespace`, its `WebAssembly` object.
    pub(crate) fn attach(ctx: &mut Ctx, namespace: &Value) -> Result<(), Value> {
        let machine = Machine::current(ctx);
        let home = machine.make_home(ctx);
        ctx.define_native_private_value_slot(namespace, REALM_SLOT, home)
    }

    fn home_object(&self) -> Option<Value> {
        self.home_object.borrow().as_ref().and_then(WeakValue::upgrade)
    }

    fn make_home(self: &Rc<Self>, ctx: &mut Ctx) -> Value {
        if let Some(home) = self.home_object() {
            return home;
        }
        let object = ctx.new_instance(Home { machine: self.clone(), functions: Vec::new(), externs: Vec::new(), buffers: Vec::new() });
        *self.home.borrow_mut() = Rc::downgrade(&ctx.instance_data::<Home>(&object).expect("just made"));
        *self.home_object.borrow_mut() = ctx.weak_value(&object);
        object
    }

    /// Let `object` keep the machine's script objects: the collector sees through them, so that a
    /// module and the functions it imports go away together.
    pub(crate) fn keep(self: &Rc<Self>, ctx: &mut Ctx, object: &Value) -> Result<(), Value> {
        let home = self.make_home(ctx);
        ctx.define_native_internal_value_slot(object, HOME_SLOT, home)
    }

    fn home(&self) -> Option<Rc<RefCell<Home>>> {
        self.home.borrow().upgrade()
    }

    /// Use the store. `f` runs no script: a script can come back here.
    pub(crate) fn with<R>(&self, f: impl FnOnce(StoreContextMut<'_, Data>) -> R) -> R {
        let caller = self.caller.get();
        // SAFETY: everything that uses the store goes through here, and `f` does not come back. If
        // WebAssembly is running, then this runs in a function that it called, whose `Caller` is the
        // way to the store until that returns (see `imported`).
        unsafe {
            if caller.is_null() {
                f((*self.store.get()).as_context_mut())
            } else {
                f((*caller).as_context_mut())
            }
        }
    }

    /// [`Machine::with`], for references that only live as long as `f` runs.
    pub(crate) fn scoped<R>(&self, f: impl FnOnce(StoreContextMut<'_, Data>) -> R) -> R {
        self.with(|store| f(RootScope::new(store).as_context_mut()))
    }

    /// Some generators have a thread of their own. WebAssembly runs on the thread of the realm alone:
    /// its collector looks for references on one stack.
    pub(crate) fn check_thread(&self, ctx: &Ctx) -> Result<(), Value> {
        if ctx.is_off_driver() && !self.caller.get().is_null() {
            return Err(ctx.make_error("TypeError", "WebAssembly is at work on another stack"));
        }
        Ok(())
    }

    /// Run WebAssembly in `f`.
    pub(crate) fn run<R>(self: &Rc<Self>, ctx: &mut Ctx, f: impl FnOnce(StoreContextMut<'_, Data>) -> wasmtime::Result<R>) -> Result<R, Failure> {
        if stack::headroom().is_none_or(|left| left < STACK) {
            return Err(Failure::StackOverflow);
        }
        // What runs keeps its imports, whatever the script lets go of.
        let _home = self.make_home(ctx);
        let ctx: *mut Ctx = ctx;
        let result = self.with(|store| {
            let mut scope = RootScope::new(store);
            let mut store = scope.as_context_mut();
            let outer = std::mem::replace(&mut store.data_mut().ctx, ctx);
            let result = f(store.as_context_mut());
            store.data_mut().ctx = outer;
            result.map_err(|error| failure(store, error))
        });
        // SAFETY: the pointer comes from the reference above, and WebAssembly is done with it.
        self.refresh_buffers(unsafe { &mut *ctx });
        result
    }

    /// The function that WebAssembly calls for the script function `callee`.
    pub(crate) fn import(self: &Rc<Self>, ctx: &mut Ctx, callee: Value, ty: FuncType) -> Func {
        self.make_home(ctx);
        let place = {
            let home = self.home().expect("just made");
            let functions = &mut home.borrow_mut().functions;
            functions.push(callee);
            functions.len() - 1
        };
        self.with(|store| {
            let hidden = ty.params().chain(ty.results()).any(|ty| values::is_hidden(&ty));
            let callee = Callee { place, results: ty.results().collect(), hidden };
            Func::new(store, ty, move |mut caller, arguments, out| imported(&mut caller, &callee, arguments, out))
        })
    }

    /// A script's `value` as an `externref`.
    pub(crate) fn extern_ref(&self, mut store: impl AsContextMut, value: Value) -> wasmtime::Result<Rooted<ExternRef>> {
        let home = self.home().ok_or_else(|| wasmtime::Error::msg("the page is gone"))?;
        let released = std::mem::take(&mut *self.released.borrow_mut());
        let unused: Vec<Value>;
        let place = {
            let externs = &mut home.borrow_mut().externs;
            unused = released.iter().filter_map(|&place| externs[place].take()).collect();
            let mut free = self.free.borrow_mut();
            free.extend(released);
            let place = free.pop().unwrap_or(externs.len());
            if place == externs.len() {
                externs.push(None);
            }
            externs[place] = Some(value);
            place
        };
        drop(unused);
        ExternRef::new(&mut store, Extern { place, released: self.released.clone() })
    }

    /// The script's value in `reference`; `None` if it is a WebAssembly object.
    pub(crate) fn extern_value(&self, store: impl wasmtime::AsContext, reference: &Rooted<ExternRef>) -> Option<Value> {
        let held: &(dyn Any + Send + Sync) = reference.data(&store).ok().flatten()?;
        let place = held.downcast_ref::<Extern>()?.place;
        let home = self.home()?;
        let value = home.borrow().externs.get(place).cloned().flatten();
        Some(value.unwrap_or(Value::Undefined))
    }

    /// The tag of `WebAssembly.JSTag`: what WebAssembly sees when a script throws.
    pub(crate) fn script_tag(&self, mut store: impl AsContextMut) -> Tag {
        if let Some(tag) = self.script_error.get() {
            return tag;
        }
        let ty = TagType::new(FuncType::new(engine(), [ValType::EXTERNREF], []));
        let tag = Tag::new(&mut store, &ty).expect("a tag of one reference");
        self.script_error.set(Some(tag));
        tag
    }

    /// The function of [`strings`] called `name`.
    pub(crate) fn string_function(&self, name: &str) -> Func {
        if let Some(function) = self.strings.borrow().get(name) {
            return *function;
        }
        let function = strings::function(self, name);
        self.strings.borrow_mut().insert(name.to_owned(), function);
        function
    }

    /// The script object of thing `id`, if it still has one.
    pub(crate) fn object(&self, kind: Kind, id: Id) -> Option<Value> {
        self.objects.borrow().get(&(kind, id)).and_then(WeakValue::upgrade)
    }

    /// From now on `object` stands for thing `id`.
    pub(crate) fn set_object(self: &Rc<Self>, ctx: &mut Ctx, kind: Kind, id: Id, object: &Value) -> Result<(), Value> {
        self.keep(ctx, object)?;
        let Some(weak) = ctx.weak_value(object) else { return Ok(()) };
        let mut objects = self.objects.borrow_mut();
        if objects.len() >= self.sweep_at.get() {
            objects.retain(|_, object| object.upgrade().is_some());
            self.sweep_at.set((objects.len() * 2).max(256));
        }
        objects.insert((kind, id), weak);
        Ok(())
    }

    /// `memory.buffer`.
    pub(crate) fn buffer(self: &Rc<Self>, ctx: &mut Ctx, memory: Memory) -> Value {
        self.refresh_buffers(ctx);
        let (id, address, length) =
            self.with(|store| (memory.debug_index_in_store(), memory.data_ptr(&store), memory.data_size(&store)));
        let known = self.views.borrow().iter().find(|view| view.memory.debug_index_in_store() == id).and_then(|view| view.buffer.upgrade());
        if let Some(buffer) = known {
            return buffer;
        }
        // SAFETY: the memory stays where it is as long as the store lives, which the buffer owns,
        // unless it grows; and then `refresh_buffers` takes it from the buffer before a script runs.
        // Neither side holds Rust references to it.
        let buffer = unsafe { ctx.make_array_buffer_external(address, length, self.clone()) };
        if let Some(store) = ctx.array_buffer_store(&buffer) {
            // Scripts cannot take it away from the memory.
            let _ = store.pin();
        }
        self.make_home(ctx);
        self.home().expect("just made").borrow_mut().buffers.push(buffer.clone());
        let weak = ctx.weak_value(&buffer).expect("an object");
        let mut views = self.views.borrow_mut();
        views.retain(|view| view.memory.debug_index_in_store() != id);
        views.push(View { memory, buffer: weak, address, length });
        buffer
    }

    /// Take the memory from the buffers that no longer show all of it.
    fn refresh_buffers(&self, ctx: &mut Ctx) {
        if self.views.borrow().is_empty() {
            return;
        }
        let changed = self.with(|store| {
            self.views
                .borrow()
                .iter()
                .any(|view| view.memory.data_size(&store) != view.length || view.memory.data_ptr(&store) != view.address)
        });
        if changed {
            self.drop_buffers(ctx, |store, view| view.memory.data_size(store) != view.length || view.memory.data_ptr(store) != view.address);
        }
    }

    /// Take the memory from the buffer that a script has of `memory`: it asked for it to grow.
    pub(crate) fn detach_buffer(&self, ctx: &mut Ctx, memory: Memory) {
        let id = memory.debug_index_in_store();
        self.drop_buffers(ctx, |_, view| view.memory.debug_index_in_store() == id);
    }

    fn drop_buffers(&self, ctx: &mut Ctx, mut which: impl FnMut(&StoreContextMut<'_, Data>, &View) -> bool) {
        let mut gone = Vec::new();
        self.with(|store| {
            self.views.borrow_mut().retain(|view| {
                let go = which(&store, view);
                if go {
                    gone.extend(view.buffer.upgrade());
                }
                !go
            })
        });
        for buffer in &gone {
            ctx.array_buffer_detach(buffer);
        }
        if let Some(home) = self.home() {
            let gone: Vec<usize> = gone.iter().map(object_identity).collect();
            home.borrow_mut().buffers.retain(|buffer| !gone.contains(&object_identity(buffer)));
        }
    }
}

/// The machines of this script engine, by realm. Their homes own them.
#[derive(Default)]
struct Machines(HashMap<usize, Weak<Machine>>);

/// The function behind an exported function's script object.
pub(crate) fn function_of(ctx: &Ctx, value: &Value) -> Option<(Rc<Machine>, Func)> {
    let handle = ctx.native_private_value_slot(value, FUNCTION_SLOT)?;
    let handle = ctx.instance_data::<FunctionHandle>(&handle)?;
    let handle = handle.borrow();
    Some((handle.machine.clone(), handle.function))
}

pub(crate) fn set_function(ctx: &mut Ctx, object: &Value, machine: &Rc<Machine>, function: Func) -> Result<(), Value> {
    let handle = ctx.new_instance(FunctionHandle { machine: machine.clone(), function });
    ctx.define_native_private_value_slot(object, FUNCTION_SLOT, handle)
}

/// A script function that WebAssembly imports.
struct Callee {
    /// Its place in [`Home::functions`].
    place: usize,
    results: Vec<ValType>,
    /// Whether its type has something that scripts cannot see.
    hidden: bool,
}

/// WebAssembly calls the script function `callee`.
fn imported(
    caller: &mut Caller<'_, Data>,
    callee: &Callee,
    arguments: &[wasmtime::Val],
    out: &mut [wasmtime::Val],
) -> wasmtime::Result<()> {
    let data = caller.data();
    // SAFETY: the machine owns the store that is calling, and `run` set the script engine, which
    // nothing else uses while WebAssembly runs.
    let (machine, ctx) = unsafe {
        let machine = data.machine;
        Rc::increment_strong_count(machine);
        (Rc::from_raw(machine), &mut *data.ctx)
    };
    let caller: *mut Caller<'_, Data> = caller;
    let outer = machine.caller.replace(caller.cast());
    machine.refresh_buffers(ctx);
    let result = call_script(&machine, ctx, callee, arguments);
    machine.caller.set(outer);
    // SAFETY: the pointer comes from the reference above, and nobody else has it any more.
    let caller = unsafe { &mut *caller };
    let error = match result {
        Ok(results) => {
            for ((result, ty), out) in results.into_iter().zip(&callee.results).zip(out) {
                *out = result.place(&mut *caller, &machine, ty)?;
            }
            return Ok(());
        }
        Err(error) => error,
    };
    if matches!(error, Value::Empty) {
        caller.data_mut().ended = Some(error);
        return Err(wasmtime::Error::msg("the script ended"));
    }
    let exception = match crate::api::exception_of(ctx, &machine, &error) {
        Some(exception) => exception.to_rooted(&mut *caller),
        None => {
            let reference = machine.extern_ref(&mut *caller, error)?;
            let tag = machine.script_tag(&mut *caller);
            values::new_exception(&mut *caller, tag, &[reference.into()])?
        }
    };
    caller.as_context_mut().throw(exception)
}

fn call_script(machine: &Rc<Machine>, ctx: &mut Ctx, callee: &Callee, arguments: &[wasmtime::Val]) -> Result<Vec<Held>, Value> {
    ctx.check_native_stack_for_host()?;
    if callee.hidden {
        return Err(values::hidden_error(ctx));
    }
    let function = machine.home().and_then(|home| home.borrow().functions.get(callee.place).cloned()).unwrap_or(Value::Undefined);
    let mut values = Vec::with_capacity(arguments.len());
    for argument in arguments {
        let held = machine.with(|store| Held::take(store, machine, argument));
        let held = held.map_err(|error| ctx.make_error("RuntimeError", error.to_string()))?;
        values.push(held.to_js(ctx, machine)?);
    }
    let result = ctx.invoke(function, Value::Undefined, &values)?;
    match &*callee.results {
        [] => Ok(Vec::new()),
        [ty] => Ok(vec![Held::from_js(ctx, machine, &result, ty)?]),
        types => {
            let list = ctx.iterable_to_list(&result, types.len() + 1).map_err(|error| error.to_value(ctx))?;
            if list.len() != types.len() {
                return Err(ctx.make_error("TypeError", "the function returned another number of values than its type has"));
            }
            list.iter().zip(types).map(|(value, ty)| Held::from_js(ctx, machine, value, ty)).collect()
        }
    }
}

fn failure(mut store: StoreContextMut<'_, Data>, error: wasmtime::Error) -> Failure {
    if let Some(value) = store.data_mut().ended.take() {
        return Failure::Script(value);
    }
    if let Some(exception) = store.take_pending_exception() {
        // SAFETY: the machine owns this store.
        let machine = unsafe { &*store.data().machine };
        let tag = machine.script_tag(&mut store);
        let of_script = exception.tag(&store).is_ok_and(|of| Tag::eq(&of, &tag, &store));
        if of_script {
            let value = exception.field(&mut store, 0).ok().and_then(|value| match value {
                wasmtime::Val::ExternRef(Some(reference)) => {
                    let reference = reference.to_rooted(&mut store).ok()?;
                    machine.extern_value(&store, &reference)
                }
                _ => None,
            });
            return Failure::Script(value.unwrap_or(Value::Null));
        }
        if let Ok(exception) = exception.to_owned_rooted(&mut store) {
            return Failure::Exception(exception);
        }
    }
    if let Some(error) = error.downcast_ref::<ScriptError>() {
        return Failure::Trap(error.0.into());
    }
    match error.downcast_ref::<Trap>() {
        Some(Trap::StackOverflow) => Failure::StackOverflow,
        Some(trap) => Failure::Trap(trap_message(trap)),
        None => Failure::Other(format!("{error:#}")),
    }
}

/// What the other browsers say, as programs look for it.
fn trap_message(trap: &Trap) -> String {
    match trap {
        Trap::UnreachableCodeReached => "unreachable executed".into(),
        Trap::MemoryOutOfBounds => "index out of bounds".into(),
        Trap::TableOutOfBounds => "table index is out of bounds".into(),
        Trap::IndirectCallToNull => "indirect call to null".into(),
        Trap::BadSignature => "indirect call signature mismatch".into(),
        Trap::IntegerOverflow => "integer overflow".into(),
        Trap::IntegerDivisionByZero => "integer divide by zero".into(),
        Trap::BadConversionToInteger => "invalid conversion to integer".into(),
        Trap::HeapMisaligned => "unaligned memory access".into(),
        Trap::NullReference => "dereferencing a null reference".into(),
        Trap::CastFailure => "bad cast".into(),
        trap => trap.to_string(),
    }
}
