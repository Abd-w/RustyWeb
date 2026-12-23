//! Tree-walking interpreter: lexical environments, the prototype-based object model, and the
//! ECMAScript abstract operations (ToNumber/ToString/ToBoolean/ToPrimitive, equality, etc.).
//!
//! Control flow uses [`Abrupt`] threaded through `Result`: expressions can only ever raise
//! `Throw`, while statements additionally produce `Return`/`Break`/`Continue` completions.

mod arrays;
mod async_body;
pub(crate) mod bindings;
pub(crate) mod class_fields;
mod collect;
mod constructor_body;
mod generator_body;
mod heap_snapshot;
pub(crate) mod name_cache;
mod proxy_ops;
#[cfg(feature = "compiler")]
mod script_loops;
pub(crate) mod ta_meta;
mod this_binding;
pub(crate) use bindings::BindingLayout;
pub use bindings::VarMap;

use crate::ast::*;
use crate::value::*;
use lumen_common::buffer::{span_len, ByteStore, StoreSlot};
use lumen_common::limits::size;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex, OnceLock};

/// `$262.agent` wiring. The main agent holds a broadcast sender per spawned agent plus the report
/// receiver; a spawned agent holds its broadcast receiver and a clone of the report sender.
pub struct AgentChannels {
    pub agent_broadcast_txs: Vec<std::sync::mpsc::Sender<(u64, usize)>>,
    pub report_rx: Option<std::sync::mpsc::Receiver<String>>,
    pub report_tx: std::sync::mpsc::Sender<String>,
    pub broadcast_rx: Option<std::sync::mpsc::Receiver<(u64, usize)>>,
}

/// Process-global backing store for SharedArrayBuffer memory, keyed by a unique id so it can be
/// shared across agent threads (each agent runs its own single-threaded `Interp`).
pub type SharedMem = Arc<Mutex<Vec<u8>>>;
/// An opaque, thread-safe shared-memory capability. Only a context that already owns a
/// genuine SharedArrayBuffer can export one; importing it aliases that exact backing store.
#[derive(Clone)]
pub struct SharedBufferHandle {
    id: u64,
    backing: SharedMem,
    /// The length captured by this particular SharedArrayBuffer object. Multiple wrappers over a
    /// WebAssembly shared memory can have different lengths while aliasing the same backing.
    byte_len: usize,
    /// Largest byte length the backing has reserved. Ordinary SharedArrayBuffers set this to
    /// their current length; WebAssembly can reserve its declared maximum before exposing a raw
    /// pointer to native code.
    max_len: usize,
}

impl SharedBufferHandle {
    /// Length captured by the SharedArrayBuffer wrapper represented by this handle.
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Current length of the process-shared backing.
    pub fn current_len(&self) -> usize {
        self.backing.lock().unwrap().len()
    }

    /// Maximum length reserved by this capability.
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    /// Reserve stable address space for `max_len` bytes before native code keeps a pointer into
    /// the backing. This never changes the visible SharedArrayBuffer length.
    pub fn reserve_to(&mut self, max_len: usize) -> Result<(), ()> {
        let mut bytes = self.backing.lock().map_err(|_| ())?;
        let len = bytes.len();
        if max_len < len {
            return Err(());
        }
        bytes.try_reserve_exact(max_len - len).map_err(|_| ())?;
        self.max_len = self.max_len.max(max_len);
        Ok(())
    }

    /// Grow the shared backing without moving its allocation. The caller must reserve the final
    /// length first and must synchronize raw-pointer access with [`Self::lock`].
    pub fn grow_to(&mut self, new_len: usize) -> Result<usize, ()> {
        if new_len < self.byte_len || new_len > self.max_len {
            return Err(());
        }
        let mut bytes = self.backing.lock().map_err(|_| ())?;
        if new_len < bytes.len() || new_len > bytes.capacity() {
            return Err(());
        }
        let old_len = bytes.len();
        bytes.resize(new_len, 0);
        self.byte_len = new_len;
        Ok(old_len)
    }

    /// Return a handle whose wrapper length captures the backing's current length.
    pub fn current_view(&self) -> Result<Self, ()> {
        let byte_len = self.backing.lock().map_err(|_| ())?.len();
        if byte_len > self.max_len {
            return Err(());
        }
        Ok(Self {
            id: self.id,
            backing: self.backing.clone(),
            byte_len,
            max_len: self.max_len,
        })
    }

    /// Lock the backing while reading or writing through a native memory view.
    pub fn lock(&self) -> std::sync::LockResult<std::sync::MutexGuard<'_, Vec<u8>>> {
        self.backing.lock()
    }

    /// Stable lock ordering key for code that must lock multiple shared buffers at once.
    pub fn lock_order_key(&self) -> usize {
        Arc::as_ptr(&self.backing) as usize
    }

    /// Whether two handles refer to the same shared bytes.
    pub fn same_backing(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.backing, &other.backing)
    }

    /// Pointer to the shared bytes. The caller must keep a handle alive, reserve enough capacity
    /// before using the pointer, and hold [`Self::lock`] whenever the pointer is accessed.
    pub unsafe fn as_mut_ptr(&self) -> *mut u8 {
        self.backing.lock().unwrap().as_mut_ptr()
    }
}
#[cfg(feature = "parallel")]
impl SharedBufferHandle {
    pub(crate) fn adopt_into(&self, interp: &mut Interp, pointer: usize) {
        let length = self.byte_len;
        interp
            .array_buffers
            .insert(pointer, ByteStore::metadata_only(length).into());
        shared_mem_registry()
            .lock()
            .unwrap()
            .entry(self.id)
            .or_insert_with(|| self.backing.clone());
        interp.shared_buffers.insert(pointer, self.id);
    }
}
pub fn shared_mem_registry() -> &'static Mutex<HashMap<u64, SharedMem>> {
    static R: OnceLock<Mutex<HashMap<u64, SharedMem>>> = OnceLock::new();
    R.get_or_init(|| Mutex::new(Default::default()))
}
pub fn next_shared_id() -> u64 {
    static N: AtomicU64 = AtomicU64::new(1);
    N.fetch_add(1, AtomicOrdering::SeqCst)
}
/// Allocate a fresh shared-memory block of `len` zero bytes; returns its global id.
pub fn alloc_shared_mem(len: usize) -> u64 {
    let id = next_shared_id();
    shared_mem_registry()
        .lock()
        .unwrap()
        .insert(id, Arc::new(Mutex::new(vec![0u8; len])));
    id
}
pub fn shared_mem_get(id: u64) -> Option<SharedMem> {
    shared_mem_registry().lock().unwrap().get(&id).cloned()
}
/// Milliseconds since a fixed process-global instant (for `$262.agent.monotonicNow`).
pub fn monotonic_now_ms() -> f64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    let start = START.get_or_init(std::time::Instant::now);
    start.elapsed().as_secs_f64() * 1000.0
}

/// A futex-like wait table for `Atomics.wait`/`notify`, keyed by `(shared-memory id, byte index)`.
/// Each blocked waiter registers an individual wake handle so `notify` can wake an exact count.
pub type Waiter = Arc<lumen_common::wait::Waiter>;
fn wait_table() -> &'static Mutex<HashMap<(u64, usize), Vec<Waiter>>> {
    static T: OnceLock<Mutex<HashMap<(u64, usize), Vec<Waiter>>>> = OnceLock::new();
    T.get_or_init(|| Mutex::new(Default::default()))
}
/// One step of a synchronous `Atomics.wait`, reported to the hook installed with
/// `Engine::set_atomics_wait_hook`.
pub struct AtomicsWaitEvent {
    pub phase: AtomicsWaitPhase,
    /// Identity of the shared buffer (equal across the agents that share it).
    pub buffer: u64,
    pub byte_index: usize,
    pub value: i128,
    /// The timeout in milliseconds; infinite when the wait has none.
    pub timeout_ms: f64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AtomicsWaitPhase {
    Started,
    NotEqual,
    Woken,
    TimedOut,
}

/// Check the expected memory value and register while holding the waiter-list lock.
/// A concurrent notification cannot slip between the check and registration.
pub fn futex_register_if(id: u64, index: usize, matches: impl FnOnce() -> bool) -> Option<Waiter> {
    let waiter: Waiter = lumen_common::wait::Waiter::new();
    let mut table = wait_table().lock().unwrap();
    if !matches() {
        return None;
    }
    table.entry((id, index)).or_default().push(waiter.clone());
    Some(waiter)
}

/// Block on an already-registered waiter. With `interrupt` the wait gives up (returning `false`)
/// once the flag is set, so the caller can unwind with the termination.
pub fn futex_block(
    waiter: &Waiter,
    id: u64,
    index: usize,
    timeout: Option<std::time::Duration>,
    interrupt: Option<&std::sync::atomic::AtomicBool>,
) -> bool {
    let result = waiter.block(timeout, interrupt);
    // On timeout, remove ourselves from the table (a notify may have already pulled us out).
    if !result {
        let mut table = wait_table().lock().unwrap();
        if let Some(v) = table.get_mut(&(id, index)) {
            v.retain(|w| !Arc::ptr_eq(w, waiter));
            if v.is_empty() {
                table.remove(&(id, index));
            }
        }
    }
    result
}
/// Wake up to `max` (`<0` ⇒ all) waiters on `(id, index)`, returning how many were woken.
pub fn futex_notify(id: u64, index: usize, max: i64) -> u64 {
    let to_wake: Vec<Waiter> = {
        let mut t = wait_table().lock().unwrap();
        if let Some(v) = t.get_mut(&(id, index)) {
            let n = if max < 0 {
                v.len()
            } else {
                (max as usize).min(v.len())
            };
            let waiters = v.drain(0..n).collect();
            if v.is_empty() {
                t.remove(&(id, index));
            }
            waiters
        } else {
            Vec::new()
        }
    };
    let count = to_wake.len() as u64;
    for w in to_wake {
        w.wake();
    }
    count
}

pub type Env = Rc<RefCell<Scope>>;

/// V8's wording for a property read on `null`/`undefined`, which code in the wild matches on
/// (`/Cannot read properties of null/`). The key is named when it is already a primitive; a key
/// that would need coercion is left out, since ToObject(base) throws before ToPropertyKey runs.
/// Bumped by every collection (on any thread): host-object tracers receive it to tell one
/// collection from the next, as a freed object's address can be reused.
pub(crate) static GC_EPOCH: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

impl Interp {
    /// The current async context (see the field).
    pub fn async_context(&self) -> Value {
        self.async_context.clone()
    }

    /// Replace the current async context, returning the previous one.
    pub fn set_async_context(&mut self, context: Value) -> Value {
        std::mem::replace(&mut self.async_context, context)
    }

    /// Install (a callable) or remove the multiple-resolves hook (see the field).
    pub fn set_multiple_resolves_hook(&mut self, hook: Value) {
        self.multiple_resolves_hook = hook.is_callable().then_some(hook);
    }

    /// Queue `error` to be reported as an uncaught exception once the running microtask
    /// checkpoint ends, as a throwing `queueMicrotask` callback is; `false` when the embedder
    /// does not collect such errors.
    pub fn report_task_error(&mut self, error: Value) -> bool {
        let global=Value::Obj(self.global.clone());
        match self.task_errors.as_mut() {
            Some(errors) => {
                errors.push((error,global));
                true
            }
            None => false,
        }
    }

    pub(crate) fn null_read_message(&self, base: &Value, key: Option<&Value>) -> String {
        let base = match base {
            Value::Null => "null",
            _ => "undefined",
        };
        match key {
            Some(Value::Str(k)) => format!("Cannot read properties of {base} (reading '{k}')"),
            Some(Value::Num(n)) => {
                format!(
                    "Cannot read properties of {base} (reading '{}')",
                    self.num_to_str(*n)
                )
            }
            Some(Value::Sym(s)) => format!("Cannot read properties of {base} (reading '{}')", symbol_text(s)),
            _ => format!("Cannot read properties of {base}"),
        }
    }

    /// The property key `key` as messages show it.
    pub(crate) fn key_text<'k>(&self, key: &'k str) -> std::borrow::Cow<'k, str> {
        match self.sym_from_key(key) {
            Some(Value::Sym(s)) if Interp::is_sym_key(key) => symbol_text(&s).into(),
            _ => key.into(),
        }
    }

    /// The TypeError for an iteration over `v`, in V8's words.
    pub(crate) fn not_iterable(&self, v: &Value) -> Abrupt {
        let what = match v {
            Value::Null | Value::Undefined | Value::Empty => {
                format!("{} is not iterable (cannot read property Symbol(Symbol.iterator))", type_name(v))
            }
            Value::Num(n) => format!("{} is not iterable", self.num_to_str(*n)),
            Value::Bool(b) => format!("{b} is not iterable"),
            v => format!("{} is not iterable", type_name(v)),
        };
        self.throw("TypeError", what)
    }
}

#[cfg(feature = "profiler")]
mod call_trace;
mod cpu_sample;
pub(crate) mod frames;
pub(crate) mod stack_trace;
pub use frames::FnFrame;

/// Non-ASCII strings shorter than this are walked from the start instead of indexed.
const STR_INDEX_MIN: usize = 64;

/// Raw state of the last successful regex match, deferred for the legacy `RegExp.$1` statics.
/// `ctor` is the %RegExp% constructor the statics belong to (the realm active at match time).
#[derive(Clone)]
pub(crate) struct RegexpLastMatch {
    pub ctor: Gc,
    pub input: crate::lstr::LStr,
    pub text: Rc<crate::regex::ReText>,
    pub caps: Vec<Option<(usize, usize)>>,
    pub ngroups: usize,
    /// Dead-result regexp operations record only the whole match and defer capture extraction
    /// until a legacy `RegExp.$1`-style accessor actually observes it.
    pub lazy_captures: Option<(Rc<crate::regex::Regex>, usize)>,
}

pub struct Scope {
    pub vars: VarMap,
    pub parent: Option<Env>,
    /// State only `with`, direct eval and module imports need, kept off the common allocation.
    rare: Option<Box<ScopeRare>>,
    /// Unique per scope allocation (see `value::register_scope`): lets the per-site name cache
    /// tell a live environment from a later one reusing its address.
    pub serial: u64,
    /// The outermost scope of the chain, which `parent` keeps alive; null when it is this one.
    /// It names the realm the scope belongs to (see [`scope_root`]).
    root: *const RefCell<Scope>,
}

#[derive(Default)]
struct ScopeRare {
    /// For a `with (obj)` block: identifier resolution checks `obj`'s properties before the parent.
    with_obj: Option<Value>,
    /// Names declared *lexically* at this scope's own level (let/const/using/class), recorded by
    /// direct eval: a function body scope holds both hoisted vars and body-level lexicals, and a
    /// sloppy direct eval's var/lexical conflict check needs to tell them apart.
    lexical_names: Vec<Rc<str>>,
    /// Live module imports: reads/writes of a binding flagged `import` redirect to
    /// `(exporter scope, local name)`.
    imports: Vec<(Rc<str>, (Env, String))>,
}

/// [`Scope`] flags, stored in the spare bytes of its [`VarMap`].
pub(crate) const SCOPE_UNDER_WITH: u8 = 1;
pub(crate) const SCOPE_VAR_BOUNDARY: u8 = 2;
pub(crate) const SCOPE_CATCH_PARAM: u8 = 4;

impl Scope {
    fn new(vars: VarMap, parent: Option<Env>, flags: u8, rare: Option<Box<ScopeRare>>) -> Scope {
        let root = parent.as_ref().map_or(std::ptr::null(), scope_root);
        let mut s = Scope {
            vars,
            parent,
            rare,
            serial: 0,
            root,
        };
        s.vars.set_scope_flags(flags);
        s
    }

    fn rare_mut(&mut self) -> &mut ScopeRare {
        self.rare.get_or_insert_with(Default::default)
    }

    /// The object of a `with (obj)` scope.
    #[inline]
    pub fn with_obj(&self) -> Option<&Value> {
        self.rare.as_ref()?.with_obj.as_ref()
    }

    /// Drop the references to other heap nodes held outside the binding map and parent link (a
    /// `with` object, module import targets), returning the import targets so the caller can
    /// release them once this scope is no longer borrowed.
    pub(crate) fn clear_rare_edges(&mut self) -> Vec<(Rc<str>, (Env, String))> {
        match &mut self.rare {
            Some(r) => {
                r.with_obj = None;
                std::mem::take(&mut r.imports)
            }
            None => Vec::new(),
        }
    }

    /// `true` when this scope or ANY ancestor is a `with` scope (propagated at construction).
    /// Compiled tiers refuse to run a body whose closure chain is under a `with`: the VM's
    /// free-name ops re-resolve at execution time, but a with-object binding can appear or
    /// vanish between the spec's reference resolution and the store (e.g. `x = (delete env.x,
    /// 0)`) — the tree-walker models that; the ops don't.
    #[inline]
    pub fn under_with(&self) -> bool {
        self.vars.scope_flags() & SCOPE_UNDER_WITH != 0
    }

    /// `true` if this is a *variable* environment (a function body scope, the global scope, or an
    /// `eval` scope) — the target for `var`/function hoisting. Block, `with`, and function
    /// *parameter* scopes are `false`, so a sloppy direct `eval` hoists its vars past them into
    /// the nearest enclosing variable environment (see EvalDeclarationInstantiation).
    #[inline]
    pub fn var_boundary(&self) -> bool {
        self.vars.scope_flags() & SCOPE_VAR_BOUNDARY != 0
    }

    /// `true` for a `catch` clause's parameter environment. A sloppy direct `eval`'s
    /// EvalDeclarationInstantiation walk skips it, so `eval("var e")` inside `catch (e) { … }` is
    /// allowed (the web-compatibility carve-out for VariableStatements in catch blocks).
    #[inline]
    pub fn catch_param(&self) -> bool {
        self.vars.scope_flags() & SCOPE_CATCH_PARAM != 0
    }

    /// Replace the binding map, keeping the scope's flags.
    pub(crate) fn set_vars(&mut self, vars: VarMap) {
        let flags = self.vars.scope_flags();
        self.vars = vars;
        self.vars.set_scope_flags(flags);
    }

    pub fn lexical_names(&self) -> std::slice::Iter<'_, Rc<str>> {
        self.rare
            .as_ref()
            .map_or(&[][..], |r| &r.lexical_names[..])
            .iter()
    }

    /// `name` is the same `Rc` the binding is keyed by, so the list costs a pointer per name.
    pub fn push_lexical_name(&mut self, name: Rc<str>) {
        let names = &mut self.rare_mut().lexical_names;
        if names.len() == names.capacity() {
            names.reserve_exact(1);
        }
        names.push(name);
    }

    /// The `(exporter scope, local name)` a binding flagged `import` reads through to.
    pub(crate) fn import_of(&self, name: &str) -> Option<&(Env, String)> {
        let r = self.rare.as_ref()?;
        r.imports.iter().find(|(n, _)| &**n == name).map(|(_, t)| t)
    }

    /// Every live import target (for the cycle collector).
    pub(crate) fn import_envs(&self) -> impl Iterator<Item = &Env> {
        self.rare
            .iter()
            .flat_map(|r| r.imports.iter().map(|(_, (e, _))| e))
    }

    /// Bind `name` as a live import of `local` in `src_env`.
    pub(crate) fn link_import(&mut self, name: &str, src_env: Env, local: String) {
        let imports = &mut self.rare_mut().imports;
        imports.retain(|(n, _)| &**n != name);
        imports.push((Rc::from(name), (src_env, local)));
        let mut b = Binding::data(Value::Undefined, false, true);
        b.import = true;
        self.vars.insert(name, b);
    }
}

#[derive(Clone)]
pub struct Binding {
    pub value: Value,
    pub mutable: bool,
    /// `false` while a `let`/`const` is in its temporal dead zone.
    pub initialized: bool,
    /// A live module import: reads/writes redirect to the scope's [`Scope::import_of`] entry.
    pub import: bool,
    /// `true` for a `var`/function binding created by a sloppy `eval` (CreateMutableBinding with
    /// `deletable` set): `delete <name>` may remove it, unlike ordinary declarations.
    pub deletable: bool,
    /// For an *immutable* binding (`mutable == false`): whether it was created strict. A `const`
    /// (CreateImmutableBinding(_, true)) always throws on reassignment; a named function
    /// expression's own name (CreateImmutableBinding(_, false)) is a silent no-op in sloppy code
    /// and throws only under strict mode. Irrelevant when `mutable` is true.
    pub strict_immutable: bool,
}

const _: () = assert!(std::mem::size_of::<Binding>() == 24);
#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<Scope>() == 64);

impl Binding {
    pub(crate) fn data(value: Value, mutable: bool, initialized: bool) -> Binding {
        Binding {
            value,
            mutable,
            initialized,
            import: false,
            deletable: false,
            // An immutable binding created through this helper (const/TDZ) is strict by default.
            strict_immutable: !mutable,
        }
    }
}

use crate::value::{register_scope, scope_registry_len, scope_registry_prune};

fn alloc_scope(scope: Scope) -> Env {
    let _mem = crate::memstats::enter_refining(crate::memstats::Cat::Scopes);
    let e = Rc::new(RefCell::new(scope));
    register_scope(&e);
    e
}

fn inherited_with(parent: &Option<Env>) -> u8 {
    if parent.as_ref().is_some_and(|p| p.borrow().under_with()) {
        SCOPE_UNDER_WITH
    } else {
        0
    }
}

pub fn new_scope(parent: Option<Env>) -> Env {
    let flags = inherited_with(&parent);
    alloc_scope(Scope::new(Default::default(), parent, flags, None))
}

/// A *variable* environment: the hoisting target for `var`/function declarations (function body,
/// global, or `eval` scope). See [`Scope::var_boundary`].
pub fn new_var_scope(parent: Option<Env>) -> Env {
    new_var_scope_with_capacity(parent, 0)
}

pub(crate) fn new_var_scope_with_capacity(parent: Option<Env>, capacity: usize) -> Env {
    new_var_scope_with_bindings(parent, VarMap::with_capacity(capacity))
}

pub(crate) fn new_var_scope_with_bindings(parent: Option<Env>, vars: VarMap) -> Env {
    let flags = inherited_with(&parent) | SCOPE_VAR_BOUNDARY;
    alloc_scope(Scope::new(vars, parent, flags, None))
}

/// A `catch (e)` parameter environment: like a block scope, but flagged so a sloppy direct `eval`'s
/// var-hoisting walk skips it (see [`Scope::catch_param`]).
pub fn new_catch_scope(parent: Env) -> Env {
    let parent = Some(parent);
    let flags = inherited_with(&parent) | SCOPE_CATCH_PARAM;
    alloc_scope(Scope::new(Default::default(), parent, flags, None))
}

/// A `with (obj)` environment: identifier lookups consult `obj` before the enclosing scope.
pub fn new_with_scope(parent: Env, obj: Value) -> Env {
    // Binding lookups read the object's property map: a split view becomes an Array first.
    crate::split_view::unview_val(&obj);
    let rare = Box::new(ScopeRare {
        with_obj: Some(obj),
        ..Default::default()
    });
    alloc_scope(Scope::new(
        Default::default(),
        Some(parent),
        SCOPE_UNDER_WITH,
        Some(rare),
    ))
}

/// Walk up from `env` to the nearest variable environment (function body, global, or `eval` scope) —
/// the scope a `var`/function declaration hoists into. Falls back to the outermost scope.
pub fn nearest_var_env(env: &Env) -> Env {
    let mut cur = env.clone();
    loop {
        if cur.borrow().var_boundary() {
            return cur;
        }
        let parent = cur.borrow().parent.clone();
        match parent {
            Some(p) => cur = p,
            None => return cur,
        }
    }
}

/// A non-local completion. Expressions only raise `Throw`; the rest flow out of statements.
pub enum Abrupt {
    Throw(Value),
    Return(Value),
    /// Break/Continue carry the completion value threaded so far by the enclosing statement list
    /// (`Value::Empty` when none), per the spec's UpdateEmpty bookkeeping.
    Break(Option<String>, Value),
    Continue(Option<String>, Value),
}

pub type Completion = Result<Value, Abrupt>;

/// UpdateEmpty: replace an EMPTY statement-completion value with `undefined`.
pub(crate) fn update_empty(v: Value) -> Value {
    match v {
        Value::Empty => Value::Undefined,
        other => other,
    }
}

/// UpdateEmpty for an abrupt completion: fill an empty break/continue value with `v`.
pub(crate) fn update_abrupt_empty(a: Abrupt, v: Value) -> Abrupt {
    match a {
        Abrupt::Break(l, Value::Empty) => Abrupt::Break(l, v),
        Abrupt::Continue(l, Value::Empty) => Abrupt::Continue(l, v),
        other => other,
    }
}

/// The GlobalSymbolRegistry (`Symbol.for`): shared by every realm (incl. ShadowRealms).
pub(crate) type SymRegistry = RefCell<HashMap<String, Rc<crate::value::SymbolData>>>;

thread_local! {
    static SYM_FOR: SymRegistry = RefCell::new(Default::default());
    /// On a coroutine worker thread, the registry of the thread driving it (see
    /// [`sym_for_enter`]); null elsewhere.
    static SYM_FOR_DRIVER: std::cell::Cell<*const SymRegistry> =
        const { std::cell::Cell::new(std::ptr::null()) };
}

/// Run `f` on this thread's registry: its own, or on a coroutine worker the driver's.
fn with_sym_for<T>(f: impl FnOnce(&SymRegistry) -> T) -> T {
    let driver = SYM_FOR_DRIVER.with(|d| d.get());
    if driver.is_null() {
        SYM_FOR.with(f)
    } else {
        // SAFETY: set by `sym_for_enter` to the driving thread's registry, which outlives the
        // coroutine (the driver's thread owns the engine), and only this thread runs while the
        // driver is parked (the coroutine handoff is strict ping-pong).
        f(unsafe { &*driver })
    }
}

/// The registry this thread's code uses, for a coroutine body it hands to a worker thread.
pub(crate) fn sym_for_handle() -> *const SymRegistry {
    let driver = SYM_FOR_DRIVER.with(|d| d.get());
    if driver.is_null() {
        SYM_FOR.with(|m| m as *const SymRegistry)
    } else {
        driver
    }
}

/// Make this (coroutine worker) thread use `registry` ([`sym_for_handle`] of its driver), or
/// its own again for null; returns the previous setting.
pub(crate) fn sym_for_enter(registry: *const SymRegistry) -> *const SymRegistry {
    SYM_FOR_DRIVER.with(|d| d.replace(registry))
}

/// Reset the `Symbol.for` registry (a fresh Engine starts a fresh agent, but ShadowRealms and
/// synthesized realms inside one engine keep sharing it).
pub(crate) fn sym_for_reset() {
    with_sym_for(|m| m.borrow_mut().clear());
}

/// Look up a `Symbol.for` registry entry.
pub(crate) fn sym_for_get(key: &str) -> Option<Rc<crate::value::SymbolData>> {
    with_sym_for(|m| m.borrow().get(key).cloned())
}

/// Register a `Symbol.for` symbol.
pub(crate) fn sym_for_insert(key: String, sym: Rc<crate::value::SymbolData>) {
    with_sym_for(|m| {
        m.borrow_mut().insert(key, sym);
    });
}

/// Whether `sym` is a registered `Symbol.for` symbol (Symbol.keyFor's check).
pub(crate) fn sym_for_contains(sym: &Rc<crate::value::SymbolData>) -> bool {
    with_sym_for(|m| m.borrow().values().any(|r| Rc::ptr_eq(r, sym)))
}

/// The registry key of a registered symbol, if any.
pub(crate) fn sym_for_key_of(sym: &Rc<crate::value::SymbolData>) -> Option<String> {
    with_sym_for(|m| {
        m.borrow()
            .iter()
            .find(|(_, r)| Rc::ptr_eq(r, sym))
            .map(|(k, _)| k.clone())
    })
}

/// Extract the thrown value from an abrupt completion (non-throw completions surface as undefined).
pub fn abrupt_value(a: Abrupt) -> Value {
    match a {
        Abrupt::Throw(v) => v,
        _ => Value::Undefined,
    }
}

/// How [`Interp::bind_pattern`] should bind the identifiers it reaches.
#[derive(Clone, Copy)]
pub enum BindMode {
    /// `var` — assign to the (already-hoisted) function-scoped binding.
    Var,
    /// `let`/`const` — create a fresh lexical binding (`true` = const).
    Lexical(bool),
}

/// Top-level lexically-declared names of a block body (`let`/`const`/`class`) — used by Annex B.3.3
/// to decide whether a synthesized block-function var binding would conflict.
fn block_lexical_names(stmts: &[Stmt]) -> Vec<String> {
    let mut out = Vec::new();
    for s in stmts {
        match s {
            Stmt::VarDecl {
                kind: DeclKind::Let | DeclKind::Const,
                decls,
            } => {
                for (pat, _) in decls {
                    pattern_idents(pat, &mut out);
                }
            }
            Stmt::ClassDecl(class) => {
                if let Some(n) = &class.name {
                    out.push(n.clone());
                }
            }
            _ => {}
        }
    }
    out
}

/// BoundNames of a formal parameter list.
pub(crate) fn param_bound_names(params: &[Param]) -> Vec<String> {
    let mut out = Vec::new();
    for p in params {
        pattern_idents(&p.pattern, &mut out);
    }
    out
}

/// Push `added` names onto the Annex B blocked list (dedup'd); returns how many were pushed so
/// the caller can truncate back when leaving the scope.
fn push_blocked(blocked: &mut Vec<String>, added: Vec<String>) -> usize {
    let mut pushed = 0;
    for x in added {
        if !blocked.iter().any(|b| b == &x) {
            blocked.push(x);
            pushed += 1;
        }
    }
    pushed
}

/// Unwrap an `export <decl>` / `export default <decl>` to the declaration it wraps (so the hoisting
/// and lexical-declaration passes treat them like ordinary declarations).
pub fn unwrap_export(stmt: &Stmt) -> &Stmt {
    match stmt {
        Stmt::ExportDecl(inner) | Stmt::ExportDefault(inner) => inner,
        other => other,
    }
}

/// Collect every identifier bound by a pattern (for `var` hoisting and TDZ pre-declaration).
pub fn pattern_idents(pat: &Pattern, out: &mut Vec<String>) {
    match pat {
        Pattern::Ident(n) => out.push(n.clone()),
        Pattern::Array(elems) => {
            for e in elems {
                match e {
                    ArrayPatElem::Hole => {}
                    ArrayPatElem::Elem { pattern, .. } => pattern_idents(pattern, out),
                    ArrayPatElem::Rest(p) => pattern_idents(p, out),
                }
            }
        }
        Pattern::Object(o) => {
            for p in &o.props {
                pattern_idents(&p.value, out);
            }
            if let Some(r) = &o.rest {
                out.push(r.clone());
            }
        }
        Pattern::Member(_) => {}
    }
}

/// Whether a formal parameter list "contains an expression" (ECMAScript ContainsExpression): a
/// default initializer or a destructuring pattern with a default/computed key. When true, the callee
/// gets a separate parameter Environment Record distinct from the body's variable environment, so a
/// direct `eval` in a parameter default cannot leak bindings into the body (and `arguments`/params
/// live in a scope the body's `var` hoisting sits below).
pub fn params_have_expr(params: &[Param]) -> bool {
    params
        .iter()
        .any(|p| p.default.is_some() || pattern_has_expr(&p.pattern))
}

fn pattern_has_expr(pat: &Pattern) -> bool {
    match pat {
        Pattern::Ident(_) | Pattern::Member(_) => false,
        Pattern::Array(elems) => elems.iter().any(|e| match e {
            ArrayPatElem::Hole => false,
            ArrayPatElem::Elem { pattern, default } => {
                default.is_some() || pattern_has_expr(pattern)
            }
            ArrayPatElem::Rest(p) => pattern_has_expr(p),
        }),
        Pattern::Object(o) => o.props.iter().any(|p| {
            p.default.is_some()
                || matches!(p.key, PropKey::Computed(_))
                || pattern_has_expr(&p.value)
        }),
    }
}

/// One megamorphic-stub-cache entry (see [`Interp::stub_cache`]): the derived resolution for a
/// (receiver shape, site name pointer) pair. `name` is the identity of the *site's* interned
/// name `Rc<str>` data pointer — two sites reading the same property text through different
/// `Rc`s simply use separate entries. The default (`name: 0`) can't match a real probe.
#[derive(Clone, Copy)]
pub(crate) struct StubEntry {
    pub(crate) name: usize,
    pub(crate) st: crate::bytecode::IcState,
}

impl Default for StubEntry {
    fn default() -> StubEntry {
        StubEntry {
            name: 0,
            st: crate::bytecode::IcState {
                recv_shape: 0,
                holder_shape: 0,
                slot: 0,
                depth: crate::bytecode::IC_EMPTY,
                mid_ok: 0,
                mid_shape: 0,
                mid2_shape: 0,
            },
        }
    }
}

/// Stub-cache capacities (powers of two): the starting size and the cap, 4096 entries = 128 KiB.
const STUB_CACHE_MIN: usize = 256;
const STUB_CACHE_MAX: usize = 4096;

/// The table index for a (receiver shape, name pointer) pair. The name pointer's low bits are
/// alignment zeros; shift them off before mixing so they contribute entropy.
#[inline(always)]
fn stub_slot(shape: u32, name: &str, len: usize) -> usize {
    let n = name.as_ptr() as usize >> 3;
    (shape as usize ^ n ^ (n >> 7)) & (len - 1)
}

impl Interp {
    #[inline(always)]
    fn stub_entry(&self, shape: u32, name: &str) -> StubEntry {
        let table = self.stub_cache.borrow();
        table[stub_slot(shape, name, table.len())].get()
    }

    /// Record a derived entry. The table starts small and grows (dropping its entries, which
    /// are only a cache) once the stores since the last growth outnumber its slots several
    /// times over, so a realm that rarely goes megamorphic never pays for the full table.
    fn stub_store(&self, shape: u32, name: &str, entry: StubEntry) {
        let stores = self.stub_stores.get() + 1;
        let len = {
            let table = self.stub_cache.borrow();
            table[stub_slot(shape, name, table.len())].set(entry);
            table.len()
        };
        if len >= STUB_CACHE_MAX || (stores as usize) < len * 4 {
            self.stub_stores.set(stores);
            return;
        }
        let grown = vec![std::cell::Cell::new(StubEntry::default()); len * 4].into_boxed_slice();
        grown[stub_slot(shape, name, grown.len())].set(entry);
        *self.stub_cache.borrow_mut() = grown;
        self.stub_stores.set(0);
    }
}

/// The part of the engine's state that every call saves, sets for the function it enters and puts
/// back: one word, so that a call moves it as one ([`CallFlags::word`]).
#[derive(Clone, Copy, Default)]
#[repr(C, align(8))]
pub(crate) struct CallFlags {
    /// Current strict-mode flag (pushed/popped around function bodies).
    pub(crate) strict: bool,
    /// True while executing a body where `return f(...)` is a proper tail call (a strict,
    /// ordinary, non-constructor function).
    pub(crate) tco_ok: bool,
    /// True while a native constructor is being invoked via `new` (lets e.g. `Number`/`String`
    /// build a wrapper object instead of returning a primitive).
    pub(crate) constructing: bool,
    /// True while class field initializer code runs: a direct eval from there may not contain an
    /// `arguments` reference (arrows inherit the context; ordinary functions clear it).
    pub(crate) in_field_init_code: bool,
    /// True while statements *directly* in an async generator's body run (nested ordinary
    /// functions clear it; arrows inherit): `return <expr>` awaits its value only there.
    pub(crate) in_async_gen_body: bool,
    /// Always `false`: with these every byte of the word is a flag.
    rest: [bool; 3],
}

impl CallFlags {
    const STRICT: u64 = CallFlags { strict: true, ..CallFlags::NONE }.word();
    const TCO: u64 = CallFlags { tco_ok: true, ..CallFlags::NONE }.word();
    const CLASS_CODE: u64 = CallFlags { in_field_init_code: true, in_async_gen_body: true, ..CallFlags::NONE }.word();
    const NONE: CallFlags = CallFlags {
        strict: false,
        tco_ok: false,
        constructing: false,
        in_field_init_code: false,
        in_async_gen_body: false,
        rest: [false; 3],
    };
    /// The bits of [`word`](Self::word) that can be set.
    const BITS: u64 = CallFlags {
        strict: true,
        tco_ok: true,
        constructing: true,
        in_field_init_code: true,
        in_async_gen_body: true,
        rest: [false; 3],
    }
    .word();

    /// All flags as one word.
    #[inline(always)]
    const fn word(self) -> u64 {
        // SAFETY: eight bytes, each a `bool`.
        unsafe { std::mem::transmute(self) }
    }

    /// The flags of `word` (its [`BITS`](Self::BITS); the others are ignored).
    #[inline(always)]
    fn from_word(word: u64) -> CallFlags {
        // SAFETY: every byte is 0 or 1 after the mask.
        unsafe { std::mem::transmute(word & Self::BITS) }
    }

    /// The flags in the body of an ordinary function called (not constructed) from code with
    /// these flags.
    #[inline(always)]
    pub(crate) fn of_call(self, strict: bool, arrow: bool) -> CallFlags {
        let own = if strict { Self::STRICT | Self::TCO } else { 0 };
        let kept = if arrow { self.word() & Self::CLASS_CODE } else { 0 };
        Self::from_word(own | kept)
    }
}

pub struct Interp {
    pub(crate) global: Gc,
    /// The `[[IsHTMLDDA]]` objects (`document.all`, `$262.IsHTMLDDA`): `typeof` "undefined", falsy,
    /// loosely equal to null and undefined. Each has a clear `ic_plain`.
    pub(crate) html_dda: Vec<crate::value::WeakGc>,
    /// The realm's published global-this value. Usually this is the backing global; host realms
    /// may use a registered WindowProxy while name resolution still targets `global`.
    pub(crate) global_this: Value,
    pub(crate) global_env: Env,
    pub(crate) object_proto: Gc,
    pub(crate) function_proto: Gc,
    pub(crate) array_proto: Gc,
    pub(crate) string_proto: Gc,
    pub(crate) number_proto: Gc,
    pub(crate) boolean_proto: Gc,
    pub(crate) symbol_proto: Gc,
    pub(crate) error_protos: ProtoMap,
    /// Monotonic id source + registry for live symbols (so a symbol used as a property key can be
    /// recovered for `Object.getOwnPropertySymbols`). `sym_for` backs the `Symbol.for` registry.
    pub(crate) sym_counter: u64,
    pub(crate) sym_registry: crate::fasthash::FastMap<u64, Rc<SymbolData>>,

    pub(crate) console: Vec<String>,
    /// The switches a call saves and sets for the function it enters.
    pub(crate) flags: CallFlags,
    /// Execution tier (env `LUMEN_TIER`, CLI `--tier`, [`Engine::set_tier`]). `Bytecode` is the
    /// default; `Interp` is the reference tree-walker, opt-in via `LUMEN_TIER=interp`.
    pub(crate) tier: crate::bytecode::Tier,
    /// Calls before an eligible function tier-ups to bytecode (env `LUMEN_TIER_THRESHOLD`).
    pub(crate) tier_threshold: u32,
    /// Compile generators and async functions at their first call: the tree-walker runs them on
    /// threads of their own (see [`crate::coroutine`]).
    pub(crate) eager_coroutines: bool,
    /// Recycled (slots, operand stack) buffers for bytecode-VM activations, so a hot call tree
    /// doesn't allocate two `Vec`s per call (see `bytecode::run`).
    pub(crate) vm_pool: lumen_vm::exec::FramePool<Value>,
    /// Recycled inline-frame stacks for `bytecode::drive_vm` (bytecode→bytecode calls run as
    /// frames on the caller's loop), so a root run doesn't allocate one per call tree.
    pub(crate) vm_frame_pool: lumen_vm::exec::Pool<Vec<crate::bytecode::InlineFrame>, 16>,
    /// Recycled single frame records for `bytecode::call_compiled` (`Interp::call`'s shortcut),
    /// boxed so taking and returning one moves a pointer rather than the record.
    pub(crate) vm_frame_one: lumen_vm::exec::Pool<Box<crate::bytecode::InlineFrame>, 64>,
    /// JS on the shared loop (`bytecode::shared`).
    #[cfg(feature = "compiler")]
    pub(crate) vm_shared: crate::bytecode::shared::State,
    /// Megamorphic stub cache: a global open-addressed table keyed by (receiver shape, site name
    /// pointer) holding the last derived [`crate::bytecode::IcState`] for that pair. Probed when
    /// both of a site's ways miss, so a site rotating through more receiver shapes than it has
    /// ways (constraint hierarchies, visitor patterns) still resolves by shape compares instead
    /// of re-walking the chain with hashed key lookups. Entries are validated by the same live
    /// shape probe as the per-site ways, so stale entries are misses, never wrong hits — the
    /// table needs no invalidation.
    pub(crate) stub_cache: std::cell::RefCell<Box<[std::cell::Cell<StubEntry>]>>,
    /// Stores into [`Interp::stub_cache`] since it last grew.
    stub_stores: std::cell::Cell<u32>,
    /// Prototype pins for property-*creation* inline caches (see
    /// [`crate::bytecode::IC_CREATE`]), keyed by prototype identity. Creation states rotate
    /// through a site's normal polymorphic ways, so tying a pin to a physical cache cell would
    /// break when `ic_insert` demotes that state. The Weak prevents allocator ABA while any
    /// cached state compares the encoded raw prototype address.
    pub(crate) creation_pins: crate::fasthash::FastMap<usize, crate::value::WeakGc>,
    /// The coroutine body currently executing through this interpreter (0 = the main driver);
    /// stamps `FnFrame::coro` so a dead worker's frames can be evicted precisely.
    pub(crate) cur_coro: u32,
    /// Realm-wide proof that no Proxy has been created. Raw prototype-chain walks read it live;
    /// side-table exotics are guarded per receiver by `Object::ic_plain`.
    pub(crate) inline_ic_safe: std::cell::Cell<bool>,
    /// Recently indexed non-ASCII strings' UTF-16 position indexes (see [`crate::str_index`]),
    /// keyed by string identity: the held `LStr` pins the pointer and keeps the string shared,
    /// so it is never appended to in place under its index. Small LRU (the hot case is one big
    /// source string scanned a unit at a time), emptied by every collection.
    pub(crate) str_units: Vec<(crate::lstr::LStr, crate::str_index::UnitIndex)>,
    /// Prepared regex subjects keyed by string identity and Unicode mode. The retained `LStr`
    /// pins each pointer, making the integer key ABA-safe. This cache is deliberately larger
    /// than the tiny UTF-16 indexing LRU: web workloads commonly prepare thousands of immutable
    /// strings once and run several regexp passes over the same working set.
    pub(crate) re_texts:
        crate::fasthash::FastMap<(usize, bool), (crate::lstr::LStr, Rc<crate::regex::ReText>)>,
    /// Bytes pinned by `re_texts` (subject strings plus element vectors).
    pub(crate) re_texts_bytes: usize,
    /// The last short subject viewed (see [`Interp::re_text`]).
    pub(crate) re_text_last: Option<(crate::lstr::LStr, Rc<crate::regex::ReText>)>,
    /// The last successful `exec` match, kept raw for the legacy `RegExp.$1`-style statics:
    /// the 14 strings materialize into the constructor's hidden props only when an accessor
    /// actually reads them (see `builtins::flush_regexp_legacy`), not on every match.
    pub(crate) regexp_last: Option<RegexpLastMatch>,
    /// Live interpreter recursion depth (expression eval + calls). Bounded by [`MAX_EVAL_DEPTH`]
    /// so runaway recursion throws a RangeError instead of overflowing the native stack.
    pub(crate) depth: u32,
    /// The depth at which fast call paths (and JIT direct calls, which have no native stack
    /// check) defer to [`Interp::call`]; refreshed there from the native stack headroom (see
    /// [`Interp::stack_guard`]). 0 forces the next call through the checked path.
    pub(crate) depth_limit: u32,
    /// Shared one-code-unit strings for units below 256, filled on first use (see
    /// [`Interp::unit_lstr`]).
    pub(crate) unit_strs: [Option<crate::lstr::LStr>; 256],
    /// Recursion ceiling for this realm; [`MAX_EVAL_DEPTH`] unless the embedder lowered it.
    pub(crate) max_depth: u32,
    /// Per-class metadata (instance fields + whether the class extends another), keyed by the
    /// constructor object's pointer (`Rc::as_ptr(..) as usize`). Lets `construct`/`super` run field
    /// initializers without attaching engine data to the `Object` itself.
    pub(crate) class_info: crate::fasthash::FastMap<usize, ClassInfo>,
    /// Constructor templates of plain constructor functions, keyed by the `Function`'s address
    /// (kept alive by the entry). See [`crate::bytecode::ctor_plan`].
    pub(crate) ctor_plans: crate::fasthash::FastMap<
        usize,
        (
            Rc<Function>,
            Option<Rc<crate::bytecode::ctor_plan::CtorPlan>>,
        ),
    >,
    /// The last constructor whose plan was looked up (a weak handle: its address stays unique).
    pub(crate) plan_cache: Option<(
        crate::value::WeakGc,
        Rc<crate::bytecode::ctor_plan::CtorPlan>,
    )>,
    /// Direct-mapped cache of resolved `new F(..)` constructions, keyed by the constructor's
    /// address (see [`crate::bytecode::ctor_plan::NewEntry`]).
    pub(crate) new_cache: Vec<Option<crate::bytecode::ctor_plan::NewEntry>>,
    /// The global `eval` function object, so a *direct* eval call (`eval(src)` by that name) can be
    /// distinguished from an indirect one and run in the caller's scope.
    pub(crate) eval_fn: Option<Gc>,
    /// Object pointers of every function tagged `__eval_realm` (each realm's `eval`): the
    /// pre-filter `call_dispatch` checks before the property lookup, so ordinary calls skip it.
    pub(crate) eval_realm_fns: crate::fasthash::FastSet<usize>,
    /// The "no-elements-on-array-protos" protector: `(epoch, clean)` — while `epoch` matches the
    /// live [`crate::value::proto_epoch`], `clean` says the canonical `Array.prototype` →
    /// `Object.prototype` chain has no canonical-index own keys, no exotic hops, and terminates
    /// at `Object.prototype`. The dense `push` fast path needs this proof: an indexed accessor
    /// on the chain must intercept the append (OrdinarySet), so the fast path stands down when
    /// the proof lapses. Every defineProperty / proto swap / structural change to a marked
    /// prototype bumps the epoch, forcing a re-verify.
    pub(crate) elems_protector: std::cell::Cell<(u32, bool)>,
    /// `Symbol.iterator`, cached so the iterator protocol can look up `obj[@@iterator]` cheaply.
    pub(crate) iterator_sym: Option<Rc<SymbolData>>,
    /// Well-known symbols, minted once per Interp — additional realms (`$262.createRealm()`) reuse
    /// them so `@@iterator` etc. have the same identity cross-realm, as the spec requires.
    /// Well-known symbol descriptors and their internal property-map keys. The key is formatted
    /// once when the symbol is minted; protocol dispatch clones this `Rc<str>` instead of
    /// repeatedly walking `%Symbol%` and allocating `"\0{id}"` strings.
    pub(crate) wk_syms: Vec<(&'static str, Value, Rc<str>)>,
    /// Set while a `?.` link in the current optional chain saw a nullish base, so the rest of the
    /// chain short-circuits to `undefined`. Reset at each `OptionalChain` boundary.
    pub(crate) short_circuit: bool,
    /// The `import.meta` object for the module currently executing (None in script code).
    pub(crate) import_meta: Option<Value>,
    /// Default referrer for a bare `import()` in script code (so relative specifiers resolve).
    pub(crate) import_base: String,
    pub(crate) classic_script_context: Option<Rc<crate::ClassicScriptContext>>,
    /// Persistent body caches of the classic scripts run through `run_classic_script_cached`
    /// with recording on, by base URL.
    pub(crate) script_caches: Vec<(String, Rc<crate::snapshot::BodyCache>)>,
    /// Loaded module namespace objects, keyed by canonical specifier (for `import()` + caching).
    pub(crate) modules: crate::modules::SettingsModuleMap<Value>,
    /// Full module records (parsed body, environment, resolved export tables, evaluation status),
    /// keyed by canonical specifier. Drives the two-phase Instantiate/Evaluate module linking.
    pub(crate) module_recs: crate::modules::SettingsModuleMap<crate::modules::ModuleRec>,
    /// Host module loader: `(specifier, referrer, attr_type)` → `(canonical_key, source)`.
    /// `attr_type` is the import's `with { type: ... }` attribute — an attribute-aware host
    /// returns RAW file contents for `json`/`text`/`bytes` (binary latin-1-decoded, one char per
    /// byte) and the engine synthesizes the wrapper module; attribute-blind hosts ignore it.
    #[allow(clippy::type_complexity)]
    pub(crate) module_loader:
        Option<Rc<dyn Fn(&str, &str, Option<&str>) -> Option<(String, String)>>>,
    /// Optional asynchronous module request bridge used by browser embedders.
    #[allow(clippy::type_complexity)]
    pub(crate) async_module_import_handlers: std::collections::HashMap<usize, Rc<dyn Fn(crate::AsyncModuleImportRequest)>>,
    pub(crate) module_api_bases: std::collections::HashMap<usize, Rc<dyn Fn() -> String>>,
    pub(crate) import_maps: std::collections::HashMap<usize, lumen_common::import_maps::SharedImportMap>,
    pub(crate) module_fetch_loaders: std::collections::HashMap<usize, Rc<dyn Fn(crate::ModuleFetchRequest) -> Option<crate::ModuleFetchResult>>>,
    pub(crate) module_synthetic_factories: std::collections::HashMap<usize,std::collections::HashMap<String,crate::modules::ModuleSyntheticFactory>>,
    pub(crate) pending_async_module_imports:
        std::collections::HashMap<u64, (crate::AsyncModuleImportRequest, Value, Gc)>,
    pub(crate) next_async_module_import_id: u64,
    pub(crate) jsx_options: crate::parser::JsxOptions,
    #[allow(clippy::type_complexity)]
    pub(crate) jsx_options_loader:
        Option<Rc<dyn Fn(&str, &crate::JsxOptions) -> Result<crate::JsxOptions, String>>>,
    pub(crate) jsx_module_keys: crate::fasthash::FastMap<String, bool>,
    /// Live module-namespace state keyed by the namespace object's pointer: for each exported name,
    /// how to read its current value (a live binding in some module scope, or a static value for a
    /// star-as namespace re-export). Namespace property reads consult this so they stay live.
    pub(crate) module_ns: crate::fasthash::FastMap<
        usize,
        crate::fasthash::FastMap<String, crate::modules::NsBinding>,
    >,
    /// Backing store for Map/Set/WeakMap/WeakSet instances (ordered entries), keyed by the object's
    /// pointer — the engine analogue of an internal `[[MapData]]` slot.
    pub(crate) map_data:
        crate::fasthash::FastMap<usize, crate::builtins::collection_data::CollectionData>,
    /// Prototypes for builtins created after `new()` (Map/Set/Date/...), looked up by name so their
    /// native constructors can stamp the right `[[Prototype]]`.
    pub(crate) extra_protos: ProtoMap,
    /// Shape-keyed memo state for the language fast paths (`eval::fastpaths`).
    pub(crate) lang: crate::eval::fastpaths::LangCaches,
    /// The TypedArray `length`/`byteLength`/`byteOffset`/`buffer` read guard (`ta_meta`).
    pub(crate) ta_meta: ta_meta::TaMetaCaches,
    /// ArrayBuffer byte storage (the shared `lumen_common::buffer::ByteStore`), keyed by the
    /// ArrayBuffer object's pointer; a detached buffer has no entry. Immutable buffers (from
    /// `transferToImmutable`/`sliceToImmutable`) are readonly stores, resizable ones have a max.
    pub(crate) array_buffers: crate::fasthash::FastMap<usize, StoreSlot>,
    /// SharedArrayBuffer pointers → their global shared-memory id (`array_buffers` keeps only
    /// length/flag metadata; synchronized bytes live in the registry).
    pub(crate) shared_buffers: crate::fasthash::FastMap<usize, u64>,
    /// Whether this agent may block in `Atomics.wait` (false for the main agent, true for the
    /// worker agents spawned by `$262.agent.start`).
    pub(crate) can_block: bool,
    /// Observer of synchronous `Atomics.wait` calls (Node's `--trace-atomics-wait`).
    pub(crate) atomics_wait_hook: Option<Box<dyn Fn(&AtomicsWaitEvent)>>,
    /// Pending `Atomics.waitAsync` operations: each carries the result promise and a channel that a
    /// waiter thread sends "ok"/"timed-out" on. The event loop resolves them as they complete.
    pub(crate) pending_async_waits: Vec<(Value, std::sync::mpsc::Receiver<&'static str>)>,
    /// Host timers from `$262.agent.setTimeout`: (callback, deadline).
    pub(crate) pending_timers: Vec<(Value, std::time::Instant)>,
    /// Parks the agent event loop between completions; waiter threads unpark it.
    pub(crate) agent_park: Option<std::sync::Arc<dyn lumen_os::sched::Park>>,
    /// Agent-harness wiring (present only in spawned agents / a main with agents).
    pub(crate) agent: Option<Box<AgentChannels>>,
    /// TypedArray view state, keyed by the typed-array object's pointer.
    pub(crate) typed_arrays: crate::fasthash::FastMap<usize, TaInfo>,
    /// Recently read `typed_arrays` entries, for repeated lookups of the same views (native
    /// byte-slice arguments). Cleared whenever an existing entry changes or a sweep may free a key.
    ta_cache: [std::cell::Cell<(usize, TaInfo)>; 2],
    /// Clears the element window (`builtins::typedarray::win_get`) with this interpreter.
    _ta_win: crate::builtins::typedarray::WinGuard,
    /// Object pointers of async generator instances (the AsyncGenerator brand).
    pub(crate) async_gens: std::collections::HashSet<usize>,
    /// The global environment's [[VarNames]]: names declared by `var`/function in global code, for
    /// GlobalDeclarationInstantiation's cross-script clash checks.
    pub(crate) global_var_names: std::collections::HashSet<String>,

    /// GC pins: one `Gc` clone per object that has an entry in a pointer-keyed side table
    /// (typed_arrays, promises, array_buffers, …). The pin keeps the object from being freed by
    /// plain refcounting — which would let a later allocation reuse its address and inherit the
    /// stale side-table entry — so such objects die only in `gc_collect`'s sweep, which evicts
    /// their table entries first. The collector discounts pins when finding roots.
    pub(crate) gc_pins: crate::fasthash::FastMap<usize, Gc>,
    /// The backing ArrayBuffer *object* for each TypedArray (so the `buffer` getter can return it
    /// without storing it as an observable own property). Keyed by the TypedArray's pointer.
    pub(crate) ta_buffer: crate::fasthash::FastMap<usize, Value>,
    /// Each `ShadowRealm` instance owns an isolated realm (a full sub-interpreter), keyed by the
    /// ShadowRealm object's pointer. Only primitive completion values cross the boundary.
    pub(crate) shadow_realms: crate::fasthash::FastMap<usize, Box<Interp>>,
    /// DataView state `(buffer ptr, byteOffset, byteLength)`, keyed by the DataView's pointer.
    /// DataView state: (buffer ptr, byteOffset, byteLength, is-length-tracking).
    pub(crate) data_views: crate::fasthash::FastMap<usize, (usize, usize, usize, bool)>,
    /// Compiled regular expressions, keyed by the RegExp object's pointer.
    pub(crate) regexps: crate::fasthash::FastMap<usize, Rc<crate::regex::Regex>>,
    /// Immutable matcher programs shared by RegExp instances with the same source and flags.
    /// A literal expression must still produce a fresh object (and therefore a fresh
    /// `lastIndex`) each time it is evaluated, but recompiling its parser/bytecode and first-set
    /// table is pure duplicate work. The outer map is bounded in `compiled_regexp` so code that
    /// constructs unbounded dynamic patterns cannot retain them forever.
    pub(crate) regexp_programs:
        crate::fasthash::FastMap<String, crate::fasthash::FastMap<String, Rc<crate::regex::Regex>>>,
    /// Proxy `(target, handler)` pairs, keyed by the proxy object's pointer.
    pub(crate) proxies: crate::fasthash::FastMap<usize, (Value, Value)>,
    /// The global object of the realm that made each proxy, once there are several realms.
    pub(crate) proxy_realms: crate::fasthash::FastMap<usize, usize>,
    /// The active `new.target` for the function currently executing (Undefined outside a `new`).
    pub(crate) new_target: Value,
    /// The `new.target` to install for the next constructor invocation (set by `construct`).
    pub(crate) pending_new_target: Value,
    /// Native-super replacement requests, one slot per active native constructor frame. Most
    /// built-ins request no replacement and keep the usual internal-slot/property graft. A host
    /// constructor may explicitly return a platform object instead, which lets derived JS
    /// constructors bind `this` to an existing host object without changing other built-ins.
    pub(crate) native_super_return_overrides: Vec<Option<Value>>,
    /// The caller's realm during a cross-realm [[Construct]]: the spec pops the callee context
    /// before throwing a derived constructor's return/`this` validation errors, so those errors
    /// belong to the caller's realm.
    pub(crate) ctor_caller_realm: Option<RealmState>,
    /// Additional realms created via `$262.createRealm()`, keyed by the realm's global-object pointer.
    /// Each holds its own intrinsics; the shared side tables (proxies, buffers, …) and well-known
    /// symbols are common, so objects cross realm boundaries freely.
    pub(crate) realms: crate::fasthash::FastMap<usize, RealmState>,
    /// Rejected promises with no handler attached at rejection time (ptr -> reason). Removed when a
    /// handler is later attached; whatever remains after a microtask checkpoint is a genuine
    /// unhandled rejection the embedder can report (see [`Engine::take_unhandled_rejections`]).
    /// Keyed by the promise object's pointer; holds `(promise, reason)` so the runtime can hand
    /// both to a global `unhandledrejection` handler.
    pub(crate) unhandled_rejections: crate::fasthash::FastMap<usize, (Value, Value, u64, usize)>,
    /// Temporal object internal slots, keyed by the object's pointer.
    pub(crate) temporal: crate::fasthash::FastMap<usize, crate::temporal::Temporal>,
    /// The calendar id of a Temporal date-bearing object (default "iso8601"), keyed by object ptr.
    pub(crate) temporal_cal: crate::fasthash::FastMap<usize, std::rc::Rc<str>>,
    /// The microtask queue (drained after the main script by [`crate::Engine::eval`]).
    pub(crate) microtasks: std::collections::VecDeque<Job>,
    /// The current async context: an opaque host value that flows along promise reactions —
    /// captured when a reaction is registered (`then`, `await`, `queueMicrotask`), restored
    /// around the handler — so a runtime can build `AsyncLocalStorage` on it. Timers and other
    /// host continuations capture and restore it themselves through the host API.
    pub(crate) async_context: Value,
    /// The host's promise lifecycle hooks (V8's context promise hooks), when installed. Every
    /// hook site is behind this one `is_some` check.
    pub(crate) promise_hooks: Option<Box<crate::eval::promise_fast::PromiseHooks>>,
    /// Rejected promises reported unhandled that later got a handler (V8's
    /// kPromiseHandlerAddedAfterReject), for the embedder's `rejectionHandled`; `None` until
    /// the embedder asks for them.
    pub(crate) late_handled_rejections: Option<Vec<Value>>,
    /// Errors thrown by `queueMicrotask` callbacks, when the embedder reports them as uncaught
    /// exceptions (see [`Interp::set_report_task_errors`]).
    // The reporting global is transient ownership: primitive throws and foreign
    // Error objects do not otherwise identify the source job's realm.
    pub(crate) task_errors: Option<Vec<(Value, Value)>>,
    /// Called as `(type, promise, value)` when a promise's resolving function runs after it was
    /// already resolved (V8's kPromiseResolveAfterResolved / kPromiseRejectAfterResolved).
    pub(crate) multiple_resolves_hook: Option<Value>,
    /// Embedder host state (typed slots + resource table); see [`crate::host`]. Reached from
    /// native fns via [`Interp::op_state`] — the only way, since `NativeFn` cannot capture.
    pub(crate) host_state: crate::host::OpState,
    /// The host's part of garbage collection (see `embed_heap`).
    #[cfg(feature = "embed")]
    pub(crate) host_heap: Option<Box<dyn crate::embed_heap::HostHeap>>,
    #[cfg(feature = "embed")]
    pub(crate) rejection_tracker: Option<crate::embed_jobs::RejectionTracker>,
    #[cfg(feature = "embed")]
    pub(crate) job_origin: Option<crate::embed_jobs::JobOrigin>,
    /// Whether scripts may make code from text (see `embed_dynamic_code`).
    #[cfg(feature = "embed")]
    pub(crate) code_policy: Option<Rc<dyn crate::embed_dynamic_code::CodePolicy>>,
    /// Handles `import()` (see [`crate::modules::host`]).
    #[cfg(feature = "embed")]
    pub(crate) host_import_hook: Option<crate::modules::host::HostImportHook>,
    /// How many modules the host made.
    #[cfg(feature = "embed")]
    pub(crate) host_module_count: u64,
    /// Spare argument vectors for the tree-walker's calls (see `eval_call`).
    pub(crate) arg_bufs: Vec<Vec<Value>>,
    /// Own-data-property cache of record field reads by bound natives (`RecordHost::field`).
    #[cfg(feature = "embed")]
    pub(crate) record_fields: crate::embed_convert::FieldCache,
    /// A spare per-call scratch of bound natives, kept with its buffers between calls.
    #[cfg(feature = "embed")]
    pub(crate) arg_scratch: Option<Box<crate::embed_convert::Scratch>>,
    /// Jobs native mutation sinks enqueued without borrowing the interpreter; see
    /// [`Interp::deferred_microtasks`].
    #[cfg_attr(not(feature = "embed"), allow(dead_code))]
    pub(crate) deferred_microtask_queue: Option<Rc<RefCell<Vec<Value>>>>,
    /// Live generator coroutines, keyed by the generator object's pointer. Each owns an OS thread
    /// that runs the body and parks at every `yield` (see [`crate::coroutine`]).
    pub(crate) generators: crate::fasthash::FastMap<usize, crate::coroutine::Coroutine>,
    /// Live-object count above which the next allocation safe point runs the cycle collector.
    pub(crate) gc_next: i64,
    /// Call counter for [`Interp::gc_check_amortized`]: calls poll every 256 calls.
    pub(crate) gc_tick: u32,
    /// Per-site identifier resolutions (see [`name_cache`]).
    pub(crate) name_sites: name_cache::NameSites,
    /// Embedder stop request (see `Engine::set_interrupt`), polled at every GC safe point, and
    /// the host deadline for a bounded run (`vm` `timeout`): while raised, every polled safe
    /// point throws a catchable error, until the host clears it. Unlike the interrupt it never
    /// latches `terminating`, so the realm lives on after the host converts the error.
    pub(crate) stop: lumen_common::limits::StopFlags,
    /// The active realm's global *proxy* when it is a `vm` context: the object free names,
    /// global declarations and the global `this` resolve against (it intercepts onto the
    /// context's sandbox). `global` keeps holding the realm's intrinsics.
    pub(crate) global_proxy: Option<Gc>,
    /// Latched once `interrupt` was seen set: from then on every safe point (not one in 256)
    /// throws, so a `catch` that swallows the termination reaches the next call or loop turn
    /// and is terminated again.
    pub(crate) terminating: bool,
    /// Set when the termination came from `live_limit`, not the interrupt flag.
    pub(crate) heap_limit_hit: bool,
    /// Live-object ceiling for this realm: `MAX_LIVE` unless the embedder lowers it.
    pub(crate) live_limit: i64,
    /// Allocated-bytes ceiling (see `Engine::set_heap_limit`); 0 = none.
    pub(crate) heap_limit: usize,
    /// Terminate the realm at the first crossing of `heap_limit` instead of throwing first.
    pub(crate) heap_fatal: bool,
    /// Runs when the realm first crosses its ceiling, `remaining` times, each time raising the
    /// ceiling by a twentieth so the realm can go on (see `Engine::set_near_limit_hook`).
    pub(crate) near_limit: Option<NearLimit>,
    /// The ceiling checks compare against: `heap_limit`, raised by a headroom once an
    /// out-of-memory error was thrown so its handler can run (see [`Interp::heap_over`]).
    pub(crate) heap_ceiling: usize,
    /// Prune the scope registry once its entry count passes this floating threshold.
    pub(crate) scope_gc_next: usize,
    /// True only while a *derived* class constructor body is executing — the one context where a
    /// `super(...)` call is legal. Field initializers, methods, plain functions and global code all
    /// clear it, so a stray `super()` (including one reached through a direct `eval`) is rejected
    /// instead of re-entering instance-field initialization unboundedly.
    pub(crate) super_call_ok: bool,
    /// Live user-function activations, oldest first: (fn ptr, fn object, arguments object,
    /// strict). Backs the legacy SpiderMonkey `fn.caller` / `fn.arguments` reflection.
    pub(crate) fn_frames: Vec<FnFrame>,
    pub(crate) cpu_prof: Option<Box<crate::cpuprof::Profile>>,
    /// The running call trace (see [`crate::calltrace`]); every frame push and pop outside JIT
    /// code tests it.
    #[cfg(feature = "profiler")]
    pub(crate) call_trace: Option<Box<crate::calltrace::CallTrace>>,
    /// The JIT policy of this engine's JS on the shared loop (`Engine::set_jit_mode`).
    pub(crate) jit_mode: crate::JitMode,
    /// The innermost running native function's [`frames::NativeCtx`] (its address on the
    /// dispatcher's Rust stack; 0 = none), for the builtin frames of a stack trace.
    pub(crate) native_top: usize,
    /// True while a native function runs with no script frame entered since: a call it makes is
    /// an intermediate built-in call, not an author call site, so it keeps the outer invocation
    /// caller instead of pushing the realm the native switched into.
    pub(crate) in_native_call: bool,
    /// The window proxies whose target may be used without asking their handler (see
    /// [`Interp::window_behind`]).
    pub(crate) windows: Vec<OwnWindow>,
    /// A script of the host's runs, and nothing looks at the values of its statements.
    pub(crate) in_host_script: bool,
    /// A window proxy with an origin policy has existed: calls record the realm they come from.
    pub(crate) records_callers: bool,
    /// The call site the running code is at (a source position, or a [`frames::SITE_PC`]-tagged
    /// pc; [`frames::NO_SITE`] before its first call): set by each tier right before it calls
    /// out, saved into the callee's [`FnFrame::caller_site`] on entry and restored on exit — so
    /// a stack trace reads every frame's position without any per-call bookkeeping beyond
    /// that one store.
    pub(crate) cur_site: u32,
    /// Where the last value was thrown that is no error.
    pub(crate) thrown: Option<stack_trace::place::Thrown>,
    /// Source names and line tables for stack traces (see `stack_trace::Sources`).
    pub(crate) sources: RefCell<stack_trace::Sources>,
    /// Monotonic [[AsyncEvaluationOrder]] source for module evaluation.
    pub(crate) module_async_seq: u64,
    /// Set by `yield*` just before parking: the yielded value is the inner iterator's result
    /// object and must pass through the generator driver unwrapped.
    pub(crate) yield_raw_result: bool,
    /// How the next generator step reports its result (see [`GenStep`]).
    pub(crate) gen_step: GenStep,
    /// NamedEvaluation: the binding/property name an anonymous class expression being evaluated
    /// should take — applied *before* its static initializers run.
    pub(crate) pending_fn_name: Option<String>,
    /// A pending proper tail call: set by `return f(...)` in a strict ordinary function; the
    /// nearest `Interp::call` frame re-dispatches it (a trampoline), keeping the stack flat.
    pub(crate) pending_tail: Option<Box<(Value, Value, Vec<Value>)>>,
    /// GetTemplateObject cache: one frozen strings array per tagged-template *site*, so the
    /// same site always passes the identical object. Keyed by `Expr::TaggedTemplate::site`.
    pub(crate) template_cache: std::collections::HashMap<u32, Value>,
    /// A stack of disposal scopes — one frame per block/function body that can hold `using`
    /// declarations. Resources are disposed in reverse on scope exit (see `dispose_frame`).
    pub(crate) using_stack: Vec<Vec<Disposable>>,
    /// Monotonic counter minting globally-unique private backing keys for auto-accessors (so a
    /// subclass's accessor never collides with a superclass's on the same instance).
    pub(crate) accessor_seq: u64,
    /// Scratch collector for `context.addInitializer(fn)` calls during decorator application; drained
    /// after each decorator runs.
    pub(crate) decorator_initializers: Vec<Value>,
    /// The `context.metadata` object of the class whose decorators are being applied.
    pub(crate) decorator_metadata: Option<Gc>,
    /// Annex B.3.3 web-compat function hoisting: block/if-position function declarations (in sloppy
    /// code) whose names got a function-scope `var` binding, keyed by AST pointer. When such a
    /// declaration is *evaluated*, the block binding's value is copied into the var binding. The
    /// `Rc` value keeps the AST alive so a pointer is never reused by a different function.
    pub(crate) annexb_fn_sync: crate::fasthash::FastMap<usize, Rc<Function>>,
    /// `import defer` namespaces awaiting first access: namespace object ptr → module key.
    /// Accessing a property of one evaluates the module (then the entry is removed).
    pub(crate) deferred_ns: crate::fasthash::FastMap<usize, crate::modules::DeferredModuleKey>,
    /// [`Interp::fast_get_str`]'s own-property memo.
    pub(crate) str_key_ic: StrKeyIc,
    /// Caches of the proxy operations.
    proxy_traps: proxy_ops::ProxyTraps,
    /// module key → its (single) deferred namespace object.
    pub(crate) deferred_ns_objs: crate::modules::SettingsModuleMap<Value>,
    /// Mapped `arguments` objects: object ptr → (function scope, per-index parameter name — None
    /// once unmapped by delete/defineProperty). Reads/writes of still-mapped indices alias the
    /// parameter bindings.
    pub(crate) mapped_arguments: crate::fasthash::FastMap<usize, (Env, Vec<Option<String>>)>,
    /// Shared maps of legacy function closures, per function (see `reflect::LegacyFnProps`).
    pub(crate) legacy_fn_cache: std::cell::RefCell<crate::bytecode::reflect::LegacyFnCache>,
    /// Finished `arguments` maps by `2 * argc + unmapped` (small counts): indices, `length`,
    /// `@@iterator` and `callee` laid out once; each activation clones one and patches the
    /// argument values (and a mapped one's `callee`, at the recorded slot) in place. Tagged with
    /// the realm (its `Array.prototype` address) whose intrinsics they hold.
    pub(crate) args_tpls: Vec<Option<(crate::value::Props, usize, usize)>>,
    /// Source-phase imports: canonical module key → its (cached) ModuleSource object.
    pub(crate) module_source_objs: crate::fasthash::FastMap<String, Value>,
    /// WeakRef targets, FinalizationRegistry cells and the kept-alive list (`builtins::weakrefs`).
    pub(crate) weak: crate::builtins::weakrefs::WeakState,
    /// Async generators mid-step (running or parked at an `await`): further next/return/throw
    /// requests queue here (the spec's AsyncGeneratorRequest queue) until the step completes.
    pub(crate) async_gen_busy: std::collections::HashSet<usize>,
    pub(crate) async_gen_queue:
        HashMap<usize, std::collections::VecDeque<(Value, crate::coroutine::Resume)>>,
}

/// Keeps a native call's stack-local frame alive while `native_top` points at it, and restores
/// the caller's stack metadata during both ordinary return and Rust unwinding. The reference is
/// the lifetime proof for the raw address stored in `Interp::native_top`.
/// The addresses of a window proxy, of the global object that it stands for, and of the getter of
/// that object's fixed property `window`, if it has one.
pub(crate) struct OwnWindow {
    pub(crate) proxy: usize,
    pub(crate) global: usize,
    pub(crate) getter: usize,
}

pub(crate) struct NativeFrameScope<'interp, 'frame> {
    interp: &'interp mut Interp,
    _frame: &'frame frames::NativeCtx,
    previous_native_top: usize,
    previous_site: u32,
}

impl<'interp, 'frame> NativeFrameScope<'interp, 'frame> {
    pub(crate) fn enter(
        interp: &'interp mut Interp,
        frame: &'frame frames::NativeCtx,
        site: u32,
    ) -> Self {
        let previous_native_top = interp.native_top;
        let previous_site = interp.cur_site;
        // SAFETY: `frame` is borrowed for the scope's entire lifetime and is therefore still
        // alive whenever stack-trace code follows this address. Drop restores the old head before
        // the borrow can end.
        interp.native_top = frame as *const frames::NativeCtx as usize;
        interp.cur_site = site | frames::SITE_NATIVE;
        Self {
            interp,
            _frame: frame,
            previous_native_top,
            previous_site,
        }
    }

    pub(crate) fn interp(&mut self) -> &mut Interp {
        self.interp
    }
}

impl Drop for NativeFrameScope<'_, '_> {
    fn drop(&mut self) {
        self.interp.cur_site = self.previous_site;
        self.interp.native_top = self.previous_native_top;
    }
}

/// A `using x = v` resource: the value plus its captured dispose method.
pub struct Disposable {
    pub value: Value,
    pub method: Value,
    /// The method came from `@@asyncDispose` — its result is awaited during disposal.
    pub method_is_async: bool,
}

/// A queued microtask: running one promise reaction (or another promise job, per `kind`; see
/// `eval::promise_fast::JOB_*`).
pub struct Job {
    pub handler: Value,
    pub result: Value,
    pub value: Value,
    pub fulfilled: bool,
    /// Which job this is (`eval::promise_fast::JOB_*`; 0 = an ordinary reaction).
    pub(crate) kind: u8,
    /// A combinator element job's index.
    pub(crate) idx: u32,
    /// The async context (see [`Interp::async_context`]) captured when the reaction was
    /// registered; the handler runs inside it.
    pub(crate) context: crate::value::PackedValue,
}

/// Engine-side metadata for a class constructor (see [`Interp::class_info`]).
pub struct ClassInfo {
    /// Instance fields (and auto-accessor backing fields), in declaration order.
    pub fields: Vec<FieldInit>,
    /// The environment field initializers evaluate in (carries the class's super bindings).
    pub field_env: Env,
    /// True if the class has an `extends` clause (derived: `this` is set up by `super()`).
    pub derived: bool,
    /// Instance initializers registered by decorators via `context.addInitializer`, run on each new
    /// instance after its fields are set, with `this` = the instance.
    pub instance_initializers: Vec<Value>,
    /// Instance private methods and accessors, stamped as own properties on each instance when
    /// `this` is created (before the fields run). Stamping twice is a TypeError.
    pub private_members: Vec<(String, crate::value::Property)>,
    /// The compiled field initializer (see [`class_fields`]).
    pub(crate) field_code: class_fields::FieldCode,
    /// The constructor template (see [`crate::bytecode::ctor_plan`]).
    pub(crate) plan: crate::bytecode::ctor_plan::PlanState,
}

/// One instance field: its key, optional initializer expression, and any decorator-supplied
/// initializer functions (each maps the current value to a new one during construction).
pub struct FieldInit {
    pub key: String,
    pub init: Option<Expr>,
    pub transforms: Vec<Value>,
}

/// Recursion ceiling for the interpreter. Paired with the large thread stacks the CLI (256 MiB),
/// runners, workers and coroutines (64 MiB) run on; beyond this we raise "Maximum call stack size
/// exceeded" (a RangeError). Measured in a release build, one unit of depth costs at most about
/// 7 KiB of native stack (an async function recursing on a coroutine thread; JIT'd recursion
/// about 3 KiB), so 7,000 stays well inside 64 MiB. node allows about 10,400 simple frames.
#[cfg(not(target_arch = "wasm32"))]
pub const MAX_EVAL_DEPTH: u32 = 7_000;
/// On wasm32 the ceiling is the engine's *host* call stack (V8's, not raisable from content):
/// measured in Chrome, the simplest interpreted frame overflows it near depth ~220, and heavier
/// frames die sooner — 128 keeps the guard firing as a clean RangeError before the host stack
/// does.
#[cfg(target_arch = "wasm32")]
pub const MAX_EVAL_DEPTH: u32 = 128;

/// Live-object ceiling (about 3.4 GB at ~170 bytes per small object, near node's default heap
/// limit). When a safe point sees this many *live* objects, the cycle collector runs; if it can't
/// get back under, a RangeError is thrown rather than exhausting RAM. This bounds genuine
/// retention; transient cyclic garbage is reclaimed and doesn't count.
#[cfg(not(target_arch = "wasm32"))]
pub const MAX_LIVE: i64 = 20_000_000;
/// wasm32: a 4 GiB address space at most.
#[cfg(target_arch = "wasm32")]
pub const MAX_LIVE: i64 = 3_000_000;

/// Live-object count at which the collector first runs; the threshold then floats (see `gc_check`).
pub const GC_TRIGGER: i64 = 100_000;

/// A callback for a realm that reached its memory ceiling, with the number of times it may run.
pub struct NearLimit {
    pub remaining: u32,
    pub hook: Box<dyn FnMut(&mut Interp)>,
}

/// The lowest live-object ceiling an embedder can set.
pub const MIN_LIVE_LIMIT: i64 = 4_096;
/// Layered calls check allocation counters once per 256 calls.
pub(crate) const GC_CALL_POLL_MASK: u32 = 255;
/// Native long loops poll the interrupt and heap limit every this many iterations (a power of 2).
pub(crate) const NATIVE_POLL_STRIDE: usize = 4096;
/// Smallest headroom granted past the heap limit once its RangeError was thrown.
const HEAP_HEADROOM_MIN: usize = 16 << 20;
/// Scope-registry entry count that arms a registry prune.
const SCOPE_GC_TRIGGER: usize = 4_096;

/// Memory safety valves. lumen has no garbage collector and several built-ins iterate/allocate in
/// proportion to a user-controlled `length`, so without these a single adversarial test (e.g.
/// `Array(4e9).join()` or `s += s` doubling a string) can exhaust all RAM. Operations that would
/// materialize more than these bounds raise a RangeError instead. They are generous relative to
/// real test262 tests but small enough that one runaway test stays bounded. The array bound is
/// V8's own practical limit (its largest `FixedArray`): real programs split multi-megabyte
/// texts and build arrays of millions of elements, while runaway lengths (`Array(4e9)`,
/// 2^32 - 1) still stop at once.
pub const MAX_ARRAY_OP_LEN: usize = 1 << 27; // ~134M elements

/// Byte ceiling for a single ArrayBuffer/SharedArrayBuffer allocation (real programs allocate
/// tens of MB; runaway growth is still stopped well below the process heap cap).
#[cfg(target_pointer_width = "64")]
pub const MAX_BUFFER_BYTES: usize = 1 << 31;
#[cfg(not(target_pointer_width = "64"))]
pub const MAX_BUFFER_BYTES: usize = 1 << 28;
/// Large enough for suite tests that build 2^24-char escape strings, small enough that runaway
/// string growth still dies as a RangeError rather than an OOM.
pub const MAX_STR_LEN: usize = 1 << 26; // ~67M
const _: () = assert!(MAX_STR_LEN < MAX_ARRAY_OP_LEN, "split relies on it");

/// Intrinsic objects of a realm by name. A clone shares the map until either side changes it, so
/// that entering and leaving a realm costs little.
#[derive(Clone, Default)]
pub struct ProtoMap(Rc<crate::fasthash::FastMap<&'static str, Gc>>);

impl ProtoMap {
    /// The identity of the shared map, and how many share it.
    pub(crate) fn shared(&self) -> (usize, usize) {
        (Rc::as_ptr(&self.0) as usize, Rc::strong_count(&self.0))
    }
}

impl std::ops::Deref for ProtoMap {
    type Target = crate::fasthash::FastMap<&'static str, Gc>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for ProtoMap {
    fn deref_mut(&mut self) -> &mut Self::Target {
        Rc::make_mut(&mut self.0)
    }
}

/// A realm's intrinsics: the global object, its environment, and the per-realm prototypes/constructors
/// installed by `builtins::install`. Well-known symbols and the engine side tables are shared, not here.
pub struct RealmState {
    pub global: Gc,
    pub global_this: Value,
    pub global_env: Env,
    pub object_proto: Gc,
    pub function_proto: Gc,
    pub array_proto: Gc,
    pub string_proto: Gc,
    pub number_proto: Gc,
    pub boolean_proto: Gc,
    pub symbol_proto: Gc,
    pub error_protos: ProtoMap,
    pub eval_fn: Option<Gc>,
    pub extra_protos: ProtoMap,
    /// A `vm` context's global proxy (see [`Interp::global_proxy`]).
    pub global_proxy: Option<Gc>,
    /// A VM or host-created realm: dropped by the collector once nothing reaches its global or
    /// global environment.
    pub collectable: bool,
    /// Realm was created through the native host realm API and can be retired there.
    pub host_managed: bool,
}

#[cfg_attr(not(feature = "embed"), allow(dead_code))]
fn same_proto_map(
    a: &ProtoMap,
    b: &ProtoMap,
) -> bool {
    Rc::ptr_eq(&a.0, &b.0)
        || a.len() == b.len()
            && a.iter()
                .zip(b.iter())
                .all(|((ka, va), (kb, vb))| ka == kb && Gc::ptr_eq(va, vb))
}

#[cfg_attr(not(feature = "embed"), allow(dead_code))]
fn same_opt_gc(a: &Option<Gc>, b: &Option<Gc>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => Gc::ptr_eq(a, b),
        (None, None) => true,
        _ => false,
    }
}

impl RealmState {
    /// Whether the active realm's intrinsics are exactly what this snapshot holds.
    #[cfg_attr(not(feature = "embed"), allow(dead_code))]
    pub(crate) fn matches_active(&self, it: &Interp) -> bool {
        let this_same = match (&self.global_this, &it.global_this) {
            (Value::Obj(a), Value::Obj(b)) => Gc::ptr_eq(a, b),
            _ => false,
        };
        this_same
            && Gc::ptr_eq(&self.global, &it.global)
            && Rc::ptr_eq(&self.global_env, &it.global_env)
            && Gc::ptr_eq(&self.object_proto, &it.object_proto)
            && Gc::ptr_eq(&self.function_proto, &it.function_proto)
            && Gc::ptr_eq(&self.array_proto, &it.array_proto)
            && Gc::ptr_eq(&self.string_proto, &it.string_proto)
            && Gc::ptr_eq(&self.number_proto, &it.number_proto)
            && Gc::ptr_eq(&self.boolean_proto, &it.boolean_proto)
            && Gc::ptr_eq(&self.symbol_proto, &it.symbol_proto)
            && same_opt_gc(&self.eval_fn, &it.eval_fn)
            && same_opt_gc(&self.global_proxy, &it.global_proxy)
            && same_proto_map(&self.error_protos, &it.error_protos)
            && same_proto_map(&self.extra_protos, &it.extra_protos)
    }
}

/// The outermost scope of `env`'s chain (nothing changes the parent links once a scope exists).
#[inline]
fn scope_root(env: &Env) -> *const RefCell<Scope> {
    // SAFETY: `root` is written once, before the scope is shared.
    let root = unsafe { (*env.as_ptr()).root };
    if root.is_null() {
        Rc::as_ptr(env)
    } else {
        root
    }
}

impl Interp {
    /// Snapshot the current realm's intrinsics so they can be swapped out and back.
    pub(crate) fn snapshot_realm(&self) -> RealmState {
        RealmState {
            global: self.global.clone(),
            global_this: self.global_this.clone(),
            global_env: self.global_env.clone(),
            object_proto: self.object_proto.clone(),
            function_proto: self.function_proto.clone(),
            array_proto: self.array_proto.clone(),
            string_proto: self.string_proto.clone(),
            number_proto: self.number_proto.clone(),
            boolean_proto: self.boolean_proto.clone(),
            symbol_proto: self.symbol_proto.clone(),
            error_protos: self.error_protos.clone(),
            eval_fn: self.eval_fn.clone(),
            extra_protos: self.extra_protos.clone(),
            global_proxy: self.global_proxy.clone(),
            collectable: false,
            host_managed: false,
        }
    }

    /// Install a realm's intrinsics as the active ones.
    pub(crate) fn restore_realm(&mut self, r: &RealmState) {
        let settings = Gc::as_ptr(&r.global) as usize;
        self.module_recs.select(settings);
        self.modules.select(settings);
        self.deferred_ns_objs.select(settings);
        self.global = r.global.clone();
        self.global_this = r.global_this.clone();
        self.set_global_env(r.global_env.clone());
        self.object_proto = r.object_proto.clone();
        self.function_proto = r.function_proto.clone();
        self.array_proto = r.array_proto.clone();
        self.string_proto = r.string_proto.clone();
        self.number_proto = r.number_proto.clone();
        self.boolean_proto = r.boolean_proto.clone();
        self.symbol_proto = r.symbol_proto.clone();
        self.error_protos = r.error_protos.clone();
        self.eval_fn = r.eval_fn.clone();
        self.extra_protos = r.extra_protos.clone();
        self.global_proxy = r.global_proxy.clone();
    }

    fn set_global_env(&mut self, env: Env) {
        #[cfg(feature = "compiler")]
        self.vm_shared.realm_switched(&self.global_env, &env);
        self.global_env = env;
    }

    /// Whether a function closing over `env` belongs to another realm than the active one, or to
    /// none that can be told: with more than one realm, only a function whose scope chain ends
    /// in the active global scope runs without the realm switch of `call_inner`.
    #[inline]
    pub(crate) fn foreign_env(&self, env: &Env) -> bool {
        self.multi_realm() && !std::ptr::eq(scope_root(env), Rc::as_ptr(&self.global_env))
    }

    /// [`foreign_env`](Interp::foreign_env) of a function object; true for anything but a user function.
    #[inline]
    pub(crate) fn foreign_function(&self, o: &Gc) -> bool {
        match o.try_borrow().as_deref() {
            Ok(Object { call: Callable::User(u), .. }) => self.foreign_env(&u.env),
            _ => true,
        }
    }

    /// The object used for global name resolution (distinct from a published global-this proxy).
    #[inline]
    pub(crate) fn name_global(&self) -> &Gc {
        self.global_proxy.as_ref().unwrap_or(&self.global)
    }

    /// Whether a second live realm is registered. `Interp::new` always registers the main realm,
    /// so cross-realm dispatch becomes possible once another realm joins; collectable VM/host
    /// realms are removed after their globals and environments become unreachable.
    #[inline]
    pub(crate) fn multi_realm(&self) -> bool {
        self.realms.len() > 1
    }

    /// `$262.createRealm()`: build a fresh realm (its own global + intrinsics) and register it.
    /// The well-known symbols are shared with the creating realm so `@@iterator` etc. match
    /// cross-realm.
    pub(crate) fn create_realm(&mut self) -> Value {
        // Register the creating (main) realm too, so cross-realm dispatch can switch BACK to it
        // and resolve its intrinsics like any other realm's.
        if self.realms.is_empty() {
            let main = self.snapshot_realm();
            self.realms.insert(Gc::as_ptr(&main.global) as usize, main);
            #[cfg(feature = "compiler")]
            self.vm_shared.realms_changed(self.realms.len());
        }
        let saved = self.snapshot_realm();
        let saved_iter = self.iterator_sym.clone();
        // The main realm's well-known symbols, to graft onto the new realm's Symbol constructor.
        let well_known: Vec<(&'static str, Value)> = WELL_KNOWN_SYMBOLS
            .iter()
            .filter_map(|name| {
                let sym = self
                    .get_member(&Value::Obj(saved.global.clone()), "Symbol")
                    .ok()?;
                let v = self.get_member(&sym, name).ok()?;
                Some((*name, v))
            })
            .collect();

        // Fresh intrinsics, mirroring `Interp::new`.
        let object_proto = Object::new(None);
        let function_proto = Object::new(Some(object_proto.clone()));
        let array_proto = Object::new(Some(object_proto.clone()));
        let string_proto = Object::new(Some(object_proto.clone()));
        let number_proto = Object::new(Some(object_proto.clone()));
        let boolean_proto = Object::new(Some(object_proto.clone()));
        string_proto
            .borrow_mut()
            .set_exotic(Exotic::StrWrap, Some(Value::str("")));
        number_proto
            .borrow_mut()
            .set_exotic(Exotic::NumWrap, Some(Value::Num(0.0)));
        boolean_proto
            .borrow_mut()
            .set_exotic(Exotic::BoolWrap, Some(Value::Bool(false)));
        let symbol_proto = Object::new(Some(object_proto.clone()));
        let global = Object::new(Some(object_proto.clone()));
        self.object_proto = object_proto;
        self.function_proto = function_proto;
        self.array_proto = array_proto;
        self.string_proto = string_proto;
        self.number_proto = number_proto;
        self.boolean_proto = boolean_proto;
        self.symbol_proto = symbol_proto;
        self.global = global.clone();
        let settings = Gc::as_ptr(&global) as usize;
        self.module_recs.select(settings);
        self.modules.select(settings);
        self.deferred_ns_objs.select(settings);
        self.global_this = Value::Obj(global.clone());
        self.set_global_env(new_var_scope(None));
        self.error_protos = Default::default();
        self.extra_protos = Default::default();
        self.eval_fn = None;
        self.global_proxy = None;
        crate::builtins::install(self);
        // Top-level `this` is the new global.
        let g = self.global_this.clone();
        self.global_env.borrow_mut().vars.insert(
            "this".to_string(),
            Binding {
                value: g,
                mutable: false,
                strict_immutable: true,
                initialized: true,
                import: false,
                deletable: false,
            },
        );
        // Share the well-known symbols: overwrite the realm's freshly-minted ones with the originals.
        if let Ok(Value::Obj(rs)) = self.get_member(&Value::Obj(self.global.clone()), "Symbol") {
            for (name, sym) in &well_known {
                rs.borrow_mut()
                    .props
                    .insert(*name, Property::data(sym.clone(), false, false, false));
            }
        }
        self.iterator_sym = saved_iter;

        // Tag this realm's `eval` so an *indirect* call to it (`otherRealm.eval(code)`) runs the code
        // in this realm's global scope, not the caller's (see `call_inner`).
        if let Some(ef) = &self.eval_fn {
            ef.borrow_mut().props.insert(
                "__eval_realm",
                Property::data(Value::Obj(self.global.clone()), false, false, false),
            );
            self.eval_realm_fns.insert(Gc::as_ptr(ef) as usize);
        }

        let realm_state = self.snapshot_realm();
        let ptr = Gc::as_ptr(&global) as usize;
        self.realms.insert(ptr, realm_state);
        #[cfg(feature = "compiler")]
        self.vm_shared.realms_changed(self.realms.len());
        self.restore_realm(&saved);
        Value::Obj(global)
    }

    /// Run `src` as a script in the realm whose global is `realm_global`.
    pub fn eval_in_realm(&mut self, realm_global: &Value, src: &str) -> Result<Value, Abrupt> {
        if crate::native_ops::dynamic_code_disabled() {
            return Err(self.throw(
                "EvalError",
                "dynamic code is unavailable in native execution",
            ));
        }
        let ptr = match realm_global {
            Value::Obj(o) => Gc::as_ptr(o) as usize,
            _ => return Err(self.throw("TypeError", "not a realm global")),
        };
        if ptr == Gc::as_ptr(&self.global) as usize {
            // The initial realm need not have been captured as a host handle. The current
            // realm is already live; restoring a saved registry entry would lose native
            // installation changes made during the active host scope.
            let env = self.global_env.clone();
            return self.perform_eval(src, &env, false);
        }
        let realm = match self.realms.get(&ptr) {
            Some(r) => r.snapshot_clone(),
            None => return Err(self.throw("TypeError", "unknown realm")),
        };
        let saved = self.snapshot_realm();
        self.restore_realm(&realm);
        let env = self.global_env.clone();
        // Indirect eval semantics, in the target realm's global scope.
        let result = self.perform_eval(src, &env, false);
        self.restore_realm(&saved);
        result
    }

    /// Compile an HTML event-handler body in the current realm, with the platform-provided
    /// object environments nested inside the global environment. `scope_objects` are supplied
    /// from outermost to innermost (document, form owner, element). The generated function has
    /// the handler's observable name and the standard one-argument signature, except for a
    /// Window `onerror` handler, which receives its historical five arguments.
    ///
    /// The body is parsed by the same dynamic-function parser as the `Function` constructor;
    /// no author-visible constructor or mutable global is consulted.
    pub fn compile_event_handler(
        &mut self,
        name: &str,
        body: &str,
        scope_objects: &[Value],
        window_onerror: bool,
    ) -> Result<Value, Abrupt> {
        if crate::native_ops::dynamic_code_disabled() {
            return Err(self.throw(
                "EvalError",
                "dynamic code is unavailable in native execution",
            ));
        }
        let parameters = if window_onerror {
            "event, source, lineno, colno, error"
        } else {
            "event"
        };
        let source = format!("function {name}({parameters}) {{\n{body}\n}}");
        let statements = crate::parser::parse_dynamic_function(&source)
            .map_err(|error| self.throw("SyntaxError", error.message))?;
        let function = match statements.into_iter().next() {
            Some(crate::ast::Stmt::FuncDecl(function)) => {
                function
                    .ensure_body()
                    .map_err(|error| self.throw("SyntaxError", error.message))?;
                function
            }
            _ => return Err(self.throw("SyntaxError", "invalid event-handler body")),
        };

        let mut environment = self.global_env.clone();
        for object in scope_objects {
            environment = new_with_scope(environment, object.clone());
        }
        Ok(self.make_function(function, environment))
    }
}

#[cfg(all(test, feature = "embed"))]
mod event_handler_compile_tests {
    use super::*;
    use crate::Engine;

    fn evaluate(engine: &mut Engine, source: &str) -> Value {
        engine
            .eval_value(source)
            .expect("valid test source")
            .ok()
            .expect("test script did not throw")
    }

    #[test]
    fn compiled_handler_uses_dom_scopes_this_and_one_event_argument() {
        let mut engine = Engine::new();
        evaluate(
            &mut engine,
            "globalThis.globalOnly = 'global';\
             globalThis.docScope = {chosen:'document', docOnly:'doc'};\
             globalThis.formScope = {chosen:'form', formOnly:'form'};\
             globalThis.elementScope = {chosen:'element', elemOnly:'element'};\
             globalThis.eventTarget = elementScope;\
             globalThis.eventValue = {type:'load'};",
        );
        let global = engine.ctx().global_object();
        let doc = engine
            .ctx()
            .member_get(&global, "docScope")
            .ok()
            .expect("document scope");
        let form = engine
            .ctx()
            .member_get(&global, "formScope")
            .ok()
            .expect("form scope");
        let element = engine
            .ctx()
            .member_get(&global, "elementScope")
            .ok()
            .expect("element scope");
        let event = engine
            .ctx()
            .member_get(&global, "eventValue")
            .ok()
            .expect("event argument");
        let handler = engine
            .ctx()
            .compile_event_handler(
                "onload",
                "return [chosen, docOnly, formOnly, elemOnly, globalOnly, this === eventTarget, arguments.length, event.type].join(':');",
                &[doc, form, element.clone()],
                false,
            )
            .ok()
            .expect("compile handler");
        let result = engine
            .ctx()
            .call(handler, element, &[event])
            .ok()
            .expect("invoke handler");
        assert!(
            matches!(result, Value::Str(value) if value.as_str() == "element:doc:form:element:global:true:1:load")
        );
    }

    #[test]
    fn compiled_window_onerror_has_five_arguments_and_keeps_error_identity() {
        let mut engine = Engine::new();
        evaluate(
            &mut engine,
            "globalThis.errorTarget = {}; globalThis.errorObject = {};",
        );
        let global = engine.ctx().global_object();
        let target = engine
            .ctx()
            .member_get(&global, "errorTarget")
            .ok()
            .expect("window target");
        let error = engine
            .ctx()
            .member_get(&global, "errorObject")
            .ok()
            .expect("error value");
        let handler = engine
            .ctx()
            .compile_event_handler(
                "onerror",
                "return [event, source, lineno, colno, error === errorObject, this === errorTarget, arguments.length].join(':');",
                &[],
                true,
            )
            .ok()
            .expect("compile Window onerror");
        let result = engine
            .ctx()
            .call(
                handler,
                target,
                &[
                    Value::str("message"),
                    Value::str("source.js"),
                    Value::Num(7.0),
                    Value::Num(9.0),
                    error,
                ],
            )
            .ok()
            .expect("invoke Window onerror");
        assert!(
            matches!(result, Value::Str(value) if value.as_str() == "message:source.js:7:9:true:true:5")
        );
    }
}

impl RealmState {
    /// Every object that the realm record refers to.
    pub(crate) fn for_each_object(&self, mut f: impl FnMut(&Gc)) {
        self.error_protos.values().for_each(&mut f);
        self.extra_protos.values().for_each(&mut f);
        self.for_each_own_handle(f);
    }

    /// The maps of the record, which other records can share.
    pub(crate) fn proto_maps(&self) -> [&ProtoMap; 2] {
        [&self.error_protos, &self.extra_protos]
    }

    /// Every object handle that the realm record holds for itself.
    pub(crate) fn for_each_own_handle(&self, mut f: impl FnMut(&Gc)) {
        for o in [
            &self.global,
            &self.object_proto,
            &self.function_proto,
            &self.array_proto,
            &self.string_proto,
            &self.number_proto,
            &self.boolean_proto,
            &self.symbol_proto,
        ] {
            f(o);
        }
        self.eval_fn.iter().for_each(&mut f);
        self.global_proxy.iter().for_each(&mut f);
        if let Value::Obj(global_this) = &self.global_this {
            f(global_this);
        }
    }

    pub(crate) fn snapshot_clone(&self) -> RealmState {
        RealmState {
            global: self.global.clone(),
            global_this: self.global_this.clone(),
            global_env: self.global_env.clone(),
            object_proto: self.object_proto.clone(),
            function_proto: self.function_proto.clone(),
            array_proto: self.array_proto.clone(),
            string_proto: self.string_proto.clone(),
            number_proto: self.number_proto.clone(),
            boolean_proto: self.boolean_proto.clone(),
            symbol_proto: self.symbol_proto.clone(),
            error_protos: self.error_protos.clone(),
            eval_fn: self.eval_fn.clone(),
            extra_protos: self.extra_protos.clone(),
            global_proxy: self.global_proxy.clone(),
            collectable: self.collectable,
            host_managed: self.host_managed,
        }
    }
}

/// The well-known symbol names that are shared across all realms.
const WELL_KNOWN_SYMBOLS: &[&str] = &[
    "iterator",
    "asyncIterator",
    "hasInstance",
    "isConcatSpreadable",
    "match",
    "matchAll",
    "replace",
    "search",
    "species",
    "split",
    "toPrimitive",
    "toStringTag",
    "unscopables",
    "dispose",
    "asyncDispose",
    "metadata",
];

impl Interp {
    // A collector for disposed realms must not create new builtin/prototype cycles.
    // Keep the ordinary constructor on this shared field initialization path.
    pub(crate) fn uninitialized() -> Interp {
        let object_proto = Object::new(None);
        let function_proto = Object::new(Some(object_proto.clone()));
        let array_proto = Object::new(Some(object_proto.clone()));
        let string_proto = Object::new(Some(object_proto.clone()));
        let number_proto = Object::new(Some(object_proto.clone()));
        let boolean_proto = Object::new(Some(object_proto.clone()));
        // These prototypes are themselves wrapper exotics with default primitive data, so e.g.
        // `Number.prototype.valueOf()` / `Number.prototype == 0` work.
        string_proto
            .borrow_mut()
            .set_exotic(Exotic::StrWrap, Some(Value::str("")));
        number_proto
            .borrow_mut()
            .set_exotic(Exotic::NumWrap, Some(Value::Num(0.0)));
        boolean_proto
            .borrow_mut()
            .set_exotic(Exotic::BoolWrap, Some(Value::Bool(false)));
        let symbol_proto = Object::new(Some(object_proto.clone()));
        let global = Object::new(Some(object_proto.clone()));
        let global_env = new_var_scope(None);
        Interp {
            global: global.clone(),
            html_dda: Vec::new(),
            global_this: Value::Obj(global.clone()),
            global_env,
            object_proto,
            function_proto,
            array_proto,
            string_proto,
            number_proto,
            boolean_proto,
            symbol_proto,
            error_protos: Default::default(),
            sym_counter: 0,
            sym_registry: Default::default(),
            console: Vec::new(),
            flags: CallFlags::default(),
            depth: 0,
            depth_limit: 0,
            unit_strs: [const { None }; 256],
            max_depth: MAX_EVAL_DEPTH,
            class_info: Default::default(),
            ctor_plans: Default::default(),
            plan_cache: None,
            new_cache: (0..crate::bytecode::ctor_plan::NEW_CACHE_SIZE).map(|_| None).collect(),
            eval_fn: None,
            eval_realm_fns: Default::default(),
            elems_protector: std::cell::Cell::new((0, false)),
            iterator_sym: None,
            wk_syms: Vec::new(),
            short_circuit: false,
            import_meta: None,
            import_base: String::new(),
            classic_script_context: None,
            script_caches: Vec::new(),
            modules: Default::default(),
            module_recs: Default::default(),
            module_loader: None,
            async_module_import_handlers: Default::default(),
            module_synthetic_factories: Default::default(),
            module_api_bases: Default::default(),
            import_maps: Default::default(),
            module_fetch_loaders: Default::default(),
            pending_async_module_imports: Default::default(),
            next_async_module_import_id: 1,
            jsx_options: Default::default(),
            jsx_options_loader: None,
            jsx_module_keys: Default::default(),
            module_ns: Default::default(),
            // `jit` (and anything unrecognized) selects bytecode; the shared loop's JIT policy is
            // `Engine::set_jit_mode` / `LUMEN_VM_JIT`.
            tier: match std::env::var("LUMEN_TIER").as_deref() {
                Ok("interp") => crate::bytecode::Tier::Interp,
                _ => crate::bytecode::Tier::Bytecode,
            },
            eager_coroutines: false,
            tier_threshold: std::env::var("LUMEN_TIER_THRESHOLD")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(if cfg!(target_arch = "wasm32") { 0 } else { 8 }),
            vm_pool: lumen_vm::exec::FramePool::new(),
            vm_frame_pool: lumen_vm::exec::Pool::new(),
            vm_frame_one: lumen_vm::exec::Pool::new(),
            #[cfg(feature = "compiler")]
            vm_shared: Default::default(),
            stub_cache: std::cell::RefCell::new(
                vec![std::cell::Cell::new(StubEntry::default()); STUB_CACHE_MIN].into_boxed_slice(),
            ),
            stub_stores: std::cell::Cell::new(0),
            creation_pins: Default::default(),
            cur_coro: 0,
            inline_ic_safe: std::cell::Cell::new(true),
            str_units: Vec::new(),
            re_texts: Default::default(),
            re_texts_bytes: 0,
            re_text_last: None,
            regexp_last: None,
            map_data: Default::default(),
            extra_protos: Default::default(),
            lang: Default::default(),
            ta_meta: Default::default(),
            array_buffers: Default::default(),
            shared_buffers: Default::default(),
            can_block: true,
            atomics_wait_hook: None,
            pending_async_waits: Vec::new(),
            pending_timers: Vec::new(),
            agent_park: None,
            agent: None,
            typed_arrays: Default::default(),
            ta_cache: Default::default(),
            _ta_win: Default::default(),
            async_gens: std::collections::HashSet::new(),
            global_var_names: std::collections::HashSet::new(),
            gc_pins: Default::default(),
            ta_buffer: Default::default(),
            shadow_realms: Default::default(),
            data_views: Default::default(),
            regexps: Default::default(),
            regexp_programs: Default::default(),
            proxies: Default::default(),
            proxy_realms: Default::default(),
            new_target: Value::Undefined,
            pending_new_target: Value::Undefined,
            native_super_return_overrides: Vec::new(),
            ctor_caller_realm: None,
            realms: Default::default(),
            unhandled_rejections: Default::default(),
            promise_hooks: None,
            late_handled_rejections: None,
            task_errors: None,
            multiple_resolves_hook: None,
            temporal: Default::default(),
            temporal_cal: Default::default(),
            microtasks: std::collections::VecDeque::new(),
            async_context: Value::Undefined,
            host_state: Default::default(),
            #[cfg(feature = "embed")]
            host_heap: None,
            #[cfg(feature = "embed")]
            rejection_tracker: None,
            #[cfg(feature = "embed")]
            job_origin: None,
            #[cfg(feature = "embed")]
            code_policy: None,
            #[cfg(feature = "embed")]
            host_import_hook: None,
            #[cfg(feature = "embed")]
            host_module_count: 0,
            arg_bufs: Vec::new(),
            #[cfg(feature = "embed")]
            record_fields: Default::default(),
            #[cfg(feature = "embed")]
            arg_scratch: None,
            deferred_microtask_queue: None,
            generators: Default::default(),
            gc_next: GC_TRIGGER,
            gc_tick: 0,
            name_sites: Default::default(),
            stop: lumen_common::limits::StopFlags::new(),
            global_proxy: None,
            terminating: false,
            heap_limit_hit: false,
            live_limit: MAX_LIVE,
            heap_limit: 0,
            heap_fatal: false,
            near_limit: None,
            heap_ceiling: 0,
            scope_gc_next: SCOPE_GC_TRIGGER,
            super_call_ok: false,
            fn_frames: Vec::new(),
            cpu_prof: None,
            #[cfg(feature = "profiler")]
            call_trace: None,
            jit_mode: crate::JitMode::Hot,
            native_top: 0,
            in_native_call: false,
            records_callers: false,
            windows: Vec::new(),
            in_host_script: false,
            cur_site: frames::NO_SITE,
            thrown: None,
            sources: Default::default(),
            module_async_seq: 0,
            yield_raw_result: false,
            gen_step: GenStep::Object,
            pending_fn_name: None,
            pending_tail: None,
            template_cache: Default::default(),
            using_stack: Vec::new(),
            accessor_seq: 0,
            decorator_initializers: Vec::new(),
            decorator_metadata: None,
            annexb_fn_sync: Default::default(),
            deferred_ns: Default::default(),
            str_key_ic: StrKeyIc::new(),
            proxy_traps: proxy_ops::ProxyTraps::new(),
            deferred_ns_objs: Default::default(),
            mapped_arguments: Default::default(),
            legacy_fn_cache: Default::default(),
            args_tpls: Vec::new(),
            module_source_objs: Default::default(),
            weak: Default::default(),
            async_gen_busy: std::collections::HashSet::new(),
            async_gen_queue: Default::default(),
        }
    }

    pub(crate) fn new() -> Interp {
        let mut interp = Self::uninitialized();
        crate::builtins::install(&mut interp);
        // `this` at the top level is the global object (sloppy mode).
        let g = interp.global_this.clone();
        interp.global_env.borrow_mut().vars.insert(
            "this".to_string(),
            Binding {
                value: g,
                mutable: false,
                strict_immutable: true,
                initialized: true,
                import: false,
                deletable: false,
            },
        );
        // Register the main realm so a call back into main-realm code from inside another realm
        // swaps the main intrinsics back in (see `callee_realm_global`).
        let main = interp.snapshot_realm();
        let settings = Gc::as_ptr(&interp.global) as usize;
        interp.module_recs.select(settings);
        interp.modules.select(settings);
        interp.deferred_ns_objs.select(settings);
        interp
            .realms
            .insert(Gc::as_ptr(&interp.global) as usize, main);
        interp
    }

    // ----- error helpers ----------------------------------------------------------------------

    pub fn make_error(&self, kind: &str, message: impl Into<String>) -> Value {
        self.make_error_skip(kind, message, None)
    }

    /// [`Interp::make_error`], its stack trace leaving out the frames up to and including the
    /// innermost call of `skip` (see `stack_trace::capture_trace`).
    pub(crate) fn make_error_skip(
        &self,
        kind: &str,
        message: impl Into<String>,
        skip: Option<(usize, bool)>,
    ) -> Value {
        let proto = self
            .error_protos
            .get(kind)
            .cloned()
            .unwrap_or_else(|| self.error_protos["Error"].clone());
        let obj = Object::new(Some(proto));
        let stack = self.capture_trace(skip);
        obj.borrow_mut().set_exotic(Exotic::Error, Some(stack));
        let msg = message.into();
        if !msg.is_empty() {
            obj.borrow_mut()
                .props
                .insert("message", Property::builtin(Value::from_string(msg)));
        }
        Value::Obj(obj)
    }
    pub fn throw(&self, kind: &str, message: impl Into<String>) -> Abrupt {
        Abrupt::Throw(self.make_error(kind, message))
    }
    /// The SyntaxError a TypeScript parse failure throws: Node's message, with its
    /// `ERR_*_TYPESCRIPT_SYNTAX` code as the `code` property.
    /// The SyntaxError for a rejected TypeScript source `src` (`file`): Node's `code`, and
    /// Node's `stack` text (a code frame of the offending span, then
    /// `SyntaxError [code]: message`), which an uncaught report prints as Node does.
    pub(crate) fn throw_ts_syntax(
        &self,
        e: crate::parser::ParseError,
        file: &str,
        src: &str,
    ) -> Abrupt {
        let code = crate::typescript::error_code(&e.message);
        let stack = crate::typescript::node_error_text(
            file,
            src,
            crate::parser::ts_error_span(),
            e.line,
            &e.message,
        );
        let err = self.make_error("SyntaxError", e.message);
        if let Value::Obj(o) = &err {
            let mut o = o.borrow_mut();
            o.props.insert(
                "code",
                Property::builtin(Value::from_string(code.to_string())),
            );
            o.props
                .insert("stack", Property::builtin(Value::from_string(stack)));
        }
        Abrupt::Throw(err)
    }
    #[allow(dead_code)]
    pub fn type_err<T>(&self, message: impl Into<String>) -> Result<T, Abrupt> {
        Err(self.throw("TypeError", message))
    }

    // ----- typed arrays -----------------------------------------------------------------------

    /// Run `f` on the bytes of ArrayBuffer `buffer` (a SharedArrayBuffer's under its lock), or
    /// `None` when it is detached.
    #[inline]
    pub(crate) fn with_buffer_bytes<R>(
        &self,
        buffer: usize,
        f: impl FnOnce(&[u8]) -> R,
    ) -> Option<R> {
        if !self.shared_buffers.is_empty() {
            if let Some(&id) = self.shared_buffers.get(&buffer) {
                return shared_mem_get(id).map(|mem| f(&mem.lock().unwrap()));
            }
        }
        self.array_buffers.get(&buffer).map(|b| f(&b.bytes()))
    }

    /// [`with_buffer_bytes`](Self::with_buffer_bytes) with write access.
    #[inline]
    pub(crate) fn with_buffer_bytes_mut<R>(
        &self,
        buffer: usize,
        f: impl FnOnce(&mut [u8]) -> R,
    ) -> Option<R> {
        if !self.shared_buffers.is_empty() {
            if let Some(&id) = self.shared_buffers.get(&buffer) {
                return shared_mem_get(id).map(|mem| f(&mut mem.lock().unwrap()));
            }
        }
        self.array_buffers
            .get(&buffer)
            .map(|b| f(&mut b.bytes_mut()))
    }

    /// Whether ArrayBuffer `buffer` is immutable (a readonly store).
    #[inline]
    pub(crate) fn buffer_immutable(&self, buffer: usize) -> bool {
        self.array_buffers
            .get(&buffer)
            .is_some_and(|b| b.is_readonly())
    }

    /// Read element `idx` of a TypedArray as a Number (or undefined if out of range / detached).
    pub(crate) fn ta_read(&self, info: &TaInfo, idx: usize) -> Value {
        if idx >= self.ta_len(info).unwrap_or(0) {
            return Value::Undefined;
        }
        let es = info.kind.elsize();
        let start = info.offset + idx * es;
        self.with_buffer_bytes(info.buffer, |buf| {
            buf.get(start..start + es).map(|bytes| {
                if info.kind.is_bigint() {
                    Value::BigInt(info.kind.read_int(bytes).into())
                } else {
                    Value::Num(info.kind.read(bytes))
                }
            })
        })
        .flatten()
        .unwrap_or(Value::Undefined)
    }

    /// The raw bytes of `nelems` elements starting at element `elem_start` (None when the view
    /// is detached/out-of-bounds). Used for bitwise same-type copies that must preserve NaN bits.
    pub(crate) fn ta_read_bytes(
        &self,
        info: &TaInfo,
        elem_start: usize,
        nelems: usize,
    ) -> Option<Vec<u8>> {
        let es = info.kind.elsize();
        let start = info.offset + elem_start * es;
        let end = start + nelems * es;
        self.with_buffer_bytes(info.buffer, |buf| buf.get(start..end).map(<[u8]>::to_vec))
            .flatten()
    }

    /// Write raw bytes at element `elem_start` (bounds-checked; silently drops what doesn't fit).
    pub(crate) fn ta_write_bytes(&mut self, info: &TaInfo, elem_start: usize, bytes: &[u8]) {
        let start = info.offset + elem_start * info.kind.elsize();
        self.with_buffer_bytes_mut(info.buffer, |buf| {
            if let Some(dst) = buf.get_mut(start..start + bytes.len()) {
                dst.copy_from_slice(bytes);
            }
        });
    }

    /// Copy `nelems` raw elements from `src` (at `src_start`) into `dst` (at `dst_start`), both of
    /// the same element size, without an intermediate buffer. Overlapping ranges of one buffer
    /// copy as if the source were read first. Silently drops what doesn't fit, like
    /// [`ta_write_bytes`](Self::ta_write_bytes).
    pub(crate) fn ta_copy_bytes(
        &mut self,
        src: &TaInfo,
        src_start: usize,
        dst: &TaInfo,
        dst_start: usize,
        nelems: usize,
    ) {
        debug_assert_eq!(src.kind.elsize(), dst.kind.elsize());
        if !self.ta_copy_direct(src, src_start, dst, dst_start, nelems) {
            if let Some(bytes) = self.ta_read_bytes(src, src_start, nelems) {
                self.ta_write_bytes(dst, dst_start, &bytes);
            }
        }
    }

    /// [`ta_copy_bytes`](Self::ta_copy_bytes) between owned stores; `false` when it must take
    /// the snapshot path instead (SharedArrayBuffers, which can alias one memory under one
    /// lock; distinct stores over overlapping external memory; a busy store).
    fn ta_copy_direct(
        &self,
        src: &TaInfo,
        src_start: usize,
        dst: &TaInfo,
        dst_start: usize,
        nelems: usize,
    ) -> bool {
        if !self.shared_buffers.is_empty()
            && (self.shared_buffers.contains_key(&src.buffer)
                || self.shared_buffers.contains_key(&dst.buffer))
        {
            return false;
        }
        let es = src.kind.elsize();
        let range = |offset: usize, start: usize| {
            let lo = start.checked_mul(es)?.checked_add(offset)?;
            Some(lo..lo.checked_add(nelems.checked_mul(es)?)?)
        };
        let (Some(from), Some(to)) = (range(src.offset, src_start), range(dst.offset, dst_start))
        else {
            return true;
        };
        let (Some(s), Some(d)) = (
            self.array_buffers.get(&src.buffer),
            self.array_buffers.get(&dst.buffer),
        ) else {
            return true;
        };
        if std::ptr::eq::<ByteStore>(&**s, &**d) {
            let Ok(mut buf) = d.try_bytes_mut() else {
                return false;
            };
            if from.end <= buf.len() && to.end <= buf.len() {
                buf.copy_within(from, to.start);
            }
            return true;
        }
        let (sp, dp) = (s.as_ptr() as usize, d.as_ptr() as usize);
        if sp < dp + d.len() && dp < sp + s.len() {
            return false;
        }
        let (Ok(s), Ok(mut d)) = (s.try_bytes(), d.try_bytes_mut()) else {
            return false;
        };
        if let (Some(a), Some(b)) = (s.get(from), d.get_mut(to)) {
            b.copy_from_slice(a);
        }
        true
    }

    /// Atomically read-modify-write an integer TypedArray element: `f` maps the old raw value to
    /// the new one (or `None` for no write, as in a failed compareExchange). For a shared buffer
    /// the whole operation happens under one lock hold, so concurrent agents can't interleave
    /// (a lost `Atomics.add` increment would spin another agent's waitUntil loop forever).
    /// Returns the old value, or `None` when the index is out of range.
    pub(crate) fn ta_modify(
        &mut self,
        info: &TaInfo,
        idx: usize,
        f: impl FnOnce(i128) -> Option<i128>,
    ) -> Option<i128> {
        if idx >= self.ta_len(info).unwrap_or(0) {
            return None;
        }
        let es = info.kind.elsize();
        let start = info.offset + idx * es;
        self.with_buffer_bytes_mut(info.buffer, |buf| {
            let bytes = buf.get_mut(start..start + es)?;
            let old = info.kind.read_int(bytes);
            if let Some(new) = f(old) {
                info.kind.write_int(new, bytes);
            }
            Some(old)
        })
        .flatten()
    }

    /// Store a JS value into a TypedArray element, coercing per the element type. BigInt arrays
    /// require a BigInt (TypeError otherwise); numeric arrays coerce with ToNumber.
    pub(crate) fn ta_store(&mut self, info: &TaInfo, idx: usize, v: &Value) -> Result<(), Abrupt> {
        // IntegerIndexedElementSet: the value coerces FIRST (observable, spec order); a write
        // into an immutable buffer then fails like a non-writable data property — a TypeError in
        // strict mode, a silent no-op in sloppy.
        let immutable = self.buffer_immutable(info.buffer);
        if info.kind.is_bigint() {
            let n = self.to_bigint(v)?;
            if !immutable {
                self.ta_write_bigint(info, idx, n.to_i128_wrapping());
            }
        } else {
            let n = self.to_number(v)?;
            if !immutable {
                self.ta_write(info, idx, n);
            }
        }
        if immutable && self.flags.strict {
            return Err(self.throw(
                "TypeError",
                "Cannot write to a TypedArray over an immutable ArrayBuffer",
            ));
        }
        Ok(())
    }

    /// Write a BigInt (i128) into element `idx` (out-of-range writes are ignored).
    pub(crate) fn ta_write_bigint(&mut self, info: &TaInfo, idx: usize, n: i128) {
        if idx >= self.ta_len(info).unwrap_or(0) {
            return;
        }
        let es = info.kind.elsize();
        let start = info.offset + idx * es;
        self.with_buffer_bytes_mut(info.buffer, |buf| {
            if let Some(dst) = buf.get_mut(start..start + es) {
                info.kind.write_int(n, dst);
            }
        });
    }

    /// Write Number `n` into element `idx` of a TypedArray (out-of-range writes are ignored).
    pub(crate) fn ta_write(&mut self, info: &TaInfo, idx: usize, n: f64) {
        if idx >= self.ta_len(info).unwrap_or(0) {
            return;
        }
        let es = info.kind.elsize();
        let start = info.offset + idx * es;
        self.with_buffer_bytes_mut(info.buffer, |buf| {
            if let Some(dst) = buf.get_mut(start..start + es) {
                info.kind.write(n, dst);
            }
        });
    }

    // ----- symbols ----------------------------------------------------------------------------

    /// Mint a fresh symbol and register it (so it can be recovered from a property key later).
    pub fn new_symbol(&mut self, description: Option<Rc<str>>) -> Value {
        self.sym_counter += 1;
        let data = Rc::new(SymbolData {
            id: self.sym_counter,
            description,
        });
        self.sym_registry.insert(data.id, data.clone());
        Value::Sym(data)
    }

    /// The internal property-map key a symbol maps to. A leading NUL never appears in a real
    /// JS-authored property name in the suite, so it cleanly separates symbol keys from string keys.
    pub(crate) fn sym_key(data: &SymbolData) -> String {
        // The digits are written by hand: `format!` costs more than the lookups that follow.
        let mut digits = [0u8; 21];
        let (mut at, mut id) = (digits.len(), data.id);
        loop {
            at -= 1;
            digits[at] = b'0' + (id % 10) as u8;
            id /= 10;
            if id == 0 {
                break;
            }
        }
        let mut key = String::with_capacity(1 + digits.len() - at);
        key.push('\u{0}');
        key.extend(digits[at..].iter().map(|&d| d as char));
        key
    }
    pub(crate) fn is_sym_key(key: &str) -> bool {
        // `\0<digits>` (symbol slot) or `\0<lowercase word>` (internal marker) — a user-authored
        // string key that merely begins with NUL (legal in JS) must not be mistaken for either.
        key.strip_prefix('\u{0}').is_some_and(|r| {
            !r.is_empty()
                && r.bytes()
                    .all(|b| b.is_ascii_digit() || b.is_ascii_lowercase() || b == b'_' || b == b'-')
        })
    }
    /// Whether `key` is an internal private-element key. Every runtime private name carries a
    /// `\u{1}<serial>` suffix (auto-accessor backings a `\u{0}` marker), so a user property whose
    /// *string* name merely starts with `#` (a computed key) is not mistaken for one.
    pub(crate) fn is_private_key(key: &str) -> bool {
        key.starts_with('#') && (key.contains('\u{1}') || key.contains('\u{0}'))
    }
    /// Recover the symbol `Value` behind an internal symbol key (for `getOwnPropertySymbols`).
    pub(crate) fn sym_from_key(&self, key: &str) -> Option<Value> {
        let id: u64 = key.strip_prefix('\u{0}')?.parse().ok()?;
        self.sym_registry.get(&id).map(|d| Value::Sym(d.clone()))
    }

    // ----- object construction ----------------------------------------------------------------

    pub fn new_object(&self) -> Gc {
        Object::new(Some(self.object_proto.clone()))
    }

    /// The active realm's published global-this value. For a browser window this is its
    /// WindowProxy; the backing global object remains available as `Ctx::global_object()`.
    pub fn global_this(&self) -> Value {
        self.global_this_value()
    }

    /// The active realm's published global-this value.
    pub fn global_this_value(&self) -> Value {
        self.global_this.clone()
    }

    /// [[Get]] for embedders: like [`Self::get_member`] but surfaces a thrown value rather than
    /// the crate-internal `Abrupt` completion, so op crates can propagate it as `Err(Value)`.
    pub fn member_get(&mut self, base: &Value, key: &str) -> Result<Value, Value> {
        self.get_member(base, key).map_err(|a| match a {
            Abrupt::Throw(v) => v,
            _ => self.make_error(
                "Error",
                "unexpected non-throw completion during property get",
            ),
        })
    }

    /// Perform the intrinsic `Reflect.get(target, key, receiver)` operation without looking up
    /// the author-visible `Reflect` global. Host adapters use this when their native behavior
    /// must remain stable after script code replaces `Reflect.get`.
    pub fn reflect_get(
        &mut self,
        target: &Value,
        key: &Value,
        receiver: &Value,
    ) -> Result<Value, Value> {
        if let (Value::Obj(object), Value::Str(key)) = (target, key) {
            if let Some(getter) = self.plain_getter(object, key.as_str()) {
                return self.call(getter, receiver.clone(), &[]).map_err(abrupt_value);
            }
        }
        crate::builtins::reflect::reflect_get(
            self,
            Value::Undefined,
            &[target.clone(), key.clone(), receiver.clone()],
        )
    }

    /// The getter that reading `object[key]` calls, when only ordinary objects are asked for it.
    fn plain_getter(&self, object: &Gc, key: &str) -> Option<Value> {
        if key.as_bytes().first().is_some_and(|b| b.is_ascii_digit()) || Gc::ptr_eq(object, &self.global) {
            return None;
        }
        let mut current = Gc::as_ptr(object);
        loop {
            // SAFETY: `object` keeps the chain alive, and nothing runs during the walk.
            let b = unsafe { (*current).try_borrow() }.ok()?;
            // Functions make some of their properties when they are asked for them.
            if !b.ic_plain.get() || !matches!(b.exotic, Exotic::None) || !matches!(b.call, Callable::None) {
                return None;
            }
            if let Some(property) = b.props.get(key) {
                return property.getter().filter(|getter| property.accessor() && getter.is_callable()).cloned();
            }
            current = Gc::as_ptr(b.proto.as_ref()?);
        }
    }

    /// Perform the intrinsic `Reflect.has(target, key)` operation without looking up the
    /// author-visible `Reflect` global.
    pub fn reflect_has(&mut self, target: &Value, key: &Value) -> Result<bool, Value> {
        if let (Value::Obj(_), Value::Str(key)) = (target, key) {
            return self.js_has_property(target, key.as_str()).map_err(abrupt_value);
        }
        match crate::builtins::reflect::reflect_has(
            self,
            Value::Undefined,
            &[target.clone(), key.clone()],
        )? {
            Value::Bool(found) => Ok(found),
            _ => unreachable!("intrinsic Reflect.has always returns a boolean"),
        }
    }

    /// Perform the intrinsic `Reflect.getOwnPropertyDescriptor(target, key)` operation without
    /// looking up the author-visible `Reflect` global. Returns `undefined` when the property is
    /// absent and otherwise returns the ordinary descriptor object.
    pub fn reflect_get_own_property_descriptor(
        &mut self,
        target: &Value,
        key: &Value,
    ) -> Result<Value, Value> {
        crate::builtins::reflect::reflect_gopd(
            self,
            Value::Undefined,
            &[target.clone(), key.clone()],
        )
    }

    /// Perform intrinsic `Reflect.defineProperty` without reading author-visible globals.
    pub fn reflect_define_property(&mut self,target:&Value,key:&Value,descriptor:&Value)->Result<bool,Value> {
        match crate::builtins::reflect::reflect_define(self,Value::Undefined,&[target.clone(),key.clone(),descriptor.clone()])? {
            Value::Bool(success)=>Ok(success),
            _=>unreachable!("intrinsic Reflect.defineProperty always returns a boolean"),
        }
    }

    /// Perform intrinsic `Reflect.setPrototypeOf` without reading author-visible globals.
    pub fn reflect_set_prototype_of(
        &mut self,
        target: &Value,
        prototype: &Value,
    ) -> Result<bool, Value> {
        match crate::builtins::reflect::reflect_set_prototype_of(
            self,
            Value::Undefined,
            &[target.clone(), prototype.clone()],
        )? {
            Value::Bool(success) => Ok(success),
            _ => unreachable!("intrinsic Reflect.setPrototypeOf always returns a boolean"),
        }
    }

    /// Create an ordinary ECMAScript Proxy using the engine's intrinsic Proxy implementation,
    /// without reading the mutable `Proxy` binding from the current global object.
    pub fn create_proxy(&mut self, target: Value, handler: Value) -> Result<Value, Value> {
        crate::builtins::proxy::make_proxy(self, target, handler)
    }

    /// [[Set]] for embedders (see [`Self::member_get`]).
    /// Returns the internal success flag without applying the caller's strict-mode policy.
    /// A rejected write returns `false`; exceptions from getters, setters or proxies propagate.
    pub fn member_try_set(&mut self, base: &Value, key: &str, value: Value) -> Result<bool, Value> {
        // set_member_recv also implements PutValue paths; like intrinsic Reflect.set's
        // forwarding path, suppress that policy while running the internal operation.
        let saved = core::mem::replace(&mut self.flags.strict, false);
        let result = self.set_member_recv(base, key, value, base.clone());
        self.flags.strict = saved;
        result.map_err(abrupt_value)
    }

    /// [[Set]] for embedders using the current script's strict-mode policy.
    pub fn member_set(&mut self, base: &Value, key: &str, value: Value) -> Result<(), Value> {
        self.set_member(base, key, value).map_err(|a| match a {
            Abrupt::Throw(v) => v,
            _ => self.make_error(
                "Error",
                "unexpected non-throw completion during property set",
            ),
        })
    }

    // ----- embed helpers for host addons (N-API) ---------------------------------------------

    /// A stable identity for an object value (its heap address), or `None` for a non-object.
    /// Used by host addons to key per-object native state (`napi_wrap`) and to implement `===`
    /// on objects without exposing the object handle.
    pub fn object_addr(&self, v: &Value) -> Option<usize> {
        v.as_obj().map(|o| Gc::as_ptr(o) as usize)
    }

    /// Whether `v` has Proxy exotic behavior. Hosts need this for Node's
    /// `util.types.isProxy()`; exposing the predicate avoids leaking proxy targets or handlers.
    pub fn is_proxy_value(&self, v: &Value) -> bool {
        self.object_addr(v)
            .is_some_and(|ptr| self.proxies.contains_key(&ptr))
    }

    /// `(status, value)` of a promise (0 pending, 1 fulfilled, 2 rejected), for hosts that
    /// render promises the way Node's `util.inspect` does. `None` for a non-promise.
    pub fn promise_state_for_host(&self, v: &Value) -> Option<(u8, Value)> {
        crate::eval::promise_fast::promise_state(v)
    }

    /// A host consuming a promise's settlement reports its rejection itself.
    pub fn observe_promise_for_host(&mut self, value: &Value) {
        if crate::eval::promise_fast::promise_state(value).is_some() {
            self.perform_then(
                value.as_obj().unwrap(),
                crate::eval::promise_fast::Reaction::then(
                    Value::Undefined,
                    Value::Undefined,
                    Value::Undefined,
                    self.async_context.clone(),
                ),
            );
        }
    }

    /// `(target, handler)` of a proxy, for `util.inspect(proxy, { showProxy: true })`.
    /// The remaining entries of a Map/Set iterator without advancing it, see
    /// [`crate::builtins::collections::map_set_iter_preview`].
    pub fn preview_entries_for_host(&self, v: &Value) -> Option<(Vec<Value>, bool)> {
        crate::builtins::collections::map_set_iter_preview(self, v.as_obj()?)
    }

    pub fn proxy_parts_for_host(&self, v: &Value) -> Option<(Value, Value)> {
        let ptr = self.object_addr(v)?;
        self.proxies.get(&ptr).cloned()
    }

    /// End this realm now: every safe point from here on throws (see `Engine::set_interrupt`).
    /// Only meaningful with an interrupt installed — `process.exit` in an embedded realm uses it
    /// so a `catch` around the exit cannot keep the program running for another 255 calls.
    pub fn terminate_for_host(&mut self) {
        if self.stop.has_interrupt() {
            self.terminating = true;
        }
    }

    /// The embedder's interrupt flag, for a native call that has to wait on something the engine
    /// cannot see (a child process, a read): poll it, then unwind with
    /// [`Interp::poll_interrupt_for_host`].
    pub fn interrupt_for_host(&self) -> Option<std::sync::Arc<std::sync::atomic::AtomicBool>> {
        self.stop.interrupt_flag().cloned()
    }

    /// Throw the realm's termination if the embedder asked it to stop.
    pub fn poll_interrupt_for_host(&mut self) -> Result<(), Value> {
        self.poll_interrupt().map_err(|a| match a {
            Abrupt::Throw(v) => v,
            _ => Value::Undefined,
        })
    }

    /// Run lumen's cycle collector and return the number of reclaimed heap objects.
    pub fn collect_garbage_for_host(&mut self) -> i64 {
        let before = crate::value::live_objects();
        if let Some(observer) = self.host_state.get_mut::<crate::gc_log::GcObserver>() {
            observer.forced_next = true;
        }
        self.gc_collect();
        #[cfg(feature = "embed")]
        self.sweep_host_objects();
        before.saturating_sub(crate::value::live_objects())
    }

    /// Developer census of the live heap: what the objects are, how much of their property
    /// storage is slack, and the scope/binding population. Printed on each collection under
    /// `LUMEN_HEAP_CENSUS`.
    fn heap_census(&self) {
        use std::mem::size_of;
        let objs = crate::value::gc_snapshot();
        let (mut funcs, mut protos_of_fn, mut arrays, mut plain, mut with_sidecar) =
            (0, 0, 0, 0, 0);
        let (mut ent_len, mut ent_cap, mut empty_props) = (0usize, 0usize, 0usize);
        let (mut shared_maps, mut shared_entries) = (0usize, 0usize);
        let (mut owned_shapes, mut owned_keys, mut elem_entries) = (0usize, 0usize, 0usize);
        let mut hist = [0usize; 9];
        for o in &objs {
            let b = o.borrow();
            let c = b.props.census();
            if c.entries_shared {
                shared_maps += 1;
                shared_entries += c.entries_len;
            } else {
                ent_len += c.entries_len;
                ent_cap += c.entries_cap;
            }
            elem_entries += c.entries_len - c.named_len;
            if c.owned_shape_keys != 0 {
                owned_shapes += 1;
                owned_keys += c.owned_shape_keys;
            }
            if c.has_sidecar {
                with_sidecar += 1;
            }
            if c.entries_len == 0 {
                empty_props += 1;
            }
            hist[c.entries_len.min(8)] += 1;
            match (&b.call, &b.exotic) {
                (Callable::User(_), _) => funcs += 1,
                (_, Exotic::Array) => arrays += 1,
                (Callable::None, Exotic::None) => plain += 1,
                _ => {}
            }
            if let Callable::User(_) = &b.call {
                if let Some(Value::Obj(p)) = b.props.get("prototype").map(|p| p.value()) {
                    if p.borrow().props.get("constructor").is_some() {
                        protos_of_fn += 1;
                    }
                }
            }
        }
        // Distinct function nodes reachable from live closures: how many keep a body, and how
        // many of those can never release it (parsed eagerly, no lazy record).
        let mut nodes: std::collections::HashSet<*const crate::ast::Function> = Default::default();
        let (mut with_body, mut eager_with_body, mut eager_stmts) = (0usize, 0usize, 0usize);
        for o in &objs {
            let b = o.borrow();
            if let Callable::User(u) = &b.call {
                if nodes.insert(Rc::as_ptr(&u.func)) {
                    if let Some(body) = u.func.parsed_body() {
                        with_body += 1;
                        if u.func.lazy.borrow().is_none() {
                            eager_with_body += 1;
                            eager_stmts += body.len();
                        }
                    }
                }
            }
        }
        eprintln!(
            "[census] function nodes behind live closures={} with_body={} eager_with_body={} (top-level stmts {})",
            nodes.len(),
            with_body,
            eager_with_body,
            eager_stmts
        );
        let entry = size_of::<Property>();
        eprintln!(
            "[census] objects={} (obj {} B + rc/refcell) user_fns={} fn_protos={} arrays={} plain={} sidecar={} empty_props={}",
            objs.len(),
            size_of::<Object>(),
            funcs,
            protos_of_fn,
            arrays,
            plain,
            with_sidecar,
            empty_props
        );
        eprintln!(
            "[census] entries owned used={} ({} KB) reserved={} ({} KB) slack={} KB; shared-block maps={} ({} entries seen through them); props-per-object histogram 0..8+: {:?}",
            ent_len,
            ent_len * entry / 1024,
            ent_cap,
            ent_cap * entry / 1024,
            (ent_cap - ent_len) * entry / 1024,
            shared_maps,
            shared_entries,
            hist
        );
        let sc = crate::value::shape_table_census();
        eprintln!(
            "[census] shapes shared={} ({} keys; {} flat lists holding {} keys, {} hash indexes; ~{} KB) owned={} ({} keys, {} KB); element entries={}",
            sc.shapes,
            sc.keys,
            sc.flat_lists,
            sc.flat_keys,
            sc.indexes,
            sc.bytes / 1024,
            owned_shapes,
            owned_keys,
            owned_keys * size_of::<Rc<str>>() / 1024,
            elem_entries
        );
        let scopes = crate::value::scope_snapshot();
        let (mut b_len, mut b_cap, mut small, mut template, mut large) = (0usize, 0usize, 0, 0, 0);
        for e in &scopes {
            let (l, c, mode) = e.borrow().vars.census();
            b_len += l;
            b_cap += c;
            match mode {
                "small" => small += 1,
                "template" => template += 1,
                _ => large += 1,
            }
        }
        eprintln!(
            "[census] scopes={} (scope {} B) small={} template={} large={} bindings used={} reserved={} (binding {} B, small entry {} B)",
            scopes.len(),
            size_of::<Scope>(),
            small,
            template,
            large,
            b_len,
            b_cap,
            size_of::<Binding>(),
            size_of::<(Rc<str>, Binding)>()
        );
        eprintln!(
            "[census] lazy function nodes registered={} (Function {} B, LazyBody {} B, ParseError {} B)",
            crate::value::lazy_function_registry_len(),
            size_of::<crate::ast::Function>(),
            size_of::<crate::ast::LazyBody>(),
            size_of::<crate::parser::ParseError>()
        );
        eprintln!(
            "[census] sizes: Value={} Property={} Props={} Object={} Callable={} Exotic={} Expr={} Stmt={} Function={} Chunk={} Op={}",
            size_of::<Value>(),
            size_of::<Property>(),
            size_of::<crate::value::Props>(),
            size_of::<Object>(),
            size_of::<Callable>(),
            size_of::<Exotic>(),
            size_of::<crate::ast::Expr>(),
            size_of::<crate::ast::Stmt>(),
            size_of::<crate::ast::Function>(),
            size_of::<crate::bytecode::Chunk>(),
            size_of::<crate::bytecode::Op>()
        );
    }

    /// Hand freed pages back to the OS. For a host that has just collected while idle; the
    /// collector itself only does this after a large sweep.
    pub fn release_unused_memory_for_host(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        crate::fastalloc::trim();
    }

    /// Current number of heap objects tracked by the engine.
    pub fn live_object_count(&self) -> i64 {
        crate::value::live_objects()
    }

    /// Execute all currently queued promise reaction jobs synchronously.
    pub fn drain_microtasks_for_host(&mut self) {
        self.drain_microtasks();
    }

    /// `Object.getPrototypeOf(v)` — the value's `[[Prototype]]` (`null` when there is none).
    pub fn prototype_of(&self, v: &Value) -> Value {
        match v.as_obj().and_then(|o| o.borrow().proto.clone()) {
            Some(p) => Value::Obj(p),
            None => Value::Null,
        }
    }

    /// Whether `v` is an Error object (has the error exotic on itself or anywhere up its
    /// prototype chain — so subclass instances count too).
    pub fn is_error_value(&self, v: &Value) -> bool {
        let mut cur = v.as_obj().cloned();
        while let Some(o) = cur {
            if matches!(o.borrow().exotic, Exotic::Error) {
                return true;
            }
            cur = o.borrow().proto.clone();
        }
        false
    }

    /// The `===` (SameValueNonNumeric / strict-equality) predicate, for host addons.
    pub fn values_strict_equal(&self, a: &Value, b: &Value) -> bool {
        self.strict_equals(a, b)
    }

    /// Whether the current native call is a construct (`new`) — a native constructor uses this to
    /// build its instance only under `new`.
    pub fn is_constructing(&self) -> bool {
        self.flags.constructing
    }

    /// The active `new.target`, or `undefined` outside constructor execution. Native platform
    /// constructors use this to identify the derived constructor when a built-in superclass is
    /// invoked through `super()`.
    pub fn current_new_target(&self) -> Value {
        self.new_target.clone()
    }

    /// Make the current native constructor used by `super()` return an existing object as the
    /// derived constructor's `this`. This is opt-in; native built-ins retain the default behavior
    /// of grafting their internal slots onto the allocated derived instance.
    ///
    /// Hosts should call this only from the corresponding native `CtorRet` builder and only when
    /// the returned object is the actual platform instance represented by that constructor.
    pub fn replace_current_native_super_result(&mut self, value: Value) -> Result<(), Value> {
        if !matches!(value, Value::Obj(_)) {
            return Err(self.make_error(
                "TypeError",
                "native super-constructor replacement must be an object",
            ));
        }
        let Some(slot) = self.native_super_return_overrides.last_mut() else {
            return Err(
                self.make_error("InvalidStateError", "no native super-constructor is active")
            );
        };
        if slot.is_some() {
            return Err(self.make_error(
                "InvalidStateError",
                "native super-constructor replacement was already selected",
            ));
        }
        *slot = Some(value);
        Ok(())
    }

    /// A fresh object with an explicit `[[Prototype]]` (`null` → no prototype). For host addons
    /// creating instances with a class's prototype.
    pub fn new_object_with_proto(&self, proto: &Value) -> Value {
        Value::Obj(Object::new(proto.as_obj().cloned()))
    }

    /// Mark a native function as a constructor and wire up its `prototype`/`constructor` link, so
    /// `new ctor()` is legal and instances inherit from `proto`. Both links are non-enumerable,
    /// as for a JS `class`.
    pub fn set_constructor_prototype(&self, ctor: &Value, proto: &Value) {
        if let Some(c) = ctor.as_obj() {
            c.borrow_mut().is_constructor = true;
            c.borrow_mut().props.insert(
                "prototype",
                Property::data(proto.clone(), false, false, false),
            );
        }
        if let Some(p) = proto.as_obj() {
            p.borrow_mut().props.insert(
                "constructor",
                Property::data(ctor.clone(), true, false, true),
            );
        }
    }

    /// Intrinsic property definition for host addons, preserving descriptors, symbols and
    /// ordinary/proxy invariants independently of mutable JavaScript Object methods.
    pub fn define_property_value(
        &mut self,
        target: &Value,
        key: Value,
        descriptor: &Value,
    ) -> Result<(), Value> {
        crate::builtins::object_define_property(self, target.clone(), key, descriptor.clone())
            .map(|_| ())
    }

    /// Delete a named property through the ordinary/proxy delete operation without
    /// consulting author-modified Reflect methods. A non-configurable property returns false.
    pub fn delete_member(&mut self, target: &Value, key: &str) -> Result<bool, Value> {
        self.delete_prop_with(target.clone(), key, false)
            .map(|value| matches!(value, Value::Bool(true)))
            .map_err(abrupt_value)
    }

    /// Intrinsic own-property query, including symbol keys and proxy invariants.
    pub fn has_own_property_value(&mut self, target: &Value, key: &Value) -> Result<bool, Value> {
        let key = self.to_property_key(key).map_err(abrupt_value)?;
        crate::builtins::has_own_property_trapped(self, target, &key)
    }
    /// Array brand query for native API conversions (proxies follow IsArray).
    pub fn is_array_value(&mut self, value: &Value) -> Result<bool, Value> {
        crate::builtins::json_is_array(self, value)
    }
    /// Define an accessor (getter/setter) property on `target`. For host addons registering class
    /// accessors (`napi_define_class` with getter/setter descriptors).
    pub fn define_accessor_value(
        &self,
        target: &Value,
        name: &str,
        get: Option<Value>,
        set: Option<Value>,
        enumerable: bool,
    ) {
        if let Some(o) = target.as_obj() {
            o.borrow_mut()
                .props
                .insert(name, Property::accessor_prop(get, set, enumerable, true));
        }
    }

    /// A TypedArray's `(napi element-type code, byte length, data pointer)`, or `None` for a
    /// non-typed-array. The pointer aliases the live backing store; it is valid until the buffer
    /// is resized or detached. For `napi_get_typedarray_info`.
    pub fn typed_array_raw(&mut self, v: &Value) -> Option<(u8, usize, *mut u8)> {
        let obj = v.as_obj()?;
        let info = self
            .typed_arrays
            .get(&(Gc::as_ptr(obj) as usize))
            .copied()?;
        // A SharedArrayBuffer's real bytes are protected by the shared-backing mutex. The raw
        // N-API pointer API cannot carry that lock, so it must not expose the metadata-only store.
        if self.shared_buffers.contains_key(&info.buffer) {
            return None;
        }
        let len = self.ta_len(&info)?;
        let code = match info.kind {
            crate::value::TaKind::I8 => 0u8,
            crate::value::TaKind::U8 => 1,
            crate::value::TaKind::U8Clamped => 2,
            crate::value::TaKind::I16 => 3,
            crate::value::TaKind::U16 => 4,
            crate::value::TaKind::I32 => 5,
            crate::value::TaKind::U32 => 6,
            crate::value::TaKind::F32 => 7,
            crate::value::TaKind::F64 => 8,
            crate::value::TaKind::I64 => 9,
            crate::value::TaKind::U64 => 10,
            crate::value::TaKind::F16 => 1, // no N-API code for float16; report bytes
        };
        let byte_len = len * info.kind.elsize();
        let buf = self.array_buffers.get(&info.buffer)?;
        // SAFETY: `ta_len` succeeded, so `offset` is within the store.
        let ptr = unsafe { buf.as_ptr_escaping().add(info.offset) };
        Some((code, byte_len, ptr))
    }

    /// The internal TypedArray element kind, or `None` when `v` is not a TypedArray.
    /// The kind is retained even when the underlying buffer is detached.
    /// Unlike the N-API-compatible code from [`typed_array_raw`], this preserves distinctions
    /// such as `Uint8Array` versus `Float16Array`.
    pub fn typed_array_kind(&self, v: &Value) -> Option<crate::value::TaKind> {
        let obj = v.as_obj()?;
        self.typed_arrays
            .get(&(Gc::as_ptr(obj) as usize))
            .map(|info| info.kind)
    }

    /// The current byte length of a live TypedArray view, or `None` when `v` is not a live
    /// TypedArray. Callers can check a byte budget before copying its contents.
    pub fn typed_array_byte_len(&self, v: &Value) -> Option<usize> {
        let obj = v.as_obj()?;
        let info = *self.typed_arrays.get(&(Gc::as_ptr(obj) as usize))?;
        self.ta_len(&info)?.checked_mul(info.kind.elsize())
    }

    /// Build the generator/iterator object whose `next`/`return`/`throw` drive its coroutine (stored
    /// separately in `self.generators`).
    fn make_generator(&mut self, is_async: bool, gen_proto: Option<Value>) -> Value {
        // GetPrototypeFromConstructor: the instance's [[Prototype]] is the generator function's
        // `.prototype` (which chains to %GeneratorPrototype% / %AsyncGeneratorPrototype%, where
        // next/return/throw and @@asyncIterator live), else the intrinsic directly.
        let intrinsic = if is_async {
            "%AsyncGeneratorPrototype%"
        } else {
            "%GeneratorPrototype%"
        };
        let proto = match gen_proto {
            Some(Value::Obj(o)) => Some(o),
            _ => self.extra_protos.get(intrinsic).cloned(),
        }
        .or_else(|| Some(self.object_proto.clone()));
        Value::Obj(Object::new(proto))
    }

    /// Whether this is not the realm's own thread, but that of a generator or an async function.
    pub fn is_off_driver(&self) -> bool {
        crate::coroutine::in_coroutine()
    }

    /// Execute a thread-affine host call on the realm's owning native thread. Async
    /// coroutine workers hand off exclusively; nested workers forward through their drivers.
    pub fn on_driver(
        &mut self,
        call: impl FnOnce(&mut Self) -> Result<Value, Value> + 'static,
    ) -> Result<Value, Value> {
        crate::coroutine::driver_call(self, Box::new(call))
    }

    /// Invoke a native callable (bare `fn` or data-carrying closure) — the shared body for the
    /// call/construct/super dispatch paths.
    pub(crate) fn dispatch_native(
        &mut self,
        call: &Callable,
        this: Value,
        args: &[Value],
    ) -> Result<Value, Value> {
        // Tag the call site while the native runs: a function it calls back sees a builtin
        // caller (`fn.caller` is null, see `bytecode::reflect`), and link its frame record.
        let site = self.cur_site;
        let held = frames::hold_receiver(&this);
        let ctx = frames::NativeCtx {
            prev: self.native_top,
            site,
            construct: self.flags.constructing,
            hidden: std::cell::Cell::new(false),
            id: match call {
                Callable::Native(f) => *f as usize,
                _ => 0,
            },
            recv_kind: frames::recv_kind(&this),
            this: frames::held_ptr(&held),
        };
        let mut scope = NativeFrameScope::enter(self, &ctx, site);
        let saved_in_native = std::mem::replace(&mut scope.interp().in_native_call, true);
        let r = match call {
            Callable::Native(f) => f(scope.interp(), this, args),
            Callable::NativeData(data) => {
                let f = data.func.clone();
                f(scope.interp(), this, args)
            }
            _ => unreachable!("dispatch_native on a non-native callable"),
        };
        scope.interp().in_native_call = saved_in_native;
        drop(scope);
        r
    }

    /// A function `Value` backed by a data-carrying native closure — the embedder API for host
    /// functions that must capture state (N-API callbacks carrying a C fn pointer + `void*`).
    pub fn new_native_fn(
        &self,
        name: &str,
        len: usize,
        f: std::rc::Rc<crate::value::NativeClosure>,
    ) -> Value {
        Value::Obj(self.make_native_closure(name, len, f))
    }

    /// A function object backed by a data-carrying native closure (see [`NativeClosure`]). Like
    /// [`make_native`], but the callable can capture host state (used for N-API functions).
    pub fn make_native_closure(
        &self,
        name: &str,
        len: usize,
        f: std::rc::Rc<crate::value::NativeClosure>,
    ) -> Gc {
        let obj = Object::new(Some(self.function_proto.clone()));
        {
            let mut b = obj.borrow_mut();
            b.call = Callable::NativeData(Rc::new(crate::value::NativeCallable { func: f }));
            b.props.insert(
                "length",
                Property::data(Value::Num(len as f64), false, false, true),
            );
            b.props.insert(
                "name",
                Property::data(Value::from_string(name.to_string()), false, false, true),
            );
        }
        obj
    }

    pub fn make_native(&self, name: &str, len: usize, f: NativeFn) -> Gc {
        let obj = Object::new(Some(self.function_proto.clone()));
        {
            let mut b = obj.borrow_mut();
            b.call = Callable::Native(f);
            b.props.insert(
                "length",
                Property::data(Value::Num(len as f64), false, false, true),
            );
            b.props.insert(
                "name",
                Property::data(Value::from_string(name.to_string()), false, false, true),
            );
        }
        obj
    }

    /// Define a native method on `target` (non-enumerable, as built-ins are).
    pub fn def_method(&self, target: &Gc, name: &str, len: usize, f: NativeFn) {
        let func = self.make_native(name, len, f);
        target
            .borrow_mut()
            .props
            .insert(name, Property::builtin(Value::Obj(func)));
    }

    /// Embedder host state (typed per-subsystem slots + the resource table). This is how a
    /// native fn reaches Rust state: `NativeFn` is a bare `fn` pointer and cannot capture.
    pub fn op_state(&mut self) -> &mut crate::host::OpState {
        &mut self.host_state
    }

    /// Shorthand for `op_state().get_mut::<T>()`.
    pub fn host_mut<T: std::any::Any>(&mut self) -> Option<&mut T> {
        self.host_state.get_mut()
    }

    /// Shorthand for `op_state().resources`.
    pub fn resource_table(&mut self) -> &mut crate::host::ResourceTable {
        &mut self.host_state.resources
    }

    /// [`call`](Interp::call) with an abrupt completion lowered to the thrown value — the
    /// shape a [`NativeFn`] returns, for native fns that call back into JS.
    pub fn invoke(&mut self, callee: Value, this: Value, args: &[Value]) -> Result<Value, Value> {
        self.call(callee, this, args).map_err(abrupt_value)
    }

    /// [`construct`](Interp::construct) with an abrupt completion lowered to the thrown value —
    /// the embed-friendly `new callee(...args)` (used by N-API's `napi_new_instance` /
    /// `napi_create_promise`).
    pub fn construct_value(&mut self, callee: Value, args: &[Value]) -> Result<Value, Value> {
        self.construct(callee, args).map_err(abrupt_value)
    }

    /// ToNumber with the abrupt completion lowered to the thrown value (see [`invoke`]).
    /// Conversions can throw: they may run user `valueOf`/`toString`.
    pub fn coerce_number(&mut self, v: &Value) -> Result<f64, Value> {
        self.to_number(v).map_err(abrupt_value)
    }

    /// ToString with the abrupt completion lowered to the thrown value (see [`invoke`]).
    pub fn coerce_string(&mut self, v: &Value) -> Result<Rc<str>, Value> {
        self.to_string(v).map(|s| (&s).into()).map_err(abrupt_value)
    }

    /// The bytes a TypedArray view covers (`None` when `v` isn't a typed array or its buffer
    /// is detached). The embedder's binary bridge: encoders/crypto/fetch move bytes through
    /// this.
    pub fn typed_array_bytes(&self, v: &Value) -> Option<Vec<u8>> {
        self.with_typed_array_bytes(v, <[u8]>::to_vec)
    }

    /// Read a live TypedArray's exact byte range without allocating a copy.
    /// The callback must not execute JavaScript or access the backing buffer again:
    /// ordinary buffers remain borrowed and shared buffers remain locked until it returns.
    pub fn with_typed_array_bytes<R>(&self, v: &Value, read: impl FnOnce(&[u8]) -> R) -> Option<R> {
        let obj = v.as_obj()?;
        let info = self
            .typed_arrays
            .get(&(Gc::as_ptr(obj) as usize))
            .copied()?;
        let bytes = self.ta_len(&info)?.checked_mul(info.kind.elsize())?;
        let end = info.offset.checked_add(bytes)?;
        self.with_buffer_bytes(info.buffer, |buffer| buffer.get(info.offset..end).map(read))
            .flatten()
    }

    /// Write a live TypedArray's exact byte range in place (a shared buffer stays locked while
    /// `fill` runs). `None` when `v` is not a live TypedArray over a writable buffer.
    /// The callback must not execute JavaScript.
    pub fn with_typed_array_bytes_mut<R>(
        &self,
        v: &Value,
        fill: impl FnOnce(&mut [u8]) -> R,
    ) -> Option<R> {
        let obj = v.as_obj()?;
        let info = self
            .typed_arrays
            .get(&(Gc::as_ptr(obj) as usize))
            .copied()?;
        let bytes = self.ta_len(&info)?.checked_mul(info.kind.elsize())?;
        let end = info.offset.checked_add(bytes)?;
        if self.buffer_immutable(info.buffer) {
            return None;
        }
        self.with_buffer_bytes_mut(info.buffer, |buffer| {
            buffer.get_mut(info.offset..end).map(fill)
        })
        .flatten()
    }

    /// Overwrite a TypedArray's covered bytes from the start (a write past the view's end is
    /// a bounds-checked no-op, matching the engine's internal write semantics). `false` when
    /// `v` isn't a typed array.
    pub fn typed_array_set_bytes(&mut self, v: &Value, bytes: &[u8]) -> bool {
        let Some(obj) = v.as_obj() else {
            return false;
        };
        let Some(info) = self.typed_arrays.get(&(Gc::as_ptr(obj) as usize)).copied() else {
            return false;
        };
        self.ta_write_bytes(&info, 0, bytes);
        true
    }

    /// A fresh `Uint8Array` holding `bytes`, constructed through the realm's own
    /// `Uint8Array` constructor.
    pub fn make_uint8array(&mut self, bytes: &[u8]) -> Result<Value, Value> {
        let global = Value::Obj(self.global.clone());
        let ctor = self
            .get_member(&global, "Uint8Array")
            .map_err(abrupt_value)?;
        let ta = self
            .construct(ctor, &[Value::Num(bytes.len() as f64)])
            .map_err(abrupt_value)?;
        self.typed_array_set_bytes(&ta, bytes);
        Ok(ta)
    }

    /// A fresh (fixed-length) `ArrayBuffer` that takes ownership of `bytes` without copying.
    pub fn make_array_buffer_from(&mut self, bytes: Vec<u8>) -> Value {
        crate::builtins::typedarray::array_buffer_from_vec(self, bytes)
    }

    /// Export a genuine fixed-length SharedArrayBuffer without exposing its process-global id.
    /// A plain object (including one with forged internal-looking properties) returns `None`.
    /// Growable shared buffers are refused until cross-realm length tracking is implemented.
    pub fn export_shared_array_buffer(
        &self,
        value: &Value,
    ) -> Result<Option<SharedBufferHandle>, Value> {
        let Some(object) = value.as_obj() else {
            return Ok(None);
        };
        let pointer = Gc::as_ptr(object) as usize;
        let Some(&id) = self.shared_buffers.get(&pointer) else {
            return Ok(None);
        };
        if matches!(
            object
                .borrow()
                .props
                .get("\u{0}ab_resizable")
                .map(|p| p.value()),
            Some(Value::Bool(true))
        ) {
            return Err(self.make_error(
                "DataCloneError",
                "Growable SharedArrayBuffer worker sharing is not supported",
            ));
        }
        let backing = shared_mem_get(id).ok_or_else(|| {
            self.make_error(
                "DataCloneError",
                "SharedArrayBuffer backing store is unavailable",
            )
        })?;
        let byte_len = self
            .array_buffers
            .get(&pointer)
            .map(|buffer| buffer.len())
            .unwrap_or(0);
        let max_len = object
            .borrow()
            .props
            .get("\u{0}ab_max_byte_length")
            .and_then(|property| property.value().as_num_opt())
            .map(|length| length.max(0.0) as usize)
            .unwrap_or(byte_len);
        Ok(Some(SharedBufferHandle {
            id,
            backing,
            byte_len,
            max_len: max_len.max(byte_len),
        }))
    }

    /// Construct this realm's own SharedArrayBuffer wrapper around an admitted native capability.
    pub fn import_shared_array_buffer(&mut self, handle: &SharedBufferHandle) -> Value {
        let length = handle.byte_len;
        let object = Object::new(self.extra_protos.get("SharedArrayBuffer").cloned());
        let pointer = Gc::as_ptr(&object) as usize;
        self.gc_pin(&object);
        self.array_buffers
            .insert(pointer, ByteStore::metadata_only(length).into());
        for (name, value) in [
            ("\u{0}ab_max_byte_length", Value::Num(length as f64)),
            ("\u{0}ab_resizable", Value::Bool(false)),
            ("\u{0}sab_id", Value::Num(handle.id as f64)),
        ] {
            object
                .borrow_mut()
                .props
                .insert(name, Property::data(value, false, false, false));
        }
        self.shared_buffers.insert(pointer, handle.id);
        Value::Obj(object)
    }

    /// A fresh fixed-length `ArrayBuffer` viewing `len` bytes at `ptr`, kept alive by `owner`
    /// (no copy: JS and the embedder share the bytes).
    ///
    /// # Safety
    /// See [`ByteStore::external`].
    pub unsafe fn make_array_buffer_external(
        &mut self,
        ptr: *mut u8,
        len: usize,
        owner: Rc<dyn std::any::Any>,
    ) -> Value {
        let store = ByteStore::external(ptr, len, owner);
        crate::builtins::typedarray::array_buffer_from_store(self, store.into()).0
    }

    /// A fresh `ArrayBuffer` over an existing store, sharing its bytes without copying (the
    /// cross-language bridge: a store another facade created, or one taken from
    /// [`array_buffer_store`](Self::array_buffer_store)). Resizability, maximum length and
    /// immutability come from the store.
    pub fn make_array_buffer_from_store(&mut self, store: Rc<ByteStore>) -> Value {
        crate::builtins::typedarray::array_buffer_from_store(self, store.into()).0
    }

    /// The store behind an attached, non-shared `ArrayBuffer` (`None` for anything else). Pin it
    /// ([`ByteStore::pin`]) while holding a view into it: JS then cannot resize, transfer or
    /// detach the buffer (it throws a TypeError instead).
    pub fn array_buffer_store(&mut self, v: &Value) -> Option<Rc<ByteStore>> {
        let p = Gc::as_ptr(v.as_obj()?) as usize;
        if self.shared_buffers.contains_key(&p) {
            return None;
        }
        self.array_buffers.get_mut(&p).map(StoreSlot::share)
    }

    /// Detach an `ArrayBuffer`, dropping its backing store. A store still pinned by another
    /// holder keeps its bytes for that holder; JS sees the buffer detached either way.
    pub fn array_buffer_detach(&mut self, v: &Value) {
        if let Some(o) = v.as_obj() {
            if let Some(store) = self.array_buffers.remove(&(Gc::as_ptr(o) as usize)) {
                let _ = store.detach();
            }
        }
    }

    /// Whether a value owns an attached, mutable, fixed-length ordinary ArrayBuffer backing store.
    /// This is an intrinsic side-table check: no user getter/prototype runs, and a SAB
    /// or an object impersonating an ArrayBuffer cannot be detached through this API.
    pub fn is_transferable_array_buffer(&self, value: &Value) -> bool {
        let Some(object) = value.as_obj() else {
            return false;
        };
        let pointer = Gc::as_ptr(object) as usize;
        self.array_buffers
            .get(&pointer)
            .is_some_and(|b| !b.is_readonly() && b.can_detach())
            && !self.shared_buffers.contains_key(&pointer)
            && !matches!(
                object
                    .borrow()
                    .props
                    .get("\u{0}ab_resizable")
                    .map(|p| p.value()),
                Some(Value::Bool(true))
            )
    }

    pub(crate) fn make_function(&self, func: Rc<Function>, env: Env) -> Value {
        self.make_function_named(func, env, None).0
    }

    /// [`make_function`](Interp::make_function) with NamedEvaluation's inferred `name` folded
    /// in where that is free: a fresh prototype-less closure of an unnamed function takes the
    /// function's cached named template (the one [`set_fn_name`](Interp::set_fn_name) builds)
    /// instead of the unnamed map it would immediately replace. The flag says whether the name
    /// was applied; when it is `false` the caller still owes `set_fn_name(&v, name)`.
    pub(crate) fn make_function_named(
        &self,
        func: Rc<Function>,
        env: Env,
        name: Option<&str>,
    ) -> (Value, bool) {
        let is_arrow = func.is_arrow;
        let is_method = func.is_method;
        let is_generator = func.is_generator;
        let is_async = func.is_async;
        // A generator / async / async-generator function object's [[Prototype]] is the matching
        // intrinsic (%GeneratorFunction.prototype% etc.), not %Function.prototype%. Async arrows
        // use %AsyncFunction.prototype% too.
        let fn_proto = match (is_arrow, is_async, is_generator) {
            (false, false, true) => self.extra_protos.get("%GeneratorFunction.prototype%"),
            (_, true, false) => self.extra_protos.get("%AsyncFunction.prototype%"),
            (false, true, true) => self.extra_protos.get("%AsyncGeneratorFunction.prototype%"),
            _ => None,
        }
        .cloned()
        .unwrap_or_else(|| self.function_proto.clone());
        // A `prototype` is present on ordinary functions and on generators — sync OR async (even
        // generator methods); arrows, plain async functions, and concise methods/getters/setters have
        // none. A generator's `.prototype` chains to %GeneratorPrototype% / %AsyncGeneratorPrototype%
        // (an ordinary function's is a plain object). Only ordinary functions are constructors.
        let has_prototype = !is_arrow && (is_generator || (!is_async && !is_method));
        // Per-FUNCTION map templates (see `ast::Function::fn_maps`): the shape transitions, key
        // hashing, and the name string are paid once; every closure instance clones the finished
        // maps and patches the two identity-dependent values in place — value writes never
        // touch the shape. A closure without a `prototype` has nothing to patch, so its clone
        // shares the template's entry block until (if ever) something writes to it.
        // An ordinary function's `.prototype` is created on first observation instead (see
        // [`Interp::materialize`]): until then the closure shares the template's entry block
        // like a prototype-less one. Materializing takes the %Object.prototype% of the realm the
        // closure's scope chain ends in.
        let lazy_kind = has_prototype && !is_generator;
        let crate::value::FnMaps {
            fn_map,
            eager_map,
            proto_map,
            named,
        } = &**func.fn_maps.get_or_init(|| {
            let arity = func
                .params
                .iter()
                .take_while(|p| p.default.is_none() && !p.rest)
                .count();
            let name = func.name.clone().unwrap_or_default();
            let mut p = crate::value::Props::new();
            p.insert(
                crate::value::fn_key(0), // "length"
                Property::data(Value::Num(arity as f64), false, false, true),
            );
            p.insert(
                crate::value::fn_key(1), // "name"
                Property::data(Value::from_string(name), false, false, true),
            );
            // A sloppy ordinary function's own legacy `arguments` / `caller` (V8's order).
            // AST templates contain no realm Values: closures fill these
            // descriptor slots from their own realm after choosing the map.
            if crate::bytecode::reflect::is_legacy(&func) && crate::bytecode::reflect::own_props_ready(self) {
                for key in ["arguments","caller"] {
                    p.insert(key,Property::accessor_prop(None,None,false,false));
                }
            }
            let mut eager = None;
            if has_prototype {
                let mut e = p.clone();
                e.insert(
                    crate::value::fn_key(2), // "prototype" (placeholder value; patched per clone)
                    Property::data(Value::Undefined, true, false, false),
                );
                if lazy_kind {
                    eager = Some(e);
                } else {
                    p = e;
                }
            }
            let pp = if has_prototype {
                let mut q = crate::value::Props::new();
                // A generator's `.prototype` has no own `constructor` (the methods live on the
                // intrinsic).
                if !is_generator {
                    q.insert(
                        crate::value::fn_key(3), // "constructor" (placeholder; patched per clone)
                        Property::builtin(Value::Undefined),
                    );
                }
                Some(q)
            } else {
                None
            };
            if !has_prototype || lazy_kind {
                p.share_entries();
            }
            Box::new(crate::value::FnMaps {
                fn_map: p,
                eager_map: eager,
                proto_map: pp,
                named: std::cell::OnceCell::new(),
            })
        });
        let lazy = lazy_kind;
        let eager = has_prototype && !lazy;
        let mut named_done = false;
        let legacy = crate::bytecode::reflect::is_legacy(&func);
        let shared_legacy = if legacy && !eager {
            let want = name.filter(|_| func.name.as_deref().is_none_or(str::is_empty));
            self.legacy_fn_props(&func, fn_map, want)
        } else {
            None
        };
        let hit = shared_legacy.is_some();
        let props = if let Some((p, done)) = shared_legacy {
            named_done = done;
            p
        } else {
            match name {
            Some(n) if !eager && func.name.as_deref().is_none_or(str::is_empty) => {
                let (cached, p) = &**named.get_or_init(|| {
                    let mut p = fn_map.clone();
                    p.insert(
                        crate::value::fn_key(1),
                        Property::data(Value::str(n), false, false, true),
                    );
                    p.share_entries();
                    Box::new((Rc::from(n), p))
                });
                if &**cached == n {
                    named_done = true;
                    p.clone()
                } else {
                    fn_map.clone()
                }
            }
            _ => match eager_map {
                Some(e) if eager => e.clone(),
                _ => fn_map.clone(),
            },
            }
        };
        let mut props=props;
        if legacy && !hit {
            for (key,property) in crate::bytecode::reflect::own_props(self).into_iter().flatten() {
                props.insert(key,property);
            }
        }
        let obj = Object::new_with_parts(Some(fn_proto), props, Exotic::None);
        obj.borrow_mut().call = Callable::user(func.clone(), env);
        if lazy {
            // Every inline cache and fast path misses a non-plain object, so the missing
            // `prototype` is only ever observed through a path that materializes it first.
            obj.borrow().ic_plain.set(false);
        } else if has_prototype {
            let proto_parent = match (is_generator, is_async) {
                (true, false) => self.extra_protos.get("%GeneratorPrototype%").cloned(),
                (true, true) => self.extra_protos.get("%AsyncGeneratorPrototype%").cloned(),
                _ => None,
            }
            .unwrap_or_else(|| self.object_proto.clone());
            Self::attach_fn_prototype(&obj, proto_map.as_ref(), proto_parent, !is_generator);
        }
        if !is_arrow && !is_method && !is_async && !is_generator {
            obj.borrow_mut().is_constructor = true;
        }
        (Value::Obj(obj), named_done || name.is_none())
    }

    /// Give function `f`, whose map holds the `prototype` placeholder, a fresh `.prototype` on
    /// `parent` built from `proto_map`, whose `constructor` points back at `f` when `ctor`.
    fn attach_fn_prototype(
        f: &Gc,
        proto_map: Option<&crate::value::Props>,
        parent: Gc,
        ctor: bool,
    ) {
        let proto = Object::new_bare(Some(parent));
        {
            let mut pb = proto.borrow_mut();
            pb.props = proto_map.expect("prototype template").clone();
            if ctor {
                pb.props
                    .entry_at_mut(0)
                    .expect("constructor slot")
                    .set_value(Value::Obj(f.clone()));
            }
        }
        if ctor {
            // The fn <-> prototype cycle: freed by refcount once both are unreachable.
            mark_fn_proto_pair(f, &proto);
        }
        let mut b = f.borrow_mut();
        let at = b.props.prototype_slot().expect("prototype slot") as usize;
        b.props
            .entry_at_mut(at)
            .expect("prototype slot")
            .set_value(Value::Obj(proto));
    }

    /// Bring a lazily represented object into its ordinary form before a path that reads or
    /// writes its property map directly: a split view becomes its Array (see
    /// `crate::split_view`), and a function whose `.prototype` was deferred (see
    /// [`Interp::make_function_named`]) gets it, at V8's key position. Neither is observable.
    /// Both kinds clear `ic_plain`, so everything else pays one byte test. The object must not
    /// be borrowed.
    #[inline]
    pub(crate) fn materialize(&self, o: &Gc) {
        if matches!(o.try_borrow(), Ok(b) if !b.ic_plain.get()) {
            self.materialize_slow(o);
        }
    }

    /// [`Interp::materialize`] for a value.
    #[inline]
    pub(crate) fn materialize_val(&self, v: &Value) {
        if let Value::Obj(o) = v {
            self.materialize(o);
        }
    }

    /// [`Interp::materialize`] for a lazy function only, for the read paths that serve a split
    /// view's elements in place.
    /// Whether it did.
    #[inline]
    pub(crate) fn materialize_fn(&self, o: &Gc) -> bool {
        matches!(o.try_borrow(), Ok(b) if !b.ic_plain.get() && matches!(b.call, Callable::User(_)))
            && self.materialize_fn_slow(o)
    }

    /// [`Interp::materialize_fn`] for a value.
    #[inline]
    pub(crate) fn materialize_fn_val(&self, v: &Value) {
        if let Value::Obj(o) = v {
            self.materialize_fn(o);
        }
    }

    #[cold]
    #[inline(never)]
    fn materialize_slow(&self, o: &Gc) {
        crate::split_view::unview(o);
        self.materialize_fn_slow(o);
    }

    #[cold]
    #[inline(never)]
    fn materialize_fn_slow(&self, o: &Gc) -> bool {
        let parent = self
            .multi_realm()
            .then(|| self.callee_realm_global(o))
            .flatten()
            .and_then(|g| self.realms.get(&g))
            .map_or_else(|| self.object_proto.clone(), |r| r.object_proto.clone());
        // A caller up the stack still holding a borrow of `o` (reading through it) leaves the
        // function lazy for now; the next access retries.
        let Ok(mut b) = o.try_borrow_mut() else {
            return false;
        };
        let func = match &b.call {
            Callable::User(u) => u.func.clone(),
            _ => return false,
        };
        let Some(maps) = func.fn_maps.get() else {
            return false;
        };
        let Some(eager) = maps.eager_map.as_ref() else {
            return false;
        };
        let at = eager.prototype_slot().expect("prototype slot") as usize;
        let props = if b.props.shares_entries_with(&maps.fn_map) {
            eager.clone()
        } else if b.props.shape() == maps.fn_map.shape() {
            // The template's keys (only `name` may have been given a value since).
            let mut p = eager.clone();
            let mut k = 0;
            while let Some(prop) = b.props.entry_at(k) {
                *p.entry_at_mut(k).expect("template slot") = prop.clone();
                k += 1;
            }
            p
        } else if b.props.contains("prototype") {
            // A class constructor's map gets its own `prototype` when the class is built.
            b.ic_plain.set(true);
            return true;
        } else {
            // Keys added without materializing follow `prototype`, as they would have.
            let mut p = crate::value::Props::new();
            for (k, (key, prop)) in b.props.iter().enumerate() {
                if k == at {
                    p.insert(crate::value::fn_key(2), eager.entry_at(at).unwrap().clone());
                }
                p.insert(key, prop.clone());
            }
            if !p.contains("prototype") {
                p.insert(crate::value::fn_key(2), eager.entry_at(at).unwrap().clone());
            }
            p
        };
        let proto = Object::new_bare(Some(parent));
        {
            let mut pb = proto.borrow_mut();
            pb.props = maps.proto_map.as_ref().expect("prototype template").clone();
            pb.props
                .entry_at_mut(0)
                .expect("constructor slot")
                .set_value(Value::Obj(o.clone()));
        }
        b.props = props;
        b.props
            .entry_at_mut(at)
            .expect("prototype slot")
            .set_value(Value::Obj(proto.clone()));
        b.ic_plain.set(true);
        drop(b);
        mark_fn_proto_pair(o, &proto);
        true
    }

    // ----- property access --------------------------------------------------------------------

    /// Get `base[key]`, walking the prototype chain and invoking getters. Primitive bases are
    /// handled by routing to their wrapper prototype (and string index/length specially). The
    /// receiver defaults to `base`.
    pub fn get_member(&mut self, base: &Value, key: &str) -> Result<Value, Abrupt> {
        self.get_member_recv(base, key, base.clone())
    }

    /// Whether `o` may take the dense element fast paths: a plain object or array — not an
    /// exotic (wrapper/arguments), module namespace, or deferred namespace, whose reads/writes
    /// have extra semantics the fast paths would skip. (Typed arrays and proxies keep their
    /// indexed data out of `props`, so a dense hit on them is impossible and they need no guard.)
    #[inline]
    /// Whether appending a NEW element to array `o` can skip the OrdinarySet prototype walk:
    /// `o`'s prototype is exactly the realm's `Array.prototype` and the protector proof holds
    /// (see [`Interp::elems_protector`]). The caller has already verified `o` itself.
    pub(crate) fn array_append_unshadowed(&self, o: &Gc) -> bool {
        {
            let b = o.borrow();
            match b.proto.as_ref() {
                Some(p) if Gc::ptr_eq(p, &self.array_proto) => {}
                _ => return false,
            }
        }
        self.array_prototypes_unshadowed()
    }

    /// Realm-wide half of [`Self::array_append_unshadowed`]. Callers that already hold and have
    /// validated an array receiver can use this without releasing and re-borrowing it merely to
    /// repeat the prototype identity check.
    #[inline]
    pub(crate) fn array_prototypes_unshadowed(&self) -> bool {
        let epoch = crate::value::proto_epoch();
        if epoch == u32::MAX {
            return false; // permanently invalidated — never trust the cache
        }
        let (e, ok) = self.elems_protector.get();
        if e == epoch {
            return ok;
        }
        let no_index_keys = |g: &Gc| {
            g.borrow().props.iter().all(|(k, _)| {
                !k.as_bytes().first().is_some_and(|b| b.is_ascii_digit())
                    || crate::value::canonical_index(&k).is_none()
            })
        };
        let ap = &self.array_proto;
        let op = &self.object_proto;
        let ok = self.ordinary_get_ptr(Gc::as_ptr(ap) as usize)
            && self.ordinary_get_ptr(Gc::as_ptr(op) as usize)
            && matches!(ap.borrow().proto.as_ref(), Some(p) if Gc::ptr_eq(p, op))
            && op.borrow().proto.is_none()
            && matches!(op.borrow().exotic, Exotic::None)
            && no_index_keys(ap)
            && no_index_keys(op)
            && {
                // Future structural inserts on either proto must bump the epoch this proof is
                // keyed on (plain `Array.prototype[0] = v` isn't a defineProperty).
                ap.borrow().props.mark_proto();
                op.borrow().props.mark_proto();
                true
            };
        self.elems_protector.set((epoch, ok));
        ok
    }

    fn plain_for_elems(&self, o: &Gc) -> bool {
        if !matches!(o.borrow().exotic, Exotic::Array | Exotic::None) {
            return false;
        }
        if !self.module_ns.is_empty() || !self.deferred_ns.is_empty() {
            let ptr = Gc::as_ptr(o) as usize;
            if self.module_ns.contains_key(&ptr) || self.deferred_ns.contains_key(&ptr) {
                return false;
            }
        }
        true
    }

    /// `o[n]` read fast path: an own dense data element on a plain object/array, fetched without
    /// stringifying or hashing the index. `None` means "take the generic path" (miss, accessor,
    /// exotic receiver, non-index number) — never "absent".
    #[inline]
    /// `o[key]` for a String `key` that is not an array index, when `o` and every object on
    /// its prototype chain up to the one holding `key` are plain (ordinary or arrays, no side
    /// table) and the property found is a data property. `None` = take the generic path.
    ///
    /// Own hits are memoized by (shape id, key string identity) in a small direct-mapped
    /// table (`str_key_ic`) that holds the key alive, so its address can't be reused.
    pub(crate) fn fast_get_str(&self, o: &Gc, lkey: &crate::lstr::LStr) -> Option<Value> {
        let key = lkey.as_str();
        if key
            .as_bytes()
            .first()
            .is_none_or(|b| b.is_ascii_digit() || *b == 0)
        {
            return None; // maybe an index (or an internal symbol key)
        }
        {
            let b = o.try_borrow().ok()?;
            if !b.ic_plain.get() || !matches!(b.exotic, Exotic::None | Exotic::Array) {
                return None;
            }
            let slot = self.str_key_slot(&b.props, lkey);
            if let Some(slot) = slot {
                let p = b.props.entry_at(slot)?;
                return (!p.accessor()).then(|| p.value());
            }
        }
        let mut cur = o.clone();
        loop {
            let next = {
                let b = cur.try_borrow().ok()?;
                if !b.ic_plain.get() || !matches!(b.exotic, Exotic::None | Exotic::Array) {
                    return None;
                }
                if let Some(slot) = b.props.slot_of(key) {
                    let p = b.props.entry_at(slot)?;
                    return (!p.accessor()).then(|| p.value());
                }
                match &b.proto {
                    Some(p) => p.clone(),
                    None => return Some(Value::Undefined),
                }
            };
            cur = next;
        }
    }

    /// The own data property `key` (not an index) of `o`; `None` when absent or an accessor.
    pub(crate) fn own_data(&self, o: &Gc, key: &crate::lstr::LStr) -> Option<Value> {
        let b = o.try_borrow().ok()?;
        let p = b.props.entry_at(self.str_key_slot(&b.props, key)?)?;
        (!p.accessor()).then(|| p.value())
    }

    /// Overwrite the own writable data property `key` (not an index) of `o`; `false`: it is
    /// absent, read-only or an accessor.
    pub(crate) fn set_own_data(&self, o: &Gc, key: &crate::lstr::LStr, v: &Value) -> bool {
        let Ok(mut b) = o.try_borrow_mut() else { return false };
        let Some(slot) = self.str_key_slot(&b.props, key) else { return false };
        match b.props.entry_at_mut(slot) {
            Some(p) if !p.accessor() && p.writable() => {
                p.set_value(v.clone());
                true
            }
            _ => false,
        }
    }

    /// The slot of own non-index `lkey` in `props`, through the `str_key_ic` memo.
    fn str_key_slot(&self, props: &Props, lkey: &crate::lstr::LStr) -> Option<usize> {
        let shape = props.shape();
        let mix = ((shape as u64).wrapping_mul(STR_KEY_MIX) >> 48) as usize;
        let h = (mix ^ (lkey.as_ptr() as usize >> 4)) % STR_KEY_IC_LEN;
        // SAFETY: the ways are a separate allocation owned by the memo, accessed on this
        // thread only; `slot_of` never reaches the memo and no reference into it escapes.
        let way = unsafe { &mut *self.str_key_ic.ways.add(h) };
        if way.shape == shape && way.key == lkey.as_ptr() {
            return Some(way.slot as usize);
        }
        let s = props.slot_of(lkey.as_str());
        if let Some(s) = s {
            // A non-index key's slot is a named one, pinned by the shape.
            *way = StrKeyMemo {
                key: lkey.as_ptr(),
                shape,
                slot: s as u32,
                keep: Some(lkey.clone()),
            };
        }
        s
    }

    /// `o[key] = v` for a String `key` that is not an array index, when `o` is plain and either
    /// owns `key` as a writable data property, or is extensible with no accessor or read-only
    /// `key` on its (plain) prototype chain, so the property is created on `o`. Runs no JS.
    /// `Ok(true)` when it created the property or replaced an object (facts derived from the old
    /// value are stale); `Err(v)` = take the generic path (ownership comes back).
    pub(crate) fn fast_set_str(
        &mut self,
        o: &Gc,
        lkey: &crate::lstr::LStr,
        v: Value,
    ) -> Result<bool, Value> {
        let key = lkey.as_str();
        if key
            .as_bytes()
            .first()
            .is_none_or(|b| b.is_ascii_digit() || *b == 0)
            || ((!self.module_ns.is_empty() || !self.deferred_ns.is_empty()) && {
                let ptr = Gc::as_ptr(o) as usize;
                self.module_ns.contains_key(&ptr) || self.deferred_ns.contains_key(&ptr)
            })
        {
            return Err(v);
        }
        let Ok(mut b) = o.try_borrow_mut() else {
            return Err(v);
        };
        if !b.ic_plain.get() || !matches!(b.exotic, Exotic::None) {
            return Err(v);
        }
        if let Some(slot) = self.str_key_slot(&b.props, lkey) {
            return match b.props.entry_at(slot) {
                Some(p) if !p.accessor() && p.writable() => {
                    let was_obj = matches!(p.value(), Value::Obj(_));
                    b.props
                        .entry_at_mut(slot)
                        .expect("slot just read")
                        .set_value(v);
                    Ok(was_obj)
                }
                _ => Err(v),
            };
        }
        if !b.extensible {
            return Err(v);
        }
        let mut walk = b.proto.clone();
        while let Some(h) = walk {
            let Ok(hb) = h.try_borrow() else {
                return Err(v);
            };
            if !hb.ic_plain.get() || !matches!(hb.exotic, Exotic::None) {
                return Err(v);
            }
            if let Some(slot) = hb.props.slot_of(key) {
                match hb.props.entry_at(slot) {
                    Some(p) if !p.accessor() && p.writable() => break,
                    _ => return Err(v),
                }
            }
            let next = hb.proto.clone();
            drop(hb);
            walk = next;
        }
        b.props.insert_absent(key, Property::plain(v));
        Ok(true)
    }

    pub(crate) fn fast_get_elem(&mut self, o: &Gc, n: f64) -> Option<Value> {
        // (See `fast_get_str`.)
        crate::eval::array_index(n)?;
        if !o.borrow().ic_plain.get() {
            if let Some(v) = crate::builtins::typedarray::win_get(o, n as usize) {
                return Some(v);
            }
            // A split view reads its own elements without touching the property map (a miss
            // past its length takes the generic path: the prototype chain).
            if let Some(v) = crate::split_view::fast_get(o, n as usize) {
                return Some(v);
            }
            // Side-table objects: only a TypedArray has an element fast path.
            return self.fast_ta_get(o, n as usize);
        }
        if !self.plain_for_elems(o) {
            return None;
        }
        let b = o.borrow();
        // One-load mirror hit (see `Props::mirror`); a miss only means "answer classically".
        if let Some(f) = b.props.mirror_get(n as u32) {
            return Some(Value::Num(f));
        }
        let p = b.props.get_index(n as u32)?;
        if p.accessor() {
            return None;
        }
        Some(p.value())
    }

    /// The store and element count behind a non-BigInt TypedArray over an ordinary (non-shared)
    /// ArrayBuffer: `Some((info, len, store))`, `len == 0` when the view is out of bounds (every
    /// index invalid). `None` = not such a TypedArray, or detached (take the generic path).
    #[inline(always)]
    fn ta_fast_view(&self, o: &Gc) -> Option<(TaInfo, usize, &ByteStore)> {
        let info = *self.typed_arrays.get(&(Gc::as_ptr(o) as usize))?;
        if info.kind.is_bigint()
            || (!self.shared_buffers.is_empty() && self.shared_buffers.contains_key(&info.buffer))
        {
            return None;
        }
        let store = self.array_buffers.get(&info.buffer)?;
        let len = span_len(
            store.len(),
            info.offset,
            info.kind.elsize(),
            info.len,
            info.track,
        )
        .unwrap_or(0);
        Some((info, len, store))
    }

    /// `ta[idx]` for an integer index on a Number-kind TypedArray (IntegerIndexedElementGet:
    /// an invalid index reads `undefined` — never the prototype chain).
    #[inline(never)]
    pub(crate) fn fast_ta_get(&mut self, o: &Gc, idx: usize) -> Option<Value> {
        if crate::builtins::typedarray::win_fill(self, o) {
            if let Some(v) = crate::builtins::typedarray::win_get(o, idx) {
                return Some(v);
            }
        }
        let (info, len, store) = self.ta_fast_view(o)?;
        if idx >= len {
            return Some(Value::Undefined);
        }
        let es = info.kind.elsize();
        let start = info.offset + idx * es;
        Some(Value::Num(
            info.kind.read(&store.bytes()[start..start + es]),
        ))
    }

    /// `ta[idx] = v` for an integer index on a Number-kind TypedArray when `v` is already a
    /// Number (so the spec's ToNumber is unobservable): TypedArraySetElement — an invalid index
    /// is a silent no-op. Immutable buffers and anything else hand `v` back for the generic path.
    #[inline(never)]
    pub(crate) fn fast_ta_set(&mut self, o: &Gc, idx: usize, v: Value) -> Result<(), Value> {
        let Value::Num(n) = v else {
            return Err(v);
        };
        let win = crate::builtins::typedarray::win_set;
        if win(o, idx, n) || (crate::builtins::typedarray::win_fill(self, o) && win(o, idx, n)) {
            return Ok(());
        }
        let Some((info, len, store)) = self.ta_fast_view(o) else {
            return Err(v);
        };
        if store.is_readonly() {
            return Err(v);
        }
        if idx >= len {
            return Ok(());
        }
        let es = info.kind.elsize();
        let start = info.offset + idx * es;
        info.kind
            .write(n, &mut store.bytes_mut()[start..start + es]);
        Ok(())
    }

    /// The element index a Number key denotes on a TypedArray (CanonicalNumericIndexString of
    /// its string form): `None` for every key that is not an integer below the current length
    /// (negative, fractional, NaN, infinite or past the end; `-0` is the key "0").
    #[inline]
    pub(crate) fn ta_num_index(&self, info: &TaInfo, n: f64) -> Option<usize> {
        // Saturating cast instead of `fract` (a libm call; see `eval::array_index`): NaN casts
        // to 0 and fails the compare, `-0` is index 0.
        let i = n as usize;
        (i as f64 == n && i < self.ta_len(info).unwrap_or(0)).then_some(i)
    }

    /// `base[key]` after the element fast paths missed: a Number key on a TypedArray reads the
    /// element (or `undefined`) directly, everything else goes through ToPropertyKey and [[Get]].
    pub(crate) fn get_elem_slow(&mut self, base: &Value, key: &Value) -> Result<Value, Abrupt> {
        if let (Value::Obj(o), Value::Num(n)) = (base, key) {
            if let Some(info) = self.typed_arrays.get(&(Gc::as_ptr(o) as usize)).copied() {
                return Ok(match self.ta_num_index(&info, *n) {
                    Some(idx) => self.ta_read(&info, idx),
                    None => Value::Undefined,
                });
            }
            #[cfg(feature = "embed")]
            if o.borrow().exotic == Exotic::HostNamed && crate::eval::array_index(*n).is_some() {
                return self.get_host_index(o, *n);
            }
        }
        let k = self.to_property_key(key)?;
        if let Value::Obj(o) = base {
            if let Some(r) = self.proxy_get(o, &k, base) {
                return r;
            }
        }
        self.get_member(base, &k)
    }

    /// `base[key] = v` after the element fast paths missed (see [`Interp::get_elem_slow`]): a
    /// Number key on a TypedArray coerces the value, then stores it or drops an invalid index.
    pub(crate) fn set_elem_slow(
        &mut self,
        base: &Value,
        key: &Value,
        v: Value,
    ) -> Result<(), Abrupt> {
        if let (Value::Obj(o), Value::Num(n)) = (base, key) {
            if let Some(info) = self.typed_arrays.get(&(Gc::as_ptr(o) as usize)).copied() {
                let num = if info.kind.is_bigint() {
                    Value::BigInt(self.to_bigint(&v)?)
                } else {
                    Value::Num(self.to_number(&v)?)
                };
                if let Some(idx) = self.ta_num_index(&info, *n) {
                    self.ta_store(&info, idx, &num)?;
                }
                return Ok(());
            }
        }
        let k = self.to_property_key(key)?;
        self.set_member(base, &k, v)
    }

    /// `o[n] = v` write fast path: overwrite an existing own writable dense data element.
    /// Correct regardless of the prototype chain — an own writable data property always wins
    /// OrdinarySet. Returns the value back on miss so the caller runs the generic path.
    #[inline]
    pub(crate) fn fast_set_elem(&mut self, o: &Gc, n: f64, mut v: Value) -> Result<(), Value> {
        if crate::eval::array_index(n).is_none() {
            return Err(v);
        }
        if !o.borrow().ic_plain.get() {
            return self.fast_ta_set(o, n as usize, v);
        }
        if (!self.module_ns.is_empty() || !self.deferred_ns.is_empty()) && {
            let ptr = Gc::as_ptr(o) as usize;
            self.module_ns.contains_key(&ptr) || self.deferred_ns.contains_key(&ptr)
        } {
            return Err(v);
        }
        let n = n as u32;
        let mut b = o.borrow_mut();
        if !matches!(b.exotic, Exotic::Array | Exotic::None) {
            return Err(v);
        }
        // Mirror-coherent overwrite (does NOT invalidate the mirror like a raw get_index_mut).
        match b.props.set_index_value(n, v) {
            Ok(()) => return Ok(()),
            Err(back) => v = back,
        }
        // A fresh dense element is the other overwhelmingly common array write. The protector
        // proof executes no JS, so all receiver validation and the eventual commit can safely
        // remain under this single borrow.
        if !matches!(b.exotic, Exotic::Array)
            || !b.extensible
            || !matches!(b.proto.as_ref(), Some(p) if Gc::ptr_eq(p, &self.array_proto))
            || !self.array_prototypes_unshadowed()
        {
            return Err(v);
        }
        let Some((old_len, length_writable)) =
            b.props.length_property().and_then(|p| match p.value() {
                Value::Num(len) => Some((len, p.writable())),
                _ => None,
            })
        else {
            return Err(v);
        };
        if n as f64 >= old_len && !length_writable {
            return Err(v);
        }
        // Sequential growth is the common case and `try_append_element` only needs to
        // validate the dense frontier. Keep the more general hole/padding machinery as
        // the fallback for out-of-order writes.
        let prop = b.props.try_append_element(n, Property::plain(v)).err();
        let result = match prop {
            None => Ok(()),
            Some(prop) => b.props.try_define_dense_element(n, prop),
        };
        match result {
            Ok(()) => {
                if n as f64 >= old_len {
                    b.props
                        .get_mut("length")
                        .expect("array has own length")
                        .set_value(Value::Num(n as f64 + 1.0));
                }
                Ok(())
            }
            Err(prop) => Err(prop.into_value()),
        }
    }

    /// The most common reads, inlined into the bytecode loop ahead of [`Interp::get_prop_ic`]:
    /// a data property of a plain object found by the site's first way, either its own
    /// (depth 0) or on its prototype (depth 1: methods). Exactly the conditions under which
    /// `ic_shape_probe` answers such a data state (a getter state for the same shapes can only
    /// exist when the slot holds an accessor, which falls back here too). `None` means "ask
    /// `get_prop_ic`", never "absent". Without it every read paid the call into the large
    /// general function (six saved registers, a 184-byte frame, the getter-way scan): a third
    /// of a plain property-read loop without a JIT.
    #[inline(always)]
    pub(crate) fn ic_data_hit(
        base: &Value,
        cache: &std::cell::Cell<crate::bytecode::IcState>,
    ) -> Option<Value> {
        let Value::Obj(o) = base else {
            return None;
        };
        Self::ic_data_entry(o, cache.get().front()).map(|p| p.value())
    }

    /// The entry [`Interp::ic_data_hit`] reads, borrowed from the object that holds it: valid
    /// until any code runs or the receiver is released.
    #[inline(always)]
    pub(crate) fn ic_data_entry<'a>(
        o: &'a Gc,
        st: crate::bytecode::IcFront,
    ) -> Option<&'a crate::value::Property> {
        // Depth 0 or 1, perhaps held by an Array or `Array.prototype` (`arr.length`,
        // `arr.push`): `IC_GETTER` is bit 5, and `IC_EMPTY`, `IC_ABSENT` and `IC_CREATE` are all
        // >= 0x80. An array state is only made for names that are no index.
        let arrays = st.depth & crate::bytecode::IC_ARR_KEYCHK != 0;
        let depth = st.depth & !crate::bytecode::IC_ARR_KEYCHK;
        if depth > 1 {
            return None;
        }
        let ordinary = |b: &Object| {
            (matches!(b.exotic, Exotic::None) || arrays && matches!(b.exotic, Exotic::Array)) && b.ic_plain.get()
        };
        // SAFETY: nothing runs between these reads and the caller's use of the entry, so no
        // mutable borrow starts; one in progress answers `Err`. The receiver keeps its
        // prototype alive, and `ic_shape_probe` walks the chain the same way.
        let b = unsafe { o.try_borrow_unguarded() }.ok()?;
        if b.props.shape() != st.recv_shape || !ordinary(b) {
            return None;
        }
        let holder = if depth == 0 {
            b
        } else {
            let hb = unsafe { (*Gc::as_ptr(b.proto.as_ref()?)).try_borrow_unguarded() }.ok()?;
            if hb.props.shape() != st.holder_shape || !ordinary(hb) {
                return None;
            }
            hb
        };
        let p = holder.props.entry_at(st.slot as usize)?;
        (!p.accessor()).then_some(p)
    }

    /// [`Interp::ic_data_hit`] for a primitive string receiver: a data property of
    /// `String.prototype` itself (the state [`Interp::get_prop_ic`] caches for `"x".method`).
    /// `length` is the string's own and never read from the prototype.
    #[inline(always)]
    pub(crate) fn ic_string_proto_hit(
        &self,
        name: &str,
        cache: &std::cell::Cell<crate::bytecode::IcState>,
    ) -> Option<Value> {
        let st = cache.get();
        if st.depth != 0 || name == "length" {
            return None;
        }
        let b = self.string_proto.borrow();
        if !matches!(b.exotic, Exotic::None | Exotic::StrWrap)
            || !b.ic_plain.get()
            || b.props.shape() != st.recv_shape
        {
            return None;
        }
        let p = b.props.entry_at(st.slot as usize)?;
        (!p.accessor()).then(|| p.value())
    }

    /// The most common store, inlined ahead of [`Interp::try_ic_set`]: an own writable data
    /// property found by the site's first way. A hit needs no property name (which costs a
    /// walk to the frame's chunk); anything else answers `false` and `try_ic_set` decides.
    #[inline(always)]
    pub(crate) fn ic_set_hit(o: &Gc, v: &Value, cache: &std::cell::Cell<crate::bytecode::IcState>) -> bool {
        let st = cache.get();
        if st.depth != 0 {
            return false;
        }
        let mut b = o.borrow_mut();
        if !b.ic_plain.get() || !matches!(b.exotic, Exotic::None) || b.props.shape() != st.recv_shape {
            return false;
        }
        match b.props.entry_at_mut(st.slot as usize) {
            Some(p) if !p.accessor() && p.writable() => {
                p.set_value(v.clone());
                true
            }
            _ => false,
        }
    }

    /// [`ic_set_hit`](Self::ic_set_hit) of `*v`, when that takes no call.
    ///
    /// # Safety
    /// `v` points to an initialized value.
    #[inline(always)]
    pub(crate) unsafe fn ic_set_quick(
        o: &Gc,
        v: *const Value,
        st: crate::bytecode::IcFront,
    ) -> bool {
        if st.depth != 0 {
            return false;
        }
        let Ok(mut b) = o.try_borrow_mut() else { return false };
        if !b.ic_plain.get() || !matches!(b.exotic, Exotic::None) || b.props.shape() != st.recv_shape {
            return false;
        }
        match b.props.plain_entry_at_mut(st.slot as usize) {
            Some(p) if !p.accessor() && p.writable() => p.set_quick(v),
            _ => false,
        }
    }

    /// `o[n]` read for an own dense element of a plain array or object under one borrow, ahead
    /// of [`Interp::fast_get_elem`]; `None` means "ask `fast_get_elem`".
    #[inline(always)]
    pub(crate) fn elem_hit(&self, o: &Gc, n: f64) -> Option<Value> {
        if !self.module_ns.is_empty() || !self.deferred_ns.is_empty() {
            return None;
        }
        let idx = crate::eval::array_index(n)?;
        let b = o.borrow();
        if !b.ic_plain.get() {
            drop(b);
            return crate::builtins::typedarray::win_get(o, idx as usize);
        }
        if !matches!(b.exotic, Exotic::Array | Exotic::None) {
            return None;
        }
        if let Some(f) = b.props.mirror_get(idx) {
            return Some(Value::Num(f));
        }
        let p = b.props.get_index(idx)?;
        if p.accessor() {
            return None;
        }
        Some(p.value())
    }

    /// `obj.name` read with a per-site inline cache (bytecode `GetProp`/`GetMethod`). The cache
    /// holds where `name` was last found at this site: an own `entries` slot, or a slot on the
    /// object `depth` prototype hops up (methods!). A hit re-validates everything it relies on —
    /// each hop below the holder is hash-checked to still lack an own `name`, the holder slot is
    /// key-compared — so staleness costs a re-derivation, never a wrong answer. Anything not a
    /// plain data property on an ordinary (or array) chain falls through to full `[[Get]]`.
    /// `name` must be a site-interned chunk name alive for the chunk's lifetime: the global stub
    /// cache keys on its data pointer, which a transient runtime key could recycle.
    pub(crate) fn get_prop_ic(
        &mut self,
        base: &Value,
        name: &str,
        cache: &std::cell::Cell<crate::bytecode::IcState>,
    ) -> Result<Value, Abrupt> {
        match base {
            Value::Obj(o) => {
                if let Some(global) = self.window_behind(o, name) {
                    return self.get_window_ic(&global, base, name, cache);
                }
                #[cfg(feature = "embed")]
                if o.borrow().exotic == Exotic::HostNamed {
                    if let Some(value) = self.get_host_named_ic(o, base, name, cache) {
                        return value;
                    }
                }
                if let Some(r) = self.proxy_get(o, name, base) {
                    return r;
                }
                // A getter resolved by an earlier read at this site: call it directly.
                if let Some(g) = self.try_ic_getter(o, name, cache) {
                    return self.call(g, base.clone(), &[]);
                }
                if let Some(v) = self.try_ic_get(o, name, cache) {
                    return Ok(v);
                }
                // A lazy function misses every IC until its `.prototype` exists.
                if self.materialize_fn(o) {
                    if let Some(v) = self.try_ic_get(o, name, cache) {
                        return Ok(v);
                    }
                }
                if self.ic_long_fill(o, name, cache, false) {
                    if let Some(g) = self.try_ic_getter(o, name, cache) {
                        return self.call(g, base.clone(), &[]);
                    }
                    if let Some(v) = self.ic_shape_probe(Gc::as_ptr(o), name, cache.get(), false, false) {
                        return Ok(v);
                    }
                }
                // A split view misses every IC; its `length` is the stored own data property.
                if name == "length" {
                    if let Some(v) = crate::split_view::view_length(o) {
                        return Ok(v);
                    }
                }
            }
            // Primitive receivers: named non-index reads (`"x".replace`, `(1).toFixed`) resolve
            // on the wrapper prototype chain — cache that walk too. `length` and numeric keys
            // have primitive-specific handling in get_member; symbols get description handling.
            Value::Str(_) | Value::Num(_) | Value::Bool(_)
                if name != "length"
                    && name != "description"
                    && !name.as_bytes().first().is_some_and(|b| b.is_ascii_digit()) =>
            {
                let proto = match base {
                    Value::Str(_) => self.string_proto.clone(),
                    Value::Num(_) => self.number_proto.clone(),
                    _ => self.boolean_proto.clone(),
                };
                if let Some(v) = self.try_ic_get(&proto, name, cache) {
                    return Ok(v);
                }
            }
            _ => {}
        }
        self.get_member(base, name)
    }

    /// The active realm's global object, if `o` is the window proxy that stands for it and `key`
    /// is no array index. Every operation on such a key is then the global object's own: the
    /// realm has the same origin as itself, and only the indices of a window mean its frames.
    #[inline(always)]
    pub(crate) fn window_behind(&self, o: &Gc, key: &str) -> Option<Gc> {
        if o.borrow().ic_plain.get() {
            return None;
        }
        self.active_window(o, key)
    }

    fn active_window(&self, o: &Gc, key: &str) -> Option<Gc> {
        let (proxy, global) = (Gc::as_ptr(o) as usize, Gc::as_ptr(&self.global) as usize);
        let named = !key.as_bytes().first().is_some_and(|b| b.is_ascii_digit());
        let is_own = named && self.windows.iter().any(|window| window.proxy == proxy && window.global == global);
        is_own.then(|| self.global.clone())
    }

    /// Whether `getter` only returns the window proxy of the active realm.
    pub(crate) fn is_window_getter(&self, getter: &Value) -> bool {
        let Value::Obj(getter) = getter else { return false };
        let (getter, global) = (Gc::as_ptr(getter) as usize, Gc::as_ptr(&self.global) as usize);
        self.windows.iter().any(|window| window.getter == getter && window.global == global)
    }

    /// [`get_prop_ic`](Self::get_prop_ic) of the window `base`, which stands for `global`.
    fn get_window_ic(
        &mut self,
        global: &Gc,
        base: &Value,
        name: &str,
        cache: &std::cell::Cell<crate::bytecode::IcState>,
    ) -> Result<Value, Abrupt> {
        if let Some(getter) = self.try_ic_getter(global, name, cache) {
            return self.call(getter, base.clone(), &[]);
        }
        if let Some(value) = self.try_ic_get(global, name, cache) {
            return Ok(value);
        }
        if self.ic_long_fill(global, name, cache, false) {
            if let Some(getter) = self.try_ic_getter(global, name, cache) {
                return self.call(getter, base.clone(), &[]);
            }
        }
        self.get_member_recv(&Value::Obj(global.clone()), name, base.clone())
    }

    /// The same for an [`Exotic::HostNamed`] object. `None`: ask its handler.
    #[cfg(feature = "embed")]
    fn get_host_named_ic(
        &mut self,
        o: &Gc,
        base: &Value,
        name: &str,
        cache: &std::cell::Cell<crate::bytecode::IcState>,
    ) -> Option<Result<Value, Abrupt>> {
        let proto = self.host_named_prototype(o, name)?;
        let mut getter = self.try_ic_getter(&proto, name, cache);
        if getter.is_none() {
            if let Some(value) = self.try_ic_get(&proto, name, cache) {
                // `undefined` can also mean that the prototypes do not have it.
                return (!matches!(value, Value::Undefined)).then_some(Ok(value));
            }
            self.ic_long_fill(&proto, name, cache, false);
            getter = self.try_ic_getter(&proto, name, cache);
        }
        Some(self.call(getter?, base.clone(), &[]))
    }

    /// Whether object pointer `ptr` (holding `b`) reads like an ordinary object for IC purposes.
    /// `Exotic::Array` is allowed: array *named* reads are ordinary (`length` is a real stored
    /// property); everything else exotic (string wrappers, arguments, …) and anything in a side
    /// table (proxy, namespace, typed array) is not.
    #[inline]
    fn ic_plain_ptr(&self, _ptr: usize, b: &Object) -> bool {
        // StrWrap (String.prototype, string wrapper objects): index and `length` reads are
        // exotic-provided and never live in `entries`, and StrWrap maps are NOT `elem_mode`,
        // so named entries stay shape-pinned — a named non-index IC over one is as sound as
        // over an ordinary object.
        matches!(b.exotic, Exotic::None | Exotic::Array | Exotic::StrWrap) && b.ic_plain.get()
    }

    /// What [`get_prop_ic`](Self::get_prop_ic) returns when a way of the site finds a data property
    /// of `o`, or finds that there is none, and `o` has nothing unusual.
    #[inline(always)]
    pub(crate) fn ic_get_ways(
        &self,
        o: &Gc,
        name: &str,
        cache: &std::cell::Cell<crate::bytecode::IcState>,
    ) -> Option<Value> {
        let head = Gc::as_ptr(o);
        // SAFETY: `o` is alive.
        if !self.ic_plain_ptr(head as usize, &*unsafe { (*head).borrow() }) {
            return None;
        }
        (0..crate::bytecode::PROP_IC_WAYS)
            .find_map(|k| self.ic_shape_probe(head, name, self.ic_way(cache, k).get(), false, false))
    }

    /// The `GetProp`/`GetMethod` inline-cache fast path; `None` means "take the slow path".
    ///
    /// The prototype chain is walked by raw pointer with no `Gc` clones: every object on it is
    /// transitively kept alive by `o` (which the caller holds) for the duration of this call, and
    /// nothing mutates the chain here, so the pointers stay valid — this removes a refcount
    /// bump+drop per hop on every property access.
    #[inline(always)]
    pub(crate) fn try_ic_get(
        &self,
        o: &Gc,
        name: &str,
        cache: &std::cell::Cell<crate::bytecode::IcState>,
    ) -> Option<Value> {
        let head = Gc::as_ptr(o);
        // PROP_IC_WAYS ways per site (polymorphic receivers — subclass hierarchies rotating
        // through one access site — miss fewer ways constantly): probe all, then the global
        // stub cache (unbounded polymorphism), then re-derive into way 1 with the older ways
        // demoted.
        for k in 0..crate::bytecode::PROP_IC_WAYS {
            if let Some(v) = self.ic_shape_probe(head, name, self.ic_way(cache, k).get(), false, false) {
                return Some(v);
            }
        }
        let shape = unsafe { (*head).borrow().props.shape() };
        let e = self.stub_entry(shape, name);
        if e.name == name.as_ptr() as usize && e.st.recv_shape == shape {
            if let Some(v) = self.ic_shape_probe(head, name, e.st, false, false) {
                // Promote into the site (demoting the other ways): the next access hits
                // way-first.
                self.ic_insert(cache, e.st);
                return Some(v);
            }
        }
        self.ic_get_rederive(o, name, cache)
    }

    /// The getter function a getter state ([`crate::bytecode::IC_GETTER`]) of the site resolves
    /// `o.<name>` to, validated like a data hit. `None`: no such state, or it no longer holds.
    #[inline(always)]
    pub(crate) fn try_ic_getter(
        &self,
        o: &Gc,
        name: &str,
        cache: &std::cell::Cell<crate::bytecode::IcState>,
    ) -> Option<Value> {
        let head = Gc::as_ptr(o);
        for k in 0..crate::bytecode::PROP_IC_WAYS {
            let st = self.ic_way(cache, k).get();
            if st.depth < 0x80 && st.depth & crate::bytecode::IC_GETTER != 0 {
                if let Some(g) = self.ic_shape_probe(head, name, st, true, false) {
                    return Some(g);
                }
            }
        }
        None
    }

    /// Cache way `k` of a property site (sites allocate `PROP_IC_WAYS` consecutive cells — see
    /// `Compiler::new_cache`, which keeps this pointer step in bounds).
    #[inline]
    pub(crate) fn ic_way<'a>(
        &self,
        cache: &'a std::cell::Cell<crate::bytecode::IcState>,
        k: usize,
    ) -> &'a std::cell::Cell<crate::bytecode::IcState> {
        // SAFETY: `cache` is a site's first way (see `Compiler::new_cache`) and `k` a way index.
        unsafe { crate::bytecode::PropCaches::way(cache, k) }
    }

    /// Install `st` as way 1 of the site, demoting the existing ways one step (LRU-ish: a site
    /// cycling through up to `PROP_IC_WAYS` shapes keeps them all resident).
    #[inline]
    pub(crate) fn ic_insert(
        &self,
        cache: &std::cell::Cell<crate::bytecode::IcState>,
        st: crate::bytecode::IcState,
    ) {
        // SAFETY: as `ic_way`.
        unsafe { crate::bytecode::PropCaches::insert(cache, st) }
    }

    /// One way's shape fast path: a `depth == 0` (own), `depth == 1` (immediate-prototype, e.g.
    /// a method), or `depth == 2` (a subclass hierarchy hop — needs the recorded `mid_shape`)
    /// hit on non-exotic ordinary objects validates by shape-id compares alone — no per-hop
    /// key or hash checks. Shapes are shared across structurally-identical objects, so an id
    /// recorded from one instance validates the same slot on any sibling instance; a shape
    /// match on a non-holder hop proves it still *lacks* the name. Protos are re-followed
    /// live and every hop's shape re-checked, so a proto swap or hop mutation is caught.
    /// `None` = miss (no side effects): arrays-as-holders, deeper chains, accessors.
    #[inline(always)]
    ///
    /// `getter`: probe an accessor state instead (the result is the getter function to call, or
    /// with `setter` the setter: a set site's `IC_GETTER` states cache setters).
    fn ic_shape_probe(
        &self,
        head: *const crate::value::ObjCell,
        name: &str,
        st: crate::bytecode::IcState,
        getter: bool,
        setter: bool,
    ) -> Option<Value> {
        use crate::bytecode::{IC_ABSENT, IC_ARR_KEYCHK, IC_EMPTY, IC_GETTER};
        let _ = IC_EMPTY;
        // The entry's value (a data hit) or its getter (a getter state).
        let read = |p: &crate::value::Property| -> Option<Value> {
            match (getter, p.accessor()) {
                (false, false) => Some(p.value()),
                (true, true) if setter => p.setter().cloned(),
                (true, true) => p.getter().cloned(),
                _ => None,
            }
        };
        if st.mid_ok & crate::bytecode::IC_LONG != 0 {
            return self.ic_long_probe(head, st, getter, read);
        }
        // Cached absence: re-walk the live chain, validating each level's shape (and the same
        // plainness/exotic gates a rederive would demand). All shapes matching proves the key
        // is still absent everywhere — the read is `undefined` with no entry scan at all.
        if st.depth == IC_ABSENT && !getter {
            let shapes = [st.recv_shape, st.mid_shape, st.mid2_shape, st.holder_shape];
            let levels = st.slot as usize;
            if levels == 0 || levels > 4 {
                return None;
            }
            // `IC_ABSENT_EXOTIC`: the fill saw a name no Array / String wrapper answers outside
            // its entries, so those levels are shape-pinned too.
            let exotic_ok = st.mid_ok & crate::bytecode::IC_ABSENT_EXOTIC != 0;
            let mut cur = head;
            for (k, &shape) in shapes.iter().take(levels).enumerate() {
                let b = unsafe { (*cur).borrow() };
                if !((matches!(b.exotic, Exotic::None)
                    || (exotic_ok && matches!(b.exotic, Exotic::Array | Exotic::StrWrap)))
                    && b.ic_plain.get()
                    && b.props.shape() == shape)
                {
                    return None;
                }
                match b.proto.as_ref() {
                    Some(p) => cur = Gc::as_ptr(p),
                    None => {
                        return if k + 1 == levels {
                            Some(Value::Undefined)
                        } else {
                            None
                        }
                    }
                }
            }
            // Chain grew a level (a proto was attached where the fill saw the end).
            return None;
        }
        // Array-holder entries (see `IC_ARR_KEYCHK`): decode the flag off the depth. The
        // `< 0x80` range check filters `IC_CREATE`/`IC_EMPTY`.
        if st.depth >= 0x80 || (st.depth & IC_GETTER != 0) != getter {
            return None;
        }
        let keychk = st.depth & IC_ARR_KEYCHK != 0;
        let depth = st.depth & !(IC_ARR_KEYCHK | IC_GETTER);
        if !(depth <= 1 || (depth == 2 && st.mid_ok & 1 != 0) || (depth == 3 && st.mid_ok & 3 == 3))
        {
            return None;
        }
        unsafe {
            let rb = (*head).borrow();
            // An Array receiver may shape-validate only as a NON-holder (depth ≥ 1): its
            // shape proves which NAMED keys it has — so a non-digit name is provably absent
            // (element keys are all canonical indices) — but NOT where a named entry sits
            // (element entries occupy slots without transitioning the shape, so two
            // same-shape arrays can hold `length` at different slots).
            let non_digit = !name.as_bytes().first().is_some_and(|b| b.is_ascii_digit());
            let recv_shape_ok = matches!(rb.exotic, Exotic::None)
                || (matches!(rb.exotic, Exotic::Array) && (depth >= 1 || keychk) && non_digit)
                // StrWrap named entries are shape-pinned (not elem_mode); index/length reads
                // are exotic-provided and never fill states at this site's name.
                || (matches!(rb.exotic, Exotic::StrWrap) && non_digit);
            if recv_shape_ok && rb.ic_plain.get() && rb.props.shape() == st.recv_shape {
                if depth == 0 {
                    if let Some(p) = rb.props.entry_at(st.slot as usize) {
                        return read(p);
                    }
                } else if let Some(pr) = rb.proto.as_ref() {
                    let mut hp = Gc::as_ptr(pr);
                    drop(rb); // the next hop is a different object; release the borrow
                              // Validate each intermediate hop's shape (a match proves it still lacks
                              // the name), following live protos.
                    for mid_shape in [st.mid_shape, st.mid2_shape]
                        .into_iter()
                        .take(depth.saturating_sub(1) as usize)
                    {
                        let mb = (*hp).borrow();
                        if !(matches!(mb.exotic, Exotic::None | Exotic::StrWrap)
                            && mb.ic_plain.get()
                            && mb.props.shape() == mid_shape)
                        {
                            return None;
                        }
                        {
                            let p = mb.proto.as_ref()?;
                            hp = Gc::as_ptr(p)
                        }
                    }
                    let hb = (*hp).borrow();
                    let holder_exotic_ok = matches!(hb.exotic, Exotic::None | Exotic::StrWrap)
                        || (keychk && matches!(hb.exotic, Exotic::Array));
                    if holder_exotic_ok && hb.ic_plain.get() && hb.props.shape() == st.holder_shape
                    {
                        if let Some(p) = hb.props.entry_at(st.slot as usize) {
                            return read(p);
                        }
                    }
                }
            }
        }
        None
    }

    /// [`Self::ic_shape_probe`] of an [`crate::bytecode::IC_LONG`] state.
    fn ic_long_probe(
        &self,
        head: *const crate::value::ObjCell,
        st: crate::bytecode::IcState,
        getter: bool,
        read: impl Fn(&crate::value::Property) -> Option<Value>,
    ) -> Option<Value> {
        use crate::bytecode::{IC_ABSENT, IC_GETTER};
        let absent = st.depth == IC_ABSENT;
        if getter != (!absent && st.depth & IC_GETTER != 0) {
            return None;
        }
        // SAFETY: the caller has the receiver, which has the rest of the chain. No script runs.
        unsafe {
            let b = (*head).borrow();
            let mut holder = Gc::as_ptr(b.proto.as_ref()?);
            let same = holder as usize as u64 == u64::from(st.holder_shape) | u64::from(st.mid2_shape) << 32
                && b.props.shape() == st.recv_shape
                && st.mid_shape == crate::value::proto_epoch()
                && matches!(b.exotic, Exotic::None)
                && b.ic_plain.get();
            if !same {
                return None;
            }
            if absent {
                return Some(Value::Undefined);
            }
            drop(b);
            for _ in 1..st.depth & !IC_GETTER {
                let next = Gc::as_ptr((*holder).borrow().proto.as_ref()?);
                holder = next;
            }
            let holder = (*holder).borrow();
            read(holder.props.entry_at(st.slot as usize)?)
        }
    }

    /// Fill the site with an [`crate::bytecode::IC_LONG`] state for reading `o.<name>`, or with
    /// `set` for a setter that writing it calls. `false`: there is nothing to keep.
    pub(crate) fn ic_long_fill(&mut self, o: &Gc, name: &str, cache: &std::cell::Cell<crate::bytecode::IcState>, set: bool) -> bool {
        use crate::bytecode::{IcState, IC_ABSENT, IC_GETTER, IC_LONG, IC_LONG_DEPTH};
        let epoch = crate::value::proto_epoch();
        if epoch == u32::MAX || name.as_bytes().first().is_some_and(|b| b.is_ascii_digit()) {
            return false;
        }
        let Ok(receiver) = o.try_borrow() else { return false };
        if !matches!(receiver.exotic, Exotic::None) || !receiver.ic_plain.get() || receiver.props.slot_of(name).is_some() {
            return false;
        }
        let Some(proto) = receiver.proto.clone() else { return false };
        let address = Gc::as_ptr(&proto) as usize;
        // As for the caches of new properties: a program that makes prototypes all the time stops
        // filling them.
        if self.creation_pins.len() >= 65536 && !self.creation_pins.contains_key(&address) {
            return false;
        }
        let recv_shape = receiver.props.shape();
        drop(receiver);
        let (mut next, mut depth) = (Some(proto.clone()), 0);
        let (depth, slot) = loop {
            let Some(object) = next else {
                if set {
                    return false;
                }
                break (IC_ABSENT, 0);
            };
            depth += 1;
            let Ok(b) = object.try_borrow() else { return false };
            if depth > IC_LONG_DEPTH || !matches!(b.exotic, Exotic::None) || !b.ic_plain.get() {
                return false;
            }
            b.props.mark_proto();
            if let Some(slot) = b.props.slot_of(name) {
                let entry = b.props.entry_at(slot).expect("a slot");
                let function = if set { entry.setter() } else { entry.getter() };
                if entry.accessor() && function.is_some_and(|function| matches!(function, Value::Obj(_))) {
                    break (depth | IC_GETTER, slot as u32);
                }
                if entry.accessor() || set {
                    return false;
                }
                break (depth, slot as u32);
            }
            let up = b.proto.clone();
            drop(b);
            next = up;
        };
        // Native code reads the states of data properties that are this near, and expects shapes.
        if depth <= 3 {
            return false;
        }
        self.creation_pins.insert(address, Gc::downgrade(&proto));
        let state = IcState {
            depth,
            slot,
            recv_shape,
            holder_shape: address as u64 as u32,
            mid_ok: IC_LONG,
            mid_shape: epoch,
            mid2_shape: (address as u64 >> 32) as u32,
        };
        self.ic_insert(cache, state);
        true
    }

    /// [`try_ic_get`]'s miss path: re-derive the resolution by a raw-pointer chain walk and
    /// refill the cache. Split out so the shape fast path's early bail-outs can tail into it.
    fn ic_get_rederive(
        &self,
        o: &Gc,
        name: &str,
        cache: &std::cell::Cell<crate::bytecode::IcState>,
    ) -> Option<Value> {
        use crate::bytecode::{IcState, IC_MAX_DEPTH};
        type ObjCell = crate::value::ObjCell;
        let head = Gc::as_ptr(o);
        // Re-derive: walk the chain by raw pointer (every object is kept alive transitively by
        // `o`, nothing mutates during the read). On a plain data hit within reach record
        // (depth, slot, receiver shape, holder shape); a non-plain level or accessor defers to
        // full `[[Get]]`.
        let recv_shape = unsafe { (*head).borrow().props.shape() };
        let mut cur: *const ObjCell = head;
        // The depth-1 hop's shape, recorded when that hop is a plain (non-array) ordinary object:
        // a depth-2 fill stores it as `mid_shape` so later hits can shape-validate the whole
        // two-hop chain. An Array mid hop stays ineligible (its shape doesn't track elements, so
        // a shape match couldn't prove an index-like name is still absent).
        let mut mid = None;
        let mut mid2 = None;
        // Level shapes for an absent-property fill (see `IC_ABSENT`): valid only while every
        // level so far is a plain `Exotic::None` object (exotics answer some names outside
        // their entries — a wrapper's `length` — so absence-of-entry proves nothing there).
        let mut absent_shapes: [u32; 4] = [0; 4];
        let mut absent_ok = true;
        // Arrays and String wrappers answer only canonical indices (and a wrapper `length`)
        // outside their entries: for any other name, a level of theirs proves absence by shape
        // like an ordinary object.
        let named =
            name != "length" && !name.as_bytes().first().is_some_and(|b| b.is_ascii_digit());
        let mut absent_exotic = false;
        unsafe {
            for depth in 0..=IC_MAX_DEPTH {
                let b = (*cur).borrow();
                if !self.ic_plain_ptr(cur as usize, &b) {
                    return None;
                }
                if (depth as usize) < 4 {
                    absent_shapes[depth as usize] = b.props.shape();
                }
                let exotic = !matches!(b.exotic, Exotic::None);
                absent_ok = absent_ok
                    && (!exotic || (named && matches!(b.exotic, Exotic::Array | Exotic::StrWrap)));
                absent_exotic |= exotic;
                if let Some(slot) = b.props.slot_of(name) {
                    let p = b.props.entry_at(slot).unwrap();
                    let is_getter = p.accessor();
                    if is_getter && !p.getter().is_some_and(|g| matches!(g, Value::Obj(_))) {
                        return None; // no getter: [[Get]] answers `undefined`
                    }
                    let v = if is_getter {
                        Value::Undefined
                    } else {
                        p.value()
                    };
                    // An Array HOLDER's named slots are shape-pinned like any object's, but its
                    // exotic gate differs: flag the entry (`IC_ARR_KEYCHK`) so the probes admit
                    // an Array holder. Digit names stay uncached (element reads have their own
                    // paths, and a digit key may live in the element region).
                    let keychk = !matches!(b.exotic, Exotic::None | Exotic::StrWrap);
                    if keychk && name.as_bytes().first().is_some_and(|b| b.is_ascii_digit()) {
                        return (!is_getter).then_some(v);
                    }
                    let mid_shape = if depth >= 2 { mid } else { None };
                    let mid2_shape = if depth == 3 { mid2 } else { None };
                    // Demote the previous ways before refilling: a site rotating through up
                    // to PROP_IC_WAYS shapes stabilizes with one shape per way instead of
                    // thrashing a single cell.
                    let st = IcState {
                        depth: depth
                            | if keychk {
                                crate::bytecode::IC_ARR_KEYCHK
                            } else {
                                0
                            }
                            | if is_getter {
                                crate::bytecode::IC_GETTER
                            } else {
                                0
                            },
                        slot: slot as u32,
                        recv_shape,
                        holder_shape: b.props.shape(),
                        mid_ok: mid_shape.is_some() as u8 | ((mid2_shape.is_some() as u8) << 1),
                        mid_shape: mid_shape.unwrap_or(0),
                        mid2_shape: mid2_shape.unwrap_or(0),
                    };
                    self.ic_insert(cache, st);
                    if is_getter {
                        // The caller's full [[Get]] calls it this time; later reads hit
                        // `try_ic_getter` (the stub cache keeps data resolutions only).
                        return None;
                    }
                    // Mirror into the stub cache so OTHER shapes rotating through this
                    // site don't evict this resolution for good.
                    self.stub_store(
                        recv_shape,
                        name,
                        StubEntry {
                            name: name.as_ptr() as usize,
                            st,
                        },
                    );
                    return Some(v);
                }
                if depth == 1 && matches!(b.exotic, Exotic::None | Exotic::StrWrap) {
                    mid = Some(b.props.shape());
                }
                if depth == 2 && matches!(b.exotic, Exotic::None | Exotic::StrWrap) {
                    mid2 = Some(b.props.shape());
                }
                match b.proto.as_ref() {
                    Some(p) => cur = Gc::as_ptr(p),
                    None => {
                        // Chain ended: the property is absent. Cache that (the cheapest read
                        // there is) when every level was a plain ordinary object and the
                        // chain fits the four shape fields.
                        let levels = depth as usize + 1;
                        if absent_ok && levels <= 4 {
                            let st = IcState {
                                depth: crate::bytecode::IC_ABSENT,
                                slot: levels as u32,
                                recv_shape: absent_shapes[0],
                                holder_shape: absent_shapes[3],
                                mid_ok: if absent_exotic {
                                    crate::bytecode::IC_ABSENT_EXOTIC
                                } else {
                                    0
                                },
                                mid_shape: absent_shapes[1],
                                mid2_shape: absent_shapes[2],
                            };
                            self.ic_insert(cache, st);
                            self.stub_store(
                                recv_shape,
                                name,
                                StubEntry {
                                    name: name.as_ptr() as usize,
                                    st,
                                },
                            );
                            return Some(Value::Undefined);
                        }
                        return None;
                    }
                }
            }
        }
        None
    }

    /// `obj.name = v` write with a per-site inline cache (bytecode `SetProp`/`SetPropDrop`). The
    /// fast path overwrites an existing own writable data property (OrdinarySet's winning case,
    /// correct regardless of the prototype chain); everything else defers to full `[[Set]]`.
    pub(crate) fn set_prop_ic(
        &mut self,
        base: &Value,
        name: &Rc<str>,
        v: Value,
        cache: &std::cell::Cell<crate::bytecode::IcState>,
    ) -> Result<(), Abrupt> {
        if let Value::Obj(o) = base {
            // Through a window, the caches are those of the global object that it stands for.
            let global = self.window_behind(o, name);
            let o = global.as_ref().unwrap_or(o);
            if self.try_ic_set(o, name, &v, cache)
                || (self.materialize_fn(o) && self.try_ic_set(o, name, &v, cache))
            {
                return Ok(());
            }
            let setter = self.try_ic_setter(o, name, cache);
            let setter = setter.or_else(|| self.ic_long_fill(o, name, cache, true).then(|| self.known_ic_setter(o, name, cache)).flatten());
            if let Some(setter) = setter {
                self.call(setter, base.clone(), std::slice::from_ref(&v))?;
                return Ok(());
            }
        }
        self.set_member(base, name, v)
    }

    /// The setter a setter state of the site resolves `o.<name> = v` to (see `try_ic_getter`).
    #[inline(always)]
    pub(crate) fn known_ic_setter(
        &self,
        o: &Gc,
        name: &str,
        cache: &std::cell::Cell<crate::bytecode::IcState>,
    ) -> Option<Value> {
        for k in 0..crate::bytecode::PROP_IC_WAYS {
            let st = self.ic_way(cache, k).get();
            if st.depth < 0x80 && st.depth & crate::bytecode::IC_GETTER != 0 {
                if let Some(s) = self.ic_shape_probe(Gc::as_ptr(o), name, st, true, true) {
                    return Some(s);
                }
            }
        }
        None
    }

    /// The setter `o.<name> = v` calls, from the site's setter states (`IC_GETTER` on a set site),
    /// or by filling one when the receiver is a plain ordinary object without an own `name`
    /// whose immediate prototype holds `name` as an accessor with a setter: the shape of a class
    /// instance and an accessor (a decorated `accessor` field) on its class's prototype.
    fn try_ic_setter(
        &self,
        o: &Gc,
        name: &Rc<str>,
        cache: &std::cell::Cell<crate::bytecode::IcState>,
    ) -> Option<Value> {
        use crate::bytecode::{IcState, IC_GETTER};
        if let Some(s) = self.known_ic_setter(o, name, cache) {
            return Some(s);
        }
        if name.as_bytes().first().is_some_and(|c| c.is_ascii_digit()) {
            return None;
        }
        let b = o.try_borrow().ok()?;
        if !matches!(b.exotic, Exotic::None) || !b.ic_plain.get() || b.props.slot_of(name).is_some() {
            return None;
        }
        let recv_shape = b.props.shape();
        let proto = b.proto.clone()?;
        drop(b);
        let pb = proto.try_borrow().ok()?;
        if !matches!(pb.exotic, Exotic::None) || !pb.ic_plain.get() {
            return None;
        }
        let slot = pb.props.slot_of(name)?;
        let p = pb.props.entry_at(slot)?;
        if !p.accessor() {
            return None;
        }
        let setter = p.setter().cloned()?;
        self.ic_insert(
            cache,
            IcState {
                depth: 1 | IC_GETTER,
                slot: slot as u32,
                recv_shape,
                holder_shape: pb.props.shape(),
                mid_ok: 0,
                mid_shape: 0,
                mid2_shape: 0,
            },
        );
        Some(setter)
    }

    /// The `SetProp` inline-cache fast path; `false` means "take the slow path". Writes cache
    /// own slots only (`depth` 0): an own writable data property wins OrdinarySet regardless of
    /// the prototype chain.
    /// The fused `obj.k += v` fast path (`bytecode::Op::AppendProp`): when the property still
    /// holds the exact string the compound read produced (`lval` — nothing replaced it while the
    /// RHS evaluated), both sides are strings, and the slot is an own writable data property on a
    /// plain object, append **in place**: taking the value out of the slot and dropping the
    /// stack copy makes it uniquely referenced, so `LStr::append_in_place` (or a capacity-doubled
    /// rebuild) applies — the amortized-O(append) accumulator loop, instead of copying the whole
    /// accumulation per step. `Err(lval)` = not applicable, nothing touched, caller runs the
    /// generic Add + set.
    pub(crate) fn append_prop_fast(
        &mut self,
        o: &Gc,
        name: &str,
        lval: Value,
        x: &crate::lstr::LStr,
    ) -> Result<(), Value> {
        let Value::Str(lv) = &lval else {
            return Err(lval);
        };
        // Too long: the generic path raises the RangeError. A smuggled high surrogate meeting a
        // smuggled low must join canonically (`jstr::concat`), which a byte append would skip.
        if size::sum(lv.len(), x.len(), MAX_STR_LEN).is_err()
            || crate::jstr::needs_join_fixup(lv, x)
        {
            return Err(lval);
        }
        let mut b = o.borrow_mut();
        if !b.ic_plain.get() || !matches!(b.exotic, Exotic::None) {
            return Err(lval);
        }
        let Some(p) = b.props.get_mut(name) else {
            return Err(lval);
        };
        if p.accessor() || !p.writable() {
            return Err(lval);
        }
        let same = matches!(p.value(), Value::Str(cur) if crate::lstr::LStr::ptr_eq(&cur, lv));
        if !same {
            return Err(lval);
        }
        // Take the slot's handle and release the stack copy: unique unless shared elsewhere
        // (then the grow-copy path runs once and the rebuilt handle is unique from here on).
        let mut cur = match p.take_value() {
            Value::Str(s) => s,
            _ => unreachable!("checked above"),
        };
        drop(lval);
        if !cur.append_in_place(x) {
            cur = cur.concat_grown(x);
        }
        p.set_value(Value::Str(cur));
        Ok(())
    }

    pub(crate) fn try_ic_set(
        &mut self,
        o: &Gc,
        name: &Rc<str>,
        v: &Value,
        cache: &std::cell::Cell<crate::bytecode::IcState>,
    ) -> bool {
        let mut b = o.borrow_mut();
        if !b.ic_plain.get() || !matches!(b.exotic, Exotic::None) {
            return false;
        }
        if !b.ic_plain.get() {
            return false;
        }
        // Shape fast path (own writable data property), every way: a shape match means `slot`
        // still maps `name`; skip the key compare. `accessor`/`writable` are re-checked (an
        // in-place defineProperty could have flipped them without changing the shape).
        //
        // The same pass tries the creation ways (see IC_CREATE): a shared base constructor
        // commonly initializes subclass instances that have the same empty shape but distinct
        // prototypes. Shape + epoch + prototype identity re-prove the fill-time chain walk, and
        // the recorded child shape makes the insert a plain append. Creation sites (every
        // `this.x = v` in a constructor) must not pay the stub-cache probe below, whose table
        // is a likely cache miss.
        let shape = b.props.shape();
        let mut creation = false;
        for k in 0..crate::bytecode::PROP_IC_WAYS {
            let st = self.ic_way(cache, k).get();
            if st.recv_shape != shape {
                continue;
            }
            if st.depth == 0 {
                if let Some(p) = b.props.entry_at(st.slot as usize) {
                    if !p.accessor() && p.writable() {
                        b.props
                            .entry_at_mut(st.slot as usize)
                            .unwrap()
                            .set_value(v.clone());
                        return true;
                    }
                }
            } else if st.depth == crate::bytecode::IC_CREATE {
                creation = true;
            }
        }
        if creation && b.extensible {
            let epoch = crate::value::proto_epoch();
            let proto_ptr = b.proto.as_ref().map_or(0, |p| Gc::as_ptr(p) as usize);
            for way in 0..crate::bytecode::PROP_IC_WAYS {
                let st = self.ic_way(cache, way).get();
                if st.depth == crate::bytecode::IC_CREATE
                    && st.recv_shape == shape
                    && st.mid_shape == epoch
                    && epoch != u32::MAX
                {
                    let cached_proto = (((st.mid2_shape as u64) << 32) | st.slot as u64) as usize;
                    if cached_proto == proto_ptr {
                        let hit = b.props.append_new(
                            name.clone(),
                            Property::plain(v.clone()),
                            st.holder_shape,
                        );
                        // The recorded child shape was reclaimed: record the one it re-minted.
                        if !hit && b.props.shape_is_shared() {
                            self.ic_way(cache, way).set(crate::bytecode::IcState {
                                holder_shape: b.props.shape(),
                                ..st
                            });
                        }
                        return true;
                    }
                }
            }
        }
        // Stub-cache probe (shared with the get path — a depth-0 entry means "this shape maps
        // this name at this slot", and accessor/writable are re-checked live either way): a
        // store site rotating through more shapes than its ways still resolves without the
        // hashed existence scan below. Promote into way 1 like the get path does.
        {
            let e = self.stub_entry(shape, name);
            if e.name == name.as_ptr() as usize && e.st.recv_shape == shape && e.st.depth == 0 {
                if let Some(p) = b.props.entry_at(e.st.slot as usize) {
                    if !p.accessor() && p.writable() {
                        b.props
                            .entry_at_mut(e.st.slot as usize)
                            .unwrap()
                            .set_value(v.clone());
                        self.ic_insert(cache, e.st);
                        return true;
                    }
                }
            }
        }
        match b.props.slot_of(name) {
            Some(slot) => {
                let p = b.props.entry_at(slot).unwrap();
                if p.accessor() || !p.writable() {
                    return false; // setter, or non-writable (strict-throw) — slow path
                }
                let shape = b.props.shape();
                b.props.entry_at_mut(slot).unwrap().set_value(v.clone());
                let st = crate::bytecode::IcState {
                    depth: 0,
                    slot: slot as u32,
                    recv_shape: shape,
                    holder_shape: shape,
                    mid_ok: 0,
                    mid_shape: 0,
                    mid2_shape: 0,
                };
                self.ic_insert(cache, st);
                // Mirror into the stub cache (see the probe above).
                self.stub_store(
                    shape,
                    name,
                    StubEntry {
                        name: name.as_ptr() as usize,
                        st,
                    },
                );
                true
            }
            None => self.try_ic_create(o, b, name, v, cache),
        }
    }

    /// Property *creation* through the set IC (see [`crate::bytecode::IC_CREATE`]): the hot
    /// constructor pattern `this.x = v` inserts a fresh own property on every call. A cache hit
    /// (same before-shape + same prototype identity + unchanged proto epoch + extensible)
    /// re-proves the fill-time chain walk, so the insert skips `OrdinarySet` entirely. `b` is the
    /// receiver's live borrow (the receiver is already known ordinary, `Exotic::None`).
    fn try_ic_create(
        &mut self,
        _o: &Gc,
        mut b: crate::value::RefMut<'_>,
        name: &Rc<str>,
        v: &Value,
        cache: &std::cell::Cell<crate::bytecode::IcState>,
    ) -> bool {
        use crate::bytecode::{IcState, IC_CREATE};
        // Index-like names belong to the dense-element machinery — generic path.
        if name.as_bytes().first().is_some_and(|b| b.is_ascii_digit()) {
            return false;
        }
        if !b.extensible {
            return false;
        }
        let epoch = crate::value::proto_epoch();
        // A saturated epoch can never validate a hit — filling would only waste walks.
        if epoch == u32::MAX {
            return false;
        }
        let proto_ptr = b.proto.as_ref().map_or(0, |p| Gc::as_ptr(p) as usize);
        // Bound the pin map for cache-churn-heavy embedders (per-request eval): existing sites
        // keep hitting; new sites just stop caching once the budget is spent.
        if self.creation_pins.len() >= 65536 && !self.creation_pins.contains_key(&proto_ptr) {
            return false;
        }
        // Fill: prove the whole chain compatible with creating an own property. An inherited
        // writable data property is compatible too: OrdinarySet creates on the receiver in that
        // case. Accessors and non-writable data still reject. Each visited hop is marked as a
        // live prototype so any later structural/descriptor change bumps the epoch; proto swaps
        // and defineProperty bump it globally.
        let recv_shape = b.props.shape();
        let mut cur = b.proto.clone();
        {
            let mut walk = cur.clone();
            let mut hops = 0;
            while let Some(h) = walk {
                hops += 1;
                if hops > 8 {
                    return false;
                }
                let hb = h.borrow();
                if !(matches!(hb.exotic, Exotic::None) && hb.ic_plain.get()) {
                    return false;
                }
                if let Some(slot) = hb.props.slot_of(name) {
                    let inherited = hb.props.entry_at(slot).unwrap();
                    if inherited.accessor() || !inherited.writable() {
                        return false;
                    }
                    hb.props.mark_proto();
                    break;
                }
                hb.props.mark_proto();
                let next = hb.proto.clone();
                drop(hb);
                walk = next;
            }
        }
        b.props.insert(name.clone(), Property::plain(v.clone()));
        // A hit appends and switches to the recorded child shape by id: only a shared
        // (transition-tree) shape can be recorded — an owned shape's id is this object's alone
        // and changes on every structural mutation.
        if !b.props.shape_is_shared() {
            return true;
        }
        self.ic_insert(
            cache,
            IcState {
                depth: IC_CREATE,
                slot: proto_ptr as u32,
                recv_shape,
                // The memoized child shape the insert just landed on: hits append straight to it.
                holder_shape: b.props.shape(),
                mid_ok: 0,
                mid_shape: crate::value::proto_epoch(),
                mid2_shape: ((proto_ptr as u64) >> 32) as u32,
            },
        );
        let pin = cur.take().map(|p| Gc::downgrade(&p)).unwrap_or_default();
        self.creation_pins.insert(proto_ptr, pin);
        true
    }

    /// Whether object pointer `ptr` reads/writes like an ordinary object — i.e. it is not
    /// registered in any of the exotic side tables (proxy, module namespace, typed array,
    /// deferred namespace). Cheap: each empty table is skipped without hashing, which is the
    /// common case in a hot loop.
    #[inline]
    pub(crate) fn ordinary_get_ptr(&self, ptr: usize) -> bool {
        (self.proxies.is_empty() || !self.proxies.contains_key(&ptr))
            && {
                #[cfg(feature = "embed")]
                {
                    self.host_state
                        .get::<crate::embed_realms::WindowProxyRegistry>()
                        .is_none_or(|registry| !registry.entries.contains_key(&ptr))
                }
                #[cfg(not(feature = "embed"))]
                {
                    true
                }
            }
            && (self.typed_arrays.is_empty() || !self.typed_arrays.contains_key(&ptr))
            && (self.module_ns.is_empty() || !self.module_ns.contains_key(&ptr))
            && (self.deferred_ns.is_empty() || !self.deferred_ns.contains_key(&ptr))
    }

    /// [[Get]](P, Receiver): like [`get_member`] but with an explicit `receiver` — the `this` a
    /// getter is invoked with, the proxy `get` trap's Receiver argument, and what a forwarded
    /// `[[Get]]` carries through a proxy target chain.
    /// The deferred-namespace evaluation trigger: most operations with a string key (and all
    /// key-less ones like [[OwnPropertyKeys]]) evaluate the module; symbol keys and the "then"
    /// property never do. Accessing a namespace whose module is mid-evaluation is a TypeError.
    /// The proxy record for `ptr`, skipping the table probe entirely when no proxies exist
    /// (every prototype-chain hop asks).
    #[inline(always)]
    pub(crate) fn proxy_at(&self, ptr: usize) -> Option<(Value, Value)> {
        if self.proxies.is_empty() {
            return None;
        }
        self.proxies.get(&ptr).cloned()
    }

    /// Register a materializer for a lazily published global (`global` + `name`). Reflection on
    /// the global object runs it first, so the lazy accessor is never observable.
    #[cfg(feature = "embed")]
    pub(crate) fn register_lazy_global(
        &mut self,
        global: &Gc,
        name: &str,
        materialize: Rc<dyn Fn(&mut Interp) -> Result<(), Value>>,
    ) {
        if !self.host_state.has::<LazyGlobalHooks>() {
            self.host_state.put(LazyGlobalHooks::default());
        }
        self.host_state
            .get_mut::<LazyGlobalHooks>()
            .expect("lazy global hooks")
            .0
            .entry(Gc::as_ptr(global) as usize)
            .or_default()
            .insert(name.to_string(), materialize);
    }

    /// Take the lazy global `key` off `object` without making its value, for a host that is about
    /// to define the property itself.
    #[cfg(feature = "embed")]
    pub fn forget_lazy_global(&mut self, object: &Value, key: &str) {
        let Some(object) = object.as_obj() else {
            return;
        };
        let forgotten = self
            .host_state
            .get_mut::<LazyGlobalHooks>()
            .and_then(|hooks| hooks.0.get_mut(&(Gc::as_ptr(object) as usize))?.remove(key));
        if forgotten.is_some() {
            // The accessor, unless a script has replaced it: then its value goes all the same.
            object.borrow_mut().props.remove(key);
        }
    }

    /// Materialize `key` of `o` if it is a lazy global that has not been touched yet (`None`:
    /// every lazy global of `o`).
    pub(crate) fn materialize_lazy_globals(
        &mut self,
        o: &Gc,
        key: Option<&str>,
    ) -> Result<(), Value> {
        let Some(hooks) = self.host_state.get_mut::<LazyGlobalHooks>() else {
            return Ok(());
        };
        let ptr = Gc::as_ptr(o) as usize;
        let due: Vec<_> = match key {
            Some(k) => {
                let hook = hooks.0.get_mut(&ptr).and_then(|of_object| of_object.remove(k));
                hook.into_iter().collect()
            }
            None => hooks.0.remove(&ptr).unwrap_or_default().into_values().collect(),
        };
        for materialize in due {
            materialize(self)?;
        }
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn defer_trigger(&mut self, o: &Gc, key: Option<&str>) -> Result<(), Abrupt> {
        if self.deferred_ns.is_empty() {
            return Ok(());
        }
        self.defer_trigger_slow(o, key)
    }

    fn defer_trigger_slow(&mut self, o: &Gc, key: Option<&str>) -> Result<(), Abrupt> {
        if matches!(key, Some(k) if Interp::is_sym_key(k) || k == "then" || Interp::is_private_key(k))
        {
            return Ok(());
        }
        let module_key = match self.deferred_ns.get(&(Gc::as_ptr(o) as usize)) {
            Some(k) => k.clone(),
            None => return Ok(()),
        };
        let saved = self.snapshot_realm();
        if module_key.settings != Gc::as_ptr(&self.global) as usize {
            let realm = self.realms.get(&module_key.settings)
                .map(RealmState::snapshot_clone)
                .ok_or_else(|| self.throw("TypeError", "deferred module settings no longer exist"))?;
            self.restore_realm(&realm);
        }
        let result = self.evaluate_deferred(&module_key.key);
        self.restore_realm(&saved);
        result
    }

    pub(crate) fn get_member_recv(
        &mut self,
        base: &Value,
        key: &str,
        receiver: Value,
    ) -> Result<Value, Abrupt> {
        #[cfg(feature = "embed")]
        if let Value::Obj(object) = base {
          if let Some(global) = self.window_behind(object, key) {
            return self.get_member_recv(&Value::Obj(global), key, receiver);
          }
          if object.borrow().exotic == Exotic::HostNamed {
            if let Some(proto) = self.host_named_prototype(object, key) {
                if Self::has_property_plain(&proto, key) == Some(true) {
                    return self.get_member_recv(&Value::Obj(proto), key, receiver);
                }
            }
          }
          if self.is_window_proxy(object) {
            let proxy_key = Gc::as_ptr(object) as usize;
            let key_value = self
                .sym_from_key(key)
                .unwrap_or_else(|| Value::from_string(key.to_owned()));
            let operation = crate::embed_realms::WindowProxyOperation::Get {
                key: key_value,
                receiver: receiver.clone(),
            };
            if let Some(decision) = self.window_proxy_decision(object, operation)? {
                return match decision {
                    crate::embed_realms::WindowProxyDecision::Handled(
                        crate::embed_realms::WindowProxyResult::Get(value),
                    ) => Ok(value),
                    crate::embed_realms::WindowProxyDecision::Handled(_) => Err(self.throw(
                        "TypeError",
                        "WindowProxy policy returned a result for the wrong operation",
                    )),
                    crate::embed_realms::WindowProxyDecision::Forward(forward) => {
                        if let Some(index) = crate::value::canonical_index(key) {
                            if let Some(child) = self.window_proxy_child_at(&forward, index)? {
                                return Ok(child);
                            }
                            let target = forward.target.as_obj().ok_or_else(|| {
                                self.throw("TypeError", "WindowProxy target is not an object")
                            })?;
                            let prototype = target.borrow().proto.clone();
                            return match prototype {
                                Some(prototype) => self.get_from_chain(&prototype, key, &receiver),
                                None => Ok(Value::Undefined),
                            };
                        }
                        let target_key = forward
                            .target
                            .as_obj()
                            .map(|target| Gc::as_ptr(target) as usize)
                            .ok_or_else(|| {
                                self.throw("TypeError", "WindowProxy target is not an object")
                            })?;
                        if matches!(&receiver, Value::Obj(receiver) if Gc::as_ptr(receiver) as usize == proxy_key)
                        {
                            self.with_window_proxy_receiver(
                                proxy_key,
                                forward.target_realm.key(),
                                target_key,
                                |interp| interp.get_member_recv(&forward.target, key, receiver),
                            )
                        } else {
                            self.get_member_recv(&forward.target, key, receiver)
                        }
                    }
                };
            }
        }
          }
        // An `import defer` namespace evaluates its module on string-keyed access.
        if let Value::Obj(o) = base {
            self.defer_trigger(o, Some(key))?;
        }
        match base {
            Value::Undefined | Value::Empty | Value::Null => {
                self.site_of(stack_trace::place::Named::Property(key));
                Err(self.throw(
                    "TypeError",
                    format!(
                        "Cannot read properties of {} (reading '{}')",
                        type_name(base),
                        self.key_text(key)
                    ),
                ))
            }
            Value::Str(s) => {
                // `length` and indices are in UTF-16 code units (cached — a scanner loop reads
                // them per character of a megabytes-long source).
                if key == "length" {
                    let s = s.clone();
                    return Ok(Value::Num(self.str_len(&s) as f64));
                }
                if let Ok(i) = key.parse::<usize>() {
                    let s = s.clone();
                    return Ok(match self.unit_at(&s, i) {
                        Some(u) => Value::Str(self.unit_lstr(u)),
                        None => Value::Undefined,
                    });
                }
                let proto = self.string_proto.clone();
                self.get_from_chain(&proto, key, &receiver)
            }
            Value::Num(_) => {
                let proto = self.number_proto.clone();
                self.get_from_chain(&proto, key, &receiver)
            }
            Value::Bool(_) => {
                let proto = self.boolean_proto.clone();
                self.get_from_chain(&proto, key, &receiver)
            }
            Value::Sym(s) => {
                if key == "description" {
                    return Ok(s
                        .description
                        .clone()
                        .map(|k| Value::Str(crate::value::key_value(&k)))
                        .unwrap_or(Value::Undefined));
                }
                let proto = self.symbol_proto.clone();
                self.get_from_chain(&proto, key, &receiver)
            }
            Value::BigInt(_) => match self.extra_protos.get("BigInt").cloned() {
                Some(proto) => self.get_from_chain(&proto, key, &receiver),
                None => Ok(Value::Undefined),
            },
            Value::Obj(o) => {
                let o = o.clone();
                let ptr = Gc::as_ptr(&o) as usize;
                // A mapped `arguments` index aliases its parameter binding.
                if !self.mapped_arguments.is_empty() {
                    if let Some(name) = self.mapped_arg_name(ptr, key) {
                        if let Some((env, _)) = self.mapped_arguments.get(&ptr) {
                            let v = env
                                .borrow()
                                .vars
                                .get(name.as_str())
                                .map(|b| b.value.clone());
                            if let Some(v) = v {
                                return Ok(v);
                            }
                        }
                    }
                }
                // String wrapper (`new String(...)`/`Object("...")`): own indexed chars + `length`.
                if let Some(s) = o.borrow().str_wrap() {
                    if key == "length" {
                        return Ok(Value::Num(self.str_len(&s) as f64));
                    }
                    if let Ok(i) = key.parse::<usize>() {
                        if let Some(u) = self.unit_at(&s, i) {
                            return Ok(Value::Str(self.unit_lstr(u)));
                        }
                    }
                }
                // Module namespace: exports read live from the exporting module's scope (or a stored
                // static value for a star-as namespace re-export).
                if !self.module_ns.is_empty() {
                    if let Some(map) = self.module_ns.get(&ptr) {
                        if let Some(binding) = map.get(key) {
                            match binding.clone() {
                                crate::modules::NsBinding::Live(mod_env, local) => {
                                    return self.get_var(&local, &mod_env);
                                }
                                crate::modules::NsBinding::Static(v) => return Ok(v),
                            }
                        }
                    }
                }
                // Proxy: invoke the `get` trap, or forward to the target.
                if !self.proxies.is_empty() {
                    if let Some((target, handler)) = self.proxy_at(ptr) {
                        return self.proxy_get_through(&o, target, handler, key, &receiver);
                    }
                }
                // TypedArray integer-index reads come from the backing buffer, not the property map.
                // length/byteLength/byteOffset are computed (and 0 once the buffer is detached).
                if let Some(info) = self.typed_arrays.get(&ptr).copied() {
                    match self.ta_index_kind(&info, key) {
                        TaIndex::Element(idx) => return Ok(self.ta_read(&info, idx)),
                        // A canonical-numeric non-index never reaches the prototype: it reads undefined.
                        TaIndex::Exotic => return Ok(Value::Undefined),
                        TaIndex::Ordinary => {}
                    }
                    // The meta keys live on %TypedArray.prototype% as accessors: compute them
                    // directly only while the read would reach those intrinsic getters with this
                    // object as the receiver (no own property, no shadowing prototype, no
                    // replaced getter); otherwise it is an ordinary [[Get]].
                    let meta = Interp::ta_meta_index(key).filter(|&k| {
                        matches!(&receiver, Value::Obj(r) if Gc::ptr_eq(r, &o))
                            && self.ta_meta_intrinsic(&o.borrow(), k)
                    });
                    if let Some(k) = meta {
                        let cur = self.ta_len(&info);
                        return Ok(match k {
                            0 => Value::Num(cur.unwrap_or(0) as f64),
                            1 => Value::Num((cur.unwrap_or(0) * info.kind.elsize()) as f64),
                            2 => Value::Num(if cur.is_none() {
                                0.0
                            } else {
                                info.offset as f64
                            }),
                            _ => self
                                .ta_buffer
                                .get(&ptr)
                                .cloned()
                                .unwrap_or(Value::Undefined),
                        });
                    }
                }
                self.get_from_chain(&o, key, &receiver)
            }
        }
    }

    /// Whether the host answers for `object`'s internal methods: a WindowProxy or a host proxy.
    pub(crate) fn is_host_exotic(&self, object: &Gc) -> bool {
        #[cfg(feature = "embed")]
        return self.is_window_proxy(object);
        #[cfg(not(feature = "embed"))]
        {
            let _ = object;
            false
        }
    }

    fn get_from_chain(&mut self, start: &Gc, key: &str, receiver: &Value) -> Result<Value, Abrupt> {
        let mut cur = Some(start.clone());
        while let Some(obj) = cur {
            // A deferred namespace anywhere on the chain evaluates its module first.
            self.defer_trigger(&obj, Some(key))?;
            // A lazy function gets its `.prototype` (any read: its caches then hit again).
            self.materialize_fn(&obj);
            // A proxy anywhere on the chain handles the read itself (with the original receiver).
            let ptr = Gc::as_ptr(&obj) as usize;
            #[cfg(feature = "embed")]
            if self.is_window_proxy(&obj) {
                let key_value = self
                    .sym_from_key(key)
                    .unwrap_or_else(|| Value::from_string(key.to_owned()));
                let operation = crate::embed_realms::WindowProxyOperation::Get {
                    key: key_value,
                    receiver: receiver.clone(),
                };
                if let Some(decision) = self.window_proxy_decision(&obj, operation)? {
                    match decision {
                        crate::embed_realms::WindowProxyDecision::Handled(
                            crate::embed_realms::WindowProxyResult::Get(value),
                        ) => return Ok(value),
                        crate::embed_realms::WindowProxyDecision::Handled(_) => {
                            return Err(self.throw(
                                "TypeError",
                                "WindowProxy policy returned a result for the wrong operation",
                            ));
                        }
                        crate::embed_realms::WindowProxyDecision::Forward(forward) => {
                            if let Some(index) = crate::value::canonical_index(key) {
                                if let Some(child) = self.window_proxy_child_at(&forward, index)? {
                                    return Ok(child);
                                }
                                let target = forward.target.as_obj().ok_or_else(|| {
                                    self.throw("TypeError", "WindowProxy target is not an object")
                                })?;
                                let prototype = target.borrow().proto.clone();
                                return match prototype {
                                    Some(prototype) => {
                                        self.get_from_chain(&prototype, key, receiver)
                                    }
                                    None => Ok(Value::Undefined),
                                };
                            }
                            let target_key = forward
                                .target
                                .as_obj()
                                .map(|target| Gc::as_ptr(target) as usize)
                                .ok_or_else(|| {
                                    self.throw("TypeError", "WindowProxy target is not an object")
                                })?;
                            if matches!(receiver, Value::Obj(receiver) if Gc::as_ptr(receiver) as usize == ptr)
                            {
                                return self.with_window_proxy_receiver(
                                    ptr,
                                    forward.target_realm.key(),
                                    target_key,
                                    |interp| {
                                        interp.get_member_recv(
                                            &forward.target,
                                            key,
                                            receiver.clone(),
                                        )
                                    },
                                );
                            }
                            return self.get_member_recv(&forward.target, key, receiver.clone());
                        }
                    }
                }
            }
            if let Some((target, handler)) = self.proxy_at(ptr) {
                if matches!(handler, Value::Null) {
                    return Err(self.throw("TypeError", "cannot perform 'get' on a revoked proxy"));
                }
                return self.proxy_get_through(&obj, target, handler, key, receiver);
            }
            // Clone only the fields the branches read (value / accessor-get), not the whole
            // Property — data reads are the hot path and were paying for three Rc bumps.
            let prop = {
                let b = obj.borrow();
                // A split view's elements are sliced out of its source on read.
                if b.exotic == Exotic::SplitView {
                    if let Callable::SplitView(v) = &b.call {
                        if let Some(k) = crate::split_view::index_of_key(v, key) {
                            return Ok(Value::Str(v.piece(k)));
                        }
                    }
                }
                b.props.get(key).map(|p| {
                    if p.accessor() {
                        (true, p.getter().cloned(), Value::Undefined)
                    } else {
                        (false, None, p.value())
                    }
                })
            };
            if let Some((accessor, getter, value)) = prop {
                let p = PropRead {
                    accessor,
                    get: getter,
                    value,
                };
                if p.accessor {
                    // Legacy `fn.caller` / `fn.arguments` of a sloppy function that lacks the
                    // own properties (see `bytecode::reflect`): not the poison pill.
                    if matches!(key, "caller" | "arguments")
                        && self.is_throw_type_error(&p.get)
                        && !Gc::ptr_eq(
                            &obj,
                            match receiver {
                                Value::Obj(r) => r,
                                _ => &obj,
                            },
                        )
                    {
                        let legacy = matches!(receiver, Value::Obj(r) if matches!(
                            &r.borrow().call,
                            Callable::User(u) if crate::bytecode::reflect::is_legacy(&u.func)
                        ));
                        if legacy {
                            return Ok(if key == "arguments" {
                                crate::bytecode::reflect::read_arguments(self, receiver)
                            } else {
                                crate::bytecode::reflect::read_caller(self, receiver)
                            });
                        }
                    }
                    return match p.get {
                        Some(getter) => self.call(getter, receiver.clone(), &[]),
                        None => Ok(Value::Undefined),
                    };
                }
                return Ok(p.value);
            }
            cur = obj.borrow().proto.clone();
        }
        Ok(Value::Undefined)
    }

    /// Throw with the constructing caller's realm's error intrinsics (see `ctor_caller_realm`).
    fn throw_in_caller_realm(&mut self, kind: &str, msg: &str) -> Abrupt {
        match self.ctor_caller_realm.take() {
            Some(caller) => {
                let cur = self.snapshot_realm();
                self.restore_realm(&caller);
                let e = self.throw(kind, msg);
                self.restore_realm(&cur);
                self.ctor_caller_realm = Some(caller);
                e
            }
            None => self.throw(kind, msg),
        }
    }

    /// Make `value` an [[IsHTMLDDA]] object: `typeof` reports "undefined", it is falsy and loosely
    /// equal to `null` and `undefined` (HTML's `document.all`).
    pub fn mark_html_dda(&mut self, value: &Value) {
        if let Value::Obj(object) = value {
            object.borrow().ic_plain.set(false);
            self.html_dda.retain(|d| d.strong_count() > 0);
            if !self.html_dda.iter().any(|d| d.as_ptr() == Gc::as_ptr(object)) {
                self.html_dda.push(Gc::downgrade(object));
            }
        }
    }

    /// Whether `v` is the [[IsHTMLDDA]] object.
    pub(crate) fn is_htmldda(&self, v: &Value) -> bool {
        match v {
            Value::Obj(o) => self.html_dda.iter().any(|d| d.as_ptr() == Gc::as_ptr(o)),
            _ => false,
        }
    }

    /// Whether `getter` is the %ThrowTypeError% intrinsic.
    fn is_throw_type_error(&self, getter: &Option<Value>) -> bool {
        match (getter, self.extra_protos.get("%ThrowTypeError%")) {
            (Some(Value::Obj(g)), Some(tte)) => Gc::ptr_eq(g, tte),
            _ => false,
        }
    }

    /// Set `base[key] = value`, honouring setters, accessor-only properties, read-only data
    /// properties, and array `length`/index bookkeeping. The receiver defaults to `base`.
    /// The parameter name a still-mapped `arguments[key]` aliases, if any.
    pub(crate) fn mapped_arg_name(&self, ptr: usize, key: &str) -> Option<String> {
        let (_, names) = self.mapped_arguments.get(&ptr)?;
        let idx: usize = key.parse().ok()?;
        names.get(idx)?.clone()
    }

    /// The current parameter value a mapped `arguments[key]` aliases, if the map is live.
    pub(crate) fn mapped_arg_value(&self, ptr: usize, key: &str) -> Option<Value> {
        let name = self.mapped_arg_name(ptr, key)?;
        let (env, _) = self.mapped_arguments.get(&ptr)?;
        env.borrow()
            .vars
            .get(name.as_str())
            .map(|b| b.value.clone())
    }

    /// Write through a mapped `arguments[key]` alias into its parameter binding.
    pub(crate) fn mapped_arg_write(&mut self, ptr: usize, key: &str, v: Value) -> bool {
        let Some(name) = self.mapped_arg_name(ptr, key) else {
            return false;
        };
        let Some((env, _)) = self.mapped_arguments.get(&ptr) else {
            return false;
        };
        if let Some(b) = env.borrow_mut().vars.get_mut(&name) {
            b.value = v;
            return true;
        }
        false
    }

    /// Unmap an `arguments` index (delete / defineProperty severs the parameter alias).
    pub(crate) fn unmap_argument(&mut self, ptr: usize, key: &str) {
        if let Some((_, names)) = self.mapped_arguments.get_mut(&ptr) {
            if let Ok(idx) = key.parse::<usize>() {
                if let Some(slot) = names.get_mut(idx) {
                    *slot = None;
                }
            }
        }
    }

    /// Resolve a module-namespace property before rejecting a write: an exported binding still in
    /// its temporal dead zone throws ReferenceError (per the namespace [[GetOwnProperty]] step).
    fn ns_probe_tdz(&mut self, ptr: usize, key: &str) -> Result<(), Abrupt> {
        let live = self
            .module_ns
            .get(&ptr)
            .and_then(|map| map.get(key))
            .and_then(|b| match b {
                crate::modules::NsBinding::Live(env, local) => Some((env.clone(), local.clone())),
                _ => None,
            });
        if let Some((env, local)) = live {
            self.get_var(&local, &env)?;
        }
        Ok(())
    }

    pub fn set_member(&mut self, base: &Value, key: &str, value: Value) -> Result<(), Abrupt> {
        let strict = self.flags.strict;
        let success = self.set_member_recv(base, key, value, base.clone())?;
        if !success && strict {
            if let Some(m) = self.vm_store_error(base, key) {
                return Err(self.throw("TypeError", m));
            }
            return Err(self.throw("TypeError", format!("cannot assign to property '{key}'")));
        }
        Ok(())
    }

    /// [[Set]](P, V, Receiver): like [`set_member`] but with an explicit `receiver` and returning the
    /// [[Set]] success boolean. The receiver is the object a setter is invoked on, the proxy `set`
    /// trap's Receiver argument, and what a forwarded `[[Set]]` carries through a proxy target chain.
    pub(crate) fn set_member_recv(
        &mut self,
        base: &Value,
        key: &str,
        value: Value,
        receiver: Value,
    ) -> Result<bool, Abrupt> {
        #[cfg(feature = "embed")]
        crate::embed_convert::retain_identity_receiver(self, &receiver);
        #[cfg(feature = "embed")]
        if let Value::Obj(object) = base {
          if let Some(global) = self.window_behind(object, key) {
            // Writing a data property that the window has is all that happens to it. For other
            // properties, the receiver matters.
            let itself = matches!(&receiver, Value::Obj(r) if Gc::ptr_eq(r, object));
            let owned = global.borrow().props.get(key).is_some_and(|p| !p.accessor() && p.writable());
            if itself && owned {
                let global = Value::Obj(global);
                return self.set_member_recv(&global, key, value, global.clone());
            }
          }
          if self.is_window_proxy(object) {
            let proxy_key = Gc::as_ptr(object) as usize;
            let key_value = self
                .sym_from_key(key)
                .unwrap_or_else(|| Value::from_string(key.to_owned()));
            let operation = crate::embed_realms::WindowProxyOperation::Set {
                key: key_value,
                value: value.clone(),
                receiver: receiver.clone(),
            };
            if let Some(decision) = self.window_proxy_decision(object, operation)? {
                return match decision {
                    crate::embed_realms::WindowProxyDecision::Handled(
                        crate::embed_realms::WindowProxyResult::Set(success),
                    ) => Ok(success),
                    crate::embed_realms::WindowProxyDecision::Handled(_) => Err(self.throw(
                        "TypeError",
                        "WindowProxy policy returned a result for the wrong operation",
                    )),
                    crate::embed_realms::WindowProxyDecision::Forward(forward) => {
                        if crate::value::canonical_index(key).is_some() {
                            return Ok(false);
                        }
                        let target_key = forward
                            .target
                            .as_obj()
                            .map(|target| Gc::as_ptr(target) as usize)
                            .ok_or_else(|| {
                                self.throw("TypeError", "WindowProxy target is not an object")
                            })?;
                        if matches!(&receiver, Value::Obj(receiver) if Gc::as_ptr(receiver) as usize == proxy_key)
                        {
                            self.with_window_proxy_receiver(
                                proxy_key,
                                forward.target_realm.key(),
                                target_key,
                                |interp| {
                                    interp.set_member_recv(&forward.target, key, value, receiver)
                                },
                            )
                        } else {
                            self.set_member_recv(&forward.target, key, value, receiver)
                        }
                    }
                };
            }
          }
        }
        // A mapped `arguments` index aliases its parameter binding: writes update the parameter
        // (and the own property, so unmapped reads and enumeration stay consistent).
        if !self.mapped_arguments.is_empty() {
            if let Value::Obj(o) = base {
                let ptr = Gc::as_ptr(o) as usize;
                if let Some(name) = self.mapped_arg_name(ptr, key) {
                    if let Some((env, _)) = self.mapped_arguments.get(&ptr) {
                        let env = env.clone();
                        if let Some(b) = env.borrow_mut().vars.get_mut(&name) {
                            b.value = value.clone();
                        }
                        // Update the own property's value in place — its attributes (e.g. a
                        // configurable:false from defineProperty) must survive.
                        let mut b = o.borrow_mut();
                        if !b.props.set_existing_value(key, value.clone()) {
                            b.props
                                .insert(key, crate::value::Property::data(value, true, true, true));
                        }
                        return Ok(true);
                    }
                }
            }
        }
        let obj = match base {
            Value::Obj(o) => o.clone(),
            Value::Undefined | Value::Null => {
                self.site_of(stack_trace::place::Named::Property(key));
                return Err(self.throw(
                    "TypeError",
                    format!(
                        "Cannot set properties of {} (setting '{key}')",
                        type_name(base)
                    ),
                ))
            }
            // Setting a property on a primitive: an accessor (or proxy) on the wrapper
            // prototype chain still handles the write, with the primitive as receiver; otherwise
            // the write fails — a silent no-op in sloppy mode, a TypeError in strict mode.
            _ => {
                let proto = match base {
                    Value::Str(_) => Some(self.string_proto.clone()),
                    Value::Num(_) => Some(self.number_proto.clone()),
                    Value::Bool(_) => Some(self.boolean_proto.clone()),
                    Value::Sym(_) => Some(self.symbol_proto.clone()),
                    Value::BigInt(_) => self.extra_protos.get("BigInt").cloned(),
                    _ => None,
                };
                let mut cur = proto;
                while let Some(o) = cur {
                    self.materialize(&o);
                    // A proxy on the chain (or any accessor) takes over with the original receiver.
                    if self.proxies.contains_key(&(Gc::as_ptr(&o) as usize)) || self.is_host_exotic(&o)
                    {
                        return self.set_member_recv(&Value::Obj(o), key, value, receiver);
                    }
                    let prop = o.borrow().props.get(key).map(|p| p.clone());
                    if let Some(p) = prop {
                        if p.accessor() {
                            return match p.setter().cloned() {
                                Some(setter) => {
                                    self.call(setter, receiver.clone(), &[value])?;
                                    Ok(true)
                                }
                                None => {
                                    if self.flags.strict {
                                        Err(self.throw(
                                            "TypeError",
                                            format!("cannot set getter-only property '{key}'"),
                                        ))
                                    } else {
                                        Ok(false)
                                    }
                                }
                            };
                        }
                        break;
                    }
                    let parent = o.borrow().proto.clone();
                    cur = parent;
                }
                if self.flags.strict {
                    return Err(self.throw(
                        "TypeError",
                        format!(
                            "Cannot create property '{key}' on {} value",
                            type_name(base)
                        ),
                    ));
                }
                return Ok(false);
            }
        };

        // A split view becomes an ordinary Array before any write (see `crate::split_view`).
        self.materialize(&obj);
        let ptr = Gc::as_ptr(&obj) as usize;
        // A module namespace exotic object's [[Set]] always fails: in strict code (all module code
        // is strict) the assignment throws a TypeError; a sloppy caller sees an inert no-op. The
        // property is resolved first, so a binding still in its TDZ throws ReferenceError instead.
        if self.is_namespace(ptr) {
            self.ns_probe_tdz(ptr, key)?;
            if self.flags.strict {
                return Err(self.throw(
                    "TypeError",
                    format!(
                        "Cannot assign to read only property '{key}' of module namespace object"
                    ),
                ));
            }
            return Ok(false);
        }
        // Proxy: invoke the `set` trap, or forward to the target.
        if !self.proxies.is_empty() {
            if let Some((target, handler)) = self.proxy_at(ptr) {
                return self.proxy_set_through(target, handler, key, value, receiver);
            }
        }
        // TypedArray integer-index writes go straight to the backing buffer; a canonical-numeric key
        // that isn't a valid index is inert (the value coercion still runs, then is discarded).
        if let Some(info) = self.typed_arrays.get(&ptr).copied() {
            match self.ta_index_kind(&info, key) {
                TaIndex::Element(_) | TaIndex::Exotic => {
                    // IntegerIndexedElementSet coerces the value first — the coercion can resize
                    // the underlying buffer, changing which indices are valid — then re-checks the
                    // index and silently discards an out-of-bounds write.
                    let num = if info.kind.is_bigint() {
                        Value::BigInt(self.to_bigint(&value)?)
                    } else {
                        Value::Num(self.to_number(&value)?)
                    };
                    if let TaIndex::Element(idx) = self.ta_index_kind(&info, key) {
                        self.ta_store(&info, idx, &num)?;
                    }
                    return Ok(true);
                }
                TaIndex::Ordinary => {}
            }
        }

        // Walk the chain for an accessor or read-only data property.
        let mut cur = Some(obj.clone());
        while let Some(o) = cur {
            self.materialize(&o);
            // A deferred namespace anywhere on the chain evaluates its module first.
            self.defer_trigger(&o, Some(key))?;
            // A proxy on the chain handles the write itself (with the original receiver).
            if self.is_host_exotic(&o) {
                return self.set_member_recv(&Value::Obj(o), key, value, receiver);
            }
            let optr = Gc::as_ptr(&o) as usize;
            if let Some((target, handler)) = self.proxies.get(&optr).cloned() {
                if matches!(handler, Value::Null) {
                    return Err(self.throw("TypeError", "cannot perform 'set' on a revoked proxy"));
                }
                return self.proxy_set_through(target, handler, key, value, receiver);
            }
            // A TypedArray reached via the prototype chain: its integer-indexed elements are its own
            // properties, so the search must stop here (never consulting the TA prototype's
            // accessors). A valid index is a writable data property → create one on the receiver; a
            // canonical-numeric non-index is an inert success.
            if !Gc::ptr_eq(&o, &obj) {
                if let Some(info) = self.typed_arrays.get(&optr).copied() {
                    match self.ta_index_kind(&info, key) {
                        TaIndex::Element(_) | TaIndex::Exotic if matches!(&receiver, Value::Obj(r) if Gc::ptr_eq(r, &o)) =>
                        {
                            // The receiver IS this TypedArray: IntegerIndexedElementSet applies
                            // (coerce, then store or silently drop an out-of-range write).
                            let num = if info.kind.is_bigint() {
                                Value::BigInt(self.to_bigint(&value)?)
                            } else {
                                Value::Num(self.to_number(&value)?)
                            };
                            if let TaIndex::Element(idx) = self.ta_index_kind(&info, key) {
                                self.ta_store(&info, idx, &num)?;
                            }
                            return Ok(true);
                        }
                        // Foreign receiver: a valid element behaves as a writable data property
                        // (create it on the receiver, uncoerced); a numeric non-index is inert.
                        TaIndex::Element(_) => break,
                        TaIndex::Exotic => return Ok(true),
                        TaIndex::Ordinary => {}
                    }
                }
            }
            let prop = o.borrow().props.get(key).map(|p| p.clone());
            if let Some(p) = prop {
                if p.accessor() {
                    return match p.setter().cloned() {
                        Some(setter) => {
                            self.call(setter, receiver.clone(), &[value])?;
                            Ok(true)
                        }
                        None => {
                            if self.flags.strict {
                                Err(self.throw(
                                    "TypeError",
                                    format!("cannot set getter-only property '{key}'"),
                                ))
                            } else {
                                Ok(false)
                            }
                        }
                    };
                }
                if Gc::ptr_eq(&o, &obj) {
                    if !p.writable() {
                        if self.flags.strict {
                            return Err(self.throw(
                                "TypeError",
                                format!("cannot assign to read-only property '{key}'"),
                            ));
                        }
                        return Ok(false);
                    }
                    break; // own writable data property — update below
                }
                if !p.writable() {
                    if self.flags.strict {
                        return Err(self.throw(
                            "TypeError",
                            format!("cannot assign to read-only property '{key}'"),
                        ));
                    }
                    return Ok(false);
                }
                break; // inherited writable data property — create own on receiver
            }
            cur = o.borrow().proto.clone();
        }

        // OrdinarySet: the write lands on the *receiver* (they differ for `super.x = v` and
        // Reflect.set with an explicit receiver). A namespace receiver rejects the define,
        // probing the binding first so a TDZ export surfaces ReferenceError.
        let obj = match &receiver {
            Value::Obj(r) if !Gc::ptr_eq(r, &obj) => {
                self.materialize(r);
                // A deferred-namespace receiver evaluates before its own properties are consulted.
                self.defer_trigger(r, Some(key))?;
                let rptr = Gc::as_ptr(r) as usize;
                if self.is_namespace(rptr) {
                    self.ns_probe_tdz(rptr, key)?;
                    if self.flags.strict {
                        return Err(self.throw(
                            "TypeError",
                            format!(
                                "Cannot assign to read only property '{key}' of module namespace object"
                            ),
                        ));
                    }
                    return Ok(false);
                }
                // A proxy receiver gets the write as CreateDataProperty through its
                // [[DefineOwnProperty]] trap.
                #[cfg(feature = "embed")]
                let native_window_proxy = self.is_window_proxy(r);
                #[cfg(not(feature = "embed"))]
                let native_window_proxy = false;
                if self.proxies.contains_key(&rptr) || native_window_proxy {
                    return match crate::builtins::reflect_define_on_receiver(
                        self, &receiver, key, value,
                    ) {
                        Ok(false) if self.flags.strict => Err(self.throw(
                            "TypeError",
                            format!("cannot create property '{key}' on the receiver"),
                        )),
                        Ok(b) => Ok(b),
                        Err(v) => Err(Abrupt::Throw(v)),
                    };
                }
                r.clone()
            }
            _ => obj,
        };
        let is_array = matches!(obj.borrow().exotic, Exotic::Array);
        if is_array {
            return self.array_set(&obj, key, value);
        } else {
            let existed = obj.borrow().props.contains(key);
            if existed {
                // OrdinarySetWithOwnDescriptor 4.d: an existing receiver property must be a
                // writable data property (super.x = v / Reflect.set can reach here with a
                // receiver whose own descriptor differs from the base chain's).
                let (accessor, writable) = {
                    let b = obj.borrow();
                    let pr = b.props.get(key).unwrap();
                    (pr.accessor(), pr.writable())
                };
                if accessor || !writable {
                    if self.flags.strict {
                        return Err(self.throw(
                            "TypeError",
                            format!("cannot assign to read only property '{key}'"),
                        ));
                    }
                    return Ok(false);
                }
                obj.borrow_mut().props.set_existing_value(key, value);
            } else {
                if !obj.borrow().extensible {
                    if self.flags.strict {
                        return Err(self
                            .throw("TypeError", "cannot add property, object is not extensible"));
                    }
                    return Ok(false);
                }
                obj.borrow_mut().props.insert(key, Property::plain(value));
            }
        }
        Ok(true)
    }

    fn array_set(&mut self, obj: &Gc, key: &str, value: Value) -> Result<bool, Abrupt> {
        if key == "length" {
            // ArraySetLength coerces twice (ToUint32 then ToNumber, both observable) and
            // RangeErrors on a mismatch before any writability check.
            let n1 = self.to_number(&value)?;
            let new_u: u32 = if n1.is_nan() || n1.is_infinite() || n1 == 0.0 {
                0
            } else {
                (n1.trunc() as i64 as u64 & 0xFFFF_FFFF) as u32
            };
            let n = self.to_number(&value)?;
            let same = if n == 0.0 {
                new_u == 0
            } else {
                (new_u as f64) == n
            };
            if !same {
                return Err(self.throw("RangeError", "Invalid array length"));
            }
            // A non-writable `length` (frozen/sealed array) rejects the change — re-read after
            // the coercions, which may have frozen it.
            let len_writable = obj
                .borrow()
                .props
                .get("length")
                .map(|p| p.writable())
                .unwrap_or(true);
            if !len_writable {
                if self.flags.strict {
                    return Err(
                        self.throw("TypeError", "cannot assign to read-only property 'length'")
                    );
                }
                return Ok(false);
            }
            let new_len = n as usize;
            let old_len = self.array_length(obj);
            if new_len < old_len {
                // ArraySetLength deletes out-of-range indices from the top down, stopping at a
                // non-configurable one. Equivalent bulk form: everything above the *highest*
                // non-configurable out-of-range index (all necessarily configurable) is removed
                // in one O(n) compaction; length settles just past the blocker (strict throws).
                let blocker = obj.borrow().props.highest_nonconfig_index_from(new_len);
                match blocker {
                    None => obj.borrow_mut().props.remove_indices_from(new_len),
                    Some(b) => {
                        let mut ob = obj.borrow_mut();
                        ob.props.remove_indices_from(b + 1);
                        ob.props.insert(
                            "length",
                            Property::data(Value::Num((b + 1) as f64), true, false, false),
                        );
                        drop(ob);
                        if self.flags.strict {
                            return Err(self.throw(
                                "TypeError",
                                "cannot delete non-configurable array element via length",
                            ));
                        }
                        return Ok(false);
                    }
                }
            }
            obj.borrow_mut().props.insert(
                "length",
                Property::data(Value::Num(new_len as f64), true, false, false),
            );
            return Ok(true);
        }
        // Adding a new index to a non-extensible (sealed/frozen) array is rejected.
        if !obj.borrow().props.contains(key) && !obj.borrow().extensible {
            if self.flags.strict {
                return Err(
                    self.throw("TypeError", "cannot add property, object is not extensible")
                );
            }
            return Ok(false);
        }
        // Appending past a non-writable `length` is rejected.
        if let Some(idx) = key.parse::<u64>().ok().filter(|&i| i < 4294967295) {
            let len = self.array_length(obj);
            let len_writable = obj
                .borrow()
                .props
                .get("length")
                .map(|p| p.writable())
                .unwrap_or(true);
            if idx as usize >= len && !len_writable {
                if self.flags.strict {
                    return Err(self.throw(
                        "TypeError",
                        "cannot add an element past a read-only array length",
                    ));
                }
                return Ok(false);
            }
        }
        // An existing element keeps its attributes; [[Set]] only updates the value.
        if obj.borrow().props.contains(key) {
            obj.borrow_mut().props.set_existing_value(key, value);
        } else {
            obj.borrow_mut().props.insert(key, Property::plain(value));
        }
        // Only a canonical array index (< 2^32 - 1) updates `length`; larger numeric keys are
        // ordinary properties.
        if let Some(i) = key.parse::<u64>().ok().filter(|&i| i < 4294967295) {
            let i = i as usize;
            let len = self.array_length(obj);
            if i >= len {
                obj.borrow_mut().props.insert(
                    "length",
                    Property::data(Value::Num((i + 1) as f64), true, false, false),
                );
            }
        }
        Ok(true)
    }

    /// A TypedArray's *current* element length, or `None` if it's out of bounds (a fixed-length view
    /// whose resizable buffer shrank below its range) or its buffer is detached. A length-tracking
    /// view recomputes its length from the buffer's current size.
    /// `typed_arrays[p]` through a two-entry cache.
    #[inline]
    pub(crate) fn ta_info_cached(&self, p: usize) -> Option<TaInfo> {
        let slot = &self.ta_cache[((p >> 4) ^ (p >> 9)) & 1];
        let (key, info) = slot.get();
        if key == p {
            return Some(info);
        }
        let info = *self.typed_arrays.get(&p)?;
        slot.set((p, info));
        Some(info)
    }

    /// Forget [`ta_info_cached`](Self::ta_info_cached) results; call after changing or removing
    /// a `typed_arrays` entry.
    #[inline]
    pub(crate) fn ta_cache_clear(&self) {
        for slot in &self.ta_cache {
            slot.set(Default::default());
        }
        crate::builtins::typedarray::win_clear();
    }

    pub(crate) fn ta_len(&self, info: &TaInfo) -> Option<usize> {
        let buflen = self.array_buffers.get(&info.buffer)?.len();
        Self::ta_len_in(info, buflen)
    }

    /// [`Interp::ta_len`] given the buffer's current byte length.
    pub(crate) fn ta_len_in(info: &TaInfo, buflen: usize) -> Option<usize> {
        span_len(
            buflen,
            info.offset,
            info.kind.elsize(),
            info.len,
            info.track,
        )
    }

    /// Classify a property key against a TypedArray's integer-index exotic behavior: a valid
    /// in-range element index, a *canonical numeric* key that isn't one (e.g. "1.5", "-0", "-1",
    /// out of range — these are inert: never stored, never reach the prototype), or an ordinary key.
    pub(crate) fn ta_index_kind(&self, info: &TaInfo, key: &str) -> TaIndex {
        let n = match self.canonical_numeric_index(key) {
            Some(n) => n,
            None => return TaIndex::Ordinary,
        };
        // Valid index: a non-negative integer (not -0) below the current length.
        if n >= 0.0
            && n.fract() == 0.0
            && !(n == 0.0 && n.is_sign_negative())
            && (n as usize) < self.ta_len(info).unwrap_or(0)
        {
            TaIndex::Element(n as usize)
        } else {
            TaIndex::Exotic
        }
    }

    /// CanonicalNumericIndexString: the numeric value when `key` is the canonical string form of a
    /// Number ("0", "1.5", "-0", "Infinity", "NaN"…), else None.
    pub(crate) fn canonical_numeric_index(&self, key: &str) -> Option<f64> {
        if key == "-0" {
            return Some(-0.0);
        }
        let n = match key {
            "Infinity" => f64::INFINITY,
            "-Infinity" => f64::NEG_INFINITY,
            "NaN" => f64::NAN,
            _ => key.parse::<f64>().ok()?,
        };
        if self.num_to_str(n) == key {
            Some(n)
        } else {
            None
        }
    }

    pub(crate) fn array_length(&self, obj: &Gc) -> usize {
        // A TypedArray's length lives in its info slot, not an own `length` property.
        if let Some(info) = self.typed_arrays.get(&(Gc::as_ptr(obj) as usize)) {
            return self.ta_len(info).unwrap_or(0);
        }
        match obj.borrow().props.length_property().map(|p| p.value()) {
            Some(Value::Num(n)) => n as usize,
            _ => 0,
        }
    }

    /// Array length for an operation that will iterate/allocate proportional to it. Errors with a
    /// RangeError past [`MAX_ARRAY_OP_LEN`] so a huge `.length` cannot exhaust memory.
    /// An empty list with room for `len` values, for a length a script controls (an
    /// array-like's `length`). Throws a RangeError when the reservation exceeds the heap limit
    /// or the allocator refuses it: `Vec::with_capacity` aborts the whole process on failure,
    /// and `MAX_ARRAY_OP_LEN` values (2 GiB) exceed a 32-bit address space.
    pub(crate) fn value_list_with_capacity(&mut self, len: usize) -> Result<Vec<Value>, Abrupt> {
        let Some(bytes) = len.checked_mul(std::mem::size_of::<Value>()) else {
            return Err(self.throw("RangeError", "array length exceeds engine limit"));
        };
        self.check_heap(bytes)?;
        let mut list = Vec::new();
        if list.try_reserve_exact(len).is_err() {
            return Err(self.throw("RangeError", "array length exceeds available memory"));
        }
        Ok(list)
    }

    pub(crate) fn checked_array_len(&mut self, obj: &Gc) -> Result<usize, Abrupt> {
        let len = self.to_length(obj)?;
        if len > MAX_ARRAY_OP_LEN {
            return Err(self.throw("RangeError", "array length exceeds engine limit"));
        }
        Ok(len)
    }

    /// ToLength of an array-like's `length` property (coercing string/object lengths), clamped to
    /// the 2^53-1 spec maximum.
    pub(crate) fn to_length(&mut self, obj: &Gc) -> Result<usize, Abrupt> {
        let v = self.get_member(&Value::Obj(obj.clone()), "length")?;
        let n = self.to_number(&v)?;
        Ok(if n.is_nan() || n <= 0.0 {
            0
        } else {
            n.trunc().min(9007199254740991.0) as usize
        })
    }

    // ----- garbage collection -----------------------------------------------------------------

    /// The position index of a non-ASCII string of at least [`STR_INDEX_MIN`] bytes.
    #[inline]
    fn str_index(&mut self, s: &crate::lstr::LStr) -> &crate::str_index::UnitIndex {
        let n = self.str_units.len();
        if n > 0 && crate::lstr::LStr::ptr_eq(&self.str_units[n - 1].0, s) {
            return &self.str_units[n - 1].1;
        }
        self.str_index_slow(s)
    }

    #[cold]
    fn str_index_slow(&mut self, s: &crate::lstr::LStr) -> &crate::str_index::UnitIndex {
        if let Some(k) = self
            .str_units
            .iter()
            .position(|(k, _)| crate::lstr::LStr::ptr_eq(k, s))
        {
            // Keep the hot entry last (evictions pop from the front).
            let n = self.str_units.len();
            self.str_units.swap(k, n - 1);
            return &self.str_units[n - 1].1;
        }
        let ix = crate::str_index::UnitIndex::new(s);
        if ix.len == s.len() {
            s.mark_ascii();
        }
        if self.str_units.len() >= 8 {
            self.str_units.remove(0);
        }
        self.str_units.push((s.clone(), ix));
        &self.str_units.last().unwrap().1
    }

    /// Position `(byte, mid)` of UTF-16 unit `t` (at most the length) of `s`: the char at
    /// `byte` holds it, `mid` = it is the low half of that char's surrogate pair.
    pub(crate) fn unit_pos(&mut self, s: &crate::lstr::LStr, t: usize) -> (usize, bool) {
        if s.ascii_hint() {
            (t.min(s.len()), false)
        } else if s.len() < STR_INDEX_MIN {
            crate::str_index::locate_scan(s, t)
        } else {
            self.str_index(s).locate(s, t)
        }
    }

    /// UTF-16 offset of the char boundary `byte` of `s`.
    pub(crate) fn unit_of_byte(&mut self, s: &crate::lstr::LStr, byte: usize) -> usize {
        if s.ascii_hint() {
            byte
        } else if s.len() < STR_INDEX_MIN {
            crate::str_index::unit_of_byte_scan(s, byte)
        } else {
            self.str_index(s).unit_of_byte(s, byte)
        }
    }

    /// Code unit `idx` of `s`. `None` = out of range.
    pub(crate) fn unit_at(&mut self, s: &crate::lstr::LStr, idx: usize) -> Option<u16> {
        if s.ascii_hint() {
            return s.as_bytes().get(idx).map(|&b| b as u16);
        }
        if s.len() < STR_INDEX_MIN {
            if idx >= crate::str_index::unit_len(s) {
                return None;
            }
            let (b, mid) = crate::str_index::locate_scan(s, idx);
            return Some(crate::str_index::unit_at_pos(s, b, mid));
        }
        self.str_index(s).unit_at(s, idx)
    }

    /// `s.length` (UTF-16 units).
    pub(crate) fn str_len(&mut self, s: &crate::lstr::LStr) -> usize {
        if s.ascii_hint() {
            s.len()
        } else if s.len() < STR_INDEX_MIN {
            crate::str_index::unit_len(s)
        } else {
            self.str_index(s).len
        }
    }

    /// `s` from UTF-16 unit `a` to `b` (`b <= length`): a view or copy of the bytes, with a
    /// surrogate pair cut at either end contributing its lone half.
    pub(crate) fn unit_slice(&mut self, s: &crate::lstr::LStr, a: usize, b: usize) -> Value {
        if a >= b {
            return Value::str("");
        }
        let (ba, ma) = self.unit_pos(s, a);
        let (bb, mb) = self.unit_pos(s, b);
        if !ma && !mb {
            return Value::Str(s.sub(&s[ba..bb]));
        }
        let mut out = String::with_capacity(bb - ba + 8);
        let mut from = ba;
        if ma {
            out.push(crate::jstr::smuggle(crate::str_index::unit_at_pos(
                s, ba, true,
            )));
            from = ba + 4;
        }
        if from < bb {
            out.push_str(&s[from..bb]);
        }
        if mb {
            out.push(crate::jstr::smuggle(crate::str_index::unit_at_pos(
                s, bb, false,
            )));
        }
        Value::from_string(out)
    }

    /// The engine string for one UTF-16 code unit; units below 256 share one buffer per engine.
    #[inline]
    pub(crate) fn unit_lstr(&mut self, unit: u16) -> crate::lstr::LStr {
        match self.unit_strs.get_mut(unit as usize) {
            Some(slot) => slot
                .get_or_insert_with(|| crate::jstr::unit_str(unit).into())
                .clone(),
            None => crate::jstr::unit_str(unit).into(),
        }
    }

    /// [`gc_check`] amortized for calls.
    #[inline]
    pub(crate) fn gc_check_amortized(&mut self) -> Result<(), Abrupt> {
        self.gc_tick = self.gc_tick.wrapping_add(1);
        if self.gc_tick & GC_CALL_POLL_MASK == 0
            || self.terminating
            || lumen_common::buffer::gc_pressure()
            || (crate::cpuprof::pending() && self.cpu_prof.is_some())
        {
            self.gc_check()
        } else {
            Ok(())
        }
    }

    /// Allocation safe point. When live objects pass the floating threshold, run the cycle
    /// collector; if genuine retention still exceeds `MAX_LIVE`, throw rather than exhaust RAM.
    pub(crate) fn gc_check(&mut self) -> Result<(), Abrupt> {
        if crate::cpuprof::pending() {
            self.cpuprof_sample();
        }
        self.poll_interrupt()?;
        self.check_heap(0)?;
        // Scope churn is tracked separately: call-heavy code can retire millions of scopes while
        // allocating few objects, and each dead weak registry entry pins its allocation.
        if scope_registry_len() > self.scope_gc_next {
            let live = scope_registry_prune();
            self.scope_gc_next = live.saturating_mul(2).max(SCOPE_GC_TRIGGER);
        }
        crate::value::gc_trim_emptied();
        if crate::value::cold_body_flush_due() {
            crate::value::flush_cold_lazy_bodies();
        }
        let before = crate::value::live_objects();
        let pressure = lumen_common::buffer::gc_pressure();
        if before <= self.gc_next && !pressure {
            return Ok(());
        }
        self.gc_collect();
        lumen_common::buffer::after_gc();
        let live = crate::value::live_objects();

        if std::env::var_os("LUMEN_GC_LOG").is_some() {
            eprintln!(
                "[gc] live={live} before={before} next={} buffer_pressure={pressure} buffer_bytes={}",
                self.gc_next,
                lumen_common::buffer::tracked_bytes()
            );
        }
        if live > self.live_limit && self.near_limit_event() {
            self.live_limit = live + live / 20;
        }
        if live > self.live_limit {
            if self.stop.has_interrupt() {
                // An embedded realm is terminated, not handed a catchable RangeError: past its
                // ceiling it must not keep running (the embedder reports why).
                self.heap_limit_hit = true;
                self.terminating = true;
                return Err(self.termination());
            }
            // Headroom for the handler: without it the next safe point (the `catch` block's
            // first allocation) is still over the ceiling and throws again, so no handler could
            // ever run. The retention a handler drops is reclaimed by the next collection.
            self.gc_next = live + GC_TRIGGER;
            return Err(self.throw("RangeError", "allocation limit exceeded"));
        }
        // Re-arm: collect again after another GC_TRIGGER objects, or once live has grown by
        // half, whichever is later. Doubling let a heap of 300k live objects carry 300k more of
        // cyclic garbage (closures and their scopes) before the next pass — about as much memory
        // again as the live set.
        // A pass that reclaimed under an eighth of the heap means the heap is growing with live
        // data (a long promise chain, a big build-up): collecting again at +25% would rescan the
        // same survivors every few allocations, so wait until live doubles instead.
        let growth = if before - live < before / 8 {
            live
        } else {
            live / 4
        };
        self.gc_next = (live + growth.max(GC_TRIGGER)).min(self.live_limit);
        Ok(())
    }

    /// Call `hook` the first `times` times this realm crosses its live-object or heap ceiling,
    /// raising the ceiling by a twentieth after each so the realm can go on; once the runs are
    /// used up the ceiling applies as usual. `times == 0` removes the hook.
    pub fn set_near_limit_hook(&mut self, times: u32, hook: Box<dyn FnMut(&mut Interp)>) {
        self.near_limit = (times > 0).then_some(NearLimit {
            remaining: times,
            hook,
        });
    }

    /// Run the near-limit hook if one has runs left; whether it ran. A hook out of runs is
    /// dropped, after which the next crossing is the limit for good.
    #[cold]
    fn near_limit_event(&mut self) -> bool {
        let Some(mut near) = self.near_limit.take() else {
            return false;
        };
        if near.remaining == 0 {
            return false;
        }
        near.remaining -= 1;
        (near.hook)(self);
        if near.remaining > 0 {
            self.near_limit = Some(near);
        }
        true
    }

    /// Poll for every `STRIDE`th `k` of a native loop that may run for a very long time (an
    /// array-like method over `{length: 2**53 - 1}`): the interrupt, the script deadline and the
    /// heap limit, as a loop turn in script code would.
    #[inline(always)]
    pub(crate) fn poll_native(&mut self, k: usize) -> Result<(), Abrupt> {
        if k & (NATIVE_POLL_STRIDE - 1) == 0 && k != 0 {
            self.poll_native_now()
        } else {
            Ok(())
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn poll_native_now(&mut self) -> Result<(), Abrupt> {
        self.poll_interrupt()?;
        self.check_heap(0)
    }

    /// Before pushing onto `v`: when the push would reallocate a large buffer (doubling it),
    /// check the heap limit against the growth first, so one doubling cannot overshoot it.
    #[inline(always)]
    pub(crate) fn check_grow<T>(&mut self, v: &Vec<T>) -> Result<(), Abrupt> {
        if self.heap_limit != 0 && v.len() == v.capacity() && v.len() >= 1 << 16 {
            self.check_heap(v.len() * std::mem::size_of::<T>())
        } else {
            Ok(())
        }
    }

    /// Throw "JavaScript heap out of memory" if the process's allocated bytes plus `extra` (a
    /// large allocation about to happen) exceed the heap limit, after trying a collection.
    #[inline]
    pub(crate) fn check_heap(&mut self, extra: usize) -> Result<(), Abrupt> {
        if self.heap_limit == 0 {
            return Ok(());
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(used) = crate::fastalloc::heap_bytes() {
            if used.saturating_add(extra) > self.heap_ceiling {
                return self.heap_over(extra);
            }
            if self.heap_ceiling != self.heap_limit && used <= self.heap_limit {
                self.heap_ceiling = self.heap_limit;
            }
        }
        let _ = extra;
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn heap_over(&mut self, extra: usize) -> Result<(), Abrupt> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.gc_collect();
            lumen_common::buffer::after_gc();
            let used = crate::fastalloc::heap_bytes().unwrap_or(0);
            if used.saturating_add(extra) <= self.heap_ceiling {
                return Ok(());
            }
            if used > self.heap_limit {
                if self.heap_ceiling == self.heap_limit && self.near_limit_event() {
                    self.heap_limit = used.saturating_add(used / 20);
                    self.heap_ceiling = self.heap_limit;
                    self.sync_regex_poll();
                    return Ok(());
                }
                if self.heap_fatal && self.stop.has_interrupt() {
                    self.heap_limit_hit = true;
                    self.terminating = true;
                    return Err(self.termination());
                }
                if self.heap_ceiling == self.heap_limit {
                    // Headroom for the handler, as with `live_limit`: the `catch` block's own
                    // allocations must not throw again before it can drop what it retains.
                    self.heap_ceiling = self
                        .heap_limit
                        .saturating_add((self.heap_limit / 8).max(HEAP_HEADROOM_MIN));
                } else if self.stop.has_interrupt() {
                    self.heap_limit_hit = true;
                    self.terminating = true;
                    return Err(self.termination());
                }
            }
        }
        let _ = extra;
        Err(self.throw("RangeError", "JavaScript heap out of memory"))
    }

    /// Throw the termination if the embedder asked this realm to stop. Cheap when it has not:
    /// one branch on `terminating`, one relaxed load.
    #[inline]
    pub(crate) fn poll_interrupt(&mut self) -> Result<(), Abrupt> {
        use lumen_common::limits::Abort;
        if !self.terminating {
            match self.stop.poll() {
                Abort::Interrupt => self.terminating = true,
                Abort::Deadline => return Err(self.throw("Error", "Script execution timed out")),
                _ => return Ok(()),
            }
        }
        Err(self.termination())
    }

    /// Run a long native BigInt computation so the interrupt and script deadline can stop it.
    pub(crate) fn big_guard<T>(&mut self, f: impl FnOnce() -> T) -> Result<T, Abrupt> {
        match crate::bigint::interruptible(&self.stop, f) {
            Some(v) => Ok(v),
            None => {
                self.poll_interrupt()?;
                Err(self.throw("Error", "realm terminated"))
            }
        }
    }

    pub(crate) fn sync_regex_poll(&self) {
        crate::regex::set_host_poll(
            self.stop.clone(),
            lumen_common::limits::HeapBudget::process(self.heap_limit),
        );
    }

    /// The error for a regex `exec` the matcher aborted: the realm's termination, the script
    /// timeout, or the heap limit.
    pub(crate) fn regex_abort_error(&mut self, abort: crate::regex::Abort) -> Value {
        use crate::regex::Abort;
        match abort {
            Abort::Interrupt => {
                self.terminating = true;
                self.make_error("Error", "realm terminated")
            }
            Abort::Deadline => self.make_error("Error", "Script execution timed out"),
            _ => {
                if self.stop.has_interrupt() {
                    self.heap_limit_hit = true;
                    self.terminating = true;
                    return self.make_error("Error", "realm terminated");
                }
                self.make_error("RangeError", "JavaScript heap out of memory")
            }
        }
    }

    /// The flag behind `script_timeout`, created on first use. A host thread sets it when a
    /// deadline passes; the host clears it once the bounded run has unwound.
    pub fn script_timeout_flag(&mut self) -> std::sync::Arc<std::sync::atomic::AtomicBool> {
        let flag = self.stop.deadline_flag();
        self.sync_regex_poll();
        flag
    }

    /// The error a terminated realm throws. An ordinary `Error`, so native code that catches and
    /// converts (a promise executor, an iterator close) behaves normally; the latched
    /// `terminating` flag is what makes it stick.
    fn termination(&mut self) -> Abrupt {
        self.throw("Error", "realm terminated")
    }

    /// Pin `o` for the lifetime of its side-table entries (see `gc_pins`).
    pub(crate) fn gc_pin(&mut self, o: &Gc) {
        self.gc_pins.insert(Gc::as_ptr(o) as usize, o.clone());
    }

    /// A regex-ready view of `s`, cached by string identity: repeated exec/replace/split over the
    /// same subject (the common shape of both real code and the regexp benchmarks) skips the
    /// O(len) element-vector rebuild. Strings are immutable, and each entry holds its `Rc` so the
    /// pointer can't be reused by a new allocation while cached.
    pub(crate) fn re_text(
        &mut self,
        unicode: bool,
        s: &crate::lstr::LStr,
    ) -> Rc<crate::regex::ReText> {
        // Bounded in bytes, not entries: a cached entry pins its subject string and its element
        // vector, and a few thousand 15 KB subjects (a bundle scanning its own source) is tens of
        // megabytes retained for nothing.
        const RE_TEXT_CACHE_BYTES: usize = 4 << 20;
        const RE_TEXT_CACHE_MAX_SUBJECT: usize = 256 << 10;
        // A short ASCII subject costs less to view again than to look up; a loop over one
        // subject still finds the last view.
        const SHORT: usize = 64;
        if s.ascii_hint() && s.len() <= SHORT {
            if let Some((last, t)) = &self.re_text_last {
                if last.as_ptr() == s.as_ptr() && last.len() == s.len() && t.is_unicode() == unicode {
                    return t.clone();
                }
            }
            let t = Rc::new(crate::regex::ReText::new_rc(unicode, s));
            self.re_text_last = Some((s.clone(), t.clone()));
            return t;
        }
        let key = (s.as_ptr() as usize, unicode);
        if let Some((_, t)) = self.re_texts.get(&key) {
            return t.clone();
        }
        let t = Rc::new(crate::regex::ReText::new_rc(unicode, s));
        let cost = s.len() + t.heap_bytes();
        if cost > RE_TEXT_CACHE_MAX_SUBJECT {
            return t;
        }
        if self.re_texts_bytes + cost > RE_TEXT_CACHE_BYTES {
            // A bulk reset keeps the hot lookup one hash probe and strictly bounds retained
            // subject memory. Long-lived streaming workloads rebuild at most once per epoch.
            self.re_texts.clear();
            self.re_texts_bytes = 0;
        }
        self.re_texts_bytes += cost;
        self.re_texts.insert(key, (s.clone(), t.clone()));
        t
    }

    // ----- calling ----------------------------------------------------------------------------

    pub fn call(&mut self, callee: Value, this: Value, args: &[Value]) -> Result<Value, Abrupt> {
        if let Some(f) = self.leaf_native(&callee) {
            drop(callee);
            return self.call_native_fast(f, f as usize, this, args);
        }
        if let Some(data) = self.leaf_closure(&callee) {
            // The callee is kept: its closure may refer to the function object.
            return self.call_native_fast(|i, this, args| (data.func)(i, this, args), 0, this, args);
        }
        #[cfg(feature = "compiler")]
        if let Some(mut call) = crate::bytecode::shared::NestedCall::new(self, &callee, args.len()) {
            let slots = call.args();
            let mut out = Value::Undefined;
            // SAFETY: the slots are the arguments', and the call is for this callee.
            unsafe {
                for (k, arg) in args.iter().enumerate() {
                    slots.add(k).write(arg.clone());
                }
                call.run(self, callee, this, &mut out)?;
            }
            return Ok(out);
        }
        self.depth += 1;
        if self.depth > self.max_depth || self.stack_guard() {
            self.depth -= 1;
            return Err(self.throw("RangeError", "Maximum call stack size exceeded"));
        }
        if let Err(e) = self.gc_check_amortized() {
            self.depth -= 1;
            return Err(e);
        }
        // An already-compiled ordinary callee (the hot case: VM-to-VM calls from JIT code,
        // callbacks from natives, tree-walker calls) skips the generic dispatch chain.
        let mut r = match crate::bytecode::inline_callee(self, &callee) {
            Some(c) => crate::bytecode::call_compiled(self, callee, this, args, c),
            None => self.call_inner(callee, this, args),
        };
        r = self.run_parked_tail(r);
        self.depth -= 1;
        r
    }

    /// [`run_parked_tail`](Interp::run_parked_tail) after a `bytecode::shared::NestedCall`,
    /// whose frame has given back its recursion depth.
    #[cold]
    #[inline(never)]
    pub(crate) fn finish_tail(&mut self, out: &mut Value) -> Result<(), Abrupt> {
        self.depth += 1;
        let r = self.run_parked_tail(Ok(std::mem::take(out)));
        self.depth -= 1;
        *out = r?;
        Ok(())
    }

    /// Trampoline: a proper tail call unwound out of the callee re-dispatches here, in the
    /// same stack frame, so mutual tail recursion runs in constant stack space.
    #[inline]
    pub(crate) fn run_parked_tail(&mut self, mut r: Result<Value, Abrupt>) -> Result<Value, Abrupt> {
        while r.is_ok() {
            match self.pending_tail.take() {
                Some(bx) => {
                    let (f, t, a) = *bx;
                    if let Err(e) = self.gc_check_amortized() {
                        r = Err(e);
                        break;
                    }
                    // A strict tail caller: hidden from `fn.caller` (see `bytecode::tail_leave`).
                    let site = self.cur_site;
                    self.cur_site = site | frames::SITE_NATIVE;
                    r = self.call_inner(f, t, &a);
                    self.cur_site = site;
                }
                None => break,
            }
        }
        r
    }

    /// Whether the native stack is nearly exhausted; otherwise refreshes `depth_limit` from the
    /// remaining headroom.
    #[inline]
    pub(crate) fn stack_guard(&mut self) -> bool {
        match lumen_vm::exec::depth_ceiling(self.depth, self.max_depth) {
            Some(limit) => {
                self.depth_limit = limit;
                false
            }
            None => true,
        }
    }

    /// A RangeError ("Maximum call stack size exceeded") when the native stack is nearly
    /// exhausted — for recursive natives (JSON, RegExp) that recurse without calling back in.
    #[inline]
    pub(crate) fn check_native_stack(&mut self) -> Result<(), Abrupt> {
        if crate::stack::exhausted() {
            Err(self.throw("RangeError", "Maximum call stack size exceeded"))
        } else {
            Ok(())
        }
    }

    /// The bare `fn` behind `callee` when a call can skip the generic dispatch chain: a plain
    /// native function (`Callable::Native`) of the active realm. A proxy wrapping a callable
    /// also carries a `Callable::Native` (its placeholder) but is never `ic_plain`, and a native
    /// whose prototype is the active realm's %Function.prototype% needs no realm switch and is
    /// no foreign `eval` — exactly the cases `call_inner` / `call_dispatch` handle before
    /// reaching a native.
    ///
    /// This fast path does not set `in_native_call`; that is valid only because it is limited to
    /// engines that record no invocation caller: with one realm, or without the window proxies
    /// that ask for it.
    #[inline(always)]
    pub(crate) fn leaf_native(&self, callee: &Value) -> Option<crate::value::NativeFn> {
        let Value::Obj(o) = callee else {
            return None;
        };
        let b = o.borrow();
        match b.call {
            Callable::Native(f)
                if b.ic_plain.get()
                    && (!self.multi_realm()
                        || !self.records_callers
                            && b.proto.as_ref().is_some_and(|p| Gc::ptr_eq(p, &self.function_proto))) =>
            {
                Some(f)
            }
            _ => None,
        }
    }

    /// The same for a native function that is a closure of the host's.
    #[inline(always)]
    fn leaf_closure(&self, callee: &Value) -> Option<Rc<crate::value::NativeCallable>> {
        let Value::Obj(o) = callee else {
            return None;
        };
        let b = o.borrow();
        match &b.call {
            Callable::NativeData(data)
                if b.ic_plain.get()
                    && !self.records_callers
                    && b.proto.as_ref().is_some_and(|p| Gc::ptr_eq(p, &self.function_proto)) =>
            {
                Some(data.clone())
            }
            _ => None,
        }
    }

    /// Run `f` as author code entered from outside `call_user`: it is a script call site, not
    /// an intermediate built-in call, so `in_native_call` is cleared and then restored.
    #[inline]
    pub(crate) fn with_script_entry<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        let saved = std::mem::replace(&mut self.in_native_call, false);
        let r = f(self);
        self.in_native_call = saved;
        r
    }

    /// [`call`](Interp::call) of a native `f` that [`leaf_native`](Interp::leaf_native)
    /// accepted: the same depth / GC-poll / `constructing` / `new.target` bookkeeping as the
    /// generic path (`call` → `call_inner` → `call_dispatch` → `dispatch_native`), without the
    /// dispatch chain's callee and callable clones.
    #[inline]
    pub(crate) fn call_native_fast(
        &mut self,
        f: impl FnOnce(&mut Interp, Value, &[Value]) -> Result<Value, Value>,
        id: usize,
        this: Value,
        args: &[Value],
    ) -> Result<Value, Abrupt> {
        self.depth += 1;
        if lumen_vm::exec::over_depth(self.depth, self.max_depth, &mut self.depth_limit) {
            self.depth -= 1;
            return Err(self.throw("RangeError", "Maximum call stack size exceeded"));
        }
        if let Err(e) = self.gc_check_amortized() {
            self.depth -= 1;
            return Err(e);
        }
        let saved_ctor = std::mem::replace(&mut self.flags.constructing, false);
        // Usually `new.target` is already `undefined` (a call from a plain function body): then
        // there is nothing to save, only to reset should the native have left it set.
        let saved_nt = (!matches!(self.new_target, Value::Undefined))
            .then(|| std::mem::replace(&mut self.new_target, Value::Undefined));
        // The builtin-caller tag and frame record (see `dispatch_native`).
        let site = self.cur_site;
        let held = frames::hold_receiver(&this);
        let ctx = frames::NativeCtx {
            prev: self.native_top,
            site,
            construct: false,
            hidden: std::cell::Cell::new(false),
            id,
            recv_kind: frames::recv_kind(&this),
            this: frames::held_ptr(&held),
        };
        let mut scope = NativeFrameScope::enter(self, &ctx, site);
        let mut r = f(scope.interp(), this, args).map_err(Abrupt::Throw);
        drop(scope);
        self.flags.constructing = saved_ctor;
        match saved_nt {
            Some(nt) => self.new_target = nt,
            None if !matches!(self.new_target, Value::Undefined) => {
                self.new_target = Value::Undefined
            }
            None => {}
        }
        // `call`'s trampoline (a native that ran a tail call through `call_inner`).
        while r.is_ok() {
            match self.pending_tail.take() {
                Some(bx) => {
                    let (g, t, a) = *bx;
                    if let Err(e) = self.gc_check_amortized() {
                        r = Err(e);
                        break;
                    }
                    let site = self.cur_site;
                    self.cur_site = site | frames::SITE_NATIVE;
                    r = self.call_inner(g, t, &a);
                    self.cur_site = site;
                }
                None => break,
            }
        }
        self.depth -= 1;
        r
    }

    /// GetFunctionRealm: the realm-global pointer of `obj`, unwrapping bound functions and
    /// proxies (a revoked proxy is a TypeError). `None` means the active realm.
    pub(crate) fn get_function_realm_global(&mut self, obj: &Gc) -> Result<Option<usize>, Abrupt> {
        let mut cur = obj.clone();
        for _ in 0..64 {
            if let Some((target, handler)) = self.proxies.get(&(Gc::as_ptr(&cur) as usize)) {
                if matches!(handler, Value::Null) {
                    return Err(self.throw("TypeError", "proxy has been revoked"));
                }
                match target.clone() {
                    Value::Obj(t) => {
                        cur = t;
                        continue;
                    }
                    _ => return Ok(None),
                }
            }
            let bound = match &cur.borrow().call {
                Callable::Bound(bound) => Some(bound.target.clone()),
                _ => None,
            };
            match bound {
                Some(t) => cur = t,
                None => return Ok(self.callee_realm_global(&cur)),
            }
        }
        Ok(None)
    }

    pub(crate) fn call_inner(
        &mut self,
        callee: Value,
        this: Value,
        args: &[Value],
    ) -> Result<Value, Abrupt> {
        // A call from script records the active realm as the invocation caller. A call made from
        // inside a native that already has a caller keeps that caller, which lets native Window
        // receiver branding and URL parsing see the original author-script realm. A bound
        // function records nothing: its target's own `call_inner` does.
        #[cfg(feature = "embed")]
        let _host_invocation = (self.has_window_proxies()
            && self.multi_realm()
            && !(self.in_native_call && self.has_host_invocation_caller())
            && !matches!(&callee, Value::Obj(o) if matches!(o.borrow().call, Callable::Bound(_))))
        .then(|| self.enter_host_invocation());
        // A cross-realm callee runs with its own realm's intrinsics active (so a thrown TypeError,
        // a fresh object's prototype, or a global lookup lands in the right realm).
        if self.multi_realm() {
            if let Value::Obj(o) = &callee {
                // A proxy's trap machinery runs in the caller's realm (the trap-arguments array is
                // a caller-realm Array); invoking the trap function swaps on its own. A bound
                // function runs no code of its own: entering its realm would make that realm the
                // invocation caller of the target it forwards to.
                if !self.proxies.contains_key(&(Gc::as_ptr(o) as usize))
                    && !matches!(o.borrow().call, Callable::Bound(_))
                {
                    if let Some(gptr) = self.callee_realm_global(o) {
                        let saved = self.snapshot_realm();
                        let target = self.realms[&gptr].snapshot_clone();
                        self.restore_realm(&target);
                        let r = self.call_dispatch(callee, this, args);
                        self.restore_realm(&saved);
                        return r;
                    }
                }
            }
        }
        self.call_dispatch(callee, this, args)
    }

    /// The realm (keyed by its global's pointer) a function belongs to, when it is NOT the active
    /// realm. A user function's realm is the one whose global scope its environment chain is
    /// rooted in; anything else is resolved by finding which realm's %Function.prototype% sits on
    /// its prototype chain.
    pub(crate) fn callee_realm_global(&self, obj: &Gc) -> Option<usize> {
        if let Callable::User(user) = &obj.borrow().call {
            let root = scope_root(&user.env);
            // The overwhelmingly common case: the callee closes over THIS realm's global scope.
            if root == Rc::as_ptr(&self.global_env) {
                return None;
            }
            for (g, rs) in &self.realms {
                if root == Rc::as_ptr(&rs.global_env) {
                    if Gc::ptr_eq(&rs.global, &self.global) {
                        return None;
                    }
                    return Some(*g);
                }
            }
        }
        let mut cur = obj.borrow().proto.clone();
        let mut hops = 0;
        while let Some(p) = cur {
            if Gc::ptr_eq(&p, &self.function_proto) {
                return None;
            }
            for (g, rs) in &self.realms {
                if Gc::ptr_eq(&p, &rs.function_proto) {
                    if Gc::ptr_eq(&rs.function_proto, &self.function_proto) {
                        return None;
                    }
                    return Some(*g);
                }
            }
            hops += 1;
            if hops > 8 {
                break;
            }
            cur = p.borrow().proto.clone();
        }
        None
    }

    fn call_dispatch(
        &mut self,
        callee: Value,
        this: Value,
        args: &[Value],
    ) -> Result<Value, Abrupt> {
        let obj = match &callee {
            Value::Obj(o) => o.clone(),
            _ => {
                return Err(self.throw(
                    "TypeError",
                    format!("{} is not a function", type_name(&callee)),
                ))
            }
        };
        // Proxy with an `apply` trap (or forward to the target).
        if !self.proxies.is_empty() {
            if let Some((target, handler)) = self.proxies.get(&(Gc::as_ptr(&obj) as usize)).cloned()
            {
                let trap = self.proxy_trap(&handler, "apply")?;
                if matches!(trap, Value::Undefined | Value::Null) {
                    return self.call(target, this, args);
                }
                if !trap.is_callable() {
                    return Err(self.throw("TypeError", "proxy 'apply' trap is not callable"));
                }
                let arr = self.make_array(args.to_vec());
                return self.call(trap, handler, &[target, this, arr]);
            }
        }
        // An indirect call to another realm's `eval` runs in that realm's global scope. (A direct
        // `eval(...)` of the current realm is intercepted earlier, in `eval_call`.) Only a
        // native function can be a realm's `eval` — skip the property lookup for user calls,
        // which is every hot call (the main realm always registers, so the map is never empty).
        if self.multi_realm() && self.eval_realm_fns.contains(&(Gc::as_ptr(&obj) as usize)) {
            let realm_g = obj.borrow().props.get("__eval_realm").map(|p| p.value());
            if let Some(realm_g @ Value::Obj(_)) = realm_g {
                return match args.first() {
                    Some(Value::Str(s)) => {
                        let s = s.clone();
                        self.eval_in_realm(&realm_g, &s)
                    }
                    Some(other) => Ok(other.clone()),
                    None => Ok(Value::Undefined),
                };
            }
        }

        // Small bound calls (including native platform property traps) need
        // neither a cloned boxed callable nor a heap argument vector. Copy the
        // immutable prefix while borrowing, then release the object before any
        // target code can run. Keep the original heap representation and GC
        // edges; only this invocation's argument storage is on the stack.
        let small_bound = {
            let object = obj.borrow();
            match &object.call {
                Callable::Bound(bound) if bound.args.len() + args.len() <= 8 => {
                    let mut all = std::array::from_fn::<Value, 8, _>(|_| Value::Undefined);
                    let count = bound.args.len() + args.len();
                    for (slot, value) in all.iter_mut().zip(bound.args.iter().chain(args)) {
                        *slot = value.clone();
                    }
                    Some((bound.target.clone(), bound.this.clone(), all, count))
                }
                _ => None,
            }
        };
        if let Some((target, bound_this, all, count)) = small_bound {
            // Preserve the outer bound [[Call]]'s constructor/new.target reset,
            // including a bound arrow target. [[Construct]] uses its separate
            // path and retains its new.target substitution rules.
            let saved_ctor = self.flags.constructing;
            let saved_nt = self.new_target.clone();
            self.flags.constructing = false;
            self.new_target = Value::Undefined;
            let result = self.call(Value::Obj(target), bound_this, &all[..count]);
            self.flags.constructing = saved_ctor;
            self.new_target = saved_nt;
            return result;
        }
        let call = obj.borrow().call.clone();
        // A plain call is never constructing (only `new` sets the flag). Clearing it here keeps a
        // wrapper constructor invoked as a function — `Number(x)` — from boxing. `new.target` is
        // likewise cleared so a native constructor called *as a function* during an outer `new`
        // (e.g. `new F(){ Function('a','b') }`) doesn't inherit the outer new.target.
        let saved_ctor = self.flags.constructing;
        let saved_nt = self.new_target.clone();
        self.flags.constructing = false;
        // An arrow inherits the enclosing new.target lexically — don't clear it for one.
        if !matches!(&call, Callable::User(user) if user.func.is_arrow) {
            self.new_target = Value::Undefined;
        }
        let r = match call {
            Callable::None | Callable::Promise(_) | Callable::SplitView(_) => {
                Err(self.throw("TypeError", "value is not a function"))
            }
            #[cfg(feature = "intl")]
            Callable::Segments(_) | Callable::SegmentIterator(..) => {
                Err(self.throw("TypeError", "value is not a function"))
            }
            Callable::Native(_) | Callable::NativeData(_) => self
                .dispatch_native(&call, this, args)
                .map_err(Abrupt::Throw),
            Callable::User(user) => {
                // A class constructor cannot be [[Call]]ed. (Empty-map guard: this runs on every
                // single call, and most programs define no classes.)
                // (Not an early return: `constructing`/`new_target` are restored below.)
                if !self.class_info.is_empty()
                    && self.class_info.contains_key(&(Gc::as_ptr(&obj) as usize))
                {
                    let msg = uncallable_class(&obj);
                    Err(self.throw("TypeError", &msg))
                } else {
                    self.call_user(&user.func, user.env.clone(), this, args, false, &obj)
                }
            }
            Callable::Bound(bound) => {
                let mut all = bound.args.clone();
                all.extend_from_slice(args);
                self.call(Value::Obj(bound.target), bound.this, &all)
            }
            Callable::Resolver(cell, fulfil) => {
                self.call_promise_resolver(&cell, fulfil, args);
                Ok(Value::Undefined)
            }
            Callable::WrappedShadow(shadow) => {
                self.call_wrapped_shadow(shadow.realm, (*shadow.target).clone(), args)
            }
            Callable::WrappedCross(cross) => {
                let realm = cross.realm;
                let parent = cross.parent;
                let target = cross.target;
                if std::env::var("LUMEN_DBG").is_ok() {
                    eprintln!(
                        "DBG cross enter realm={realm} parent={parent:x} self={:p} tkind={}",
                        self as *const Interp,
                        match &*target {
                            Value::Obj(o) => match &o.borrow().call {
                                Callable::User(_) => "user",
                                Callable::WrappedShadow(_) => "wshadow",
                                Callable::WrappedCross(_) => "wcross",
                                Callable::Native(_) | Callable::NativeData(_) => "native",
                                _ => "other",
                            },
                            _ => "nonobj",
                        }
                    );
                }
                // SAFETY: the host Interp (engine root or a boxed sub-realm) is pinned in memory
                // while any of its sub-realm's objects — including this wrapper — exist, and it
                // is suspended (not mutably borrowed) whenever sub-realm code runs.
                let host: &mut Interp = unsafe { &mut *(parent as *mut Interp) };
                let mut out_args = Vec::with_capacity(args.len());
                for a in args {
                    if a.is_callable() {
                        match host.make_wrapped_shadow(realm, a.clone()) {
                            Ok(w) => out_args.push(w),
                            Err(_) => {
                                return Err(self.throw(
                                    "TypeError",
                                    "cannot wrap the callable argument for the host realm",
                                ))
                            }
                        }
                    } else if matches!(a, Value::Obj(_)) {
                        return Err(self.throw(
                            "TypeError",
                            "wrapped function arguments must be primitives or callables",
                        ));
                    } else {
                        out_args.push(a.clone());
                    }
                }
                match host.call(*target, Value::Undefined, &out_args) {
                    Ok(v) if !matches!(v, Value::Obj(_)) => Ok(v),
                    Ok(v) if v.is_callable() => Ok(self.make_wrapped_cross(realm, parent, v)),
                    Ok(_) => {
                        Err(self.throw("TypeError", "a wrapped function returned a non-primitive"))
                    }
                    Err(e) => {
                        if std::env::var("LUMEN_DBG").is_ok() {
                            eprintln!(
                                "DBG cross err: {:?}",
                                match &e {
                                    Abrupt::Throw(Value::Str(s)) => format!("str {s}"),
                                    Abrupt::Throw(Value::Obj(o)) => format!(
                                        "obj {:?}",
                                        o.borrow()
                                            .props
                                            .get("message")
                                            .map(|p| p.value())
                                            .and_then(|v| match v {
                                                Value::Str(s) => Some(s.to_string()),
                                                _ => None,
                                            })
                                    ),
                                    _ => "non-throw".to_string(),
                                }
                            );
                        }
                        Err(self.throw("TypeError", "a wrapped function threw in the host realm"))
                    }
                }
            }
            // Auto-accessor get/set: the receiver must *own* the private backing field (so a static
            // accessor reached through a subclass, which doesn't carry the slot, throws).
            Callable::AccessorGet(key) => self.accessor_load(&this, &key),
            Callable::AccessorSet(key) => self.accessor_store(
                &this,
                &key,
                args.first().cloned().unwrap_or(Value::Undefined),
            ),
            // Decorator `context.access` get/set: read/write a named property on the first argument.
            Callable::PropGet(key) => {
                let recv = args.first().cloned().unwrap_or(Value::Undefined);
                self.get_member(&recv, &key)
            }
            Callable::PropSet(key) => {
                let recv = args.first().cloned().unwrap_or(Value::Undefined);
                let val = args.get(1).cloned().unwrap_or(Value::Undefined);
                self.set_member(&recv, &key, val).map(|_| Value::Undefined)
            }
        };
        self.flags.constructing = saved_ctor;
        self.new_target = saved_nt;
        r
    }

    /// Read an auto-accessor's backing field off `this`, throwing if `this` lacks the slot.
    fn accessor_load(&mut self, this: &Value, key: &str) -> Result<Value, Abrupt> {
        match this {
            Value::Obj(o) if o.borrow().props.contains(key) => {
                Ok(o.borrow().props.get(key).map(|p| p.value()).unwrap())
            }
            _ => Err(self.throw(
                "TypeError",
                "cannot read auto-accessor backing field from an unrelated object",
            )),
        }
    }

    /// Write an auto-accessor's backing field on `this`, throwing if `this` lacks the slot.
    fn accessor_store(&mut self, this: &Value, key: &str, value: Value) -> Result<Value, Abrupt> {
        match this {
            Value::Obj(o) if o.borrow().props.contains(key) => {
                if let Some(p) = o.borrow_mut().props.get_mut(key) {
                    p.set_value(value);
                }
                Ok(Value::Undefined)
            }
            _ => Err(self.throw(
                "TypeError",
                "cannot write auto-accessor backing field on an unrelated object",
            )),
        }
    }

    /// Make a ShadowRealm wrapped function: a caller-realm callable around `target` in `realm`.
    /// CopyNameAndLength copies the target's `length` (a non-negative integer) and `name` (a string,
    /// else "") — a throwing `length`/`name` getter propagates.
    /// The namespace object of a loaded module (for ShadowRealm.importValue).
    pub(crate) fn module_namespace(&self, key: &str) -> Option<Value> {
        self.module_recs.get(key).map(|m| m.ns.clone())
    }

    /// Marshal an evaluate/importValue result out of the shadow realm `realm`.
    pub(crate) fn make_shadow_result(&mut self, realm: usize, v: Value) -> Result<Value, Abrupt> {
        self.marshal_from_shadow(realm, v)
    }

    /// Marshal one value crossing OUT of a shadow realm into this (host) realm.
    fn marshal_from_shadow(&mut self, realm: usize, v: Value) -> Result<Value, Abrupt> {
        if !matches!(v, Value::Obj(_)) {
            return Ok(v);
        }
        if v.is_callable() {
            return self.make_wrapped_shadow(realm, v);
        }
        Err(self.throw(
            "TypeError",
            "only primitives and callables may cross a ShadowRealm boundary",
        ))
    }

    pub(crate) fn make_wrapped_shadow(
        &mut self,
        realm: usize,
        target: Value,
    ) -> Result<Value, Abrupt> {
        let f = Object::new(Some(self.function_proto.clone()));
        f.borrow_mut().call = Callable::wrapped_shadow(realm, target.clone());
        // CopyNameAndLength: the Gets run in the realm that owns `target` (its proxy state
        // lives there); an abrupt Get is a TypeError of the calling realm.
        let bad = |i: &mut Interp| {
            i.throw(
                "TypeError",
                "wrapped function name/length are not accessible",
            )
        };
        let (length_r, name_r) = match self.shadow_realms.remove(&realm) {
            Some(mut sub) => {
                // HasOwnProperty first (its [[GetOwnProperty]] trap is observable and may throw).
                let l = match crate::builtins::has_own_property_trapped(&mut sub, &target, "length")
                {
                    Ok(true) => sub.get_member(&target, "length"),
                    Ok(false) => Ok(Value::Num(0.0)),
                    Err(e) => Err(Abrupt::Throw(e)),
                };
                let n = sub.get_member(&target, "name");
                self.shadow_realms.insert(realm, sub);
                (l, n)
            }
            None => (
                self.get_member(&target, "length"),
                self.get_member(&target, "name"),
            ),
        };
        let length = match length_r {
            Ok(Value::Num(n)) if n.is_finite() => n.trunc().max(0.0),
            Ok(Value::Num(n)) if n == f64::INFINITY => f64::INFINITY,
            Ok(_) => 0.0,
            Err(_) => return Err(bad(self)),
        };
        let name = match name_r {
            Ok(Value::Str(s)) => s.to_string(),
            Ok(_) => String::new(),
            Err(_) => return Err(bad(self)),
        };
        {
            let mut b = f.borrow_mut();
            b.props.insert(
                "length",
                Property::data(Value::Num(length), false, false, true),
            );
            b.props.insert(
                "name",
                Property::data(Value::from_string(name), false, false, true),
            );
        }
        Ok(Value::Obj(f))
    }

    /// Call a ShadowRealm wrapped function: marshal primitive args into the sub-realm, call `target`
    /// there, and marshal the primitive (or further-wrapped callable) result back.
    fn call_wrapped_shadow(
        &mut self,
        realm: usize,
        target: Value,
        args: &[Value],
    ) -> Result<Value, Abrupt> {
        // The sub-interpreter is used in place (Box targets are pinned), so re-entrant calls —
        // host code invoked from inside the realm calling back into it — work.
        let subptr = match self.shadow_realms.get_mut(&realm) {
            Some(b) => &mut **b as *mut Interp,
            None => return Err(self.throw("TypeError", "the ShadowRealm is no longer available")),
        };
        // SAFETY: pinned Box target; any aliasing re-entry is sequenced by the JS call stack.
        let sub: &mut Interp = unsafe { &mut *subptr };
        let parent_ptr = self as *mut Interp as usize;
        // Primitive arguments cross directly; callables wrap as sub-realm functions that
        // re-enter this realm; other objects throw.
        let mut inner_args = Vec::with_capacity(args.len());
        for a in args {
            if a.is_callable() {
                inner_args.push(sub.make_wrapped_cross(realm, parent_ptr, a.clone()));
            } else if matches!(a, Value::Obj(_)) {
                return Err(self.throw(
                    "TypeError",
                    "ShadowRealm wrapped function: arguments must be primitives or callables",
                ));
            } else {
                inner_args.push(a.clone());
            }
        }
        let result = {
            let r = sub.call(target, Value::Undefined, &inner_args);
            sub.drain_microtasks();
            r
        };
        match result {
            Ok(v) => self
                .marshal_from_shadow(realm, v)
                .map_err(|_| {
                    abrupt_value(
                        self.throw("TypeError", "a wrapped function returned a non-primitive"),
                    )
                })
                .map_err(Abrupt::Throw),
            Err(e) => {
                if std::env::var("LUMEN_DBG").is_ok() {
                    eprintln!(
                        "DBG cws err: {:?}",
                        match &e {
                            Abrupt::Throw(Value::Str(s)) => format!("str {s}"),
                            Abrupt::Throw(Value::Obj(o)) => format!(
                                "obj {:?} {:?}",
                                o.borrow().props.get("name").map(|p| p.value()).and_then(
                                    |v| match v {
                                        Value::Str(s) => Some(s.to_string()),
                                        _ => None,
                                    }
                                ),
                                o.borrow()
                                    .props
                                    .get("message")
                                    .map(|p| p.value())
                                    .and_then(|v| match v {
                                        Value::Str(s) => Some(s.to_string()),
                                        _ => None,
                                    })
                            ),
                            _ => "non-throw".to_string(),
                        }
                    );
                }
                Err(self.throw(
                    "TypeError",
                    "a wrapped function threw inside the ShadowRealm",
                ))
            }
        }
    }

    /// Create the sub-realm-side wrapper for a host callable.
    pub(crate) fn make_wrapped_cross(
        &mut self,
        realm: usize,
        parent: usize,
        target: Value,
    ) -> Value {
        let f = Object::new(Some(self.function_proto.clone()));
        f.borrow_mut().call = Callable::wrapped_cross(realm, parent, target);
        f.borrow_mut().props.insert(
            "length",
            Property::data(Value::Num(0.0), false, false, true),
        );
        f.borrow_mut()
            .props
            .insert("name", Property::data(Value::str(""), false, false, true));
        Value::Obj(f)
    }

    /// Build the `arguments` exotic object for an activation: indexed own props + configurable
    /// `length`, `@@iterator` = Array.prototype.values. An unmapped one (strict function OR
    /// non-simple parameter list) exposes `callee` as the %ThrowTypeError% poison accessor; a
    /// mapped one aliases still-mapped indices to the parameter bindings in `scope` (see
    /// `mapped_arguments`) and carries the function as `callee`.
    pub(crate) fn make_arguments_object(
        &mut self,
        func: &Rc<Function>,
        args: &[Value],
        scope: &Env,
        fn_obj: &Gc,
    ) -> Gc {
        self.make_arguments_object_in(func, args, Some(scope), fn_obj)
    }

    /// [`Interp::make_arguments_object`]; `scope: None` maps no index (a sloppy one still
    /// carries `callee`).
    fn make_arguments_object_in(
        &mut self,
        func: &Rc<Function>,
        args: &[Value],
        scope: Option<&Env>,
        fn_obj: &Gc,
    ) -> Gc {
        let simple_params = func
            .params
            .iter()
            .all(|p| !p.rest && p.default.is_none() && matches!(p.pattern, Pattern::Ident(_)));
        let unmapped = func.is_strict || !simple_params;
        const TPL_MAX: usize = 8;
        let props = if args.len() <= TPL_MAX {
            let k = 2 * args.len() + unmapped as usize;
            if self.args_tpls.len() <= k {
                self.args_tpls.resize_with(2 * TPL_MAX + 2, || None);
            }
            let realm = Gc::as_ptr(&self.array_proto) as usize;
            if self.args_tpls[k].as_ref().is_none_or(|t| t.2 != realm) {
                let holes = vec![Value::Undefined; args.len()];
                let mut p = self.arguments_props(&holes, unmapped, fn_obj);
                let slot = p.slot_of("callee").unwrap_or(usize::MAX);
                // The template must not keep the first activation's function alive.
                if let Some(c) = p.entry_at_mut(slot).filter(|c| !c.accessor()) {
                    c.set_value(Value::Undefined);
                }
                self.args_tpls[k] = Some((p, slot, realm));
            }
            let (tpl, slot, _) = self.args_tpls[k].as_ref().expect("template built above");
            let (mut p, slot) = (tpl.clone(), *slot);
            let mut ok = true;
            for (idx, v) in args.iter().enumerate() {
                ok &= p.set_index_value(idx as u32, v.clone()).is_ok();
            }
            if !unmapped {
                match p.entry_at_mut(slot) {
                    Some(c) if !c.accessor() => c.set_value(Value::Obj(fn_obj.clone())),
                    _ => ok = false,
                }
            }
            if ok {
                p
            } else {
                self.arguments_props(args, unmapped, fn_obj)
            }
        } else {
            self.arguments_props(args, unmapped, fn_obj)
        };
        let ao = Object::new_with_parts(
            Some(self.object_proto.clone()),
            props,
            crate::value::Exotic::Arguments,
        );
        if !unmapped {
            // Mapped: indices alias the parameter bindings (which live in `scope`). With
            // duplicate parameter names only the LAST occurrence is mapped — earlier indices
            // stay plain data properties holding the original argument values.
            let mut names: Vec<Option<String>> = func
                .params
                .iter()
                .take(args.len())
                .map(|p| match &p.pattern {
                    Pattern::Ident(n) => Some(n.clone()),
                    _ => None,
                })
                .collect();
            let mut seen: Vec<String> = Vec::new();
            for slot in names.iter_mut().rev() {
                if let Some(n) = slot {
                    if seen.contains(n) {
                        *slot = None;
                    } else {
                        seen.push(n.clone());
                    }
                }
            }
            let Some(scope) = scope else { return ao };
            if names.iter().any(Option::is_some) {
                self.gc_pin(&ao);
                self.mapped_arguments
                    .insert(Gc::as_ptr(&ao) as usize, (scope.clone(), names));
            }
        }
        ao
    }

    /// The own properties of an `arguments` object over `args` (see
    /// [`Interp::make_arguments_object_in`]): the indices, `length`, `@@iterator` and `callee`
    /// (the %ThrowTypeError% accessor pair when `unmapped`, else `fn_obj`).
    fn arguments_props(&self, args: &[Value], unmapped: bool, fn_obj: &Gc) -> crate::value::Props {
        let mut p = crate::value::Props::new();
        for (idx, v) in args.iter().enumerate() {
            p.insert(
                idx.to_string().as_str(),
                Property::data(v.clone(), true, true, true),
            );
        }
        p.insert(
            "length",
            Property::data(Value::Num(args.len() as f64), true, false, true),
        );
        if let Some(sym) = self.iterator_sym.clone() {
            let values = self
                .array_proto
                .borrow()
                .props
                .get("values")
                .map(|p| p.value());
            if let Some(v) = values {
                p.insert(Self::sym_key(&sym), Property::builtin(v));
            }
        }
        if unmapped {
            if let Some(tte) = self.extra_protos.get("%ThrowTypeError%").cloned() {
                p.insert(
                    "callee",
                    crate::value::Property::accessor_prop(
                        Some(Value::Obj(tte.clone())),
                        Some(Value::Obj(tte)),
                        false,
                        false,
                    ),
                );
            }
        } else {
            p.insert(
                "callee",
                crate::value::Property::data(Value::Obj(fn_obj.clone()), true, false, true),
            );
        }
        p
    }

    /// Materialize the dedicated arguments slot of a compiled parameterless function. The active
    /// [`FnFrame`] supplies the observable `callee` identity for both ordinary and activation-aware
    /// moved-frame entries.
    pub(crate) fn make_compiled_arguments_object(&mut self, args: &[Value], scope: &Env) -> Gc {
        let fn_obj = self
            .fn_frames
            .last()
            .expect("compiled arguments object requires an active function frame")
            .callee();
        let func = match &fn_obj.borrow().call {
            Callable::User(user) => user.func.clone(),
            _ => unreachable!("compiled arguments object belongs to a user function"),
        };
        self.make_arguments_object(&func, args, scope, &fn_obj)
    }

    /// [`Interp::make_compiled_arguments_object`] with no index mapped: a virtual `arguments`
    /// materialized (see `Chunk::virt_base`), whose parameters are never written.
    pub(crate) fn make_compiled_arguments_unaliased(&mut self, args: &[Value]) -> Gc {
        let fn_obj = self
            .fn_frames
            .last()
            .expect("compiled arguments object requires an active function frame")
            .callee();
        let func = match &fn_obj.borrow().call {
            Callable::User(user) => user.func.clone(),
            _ => unreachable!("compiled arguments object belongs to a user function"),
        };
        self.make_arguments_object_in(&func, args, None, &fn_obj)
    }

    /// OrdinaryCallBindThis for a compiled body, computed only when the body reads `this`. A
    /// construct's `this` is the fresh instance — bound directly, never coerced; a sloppy plain
    /// call boxes a primitive / substitutes the global for undefined/null.
    fn bind_compiled_this(
        &mut self,
        func: &Rc<Function>,
        chunk: &crate::bytecode::Chunk,
        this: Value,
        is_construct: bool,
    ) -> Value {
        self.bind_compiled_this_flags(func.is_strict, chunk, this, is_construct)
    }

    /// [`Self::bind_compiled_this`] given the callee's strictness directly.
    #[inline]
    pub(crate) fn bind_compiled_this_flags(
        &mut self,
        is_strict: bool,
        chunk: &crate::bytecode::Chunk,
        this: Value,
        is_construct: bool,
    ) -> Value {
        if !chunk.uses_this() {
            return Value::Undefined;
        }
        if is_strict || is_construct {
            return this;
        }
        match this {
            Value::Undefined | Value::Null => self.global_this_value(),
            other @ Value::Obj(_) => other,
            prim => crate::builtins::box_primitive_pub(self, prim),
        }
    }

    /// Run an already-compiled chunk on the bytecode VM, saving/restoring the per-body engine
    /// flags (`strict`, `tco_ok`, field-init / async-gen-body markers). Shared by the lean
    /// [`call_user_inner`] path and the [`call_compiled_fast`] shortcut so they can't diverge.
    /// `this_val` is already OrdinaryCallBindThis-bound; `new_target`/`constructing`/frame
    /// bookkeeping is the caller's job.
    fn run_compiled_chunk(
        &mut self,
        func: &Rc<Function>,
        chunk: &Rc<crate::bytecode::Chunk>,
        closure: &Env,
        this_val: Value,
        args: &[Value],
        is_construct: bool,
    ) -> Result<Value, Abrupt> {
        let saved_strict = std::mem::replace(&mut self.flags.strict, func.is_strict);
        let saved_tco = std::mem::replace(
            &mut self.flags.tco_ok,
            func.is_strict && !is_construct && crate::tail_calls_enabled(),
        );
        let saved_field_init = self.flags.in_field_init_code;
        let saved_agb = self.flags.in_async_gen_body;
        if !func.is_arrow {
            self.flags.in_field_init_code = false;
            self.flags.in_async_gen_body = false;
        }
        let r = crate::bytecode::run(self, chunk, closure, this_val, args);
        self.flags.strict = saved_strict;
        self.flags.tco_ok = saved_tco;
        self.flags.in_field_init_code = saved_field_init;
        self.flags.in_async_gen_body = saved_agb;
        r
    }

    pub(crate) fn call_user(
        &mut self,
        func: &Rc<Function>,
        closure: Env,
        this: Value,
        args: &[Value],
        is_construct: bool,
        fn_obj: &Gc,
    ) -> Result<Value, Abrupt> {
        if !cfg!(feature = "compiler") {
            return Err(self.throw(
                "Error",
                "interpreted functions are unavailable in the Aot profile",
            ));
        }
        let caller_site = std::mem::replace(&mut self.cur_site, frames::NO_SITE);
        crate::interpreter::FnFrame::push(&mut self.fn_frames, Gc::as_ptr(fn_obj) as usize, self.cur_coro, caller_site, func.is_strict, is_construct);
        #[cfg(feature = "profiler")]
        if self.call_trace.is_some() {
            self.trace_enter();
        }
        let r = self.with_script_entry(|i| {
            i.call_user_inner(func, closure, this, args, is_construct, fn_obj)
        });
        #[cfg(feature = "profiler")]
        if self.call_trace.is_some() {
            self.trace_exit(self.fn_frames.len());
        }
        if let Some(f) = self.fn_frames.pop() {
            self.cur_site = f.caller_site;
        }
        r
    }

    /// Slack tracking: the small final named-map size this constructor's instances reached
    /// (stored on the constructor's own map, see `Props::construct_capacity_hint`).
    #[inline]
    pub(crate) fn learned_construct_capacity(&self, constructor: &Gc) -> usize {
        constructor
            .try_borrow()
            .map_or(0, |c| c.props.construct_capacity_hint())
    }

    #[inline]
    pub(crate) fn observe_construct_capacity(&mut self, constructor: &Gc, instance: &Gc) {
        let observed = match instance.try_borrow_mut() {
            Ok(mut i) => {
                let observed = i.props.observed_instance_capacity();
                if observed != 0 {
                    i.props.trim_construct_slack();
                }
                observed
            }
            Err(_) => 0,
        };
        if observed == 0 {
            return;
        }
        if let Ok(c) = constructor.try_borrow() {
            c.props.note_construct_capacity(observed);
        }
    }

    fn call_user_inner(
        &mut self,
        func: &Rc<Function>,
        closure: Env,
        this: Value,
        args: &[Value],
        is_construct: bool,
        fn_obj: &Gc,
    ) -> Result<Value, Abrupt> {
        // A body the parser skipped is parsed here, on the first call; a SyntaxError in it
        // surfaces as a throw from that call rather than at load. An ahead-of-time body is
        // decoded only if the function does not run on its precompiled chunk (below).
        // A function with a compiled chunk does not need its AST: skipping the parse keeps a
        // released body released (the paths that do read it call `ensure_body` themselves).
        let has_chunk = !matches!(self.tier, crate::bytecode::Tier::Interp)
            && matches!(func.code.get(), Some(Some(_)));
        if !has_chunk && !func.body_is_aot_deferred() {
            if let Err(e) = func.ensure_body() {
                return Err(self.throw("SyntaxError", e.message));
            }
        }
        // A generator whose body compiles runs on a bytecode coroutine (`VmCoro`).
        if func.is_generator {
            if let Some(r) = self.call_compiled_generator(func, &closure, &this, args, fn_obj) {
                return r;
            }
        } else if func.is_async && !is_construct {
            // Likewise an async body: no activation scope, a coroutine seeded from `args`.
            if let Some(r) = self.call_compiled_async(func, &closure, &this, args, fn_obj) {
                return r;
            }
        }

        // Eligible synchronous bodies use compiled slots, with a real activation only when
        // capture analysis requires one. Compiler refusals retain the tree-walker fallback.
        // Plain and base-class constructor bodies qualify: run_constructor_on has already
        // initialized base-class instance elements, and the caller maps non-object returns to
        // the original this. Derived constructors keep the tree-walker's TDZ this binding,
        // super rebinding and special return validation. Class calls and construction shortcuts
        // remain guarded separately; compiling a body does not make a class ordinarily callable.
        // Legacy arguments reflection retains the existing compiled-frame limitations.
        if !matches!(self.tier, crate::bytecode::Tier::Interp)
            && !func.is_generator
            && !func.is_async
            // Closures under a `with` scope stay on the tree-walker (see `Scope::under_with`).
            && !closure.borrow().under_with()
        {
            // A derived class construct runs only a chunk compiled in derived mode (TDZ `this`,
            // super(), the derived return rule), and such a chunk runs nothing else.
            let derived_construct = is_construct && !self.constructor_body_can_compile(fn_obj);
            if func.code.get().is_none() {
                let n = func.calls.get().saturating_add(1);
                func.calls.set(n);
                // A body with a loop compiles on its first call: one call can run a million
                // iterations, so the call-count threshold would leave it on the tree-walker.
                if n > self.tier_threshold || func.scan_flags() & crate::ast::SCAN_HAS_LOOP != 0 {
                    let compiled = crate::bytecode::compile(func);
                    if compiled.is_none() && std::env::var_os("LUMEN_TIER_LOG").is_some() {
                        let head = func.source.head(70).unwrap_or_else(|| "<no source>".to_string());
                        eprintln!("[tier] bail: {}", head.replace('\n', " "));
                    }
                    if compiled.as_ref().is_some_and(|c| c.is_derived() == derived_construct) {
                        func.release_body();
                    }
                    let _ = func.code.set(compiled);
                }
            }
            if let Some(Some(chunk)) = func
                .code
                .get()
                .filter(|c| matches!(c, Some(c) if c.is_derived() == derived_construct))
            {
                let chunk = chunk.clone();
                let this_val = self.bind_compiled_this(func, &chunk, this, is_construct);
                // A construct consumes the pending new.target exactly like the slow path, so a
                // stale value can never be observed later; restored after the run.
                let saved_new_target = if is_construct {
                    Some(std::mem::replace(
                        &mut self.new_target,
                        std::mem::replace(&mut self.pending_new_target, Value::Undefined),
                    ))
                } else {
                    None
                };
                let r =
                    self.run_compiled_chunk(func, &chunk, &closure, this_val, args, is_construct);
                if let Some(nt) = saved_new_target {
                    self.new_target = nt;
                }
                return r;
            }
        }
        if let Err(e) = func.ensure_body() {
            return Err(self.throw("SyntaxError", e.message));
        }
        // Debug: `LUMEN_AST_HOT=1` reports functions whose bodies keep executing on the
        // tree-walker (each time the per-function call count crosses a power of ten).
        static AST_HOT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *AST_HOT.get_or_init(|| std::env::var_os("LUMEN_AST_HOT").is_some()) {
            let n = func.calls.get().saturating_add(1);
            func.calls.set(n);
            if n >= 1000 && (n == 1000 || n == 10_000 || n == 100_000 || n == 1_000_000) {
                let name = func.name.as_deref().unwrap_or("<anon>");
                let src = func.source.head(60).unwrap_or_default();
                eprintln!("[ast-hot] {name} ×{n}: {}", src.replace('\n', " "));
            }
        }
        // A function with parameter expressions (default values or destructuring with defaults) gets
        // a separate parameter Environment Record — not a variable environment — so its body's `var`
        // hoisting sits in a distinct scope below it (and a direct `eval` in a parameter default
        // cannot leak declarations into the body). Otherwise a single variable environment suffices.
        // A named function *expression*'s name binds immutably inside the function; a
        // *declaration*'s name already has a (mutable) binding in the enclosing scope, so it must
        // NOT get the self-reference (that would make `function f(){ f = 1 }` a silent no-op —
        // and an Annex B block function's binding may have been reassigned between calls).
        let self_ref_needed = func.is_fn_expr && func.name.is_some();
        // A named function expression's self-name binds in its own environment *outside* the
        // variable environment, so a body-level `var` of the same name creates a fresh binding
        // instead of aliasing the callee.
        let closure = if self_ref_needed {
            let selfref_env = new_scope(Some(closure));
            if let Some(name) = &func.name {
                selfref_env.borrow_mut().vars.insert(
                    name.clone(),
                    Binding {
                        value: Value::Obj(fn_obj.clone()),
                        mutable: false,
                        initialized: true,
                        import: false,
                        deletable: false,
                        // Non-strict immutable: reassignment is a silent no-op in sloppy code.
                        strict_immutable: false,
                    },
                );
            }
            selfref_env
        } else {
            closure
        };
        let has_param_exprs = params_have_expr(&func.params);
        let scope = if has_param_exprs {
            // Chain: callee base (variable env) → parameter env → body variable env. A direct `eval`
            // in a parameter default hoists its `var`s into the callee base, not the enclosing
            // scope, and its walk passes through the parameter env (where `arguments`/params live).
            let callee_base = new_var_scope(Some(closure));
            new_scope(Some(callee_base))
        } else {
            new_var_scope(Some(closure))
        };

        // `new.target`: an ordinary call clears it, a construct installs the pending target; an arrow
        // inherits the enclosing value. Saved and restored around the body.
        let saved_new_target = self.new_target.clone();
        let saved_field_init = self.flags.in_field_init_code;
        let saved_agb = self.flags.in_async_gen_body;
        if !func.is_arrow {
            self.new_target = if is_construct {
                std::mem::replace(&mut self.pending_new_target, Value::Undefined)
            } else {
                Value::Undefined
            };
            // An ordinary function body is not class-field-initializer code (an arrow inherits
            // that).
            self.flags.in_field_init_code = false;
        }
        // No function body — not even an arrow's — is an async generator's own body: its
        // `return <expr>` must not await (see `Stmt::Return`).
        self.flags.in_async_gen_body = false;

        if !func.is_arrow {
            let scan = func.scan_flags();
            // `new.target` resolves lexically (arrows and closures created here keep seeing this
            // function's value, even after it returns). Skipped when nothing in the activation
            // can name it — Expr::NewTarget peeks up the scope chain, so an unused binding here
            // would only shadow an (equally unread) outer one.
            if scan & crate::ast::SCAN_NEW_TARGET != 0 {
                scope.borrow_mut().vars.insert(
                    "%newtarget%".to_string(),
                    Binding {
                        value: self.new_target.clone(),
                        mutable: false,
                        strict_immutable: false,
                        initialized: true,
                        import: false,
                        deletable: false,
                    },
                );
            }
            // Class machinery and every [[Construct]] need the `this` binding regardless of the
            // body: a derived constructor's stays in TDZ until `super()` initializes it in place,
            // `super.x` resolves its receiver through it, and a constructor's non-object return
            // reads the *current* binding back out of the scope. Otherwise it exists only for
            // bodies that can name `this`.
            let is_class_fn = self.class_info.contains_key(&(Gc::as_ptr(fn_obj) as usize));
            let derived_tdz = is_construct
                && self
                    .class_info
                    .get(&(Gc::as_ptr(fn_obj) as usize))
                    .map(|ci| ci.derived)
                    .unwrap_or(false);
            if scan & crate::ast::SCAN_THIS != 0 || func.is_method || is_class_fn || is_construct {
                // Strict: pass through. Sloppy: undefined/null → global; primitive → box.
                let this_val = if func.is_strict || is_construct {
                    this
                } else {
                    match this {
                        Value::Undefined | Value::Null => self.global_this_value(),
                        other @ Value::Obj(_) => other,
                        // Sloppy mode: a primitive `this` is boxed to its wrapper (ToObject).
                        prim => crate::builtins::box_primitive_pub(self, prim),
                    }
                };
                scope.borrow_mut().vars.insert(
                    "this".to_string(),
                    Binding {
                        value: this_val,
                        mutable: false,
                        strict_immutable: true,
                        initialized: !derived_tdz,
                        import: false,
                        deletable: false,
                    },
                );
            }
            // The `arguments` exotic object is built only when the body (or a nested arrow, or a
            // possible direct eval) can name it. A legacy function records what a reflective
            // `fn.arguments` read needs once some source could perform one.
            if crate::bytecode::reflect::enabled() && crate::bytecode::reflect::is_legacy(func) {
                crate::bytecode::reflect::stash_tree(self, args, &scope);
            }
            if scan & crate::ast::SCAN_ARGUMENTS != 0 {
                let ao = self.make_arguments_object(func, args, &scope, fn_obj);
                scope.borrow_mut().vars.insert(
                    "arguments".to_string(),
                    Binding {
                        value: Value::Obj(ao),
                        mutable: true,
                        strict_immutable: false,
                        initialized: true,
                        import: false,
                        deletable: false,
                    },
                );
            }
            // Methods and class constructors may reference `super.x` — including from a direct
            // eval in a nested arrow, which resolves this marker lexically long after the call.
            if func.is_method || self.class_info.contains_key(&(Gc::as_ptr(fn_obj) as usize)) {
                scope.borrow_mut().vars.insert(
                    "%superpropok%".to_string(),
                    Binding::data(Value::Bool(true), false, true),
                );
            }
            // (A named function expression's self-name binds in its own environment, created
            // before the variable environment above.)
        }

        // Parameter binding may throw (a default initializer, a destructuring mismatch, or an
        // EvalDeclarationInstantiation conflict). For an ordinary async function this abrupt
        // completion rejects the returned promise rather than throwing synchronously; every other
        // kind of function (including async *generators*) throws synchronously.
        let bind_result = self.bind_params(&func.params, args, &scope);

        // With parameter expressions, the body runs in a fresh variable environment below the
        // parameter scope; a `var` sharing a parameter's name starts with that parameter's value.
        let body = if has_param_exprs {
            new_var_scope(Some(scope.clone()))
        } else {
            scope.clone()
        };
        let param_seed = if has_param_exprs {
            Some(scope.clone())
        } else {
            None
        };

        let saved_strict = self.flags.strict;
        self.flags.strict = func.is_strict;

        if func.is_async && !func.is_generator {
            if let Err(e) = bind_result {
                self.flags.strict = saved_strict;
                self.new_target = saved_new_target;
                self.flags.in_field_init_code = saved_field_init;
                self.flags.in_async_gen_body = saved_agb;
                let reason = abrupt_value(e);
                let promise = self.new_promise();
                self.reject_promise(&promise, reason);
                return Ok(promise);
            }
            let r = self.run_async(func, &body, param_seed, args);
            self.flags.strict = saved_strict;
            self.new_target = saved_new_target;
            self.flags.in_field_init_code = saved_field_init;
            self.flags.in_async_gen_body = saved_agb;
            return r;
        }

        if let Err(e) = bind_result {
            self.flags.strict = saved_strict;
            self.new_target = saved_new_target;
            self.flags.in_field_init_code = saved_field_init;
            self.flags.in_async_gen_body = saved_agb;
            return Err(e);
        }

        // Generators (sync and async) suspend at each yield on their own coroutine; see run_generator.
        if func.is_generator {
            // The generator object's [[Prototype]] comes from the function's own `.prototype`.
            let gen_proto = fn_obj.borrow().props.get("prototype").map(|p| p.value());
            let gen = self.run_generator(func, &body, param_seed, gen_proto);
            self.flags.strict = saved_strict;
            self.new_target = saved_new_target;
            self.flags.in_field_init_code = saved_field_init;
            self.flags.in_async_gen_body = saved_agb;
            return gen;
        }

        // Hoist `var`/function declarations into the function scope before executing the body.
        // (Only the formals block Annex B promotion: a block function named `arguments` is still
        // promoted — it reuses the arguments object's binding rather than creating one — so after
        // the block `arguments` is the function, per FunctionDeclarationInstantiation.)
        let param_names = param_bound_names(&func.params);
        self.hoist_fn_body(func, &body, &param_names);
        if let Some(ps) = &param_seed {
            self.seed_param_vars(ps, &body);
        }
        // Pre-declare body-level `let`/`const` in their temporal dead zone.
        let stmts = func.body();
        self.declare_block_lexicals(&stmts, &body, false);

        // The function body is a disposal boundary for its `using` declarations.
        let has_using = stmts.iter().any(crate::eval::stmt_declares_using);
        if has_using {
            self.using_stack.push(Vec::new());
        }
        // `return f(...)` is a proper tail call only in a strict, ordinary, non-constructor body.
        let saved_tco = std::mem::replace(
            &mut self.flags.tco_ok,
            func.is_strict
                && !func.is_generator
                && !func.is_async
                && !is_construct
                && crate::tail_calls_enabled(),
        );
        // (The bytecode tier intercepted eligible calls at the top of this function; anything
        // reaching here — construct calls, uncompilable bodies — runs on the tree-walker.)
        let mut result = Ok(Value::Undefined);
        for stmt in stmts.iter() {
            match self.exec_stmt(stmt, &body) {
                Ok(_) => {}
                Err(Abrupt::Return(v)) => {
                    result = Ok(v);
                    break;
                }
                Err(e) => {
                    result = Err(e);
                    break;
                }
            }
        }
        self.flags.tco_ok = saved_tco;
        if has_using {
            let frame = self.using_stack.pop().unwrap_or_default();
            result = self.dispose_frame(frame, result);
        }
        // A run-once body (a lazily loaded glue file's) is not needed again: release it now
        // rather than at a collection.
        if crate::bytecode::serialize::opens_run_once(&stmts) {
            func.release_body();
        }
        // [[Construct]]: a non-object return yields the *current* `this` binding — which a
        // derived constructor's super() may have rebound to a base constructor's returned object.
        // A derived constructor may only return an object or undefined (TypeError otherwise),
        // and its `this` must have been initialized by super() (ReferenceError otherwise); both
        // errors are created in the caller's realm (the callee context has conceptually popped).
        if is_construct && !func.is_arrow {
            let derived = self
                .class_info
                .get(&(Gc::as_ptr(fn_obj) as usize))
                .map(|c| c.derived)
                .unwrap_or(false);
            if let Ok(v) = &result {
                if !matches!(v, Value::Obj(_)) {
                    if derived && !matches!(v, Value::Undefined | Value::Empty) {
                        result = Err(self.throw_in_caller_realm(
                            "TypeError",
                            "a derived constructor may only return an object or undefined",
                        ));
                    } else {
                        let mut cur = Some(body.clone());
                        while let Some(scope) = cur {
                            let found = scope
                                .borrow()
                                .vars
                                .get("this")
                                .map(|b| (b.value.clone(), b.initialized));
                            if let Some((t, init)) = found {
                                result = if derived && !init {
                                    Err(self.throw_in_caller_realm(
                                        "ReferenceError",
                                        "derived constructor returned without calling super()",
                                    ))
                                } else {
                                    Ok(t)
                                };
                                break;
                            }
                            let parent = scope.borrow().parent.clone();
                            cur = parent;
                        }
                    }
                }
            }
        }
        self.flags.strict = saved_strict;
        self.new_target = saved_new_target;
        self.flags.in_field_init_code = saved_field_init;
        self.flags.in_async_gen_body = saved_agb;
        result
    }

    /// Start a generator: spawn its coroutine (parked until the first `next`) and return the
    /// generator object. The body runs lazily on its own thread, suspending at each `yield`.
    fn run_generator(
        &mut self,
        func: &Rc<Function>,
        scope: &Env,
        param_seed: Option<Env>,
        gen_proto: Option<Value>,
    ) -> Result<Value, Abrupt> {
        let func = func.clone();
        let frame_func = func.clone();
        let scope = scope.clone();
        let is_async = func.is_async;
        let body: Box<dyn FnOnce(&mut Interp) -> crate::coroutine::Suspend> = Box::new(move |i| {
            let saved_strict = i.flags.strict;
            i.flags.strict = func.is_strict;
            // A coroutine body runs outside `Interp::call`'s tail-call trampoline, so its top-level
            // `return f(...)` are never proper tail calls; force `tco_ok` off before each statement
            // (it can leak back to `true` across a `yield`/`await` resume) so a return here can't be
            // parked as a pending tail call that nothing runs. See the note in `run_async`.
            let saved_tco = std::mem::replace(&mut i.flags.tco_ok, false);
            let pn = param_bound_names(&func.params);
            let body = func.body();
            i.hoist(&body, &scope, &pn);
            if let Some(ps) = &param_seed {
                i.seed_param_vars(ps, &scope);
            }
            i.declare_block_lexicals(&body, &scope, false);
            crate::coroutine::set_async_gen(is_async);
            let saved_agb = std::mem::replace(&mut i.flags.in_async_gen_body, is_async);
            let has_using = body.iter().any(crate::eval::stmt_declares_using);
            if has_using {
                i.using_stack.push(Vec::new());
            }
            let mut result: Result<Value, Abrupt> = Ok(Value::Undefined);
            for stmt in body.iter() {
                i.flags.tco_ok = false;
                match i.exec_stmt(stmt, &scope) {
                    Ok(_) => {}
                    Err(e) => {
                        result = Err(e);
                        break;
                    }
                }
            }
            if has_using {
                let frame = i.using_stack.pop().unwrap_or_default();
                result = i.dispose_frame(frame, result);
            }
            let outcome = match result {
                Ok(_) => crate::coroutine::Suspend::Done(Value::Undefined),
                Err(Abrupt::Return(v)) => crate::coroutine::Suspend::Done(v),
                Err(Abrupt::Throw(e)) => crate::coroutine::Suspend::Throw(e),
                Err(_) => crate::coroutine::Suspend::Done(Value::Undefined),
            };
            i.flags.in_async_gen_body = saved_agb;
            i.flags.strict = saved_strict;
            i.flags.tco_ok = saved_tco;
            outcome
        });
        let ptr = self as *mut Interp;
        let mut coro =
            match crate::coroutine::spawn_coroutine(ptr, crate::coroutine::SendBody(body)) {
                Ok(c) => c,
                Err(_) => {
                    return Err(Abrupt::Throw(
                        self.make_error("Error", crate::coroutine::UNSUPPORTED_MSG),
                    ))
                }
            };
        coro.set_frame(self.resume_frame_for(&frame_func, false));
        let obj = self.make_generator(is_async, gen_proto);
        if let Value::Obj(o) = &obj {
            self.gc_pin(o);
            self.generators.insert(Gc::as_ptr(o) as usize, coro);
            if is_async {
                self.async_gens.insert(Gc::as_ptr(o) as usize);
            }
        }
        Ok(obj)
    }

    /// Start an async function: spawn its coroutine, return a promise that settles when the body
    /// finishes. Each `await` parks the coroutine; a microtask resumes it once the awaited value
    /// settles.
    /// The compiled chunk for an async function if it should run on the bytecode VM: the bytecode
    /// tier is on and the body has been called past the tier threshold and fits the VM subset.
    /// Mirrors the sync-call tiering in `call_inner`.
    fn async_vm_chunk(&self, func: &Rc<Function>) -> Option<Rc<crate::bytecode::Chunk>> {
        if matches!(self.tier, crate::bytecode::Tier::Interp) {
            return None;
        }
        if func.code.get().is_none() {
            let n = func.calls.get().saturating_add(1);
            func.calls.set(n);
            // Loop-bearing bodies compile on first call, like the sync path.
            if self.eager_coroutines || n > self.tier_threshold || func.scan_flags() & crate::ast::SCAN_HAS_LOOP != 0 {
                let compiled = crate::bytecode::compile(func);
                if compiled.is_some() {
                    func.release_body();
                }
                let _ = func.code.set(compiled);
            }
        }
        match func.code.get() {
            Some(Some(chunk)) => Some(chunk.clone()),
            _ => None,
        }
    }

    fn run_async(
        &mut self,
        func: &Rc<Function>,
        scope: &Env,
        param_seed: Option<Env>,
        args: &[Value],
    ) -> Result<Value, Abrupt> {
        // Fast path: an async body that compiles runs on the bytecode VM, suspending at each `await`
        // without an OS-thread coroutine (see `bytecode::VmCoro`). Params seed straight into slots
        // from `args`; the activation scope is only the root for free-name resolution.
        let mut coro = if let Some(chunk) = self.async_vm_chunk(func) {
            let this_val = if chunk.uses_this() {
                self.get_var("this", scope)?
            } else {
                Value::Undefined
            };
            crate::coroutine::Coroutine::Vm(crate::bytecode::VmCoro::new(
                self,
                chunk,
                scope.clone(),
                this_val,
                args,
            ))
        } else {
            self.spawn_async_thread(func, scope, param_seed)?
        };
        // Resumes after the first (which runs right here, inside the call) need the frame.
        coro.set_frame(self.resume_frame_for(func, true));
        let promise = self.new_promise();
        if let Value::Obj(o) = &promise {
            // The coroutine lives in the promise's slot (dropped with it). A thread coroutine
            // is pinned outright: dropping one mid-body strands its worker.
            if matches!(coro, crate::coroutine::Coroutine::Thread(_)) {
                self.gc_pin(o);
            }
        }
        self.park_async_coro(&promise, coro);
        self.drive_async(
            promise.clone(),
            crate::coroutine::Resume::Next(Value::Undefined),
        );
        Ok(promise)
    }

    /// The tree-walker fallback for an async body that did not compile: run it on a pooled OS-thread
    /// coroutine.
    fn spawn_async_thread(
        &mut self,
        func: &Rc<Function>,
        scope: &Env,
        param_seed: Option<Env>,
    ) -> Result<crate::coroutine::Coroutine, Abrupt> {
        let func = func.clone();
        let scope = scope.clone();
        let body: Box<dyn FnOnce(&mut Interp) -> crate::coroutine::Suspend> = Box::new(move |i| {
            let saved_strict = i.flags.strict;
            i.flags.strict = func.is_strict;
            // A coroutine body runs outside `Interp::call`'s tail-call trampoline, so none of its
            // top-level `return f(...)` are proper tail calls: parking one as a pending tail call
            // would leave nothing to run it and resolve the body to `undefined`. `tco_ok` can leak
            // back to `true` across an `await`/resume (it is ambient interpreter state), so force it
            // off before *each* statement rather than just once — a `return` reads `tco_ok` at its
            // very start, so this makes the body's own returns take the ordinary path.
            let saved_tco = std::mem::replace(&mut i.flags.tco_ok, false);
            let pn = param_bound_names(&func.params);
            let body = func.body();
            i.hoist(&body, &scope, &pn);
            if let Some(ps) = &param_seed {
                i.seed_param_vars(ps, &scope);
            }
            i.declare_block_lexicals(&body, &scope, false);
            let has_using = body.iter().any(crate::eval::stmt_declares_using);
            if has_using {
                i.using_stack.push(Vec::new());
            }
            let mut result: Result<Value, Abrupt> = Ok(Value::Undefined);
            for stmt in body.iter() {
                i.flags.tco_ok = false;
                match i.exec_stmt(stmt, &scope) {
                    Ok(_) => {}
                    Err(e) => {
                        result = Err(e);
                        break;
                    }
                }
            }
            if has_using {
                let frame = i.using_stack.pop().unwrap_or_default();
                result = i.dispose_frame(frame, result);
            }
            let outcome = match result {
                Ok(_) => crate::coroutine::Suspend::Done(Value::Undefined),
                Err(Abrupt::Return(v)) => crate::coroutine::Suspend::Done(v),
                Err(Abrupt::Throw(e)) => crate::coroutine::Suspend::Throw(e),
                Err(_) => crate::coroutine::Suspend::Done(Value::Undefined),
            };
            i.flags.strict = saved_strict;
            i.flags.tco_ok = saved_tco;
            outcome
        });
        let ptr = self as *mut Interp;
        match crate::coroutine::spawn_coroutine(ptr, crate::coroutine::SendBody(body)) {
            Ok(c) => Ok(c),
            Err(_) => Err(Abrupt::Throw(
                self.make_error("Error", crate::coroutine::UNSUPPORTED_MSG),
            )),
        }
    }

    /// Resume an async coroutine and react to how it parks: an `await` (Yield) attaches a microtask
    /// that re-drives it once the awaited value settles; completion settles the result promise.
    pub(crate) fn drive_async(&mut self, promise: Value, signal: crate::coroutine::Resume) {
        use crate::coroutine::Suspend;
        // Resumed as the root of a drained microtask job: an `await` whose resumption would be
        // the very next job may continue in place (see `await_direct`).
        let job_root = self.take_await_job_root();
        let mut coro = match Self::take_async_coro(&promise) {
            Some(c) => c,
            None => return,
        };
        let mut suspend = coro.resume(self, signal);
        if job_root {
            while let Suspend::Await(awaited) = &suspend {
                match self.await_direct(awaited) {
                    Some(signal) => suspend = coro.resume(self, signal),
                    None => break,
                }
            }
        }
        if self.terminating && !matches!(suspend, Suspend::Done(_)) {
            // It ends here, and its promise stays as it is: scripts do not learn of a stop.
            self.unpin_async_thread(&promise, &coro);
            return;
        }
        match suspend {
            Suspend::Await(awaited) => {
                // Still running: park it again. Await → PromiseResolve(%Promise%, value); its
                // abrupt (a poisoned `constructor` getter) throws at the `await` itself.
                Self::park_async_box(&promise, coro);
                if let Err(e) = self.await_subscribe(awaited, &promise) {
                    self.drive_async(promise, crate::coroutine::Resume::Throw(e));
                }
            }
            Suspend::Yield(v) => self.resolve_promise(&promise, v),
            Suspend::Done(v) => {
                self.unpin_async_thread(&promise, &coro);
                self.resolve_promise(&promise, v)
            }
            Suspend::Throw(e) => {
                self.unpin_async_thread(&promise, &coro);
                self.reject_promise(&promise, e)
            }
        }
    }

    /// Drive an async generator's coroutine, settling the `next()`/`return()`/`throw()` result
    /// promise `r` with `{value, done}`. An `await` parks the generator (the promise stays pending
    /// until a later `yield`/return); a `yield` fulfils the promise.
    pub(crate) fn drive_async_gen(
        &mut self,
        key: usize,
        r: Value,
        signal: crate::coroutine::Resume,
    ) {
        // A request while a step is in progress (running or awaiting) queues behind it.
        if self.async_gen_busy.contains(&key) {
            self.async_gen_queue
                .entry(key)
                .or_default()
                .push_back((r, signal));
            return;
        }
        self.async_gen_busy.insert(key);
        self.drive_async_gen_inner(key, r, signal);
    }

    /// The step just completed (resolved or rejected its promise): pump the next queued request,
    /// or clear the busy flag.
    pub(crate) fn finish_async_gen_step(&mut self, key: usize) {
        match self
            .async_gen_queue
            .get_mut(&key)
            .and_then(|q| q.pop_front())
        {
            Some((r, signal)) => self.drive_async_gen_inner(key, r, signal),
            None => {
                self.async_gen_busy.remove(&key);
            }
        }
    }

    pub(crate) fn drive_async_gen_inner(
        &mut self,
        key: usize,
        r: Value,
        signal: crate::coroutine::Resume,
    ) {
        use crate::coroutine::{Resume, Suspend};
        let mut coro = match self.generators.remove(&key) {
            Some(c) => c,
            None => {
                let res = self.iter_result_obj(Value::Undefined, true);
                self.resolve_promise(&r, res);
                return;
            }
        };
        if coro.done() {
            self.generators.insert(key, coro);
            match signal {
                Resume::Throw(e) => {
                    self.reject_promise(&r, e);
                    self.finish_async_gen_step(key);
                }
                // AsyncGeneratorAwaitReturn: the returned value is awaited before the request
                // promise settles with { value, done: true }.
                Resume::Return(v) => self.async_gen_await_return(key, r, v),
                Resume::Next(_) => {
                    let res = self.iter_result_obj(Value::Undefined, true);
                    self.resolve_promise(&r, res);
                    self.finish_async_gen_step(key);
                }
            }
            return;
        }
        // suspendedStart: a return() before the first next() awaits its value without ever
        // running the body.
        if !coro.started() {
            if let Resume::Return(v) = signal {
                self.generators.insert(key, coro);
                return self.async_gen_await_return(key, r, v);
            }
        }
        let suspend = coro.resume(self, signal);
        if self.terminating && !matches!(suspend, Suspend::Done(_)) {
            // As in `drive_async`. Further requests wait for this one.
            return;
        }
        self.generators.insert(key, coro);
        match suspend {
            Suspend::Yield(v) => {
                let res = self.iter_result_obj(v, false);
                self.resolve_promise(&r, res);
                self.finish_async_gen_step(key);
            }
            Suspend::Await(x) => {
                // Still mid-step: the reaction resumes via drive_async_gen_inner, keeping the
                // request queue intact.
                let px = match self.promise_resolve_checked(x) {
                    Ok(p) => p,
                    Err(e) => return self.drive_async_gen_inner(key, r, Resume::Throw(e)),
                };
                let on_f = self.make_async_gen_reaction(key, &r, true);
                let on_r = self.make_async_gen_reaction(key, &r, false);
                self.promise_then(&px, on_f, on_r);
            }
            Suspend::Done(v) => {
                let res = self.iter_result_obj(v, true);
                self.resolve_promise(&r, res);
                self.finish_async_gen_step(key);
            }
            Suspend::Throw(e) => {
                self.reject_promise(&r, e);
                self.finish_async_gen_step(key);
            }
        }
    }

    /// AsyncGeneratorAwaitReturn: await the `return()` value; fulfilment completes the generator
    /// and settles the request with `{ value: awaited, done: true }`, rejection rejects it.
    fn async_gen_await_return(&mut self, key: usize, r: Value, v: Value) {
        let px = match self.promise_resolve_checked(v) {
            Ok(p) => p,
            Err(e) => {
                self.reject_promise(&r, e);
                self.finish_async_gen_step(key);
                return;
            }
        };
        let on_f = self.make_async_gen_return_reaction(key, &r, true);
        let on_r = self.make_async_gen_return_reaction(key, &r, false);
        self.promise_then(&px, on_f, on_r);
    }

    fn make_async_gen_return_reaction(&mut self, key: usize, r: &Value, fulfil: bool) -> Value {
        let target = self.make_native(
            "",
            1,
            if fulfil {
                crate::builtins::async_gen_return_fulfil
            } else {
                crate::builtins::async_gen_return_reject
            },
        );
        let bound = Object::new(Some(self.function_proto.clone()));
        bound.borrow_mut().call =
            Callable::bound(target, r.clone(), vec![Value::Num(key as f64), r.clone()]);
        Value::Obj(bound)
    }

    /// A `{ value, done }` iterator-result object.
    pub(crate) fn iter_result_obj(&mut self, value: Value, done: bool) -> Value {
        crate::builtins::iter_result(self, value, done)
    }

    fn make_async_gen_reaction(&mut self, key: usize, r: &Value, fulfil: bool) -> Value {
        let target = self.make_native(
            "",
            1,
            if fulfil {
                crate::builtins::async_gen_react_fulfil
            } else {
                crate::builtins::async_gen_react_reject
            },
        );
        let bound = Object::new(Some(self.function_proto.clone()));
        // `args` carries the generator key (as a number marker) and the result promise.
        bound.borrow_mut().call =
            Callable::bound(target, r.clone(), vec![Value::Num(key as f64), r.clone()]);
        Value::Obj(bound)
    }

    /// PromiseResolve with the observable `Get(x, "constructor")` on a native promise — a
    /// poisoned getter surfaces as the returned error.
    pub(crate) fn promise_resolve_checked(&mut self, v: Value) -> Result<Value, Value> {
        if let Value::Obj(o) = &v {
            if crate::eval::promise_fast::is_promise_obj(o) {
                // An inherited data `constructor` reads without running anything.
                if self.promise_ctor_get_is_silent(o) {
                    return Ok(v);
                }

                // PromiseResolve(%Promise%, v): v itself only when SameValue(v.constructor,
                // %Promise%); otherwise a new promise resolved with v.
                match self.get_member(&v, "constructor") {
                    Ok(Value::Obj(c)) if matches!(self.promise_intr(), Some(i) if Gc::ptr_eq(&c, &i.ctor)) => {
                        return Ok(v)
                    }
                    Ok(_) => {}
                    Err(Abrupt::Throw(e)) => return Err(e),
                    Err(_) => return Err(Value::Undefined),
                }
            }
        }
        let p = self.new_promise();
        self.resolve_promise(&p, v);
        Ok(p)
    }

    fn bind_params(&mut self, params: &[Param], args: &[Value], scope: &Env) -> Result<(), Abrupt> {
        // With parameter expressions, every parameter's binding is created (uninitialized) up front,
        // so a default initializer naming a later parameter is a temporal-dead-zone reference and a
        // direct `eval` observes the parameter bindings (matching FunctionDeclarationInstantiation).
        if params_have_expr(params) {
            let mut names = Vec::new();
            for p in params {
                pattern_idents(&p.pattern, &mut names);
            }
            for name in names {
                scope
                    .borrow_mut()
                    .vars
                    .insert(name, Binding::data(Value::Undefined, true, false));
            }
        }
        for (i, p) in params.iter().enumerate() {
            let value = if p.rest {
                let rest: Vec<Value> = args.iter().skip(i).cloned().collect();
                self.make_array(rest)
            } else {
                let mut v = args.get(i).cloned().unwrap_or(Value::Undefined);
                if matches!(v, Value::Undefined) {
                    if let Some(d) = &p.default {
                        v = self.eval(d, scope)?;
                        if let (crate::ast::Pattern::Ident(n), true) =
                            (&p.pattern, crate::eval::is_anonymous_fn(d))
                        {
                            self.set_fn_name(&v, n);
                        }
                    }
                }
                v
            };
            self.bind_pattern(&p.pattern, value, scope, BindMode::Lexical(false))?;
            if p.rest {
                break;
            }
        }
        Ok(())
    }

    /// When a function has parameter expressions, a body `var` sharing a parameter's name starts
    /// with that parameter's value (FunctionDeclarationInstantiation step for the separate variable
    /// environment). `hoist` has just created the body's `var` bindings as `undefined`; fill in the
    /// initial value from the parameter scope for names it declares.
    fn seed_param_vars(&self, param_scope: &Env, body_scope: &Env) {
        let names: Vec<String> = body_scope
            .borrow()
            .vars
            .keys()
            .map(|k| k.to_string())
            .collect();
        for name in names {
            if name == "this" {
                continue;
            }
            let seeded = param_scope
                .borrow()
                .vars
                .get(name.as_str())
                .filter(|b| b.initialized)
                .map(|b| b.value.clone());
            if let Some(v) = seeded {
                let mut bs = body_scope.borrow_mut();
                if let Some(b) = bs.vars.get_mut(&name) {
                    // Only a plain `var` slot (still `undefined`) inherits the parameter value; a
                    // function declaration keeps its function object.
                    if matches!(b.value, Value::Undefined) {
                        b.value = v;
                    }
                }
            }
        }
    }

    pub fn construct(&mut self, callee: Value, args: &[Value]) -> Result<Value, Abrupt> {
        let nt = callee.clone();
        self.construct_nt(callee, args, nt)
    }

    /// Like `construct`, but with an explicit `new.target` (for `Reflect.construct`'s third argument
    /// and a proxy's `[[Construct]]` forwarding, where new.target differs from the callee).
    pub(crate) fn construct_nt(
        &mut self,
        callee: Value,
        args: &[Value],
        new_target: Value,
    ) -> Result<Value, Abrupt> {
        self.depth += 1;
        if self.depth > self.max_depth || self.stack_guard() {
            self.depth -= 1;
            return Err(self.throw("RangeError", "Maximum call stack size exceeded"));
        }
        let r = self.construct_inner(callee, args, new_target);
        self.depth -= 1;
        r
    }

    fn construct_inner(
        &mut self,
        callee: Value,
        args: &[Value],
        new_target: Value,
    ) -> Result<Value, Abrupt> {
        // IsConstructor is checked in the *caller's* realm, before any realm swap — the
        // TypeError for `new nonCtor` belongs to the code doing the `new`.
        if !matches!(&callee, Value::Obj(_)) || !self.value_is_constructor(&callee) {
            return Err(self.throw(
                "TypeError",
                format!("{} is not a constructor", type_name(&callee)),
            ));
        }
        // A cross-realm constructor runs with its own realm's intrinsics active. The caller's
        // realm is remembered for the [[Construct]] errors thrown after the callee context pops.
        if self.multi_realm() {
            if let Value::Obj(o) = &callee {
                if !self.proxies.contains_key(&(Gc::as_ptr(o) as usize)) {
                    if let Some(gptr) = self.callee_realm_global(o) {
                        let saved = self.snapshot_realm();
                        let target = self.realms[&gptr].snapshot_clone();
                        self.restore_realm(&target);
                        let saved_ccr = self.ctor_caller_realm.replace(saved.snapshot_clone());
                        let r = self.construct_dispatch(callee, args, new_target);
                        self.ctor_caller_realm = saved_ccr;
                        self.restore_realm(&saved);
                        return r;
                    }
                }
            }
            let saved_ccr = self.ctor_caller_realm.take();
            let r = self.construct_dispatch(callee, args, new_target);
            self.ctor_caller_realm = saved_ccr;
            return r;
        }
        self.construct_dispatch(callee, args, new_target)
    }

    fn construct_dispatch(
        &mut self,
        callee: Value,
        args: &[Value],
        new_target: Value,
    ) -> Result<Value, Abrupt> {
        let obj = match &callee {
            Value::Obj(o) => o.clone(),
            _ => return Err(self.throw("TypeError", "value is not a constructor")),
        };
        // Proxy with a `construct` trap (or forward to the target).
        if !self.proxies.is_empty() {
            if let Some((target, handler)) = self.proxies.get(&(Gc::as_ptr(&obj) as usize)).cloned()
            {
                let trap = self.proxy_trap(&handler, "construct")?;
                if matches!(trap, Value::Undefined | Value::Null) {
                    // Forward to the target's [[Construct]] with the original new.target.
                    return self.construct_inner(target, args, new_target);
                }
                if !trap.is_callable() {
                    return Err(self.throw("TypeError", "proxy 'construct' trap is not callable"));
                }
                let arr = self.make_array(args.to_vec());
                let result = self.call(trap, handler, &[target, arr, new_target.clone()])?;
                // [[Construct]] invariant: the trap must return an Object.
                if !matches!(result, Value::Obj(_)) {
                    return Err(
                        self.throw("TypeError", "proxy construct trap returned a non-object")
                    );
                }
                return Ok(result);
            }
        }
        let call = obj.borrow().call.clone();
        match call {
            Callable::Native(_) | Callable::NativeData(_) => {
                // A native non-constructor (a method, global function, Math fn) has no own
                // `prototype` property; only real built-in constructors do. Reject `new` on the rest.
                let constructable =
                    obj.borrow().is_constructor || obj.borrow().props.contains("prototype");

                if !constructable {
                    return Err(self.throw("TypeError", "function is not a constructor"));
                }
                // Built-in constructors build and return their own object. The `constructing` flag
                // lets wrapper constructors (Number/String/...) distinguish `new X()` from `X()`.
                // `new_target` is exposed so a native constructor can derive the instance prototype
                // from it (OrdinaryCreateFromConstructor / subclassing / Reflect.construct).
                let saved = self.flags.constructing;
                let saved_nt = self.new_target.clone();
                self.flags.constructing = true;
                self.new_target = new_target;
                let r = self
                    .dispatch_native(&call, Value::Undefined, args)
                    .map_err(Abrupt::Throw);
                self.flags.constructing = saved;
                self.new_target = saved_nt;
                r
            }
            Callable::User(user) => {
                // A constructor template (no code runs), else a compiled class body as a frame.
                if let Some(r) = crate::bytecode::ctor_plan::construct_with_plan(
                    self,
                    &callee,
                    &new_target,
                    args,
                ) {
                    return r;
                }
                if let Some(r) =
                    crate::bytecode::class_fields::construct_class(self, &callee, &new_target, args)
                {
                    return r;
                }
                // Arrows, concise methods, getters/setters, generators and async functions have no
                // [[Construct]].
                if user.func.is_arrow
                    || user.func.is_method
                    || user.func.is_generator
                    || user.func.is_async
                {
                    return Err(self.throw("TypeError", "this function is not a constructor"));
                }
                let ctor_key = Gc::as_ptr(&obj) as usize;
                let derived = self
                    .class_info
                    .get(&ctor_key)
                    .is_some_and(|info| info.derived);
                // Derived constructors bind the object returned by super(). Their
                // uninitialized receiver must not observe new.target.prototype before
                // the base constructor has performed its own validation.
                // OrdinaryCreateFromConstructor: a base instance's prototype comes from
                // new.target; a non-object `prototype` falls back to new.target's realm's
                // %Object.prototype% (GetFunctionRealm).
                let proto = if derived {
                    None
                } else {
                    match self.get_member(&new_target, "prototype")? {
                        Value::Obj(p) => Some(p),
                        _ => {
                            let realm = match &new_target {
                                Value::Obj(nt) => self.get_function_realm_global(nt)?,
                                _ => None,
                            };
                            realm
                                .and_then(|g| self.realms.get(&g).map(|rs| rs.object_proto.clone()))
                                .or_else(|| Some(self.object_proto.clone()))
                        }
                    }
                };
                let learned_capacity = if derived {
                    0
                } else {
                    self.learned_construct_capacity(&obj)
                };
                let this = Object::new_with_capacity(proto, learned_capacity);
                let this_val = Value::Obj(this.clone());
                self.pending_new_target = new_target.clone();
                // Class constructors run field initializers (and, when derived, defer `this` setup
                // to `super()`); plain function constructors just run their body.
                let ret = if self.class_info.contains_key(&ctor_key) {
                    self.run_constructor_on(&callee, &this_val, args)?
                } else {
                    self.call_user(
                        &user.func,
                        user.env.clone(),
                        this_val.clone(),
                        args,
                        true,
                        &obj,
                    )?
                };
                // A forwarding constructor's own body may contain no direct field stores. Record
                // the small final named-map size after a successful call so its next instance has
                // spare capacity for the property-creation caches. The hint changes only
                // allocation size; all writes still perform their normal live semantic guards.
                let observed = if derived {
                    ret.as_obj().unwrap_or(&this)
                } else {
                    &this
                };
                self.observe_construct_capacity(&obj, observed);
                // A constructor explicitly returning an object overrides the instance;
                // derived-constructor return/`this` validation already happened in call_user.
                Ok(match ret {
                    Value::Obj(_) => ret,
                    _ => this_val,
                })
            }
            Callable::Bound(bound) => {
                let mut all = bound.args.clone();
                all.extend_from_slice(args);
                // BoundFunction [[Construct]]: if new.target is the bound function itself, use the
                // bound target as new.target instead.
                let nt = if self.strict_equals(&new_target, &callee) {
                    Value::Obj(bound.target.clone())
                } else {
                    new_target
                };
                self.construct_nt(Value::Obj(bound.target), &all, nt)
            }
            Callable::None
            | Callable::Promise(_)
            | Callable::SplitView(_)
            | Callable::Resolver(..)
            | Callable::WrappedShadow(_)
            | Callable::WrappedCross(_)
            | Callable::AccessorGet(_)
            | Callable::AccessorSet(_)
            | Callable::PropGet(_)
            | Callable::PropSet(_) => Err(self.throw("TypeError", "value is not a constructor")),
            #[cfg(feature = "intl")]
            Callable::Segments(_) | Callable::SegmentIterator(..) => {
                Err(self.throw("TypeError", "value is not a constructor"))
            }
        }
    }

    // ----- program / statement execution ------------------------------------------------------

    pub(crate) fn run_program(&mut self, body: &[Stmt]) -> Result<Value, Value> {
        if !cfg!(feature = "compiler") {
            return Err(self.make_error("Error", "AST execution is unavailable in the Aot profile"));
        }
        // GlobalDeclarationInstantiation early checks, before any binding is created. A probe
        // hoist into a throwaway scope yields this script's VarDeclaredNames.
        let probe = new_scope(None);
        let hoist_ops = collect_hoist_ops(body, self.flags.strict, &[]);
        self.apply_hoist_ops(&hoist_ops, &probe);
        // In hoisting order: the probe's map iterates in (seeded) hash order.
        let var_names = hoisted_names(&hoist_ops);
        let mut lex_names: Vec<String> = Vec::new();
        for s in body {
            match unwrap_export(s) {
                Stmt::VarDecl {
                    kind:
                        crate::ast::DeclKind::Let
                        | crate::ast::DeclKind::Const
                        | crate::ast::DeclKind::Using
                        | crate::ast::DeclKind::AwaitUsing,
                    decls,
                } => {
                    for (pat, _) in decls {
                        pattern_idents(pat, &mut lex_names);
                    }
                }
                Stmt::ClassDecl(c) => lex_names.extend(c.name.clone()),
                _ => {}
            }
        }
        for n in &lex_names {
            // HasVarDeclaration / HasLexicalDeclaration / HasRestrictedGlobalProperty.
            let restricted = self.global_own_attrs(n)?.is_some_and(|a| !a.0);
            if self.global_env.borrow().vars.contains_key(n.as_str())
                || self.global_var_names.contains(n)
                || restricted
            {
                return Err(self.make_error(
                    "SyntaxError",
                    format!("Identifier '{n}' has already been declared"),
                ));
            }
        }
        let extensible = if self.global_proxy.is_some() {
            self.vm_global_extensible().map_err(abrupt_value)?
        } else {
            self.global.borrow().extensible
        };
        for name in &var_names {
            let is_func = probe
                .borrow()
                .vars
                .get(name)
                .is_some_and(|b| !matches!(b.value, Value::Undefined));
            if self.global_env.borrow().vars.contains_key(name) {
                return Err(self.make_error(
                    "SyntaxError",
                    format!("Identifier '{name}' has already been declared"),
                ));
            }
            let existing = self.global_own_attrs(name)?;
            if is_func {
                // CanDeclareGlobalFunction.
                let ok = match existing {
                    Some((true, ..)) => true,
                    Some((false, accessor, writable, enumerable)) => {
                        !accessor && writable && enumerable
                    }
                    None => extensible,
                };
                if !ok {
                    return Err(self.make_error(
                        "TypeError",
                        format!("cannot declare global function '{name}'"),
                    ));
                }
            } else if existing.is_none() && !extensible {
                // CanDeclareGlobalVar.
                return Err(self.make_error(
                    "TypeError",
                    format!("cannot declare global variable '{name}'"),
                ));
            }
        }
        let new_vars = var_names;
        self.global_var_names.extend(new_vars.iter().cloned());
        self.hoist(body, &self.global_env.clone(), &[]);
        if self.global_proxy.is_some() {
            self.vm_bind_global_vars(new_vars)?;
            return self.run_program_body(body);
        }
        // The global Environment Record is object-backed: this script's `var`/`function` bindings
        // (which `hoist` just placed in `global_env`) become properties of the global object, so
        // they are visible as `globalThis.<name>` and writes stay in sync. Only the probe-computed
        // names move — lexical bindings from earlier scripts stay in the environment.
        for name in new_vars {
            let Some(binding) = self.global_env.borrow_mut().vars.remove(&name) else {
                continue;
            };
            let existing = self
                .global
                .borrow()
                .props
                .get(name.as_str())
                .map(|p| (p.writable(), p.configurable()));
            let is_func = !matches!(binding.value, Value::Undefined);
            match existing {
                None => {
                    self.global.borrow_mut().props.insert(
                        name.as_str(),
                        Property::data(binding.value, true, true, false),
                    );
                }
                // CreateGlobalFunctionBinding: a configurable property is fully redefined; a
                // non-configurable one (already validated writable) just takes the new value.
                Some((_, true)) if is_func => {
                    self.global.borrow_mut().props.insert(
                        name.as_str(),
                        Property::data(binding.value, true, true, false),
                    );
                }
                Some((true, _)) if is_func => {
                    if let Some(p) = self.global.borrow_mut().props.get_mut(&name) {
                        p.set_value(binding.value);
                    }
                }
                _ => {}
            }
        }
        self.run_program_body(body)
    }

    /// The `(configurable, accessor, writable, enumerable)` attributes of the global object's
    /// own property `name` (through a `vm` context's global proxy when one is active).
    fn global_own_attrs(&mut self, name: &str) -> Result<Option<(bool, bool, bool, bool)>, Value> {
        let attrs = |p: &Property| (p.configurable(), p.accessor(), p.writable(), p.enumerable());
        if self.global_proxy.is_some() {
            return Ok(self
                .vm_global_own(name)
                .map_err(abrupt_value)?
                .as_ref()
                .map(attrs));
        }
        Ok(self.global.borrow().props.get(name).map(|p| attrs(&p)))
    }

    /// CreateGlobalFunctionBinding / CreateGlobalVarBinding for a script run in a `vm`
    /// context: the hoisted bindings move to the global proxy (and so to the sandbox).
    fn vm_bind_global_vars(&mut self, names: Vec<String>) -> Result<(), Value> {
        for name in names {
            let Some(binding) = self.global_env.borrow_mut().vars.remove(&name) else {
                continue;
            };
            let existing = self.global_own_attrs(&name)?;
            if matches!(binding.value, Value::Undefined) {
                if existing.is_none() {
                    self.vm_global_define(&name, Some(Value::Undefined), Some((true, true, false)))
                        .map_err(abrupt_value)?;
                }
                continue;
            }
            let attrs = match existing {
                None | Some((true, ..)) => Some((true, true, false)),
                Some(_) => None,
            };
            self.vm_global_define(&name, Some(binding.value.clone()), attrs)
                .map_err(abrupt_value)?;
            let g = Value::Obj(self.name_global().clone());
            self.set_member_recv(&g, &name, binding.value, g.clone())
                .map_err(abrupt_value)?;
        }
        Ok(())
    }

    fn run_program_body(&mut self, body: &[Stmt]) -> Result<Value, Value> {
        // Top-level `let`/`const` are pre-declared in their temporal dead zone.
        self.declare_block_lexicals(body, &self.global_env.clone(), false);
        let env = self.global_env.clone();
        let mut last = Value::Undefined;
        for (at, stmt) in body.iter().enumerate() {
            #[cfg(feature = "compiler")]
            let compiled = self.run_script_loop(body, at, &env).map(|done| done.map(|()| Value::Empty));
            #[cfg(not(feature = "compiler"))]
            let compiled = None;
            let _ = at;
            match compiled.unwrap_or_else(|| self.exec_stmt(stmt, &env)) {
                Ok(v) => {
                    if !matches!(v, Value::Empty) {
                        last = v;
                    }
                }
                Err(Abrupt::Throw(v)) => return Err(v),
                Err(_) => return Ok(last), // stray break/continue/return at top level: stop
            }
        }
        Ok(last)
    }

    /// Hoist `var` and function declarations into `scope`. `let`/`const` get TDZ bindings created
    /// at block entry instead (see [`Self::exec_block`]). `param_blocked` carries the formal
    /// parameter names for *function code* — per B.3.3.1 they block the Annex B var-promotion of
    /// same-named block functions (eval and global code pass none; B.3.3.2/3 have no such clause).
    pub(crate) fn hoist(&mut self, stmts: &[Stmt], scope: &Env, param_blocked: &[String]) {
        let ops = collect_hoist_ops(stmts, self.flags.strict, param_blocked);
        self.apply_hoist_ops(&ops, scope);
    }

    /// [`Self::hoist`] for a function body, with the hoisting plan cached on the [`Function`]
    /// (the body and parameter names never change, so the plan is computed once per function).
    pub(crate) fn hoist_fn_body(
        &mut self,
        func: &Rc<Function>,
        scope: &Env,
        param_blocked: &[String],
    ) {
        let strict = self.flags.strict;
        let cached = func.hoist.borrow().clone();
        let cached = match cached {
            Some(c) => c,
            None => {
                let c = (
                    strict,
                    Rc::new(collect_hoist_ops(&func.body(), strict, param_blocked)),
                );
                *func.hoist.borrow_mut() = Some(c.clone());
                c
            }
        };
        if cached.0 == strict {
            self.apply_hoist_ops(&cached.1, scope);
        } else {
            // Strictness differs from the cached computation (shouldn't happen — a function's
            // strictness is fixed at parse) — fall back to an uncached walk.
            let ops = collect_hoist_ops(&func.body(), strict, param_blocked);
            self.apply_hoist_ops(&ops, scope);
        }
    }

    /// Replay a hoisting plan against `scope` (see [`HoistOp`] for the op semantics).
    pub(crate) fn apply_hoist_ops(&mut self, ops: &[HoistOp], scope: &Env) {
        for op in ops {
            match op {
                HoistOp::Var(name) => {
                    if !scope.borrow().vars.contains_key(name.as_str()) {
                        scope
                            .borrow_mut()
                            .vars
                            .insert(name.clone(), undef_var_binding());
                    }
                }
                HoistOp::Fn(name, func) => {
                    let f = self.make_function(func.clone(), scope.clone());
                    if name == "*default*" {
                        self.set_fn_name(&f, "default");
                    }
                    scope.borrow_mut().vars.insert(
                        name.clone(),
                        Binding {
                            value: f,
                            mutable: true,
                            strict_immutable: false,
                            initialized: true,
                            import: false,
                            deletable: false,
                        },
                    );
                }
                HoistOp::AnnexB(name, func) => {
                    if !scope.borrow().vars.contains_key(name.as_str()) {
                        scope
                            .borrow_mut()
                            .vars
                            .insert(name.clone(), undef_var_binding());
                    }
                    self.annexb_fn_sync
                        .insert(Rc::as_ptr(func) as usize, func.clone());
                }
            }
        }
    }
}

/// The slice of a [`Property`] a prototype-chain read needs — cloned out instead of the whole
/// Property so hot data reads pay for one Rc bump, not three.
struct PropRead {
    accessor: bool,
    get: Option<Value>,
    value: Value,
}

/// The undefined, mutable, function-scoped binding hoisting creates for a `var` name.
fn undef_var_binding() -> Binding {
    Binding {
        value: Value::Undefined,
        mutable: true,
        strict_immutable: false,
        initialized: true,
        import: false,
        deletable: false,
    }
}

/// The names a hoisting plan binds, in the order it first binds them.
pub(crate) fn hoisted_names(ops: &[HoistOp]) -> Vec<String> {
    let mut seen = crate::fasthash::FastSet::default();
    ops.iter()
        .filter_map(|op| {
            let (HoistOp::Var(name)
            | HoistOp::Fn(name, _)
            | HoistOp::AnnexB(name, _)) = op;
            seen.insert(name.as_str()).then(|| name.clone())
        })
        .collect()
}

/// Build the hoisting plan for a statement list: `var` names in traversal order, then function
/// declarations in source order, then (sloppy mode) Annex B block-function promotions. Pure — the
/// plan for a function body is cached on its [`Function`] and replayed each call.
pub(crate) fn collect_hoist_ops(
    stmts: &[Stmt],
    strict: bool,
    param_blocked: &[String],
) -> Vec<HoistOp> {
    let mut out = Vec::new();
    for stmt in stmts {
        collect_hoist_stmt(stmt, &mut out);
    }
    // Function declarations are also initialised eagerly (in source order, after var names). An
    // anonymous `export default function(){}` is a HoistableDeclaration too, bound to
    // `*default*`. Annex B: labels over a top-level function declaration are transparent.
    for stmt in stmts {
        let mut inner = unwrap_export(stmt);
        while let (false, Stmt::Labeled { body, .. }) = (strict, inner) {
            inner = body;
        }
        if let Stmt::FuncDecl(func) = inner {
            let name = match &func.name {
                Some(n) => n.clone(),
                None if matches!(stmt, Stmt::ExportDefault(_)) => "*default*".to_string(),
                None => continue,
            };
            out.push(HoistOp::Fn(name, func.clone()));
        }
    }
    // Annex B.3.3: in sloppy mode, a function declared inside a block (or an if/label
    // substatement position) also gets a `var`-style binding in the enclosing function/global
    // scope — initialized to undefined, synced with the block binding when the declaration is
    // evaluated — unless a lexical declaration between here and the block makes the equivalent
    // `var` an early error.
    if !strict {
        let mut blocked: Vec<String> = block_lexical_names(stmts);
        blocked.extend(param_blocked.iter().cloned());
        for stmt in stmts {
            collect_annexb_funcs(stmt, false, &mut blocked, &mut out);
        }
    }
    out
}

/// Hoist `var` declarations from one statement (function declarations and Annex B promotions are
/// collected by the later phases).
fn collect_hoist_stmt(stmt: &Stmt, out: &mut Vec<HoistOp>) {
    match stmt {
        Stmt::ExportDecl(inner) | Stmt::ExportDefault(inner) => collect_hoist_stmt(inner, out),
        Stmt::VarDecl {
            kind: DeclKind::Var,
            decls,
        } => {
            for (pat, _) in decls {
                let mut names = Vec::new();
                pattern_idents(pat, &mut names);
                out.extend(names.into_iter().map(HoistOp::Var));
            }
        }
        Stmt::If { cons, alt, .. } => {
            collect_hoist_stmt(cons, out);
            if let Some(a) = alt {
                collect_hoist_stmt(a, out);
            }
        }
        Stmt::Block(body) => {
            for s in body {
                collect_hoist_stmt(s, out);
            }
        }
        Stmt::While { body, .. }
        | Stmt::DoWhile { body, .. }
        | Stmt::Labeled { body, .. }
        | Stmt::With { body, .. } => collect_hoist_stmt(body, out),
        Stmt::For { init, body, .. } => {
            if let Some(init) = init {
                if let ForInit::VarDecl {
                    kind: DeclKind::Var,
                    decls,
                } = init.as_ref()
                {
                    for (pat, _) in decls {
                        let mut names = Vec::new();
                        pattern_idents(pat, &mut names);
                        out.extend(names.into_iter().map(HoistOp::Var));
                    }
                }
            }
            collect_hoist_stmt(body, out);
        }
        Stmt::ForInOf {
            decl: Some(DeclKind::Var),
            left,
            body,
            ..
        } => {
            let mut names = Vec::new();
            pattern_idents(left, &mut names);
            out.extend(names.into_iter().map(HoistOp::Var));
            collect_hoist_stmt(body, out);
        }
        Stmt::ForInOf { body, .. } => collect_hoist_stmt(body, out),
        // A switch is a single block scope, but `var`s in its case bodies still hoist to the
        // enclosing function/script (only lexical bindings are switch-block-scoped).
        Stmt::Switch { cases, .. } => {
            for case in cases {
                for s in &case.body {
                    collect_hoist_stmt(s, out);
                }
            }
        }
        Stmt::Try {
            block,
            handler,
            finalizer,
        } => {
            for s in block {
                collect_hoist_stmt(s, out);
            }
            if let Some((_, h)) = handler.as_deref() {
                for s in h {
                    collect_hoist_stmt(s, out);
                }
            }
            if let Some(f) = finalizer {
                for s in f {
                    collect_hoist_stmt(s, out);
                }
            }
        }
        _ => {}
    }
}

/// Annex B.3.3 collection (sloppy mode): a *plain* function declaration in a block/if/label
/// substatement position promotes to a var binding unless a lexical name in between blocks it.
fn collect_annexb_funcs(
    stmt: &Stmt,
    in_block: bool,
    blocked: &mut Vec<String>,
    out: &mut Vec<HoistOp>,
) {
    match stmt {
        Stmt::FuncDecl(func) if in_block => {
            // Annex B.3.3 promotes only *plain* function declarations; a block-scoped
            // generator or async function stays lexical.
            if func.is_generator || func.is_async {
                return;
            }
            if let Some(name) = &func.name {
                // Skip entirely if an intervening lexical declaration with the same name
                // would make the equivalent `var` an early error.
                if blocked.iter().any(|b| b == name) {
                    return;
                }
                out.push(HoistOp::AnnexB(name.clone(), func.clone()));
            }
        }
        Stmt::Block(body) => {
            let added = block_lexical_names(body);
            let pushed = push_blocked(blocked, added);
            // The block's DIRECT function declarations hoist first (their own/sibling names
            // don't block them)...
            for s in body {
                if matches!(s, Stmt::FuncDecl(_)) {
                    collect_annexb_funcs(s, true, blocked, out);
                }
            }
            // ...then nested statements see those names as lexical (a same-named function in
            // an inner block would clash when var-hoisted through this one).
            let fn_names: Vec<String> = body
                .iter()
                .filter_map(|s| match s {
                    Stmt::FuncDecl(f) => f.name.clone(),
                    _ => None,
                })
                .collect();
            let pushed_fns = push_blocked(blocked, fn_names);
            for s in body {
                if !matches!(s, Stmt::FuncDecl(_)) {
                    collect_annexb_funcs(s, true, blocked, out);
                }
            }
            blocked.truncate(blocked.len() - pushed_fns);
            blocked.truncate(blocked.len() - pushed);
        }
        Stmt::If { cons, alt, .. } => {
            collect_annexb_funcs(cons, true, blocked, out);
            if let Some(a) = alt {
                collect_annexb_funcs(a, true, blocked, out);
            }
        }
        Stmt::While { body, .. } | Stmt::DoWhile { body, .. } => {
            collect_annexb_funcs(body, true, blocked, out)
        }
        // A `for` head's lexical bindings shadow the body: an equivalent `var` inside would
        // be an early error, so same-named block functions there are skipped.
        Stmt::For { init, body, .. } => {
            let mut added = Vec::new();
            if let Some(init) = init {
                if let ForInit::VarDecl {
                    kind: DeclKind::Let | DeclKind::Const,
                    decls,
                } = init.as_ref()
                {
                    for (pat, _) in decls {
                        pattern_idents(pat, &mut added);
                    }
                }
            }
            let pushed = push_blocked(blocked, added);
            collect_annexb_funcs(body, true, blocked, out);
            blocked.truncate(blocked.len() - pushed);
        }
        Stmt::ForInOf {
            decl, left, body, ..
        } => {
            let mut added = Vec::new();
            if matches!(decl, Some(DeclKind::Let | DeclKind::Const)) {
                pattern_idents(left, &mut added);
            }
            let pushed = push_blocked(blocked, added);
            collect_annexb_funcs(body, true, blocked, out);
            blocked.truncate(blocked.len() - pushed);
        }
        Stmt::Labeled { body, .. } | Stmt::With { body, .. } => {
            collect_annexb_funcs(body, true, blocked, out)
        }
        Stmt::Switch { cases, .. } => {
            // The switch block's lexicals are shared across all cases.
            let mut added = Vec::new();
            for c in cases {
                added.extend(block_lexical_names(&c.body));
            }
            let pushed = push_blocked(blocked, added);
            for c in cases {
                for s in &c.body {
                    collect_annexb_funcs(s, true, blocked, out);
                }
            }
            blocked.truncate(blocked.len() - pushed);
        }
        Stmt::Try {
            block,
            handler,
            finalizer,
        } => {
            {
                let added = block_lexical_names(block);
                let pushed = push_blocked(blocked, added);
                for s in block {
                    collect_annexb_funcs(s, true, blocked, out);
                }
                blocked.truncate(blocked.len() - pushed);
            }
            if let Some((param, h)) = handler.as_deref() {
                // A destructuring catch parameter blocks same-named function hoisting out of
                // the handler; a simple `catch (f)` does not (the B.3.5 legacy var exemption).
                let mut added = block_lexical_names(h);
                if let Some(pat) = param {
                    if !matches!(pat, Pattern::Ident(_)) {
                        pattern_idents(pat, &mut added);
                    }
                }
                let pushed = push_blocked(blocked, added);
                for s in h {
                    collect_annexb_funcs(s, true, blocked, out);
                }
                blocked.truncate(blocked.len() - pushed);
            }
            if let Some(f) = finalizer {
                let added = block_lexical_names(f);
                let pushed = push_blocked(blocked, added);
                for s in f {
                    collect_annexb_funcs(s, true, blocked, out);
                }
                blocked.truncate(blocked.len() - pushed);
            }
        }
        _ => {}
    }
}

fn symbol_text(s: &SymbolData) -> String {
    format!("Symbol({})", s.description.as_deref().unwrap_or_default())
}

pub(crate) fn type_name(v: &Value) -> &'static str {
    match v {
        Value::Undefined | Value::Empty => "undefined",
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Num(_) => "number",
        Value::BigInt(_) => "bigint",
        Value::Str(_) => "string",
        Value::Sym(_) => "symbol",
        Value::Obj(_) => "object",
    }
}

impl Default for Interp {
    fn default() -> Self {
        Self::new()
    }
}

/// [`Interp::str_key_ic`]'s way count (a power of two) and shape multiplier: way
/// `((shape * STR_KEY_MIX) >> 48 ^ key >> 4) % STR_KEY_IC_LEN`, which the optimizing tier
/// computes inline too.
pub(crate) const STR_KEY_IC_LEN: usize = 512;
pub(crate) const STR_KEY_MIX: u64 = 0x9E37_79B9_7F4A_7C15;
const _: () = assert!(STR_KEY_IC_LEN.is_power_of_two());

/// One way of [`StrKeyIc`]: own non-index `key` sits at entry `slot` of every object of
/// `shape`. `keep` holds the key alive, so its address (the identity compared) is never reused
/// while memoized; an empty way has a null `key`.
#[repr(C)]
pub(crate) struct StrKeyMemo {
    pub(crate) key: *const u8,
    pub(crate) shape: u32,
    pub(crate) slot: u32,
    keep: Option<crate::lstr::LStr>,
}

/// [`Interp::fast_get_str`]'s direct-mapped memo of own-property slots by (shape id, key
/// string identity). The ways never move, so the optimizing tier probes them in place.
pub(crate) struct StrKeyIc {
    pub(crate) ways: *mut StrKeyMemo,
}

impl StrKeyIc {
    fn new() -> StrKeyIc {
        let ways: Box<[StrKeyMemo]> = (0..STR_KEY_IC_LEN)
            .map(|_| StrKeyMemo {
                key: std::ptr::null(),
                shape: 0,
                slot: 0,
                keep: None,
            })
            .collect();
        StrKeyIc {
            ways: Box::into_raw(ways) as *mut StrKeyMemo,
        }
    }
}

impl Drop for StrKeyIc {
    fn drop(&mut self) {
        // SAFETY: `ways` came from `Box::into_raw` of `STR_KEY_IC_LEN` ways in `new`.
        unsafe {
            drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                self.ways,
                STR_KEY_IC_LEN,
            )))
        };
    }
}

/// The hand-over between [`Interp::iterator_step`] and the generator `next` it calls, which
/// spares the `{ value, done }` object only that caller would read.
#[derive(Clone, Copy, Default, PartialEq)]
pub(crate) enum GenStep {
    /// The result is an iterator result object.
    #[default]
    Object,
    /// The caller also takes a bare value; reset when the generator resumes.
    Wanted,
    /// The result is a bare yielded value.
    Yielded,
    /// The generator completed.
    Done,
}

type Materialize = Rc<dyn Fn(&mut Interp) -> Result<(), Value>>;

/// Materializers of lazily published globals, by global object and name.
#[derive(Default)]
pub(crate) struct LazyGlobalHooks(
    crate::fasthash::FastMap<usize, std::collections::HashMap<String, Materialize>>,
);

#[cfg(feature = "embed")]
impl LazyGlobalHooks {
    /// The object at `global` is gone.
    pub(crate) fn sweep(&mut self, global: usize) {
        self.0.remove(&global);
    }
}

impl Interp {
    /// The park slot for the agent event loop, created on first use. `None` where the scheduler
    /// cannot park (the loop then sleeps in short steps).
    pub(crate) fn agent_park(&mut self) -> Option<std::sync::Arc<dyn lumen_os::sched::Park>> {
        if self.agent_park.is_none() {
            self.agent_park = lumen_os::sched::current().parker().ok();
        }
        self.agent_park.clone()
    }
}

/// The message for a call of a class without `new`.
pub(crate) fn uncallable_class(class: &Gc) -> String {
    let name = match class.borrow().props.get("name").map(|p| p.value()) {
        Some(Value::Str(name)) => name.to_string(),
        _ => String::new(),
    };
    format!("Class constructor {name} cannot be invoked without 'new'")
}
