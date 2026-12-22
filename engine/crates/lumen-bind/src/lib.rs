//! Lumen's language-neutral native-binding framework.
//!
//! Every native in every Lumen language is a plain Rust fn or struct, declared once with these
//! attributes; each engine (JS in `lumen`, Python in `lumen-py`) implements [`Host`] once and
//! exposes every declaration. The macros know no language: they emit a neutral [`FnDesc`] /
//! [`ClassDesc`] / [`ModuleDesc`] and a thunk generic over `H: Host`.
//!
//! ```ignore
//! use lumen_bind::{NativeError, NativeResult};
//!
//! #[lumen_bind::module(name = "geometry")]
//! pub mod geometry {
//!     use super::*;
//!
//!     /// Exposed to every host: JS `geometry.clamp(x, lo, hi)`, Python `geometry.clamp(x, lo, hi)`.
//!     #[op]
//!     pub fn clamp(x: f64, lo: f64, hi: f64) -> f64 {
//!         x.max(lo).min(hi)
//!     }
//!
//!     /// Positional-only `a`, `b`; keyword-only `rel_tol` with a default.
//!     #[op]
//!     pub fn close(a: f64, b: f64, #[kwonly] #[default(1e-09)] rel_tol: f64) -> bool {
//!         (a - b).abs() <= rel_tol * a.abs().max(b.abs())
//!     }
//!
//!     #[class]
//!     pub struct Point { x: f64, y: f64 }
//!
//!     #[methods]
//!     impl Point {
//!         #[constructor]
//!         fn new(x: f64, y: f64) -> Point { Point { x, y } }
//!         #[getter]
//!         fn x(&self) -> f64 { self.x }
//!         fn scale(&mut self, k: f64) { self.x *= k; self.y *= k; }
//!         #[proto(repr)]
//!         fn repr(&self) -> String { format!("Point({}, {})", self.x, self.y) }
//!     }
//! }
//! // JS:     ctx.module_object::<geometry::Module>()  (or engine.define_module)
//! // Python: lumen_py's native module table lists `geometry::Module`.
//! ```
//!
//! # Declarations
//! - `#[op(options)]` on a fn: generates a module of the same name with `Op` (implements
//!   [`Native`]) and `DESC`.
//! - `#[class(options)]` on a struct + `#[methods]` on its impl block. Members: `#[constructor]`,
//!   `#[getter]`, `#[setter]` (`set_x` sets `x`), `#[proto(name)]` (see [`PROTOCOLS`]),
//!   `#[method(options)]` (plain methods need no attribute), `#[classmethod]` (receives the
//!   class as `This<_>`), `#[skip]`. A member without a receiver (`&self`, `&mut self`,
//!   `This<_>`) is static.
//! - `#[module(options)]` on an inline `mod`: every `#[op]`, `#[class]`, `#[constant(name = ..)]`
//!   (a `const`; `enumerable` makes the property enumerable, as a Web IDL attribute of the global
//!   object is) and `#[init]` (`fn(&mut Ctx, &Value)`, runs once on the new module object, for
//!   host-specific extras such as exception types) inside is registered by one declaration
//!   (`<mod>::Module`). A constant's value may be an instance of a class of the same module
//!   (`const CRYPTO: Crypto = Crypto;`); hosts register the module's classes first.
//! - `#[constant(name = ..)]` on an associated `const` inside a `#[methods]` impl: a class
//!   constant (a Web IDL `const`). The JS host defines it on the constructor and on the
//!   prototype, enumerable, non-writable and non-configurable. The Python host does not read
//!   class constants ([`Methods::constants`] is empty for it unless it implements it).
//!
//! Options: `name = ".."` (verbatim for every host), `rename(js = "..", py = "..")`,
//! `only(js, ..)` / `skip(py, ..)` (rare; on an op or member they remove it from the other hosts'
//! expansion, so its bounds never apply there, through [`Host::Tag`] and [`hosts`]; an unknown
//! host name is a compile error), `coerce` (the host's lenient conversions), `async` (owned
//! arguments; [`SpawnHost`] decides: a promise in JS, an awaitable in Python, a plain result in
//! Luau),
//! `hint(py(key = "..", flag))`: opaque per-host data the macro passes through unread ([`Hints`]).
//! Classes also take `module = ".."` (the public module), `generic` and `extends = Base`.
//! `skip(host)` on a class keeps it usable as a value type while hiding it from that host's
//! module listing.
//!
//! `extends = Base` makes the class a subclass of another `#[class]`: the struct must hold the
//! base instance in a field named `base`, and receivers of the base's methods accept the
//! subclass. Every host links the class to the base class: JS through the prototype chain,
//! Python through the type's base (unless `hint(py(base = ".."))` names another), Luau by
//! installing the base's members ([`Inheritance::base_members`]). Hosts that store instances
//! type-erased find the base part with [`class_view`] / [`class_view_mut`]. Example: `DomPermissionStatus` (`extends = DomEventTarget`) in
//! `lumen-html-js/src/browser_services.rs`.
//!
//! The macros validate only the shape of a hint (`flag` or `key = "value"`); the keys are the
//! host's. The Python host reads, on an op / member: `text_signature = ".."` (`""`: no
//! `__text_signature__`), `arg_style = "parse"` / `"unpack"` (`PyArg_ParseTuple` /
//! `PyArg_UnpackTuple` error wording), `arg_name = ".."` (the name in argument errors),
//! `aliases = "a, b"` (extra names for the same native);
//! on a class: `unhashable` (`__hash__ = None`), `native_iter` (the constructor returns a step
//! closure the VM drives), `final` (no subclasses), `base = "module.Class"` (a Python base
//! class) and `shared` (members installed into several core types). See `lumen_py::bind::args` and `lumen_py::bind::class`.
//! The JS host recognizes `hint(js(webidl))` on a class to make named operations
//! and attributes enumerable as required by Web IDL; ordinary native classes
//! keep JavaScript class descriptors. Symbol iteration hooks stay non-enumerable. On an `#[op]`
//! the same hint makes the installed property enumerable (a Web IDL operation of the global
//! object such as `atob`). Further JS hints:
//! - `hint(js(symbol_for = "key"))` on an instance method or getter installs it (non-enumerable)
//!   under the registry symbol `Symbol.for("key")` instead of a string name
//!   (`nodejs.util.inspect.custom`);
//! - `hint(js(unforgeable))` on a getter also defines it as an own, non-configurable accessor on
//!   every instance, sharing the prototype accessor's getter (Web IDL `[LegacyUnforgeable]`,
//!   `Event.isTrusted`); subclasses inherit it;
//! - `hint(js(invalid_this))` on a class makes a failed receiver check throw Node's
//!   `ERR_INVALID_THIS` (`Value of "this" must be of type <Class>`);
//! - `hint(js(error))` on a class makes it a native `Error` subclass: the prototype inherits
//!   `Error.prototype`, the constructor inherits `Error` and every instance gets `[[ErrorData]]`
//!   with a captured stack (`DOMException`);
//! - `hint(js(missing_message = "..", missing_code = ".."))` on an op or member replaces the
//!   `TypeError` a missing required argument throws with that message and `err.code`;
//! - `hint(js(length = "N"))` on a method overrides the function `length` derived from the
//!   signature, for a parameter that is required in Web IDL but must reach the body when absent
//!   (`ServiceWorkerContainer.register` rejects its promise instead of throwing);
//! - `hint(js(also_iterator))` on an instance method also installs the same function object
//!   (non-enumerable) as `[Symbol.iterator]` (`URLSearchParams.prototype.entries`);
//! - `hint(js(iterator))` on a class makes its prototype inherit `%IteratorPrototype%` and
//!   drops the prototype's `constructor`, as the prototype of a built-in iterator has it;
//!   its `#[proto(next)]` is the iterator's `next`.
//!
//! # Lazy globals (JS host)
//! `ctx.install_module_lazy::<M>()` (`Engine::define_lazy_globals`, `lumen_host::lazy_globals`)
//! publishes everything a module declares as globals that are built on first access: each name
//! is an accessor on the global object (enumerable only for a `webidl` op or an `enumerable`
//! constant, configurable) whose getter creates the class, function or constant, replaces the
//! accessor with the data property (writable, configurable, same enumerability, so an interface
//! object has the descriptor of an eager one) and returns it; a setter replaces it with the
//! assigned value. A name the realm already defines is left alone, `#[init]` runs immediately,
//! and a script that redefines or deletes the accessor first is never overwritten.
//!
//! Without `name`/`rename`, each host derives its own name (JS camelCases, Python keeps
//! `snake_case`), its own arity / `length`, `__text_signature__` and argument-error wording.
//!
//! # Native instance state (JS host)
//! - `Ctx::attach_native_data::<T>(object, value)` gives an existing object (a realm global,
//!   `performance`) the native state of class `T` without touching its prototype chain.
//! - `Ctx::set_native_identity_owner::<T>(value)` makes the wrapper a traced owner of the values
//!   its `NativeIdentityOwner` reports; `Ctx::ensure_native_identity_owner::<T>(value)` does so
//!   unless the instance already has an owner (a subclass that traces more keeps its own).
//! - `Ctx::allocate_native_private_slot_name` / `define_native_private_value_slot` /
//!   `native_private_value_slot` hold a JS value on an instance, traced from the wrapper and
//!   invisible to script (`CustomEvent.detail`, `AbortController.signal`).
//! - `Ctx::then_value(value, on_ok, on_err)` reacts to any value the way `await value` does (a
//!   thenable is adopted) through the engine's own promise machinery, with native closures from
//!   `Ctx::new_native_fn` as the reactions (`Lumen.serve` awaits its handler this way).
//! - `Ctx::freeze_native_object(value)` freezes an object without consulting globals (the frozen,
//!   null-prototype `WebAssembly.Instance.exports`).
//!
//! # Parameters
//! Named parameters are positional-only unless marked `#[kw]` (positional or keyword) or
//! `#[kwonly]`. `#[default(expr)]` gives a default; a trailing `Option<T>` is optional (`None`), and so is a
//! trailing `Passed<T>`, which also tells an omitted argument from an explicit `None` / `null`.
//! `#[varargs] rest: Vec<T>` / `&[Value]` takes the remaining positional arguments,
//! `#[varkw] kw: Vec<(String, T)>` the extra keywords. Injected (not script arguments):
//! `&mut Ctx` (the engine context; ties the fn to the host whose `Host::Ctx` it is),
//! `This<T>` (the receiver), `&State<T>` / `&mut State<T>` ([`StateHost`]). A [`Callback`]
//! parameter is a script function of any host ([`CallHost`]), called synchronously with
//! neutral [`Data`] arguments.
//!
//! # Types
//! Neutral types convert in every host through one definition each ([`convert`]): integers
//! (checked or wrapped as the host defines), [`BigInt`], `f64`, `bool`, `&str` / `String` /
//! `Cow<str>`, byte buffers (`&[u8]` and `&mut [u8]` zero-copy, `Vec<u8>` copied / adopted),
//! `Option`, `Vec`, tuples, `#[class]` types (`&T`, `&mut T`, by value as results), and
//! `Result<T, E>` with `E` = [`NativeError`] (mapped once per host), `String` or `io::Error`.
//! A host's own value types (JS `Value`, Python `Obj`) pass through for that host only.
//!
//! # Static types
//! For statically typed hosts the descriptors also carry types ([`Ty`], [`Typed`]; the `types`
//! cargo feature fills them, else every type is [`Ty::Any`]): `#[enumeration]` on a fieldless
//! enum ([`Enum`], with [`EnumSet`] for sets of its values), `#[record]` on a struct with named
//! fields ([`Record`], through [`RecordHost`]), `&mut Var<T>` / `&mut Out<T>` parameters whose
//! new values go back to the caller ([`Host::ret_vars`]) and `#[index_getter]` /
//! `#[index_setter]` members ([`flags::INDEX_GET`]). Other hosts see an enumeration as its
//! integer, `Var` / `Out` as extra results and the index members as plain methods.
//!
//! # Porting a hand-written native (Python `crates/lumen-py/src/builtins/*`)
//!
//! The user guide, with runnable examples for every host, is [`docs/bind.md`](../../../docs/bind.md);
//! this section is the porting checklist.
//!
//! 1. Find the module's natives in its name table (`("floor", math_floor)`) and its
//!    registration in `builtins/modules.rs`.
//! 2. Wrap the module in `#[lumen_bind::module(name = "math")] pub mod math { use super::*; .. }`
//!    and delete the name table; register `math::Module` in the native module list instead.
//! 3. For each native, replace `fn f(it: &mut Interp, a: &[Value], kw: &[(Obj, Value)]) -> R<Value>`
//!    with a typed fn: one parameter per argument with its Rust type (`x: f64`, `s: &str`,
//!    `data: &[u8]`, `n: i64`, `v: &Value` when it really is any object). Delete the manual
//!    arity checks, `kw.is_empty()` checks and conversions: the host derives CPython's exact
//!    messages (`floor() takes exactly one argument (2 given)`, `f() argument 'x' must be str,
//!    not int`) from the declaration.
//! 4. Mirror CPython's signature: positional-only by default; `#[kw]` / `#[kwonly]` for
//!    keyword-capable parameters, `#[default(..)]` with CPython's default as a Rust literal
//!    (it is also shown in `__text_signature__`), `Option<T>` for `=None`.
//! 5. Take `it: &mut Ctx` only when the fn calls back into Python; return
//!    `NativeResult<T>` / `Result<T, NativeError>` for neutral errors and `R<T>` for Python
//!    exceptions already raised.
//! 6. Classes: `#[class(module = "collections", name = "deque")]` on the state struct,
//!    `#[methods]` on its impl; dunders become `#[proto(len)]`, `#[proto(getitem)]`, ...;
//!    `__new__` becomes `#[constructor]`; methods that call back into Python take
//!    `slf: This<Py<Self>>` and borrow the state only around Rust-side access.
//! 7. Shared concepts get one core: if the logic already exists for JS (or belongs to
//!    `lumen-common`), move the language-neutral part there and bind it from both.
//! 8. Byte buffers: `&[u8]` / `&mut [u8]` borrow `bytes`, `bytearray` and contiguous
//!    `memoryview`s without copying. Natives that keep a buffer across calls hold an export of
//!    its [`lumen_common::buffer::ByteStore`]; while one is alive, resizing raises
//!    `BufferError: Existing exports of data: object cannot be re-sized`.
//! 9. Run the corpus (`cargo test --release -p lumen-py --test corpus`) and compare error
//!    messages with `python3`.
//!
//! # Classifying and building objects from a JS native
//! A native that walks or rebuilds script values (structured clone, serializers) must not
//! read properties the script can replace. `Ctx::clone_brand` classifies an object by its
//! internal slots (`CloneBrand`: Date, RegExp, boxed primitives, Error, Array, Map, Set,
//! buffers and views with their windows, uncloneable kinds); `Ctx::collection_entries`,
//! `enumerable_own_string_keys` and `object_identity` read without running author code. The
//! matching builders (`new_date_value`, `new_regexp_value`, `new_boxed_primitive`,
//! `new_collection_value` with `collection_insert`, `new_typed_array_view`,
//! `new_data_view_value`, `make_array_buffer_from`, `create_data_property`) construct from the
//! realm's own intrinsics. Recursive walkers call `check_native_stack_for_host` per level.
//! `lumen_host::structured_clone` is the reference user.
//!
//! # Records and typed views
//! [`RecordHost`] (optional, like [`StateHost`]) reads a struct argument field by field from a
//! script record and builds records for results, with no intermediate tree; [`View<T>`] /
//! [`ViewMut<T>`] borrow a byte buffer as `&[T]` / `&mut [T]` of a [`Pod`] type (a
//! `Float32Array` as `&[f32]`). A declaration using them is exposed to the hosts that implement
//! `RecordHost` (JS today; see `record.rs` for how lumen-py would).
//!
//! # Implementing a host
//! Implement [`Host`]: value / error / context types, the argument primitives (`to_f64`,
//! `to_str`, `to_bytes`, ...), the result primitives (`from_f64`, `from_list`, ...), `bind`
//! (the host's calling convention and its arity errors), class borrowing and registration.
//! Add `FromArg` / `IntoRet` impls for the host's own value types. Nothing in the macros
//! changes for a new host.

mod convert;
mod desc;
mod host;
pub mod hosts;
mod callback;
mod record;
mod trace;
mod types;
mod views;

pub use convert::{
    CtorRet, Either, Elem, Flag, FromArg, FromRest, FromVarKw, Index, IntoError, IntoRet, Lenient, NextRet,
    OneOrNumberPair, Passed,
};
pub use desc::{
    camel_case, flags, setter_property, ClassDesc, CodePtr, FnDesc, Hints, ModuleDesc, Owner,
    Param, ParamKind, Role, Scalar, ScalarEntry, Slot, CLASS_GENERIC, PROTOCOLS,
};
pub use host::{
    Class, ClassItem, ConstItem, FnItem, Host, Inheritance, IntKind, Make, Methods, Module,
    ModuleItems, Native, SpawnHost, State, StateHost, This,
};
pub use lumen_bind_macros::{class, enumeration, methods, module, op, record};
pub use record::{Field, Kind, Pod, RecordHost, View, ViewMut, cast_slice, cast_slice_mut};
pub use types::{
    Enum, EnumDesc, EnumSet, Mode, Out, Record, RecordDesc, RecordField, Ty, TyOf, Typed, Var,
};
pub use lumen_common::bigint::BigInt;
pub use lumen_common::native::{Data, ErrorKind, NativeError, NativeResult};
pub use trace::{Trace, Visit};
pub use callback::{CallHost, Callback};
pub use views::{class_view, class_view_mut, register_class};

/// Support for generated code. Not a stable API.
#[doc(hidden)]
pub mod __private {
    use super::*;
    pub use crate::host::__this as this;

    /// Autoref probes behind the `gc_trace` / `gc_clear` a `#[class]` generates: a field whose
    /// type implements [`Trace`] is reported, any other field is skipped (no trait bound on the
    /// struct's field types).
    pub struct Probe<'a, T: ?Sized>(pub &'a T);
    pub struct ProbeMut<'a, T: ?Sized>(pub &'a mut T);

    pub trait ViaTrace {
        fn __lumen_trace(&self, v: &mut dyn Visit);
    }
    impl<T: Trace + ?Sized> ViaTrace for Probe<'_, T> {
        #[inline]
        fn __lumen_trace(&self, v: &mut dyn Visit) {
            self.0.trace(v)
        }
    }
    pub trait ViaNone {
        #[inline]
        fn __lumen_trace(&self, _v: &mut dyn Visit) {}
    }
    impl<T: ?Sized> ViaNone for &Probe<'_, T> {}

    pub trait ViaTraceMut {
        fn __lumen_clear(&mut self);
    }
    impl<T: Trace + ?Sized> ViaTraceMut for ProbeMut<'_, T> {
        #[inline]
        fn __lumen_clear(&mut self) {
            self.0.clear()
        }
    }
    pub trait ViaNoneMut {
        #[inline]
        fn __lumen_clear(&mut self) {}
    }
    impl<T: ?Sized> ViaNoneMut for &mut ProbeMut<'_, T> {}

    /// Autoref probes behind `__ty!`: a type that implements [`Typed`] reports its type, any
    /// other is [`Ty::Any`].
    pub struct TyProbe<T: ?Sized>(pub ::core::marker::PhantomData<T>);

    pub trait ViaTy {
        fn __lumen_ty(&self) -> Ty;
    }
    impl<T: Typed + ?Sized> ViaTy for TyProbe<T> {
        #[inline]
        fn __lumen_ty(&self) -> Ty {
            T::TY
        }
    }
    pub trait ViaNoTy {
        #[inline]
        fn __lumen_ty(&self) -> Ty {
            Ty::Any
        }
    }
    impl<T: ?Sized> ViaNoTy for &TyProbe<T> {}

    pub fn any_ty() -> Ty {
        Ty::Any
    }

    /// An enumeration argument: the host's integer, checked against the values.
    pub fn enum_arg<H: Host, T: Enum>(
        cx: &H::Cx<'_>,
        v: &H::Value,
        at: Slot,
    ) -> Result<T, H::Error> {
        let n = H::to_enum(cx, v, at, T::DESC)?;
        u8::try_from(n)
            .ok()
            .and_then(T::from_ordinal)
            .ok_or_else(|| crate::types::not_a_value::<H>(cx, n, T::DESC))
    }

    #[inline(always)]
    pub fn arg<'a, H: Host, T: FromArg<'a, H>>(
        cx: &'a H::Cx<'_>,
        v: Option<&'a H::Value>,
        at: Slot,
    ) -> Result<T, H::Error> {
        match v {
            Some(v) => T::from_arg(cx, v, at),
            None => T::from_missing(cx, at),
        }
    }

    #[inline(always)]
    pub fn rest<'a, H: Host, T: FromRest<'a, H>>(
        cx: &'a H::Cx<'_>,
        first: u32,
    ) -> Result<T, H::Error> {
        T::from_rest(cx, H::rest(cx), first)
    }

    #[inline(always)]
    pub fn varkw<'a, H: Host, T: FromVarKw<'a, H>>(cx: &'a H::Cx<'_>) -> Result<T, H::Error> {
        T::from_varkw(cx)
    }

    #[inline(always)]
    pub fn ctor<H: Host, T: Class, R: CtorRet<H, T>>(
        cx: &H::Cx<'_>,
        r: R,
    ) -> Result<H::Value, H::Error> {
        r.into_ctor(cx)
    }

    /// `CALLBACKS` bit of named parameter `i`.
    pub const fn callback_bit(is_callback: bool, i: u32) -> u32 {
        if is_callback && i < 32 {
            1 << i
        } else {
            0
        }
    }

    pub fn constant<H: Host, T: IntoRet<H>>(ctx: &mut H::Ctx, v: T) -> Result<H::Value, H::Error> {
        v.into_ret(ctx)
    }
}

/// The static type of a declared type, as a `TyOf` (descriptors hold it). Not a stable API.
#[cfg(feature = "types")]
#[doc(hidden)]
#[macro_export]
macro_rules! __ty {
    ($t:ty) => {
        || {
            #[allow(unused_imports)]
            use $crate::__private::{ViaNoTy as _, ViaTy as _};
            (&$crate::__private::TyProbe::<$t>(::core::marker::PhantomData)).__lumen_ty()
        }
    };
}

/// Without the `types` feature every type is [`Ty::Any`].
#[cfg(not(feature = "types"))]
#[doc(hidden)]
#[macro_export]
macro_rules! __ty {
    ($t:ty) => {
        $crate::__private::any_ty
    };
}
