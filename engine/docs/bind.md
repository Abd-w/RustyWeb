# Declaring natives with lumen-bind

A native is Rust code that a script calls. In Lumen you declare it once, as typed Rust with a few
attributes, and every language host exposes it with its own names, arity, signature text, argument
errors and calling convention. You do not write argument parsing, arity checks or per-language
registration tables.

This guide is about the declaration side. To run scripts from a Rust application, see
[embedding.md](embedding.md). The rustdoc of the crate (`crates/lumen-bind/src/lib.rs`) is the
option reference and holds the checklist for porting a hand-written native to a declaration.

Every Rust, JS, Python and Luau example below is quoted from
[`crates/lumen-bind/tests/guide.rs`](../crates/lumen-bind/tests/guide.rs), which compiles and runs
it against all three hosts:

```sh
cargo test -p lumen-bind --test guide
```

`crates/lumen-bind/tests/docs_sync.rs` fails when a code block here no longer matches the file it
is quoted from. Where a host behaves differently from the others, the text says so; the
[differences](#where-the-hosts-differ) are collected at the end.

## The model

```text
#[op]  #[class] + #[methods]  #[module]        typed Rust, no language in sight
            |   proc macros: crates/lumen-bind/macros
            v
FnDesc  ClassDesc  ModuleDesc                  neutral descriptors: names, parameters, flags, hints
Native<H>  Methods<H>  Module<H>               thunks generic over `H: Host`
            |
            +-- JsHost   lumen::embed          crates/lumen-js/src/embed_convert.rs      NAME = "js"
            +-- PyHost   lumen_py::bind        crates/lumen-py/src/bind/              NAME = "py"
            +-- Luau     lumen_luau::bind      crates/lumen-luau/src/bind.rs          NAME = "luau"
```

- The macros emit a descriptor and a generic thunk for each declaration. They know no language.
- A host implements the `Host` trait once (`crates/lumen-bind/src/host.rs`). The trait holds the
  conversion primitives (`to_f64`, `to_str`, `from_list`, ...), the calling convention (`bind`
  maps the arguments to the declared parameters and raises the host's arity errors) and class and
  module registration. Each host then derives names, arity, signature text and error wording from
  the descriptor.
- A declaration is exposed to a host when every type it uses converts for that host. The check is
  the Rust trait bounds, nothing else. The neutral types (numbers, strings, byte buffers,
  `Option`, `Vec`, tuples, `Index`, `#[class]` types, `NativeError`) convert in every host. A
  host's own value types (a JS `Value`, a Python `Obj`, a Luau `Value`) convert for that host
  only, so a declaration that uses one is a declaration for that host. See
  [host-specific natives](#callbacks-state-async-and-host-specific-natives).

The repository rule follows from this: a native is a typed declaration, never hand-written argument
parsing and never a per-language registration table. If the code you need exists for one language
only, split the language-neutral part into a shared crate (`lumen-common`, `lumen-os`) and declare a
thin adapter.

## Quick start

One module with one op:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```rust
#[lumen_bind::module(name = "geometry")]
pub mod geometry {
    use super::*;

    /// Clamps `x` into `[lo, hi]`.
    #[op]
    pub fn clamp(
        x: f64,
        #[kw] #[default(0.0)] lo: f64,
        #[kwonly] #[default(1.0)] hi: f64,
    ) -> NativeResult<f64> {
        if lo > hi {
            return Err(NativeError::value_error("lo must not exceed hi"));
        }
        Ok(x.clamp(lo, hi))
    }
}
```

`clamp` has a positional-only `x`, a positional-or-keyword `lo` with a default, and a keyword-only
`hi` with a default. It returns a neutral error for a bad range. Registering the module on each host:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```rust
assert!(engine.define_module::<geometry::Module>().is_ok());
assert!(lumen_py::bind::module_object::<geometry::Module>(&mut it).is_ok());
install_module::<geometry::Module>(&mut rt, Some("geometry")).unwrap();
```

Calling it from JS:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```js
assert(geometry.clamp(5, 0, 3) === 3);
assert(geometry.clamp(5) === 1);
assert(geometry.clamp.length === 1);
try {
    geometry.clamp(1, 3, 2);
    assert(false);
} catch (e) {
    assert(e instanceof RangeError && e.message === "lo must not exceed hi");
}
```

From Python:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```python
import geometry
assert geometry.clamp(5, 0, hi=3) == 3
assert geometry.clamp(5) == 1.0
assert geometry.clamp.__text_signature__ == "($module, x, /, lo=0.0, *, hi=1.0)"
try:
    geometry.clamp(1, 3, hi=2)
except ValueError as e:
    assert str(e) == "lo must not exceed hi"
else:
    raise AssertionError
```

From Luau:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```lua
assert(geometry.clamp(5, 0, 3) == 3)
assert(geometry.clamp(5) == 1)
local ok, err = pcall(function() return geometry.clamp(1, 3, 2) end)
assert(not ok and tostring(err) == "lo must not exceed hi")
```

The same `geometry::Module` can be registered on all three hosts in one process, even on one
thread (`one_declaration_three_hosts_one_thread` in the test file).

## Registration

A `#[module(name = "..")]` on an inline `mod` collects every `#[op]`, `#[class]`,
`#[constant]` and `#[init]` inside it into `<mod>::Module`, which each host installs:

| Host | Call | What scripts see |
|---|---|---|
| JS | `engine.define_module::<M>()` | A namespace object `globalThis.<name>`. Its properties are writable, configurable and not enumerable, as built-ins are. |
| JS | `engine.define_globals::<M>()`, `engine.define_lazy_globals::<M>()` | Every item as a global; the lazy form builds each on first access. |
| JS | `ctx.module_object::<M>()`, `ctx.install_module::<M>(&target)` | The same installation as `define_module`, at the `Ctx` level (`install_module_lazy` builds each item on first use). |
| Python | `lumen_py::bind::module_object::<M>(&mut interp)` | A module registered in `sys.modules`, so `import <name>` works. |
| Python | `lumen_py::bind::install_module::<M>(&mut interp, &module)` | The items added to an existing module. |
| Luau | `lumen_luau::bind::install_module::<M>(&mut rt, Some("<name>"))` | A global table `<name>`. |
| Luau | `install_module::<M>(&mut rt, None)` | The functions merged into the globals, as the base library is. |
| Luau | `lumen_luau::bind::register_module::<M>(&mut rt)` | No global: `require("<name>")` returns the module. |

Luau's `require` returns a native module registered under that name (`register_module`, or
`install_module` with a name) before it looks for a file relative to `Runtime::script_dir`. A JS module is an object, not an ES module specifier; wiring it to
`import` is the job of the loader you use.

A single op can be installed without a module: `#[op] fn clamp` generates `clamp::Op` and
`clamp::DESC`, and the hosts have helpers for it (`engine.define_fn::<clamp::Op>()` in JS).

## Operations

`#[op]` on a free function declares a native. The options are `name = ".."`, `rename(..)`,
`only(..)`, `skip(..)`, `coerce`, `async` and `hint(..)`; the rest of this section is about the
signature.

### Parameters

Named parameters are positional-only unless marked. The attributes go on the parameter:

| Declaration | Meaning |
|---|---|
| `x: f64` | Required, positional-only. |
| `#[kw] lo: f64` | Positional or keyword. |
| `#[kwonly] hi: f64` | Keyword-only. |
| `#[default(0.0)] lo: f64` | Optional; the expression is the default and is shown in the signature. |
| `greeting: Option<String>` | Optional when trailing; the host's none value (`undefined` / `null`, `None`, `nil`) is `None`. |
| `#[varargs] xs: Vec<f64>` or `&[Value]` | The remaining positional arguments. |
| `#[varkw] kw: Vec<(String, T)>` | The extra keyword arguments (hosts with keywords). |
| `Passed<T>` | Tells an omitted argument from every passed value, `None` included. |

The descriptor keeps what the hosts need: `min_pos` is the number of required positional parameters
and `max_pos` the number that may be passed positionally. For `clamp`:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```rust
#[test]
fn descriptors_are_neutral() {
    let desc = &geometry::clamp::DESC;
    assert_eq!(desc.name, "clamp");
    assert_eq!((desc.min_pos, desc.max_pos), (1, 2));
    let params: Vec<_> = desc.params.iter().map(|p| (p.name, p.kind, p.default)).collect();
    assert_eq!(
        params,
        [
            ("x", ParamKind::PosOnly, None),
            ("lo", ParamKind::PosOrKw, Some("0.0")),
            ("hi", ParamKind::KwOnly, Some("1.0")),
        ]
    );
}
```

How each host binds them:

- **JS** has no keywords. Every named parameter is positional, in declaration order, so
  `#[kw]` and `#[kwonly]` only matter to hosts that have keywords. An omitted or `undefined`
  argument takes the default. Extra arguments are ignored. `length` of the function is `min_pos`.
- **Python** uses CPython's binder and wording: positional-only, keyword and keyword-only rules,
  `takes at most N positional arguments`, and a `__text_signature__` built from the descriptor.
- **Luau** has no keywords either: every named parameter, `#[kwonly]` included, is positional.
  Extra arguments are ignored, as in Lua, and an explicit `nil` for an optional parameter takes
  its default.

A few more declarations, one per shape:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```rust
#[op]
pub fn hypot(x: f64, y: f64) -> f64 {
    x.hypot(y)
}
```
<!-- from: crates/lumen-bind/tests/guide.rs -->
```rust
#[op]
pub fn greet(name: &str, greeting: Option<String>) -> String {
    format!("{}, {name}!", greeting.as_deref().unwrap_or("Hello"))
}
```
<!-- from: crates/lumen-bind/tests/guide.rs -->
```rust
#[op]
pub fn total(#[varargs] xs: Vec<f64>) -> f64 {
    xs.iter().sum()
}
```
<!-- from: crates/lumen-bind/tests/guide.rs -->
```rust
#[op]
pub fn divmod(a: i64, b: i64) -> NativeResult<(i64, i64)> {
    if b == 0 {
        return Err(NativeError::zero_division("division by zero"));
    }
    Ok((a.div_euclid(b), a.rem_euclid(b)))
}
```

JS:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```js
assert(params.hypot(3, 4) === 5);
assert(params.hypot.length === 2);
assert(params.greet("lumen") === "Hello, lumen!");
assert(params.greet("lumen", "Hi") === "Hi, lumen!");
assert(params.greet.length === 1);
assert(params.total(1, 2, 3.5) === 6.5);
assert(params.total.length === 0);
assert(params.nth([10, 20, 30], 0) === 10);
assert(params.nth([10, 20, 30], -1) === 30);
assert(params.nth([10, 20, 30], 3) === undefined);
assert(params.position([10, 20, 30], 20) === 1);
assert(params.byte_sum(new Uint8Array([1, 2, 3])) === 6);
const buf = new Uint8Array(3);
assert(params.fill(buf, 7) === 3 && buf[2] === 7);
assert(params.divmod(7, 2).join() === "3,1");
try { params.divmod(1, 0); assert(false); } catch (e) { assert(e instanceof RangeError); }
try { params.hypot("a", 1); assert(false); } catch (e) {
    assert(e instanceof TypeError && e.message === "hypot: argument 1 (x) must be a number");
}
try { params.hypot(1); assert(false); } catch (e) {
    assert(e.message === "hypot: argument 2 (y) is required");
}
```

Python:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```python
import params
assert params.hypot(3, 4) == 5.0
assert params.hypot.__text_signature__ == "($module, x, y, /)"
assert params.greet("lumen") == "Hello, lumen!"
assert params.greet("lumen", "Hi") == "Hi, lumen!"
assert params.total(1, 2, 3.5) == 6.5
assert params.total.__text_signature__ == "($module, *xs)"
assert params.nth([10, 20, 30], 0) == 10.0
assert params.nth([10, 20, 30], -1) == 30.0
assert params.nth([10, 20, 30], 3) is None
assert params.position([10, 20, 30], 20) == 1
assert params.byte_sum(b"\x01\x02\x03") == 6
buf = bytearray(3)
assert params.fill(buf, 7) == 3 and buf == bytearray(b"\x07\x07\x07")
assert params.divmod(7, 2) == (3, 1)
try:
    params.divmod(1, 0)
except ZeroDivisionError:
    pass
else:
    raise AssertionError
try:
    params.hypot("a", 1)
except TypeError as e:
    assert str(e) == "must be real number, not str"
try:
    params.hypot(1)
except TypeError as e:
    assert str(e) == "hypot expected 2 arguments, got 1"
```

Luau:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```lua
assert(params.hypot(3, 4) == 5)
assert(params.greet("lumen") == "Hello, lumen!")
assert(params.greet("lumen", "Hi") == "Hi, lumen!")
assert(params.greet("lumen", nil) == "Hello, lumen!")
assert(params.total(1, 2, 3.5) == 6.5)
assert(params.nth({10, 20, 30}, 1) == 10)
assert(params.nth({10, 20, 30}, -1) == 30)
assert(params.nth({10, 20, 30}, 0) == nil)
assert(params.nth({10, 20, 30}, 4) == nil)
assert(params.position({10, 20, 30}, 20) == 2)
assert(params.byte_sum("\1\2\3") == 6)
local buf = buffer.create(3)
assert(params.fill(buf, 7) == 3 and buffer.readu8(buf, 2) == 7)
local q, r = params.divmod(7, 2)
assert(q == 3 and r == 1)
local ok, err = pcall(params.divmod, 1, 0)
assert(not ok and tostring(err) == "division by zero" and err.kind == "zero_division")
local ok2, err2 = pcall(params.hypot, "a", 1)
assert(err2 == "invalid argument #1 to 'hypot' (number expected, got string)")
local ok3, err3 = pcall(params.hypot, 1)
assert(err3 == "missing argument #2 to 'hypot' (number expected)")
assert(params.hypot(3, 4, "extra arguments are ignored") == 5)
local bytes = buffer.create(3)
buffer.writeu8(bytes, 0, 5)
assert(params.byte_sum(bytes) == 5)
local ok4, err4 = pcall(params.byte_sum, {})
assert(not ok4 and err4 == "invalid argument #1 to 'byte_sum' (string or buffer expected, got table)")
local ok5, err5 = pcall(params.fill, "abc", 7)
assert(not ok5 and err5 == "invalid argument #1 to 'fill' (buffer expected, got string)")
```

The messages are the host's own. JS names the function and the parameter
(`hypot: argument 1 (x) must be a number`), Python uses CPython's wording
(`hypot expected 2 arguments, got 1`, `must be real number, not str`), and Luau uses
`luaL_argerror`'s (`invalid argument #1 to 'hypot' (number expected, got string)`,
`missing argument #2 to 'hypot' (number expected)`).

### Receivers and injected parameters

Some parameters are not script arguments:

- `&mut Ctx` is the engine context (`Host::Ctx`): `lumen::embed::Ctx` in JS,
  `lumen_py::Interp` in Python, `lumen_luau::LuauCtx` in Luau. Taking it ties the declaration
  to that host and lets the native run script code.
- `This<T>` is the receiver as a host value, for a receiver that is not borrowed as `&self` or `&mut self`.
- `&State<T>` and `&mut State<T>` are typed per-engine state the embedder installed (every host
  implements `StateHost`; see [State](#state)).
- `Callback<'_>` is a script function the native calls while it runs (see
  [Callbacks](#callbacks)); it is a script argument, not injected.

### Results and errors

A result is any type that converts for the host: the neutral types, `()` (nothing), tuples,
`Vec<T>`, `Option<T>`, class instances by value, and `Result<T, E>`.

- A tuple is a JS array, a Python tuple and multiple Luau return values (a tuple nested in a list or
  tuple becomes a table in Luau).
- `Option::None` is `undefined`, `None` and `nil`.
- `()` is `undefined`, `None` and no values.

`E` in `Result<T, E>` is `NativeError` (mapped once per host), `String` or `&'static str` (a
runtime error with that message), `std::io::Error`, or a host error type. `NativeError` has a kind,
a message, an optional `code` and extra properties. Each host maps the kind:

| Constructor (kind) | JS | Python | Luau `err.kind` |
|---|---|---|---|
| `type_error` | `TypeError` | `TypeError` | `"type"` |
| `value_error` | `RangeError` | `ValueError` | `"value"` |
| `overflow` | `RangeError` | `OverflowError` | `"overflow"` |
| `index_error` | `RangeError` | `IndexError` | `"index"` |
| `key_error` | `Error` | `KeyError` | `"key"` |
| `zero_division` | `RangeError` | `ZeroDivisionError` | `"zero_division"` |
| `runtime`, `String`, `&str` | `Error` | `RuntimeError` | `"runtime"` |
| `buffer_error` | `TypeError` | `BufferError` | `"buffer"` |
| `memory` | `RangeError` | `MemoryError` | `"memory"` |
| `not_implemented` | `Error` | `NotImplementedError` | `"not_implemented"` |
| `os(errno, msg)` | `Error` | `OSError` or a subclass by errno (`FileNotFoundError` for 2), with `errno` | `"os"`, with `errno` |
| `named("SyntaxError", msg)` | that class, when the realm has it | `RuntimeError` | the class name (`"SyntaxError"`) |

`with_code("ERR_..")` sets `err.code` in all three hosts (an own property in JS, an attribute of
the exception in Python, a field in Luau); `with_prop` sets further properties the same way. A
`std::io::Error` carries its errno and a POSIX code (`ENOENT`) when it has them; one without an OS
errno (built with `io::Error::new`) still gets the errno of its code in Python
(`FileNotFoundError`, `errno` 2), and a plain `OSError` when it has neither.

In Luau a native error is a table with `message`, `kind`, `code`, `errno` (OS errors) and the
error's properties, whose `tostring` is the message text, so `tostring(err)` reads exactly what
the other hosts' messages say. Being a table, it gets no `chunk:line:` prefix. Argument errors
(`invalid argument #1 to ..`) stay strings, as `luaL_argerror`'s are.

`E` may also be the host's own error: `OpError` in JS (any error class, or a thrown value passed
through), `Obj` in Python (an exception already raised; the alias `R<T>` is `Result<T, Obj>`),
`LuauError` in Luau (`LResult<T>`).

The `errors` module raises every kind:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```rust
#[lumen_bind::module(name = "errors")]
pub mod errors {
    use super::*;

    #[op]
    pub fn fail(kind: &str) -> NativeResult<()> {
        Err(match kind {
            "type" => NativeError::type_error("bad type"),
            "value" => NativeError::value_error("bad value"),
            "overflow" => NativeError::overflow("too big"),
            "index" => NativeError::index_error("bad index"),
            "key" => NativeError::key_error("bad key"),
            "zero" => NativeError::zero_division("bad divisor"),
            "runtime" => NativeError::runtime("bad state"),
            "buffer" => NativeError::buffer_error("bad buffer"),
            "memory" => NativeError::memory("no memory"),
            "unsupported" => NativeError::not_implemented("not here"),
            "os" => NativeError::os(2, "no such file"),
            "named" => NativeError::named("SyntaxError", "bad syntax"),
            _ => NativeError::runtime("unknown kind"),
        })
    }

    #[op]
    pub fn with_code() -> NativeResult<()> {
        Err(NativeError::value_error("out of range").with_code("ERR_OUT_OF_RANGE"))
    }

    #[op]
    pub fn parse(text: &str) -> Result<i32, String> {
        text.trim().parse::<i32>().map_err(|e| format!("cannot parse {text:?}: {e}"))
    }

    #[op]
    pub fn missing() -> Result<(), std::io::Error> {
        Err(std::io::Error::new(std::io::ErrorKind::NotFound, "gone"))
    }
}
```

JS:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```js
const seen = {};
for (const kind of ["type", "value", "overflow", "index", "key", "zero", "runtime",
                    "buffer", "memory", "unsupported", "os", "named"]) {
    try { errors.fail(kind); } catch (e) { seen[kind] = e.name; }
}
assert(JSON.stringify(seen) === JSON.stringify({
    type: "TypeError", value: "RangeError", overflow: "RangeError", index: "RangeError",
    key: "Error", zero: "RangeError", runtime: "Error", buffer: "TypeError",
    memory: "RangeError", unsupported: "Error", os: "Error", named: "SyntaxError",
}));
try { errors.with_code(); } catch (e) { assert(e.code === "ERR_OUT_OF_RANGE"); }
try { errors.parse("x"); } catch (e) { assert(e.name === "Error" && e.message.startsWith("cannot parse")); }
```

Python:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```python
import errors
seen = {}
for kind in ["type", "value", "overflow", "index", "key", "zero", "runtime",
             "buffer", "memory", "unsupported", "os", "named"]:
    try:
        errors.fail(kind)
    except BaseException as e:
        seen[kind] = type(e).__name__
assert seen == {
    "type": "TypeError", "value": "ValueError", "overflow": "OverflowError",
    "index": "IndexError", "key": "KeyError", "zero": "ZeroDivisionError",
    "runtime": "RuntimeError", "buffer": "BufferError", "memory": "MemoryError",
    "unsupported": "NotImplementedError", "os": "FileNotFoundError", "named": "RuntimeError",
}, seen
try:
    errors.fail("os")
except OSError as e:
    assert e.errno == 2
try:
    errors.parse("x")
except RuntimeError as e:
    assert str(e).startswith("cannot parse")
try:
    errors.with_code()
except ValueError as e:
    assert e.code == "ERR_OUT_OF_RANGE"
try:
    errors.missing()
except FileNotFoundError as e:
    assert e.errno == 2 and e.code == "ENOENT"
else:
    raise AssertionError
```

Luau:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```lua
for _, kind in {"type", "value", "key", "os", "named"} do
    local ok, err = pcall(errors.fail, kind)
    assert(not ok and type(err) == "table" and err.kind == (kind == "named" and "SyntaxError" or kind))
end
local _, err = pcall(errors.fail, "value")
assert(tostring(err) == "bad value" and err.message == "bad value")
local _, os_err = pcall(errors.fail, "os")
assert(os_err.errno == 2 and tostring(os_err) == "no such file")
local _, coded = pcall(errors.with_code)
assert(coded.code == "ERR_OUT_OF_RANGE" and coded.kind == "value")
local _, missing = pcall(errors.missing)
assert(missing.kind == "os" and missing.code == "ENOENT")
local _, from_luau = pcall(function() errors.fail("value") end)
assert(tostring(from_luau) == "bad value")
```

## Types

These convert in every host through one definition each (`crates/lumen-bind/src/convert.rs`). The
host decides how strict the conversion is:

| Rust type | JS | Python | Luau |
|---|---|---|---|
| `f64`, `f32` | Number only (`TypeError` otherwise) | `float` or anything with `__float__` / `__index__` | number, or a string that parses as one |
| `i8`..`i32`, `u8`..`u32` | Number, wrapped modulo 2^n like ToInt32 / ToUint32 (Web IDL) | exact `int`; `OverflowError` out of range | exact integral number; `number out of range` / `number has no integer representation` otherwise |
| `i64`, `u64`, `isize`, `usize` | a safe integer or a BigInt in range (`RangeError` otherwise); a result above 2^53 is a `RangeError` | exact `int`; `OverflowError` out of range | an integral number up to 2^53 in magnitude and in range (argument error otherwise); a result beyond 2^53 is an `overflow` error |
| `BigInt` | BigInt, or an integral Number; results are BigInt | `int` | an integral number up to 2^53; a result beyond it is an `overflow` error |
| `bool` | `true` / `false` only (`TypeError`), unless `coerce` | truthiness | truthiness (only `nil` and `false` are false) |
| `&str`, `String`, `Cow<str>` | string only, unless `coerce` | `str` only | string, or a number converted to text; must be UTF-8 |
| `char` | a string of one character (`RangeError` otherwise) | a `str` of one character (`ValueError` otherwise) | a string of one character |
| `&[u8]`, `Vec<u8>` | `ArrayBuffer`, typed array or `DataView` | any buffer-protocol object | a string (numbers convert) or a `buffer` |
| `&mut [u8]` | writable `ArrayBuffer`, typed array or `DataView` | writable buffer (`bytearray`, writable `memoryview`) | a `buffer` (a string is immutable) |
| `Vec<u8>` result | `Uint8Array` | `bytes` | string |
| `Vec<T>` argument | an `Array` | any iterable | a table (the array part) |
| `Vec<T>` result | `Array` | `list` | table |
| `Option<T>` | `undefined` or `null` is `None` | `None` | `nil` |
| `(A, B)` | array | tuple | multiple values |
| `#[class]` `&T`, `&mut T` | an instance (of `T` or a subclass) | an instance (of `T` or a subclass) | an instance (of `T` or a subclass) |
| `Index` | 0-based, negative from the end | 0-based, negative from the end | 1-based, negative from the end |
| `Callback<'_>` | a function | any callable | a function, or a value with `__call` |

Byte slices are zero-copy views of the script's buffer, valid for the call. A native that runs
script code while holding one (it took `&mut Ctx`) gets host-specific protection: JS detaches the
borrowed view from script's eyes (length 0) during the call, Python exports the buffer so it cannot
be resized (`BufferError`). A `#[class]` borrow is exclusive for `&mut`: using the same instance
again while it is borrowed (a callback that touches the same object) is an error, never
aliasing (`object is already in use` in Luau).

A `#[op(coerce)]` asks the host for its lenient conversions instead of type errors: in JS
`ToNumber`, `ToString` and `ToBoolean`; in Luau the conversions of Luau's own C library
(`luaL_checkinteger` truncates, `luaL_checkunsigned` wraps, out of range saturates, and `&[u8]`
takes only strings), which the standard library natives declare. Python has no lenient mode.

The conversions above, one host at a time:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```rust
#[lumen_bind::module(name = "kinds")]
pub mod kinds {
    use super::*;

    #[op]
    pub fn ints(a: i32, b: u32, c: i64, d: u8) -> (i32, u32, i64, u8) {
        (a, b, c, d)
    }

    #[op]
    pub fn big(x: BigInt) -> BigInt {
        x
    }

    #[op]
    pub fn max_i64() -> i64 {
        i64::MAX
    }

    #[op]
    pub fn flag(b: bool) -> bool {
        b
    }

    #[op]
    pub fn joined(a: &str, b: String, c: std::borrow::Cow<str>) -> String {
        format!("{a}{b}{c}")
    }

    #[op]
    pub fn bytes() -> Vec<u8> {
        vec![1, 2, 3]
    }

    #[op(coerce)]
    pub fn coerced(x: f64, s: String, b: bool) -> String {
        format!("{x}|{s}|{b}")
    }
}
```

JS:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```js
assert(kinds.ints(2 ** 32 + 5, -1, 2 ** 53 - 1, 300).join() === "5,4294967295,9007199254740991,44");
try { kinds.ints(1, 1, 1.5, 1); assert(false); } catch (e) {
    assert(e instanceof RangeError && e.message === "ints: argument 3 (c) must be a safe integer");
}
assert(typeof kinds.big(5n) === "bigint");
try { kinds.max_i64(); assert(false); } catch (e) { assert(e instanceof RangeError); }
try { kinds.flag(0); assert(false); } catch (e) { assert(e instanceof TypeError); }
try { kinds.joined(1, "b", "c"); assert(false); } catch (e) { assert(e instanceof TypeError); }
assert(kinds.joined("a", "b", "c") === "abc");
const bytes = kinds.bytes();
assert(bytes instanceof Uint8Array && bytes.join() === "1,2,3");
assert(kinds.coerced("4.5", 12, "") === "4.5|12|false");
```

Python:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```python
import kinds as t
assert t.ints(1, 2, 3, 4) == (1, 2, 3, 4)
for bad in [(2**31, 1, 1, 1), (1, -1, 1, 1), (1, 1, 2**63, 1), (1, 1, 1, 300)]:
    try:
        t.ints(*bad)
    except OverflowError:
        pass
    else:
        raise AssertionError(bad)
try:
    t.ints(1, 1, 1.5, 1)
except TypeError as e:
    assert str(e) == "'float' object cannot be interpreted as an integer"
assert t.big(2**100) == 2**100
assert t.max_i64() == 2**63 - 1
assert t.flag(0) is False and t.flag("x") is True
assert t.bytes() == b"\x01\x02\x03"
```

Luau:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```lua
local a, b, c, d = kinds.ints(-5, 4294967295, 2 ^ 53, 255)
assert(a == -5 and b == 4294967295 and c == 2 ^ 53 and d == 255)
for _, bad in {{2 ^ 31, 1, 1, 1}, {1, -1, 1, 1}, {1, 1, 2 ^ 53 + 2, 1}, {1, 1, 1, 300}} do
    local ok, err = pcall(kinds.ints, unpack(bad))
    assert(not ok and string.find(err, "(number out of range)", 1, true))
end
local ok, err = pcall(kinds.ints, 1, 1, 1.5, 1)
assert(not ok and err == "invalid argument #3 to 'ints' (number has no integer representation)")
assert(kinds.big(5) == 5)
local ok2, err2 = pcall(kinds.max_i64)
assert(not ok2 and err2.kind == "overflow")
assert(kinds.flag(0) == true and kinds.flag(nil) == false)
assert(kinds.joined(1, "b", "c") == "1bc")
assert(kinds.bytes() == "\1\2\3")
```

### Positions: `Index`

A position in a sequence is neutral of the host's base. `Index(k)`: a non-negative value is a
0-based offset from the start; a negative value counts from the end (`-1` is the last element).
JS and Python pass it through. Luau is 1-based, so an argument `k > 0` becomes `Index(k - 1)` and a
result `Index(i)` becomes `i + 1`; Luau's `0`, the position before the first, is
`Index::BEFORE_START`. `index.resolve(len)` gives the 0-based offset (below 0 before the start,
`len` or more past the end) and `index.clamp(len)` clamps it to `0..=len`.

<!-- from: crates/lumen-bind/tests/guide.rs -->
```rust
#[op]
pub fn nth(items: Vec<f64>, at: Index) -> Option<f64> {
    let i = at.resolve(items.len());
    (0..items.len() as i64).contains(&i).then(|| items[i as usize])
}
```
<!-- from: crates/lumen-bind/tests/guide.rs -->
```rust
#[op]
pub fn position(items: Vec<f64>, x: f64) -> Option<Index> {
    items.iter().position(|&y| y == x).map(|i| Index(i as i64))
}
```

`nth({10, 20, 30}, 1)` is `10` in Luau and `nth([10, 20, 30], 0)` is `10` in JS and Python; position `0`
in Luau and position `3` anywhere are past the ends, so the result is `None`. Never write the
`- 1` yourself: it would be wrong on the 0-based hosts.

### Buffers, strings and big integers

- Text is UTF-8 in Rust. JS and Python strings convert to and from it (JS strings with lone
  surrogates use the engine's own smuggling, see `lumen_common::smuggle`).
- Shared byte codecs, formats and big integers live in `lumen-common`; bind them from there
  instead of writing a second implementation per language.

## Static types, enumerations and records

A host for a statically typed language (Pascal) needs to know what every parameter, result and
constant *is*, and it has names for things the dynamic hosts never see: enumerations, sets of
them and records. The macros record all of it in the descriptors; JS, Python and Luau convert the
same declarations through the neutral primitives and ignore the rest. The examples are quoted from
[`crates/lumen-bind/tests/types.rs`](../crates/lumen-bind/tests/types.rs):

```sh
cargo test -p lumen-bind --test types
```

With the `types` cargo feature of `lumen-bind` the macros fill `Param::ty`, `FnDesc::ret`,
`ConstItem::ty` and the fields of a record with the static type of the Rust type, a
[`Ty`](../crates/lumen-bind/src/types.rs): `Int` (with its `IntKind`), `Float`, `Bool`, `Str`,
`Bytes`, `Option`, `List`, `Tuple`, `Class`, `Enum`, `Set`, `Record`, `Void`, and `Any` for a type
that has no static type (a host's own value type, `Data`, an overload). A `Result<T, E>` has the
type of `T`; `&T` and `&mut T` that of `T`. Without the feature every type is `Ty::Any`, so a
build that has no statically typed host pays nothing. `ClassDesc::base` names the class of
`extends = Base`, and `ModuleItems::types` lists the `#[enumeration]` and `#[record]` declarations
of a module.

<!-- from: crates/lumen-bind/tests/types.rs -->
```rust
let pick = &kinds::pick::DESC;
assert!(matches!((pick.params[1].ty)(), Ty::Set(e) if e.name == "Color"));
assert!(matches!((pick.ret)(), Ty::Enum(e) if e.name == "Color"));
```

`#[enumeration]` declares a fieldless enum whose discriminants are 0 to 255 (a compile-time
assertion checks it; the type derives `Clone` and `Copy`). A static host shows each value as
`prefix` plus the variant name, or the `#[name("..")]` of the variant verbatim, and
`EnumDesc::values` lists the shown names with their ordinals. Every other host converts the enum
as its integer ordinal through `Host::to_enum` / `Host::from_enum`, and a value that is not an
ordinal is a value error. An `EnumSet<T>` is a set of the values, one bit per ordinal;
`Host::to_set` / `Host::from_set` default to a bit mask of the first 64 ordinals.

<!-- from: crates/lumen-bind/tests/types.rs -->
```rust
#[enumeration(prefix = "ps")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Align {
    Left,
    #[name("psMiddle")]
    Center,
    Right = 5,
}
```

<!-- from: crates/lumen-bind/tests/types.rs -->
```rust
assert_eq!(
    desc.values,
    &[("psLeft", 0), ("psMiddle", 1), ("psRight", 5)]
);
```

<!-- from: crates/lumen-bind/tests/types.rs -->
```rust
#[op]
pub fn complement(s: EnumSet<Align>) -> EnumSet<Align> {
    Align::DESC
        .values
        .iter()
        .filter_map(|(_, n)| Align::from_ordinal(*n))
        .filter(|a| !s.contains(*a))
        .collect()
}
```

<!-- from: crates/lumen-bind/tests/types.rs -->
```js
assert(paint.successor(0) === 1);
assert(paint.complement(1) === 34);
try { paint.successor(2); assert(false); } catch (e) {
    assert(e instanceof RangeError && e.message === "2 is not a value of Align");
}
```

`#[record]` declares a struct with named fields as a record (`#[name("..")]` on a field gives it
the name both spellings of `Field` use). It converts on the hosts that implement `RecordHost`
(JS today), field by field through `RecordHost::field_at` and `RecordHost::record_of`; a field
the script leaves out converts like a missing argument, so an `Option` field is `None`. Field
types must be owned types.

<!-- from: crates/lumen-bind/tests/types.rs -->
```rust
#[record]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Rect {
    x: f64,
    y: f64,
    #[name("w")]
    width: f64,
    height: f64,
    label: Option<String>,
}

#[op]
pub fn grow(r: Rect, by: f64) -> Rect {
    Rect {
        width: r.width + by,
        height: r.height + by,
        ..r
    }
}
```

<!-- from: crates/lumen-bind/tests/types.rs -->
```js
assert(shapes.area({ x: 0, y: 0, w: 3, height: 4 }) === 12);
const r = shapes.grow({ x: 1, y: 2, w: 3, height: 4, label: "a" }, 1);
assert(r.x === 1 && r.w === 4 && r.height === 5 && r.label === "a");
```

A host named `"pascal"` (`hosts::Pascal`) is known by name: `rename(pascal = "..")`, `only(pascal)` and
`skip(pascal)` work like the other hosts' options.

### Parameters written back: Var and Out

A `&mut Var<T>` parameter is a `var` parameter: it converts from its argument like a `T`, the fn
changes it, and the new value goes back to the caller. A `&mut Out<T>` parameter is an `out`
parameter: it starts as `T::default()`, never reads its argument, and is optional when no required
parameter follows it. Both are positional, count among the named parameters, and are for plain
functions, methods and static members that are not `async`. `Param::mode` says which a parameter
is, and `Param::ty` is the type of `T`.

<!-- from: crates/lumen-bind/tests/types.rs -->
```rust
let swap = &paint::swap::DESC;
assert_eq!(swap.params[0].mode, Mode::Var);
assert_eq!((swap.min_pos, swap.max_pos), (2, 2));
```

<!-- from: crates/lumen-bind/tests/types.rs -->
```rust
#[op]
pub fn swap(a: &mut Var<i32>, b: &mut Var<i32>) {
    std::mem::swap(&mut a.0, &mut b.0);
}

#[op]
pub fn split(x: f64, whole: &mut Out<i64>, frac: &mut Out<f64>) -> bool {
    whole.0 = x.trunc() as i64;
    frac.0 = x.fract();
    x >= 0.0
}
```

After a successful call the thunk converts the result, then each new value, and hands them to
`Host::ret_vars`. The default makes them one tuple, the result first (none when the fn returns
`()` or a `Result` of `()`), or the single value itself. A host whose language has `var`
parameters overrides it and writes the values back into the caller's variables.

<!-- from: crates/lumen-bind/tests/types.rs -->
```js
assert(paint.swap(1, 2).join() === "2,1");
assert(paint.clamp(5, 0, 3) === 3);
assert(paint.split(2.5).join() === "true,2,0.5");
assert(paint.split.length === 1);
```

<!-- from: crates/lumen-bind/tests/types.rs -->
```python
import paint
assert paint.swap(1, 2) == (2, 1)
assert paint.clamp(5, 0, 3) == 3.0
assert paint.split(2.5) == (True, 2, 0.5)
```

### Indexed properties

`#[index_getter]` and `#[index_setter]` mark the methods of a class that read and write `obj[i]`
(Pascal `obj[i]` on an array property). `#[index_getter(default)]` makes the getter the default
property of the class. They are ordinary instance methods with `flags::INDEX_GET`,
`flags::INDEX_SET` and `flags::INDEX_DEFAULT` set, so a host without indexed properties exposes
them as the methods they are; they take the same options as `#[method]`. The getter takes the
index (and any further indices), the setter the indices and then the value.

<!-- from: crates/lumen-bind/tests/types.rs -->
```rust
#[class]
pub struct Grid {
    cells: Vec<f64>,
}

#[methods]
impl Grid {
    #[constructor]
    fn new(n: usize) -> Grid {
        Grid {
            cells: vec![0.0; n],
        }
    }

    #[index_getter(default)]
    fn cell(&self, i: usize) -> f64 {
        self.cells.get(i).copied().unwrap_or(0.0)
    }

    #[index_setter]
    fn put(&mut self, i: usize, v: f64) {
        if let Some(c) = self.cells.get_mut(i) {
            *c = v;
        }
    }
}
```

<!-- from: crates/lumen-bind/tests/types.rs -->
```js
const grid = new shapes.Grid(3);
grid.put(1, 4.5);
assert(grid.cell(1) === 4.5);
```

<!-- from: crates/lumen-bind/tests/types.rs -->
```rust
assert!(cell.has(flags::INDEX_GET) && cell.has(flags::INDEX_DEFAULT));
assert!(put.has(flags::INDEX_SET) && !put.has(flags::INDEX_DEFAULT));
```

## Classes

`#[class]` on a struct and `#[methods]` on its impl block declare a native class. The struct is the
instance state; any Rust type works.

<!-- from: crates/lumen-bind/tests/guide.rs -->
```rust
#[lumen_bind::module(name = "shapes")]
pub mod shapes {
    use super::*;

    #[constant(name = "UNIT")]
    const UNIT: f64 = 1.0;

    #[class]
    pub struct Point {
        x: f64,
        y: f64,
    }

    #[methods]
    impl Point {
        #[constructor]
        fn new(x: f64, #[default(0.0)] y: f64) -> Point {
            Point { x, y }
        }

        #[getter]
        fn x(&self) -> f64 {
            self.x
        }

        #[setter(name = "x")]
        fn set_x(&mut self, x: f64) {
            self.x = x;
        }

        fn scale(&mut self, k: f64) {
            self.x *= k;
            self.y *= k;
        }

        fn dist_to(&self, other: &Point) -> f64 {
            (self.x - other.x).hypot(self.y - other.y)
        }

        fn origin() -> Point {
            Point { x: 0.0, y: 0.0 }
        }

        #[proto(repr)]
        fn repr(&self) -> String {
            format!("Point({}, {})", self.x, self.y)
        }

        #[proto(add)]
        fn add(&self, other: &Point) -> Point {
            Point { x: self.x + other.x, y: self.y + other.y }
        }

        #[proto(eq)]
        fn eq(&self, other: &Point) -> bool {
            self.x == other.x && self.y == other.y
        }

        #[proto(len)]
        fn len(&self) -> usize {
            2
        }

        #[proto(getitem)]
        fn getitem(&self, at: Index) -> NativeResult<f64> {
            match at.resolve(2) {
                0 => Ok(self.x),
                1 => Ok(self.y),
                _ => Err(NativeError::index_error("Point index out of range")),
            }
        }
    }
}
```

Member attributes on a method inside `#[methods]`:

| Attribute | Meaning |
|---|---|
| `#[constructor]` | Creates an instance. Without one the class cannot be constructed from script. |
| `#[getter]`, `#[setter]` | A property. `#[getter(name = "type")]` names it. A setter named `set_x` is the property `x` in JS and Python. |
| `#[method(..)]` | A plain method (the attribute is optional); takes the function options. |
| `#[classmethod]` | Receives the class as `This<_>`. |
| `#[proto(name)]` | A neutral protocol hook (below). |
| `#[constant(name = "..")]` | On an associated `const`: a class constant (JS only). |
| `#[skip]` | Not exposed. |

A method with a receiver (`&self`, `&mut self`, `This<_>`) is an instance method; one without is
static (`origin()`). Class options: `name`, `rename`, `only`, `skip`, `module = ".."` (the module a
Python class reports), `generic`, `extends = Base` and `hint(..)`.

### Calling a class from each host

| Rust member | JS | Python | Luau |
|---|---|---|---|
| `#[constructor] fn new(x, y = 0.0)` | `new shapes.Point(x, y)`; `Point.length` is 1 | `Point(x, y)`; `__text_signature__` is `(x, y=0.0, /)` | `shapes.Point.new(x, y)` |
| `#[getter] fn x` | property `p.x` | property `p.x` | property `p.x` |
| `#[setter(name = "x")] fn set_x` | `p.x = v` | `p.x = v` | `p.x = v` |
| `fn scale(&mut self, k)` | `p.scale(k)` | `p.scale(k)` | `p:scale(k)` |
| `fn dist_to(&self, other)` | `p.distTo(q)` | `p.dist_to(q)` | `p:dist_to(q)` |
| static `fn origin()` | `Point.origin()` | `Point.origin()` | `Point.origin()` |
| `#[proto(repr)]` | `String(p)` (`toString`, when there is no `str`) | `repr(p)` | `tostring(p)` |
| `#[proto(len)]` | `p.length` | `len(p)` | `#p` |
| `#[proto(getitem)]` with an `Index` | `p[0]` | `p[0]` | `p[1]` |
| `#[proto(add)]` | method `p.add(q)` | `p + q` | `p + q` |
| `#[proto(eq)]` | method `p.eq(q)` | `p == q` | `p == q` |

JS member names are camelCased (`dist_to` is `distTo`); Python and Luau keep the Rust name. A
getter is a property in every host, and a setter assigns the property named after the Rust
function without its `set_` prefix (`fn set_x` sets `x`). In Luau the class metatable's `__index`
looks up methods first, then getters, then `getitem`; `__newindex` calls the setter, then
`setitem`, and otherwise fails with `'x' is not a settable property of Point`. Luau instances are
userdata whose `typeof` is the class name.

JS:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```js
const p = new shapes.Point(3, 4);
assert(p.x === 3);
p.x = 6;
p.scale(2);
assert(p.x === 12 && p[1] === 8 && p.length === 2);
assert(new shapes.Point(1).distTo(new shapes.Point(4, 4)) === 5);
assert(shapes.Point.origin().x === 0);
assert(shapes.UNIT === 1);
assert(shapes.Point.length === 1);
assert(Object.getOwnPropertyNames(shapes.Point.prototype).join() === "constructor,scale,distTo,toString,add,eq,x,length");
assert(String(p) === "Point(12, 8)" && p.add(p).eq(new shapes.Point(24, 16)));
try { shapes.Point(1); assert(false); } catch (e) { assert(e instanceof TypeError); }
try { shapes.Point.prototype.scale.call({}, 2); assert(false); } catch (e) {
    assert(e.message === "Point.scale: illegal invocation (receiver is not a Point)");
}
```

Python:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```python
from shapes import Point, UNIT
p = Point(3, 4)
assert p.x == 3.0
p.x = 6
p.scale(2)
assert p.x == 12.0 and p[1] == 8.0 and len(p) == 2
assert Point(1).dist_to(Point(4, 4)) == 5.0
assert Point.origin().x == 0.0
assert UNIT == 1.0
assert repr(p) == "Point(12, 8)"
assert p + p == Point(24, 16)
assert Point.__text_signature__ == "(x, y=0.0, /)"
assert Point.scale.__text_signature__ == "($self, k, /)"
assert Point.__module__ == "shapes" and Point.__qualname__ == "Point"
try:
    p[2]
except IndexError as e:
    assert str(e) == "Point index out of range"
try:
    Point.scale({}, 2)
except TypeError as e:
    assert str(e) == "descriptor 'scale' for 'shapes.Point' objects doesn't apply to a 'dict' object"
```

Luau:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```lua
local Point = shapes.Point
local p = Point.new(3, 4)
assert(p.x == 3)
p.x = 6
p:scale(2)
assert(p.x == 12 and p[2] == 8 and #p == 2)
assert(Point.new(1):dist_to(Point.new(4, 4)) == 5)
assert(Point.origin().x == 0)
assert(shapes.UNIT == 1)
assert(tostring(p) == "Point(12, 8)")
assert(tostring(p + p) == "Point(24, 16)")
assert(p == Point.new(12, 8))
assert(typeof(p) == "Point" and type(p) == "userdata")
local ok, err = pcall(function() return p[3] end)
assert(not ok and tostring(err) == "Point index out of range" and err.kind == "index")
local ok2, err2 = pcall(function() return Point.scale({}, 2) end)
assert(string.find(err2, "invalid argument #1 to 'scale' (Point expected, got table)", 1, true))
```

A method called on the wrong receiver fails with the host's own message
(`Point.scale: illegal invocation (receiver is not a Point)`, `descriptor 'scale' for
'shapes.Point' objects doesn't apply to a 'dict' object`,
`invalid argument #1 to 'scale' (Point expected, got table)`).

### Protocol hooks

`#[proto(name)]` declares a method that implements a neutral protocol. The names are in
`lumen_bind::PROTOCOLS` (the macro rejects any other). Each host maps every protocol to its closest
native mechanism, and a protocol with no mechanism becomes an ordinary method under its derived
name, so nothing is dropped:

| Protocol | JS | Python | Luau |
|---|---|---|---|
| `len` | `length` accessor | `__len__` | `__len` |
| `getitem` | indexed read `p[i]` (with `len`; otherwise a method) | `__getitem__` | `__index`, after methods and getters |
| `setitem` | indexed write `p[i] = v` (with `getitem` and `len`) | `__setitem__` | `__newindex`, after setters |
| `iter`, `next` | `[Symbol.iterator]`, `next` | `__iter__`, `__next__` | `__iter` (generalized `for`), stepping `next` until `nil` |
| `str` | `toString` | `__str__` | `__tostring`, and `__concat` through `tostring` |
| `repr` | `[Symbol.for("nodejs.util.inspect.custom")]`, and `toString` when there is no `str` | `__repr__` | `__tostring` when there is no `str` |
| `float`, `int`, `index` | `valueOf` (the first declared), so `a < b`, `a * 2` and `a + 1` use the number | `__float__`, `__int__`, `__index__` | method |
| `eq`, `ne` | method | `__eq__`, `__ne__` | `__eq` (`ne` alone: `__eq` is its negation) |
| `lt`, `le`, `gt`, `ge` | method | `__lt__`, `__le__`, `__gt__`, `__ge__` | `__lt`, `__le`; `gt` / `ge` serve the class value on the right |
| `add`, `sub`, `mul`, `truediv`, `floordiv`, `mod`, `pow` | method | `__add__`, ... | `__add`, `__sub`, `__mul`, `__div`, `__idiv`, `__mod`, `__pow` |
| `radd`, `rsub`, `rmul`, `rtruediv`, `rfloordiv`, `rmod`, `rpow` | method | `__radd__`, ... | the same metamethod, when the class value is the right operand |
| `neg` | method | `__neg__` | `__unm` |
| `call` | method `call` | `__call__` | `__call` |
| `aiter` | `[Symbol.asyncIterator]` | `__aiter__` | method |
| `exit` | `[Symbol.dispose]` and a method | `__exit__` | method |
| every other name (`init`, `delitem`, `contains`, `reversed`, `hash`, `bool`, `i*` operators, bit operators, `copy`, `enter`, `await`, ...) | method | the matching dunder (`__name__`) | method |

JS has no operator overloading, no truthiness hook and no callable objects, so those protocols are
methods there (`a.add(b)`, `a.call(10)`); `valueOf` is the one place arithmetic reaches a JS
native. Luau metamethods receive the operands in source order: a binary metamethod runs the
protocol when the class value is on the left (`a * 2` calls `mul`) and the reflected one when it
is on the right (`2 * a` calls `rmul`), as Python dispatches them, and fails with Luau's arithmetic
error when neither applies.

<!-- from: crates/lumen-bind/tests/guide.rs -->
```rust
#[lumen_bind::module(name = "units")]
pub mod units {
    #[class]
    pub struct Meters(f64);

    #[methods]
    impl Meters {
        #[constructor]
        fn new(value: f64) -> Meters {
            Meters(value)
        }

        #[getter]
        fn value(&self) -> f64 {
            self.0
        }

        #[proto(add)]
        fn add(&self, other: &Meters) -> Meters {
            Meters(self.0 + other.0)
        }

        #[proto(sub)]
        fn sub(&self, other: &Meters) -> Meters {
            Meters(self.0 - other.0)
        }

        #[proto(mul)]
        fn mul(&self, k: f64) -> Meters {
            Meters(self.0 * k)
        }

        #[proto(rmul)]
        fn rmul(&self, k: f64) -> Meters {
            Meters(k * self.0)
        }

        #[proto(neg)]
        fn neg(&self) -> Meters {
            Meters(-self.0)
        }

        #[proto(eq)]
        fn eq(&self, other: &Meters) -> bool {
            self.0 == other.0
        }

        #[proto(lt)]
        fn lt(&self, other: &Meters) -> bool {
            self.0 < other.0
        }

        #[proto(le)]
        fn le(&self, other: &Meters) -> bool {
            self.0 <= other.0
        }

        #[proto(call)]
        fn call(&self, k: f64) -> f64 {
            self.0 * k
        }

        #[proto(float)]
        fn float(&self) -> f64 {
            self.0
        }

        #[proto(repr)]
        fn repr(&self) -> String {
            format!("{} m", self.0)
        }

        #[proto(hash)]
        fn hash(&self) -> i64 {
            self.0 as i64
        }
    }
}
```

Python:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```python
from units import Meters
a, b = Meters(2), Meters(3)
assert (a + b).value == 5.0 and (b - a).value == 1.0
assert (a * 4).value == 8.0 and (4 * a).value == 8.0 and (-a).value == -2.0
assert a == Meters(2) and a != b
assert a < b and a <= b and not b < a and b > a
assert a(10) == 20.0
assert float(a) == 2.0 and repr(a) == "2 m"
assert hash(a) == hash(Meters(2))
```

Luau:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```lua
local a, b = units.Meters.new(2), units.Meters.new(3)
assert((a + b).value == 5 and (b - a).value == 1)
assert((a * 4).value == 8 and (4 * a).value == 8 and (-a).value == -2)
assert(a == units.Meters.new(2) and a ~= b)
assert(a < b and a <= b and not (b < a) and b > a)
assert(a(10) == 20)
assert(tostring(a) == "2 m" and a .. "!" == "2 m!")
assert(a:float() == 2 and a:hash() == units.Meters.new(2):hash())
local ok, err = pcall(function() return a + 1 end)
assert(not ok and string.find(err, "invalid argument #2 to 'add' (Meters expected, got number)", 1, true))
```

JS:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```js
const a = new units.Meters(2), b = new units.Meters(3);
assert(a.add(b).value === 5 && b.sub(a).value === 1 && a.mul(4).value === 8);
assert(a.eq(new units.Meters(2)) && a.lt(b) && a.neg().value === -2 && a.call(10) === 20);
assert(a < b && a * 4 === 8 && a + 1 === 3);
assert(String(a) === "2 m" && `${a}` === "2 m");
assert(typeof a.hash() === "number");
```

### Inheritance

`#[class(extends = Base)]` makes the class a subclass of another `#[class]`. The struct holds the
base instance in a field named `base`. Every host gives the subclass the base's methods, getters
and setters, treats an instance of the subclass as an instance of the base (`instanceof`,
`isinstance`, and a `&Base` parameter accepts it), and lets the base's methods take a subclass
receiver:

- **JS** links the constructors and prototypes.
- **Python** makes the base's type object the subclass's base (`issubclass`, the MRO);
  `hint(py(base = "module.Class"))` still names a Python base class instead, for a native class
  that extends a class written in Python.
- **Luau** installs the base's members, outermost first, under the subclass's own; the base's
  constructor is not inherited. `typeof` is the subclass's name.

Hosts that store instances type-erased find the base part through `Class::view`, which
`extends` generates; `lumen_bind::class_view::<T>` / `class_view_mut::<T>` do it for any host.

<!-- from: crates/lumen-bind/tests/guide.rs -->
```rust
#[lumen_bind::module(name = "family")]
pub mod family {
    #[class]
    pub struct Base {
        n: f64,
    }

    #[methods]
    impl Base {
        #[constructor]
        fn new(n: f64) -> Base {
            Base { n }
        }

        fn base_n(&self) -> f64 {
            self.n
        }

        #[getter]
        fn n(&self) -> f64 {
            self.n
        }

        #[setter]
        fn set_n(&mut self, n: f64) {
            self.n = n;
        }
    }

    #[class(extends = Base)]
    pub struct Derived {
        base: Base,
        m: f64,
    }

    #[methods]
    impl Derived {
        #[constructor]
        fn new(n: f64, m: f64) -> Derived {
            Derived { base: Base { n }, m }
        }

        fn derived_m(&self) -> f64 {
            self.m
        }
    }

    #[op]
    pub fn total(b: &Base) -> f64 {
        b.n
    }
}
```

JS:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```js
const d = new family.Derived(1, 2);
assert(d instanceof family.Base && d instanceof family.Derived);
assert(d.baseN() + d.derivedM() === 3);
assert(family.Base.prototype.baseN.call(d) === 1);
d.n = 5;
assert(d.n === 5 && family.total(d) === 5);
```

Python:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```python
import family
d = family.Derived(1, 2)
assert isinstance(d, family.Base) and issubclass(family.Derived, family.Base)
assert d.base_n() + d.derived_m() == 3.0
assert family.Base.base_n(d) == 1.0
d.n = 5
assert d.n == 5.0 and family.total(d) == 5.0
```

Luau:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```lua
local d = family.Derived.new(1, 2)
assert(typeof(d) == "Derived")
assert(d:base_n() + d:derived_m() == 3)
assert(family.Base.base_n(d) == 1)
d.n = 5
assert(d.n == 5 and family.total(d) == 5)
assert(d.set_n == nil)
local ok, err = pcall(function() d.missing = 1 end)
assert(not ok and string.find(err, "'missing' is not a settable property of Derived", 1, true))
```

## Modules, constants and init

`#[module(name = "..")]` takes `name` and `rename(..)`. Inside it:

- `#[constant(name = "..")]` on a `const` publishes a value; the type converts like a result.
  `enumerable` makes the property enumerable (Web IDL attributes of the global object). A constant
  may be an instance of a class of the same module (`const CRYPTO: Crypto = Crypto;`); hosts
  register the module's classes first. `shapes::UNIT` above is a constant.
- `#[init]` marks `fn(&mut Ctx, &Value)` that runs once on the new module object, for host-specific
  extras such as exception types. It makes the module host-specific.

`#[module]` does not nest and does not read items declared outside the `mod`; put each class and op
the module should expose inside it.

## Opt-outs, names and hints

By default a host derives every name, and every host exposes everything. These options change that;
use them rarely.

| Option | Where | Effect |
|---|---|---|
| `name = ".."` | op, class, member, module | This name verbatim in every host, no case conversion. |
| `rename(js = "..", py = "..", luau = "..")` | same | A name for one host (over `name`). |
| `only(js, py)` | op, class, member | Expose to these hosts only (an op or member is not compiled for the others). |
| `skip(luau)` | op, class, member | Hide from these hosts (as above). A `skip` class stays usable as a value type. |
| `hint(py(key = "..", flag))` | op, class, member | Opaque data for one host; the macro checks only the shape. |

The names the options use are the hosts' `NAME` constants: `js`, `py`, `luau`.

<!-- from: crates/lumen-bind/tests/guide.rs -->
```rust
#[lumen_bind::module(name = "optouts")]
pub mod optouts {
    #[op(name = "Verbatim")]
    pub fn verbatim() -> &'static str {
        "verbatim"
    }

    #[op(rename(js = "jsName", py = "py_name", luau = "luauName"))]
    pub fn renamed() -> &'static str {
        "renamed"
    }

    #[op(only(js, py))]
    pub fn not_in_luau() -> &'static str {
        "js or py"
    }

    #[op(skip(py))]
    pub fn not_in_python() -> &'static str {
        "js or luau"
    }

    #[op(hint(py(text_signature = "($module, /, a, b=1)")))]
    pub fn hinted(a: f64, #[kw] #[default(1.0)] b: f64) -> f64 {
        a + b
    }

    #[op(hint(py(aliases = "plus, add")))]
    pub fn sum2(a: f64, b: f64) -> f64 {
        a + b
    }
}
```

JS:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```js
assert(optouts.Verbatim() === "verbatim");
assert(optouts.jsName() === "renamed" && optouts.renamed === undefined);
assert(optouts.not_in_luau() === "js or py");
assert(optouts.not_in_python() === "js or luau");
assert(optouts.sum2(1, 2) === 3 && optouts.plus === undefined);
```

Python:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```python
import optouts
assert optouts.Verbatim() == "verbatim"
assert optouts.py_name() == "renamed" and not hasattr(optouts, "renamed")
assert optouts.not_in_luau() == "js or py"
assert not hasattr(optouts, "not_in_python")
assert optouts.hinted.__text_signature__ == "($module, /, a, b=1)"
assert optouts.sum2(1, 2) == 3.0 and optouts.plus(1, 2) == 3.0 and optouts.add(1, 2) == 3.0
```

Luau:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```lua
assert(optouts.Verbatim() == "verbatim")
assert(optouts.luauName() == "renamed" and optouts.renamed == nil)
assert(optouts.not_in_luau == nil)
assert(optouts.not_in_python() == "js or luau")
assert(optouts.plus == nil)
```

On an op or a member, `only` and `skip` remove the declaration from the other hosts' expansion,
as `#[cfg]` would: its trait bounds are never required there, so one module can mix natives that
use different hosts' types ([host-specific natives](#callbacks-state-async-and-host-specific-natives)). Each host has a
type-level tag (`Host::Tag`: `lumen_bind::hosts::{Js, Py, Luau}`, `Other` for a host lumen-bind
does not know by name) that the generated registration dispatches on; a host name other than
`js`, `py` or `luau` in `only`/`skip` is a compile error. On a class they only hide it from the
module listing: the class stays registered as a value type (iterator classes use this). Gate a
class's host-specific members instead.

The Python host reads these hints (`crates/lumen-py/src/bind/args.rs`, `class.rs`):

- on an op or member: `text_signature = ".."` (`""` for none), `arg_style = "parse"` or
  `"unpack"` (`PyArg_ParseTuple` or `PyArg_UnpackTuple` error wording), `arg_name = ".."`,
  `aliases = "a, b"` (extra names for the same native);
- on a class: `unhashable`, `native_iter`, `final`, `base = "module.Class"`, `shared`, `mutable`.

The JS host reads these (`crates/lumen-js/src/embed_convert.rs`): `webidl` on a class or op (enumerable,
Web IDL descriptors), `symbol_for = "key"` on a method or getter (registered symbol key),
`unforgeable` on a getter, `invalid_this` and `error` on a class, `missing_message` and
`missing_code` on an op or member, `length = "N"` on a method, `also_iterator` on a method,
`iterator` on a class. The full list with the semantics is in the rustdoc of
`crates/lumen-bind/src/lib.rs`. Luau reads no hints.

## Callbacks, state, async and host-specific natives

One module can hold neutral natives and natives for one host side by side: `only(..)` keeps a
host-specific op out of the other hosts entirely ([opt-outs](#opt-outs-names-and-hints)).

<!-- from: crates/lumen-bind/tests/guide.rs -->
```rust
#[lumen_bind::module(name = "extras")]
pub mod extras {
    use super::*;

    /// `f(f(x))` with a script function of any host.
    #[op]
    pub fn call_twice(f: Callback<'_>, x: f64) -> NativeResult<f64> {
        let once = f.call(&[Data::Float(x)])?;
        let twice = f.call(&[once])?;
        twice.as_f64().ok_or_else(|| NativeError::type_error("f must return a number"))
    }

    #[op]
    pub fn count(calls: &mut State<Calls>) -> u32 {
        calls.0 += 1;
        calls.0
    }

    #[op(async)]
    pub fn later(x: f64) -> f64 {
        x * 2.0
    }

    #[op(only(js))]
    pub fn map_sync(ctx: &mut Ctx, f: SyncFn<'_>, x: f64) -> Result<Value, OpError> {
        f.call(ctx, Value::Undefined, &[Value::Num(x)])
    }

    #[op(only(py))]
    pub fn py_call(it: &mut Interp, f: &lumen_py::bind::Value, x: f64) -> lumen_py::bind::R<lumen_py::bind::Value> {
        it.call(f, vec![lumen_py::bind::Value::Float(x)], vec![])
    }

    #[op(only(luau))]
    pub fn pause(rt: &mut LuauCtx, v: f64) -> Multi {
        rt.yield_with(Box::new(|_, resumed| Ok(resumed.to_vec())));
        Multi(vec![lumen_luau::Value::Num(v)])
    }
}

```

### Callbacks

`lumen_bind::Callback<'_>` is a script function as a parameter: a JS function, a Python callable,
a Luau function (or a value with `__call`). `f.call(&[Data])` calls it synchronously with neutral
arguments and returns its first result as `Data` (`as_f64()` reads a number). An error the script
raises comes back as the `Err` of `call`; returned from the native (`?`), it is rethrown as the
original error, not a converted one (the `SyntaxError`, `KeyError` and `"boom"` below). A native
taking a `Callback` must not also take `&mut Ctx`, since the call needs the context. Hosts provide
it by implementing `lumen_bind::CallHost` (`check_callable`, `call_value`, `to_data`).

For what `Data` cannot carry, take the host's own function type: `JsFunction` (callable later,
owns the function) or `SyncFn<'_>` (see [sync-callbacks.md](sync-callbacks.md)) in JS, `&Value`
with `Interp::call` in Python, `FuncArg` with `Runtime::call` in Luau.

### State

`&State<T>` / `&mut State<T>` gives a native typed per-engine state the embedder installed; it is
an error when none was:

| Host | Install |
|---|---|
| JS | `engine.ctx().op_state().put(value)` |
| Python | `interp.put_state(value)` |
| Luau | `rt.put_state(value)` |

### Natives that suspend

`#[op(async)]` takes owned arguments and returns its result through each host's asynchronous
value:

- **JS** runs the body on the host's worker pool and returns a promise; its arguments and result
  cross threads (`SendError` for errors), and the macro rejects `SyncFn` on it. Without an event
  loop the work runs inline. A native can also return `Promise<T>` itself (`Promise::resolved`,
  `rejected`, `ready`, or `Promise::pending(&deferred)` with a `Deferred` the host settles later).
- **Python** returns an awaitable (`await extras.later(21)` in a coroutine). The interpreter has no
  worker threads, so the body runs when the native is called and the awaitable delivers its result
  or raises its error when awaited. A native can also return a `NativeIter` that the VM steps
  (`hint(py(native_iter))`).
- **Luau** has no scheduler, so an async native runs when called and returns its result. A native
  that should suspend the coroutine yields: `Runtime::yield_with(continuation)` suspends the running
  coroutine when the native returns, yielding the native's results, and the continuation turns the
  resume values into the call's results (`pause` above). A native that must call a function which
  may yield wraps itself with `lumen_luau::yieldable::yieldable` and asks for the call with
  `continue_with(Next::Call { .. })` (`crates/lumen-luau/src/yieldable.rs`; worked examples in
  `crates/lumen-luau/src/host/cfuncs.rs`).

JS:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```js
assert(extras.call_twice(x => x * 3, 2) === 18);
try { extras.call_twice(() => { throw new SyntaxError("boom"); }, 1); assert(false); } catch (e) {
    assert(e instanceof SyntaxError && e.message === "boom");
}
assert(extras.map_sync(x => x + 1, 1) === 2);
assert(extras.count() === 1 && extras.count() === 2);
assert(extras.later(21) instanceof Promise);
assert(extras.py_call === undefined && extras.pause === undefined);
```

Python:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```python
import extras
assert extras.call_twice(lambda x: x * 3, 2) == 18.0
def boom(x):
    raise KeyError("boom")
try:
    extras.call_twice(boom, 1)
except KeyError as e:
    assert e.args == ("boom",)
else:
    raise AssertionError
assert extras.py_call(lambda x: x + 1, 1) == 2.0
assert extras.count() == 1 and extras.count() == 2
async def main():
    return await extras.later(21)
co = main()
try:
    co.send(None)
except StopIteration as e:
    assert e.value == 42.0
else:
    raise AssertionError
assert not hasattr(extras, "map_sync") and not hasattr(extras, "pause")
```

Luau:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```lua
assert(extras.call_twice(function(x) return x * 3 end, 2) == 18)
local ok, err = pcall(extras.call_twice, function() error("boom", 0) end, 1)
assert(not ok and err == "boom")
assert(extras.count() == 1 and extras.count() == 2)
assert(extras.later(21) == 42)
local co = coroutine.create(function()
    local a, b = extras.pause(5)
    return a, b
end)
local ok2, yielded = coroutine.resume(co)
assert(ok2 and yielded == 5)
local ok3, a, b = coroutine.resume(co, "x", "y")
assert(ok3 and a == "x" and b == "y" and coroutine.status(co) == "dead")
assert(extras.map_sync == nil and extras.py_call == nil)
```

## Derived names and arities

For the `geometry` and `shapes` modules above:

| | JS | Python | Luau |
|---|---|---|---|
| Module function `clamp` | `geometry.clamp(x, lo, hi)` | `geometry.clamp(x, /, lo=0.0, *, hi=1.0)` | `geometry.clamp(x, lo, hi)` |
| Arity | `clamp.length` is 1 (required positional) | `__text_signature__` is `($module, x, /, lo=0.0, *, hi=1.0)` | none; extra arguments ignored |
| Missing required argument | `clamp: argument 1 (x) is required` | `clamp() takes at least 1 positional argument (0 given)` | `missing argument #1 to 'clamp' (number expected)` |
| Wrong type | `clamp: argument 1 (x) must be a number` | `must be real number, not str` | `invalid argument #1 to 'clamp' (number expected, got string)` |
| Free function name | Rust name | Rust name | Rust name |
| Method `dist_to` | `distTo` | `dist_to` | `dist_to` |
| Constructor | `new Point(..)` | `Point(..)` (`__new__`) | `Point.new(..)` |
| Setter `set_x` | property `x` | property `x` | property `x` |
| Class name | `Point` | `Point`, `__module__` `shapes` | `typeof(p)` is `Point` |

The first two rows are the signatures the test `each_host_derives_its_own_names` checks:

<!-- from: crates/lumen-bind/tests/guide.rs -->
```rust
#[test]
fn each_host_derives_its_own_names() {
    let mut members: Vec<FnItem<JsHost>> = Vec::new();
    <shapes::Point as Methods<JsHost>>::members(&mut members);
    let names: Vec<(&str, String, &str)> = members
        .iter()
        .map(|m| (m.desc.name, js_name(m.desc).into_owned(), py_name(m.desc)))
        .collect();
    assert_eq!(
        names,
        [
            ("new", "new".to_string(), "__new__"),
            ("x", "x".to_string(), "x"),
            ("set_x", "x".to_string(), "x"),
            ("scale", "scale".to_string(), "scale"),
            ("dist_to", "distTo".to_string(), "dist_to"),
            ("origin", "origin".to_string(), "origin"),
            ("repr", "repr".to_string(), "__repr__"),
            ("add", "add".to_string(), "__add__"),
            ("eq", "eq".to_string(), "__eq__"),
            ("len", "length".to_string(), "__len__"),
            ("getitem", "getitem".to_string(), "__getitem__"),
        ]
    );
    assert_eq!(js_name(&geometry::clamp::DESC), "clamp");
    assert_eq!(py_name(&geometry::clamp::DESC), "clamp");
}
```

## Adding a host for a new language

A host is one `impl Host for <Engine>` plus conversions for the engine's own value types. Nothing
in the macros changes. `crates/lumen-bind/tests/mock_host.rs` is a complete small host (values
are a plain enum) that the binding tests run against; the Luau host
(`crates/lumen-luau/src/bind.rs`) is the worked real one. The steps:

1. Choose the associated types: `Value`, `Error` (what a failing native returns), `Ctx` (the
   engine context a native may take as `&mut Ctx`), `Cx<'s>` (the per-call context holding the
   arguments, receiver, the descriptor and storage for borrowed arguments) and `Entry` (the
   engine's native function pointer), and the `NAME` that `only`, `skip` and `rename` use.

<!-- from: crates/lumen-bind/tests/mock_host.rs -->
```rust
impl Host for Mock {
    const NAME: &'static str = "mock";
    type Value = V;
    type Error = String;
    type Ctx = MockCtx;
    type Cx<'s> = Cx<'s>;
    type Entry = Entry;

    fn entry<N: Native<Self>>() -> Entry {
        call::<N>
    }
```

2. Write the entry thunk: build a `Cx` from the engine's call arguments and run `N::call(&cx)`.

<!-- from: crates/lumen-bind/tests/mock_host.rs -->
```rust
fn call<N: Native<Mock>>(
    ctx: &mut MockCtx,
    this: &V,
    args: &[V],
    kw: &[(String, V)],
) -> Result<V, String> {
    let cx = Cx {
        ctx,
        this,
        args,
        kw,
        desc: N::DESC,
        guards: RefCell::new(Vec::new()),
    };
    N::call(&cx)
}
```

3. Implement the required methods of `Host` (the trait in `crates/lumen-bind/src/host.rs`):
   - the call: `bind` (map the arguments to the declared parameters by `desc.params`,
     `min_pos`, `max_pos`, and raise the host's arity and keyword errors), `rest`, `varkw`,
     `this`, `absent`, `with_ctx`, `ret`, `ret_next`, `construct`;
   - the argument primitives: `is_none`, `to_f64`, `to_int`, `to_bigint`, `to_bool`, `is_true`,
     `to_str`, `to_bytes`, `to_bytes_mut`, `to_byte_vec`, `to_seq`, `class_ref`, `class_mut`
     (borrow the instance for the call; refuse a conflicting borrow instead of aliasing);
   - the result primitives: `unit`, `none`, `from_bool`, `from_f64`, `from_int`, `from_bigint`,
     `from_str`, `from_string`, `from_bytes`, `from_list`, `from_tuple`, `new_instance`,
     `iter_step`, `error` (maps a `NativeError` kind);
   - registration: `class_object` (create the engine's class from `Methods::members`, honouring
     `exposed_to`, `fixed_name` and the roles) and `module_object`.
   Words errors with the `Slot` a value came from (`Slot::index()`, `Slot::THIS`).
4. Override `to_index` and `from_index` if the language's positions are not 0-based with negative
   indices from the end. Override `begin_operation`, `validate_receiver` and `temp_slice` only if
   you need them.
5. Implement `FromArg`, `IntoRet` and `IntoError` for the engine's own value and error types, and
   `Elem` for the types that may be elements of a `Vec`.
6. Implement `StateHost`, `SpawnHost` or `RecordHost` if the engine can offer typed state, off-thread
   work or record structs; declarations that use them then compile for the host.
7. Map the protocols (`Role::Proto(name)`) to the language's hooks in `class_object`, and decide
   what to do with the ones the language lacks (the Luau host skips them).
8. Add a registration helper (`install_module` in Luau, `module_object` in Python) and run the
   shared declarations against the new host the way `crates/lumen-bind/tests/guide.rs` does for
   the three existing ones.

## Where the hosts differ

A native declared once behaves the same in every host apart from these differences, each a
language idiom or a missing mechanism; `guide.rs` exercises them.

- **Keywords.** Luau and JS have no keyword arguments: `#[kw]` and `#[kwonly]` parameters are
  positional, and extra arguments are ignored, as functions in those languages ignore them. Python
  binds keywords and rejects extra arguments, as CPython does.
- **Operators.** JS has no operator overloading, truthiness hook or callable objects: those
  protocols are ordinary methods there, and `float` / `int` / `index` become `valueOf`
  ([protocol hooks](#protocol-hooks)). Python and Luau map them to operators.
- **Small integers in JS.** `i8`..`u32` wrap modulo 2^n (ToInt32 / ToUint32), which is how Web IDL
  converts `long` and friends and what hundreds of Web and Node natives rely on. Every other
  integer conversion is exact in every host: `i64`/`u64` and `BigInt` are range-checked in JS
  (safe integers or a BigInt; `RangeError`), Python raises `OverflowError`, and Luau accepts
  integral numbers up to 2^53 only and raises an argument error (`number out of range`,
  `number has no integer representation`) or an `overflow` error for a result it cannot hold.
  Nothing wraps or saturates silently outside `#[op(coerce)]`, which keeps the C-library
  conversions of Luau's standard library.
- **`bool`.** Each host converts the way its own native APIs do: JS is strict (`true`/`false`,
  as Node's `validateBoolean`; `coerce` gives `ToBoolean`, as Web IDL `boolean`), Python uses
  truthiness (`PyArg_ParseTuple`'s `p`), Luau uses truthiness (`lua_toboolean`).
- **Strings.** Luau converts a number argument to text for `&str` / `&[u8]`, as
  `luaL_checkstring` does; JS (without `coerce`) and Python require a string.
- **Sequences.** A `Vec<T>` argument is an `Array` in JS, any iterable in Python and a table in
  Luau.
- **Errors.** JS and Python raise their exception classes; Luau, which has no classes, raises a
  table carrying `kind`, `message`, `code` and `errno`, whose `tostring` is the message.
- **Async.** Only JS runs `#[op(async)]` off the script thread; Python returns an awaitable and
  Luau a plain result, both computed when the native is called.
- **Records.** `RecordHost` and `View<T>` (struct and typed-array arguments), class constants,
  `#[init]` with a JS context and lazy globals are JS only.

## Testing a declaration

Run a script against each host and check the observable behavior, as `guide.rs` does: one helper
per host that installs the module, runs a script and fails the test on an error.

<!-- from: crates/lumen-bind/tests/guide.rs -->
```rust
fn new_js() -> Engine {
    let mut engine = Engine::new();
    run_js(
        &mut engine,
        "globalThis.assert = (ok, msg) => { if (!ok) throw new Error(msg || 'assertion failed'); };",
    );
    engine
}
```
<!-- from: crates/lumen-bind/tests/guide.rs -->
```rust
fn run_js(engine: &mut Engine, script: &str) {
    match engine.eval(script, false).expect("the script parses") {
        Completion::Value(_) => {}
        Completion::Throw { name, message } => panic!("{name}: {message}"),
    }
}
```
<!-- from: crates/lumen-bind/tests/guide.rs -->
```rust
fn run_py(it: &mut Interp, script: &str) {
    assert_eq!(it.run_source(script, "<guide>"), 0);
}
```
<!-- from: crates/lumen-bind/tests/guide.rs -->
```rust
fn run_luau(rt: &mut Runtime, script: &str) {
    let chunk = rt
        .load(script.as_bytes(), "=guide")
        .unwrap_or_else(|e| panic!("{}", e.message()));
    rt.run_main(chunk, &[])
        .unwrap_or_else(|e| panic!("{}", e.message()));
}
```

`crates/lumen-bind/external-ext` is an extension written the way a third-party crate would be: its
own `[workspace]`, depending on `lumen` (feature `embed`) and `lumen-bind` by path. It proves the
macros only use public paths and has a benchmark of the macro wrapper against a hand-written
native function.
