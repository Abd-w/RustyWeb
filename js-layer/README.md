# The layer between Servo and RustyWeb's JavaScript engine

Servo talks to SpiderMonkey through two crates: `mozjs`, which is Rust, and `mozjs_sys`, which declares and links the C++
functions. This workspace has a `mozjs_sys` of our own that links no C++. It provides the same functions on the engine in
[`../engine`](../engine), so Servo and `mozjs` can stay as they are.

It is not finished, and the browser does not use it yet. A script runs, and that is about all.

## How it works

- `mozjs_sys/src/generated/` holds the declarations that bindgen made from SpiderMonkey's headers, from
  [version 153.8.0-0](https://github.com/servo/mozjs/releases/tag/mozjs-sys-v153.8.0-0) of the original crate. The public
  modules (`glue`, `jsgc`, `jsid`, `jsval`, `trace`) and `jsimpls` are copies from it too, under the MPL 2.0 in
  [LICENSE](mozjs_sys/LICENSE).
- `mozjs_sys/src/api/` holds our functions, as `pub unsafe fn` with the name they are declared by.
- `mozjs_sys/build.rs` connects the two, using the declared types, so a function whose types differ does not compile. A
  function without an implementation stops the program and says which one it is.

Of about 1,350 declared names, Servo 0.9.0 and `mozjs` use at most 476.

## Objects and memory

Servo keeps engine objects as plain pointers, compares them by address and reads an object's class through its first word.
The engine counts references instead. So each object or string that Servo sees gets a cell (`src/cells.rs`), which holds
the engine's reference and what Servo stores on the object. `*mut JSObject` points to the cell.

Cells are only freed with their context for now. What is planned: a collection starts from Servo's roots (its stack root
lists and the tracers it registers), follows the trace hooks of its classes, and frees the cells that nothing reaches.

## Test it

```sh
cargo test --no-fail-fast
```

Most of `tests/tests/` is the test suite of `mozjs` 0.28.0. Many of the tests stop at a missing function; the workflow runs the
ones that pass (`.github/workflows/engine.yml`). Add a test there once it passes.
