# The layer between Servo and RustyWeb's JavaScript engine

Servo talks to SpiderMonkey through two crates: `mozjs`, which is Rust, and `mozjs_sys`, which declares and links the C++
functions. This workspace has a `mozjs_sys` of our own that links no C++. It provides the same functions on the engine in
[`../engine`](../engine), so Servo and `mozjs` can stay as they are.

It is not finished, and the browser is still built with SpiderMonkey. With this layer it opens pages, plays media and runs
all of the web apps in Speedometer 3, which then take about 2.5 times as long as with SpiderMonkey.

## How it works

- `mozjs_sys/src/generated/` holds the declarations that bindgen made from SpiderMonkey's headers, from
  [version 153.8.0-0](https://github.com/servo/mozjs/releases/tag/mozjs-sys-v153.8.0-0) of the original crate. The public
  modules (`glue`, `jsgc`, `jsid`, `jsval`, `trace`) and `jsimpls` are copies from it too, under the MPL 2.0 in
  [LICENSE](mozjs_sys/LICENSE). One thing differs: the functions are declared `extern "C-unwind"`, so that a panic in the
  engine reaches Servo, which then closes the page. With `extern "C"` it would end the whole browser.
- `mozjs_sys/src/api/` holds our functions, as `pub unsafe fn` with the name they are declared by.
- `mozjs_sys/build.rs` connects the two, using the declared types, so a function whose types differ does not compile. A
  function without an implementation panics and says which one it is.

Of about 1,350 declared names, Servo 0.9.0 and `mozjs` use at most 476.

## Objects and memory

Servo keeps engine objects as plain pointers, compares them by address and reads an object's class through its first word.
The engine counts references instead. So each object or string that Servo sees gets a cell (`src/cells.rs`), which holds
the engine's reference and what Servo stores on the object. `*mut JSObject` points to the cell.

A collection (`src/heap.rs`) starts from Servo's roots: its stack root lists, and the tracers it registers. It follows the
trace hooks of Servo's classes, and frees the cells that neither side can reach. The engine starts one when it made many
objects, and asks the layer which of its objects Servo still knows. A `Value` that Rust code holds on its stack is a root by
itself. While one of Servo's functions runs, what it got as arguments is rooted (`frames` in `src/context.rs`).

## Scripts, modules and tasks

- Every compiled text has a `ScriptData` (`src/api/scripts.rs`): Servo's private value, the realm and the module. The
  engine keeps it with the source, so each function leads back to it, also code that `eval` makes. This is how `import()`
  and "who called this" find their script.
- Servo fetches modules and says when one arrived. `src/api/modules.rs` finds what is still missing, and has the engine
  link and run the graph.
- A text can be parsed on another thread. That gives a stencil, the engine's compact form of the program, which the main
  thread turns into a script.
- The engine keeps its promise jobs, and Servo takes them out one by one between its own tasks (`src/api/promises.rs`).
- Some generators and async functions run on threads of their own in the engine. Servo's functions are always called on the
  thread that the context belongs to.
- Another thread can ask for an interrupt. Servo's function then decides whether the script goes on. A script that has to
  stop cannot catch that.

## Proxies and windows

- Servo describes objects such as `NodeList`, and the window proxy, with tables of functions ("traps"). The engine asks one
  handler (`src/api/proxies.rs`) for all of them, and that finds the table in the object's cell. What a table leaves out
  behaves as in SpiderMonkey.
- There is one compartment, so objects of other realms are never wrapped. Wrapping only turns a window into its window proxy.
- Servo makes the classes of a window (`Node`, `Event` and hundreds more) when a script first names one. The engine
  installs accessors that call Servo and then replace themselves with the class (`src/api/realms.rs`).
- Page origins are Servo's `JSPrincipals`. Realms count references to them (`src/api/principals.rs`).

## Test it

```sh
cargo test
```

Most of `tests/tests/` is the test suite of `mozjs` 0.28.0. `collection`, `modules`, `promises`, `proxies`, `scripts`
and `structured_clone` are our own, and drive the layer the way Servo does.

### In the browser

Build or test the browser with the layer from the folder above. This changes `Cargo.lock`, which should stay as it is in
the repository.

```sh
cargo --config js-layer/browser.toml run --release
```

For a version to use, run `js-layer/pgo/build.sh` instead. It builds twice: first a version that counts what runs, which
opens some of Speedometer's apps, and then one that is arranged by these counts. `./package-linux.sh release own-engine`
does this and packs the result.

`servo-allocator` takes the place of Servo's crate of that name, so that the whole browser uses the engine's allocator.

`tests/pages/dom.html` checks what Servo asks of the engine: windows, events, frames, workers, messages, modules, custom
elements and memory. `tests/pages/webassembly.html` does the same for WebAssembly, and `tests/pages/objects.html` for the
objects that the engine has shortcuts for: the window and collections. Serve the folder, then run a page on either engine:

```sh
python3 -m http.server 8123 --directory tests/pages &
PAGES=http://127.0.0.1:8123/dom.html cargo test --release --test media -- --nocapture
```

One check in `dom.html` throws an error on purpose, so the test itself reports a failure. A page that passes says "DONE"
and no "FAIL".

To see which script functions take the time, set `RUSTYWEB_JS_PROFILE=/tmp/profile.txt`. Each context then samples its
scripts, prints the top 30 when it ends, and writes all stacks to a file with that name and a number.

## Known gaps

- An error that is thrown outside of a call (`null.x`) reports where its function starts, not the exact place.
- The place that `import` hands to Servo is always 1:1.
- Structured clone cannot share memory between threads.
- The `enumerate` and `className` traps are not asked, and `getOwnEnumerablePropertyKeys` is worked out from the other traps.
- There is no `Debugger` object, which only Servo's developer tools use.
- WebAssembly has no shared memory yet, and an instance lives as long as the page that made it.
