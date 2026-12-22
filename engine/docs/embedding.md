# Embedding Lumen in a Rust application

Lumen is a set of engines you can link into a Rust program: JavaScript (`lumen`), Python
(`lumen-py`) and Luau (`lumen-luau`), plus an event loop and the Node-compatible host
(`lumen-runtime`). This guide shows how to create an engine, run code, call into it, pass values,
register natives, read errors and bound a script, for each language.

To declare natives that all languages share, see [bind.md](bind.md). For what each language
implements, see [languages/js.md](languages/js.md), [languages/python.md](languages/python.md) and
[languages/luau.md](languages/luau.md).

Every Rust block below is quoted from a test that compiles and runs:

| Language | Test file | Run with |
|---|---|---|
| JS engine | [`crates/lumen-js/tests/embed_guide.rs`](../crates/lumen-js/tests/embed_guide.rs) | `cargo test -p lumen-js --no-default-features --features embed,compiler --test embed_guide` |
| JS heap budget | [`crates/lumen-js/tests/embed_guide_heap.rs`](../crates/lumen-js/tests/embed_guide_heap.rs) | `cargo test -p lumen-js --no-default-features --features embed,compiler --test embed_guide_heap` |
| JS event loop | [`crates/lumen-runtime/tests/embed_guide.rs`](../crates/lumen-runtime/tests/embed_guide.rs) | `cargo test -p lumen-runtime --test embed_guide` |
| Python | [`crates/lumen-py/tests/embed_guide.rs`](../crates/lumen-py/tests/embed_guide.rs) | `cargo test -p lumen-py --test embed_guide` |
| Luau | [`crates/lumen-luau/tests/embed_guide.rs`](../crates/lumen-luau/tests/embed_guide.rs) | `cargo test -p lumen-luau --test embed_guide` |

`crates/lumen-bind/tests/docs_sync.rs` fails when a block no longer matches its file. The blocks
drop the `#[test]` attribute; the test files wrap some bodies in `on_big_stack`, a helper that runs
the closure on a thread with a large stack (see [Stack size](#stack-size)).

## Cargo setup

| Crate | Depend on it as | Notes |
|---|---|---|
| `lumen` | `lumen = { version = "..", default-features = false, features = ["embed", "compiler"] }` | The JS engine and its embedder surface, `lumen::embed`. `compiler` is required to evaluate source: without it `eval` fails with "dynamic code is unavailable in native execution". `embed` does not imply it on purpose: library crates that only declare natives (`lumen-node`, `lumen-runtime`, `lumen-host`) enable `embed` alone and leave the choice of `compiler` to the final program, which may run AOT-compiled code only. The default features add the JIT, `Intl` and typed-array fast paths; leave them off for a small build. |
| `lumen-bind` | `lumen-bind = ".."` | The declaration macros and neutral types ([bind.md](bind.md)). |
| `lumen-runtime` | path or git dependency | Event loop, timers, `console`, Node-compatible modules, `Embedding` for running a program inside a host. `publish = false`. |
| `lumen-py` | path or git dependency | The Python interpreter. `publish = false`. |
| `lumen-luau` | path or git dependency | The Luau runtime. `publish = false`. |

`lumen-py`, `lumen-luau` and `lumen-runtime` are workspace crates that are not published to
crates.io; depend on them by path or git. Because natives are declared once with `lumen-bind`, a
program that embeds several languages shares its natives between them. The language crates
re-export what an embedder needs (`lumen_py::{Interp, Output, InterruptHandle, MemPlatform,
StdPlatform}`).

## The engines at a glance

| | JS | Python | Luau |
|---|---|---|---|
| Create | `Engine::new()` | `Interp::new()` | `Runtime::new()` |
| Run source | `engine.eval(src, strict)`, `eval_value(src)` | `interp.run_source(src, name)` | `rt.load(src, "=name")` then `rt.run_main(f, &args)` |
| Result of a run | `Completion` or a `Value` | an exit status (`i32`) | `Vec<Value>` |
| Call a function | `engine.call_function(&f, this, &args)` | `interp.call(&f, args, kwargs)` | `rt.call(&f, &args)` |
| Import / globals | `engine.global_this()` | `interp.import_module(name)` | `rt.get_global`, `rt.set_global` |
| Stop it | `set_interrupt(flag)`, `set_max_depth`, `set_heap_limit` | `interrupt_handle()`, `set_heap_limit` | `set_interrupt(handle)`, `set_heap_limit`, call-depth limit, `set_alloc_limit` |
| Event loop | `lumen-runtime` (`Runtime`) | the VM runs `asyncio` and `threading` | coroutines, no timers |
| Threads | one engine per thread | one interpreter per OS thread; `threading` runs under a GIL | one runtime per thread |

None of the engines is `Send`: create it on the thread that uses it, and move only plain data
(strings, numbers, `Arc<AtomicBool>`, handles such as `InterruptHandle` and `Terminator`) across
threads.

### Stack size

The engines recurse on the native stack. Run them on a thread with a big stack
(`lumen_common::stack::MAIN_THREAD_STACK_SIZE` for the main thread's stack; the event-loop runtime and
its embedded realms use 256 MiB). The tests use a helper:

<!-- from: crates/lumen-luau/tests/embed_guide.rs -->
```rust
fn on_big_stack(f: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(lumen_common::stack::MAIN_THREAD_STACK_SIZE)
        .spawn(f)
        .unwrap()
        .join()
        .unwrap();
}
```

A Python call stack deep enough to need the big stack is `RecursionError` first; the stack is the
budget for the interpreter underneath, not a limit you tune. JS has `set_max_depth`, below.

## JavaScript

### Evaluate a script

`Engine::eval(source, strict)` parses and runs a script, drains the microtask queue and returns
the completion value as text or the thrown error's name and message. A syntax error is the
`ParseError` of the outer `Result`.

<!-- from: crates/lumen-js/tests/embed_guide.rs -->
```rust
fn evaluate_a_script() {
    on_big_stack(|| {
        let mut engine = Engine::new();
        match engine.eval("[1, 2, 3].map(x => x * 2).join('-')", false) {
            Ok(Completion::Value(text)) => assert_eq!(text, "2-4-6"),
            Ok(Completion::Throw { name, message }) => panic!("{name}: {message}"),
            Err(parse_error) => panic!("{}", parse_error.message),
        }
    });
}
```

`Completion::Throw` is a script error as data:

<!-- from: crates/lumen-js/tests/embed_guide.rs -->
```rust
fn errors_come_back_as_data() {
    on_big_stack(|| {
        let mut engine = Engine::new();

        let thrown = engine.eval("null.x", false).settled();
        let Completion::Throw { name, message } = thrown else { panic!("expected a throw") };
        assert_eq!(name, "TypeError");
        assert!(message.contains("null"));

        let syntax = engine.eval("let = ;", false);
        assert!(syntax.is_err());
    });
}
```

`eval_value(source)` returns the result as a `Value` instead of text (`Ok(Ok(v))` for a normal
completion, `Ok(Err(v))` for a throw, `Err(ParseError)` for a syntax error), and leaves the
microtask queue to you: call `engine.run_microtasks()` when you want promise jobs to run. A `Value`
has no `Debug`, so check it with `is_ok()` or a `match`, not `unwrap`.

<!-- from: crates/lumen-js/tests/embed_guide.rs -->
```rust
fn the_caller_owns_the_microtask_queue() {
    on_big_stack(|| {
        let mut engine = Engine::new();
        let first = engine
            .eval_value("var order = []; Promise.resolve().then(() => order.push('then')); order.push('sync'); order.join()")
            .settled()
            .settled();
        let ctx = engine.ctx();
        assert_eq!(&*ctx.coerce_string(&first).settled(), "sync");

        engine.run_microtasks();
        let after = engine.eval_value("order.join()").settled().settled();
        assert_eq!(&*engine.ctx().coerce_string(&after).settled(), "sync,then");
    });
}
```

A promise that rejects with no handler is collected, not printed:

<!-- from: crates/lumen-js/tests/embed_guide.rs -->
```rust
fn unhandled_rejections_are_collected() {
    on_big_stack(|| {
        let mut engine = Engine::new();
        engine.eval_value("Promise.reject(new Error('nobody listens'))").settled().settled();
        engine.run_microtasks();
        let reasons = engine.take_unhandled_rejections();
        assert_eq!(reasons.len(), 1);
    });
}
```

The bare `Engine` has no timers, `console` or modules. `lumen-runtime` adds them
([below](#the-event-loop-lumen-runtime)).

### Call into a script and read values

A `Value` is `Undefined`, `Null`, `Bool`, `Num`, `BigInt`, `Str`, `Sym` or `Obj`. `engine.ctx()` gives
the `Ctx` (the interpreter), which reads and writes object members, builds objects, parses JSON and
makes errors.

<!-- from: crates/lumen-js/tests/embed_guide.rs -->
```rust
fn call_a_function_from_rust() {
    on_big_stack(|| {
        let mut engine = Engine::new();
        engine.eval("function add(a, b) { return a + b; }", false).settled();

        let global = engine.global_this();
        let add = engine.ctx().get_member(&global, "add").settled();
        let sum = engine
            .call_function(&add, Value::Undefined, &[Value::Num(2.0), Value::Num(3.0)])
            .settled();
        assert!(matches!(sum, Value::Num(n) if n == 5.0));

        let text = engine
            .call_function(&add, Value::Undefined, &[Value::str("a"), Value::str("b")])
            .settled();
        let Value::Str(text) = text else { panic!("expected a string") };
        assert_eq!(text.to_string(), "ab");
    });
}
```

A thrown value comes back as the `Err` of `call_function`, with the error object's `name` and
`message` readable through `get_member`:

<!-- from: crates/lumen-js/tests/embed_guide.rs -->
```rust
fn read_a_thrown_error() {
    on_big_stack(|| {
        let mut engine = Engine::new();
        engine
            .eval("function boom() { throw new RangeError('too far'); }", false)
            .settled();
        let global = engine.global_this();
        let boom = engine.ctx().get_member(&global, "boom").settled();

        let thrown = engine.call_function(&boom, Value::Undefined, &[]).thrown();
        let ctx = engine.ctx();
        let message = ctx.get_member(&thrown, "message").settled();
        assert_eq!(&*ctx.coerce_string(&message).settled(), "too far");
        let stack = ctx.get_member(&thrown, "stack").settled();
        assert!(ctx.coerce_string(&stack).settled().contains("boom"));
    });
}
```

Objects are built on the `Ctx`:

<!-- from: crates/lumen-js/tests/embed_guide.rs -->
```rust
fn build_and_read_objects() {
    on_big_stack(|| {
        let mut engine = Engine::new();
        let ctx = engine.ctx();

        let config = ctx.json_parse(r#"{"name": "demo", "sizes": [1, 2, 3]}"#).settled();
        let sizes = ctx.get_member(&config, "sizes").settled();
        let length = ctx.get_member(&sizes, "length").settled();
        assert!(matches!(length, Value::Num(n) if n == 3.0));

        let object = Value::Obj(ctx.new_object());
        ctx.set_member(&object, "answer", Value::Num(42.0)).settled();
        let global = engine.global_this();
        let ctx = engine.ctx();
        ctx.set_member(&global, "settings", object).settled();
        let completion = engine.eval("settings.answer + 1", false).settled();
        assert!(matches!(completion, Completion::Value(v) if v == "43"));
    });
}
```

`lumen::embed::abrupt_value(ctx, abrupt)` turns the interpreter's internal `Abrupt` (what a native
gets back when it calls script code) into a `Value`:

<!-- from: crates/lumen-js/tests/embed_guide.rs -->
```rust
fn abrupt_completions_convert_to_values() {
    on_big_stack(|| {
        let mut engine = Engine::new();
        let global = engine.global_this();
        let ctx = engine.ctx();
        let missing = ctx.get_member(&global, "missing").settled();
        assert!(matches!(missing, Value::Undefined));
        let error = ctx
            .get_member(&Value::Undefined, "x")
            .map_err(abrupt_value)
            .thrown();
        let name = ctx.get_member(&error, "name").settled();
        assert_eq!(&*ctx.coerce_string(&name).settled(), "TypeError");
    });
}
```

### Register natives

The `lumen-bind` route is the one to use: declare once, install with `engine.define_module::<M>()`
(see [bind.md](bind.md#registration)). A module can use JS-only types such as `&mut Ctx`,
`JsFunction`, `Promise` and `SyncFn` (mark such an op `only(js)` when the module is also installed
in another language); `State<T>` and `Callback` are neutral:

<!-- from: crates/lumen-js/tests/embed_guide.rs -->
```rust
#[lumen_bind::module(name = "host")]
pub mod host {
    use super::*;

    #[derive(Default)]
    pub struct Visits(pub u32);

    #[op]
    pub fn visit(visits: &mut State<Visits>, who: &str) -> String {
        visits.0 += 1;
        format!("{who} is visitor {}", visits.0)
    }
}
```
<!-- from: crates/lumen-js/tests/embed_guide.rs -->
```rust
fn natives_declared_with_lumen_bind() {
    on_big_stack(|| {
        let mut engine = Engine::new();
        engine.ctx().op_state().put(host::Visits::default());
        assert!(engine.define_module::<host::Module>().is_ok());
        let completion = engine.eval("host.visit('ada'); host.visit('grace')", false).settled();
        assert!(matches!(completion, Completion::Value(v) if v == "grace is visitor 2"));
        assert_eq!(engine.ctx().op_state().get_mut::<host::Visits>().unwrap().0, 2);
    });
}
```

`State<T>` is typed per-engine state: the embedder puts it in `ctx.op_state()` before the script
runs, and every native that names `&mut State<T>` reads it. Python (`interp.put_state(value)`) and
Luau (`rt.put_state(value)`) install it the same way.

A hand-written native is a `fn(&mut Ctx, Value, &[Value]) -> Result<Value, Value>` registered with
`engine.define_global(name, length, fn)`. Use it only when nothing in `lumen-bind` fits: it has no
argument checking, names or signature of its own.

<!-- from: crates/lumen-js/tests/embed_guide.rs -->
```rust
fn host_add(ctx: &mut Ctx, _this: Value, args: &[Value]) -> Result<Value, Value> {
    match args {
        [Value::Num(a), Value::Num(b)] => Ok(Value::Num(a + b)),
        _ => Err(ctx.make_error("TypeError", "hostAdd expects two numbers")),
    }
}
```
<!-- from: crates/lumen-js/tests/embed_guide.rs -->
```rust
fn a_bare_native_function() {
    on_big_stack(|| {
        let mut engine = Engine::new();
        engine.define_global("hostAdd", 2, host_add);
        let ok = engine.eval("hostAdd(2, 3)", false).settled();
        assert!(matches!(ok, Completion::Value(v) if v == "5"));
        let bad = engine.eval("hostAdd('x')", false).settled();
        assert!(matches!(bad, Completion::Throw { name, .. } if name == "TypeError"));
    });
}
```

### Limits and interrupts

- `engine.set_interrupt(Arc<AtomicBool>)`: when the flag becomes true the running script stops at
  its next check, and `engine.is_terminated()` reports it. The flag can be set from any thread.
  The script cannot catch the stop.
- `engine.set_max_depth(n)`: the JS call depth (clamped to 16 up to the build's default). Exceeding
  it throws a catchable `RangeError: Maximum call stack size exceeded`.
- `engine.set_live_object_limit(n)`: a ceiling on live objects.
- `engine.set_heap_limit(bytes)`: a heap budget. It counts what the process allocates through
  `lumen_common::fastalloc::ClassAlloc`, so it is exact only when that is the program's
  `#[global_allocator]`; with another allocator only a single oversized request is refused. Going
  over throws a catchable `RangeError` (`set_heap_limit_fatal` terminates instead);
  `heap_limit_hit()` and `Engine::heap_bytes()` report it.

<!-- from: crates/lumen-js/tests/embed_guide.rs -->
```rust
fn stop_a_script_from_another_thread() {
    on_big_stack(|| {
        let mut engine = Engine::new();
        let stop = Arc::new(AtomicBool::new(false));
        engine.set_interrupt(stop.clone());
        let watchdog = std::thread::spawn({
            let stop = stop.clone();
            move || {
                std::thread::sleep(std::time::Duration::from_millis(100));
                stop.store(true, Ordering::SeqCst);
            }
        });
        let _ = engine.eval("for (;;) {}", false);
        watchdog.join().unwrap();
        assert!(engine.is_terminated());
    });
}
```
<!-- from: crates/lumen-js/tests/embed_guide.rs -->
```rust
fn bound_the_call_depth() {
    on_big_stack(|| {
        let mut engine = Engine::new();
        engine.set_max_depth(200);
        let completion = engine
            .eval("function f() { return f() + 1; } try { f(); } catch (e) { e.name }", false)
            .settled();
        assert!(matches!(completion, Completion::Value(v) if v == "RangeError"));
    });
}
```

The heap budget test is its own binary because it installs the global allocator:

<!-- from: crates/lumen-js/tests/embed_guide_heap.rs -->
```rust
#[global_allocator]
static ALLOC: ClassAlloc = ClassAlloc;
```
<!-- from: crates/lumen-js/tests/embed_guide_heap.rs -->
```rust
fn heap_budget() {
    std::thread::Builder::new()
        .stack_size(lumen_common::stack::MAIN_THREAD_STACK_SIZE)
        .spawn(|| {
            let mut engine = Engine::new();
            engine.set_heap_limit(128 << 20);
            let script = "
                const keep = [];
                try {
                    for (;;) keep.push(new Uint8Array(1 << 20));
                } catch (e) {
                    keep.length = 0;
                    e.name + ': ' + e.message;
                }";
            match engine.eval(script, false) {
                Ok(Completion::Value(text)) => {
                    assert_eq!(text, "RangeError: JavaScript heap out of memory")
                }
                _ => panic!("expected the catch block's value"),
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
```

## The event loop: `lumen-runtime`

The bare engine runs a script and its microtasks. Timers, `console`, `process`, `fetch` and the
Node-compatible modules need a loop, which `lumen_runtime::Runtime` provides. `runtime.eval(src)`
is `Engine::eval` followed by running the loop until nothing is pending (no timers, queued
callbacks or in-flight tasks):

<!-- from: crates/lumen-runtime/tests/embed_guide.rs -->
```rust
fn eval_runs_the_loop_to_quiescence() {
    on_big_stack(|| {
        let (mut runtime, console) = runtime_with_console();
        let completion = runtime
            .eval(
                "setTimeout(() => console.log('timer'), 10);
                 Promise.resolve().then(() => console.log('microtask'));
                 console.log('sync');",
            )
            .unwrap();
        assert!(matches!(completion, Completion::Value(_)));
        assert_eq!(console.text(), "sync\nmicrotask\ntimer\n");
    });
}
```

`console` writes to the process's stdout and stderr unless you put a `ConsoleOut` in the engine's
`op_state` (the `runtime_with_console` helper below). A script error that nothing handles is the
completion:

<!-- from: crates/lumen-runtime/tests/embed_guide.rs -->
```rust
fn runtime_with_console() -> (Runtime, Lines) {
    let mut runtime = Runtime::new();
    let console = Lines::default();
    runtime.engine().ctx().op_state().put(ConsoleOut {
        out: Box::new(console.clone()),
        err: Box::new(Lines::default()),
    });
    (runtime, console)
}
```
<!-- from: crates/lumen-runtime/tests/embed_guide.rs -->
```rust
fn an_uncaught_error_is_the_completion() {
    on_big_stack(|| {
        let (mut runtime, _) = runtime_with_console();
        let completion = runtime.eval("setTimeout(() => { throw new TypeError('late'); }, 1);").unwrap();
        match completion {
            Completion::Throw { name, message } => {
                assert_eq!(name, "TypeError");
                assert_eq!(message, "late");
            }
            Completion::Value(_) => panic!("the error was swallowed"),
        }
    });
}
```

`#[op(async)]` natives run on the host's worker pool and settle their promise through the loop:

<!-- from: crates/lumen-runtime/tests/embed_guide.rs -->
```rust
#[lumen_bind::module(name = "host")]
pub mod host {
    use super::*;

    #[op(async)]
    pub fn slow_square(x: f64) -> Result<f64, SendError> {
        std::thread::sleep(Duration::from_millis(20));
        if x < 0.0 {
            return Err(SendError::new("RangeError", "negative input"));
        }
        Ok(x * x)
    }
}
```
<!-- from: crates/lumen-runtime/tests/embed_guide.rs -->
```rust
fn async_natives_settle_through_the_loop() {
    on_big_stack(|| {
        let (mut runtime, console) = runtime_with_console();
        assert!(runtime.engine().define_module::<host::Module>().is_ok());
        runtime
            .eval(
                "host.slow_square(7).then(v => console.log('ok', v));
                 host.slow_square(-1).catch(e => console.log(e.name, e.message));",
            )
            .unwrap();
        let output = console.text();
        assert!(output.contains("ok 49\n"), "{output}");
        assert!(output.contains("RangeError negative input\n"), "{output}");
    });
}
```

### Own the thread

A host that owns the thread (a UI, a game loop) calls `runtime.run_until_idle()`, which runs
everything that is ready now and returns a `LoopStatus` without blocking: `next_timer_ms` is when to
call again, `pending_tasks` says something is in flight, `idle` says the program finished and
`halted` says `process.exit` or a termination ended the realm. `wait_for_completion(timeout)`
blocks until a completion or `runtime.waker()` fires.

<!-- from: crates/lumen-runtime/tests/embed_guide.rs -->
```rust
fn drive_the_loop_yourself() {
    on_big_stack(|| {
        let (mut runtime, console) = runtime_with_console();
        let _ = runtime.engine().eval_value("setTimeout(() => console.log('tick'), 30)");

        let status = runtime.run_until_idle();
        assert!(!status.idle && !status.halted);
        let wait = status.next_timer_ms.expect("a timer is pending");
        assert!(wait > 0.0 && wait <= 30.0);

        std::thread::sleep(Duration::from_millis(40));
        let status = runtime.run_until_idle();
        assert!(status.idle);
        assert_eq!(console.text(), "tick\n");
    });
}
```

### Run a program as a guest

`Runtime::new_embedded(Embedding { .. })` makes a realm with its own `argv`, environment, working
directory, standard streams and an interrupt flag, in which `process.exit` ends the realm and not the
host process. `run_embedded_source(path, src)` runs a CommonJS program held in memory
(`run_embedded_main(path)` reads it from disk) and returns how it ended: `RealmExit::Exited(code)`,
`Terminated` or `HeapLimit`.

<!-- from: crates/lumen-runtime/tests/embed_guide.rs -->
```rust
struct Capture(Arc<Mutex<Vec<u8>>>);

impl Write for Capture {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
```
<!-- from: crates/lumen-runtime/tests/embed_guide.rs -->
```rust
fn embedding(stdout: Arc<Mutex<Vec<u8>>>) -> Embedding {
    Embedding {
        argv: vec!["host".into(), "program.cjs".into()],
        env: Vec::new(),
        cwd: std::env::temp_dir(),
        stdin: Box::new(std::io::empty()),
        stdout: SharedWriter::new(Capture(stdout)),
        stderr: SharedWriter::new(std::io::sink()),
        interrupt: Arc::new(AtomicBool::new(false)),
        live_object_limit: None,
        spawner: None,
    }
}
```
<!-- from: crates/lumen-runtime/tests/embed_guide.rs -->
```rust
fn an_embedded_realm_cannot_exit_the_host() {
    let stdout = Arc::new(Mutex::new(Vec::new()));
    let sink = stdout.clone();
    let exit = on_big_stack(move || {
        let mut runtime = Runtime::new_embedded(embedding(sink));
        runtime.run_embedded_source("program.cjs", "console.log('before'); process.exit(3);")
    });
    assert_eq!(exit, RealmExit::Exited(3));
    assert_eq!(String::from_utf8_lossy(&stdout.lock().unwrap()), "before\n");
}
```

`runtime.terminator()` is a handle that stops the realm from another thread however it is blocked,
and `live_object_limit` ends a realm that allocates without bound:

<!-- from: crates/lumen-runtime/tests/embed_guide.rs -->
```rust
fn stop_an_embedded_realm_from_another_thread() {
    let (handle_tx, handle_rx) = std::sync::mpsc::channel();
    let realm = std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(move || {
            let mut runtime = Runtime::new_embedded(embedding(Arc::default()));
            handle_tx.send(runtime.terminator().unwrap()).unwrap();
            runtime.run_embedded_source("program.cjs", "for (;;) {}")
        })
        .unwrap();

    let terminator = handle_rx.recv().unwrap();
    std::thread::sleep(Duration::from_millis(100));
    terminator.terminate();
    assert_eq!(realm.join().unwrap(), RealmExit::Terminated);
}
```
<!-- from: crates/lumen-runtime/tests/embed_guide.rs -->
```rust
fn bound_a_realm_by_live_objects() {
    let exit = on_big_stack(|| {
        let mut config = embedding(Arc::default());
        config.live_object_limit = Some(200_000);
        let mut runtime = Runtime::new_embedded(config);
        runtime.run_embedded_source("program.cjs", "const keep = []; for (;;) keep.push({});")
    });
    assert_eq!(exit, RealmExit::HeapLimit);
}
```

## Python

`lumen_py::Interp` is one interpreter: its own modules, `sys`, import system and threads. It is
`!Send`; create and use it on one OS thread. The tests install `ClassAlloc` so the heap limit works,
and capture output with an `Output` implementation:

<!-- from: crates/lumen-py/tests/embed_guide.rs -->
```rust
#[global_allocator]
static ALLOC: ClassAlloc = ClassAlloc;
```
<!-- from: crates/lumen-py/tests/embed_guide.rs -->
```rust
struct Captured {
    out: String,
    err: String,
}
```
<!-- from: crates/lumen-py/tests/embed_guide.rs -->
```rust
struct Capture(Rc<RefCell<Captured>>);

impl Output for Capture {
    fn write_stdout(&mut self, bytes: &[u8]) {
        self.0.borrow_mut().out.push_str(&String::from_utf8_lossy(bytes));
    }

    fn write_stderr(&mut self, bytes: &[u8]) {
        self.0.borrow_mut().err.push_str(&String::from_utf8_lossy(bytes));
    }
}
```
<!-- from: crates/lumen-py/tests/embed_guide.rs -->
```rust
fn interpreter() -> (Interp, Rc<RefCell<Captured>>) {
    let captured = Rc::new(RefCell::new(Captured::default()));
    let mut it = Interp::new();
    it.set_output(Box::new(Capture(captured.clone())));
    (it, captured)
}
```

### Run code

`run_source(source, name)` compiles and runs a module as `__main__` and returns the exit status as
the `python` binary would: 0, a `SystemExit` code, or 1 after printing an uncaught exception's
traceback to stderr. `set_output` redirects `sys.stdout` and `sys.stderr`; `set_argv` and `set_path`
set `sys.argv` and `sys.path`.

<!-- from: crates/lumen-py/tests/embed_guide.rs -->
```rust
fn run_a_script_and_capture_its_output() {
    on_big_stack(|| {
        let (mut it, captured) = interpreter();
        it.set_argv(&["app".into(), "--fast".into()]);
        let status = it.run_source("import sys\nprint('hello', sys.argv[1:])\n", "<embed>");
        it.flush_out();
        assert_eq!(status, 0);
        assert_eq!(captured.borrow().out, "hello ['--fast']\n");
    });
}
```
<!-- from: crates/lumen-py/tests/embed_guide.rs -->
```rust
fn exit_status_and_uncaught_errors() {
    on_big_stack(|| {
        let (mut it, captured) = interpreter();
        assert_eq!(it.run_source("import sys\nsys.exit(3)\n", "<exit>"), 3);

        let (mut it2, captured2) = interpreter();
        let status = it2.run_source("def f():\n    raise ValueError('boom')\nf()\n", "<fail>");
        assert_eq!(status, 1);
        let err = captured2.borrow().err.clone();
        assert!(err.contains("Traceback (most recent call last)"), "{err}");
        assert!(err.contains("File \"<fail>\", line 2, in f"), "{err}");
        assert!(err.contains("ValueError: boom"), "{err}");
        assert_eq!(captured.borrow().err, "");
    });
}
```

### Import and call from Rust

`MemPlatform` serves modules from memory in front of the real file system (use `StdPlatform` for
files alone). `import_module(name)` returns the module object, `module_dict` its namespace, and
`call(&callee, positional, keyword_pairs)` calls any callable value. `Value` is `None`, `Bool`, `Int`,
`Float` or `Obj` (strings, containers and instances are objects; `Value::str(..)` builds a string and
`as_str()` reads one back). A keyword name is the string object inside a `Value::Obj`.

<!-- from: crates/lumen-py/tests/embed_guide.rs -->
```rust
fn attribute(it: &mut Interp, module: &Obj, name: &str) -> Value {
    let namespace = it.module_dict(module);
    dict_get_str(&namespace, name).expect("the module defines the name")
}
```
<!-- from: crates/lumen-py/tests/embed_guide.rs -->
```rust
fn import_a_module_and_call_into_it() {
    on_big_stack(|| {
        let platform = MemPlatform::with_table(Box::new(StdPlatform::new()), LIBRARY);
        let mut it = Interp::with_platform(Box::new(platform));
        it.set_path(&["/lib".into()]);

        let module = it.import_module("greeter").settled();
        let greet = attribute(&mut it, &module, "greet");

        let text = it.call(&greet, vec![Value::str("ada")], vec![]).settled();
        assert_eq!(text.as_str(), Some("Hello, ada!"));

        let Value::Obj(keyword) = Value::str("punctuation") else { unreachable!() };
        let text = it
            .call(&greet, vec![Value::str("ada")], vec![(keyword, Value::str("?"))])
            .settled();
        assert_eq!(text.as_str(), Some("Hello, ada?"));
    });
}
```

A Python exception is the `Err(Obj)` of the call. `format_exception(&e)` renders the traceback;
`is_exc_instance` checks a class by name.

<!-- from: crates/lumen-py/tests/embed_guide.rs -->
```rust
fn a_python_exception_is_a_value() {
    on_big_stack(|| {
        let (mut it, _) = interpreter();
        assert_eq!(it.run_source("def explode():\n    raise KeyError('missing')\n", "<lib>"), 0);
        let main = it.import_module("__main__").settled();
        let explode = attribute(&mut it, &main, "explode");

        let exception = it.call(&explode, vec![], vec![]).thrown();
        assert!(it.exc_is(&exception, "KeyError"));
        let report = it.format_exception(&exception);
        assert!(report.contains("File \"<lib>\", line 2, in explode"), "{report}");
        assert!(report.ends_with("KeyError: 'missing'\n"), "{report}");
    });
}
```

### Natives

Declare them with `lumen-bind` and register the module with `lumen_py::bind::module_object::<M>(&mut
interp)`, after which `import <name>` works ([bind.md](bind.md#registration)). A module that takes
`&mut Interp` can call back into Python:

<!-- from: crates/lumen-py/tests/embed_guide.rs -->
```rust
#[lumen_bind::module(name = "host")]
pub mod host {
    use lumen_bind::{NativeError, NativeResult};

    #[op]
    pub fn double(x: f64) -> f64 {
        x * 2.0
    }

    #[op]
    pub fn checked_sqrt(x: f64) -> NativeResult<f64> {
        if x < 0.0 {
            return Err(NativeError::value_error("math domain error"));
        }
        Ok(x.sqrt())
    }
}
```
<!-- from: crates/lumen-py/tests/embed_guide.rs -->
```rust
fn natives_declared_with_lumen_bind() {
    on_big_stack(|| {
        let (mut it, captured) = interpreter();
        module_object::<host::Module>(&mut it).settled();
        let status = it.run_source(
            "import host\nprint(host.double(21))\ntry:\n    host.checked_sqrt(-1)\nexcept ValueError as e:\n    print('ValueError:', e)\n",
            "<native>",
        );
        it.flush_out();
        assert_eq!(status, 0);
        assert_eq!(captured.borrow().out, "42.0\nValueError: math domain error\n");
    });
}
```
<!-- from: crates/lumen-py/tests/embed_guide.rs -->
```rust
fn a_native_may_call_back_into_python() {
    #[lumen_bind::module(name = "callbacks")]
    pub mod callbacks {
        use lumen_py::bind::{Interp, Value, R};

        #[op]
        pub fn apply_twice(it: &mut Interp, f: &Value, x: f64) -> R<Value> {
            let once = it.call(f, vec![Value::Float(x)], vec![])?;
            it.call(f, vec![once], vec![])
        }
    }

    on_big_stack(|| {
        let (mut it, captured) = interpreter();
        module_object::<callbacks::Module>(&mut it).settled();
        let status = it.run_source(
            "import callbacks\nprint(callbacks.apply_twice(lambda x: x * 3, 2))\n",
            "<callback>",
        );
        it.flush_out();
        assert_eq!(status, 0);
        assert_eq!(captured.borrow().out, "18.0\n");
    });
}
```

### Limits and interrupts

- `interp.set_heap_limit(bytes)`: allocations that would take the process past the budget raise
  `MemoryError`. The count is exact only when `ClassAlloc` is the `#[global_allocator]`.
- `interp.interrupt_handle()` returns an `InterruptHandle` that is `Send` and `Clone`.
  `handle.interrupt()` stops the script from any thread, however it is blocked; the script gets a
  `KeyboardInterrupt` it can catch, and an uncaught one ends `run_source` with status 130.
  `was_interrupted()` reports it. `set_interrupt(Arc<AtomicBool>)` installs a flag you own instead.
- `set_int_max_str_digits` sets the limit on int/str conversions.

<!-- from: crates/lumen-py/tests/embed_guide.rs -->
```rust
fn memory_budget() {
    on_big_stack(|| {
        let (mut it, captured) = interpreter();
        it.set_heap_limit(64 << 20);
        let status = it.run_source(
            "chunks = []\ntry:\n    while True:\n        chunks.append(bytearray(1 << 20))\nexcept MemoryError:\n    chunks.clear()\n    print('MemoryError')\n",
            "<budget>",
        );
        it.flush_out();
        assert_eq!(status, 0);
        assert_eq!(captured.borrow().out, "MemoryError\n");
    });
}
```
<!-- from: crates/lumen-py/tests/embed_guide.rs -->
```rust
fn interrupt_from_another_thread() {
    on_big_stack(|| {
        let (mut it, captured) = interpreter();
        let handle = it.interrupt_handle();
        let watchdog = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            handle.interrupt();
        });
        let status = it.run_source("while True:\n    pass\n", "<spin>");
        watchdog.join().unwrap();
        assert_eq!(status, 130);
        assert!(it.was_interrupted());
        assert!(captured.borrow().err.contains("KeyboardInterrupt"));
    });
}
```

### Threads

Python's `threading` module starts real OS threads that share one interpreter under a global
interpreter lock (`Gil`, `crates/lumen-py/src/threads.rs`); only the thread holding the lock runs
Python code. The `Interp` itself belongs to the thread that created it. To run several interpreters
at once, create one per OS thread (with a stack of at least 64 MiB, as the test does); they share no
state.

<!-- from: crates/lumen-py/tests/embed_guide.rs -->
```rust
fn python_threads_run_under_the_gil() {
    on_big_stack(|| {
        let (mut it, captured) = interpreter();
        let status = it.run_source(
            r#"
import threading

total = 0
lock = threading.Lock()

def work():
    global total
    for _ in range(1000):
        with lock:
            total += 1

threads = [threading.Thread(target=work) for _ in range(4)]
for t in threads:
    t.start()
for t in threads:
    t.join()
print(total)
"#,
            "<threads>",
        );
        it.flush_out();
        assert_eq!(status, 0, "{}", captured.borrow().err);
        assert_eq!(captured.borrow().out, "4000\n");
    });
}
```
<!-- from: crates/lumen-py/tests/embed_guide.rs -->
```rust
fn one_interpreter_per_os_thread() {
    let workers: Vec<_> = (0..3)
        .map(|n| {
            std::thread::Builder::new()
                .stack_size(1 << 26)
                .spawn(move || {
                    let (mut it, captured) = interpreter();
                    let status = it.run_source(&format!("print({n} * 10)\n"), "<worker>");
                    it.flush_out();
                    assert_eq!(status, 0);
                    let out = captured.borrow().out.clone();
                    out
                })
                .unwrap()
        })
        .collect();
    let outputs: Vec<String> = workers.into_iter().map(|w| w.join().unwrap()).collect();
    assert_eq!(outputs, ["0\n", "10\n", "20\n"]);
}
```

## Luau

`lumen_luau::Runtime` holds a heap, the globals and the standard libraries (`Runtime::bare()` has
none). Its values (`lumen_luau::Value`) belong to its heap, which is thread-local, so a `Runtime` is
`!Send` and its values must not leave it.

### Run code and read results

`rt.load(source, chunkname)` compiles a chunk (`"=name"` shows as `name` in messages, `"@path"` as
a file) and returns the function, or the syntax error as a `LuauError`. `rt.run_main(function,
&args)` runs it as the main coroutine, with `args` as its varargs, and returns all its return values.

<!-- from: crates/lumen-luau/tests/embed_guide.rs -->
```rust
fn run_a_script_and_read_its_results() {
    on_big_stack(|| {
        let mut rt = Runtime::new();
        let chunk = rt.load(b"return 6 * 7, 'done'", "=answer").unwrap();
        let results = rt.run_main(chunk, &[]).unwrap();
        assert!(matches!(results[0], Value::Num(n) if n == 42.0));
        assert!(matches!(&results[1], Value::Str(s) if s.as_bytes() == b"done"));
    });
}
```
<!-- from: crates/lumen-luau/tests/embed_guide.rs -->
```rust
fn script_arguments_are_the_chunk_varargs() {
    on_big_stack(|| {
        let mut rt = Runtime::new();
        let chunk = rt.load(b"local a, b = ...; return a .. b", "=args").unwrap();
        let results = rt.run_main(chunk, &[Value::str("x"), Value::str("y")]).unwrap();
        assert!(matches!(&results[0], Value::Str(s) if s.as_bytes() == b"xy"));
    });
}
```

`print` writes through `rt.output`, a boxed `FnMut(&[u8])`:

<!-- from: crates/lumen-luau/tests/embed_guide.rs -->
```rust
fn capture_print() {
    on_big_stack(|| {
        let mut rt = Runtime::new();
        let lines = Rc::new(RefCell::new(Vec::<u8>::new()));
        let sink = lines.clone();
        rt.output = Box::new(move |bytes| sink.borrow_mut().extend_from_slice(bytes));
        let chunk = rt.load(b"print('captured', 1)", "=print").unwrap();
        rt.run_main(chunk, &[]).unwrap();
        assert_eq!(String::from_utf8_lossy(&lines.borrow()), "captured\t1\n");
    });
}
```

### Call functions and exchange values

`rt.get_global(name)` and `rt.set_global(name, value)` read and write globals; `rt.call(&function,
&args)` calls any function value and returns its results. A table is an object in the heap:
`obj::new_table(Table::new())` makes one, and `obj::table` / `obj::table_mut` borrow it.

<!-- from: crates/lumen-luau/tests/embed_guide.rs -->
```rust
fn call_a_function_from_rust() {
    on_big_stack(|| {
        let mut rt = Runtime::new();
        let chunk = rt
            .load(b"function add(a, b) return a + b, a * b end", "=lib")
            .unwrap();
        rt.run_main(chunk, &[]).unwrap();

        let add = rt.get_global("add");
        let results = rt.call(&add, &[Value::Num(2.0), Value::Num(3.0)]).unwrap();
        assert!(matches!(results[0], Value::Num(n) if n == 5.0));
        assert!(matches!(results[1], Value::Num(n) if n == 6.0));
    });
}
```
<!-- from: crates/lumen-luau/tests/embed_guide.rs -->
```rust
fn exchange_tables_with_a_script() {
    on_big_stack(|| {
        let mut rt = Runtime::new();
        let settings = new_table(Table::new());
        let Value::Table(handle) = &settings else { unreachable!() };
        table_mut(handle).set_str("retries", Value::Num(3.0));
        table_mut(handle).set_str("name", Value::str("demo"));
        rt.set_global("settings", settings.clone());

        let chunk = rt
            .load(b"settings.retries += 1; return settings.name .. settings.retries", "=table")
            .unwrap();
        let results = rt.run_main(chunk, &[]).unwrap();
        assert!(matches!(&results[0], Value::Str(s) if s.as_bytes() == b"demo4"));
        assert!(matches!(table(handle).get_str(b"retries"), Value::Num(n) if n == 4.0));
    });
}
```

### Errors

A `LuauError` has a `value` (any Luau value: `error({code = 7})` throws a table) and
`message()`, which is the text for a string error and a description otherwise. After a failed
`run_main` or `call`, `rt.trace` holds the frames of the failure, innermost first.

<!-- from: crates/lumen-luau/tests/embed_guide.rs -->
```rust
fn errors_carry_a_message_and_a_trace() {
    on_big_stack(|| {
        let mut rt = Runtime::new();

        let syntax = rt.load(b"local = 1", "=broken").unwrap_err();
        assert!(syntax.message().starts_with("broken:1:"), "{}", syntax.message());

        let chunk = rt
            .load(b"local function inner() error('boom') end\nlocal function outer() inner() end\nouter()", "=app")
            .unwrap();
        let failure = rt.run_main(chunk, &[]).unwrap_err();
        assert_eq!(failure.message(), "app:1: boom");
        assert!(rt.trace.iter().any(|line| line.contains("inner")), "{:?}", rt.trace);
        assert!(rt.trace.iter().any(|line| line.contains("outer")), "{:?}", rt.trace);
    });
}
```
<!-- from: crates/lumen-luau/tests/embed_guide.rs -->
```rust
fn any_value_can_be_thrown() {
    on_big_stack(|| {
        let mut rt = Runtime::new();
        let chunk = rt.load(b"error({code = 7})", "=throw").unwrap();
        let failure = rt.run_main(chunk, &[]).unwrap_err();
        let Value::Table(error) = &failure.value else { panic!("expected a table") };
        assert!(matches!(table(error).get_str(b"code"), Value::Num(n) if n == 7.0));
        assert_eq!(failure.message(), "(table error object)");
    });
}
```

### Natives

Declare them with `lumen-bind` and install with `lumen_luau::bind::install_module::<M>(&mut rt,
Some("name"))` ([bind.md](bind.md#registration)). A native error reaches Luau as a table with
`kind`, `message`, `code` and `errno` fields whose `tostring` is the message; to Rust it is a
`LuauError` whose `message()` is that text.

<!-- from: crates/lumen-luau/tests/embed_guide.rs -->
```rust
#[lumen_bind::module(name = "host")]
pub mod host {
    use lumen_bind::{NativeError, NativeResult};

    #[op]
    pub fn double(x: f64) -> f64 {
        x * 2.0
    }

    #[op]
    pub fn checked_sqrt(x: f64) -> NativeResult<f64> {
        if x < 0.0 {
            return Err(NativeError::value_error("math domain error"));
        }
        Ok(x.sqrt())
    }
}
```
<!-- from: crates/lumen-luau/tests/embed_guide.rs -->
```rust
fn natives_declared_with_lumen_bind() {
    on_big_stack(|| {
        let mut rt = Runtime::new();
        install_module::<host::Module>(&mut rt, Some("host")).unwrap();
        let chunk = rt
            .load(
                b"local ok, err = pcall(host.checked_sqrt, -1)\nreturn host.double(21), ok, err.kind, tostring(err)",
                "=native",
            )
            .unwrap();
        let results = rt.run_main(chunk, &[]).unwrap();
        assert!(matches!(results[0], Value::Num(n) if n == 42.0));
        assert!(matches!(results[1], Value::Bool(false)));
        assert!(matches!(&results[2], Value::Str(s) if s.as_bytes() == b"value"));
        assert!(matches!(&results[3], Value::Str(s) if s.as_bytes() == b"math domain error"));
    });
}
```

`register_module::<M>(&mut rt)` registers a module without a global: `require("name")` returns it.
`install_module` with a name does both.

<!-- from: crates/lumen-luau/tests/embed_guide.rs -->
```rust
fn require_a_native_module() {
    on_big_stack(|| {
        let mut rt = Runtime::new();
        register_module::<host::Module>(&mut rt).unwrap();
        let chunk = rt
            .load(b"local host = require('host') return host.double(4), _G.host == nil", "=req")
            .unwrap();
        let results = rt.run_main(chunk, &[]).unwrap();
        assert!(matches!(results[0], Value::Num(n) if n == 8.0));
        assert!(matches!(results[1], Value::Bool(true)));
    });
}
```

### Coroutines

Luau coroutines are the language's only concurrency; there is no event loop or timer. From Rust,
`new_coroutine(function)` creates one, `resume(&mut rt, &thread, &args)` runs it to its next yield or
return, and `co_status` reports `Suspended`, `Running`, `Normal` or `Dead`:

<!-- from: crates/lumen-luau/tests/embed_guide.rs -->
```rust
fn drive_a_coroutine_from_rust() {
    on_big_stack(|| {
        let mut rt = Runtime::new();
        let chunk = rt
            .load(
                b"return function(a) local b = coroutine.yield(a + 1) return a + b end",
                "=co",
            )
            .unwrap();
        let body = rt.run_main(chunk, &[]).unwrap().remove(0);

        let co = new_coroutine(body);
        let Value::Thread(thread) = &co else { unreachable!() };

        let yielded = resume(&mut rt, thread, &[Value::Num(10.0)]).unwrap();
        assert!(matches!(yielded[0], Value::Num(n) if n == 11.0));
        assert_eq!(co_status(thread), CoStatus::Suspended);

        let finished = resume(&mut rt, thread, &[Value::Num(5.0)]).unwrap();
        assert!(matches!(finished[0], Value::Num(n) if n == 15.0));
        assert_eq!(co_status(thread), CoStatus::Dead);
    });
}
```

A script run by `run_main` is itself a coroutine. If it yields to the top, `run_main` fails with
"thread yielded unexpectedly"; `run_main_with(function, &args, on_yield)` calls `on_yield` at each
yield and resumes it, which is how a host schedules scripts:

<!-- from: crates/lumen-luau/tests/embed_guide.rs -->
```rust
fn a_script_may_yield_out_of_run_main() {
    on_big_stack(|| {
        let mut rt = Runtime::new();
        let chunk = rt.load(b"coroutine.yield(1)", "=yield").unwrap();
        let failure = rt.run_main(chunk, &[]).unwrap_err();
        assert_eq!(failure.message(), "thread yielded unexpectedly");

        let chunk = rt.load(b"coroutine.yield(1) coroutine.yield(2) return 3", "=yield").unwrap();
        let mut seen = 0;
        let results = rt
            .run_main_with(chunk, &[], |_| {
                seen += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(seen, 2);
        assert!(matches!(results[0], Value::Num(n) if n == 3.0));
    });
}
```

A native can yield too ([bind.md](bind.md#natives-that-suspend)).

### Limits and isolation

- `rt.set_interrupt(handle)` with a `lumen_common::limits::InterruptHandle` (the type Python's
  `interrupt_handle` uses): once another thread calls `handle.interrupt()`, the script fails with
  `INTERRUPTED` ("interrupted") at its next safepoint (loop back-edges, calls and native calls).
  The VM polls only when an interrupt or heap limit is set.
- `rt.set_heap_limit(bytes)`: a budget for what the runtime allocates from then on, checked at the
  same safepoints. Over it, a full collection runs, and if the heap is still over, the script gets
  "not enough memory". The count is the runtime's object slabs, exact without any allocator
  support, or what the thread allocated through `ClassAlloc` when that is the global allocator
  and counts more (`rt.heap_used()`).
- Call depth: at most 19999 Lua calls and 200 nested native calls, after which the script gets a
  catchable "stack overflow" or "C stack overflow" error.
- `rt.set_alloc_limit(bytes)`: the largest single allocation (`table.create`, `string.rep`,
  `buffer.create`).
- `rt.sandbox()`: makes the standard libraries read-only and gives each script its own writable
  globals, as Roblox's sandbox does.

<!-- from: crates/lumen-luau/tests/embed_guide.rs -->
```rust
fn stop_a_script_from_another_thread() {
    on_big_stack(|| {
        let mut rt = Runtime::new();
        let stop = InterruptHandle::new();
        rt.set_interrupt(stop.clone());
        let watchdog = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(100));
            stop.interrupt();
        });
        let chunk = rt.load(b"while true do end", "=spin").unwrap();
        let failure = rt.run_main(chunk, &[]).unwrap_err();
        watchdog.join().unwrap();
        assert_eq!(failure.message(), lumen_luau::runtime::INTERRUPTED);
    });
}
```
<!-- from: crates/lumen-luau/tests/embed_guide.rs -->
```rust
fn heap_limit() {
    on_big_stack(|| {
        let mut rt = Runtime::new();
        rt.set_heap_limit(64 << 20);
        let chunk = rt
            .load(b"local keep = {} while true do keep[#keep + 1] = {} end", "=grow")
            .unwrap();
        let failure = rt.run_main(chunk, &[]).unwrap_err();
        assert_eq!(failure.message(), "not enough memory");
    });
}
```
<!-- from: crates/lumen-luau/tests/embed_guide.rs -->
```rust
fn sandbox_a_runtime() {
    on_big_stack(|| {
        let mut rt = Runtime::new();
        rt.sandbox();
        let chunk = rt
            .load(b"string.upper = nil", "=attack")
            .unwrap();
        let failure = rt.run_main(chunk, &[]).unwrap_err();
        assert!(failure.message().contains("readonly"), "{}", failure.message());

        let chunk = rt.load(b"counter = (counter or 0) + 1 return counter", "=ok").unwrap();
        let results = rt.run_main(chunk, &[]).unwrap();
        assert!(matches!(results[0], Value::Num(n) if n == 1.0));
    });
}
```
<!-- from: crates/lumen-luau/tests/embed_guide.rs -->
```rust
fn limits() {
    on_big_stack(|| {
        let mut rt = Runtime::new();
        rt.set_alloc_limit(1 << 20);
        let chunk = rt.load(b"return pcall(table.create, 1e7)", "=alloc").unwrap();
        let results = rt.run_main(chunk, &[]).unwrap();
        assert!(matches!(results[0], Value::Bool(false)));

        let chunk = rt
            .load(b"local function f() return f() + 1 end return pcall(f)", "=depth")
            .unwrap();
        let results = rt.run_main(chunk, &[]).unwrap();
        assert!(matches!(results[0], Value::Bool(false)));
        assert!(matches!(&results[1], Value::Str(s) if s.as_bytes().ends_with(b"stack overflow")));
    });
}
```

`require` returns a registered native module by name, and otherwise loads a file relative to
`rt.script_dir`.

## JavaScript and Python in one process

The two engines are independent: a JS `Engine` and a Python `Interp` can live on the same thread
and share nothing but what you pass. A `lumen-bind` module declared once can be installed in both,
and the Rust side is where values move between them (as strings, numbers and bytes). The test
`crates/lumen-py/tests/dual_lang.rs` binds one `#[op]` module into both engines, and
`crates/lumen-bind/tests/guide.rs` does it for all three languages on one thread
(`one_declaration_three_hosts_one_thread`).

## What an embedder must not assume

- Engines are `!Send`; threads share only plain data and handles.
- `heap_limit` in JS and Python depends on `ClassAlloc` being the global allocator.
- A JS `Value` has no `Debug`; match on `Result`s instead of `unwrap`.
- Only JS runs `#[op(async)]` natives off the script thread; Python and Luau compute them when
  called (see [bind.md](bind.md#natives-that-suspend)).
