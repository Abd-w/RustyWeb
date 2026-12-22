# JavaScript and TypeScript (`crates/lumen-js`)

A from-scratch ECMAScript engine, plus a runtime on top (event loop, Node and Web APIs). The
crate is planned to be renamed `crates/lumen-js`; see [../roadmap.md](../roadmap.md).

## Front end

- `lexer.rs`, `parser.rs`: the full language, including ES modules (top-level await,
  `import defer`, source phase), and TypeScript syntax (types are stripped with positions
  preserved).
- `bytecode/compiler.rs` compiles each function to the JS stack bytecode (`bytecode.rs`,
  slot-homed locals, per-site inline caches for properties and free names). `Chunk` is the
  compiled function.
- `typescript/` (feature `typed`): the TypeScript / JSDoc analysis behind `lumen-cli typed`.
  This is the front-end half of the design in [../typed-tier.md](../typed-tier.md); code
  generation from the facts is not implemented.

## Runtime

Language surface: generators and `async`/`await` (stackful coroutines; async bodies suspend on
the bytecode VM itself), full `RegExp` (including `\p{...}` and inline modifiers), typed arrays,
`Proxy`/`Reflect`, `Intl` (feature `intl`, ECMA-402 with CLDR tables, the largest contributor to
binary size), and `Temporal`.

Execution tiers:

- **Tree-walking interpreter** (`interpreter.rs`, `eval.rs`): the reference oracle. The spec
  semantics live here and the other tier must match it observably (`lumen-difftest` checks this).
- **Bytecode VM** (default): functions compile whole or not at all, with no deoptimization of the
  bytecode tier.
- **JIT** (feature `jit`, on `lumen-codegen`): hot functions and loops compile to native code
  (x86-64, AArch64, ARM Linux, and a WebAssembly module on wasm32). See [../jit.md](../jit.md) and
  [../jit-optimizations.md](../jit-optimizations.md).

Selection: `--tier=interp|bytecode` or `LUMEN_TIER=interp`. JIT switches: `LUMEN_NO_JIT`,
`LUMEN_JIT_EAGER`, `LUMEN_TIER_LOG`, `LUMEN_JIT_DUMP=<dir>`.

Other pieces: ahead-of-time compilation ([../aot.md](../aot.md), `lumen-aot`), the `embed` API
(native-function registration, host state, event-loop hooks, `JsHost` for `lumen-bind`), and the
runtime crates listed in the [README](../../README.md#the-javascript-runtime). Native Web and Node
pieces are described in `docs/native-*.md` ([index](../README.md)).

Embedding the engine from Rust: [../embedding.md](../embedding.md#javascript). Declaring natives:
[../bind.md](../bind.md).

## Use of lumen-vm and extensions

JS runs on these shared pieces: the heap and collector (`Gc<Object>` with
`GcPayload` in `value/gc_edges.rs` and `CollectHost` as `JsCollect` in `interpreter/collect.rs`),
the string core and shapes (`jstr.rs`, `lstr.rs`, `value/props/shapes.rs`), frame and tier
state, the register bytecode loop and the JIT (`lumen_vm::bytecode`, `exec::native`). It adds:
the object payload with inline property and element slots, JS scopes (`Env`), the JS encoding
layer on strings (UTF-8 plus UTF-16 index), the compiler to JS stack bytecode and the stack VM
that still runs what does not translate.

## The shared loop

| | |
|---|---|
| Interpreter | `lumen_vm::bytecode` dispatch loop, register machine, `Lang` impl `JsLang` |
| JIT | the shared JIT of `lumen-vm`; JS layout emitters in `bytecode/shared/emit/` |
| JIT policy | `Engine::set_jit_mode`, `LUMEN_VM_JIT`, `LUMEN_NO_JIT` |
| Fallback | `bytecode::drive_vm` / `run_vm_frames`, the JS stack VM |

The JS compiler is unchanged. Each compiled `Chunk` is translated to a `Proto<JsLang>` on its
first run (`bytecode/shared.rs`, `shared/translate.rs`, `shared/lang.rs`, `shared/ext.rs`).
Operand-stack depth maps to registers; ops with a core equivalent use it (arithmetic, compares,
jumps, `GetField` / `SetField` with the JS property cache, `GetIndex` / `SetIndex`, handlers);
JS-specific ops are extension ops (bitwise operators with inline 32-bit integer JIT support,
loose equality, name and capture loads and stores over the chunk's caches, `CALL`, `NEW`); every
other op runs the stack VM's own arm for that op as a single step. Functions that do not
translate (generators, async functions, derived constructors, more than 250 registers,
`f.arguments`) run on the stack VM; `LUMEN_JS_LOOP_LOG=1` prints why. The register layout,
the opcode mapping table and the full design are in [../lumen-vm.md](../lumen-vm.md).

The JS-specific JIT and its native AOT tier (container format 7) are deleted; ahead-of-time
machine code for JS is the shared JIT's, carried in the bytecode bundle (see
[../aot.md](../aot.md)). Correctness: test262 passes identically to the deleted path
(47530/47533 on `built-ins` and `language`). Remaining work (generators, async functions and
derived constructors on the shared coroutine support, and the shared-JIT performance rows) is
listed in [../lumen-vm.md](../lumen-vm.md#remaining-work).

## Standard library and runtime modules

ECMAScript built-ins are in the engine (`builtins/`). The runtime adds `console`, `process`,
timers, the WinterTC Minimum Common API (`lumen-web`: fetch with verified HTTPS through
`lumen-tls`, URL, streams, crypto, ...), `Lumen.serve`, `node:` modules (`lumen-node`: fs, path,
os, Buffer, worker_threads, sqlite, N-API addons, ...), ESM and CommonJS loaders, and a
browser build. Details and deferred items are in the [README](../../README.md#the-javascript-runtime)
and the checklists at the top of `crates/lumen-web/src/lib.rs` and `crates/lumen-node/src/lib.rs`.

## Conformance

- test262: 53,577/53,577 (including annexB, intl402, staging), on the bytecode tier and with
  `LUMEN_TIER=interp`. One test is skipped (`annexB/.../block-decl-func-skip-arguments.js`, which
  contradicts two SpiderMonkey staging tests and V8).
- Run: `scripts/test262-clone.sh` once, then `scripts/run-test262.sh` (harness:
  `crates/test262-runner`); `LUMEN_JIT_EAGER=1` runs the suite with eager JIT compilation.
- Tier agreement: `cargo run --release -p lumen-difftest -- --count 2000`.
- Node compatibility: `scripts/run-node-compat.sh` (`crates/node-compat-runner`).
  [../performance-roadmap.md](../performance-roadmap.md) carries a dated count; the figure
  changes often, so rerun the runner for a current one.

## Performance

Reference: Node (V8). The only recorded full comparison is
[../performance-roadmap.md](../performance-roadmap.md), taken at commit `d8d4e94` on 25 Sep 2026
(Ryzen 9 5950X, Windows 11, node v24.18.1, release build with the JIT): median 10.0x and geomean
8.9x of node's time over 127 micro-benchmarks, with wins on exception-heavy and backtracking-regex
cases and large gaps on numeric kernels and allocation. That snapshot is old; use
`scripts/bench-compare.sh` (v8-v7 on node, bun and lumen) and the scripts under `scripts/run-*.sh`
for current numbers.

## Known gaps

- The shared loop does not run generators, async functions or derived constructors (they run on
  the JS stack VM), and calls that are not run in place cost more than they did under the deleted
  JS JIT (see [../lumen-vm.md](../lumen-vm.md#remaining-work)).
- The typed tier does not yet generate code from type facts.
- Per-area deferred items (N-API surface, `fs.glob` options, package `imports` patterns,
  `process.getActiveResourcesInfo`) are listed in the README's runtime section.

## CLI

- `lumen-cli` (crate `lumen-cli`): the CLI for every Lumen language; JS is the default for the
  REPL, `-e` and stdin, and any `.js .mjs .cjs .ts .mts .cts .jsx .tsx` script (or `--lang js`,
  or a `node` shebang). REPL, `file.js [args]`, `-e 'code'`, `-p`, stdin (`-`), the `typed`
  analysis subcommand and the packaging entry points of `lumen-aot` (JS-only). See the README's
  "One CLI for every language". The binary becomes `lumen` once `crates/lumen-js` is renamed to
  `crates/lumen-js` and the test262 host below gets its own name.
- `lumen` (crate `lumen`, `src/bin/lumen.rs`): the minimal shell used as the test262 host;
  `lumen [--module] [--tier=interp|bytecode|jit] [--tier-threshold=N] [file.js ...]`,
  `-h` for all flags and environment variables.
