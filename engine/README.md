# RustyWeb's JavaScript engine

This engine is meant to replace SpiderMonkey, the C++ engine inside Servo. The browser does not use it yet: it is a
Cargo workspace of its own, and RustyWeb's build does not compile it.

## Where it comes from

It is a fork of [Lumen](https://github.com/GerardSmit/lumen) at commit `91100715` (16 December 2026), under the MIT
licence in [LICENSE](LICENSE). Lumen's commits from 19 December broke function `arguments` objects and some compiled
code when we tested them, so check for that before taking later changes.

These parts of Lumen were left out: the Python, Luau and other languages, the Node runtime, the HTML and CSS crates,
and the parts of `lumen-common` that only they used. That also removed its optional C dependency (zstd). The crates
keep their Lumen names, so that fixes are easy to compare in both directions.

| Crate | What it holds |
|---|---|
| `lumen-js` | Parser, compiler, built-in objects and the embedding API |
| `lumen-vm` | Heap, garbage collector, bytecode loop and JIT |
| `lumen-codegen` | Machine code output |
| `lumen-common`, `lumen-os` | Shared tables and algorithms, and access to the operating system |
| `lumen-wasm` | The `WebAssembly` object, on top of Wasmtime |
| `lumen-bind` | Macros that expose Rust functions and types to JavaScript |
| `test262-runner`, `lumen-difftest` | Test tools |

`docs/` holds Lumen's own design notes. Some of them mention parts that are not here.

## Test it

Run these in `engine/`:

```sh
cargo test --profile ci --workspace --exclude test262-runner
```

The [standard JavaScript tests](https://github.com/tc39/test262) take about four minutes. Point `TEST262` at a checkout
of the commit that `.github/workflows/engine.yml` names:

```sh
TEST262=/path/to/test262 T262_KNOWN_FAILURES=test262-known-failures.txt \
  cargo run --release -p test262-runner -- language built-ins annexB intl402 staging
```

That fails when a test fails that `test262-known-failures.txt` does not list. After a fix, remove the lines it names, or
add `T262_UPDATE=1` to write the list again.

The [web platform's WebAssembly tests](https://github.com/web-platform-tests/wpt/tree/master/wasm) take about a minute.
Point `WPT` at a checkout, which needs only the folders `wasm` and `resources`:

```sh
WPT=/path/to/wpt cargo test --profile fast -p lumen-wasm --test wpt
```

Its list of known failures is `crates/lumen-wasm/tests/known-failures.txt`. `WPT_BLESS=1` writes it again.

To run one file: `cargo run --release -p lumen-js --bin lumen -- file.js`.

## Dates and numbers in other languages

`Intl` and the `toLocaleString` methods write what Node and Chrome write, in over 900 languages and regions. The text
comes from the [Unicode CLDR](https://cldr.unicode.org), in the same version (48) that Node 22 has, under the licence in
`crates/lumen-js/src/intl/cldr/LICENSE-UNICODE`. The data takes 4.3 MB in the program. A language is only unpacked when
a page uses it.

Sorting (`Intl.Collator`, `localeCompare`) and splitting into characters, words and sentences (`Intl.Segmenter`) use the
ICU4X crates, in the versions that Servo has. For words in Chinese, Japanese, Thai, Lao, Khmer and Burmese only their
dictionaries are used: `src/intl/dictionary_words.rs` looks for the words as ICU does, which gives better ones.

To make the data again, for a newer version: get the npm packages that the script's header names, unpack each into a
folder without the `cldr-` of its name, change `CLDR_VERSION` in the script, and run

```sh
python3 scripts/gen-intl-data.py /path/to/packages
```

`tests/language_data.rs` compares 3,304 results with Node's; `tests/fixtures/intl/samples.js` says how to get those
again. `LUMEN_LOCALES=en,de` in the environment builds only those languages in, and English.
