//! JS AOT blobs on the shared loop: the prototype images stored with each chunk, and the machine
//! code stored after a unit's bytecode, run the program the source runs.
#![cfg(feature = "compiler")]

use lumen_js::precompiled::{PrecompileBundle, SourceKind};
use lumen_js::{Completion, Engine, Precompiled};

const SOURCE: &str = r#"
function fib(n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
class P { constructor(x) { this.x = x; } get double() { return this.x * 2; } }
function sum(n) { let s = 0; for (let i = 0; i < n; i++) s += i * 0.5; return s; }
function shape(o) { return o.a + o.b; }
let total = 0;
for (let i = 0; i < 200; i++) total += shape({ a: i, b: 1 }) + sum(50);
const t = [1, 2, 3].map(v => `v${v}`).join(',');
globalThis.out = [fib(18), sum(5000), total, new P(4).double, 2n ** 70n, -5n, t, /a(b+)/.exec('xabbby')[1], 0.1 + 0.2, 'é'.length].join('|');
"#;

fn blob(native: bool) -> Vec<u8> {
    let mut bundle = PrecompileBundle::new();
    bundle.set_shared_native(native);
    bundle.add("app.js", SOURCE, SourceKind::Script).unwrap();
    bundle.finish()
}

fn read_out(engine: &mut Engine) -> String {
    match engine.eval("out", false).unwrap() {
        Completion::Value(v) => v,
        Completion::Throw { name, message } => panic!("{name}: {message}"),
    }
}

fn run_source() -> String {
    let mut engine = Engine::new();
    assert!(matches!(engine.eval(SOURCE, false).unwrap(), Completion::Value(_)));
    read_out(&mut engine)
}

fn run_blob(blob: &[u8]) -> String {
    let mut engine = Engine::new();
    let precompiled = Precompiled::from_bytes(blob.to_vec().into());
    assert!(matches!(engine.load_precompiled(&precompiled).unwrap(), Completion::Value(_)));
    read_out(&mut engine)
}

#[test]
fn images_run_like_their_source() {
    let want = run_source();
    assert!(want.starts_with("2584|"), "{want}");

    let plain = blob(false);
    let native = blob(true);
    assert!(native.len() > plain.len(), "the native image is stored with the bytecode");
    assert_eq!(Precompiled::from_bytes(plain.clone().into()).shared_native_units().unwrap(), 0);
    assert_eq!(Precompiled::from_bytes(native.clone().into()).shared_native_units().unwrap(), 1);
    Precompiled::from_bytes(plain.clone().into()).validate().unwrap();
    Precompiled::from_bytes(native.clone().into()).validate().unwrap();

    assert_eq!(run_blob(&plain), want, "bytecode with prototype images");
    assert_eq!(run_blob(&native), want, "machine code");
}
