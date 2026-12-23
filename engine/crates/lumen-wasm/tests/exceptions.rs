//! Modules with the first form of exceptions, `try` and `catch`.

use std::rc::Rc;

use lumen_js::{Completion, Engine};
use lumen_wasm::NoHost;

const MODULE: &str = r#"(module
  (type $pair (func (param i32 i32) (result i32)))
  (import "env" "f" (func $f (param i32) (result i32)))
  (tag $a (export "a") (param i32))
  (tag $b (param i32 i64))
  (tag $none)
  (func $throw (param i32)
    (if (i32.eq (local.get 0) (i32.const 1)) (then (throw $a (i32.const 10))))
    (if (i32.eq (local.get 0) (i32.const 2)) (then (throw $b (i32.const 20) (i64.const 5))))
    (if (i32.eq (local.get 0) (i32.const 3)) (then (throw $none)))
    (if (i32.eq (local.get 0) (i32.const 4)) (then unreachable)))

  ;; Each handler, with the values of its exception.
  (func (export "catch") (param i32) (result i32)
    try (result i32)
      (call $throw (local.get 0)) (i32.const 1)
    catch $a (i32.add (i32.const 100))
    catch $b (i32.wrap_i64) (i32.add)
    catch_all (i32.const 7)
    end)

  ;; Without a handler for all.
  (func $some (export "some") (param i32) (result i32)
    try (result i32)
      (call $throw (local.get 0)) (i32.const 1)
    catch $a
    end)

  ;; A block with parameters, and branches out of the body and the handler.
  (func (export "branch") (param i32) (result i32)
    (local $n i32)
    (block $out (result i32)
      (i32.const 40)
      (i32.const 2)
      try $t (type $pair)
        i32.add
        local.set $n
        local.get $n
        local.get 0
        i32.eqz
        br_if $t
        drop
        (call $throw (local.get 0))
        (br $out (i32.const 3))
      catch $a
        local.get $n
        i32.add
        br $out
      catch_all
        i32.const 8
      end
      i32.const 1000
      i32.add))

  ;; An inner handler throws the exception of the outer one again.
  (func $again (export "again") (param i32) (result i32)
    try (result i32)
      try $outer (result i32)
        (call $throw (local.get 0)) (i32.const 1)
      catch_all
        try (result i32)
          (throw $none)
        catch $none (rethrow $outer)
        end
      end
    catch $a (i32.add (i32.const 200))
    catch $b (drop)
    end)

  ;; From the inner body past the middle handlers to the outer ones.
  (func (export "delegate") (param i32) (result i32)
    try $outer (result i32)
      try $middle (result i32)
        try (result i32)
          (call $throw (local.get 0)) (i32.const 1)
        delegate $outer
      catch_all (i32.const -1)
      end
    catch $a (i32.add (i32.const 300))
    catch_all (i32.const 301)
    end)

  ;; To the caller, although a handler is around it.
  (func $leave (param i32) (result i32)
    try (result i32)
      try (result i32)
        (call $throw (local.get 0)) (i32.const 1)
      delegate 1
    catch_all (i32.const -1)
    end)
  (func (export "leave") (param i32) (result i32)
    try (result i32)
      (call $leave (local.get 0))
    catch $a (i32.add (i32.const 400))
    end)

  ;; To a block in a handler, which is not in the body of that `try` any more.
  (func (export "handler") (param i32) (result i32)
    try (result i32)
      try (result i32)
        (throw $none)
      catch_all
        (block $here (result i32)
          try (result i32)
            (call $throw (local.get 0)) (i32.const 1)
          delegate $here)
      end
    catch $a (i32.add (i32.const 500))
    end)

  ;; `delegate` to one that has a `delegate`, in a loop.
  (func (export "chain") (param i32) (result i32)
    (local $sum i32)
    (loop $more
      try $last
        try $next
          try
            (call $throw (local.get 0))
          delegate $next
        delegate $last
      catch $a (local.set $sum (i32.add (local.get $sum)))
      catch_all (local.set $sum (i32.add (local.get $sum) (i32.const 1)))
      end
      (br_if $more (local.tee 0 (i32.sub (local.get 0) (i32.const 1)))))
    (local.get $sum))

  ;; No handlers at all, and code that nothing reaches.
  (func (export "bare") (param i32) (result i32)
    try (call $throw (local.get 0))
    end
    try (return (i32.const 6)) catch_all (unreachable)
    end
    (unreachable))

  (func (export "of script") (param i32) (result i32)
    try (result i32)
      (call $f (local.get 0))
    catch $a (i32.add (i32.const 600))
    catch_all (rethrow 0)
    end)
  )"#;

const CHECKS: &str = r#"
const module = new WebAssembly.Module(bytes);
let seen = [];
let throws = null;
const { exports } = new WebAssembly.Instance(module, { env: { f(n) { if (throws) throw throws; return n + 1; } } });
function run(name, n) {
    try { return exports[name](n); }
    catch (e) { return e instanceof WebAssembly.Exception ? (e.is(exports.a) ? "a" + e.getArg(exports.a, 0) : "other") : e.name; }
}
function check(name, wanted) {
    const got = wanted.map((_, n) => run(name, n));
    if (JSON.stringify(got) !== JSON.stringify(wanted)) seen.push(`${name}: got ${JSON.stringify(got)}, not ${JSON.stringify(wanted)}`);
}
if (!WebAssembly.validate(bytes)) seen.push("not valid");
if (WebAssembly.Module.exports(module)[0].name !== "a") seen.push("exports");
check("catch", [1, 110, 25, 7, "RuntimeError"]);
check("some", [1, 10, "other", "other", "RuntimeError"]);
check("branch", [1042, 52, 1008, 1008, "RuntimeError"]);
check("again", [1, 210, 20, "other", "RuntimeError"]);
check("delegate", [1, 310, 301, 301, "RuntimeError"]);
check("leave", [1, 410, "other", "other", "RuntimeError"]);
check("handler", [1, 510, "other", "other", "RuntimeError"]);
if (run("chain", 3) !== 12) seen.push("chain: " + run("chain", 3));
check("bare", [6, "a10", "other", "other", "RuntimeError"]);
check("of script", [1, 2]);
throws = new WebAssembly.Exception(exports.a, [5]);
check("of script", [605]);
throws = new RangeError("no");
check("of script", ["RangeError"]);
seen.join("\n");
"#;

#[test]
fn first_form_of_exceptions() {
    let work = || {
        let bytes = wat::parse_str(MODULE).expect("a module");
        let mut engine = Engine::new();
        lumen_wasm::install(engine.ctx(), Rc::new(NoHost));
        let source = format!("const bytes = Uint8Array.of({});{CHECKS}", bytes.iter().map(|byte| format!("{byte},")).collect::<String>());
        match engine.eval(&source, false) {
            Ok(Completion::Value(seen)) => assert_eq!(seen, ""),
            Ok(Completion::Throw { name, message }) => panic!("{name}: {message}"),
            Err(error) => panic!("{}", error.message),
        }
    };
    std::thread::Builder::new().stack_size(lumen_common::stack::MAIN_THREAD_STACK_SIZE).spawn(work).unwrap().join().unwrap();
}
