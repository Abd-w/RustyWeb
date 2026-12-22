use super::{compile_jit, compile_module, Config};
use crate::{verify, BinaryOp, Function, FunctionBuilder, IntCC, Signature, Type};

fn node(script: &str) {
    let path = std::env::var("LUMEN_TEST_NODE").unwrap_or_else(|_| "node".into());
    let result = std::process::Command::new(path)
        .arg("-e")
        .arg(script)
        .output();
    let Ok(result) = result else {
        eprintln!("Node unavailable, skipping wasm execution");
        return;
    };
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}

#[test]
fn linked_helpers_are_bound_once_and_dynamic_calls_still_read_the_table() {
    let mut f = Function::new(
        "caller",
        Signature::new(vec![Type::I32; 2], vec![Type::I32]),
    );
    let sig = Signature::new(vec![Type::I32], vec![Type::I32]);
    let helper = f.import_function(sig.clone(), 42);
    let dynamic = f.import_signature(sig.clone());
    let mut b = FunctionBuilder::new(&mut f);
    let entry = b.create_entry_block();
    let args = b.block_params(entry).to_vec();
    let a = b.call_fn(helper, &args[..1])[0];
    let b2 = b.call_fn(helper, &[a])[0];
    let result = b.call_indirect(dynamic, args[1], &[b2])[0];
    b.ret(&[result]);
    b.finish();
    verify::verify(&f).unwrap();
    let cfg = Config { ptr32: true };
    let resolve = |id| (id == 42).then_some(3);
    let old = compile_module(std::slice::from_ref(&f), &cfg, resolve).unwrap();
    let (unlinked, slots) = compile_jit(f.clone(), &cfg, resolve, false).unwrap();
    assert!(slots.is_empty());
    assert_eq!(unlinked, old);
    let (linked, slots) = compile_jit(f, &cfg, resolve, true).unwrap();
    assert_eq!(slots, [3]);
    let wat = wasmprinter::print_bytes(&linked).unwrap();
    assert_eq!(wat.matches("call_indirect").count(), 1);
    assert_eq!(wat.matches("call 0").count(), 2);

    let helpers = [1, 10].map(|step| {
        let mut f = Function::new("increment", sig.clone());
        let mut b = FunctionBuilder::new(&mut f);
        let entry = b.create_entry_block();
        let x = b.block_params(entry)[0];
        let k = b.iconst(Type::I32, step);
        let y = b.binary(BinaryOp::Iadd, x, k);
        b.ret(&[y]);
        b.finish();
        f
    });
    let exports = compile_module(&helpers, &cfg, |_| None).unwrap();
    node(&format!(
        r#"
const env = {{ memory: new WebAssembly.Memory({{ initial: 1 }}),
               table: new WebAssembly.Table({{ initial: 4, element: 'anyfunc' }}) }};
const load = bytes => new WebAssembly.Instance(new WebAssembly.Module(new Uint8Array(bytes)), {{ env }}).exports;
const helpers = load({exports:?});
env.table.set(3, helpers.f0);
env[3] = env.table.get(3);
const bound = load({linked:?}).f0, regular = load({old:?}).f0;
if (bound(7, 3) !== 10 || regular(7, 3) !== 10) throw Error('initial call');
env.table.set(3, helpers.f1);
if (bound(7, 3) !== 19 || regular(7, 3) !== 37) throw Error('replaced slot');
"#
    ));
}

#[test]
fn block_parameters_share_locals_without_clobbering_loop_invariants() {
    let mut f = Function::new("loop", Signature::new(vec![Type::I32], vec![Type::I32]));
    let mut b = FunctionBuilder::new(&mut f);
    let entry = b.create_entry_block();
    let n = b.block_params(entry)[0];
    let zero = b.iconst(Type::I32, 0);
    let one = b.iconst(Type::I32, 1);
    // The limit's last textual use is in the header, but every backedge
    // needs it. The body deliberately puts pressure on the local pool.
    let limit = b.binary(BinaryOp::Iadd, n, one);
    let header = b.create_block();
    let body = b.create_block();
    let exit = b.create_block();
    let i = b.append_block_param(header, Type::I32);
    let sum = b.append_block_param(header, Type::I32);
    b.jump(header, &[zero, zero]);
    b.switch_to_block(header);
    let cond = b.icmp(IntCC::Slt, i, limit);
    b.brif(cond, body, &[], exit, &[]);
    b.switch_to_block(body);
    let mut acc = sum;
    for _ in 0..48 {
        let next = b.create_block();
        let param = b.append_block_param(next, Type::I32);
        let val = b.binary(BinaryOp::Iadd, acc, one);
        b.jump(next, &[val]);
        b.switch_to_block(next);
        acc = param;
    }
    let next_i = b.binary(BinaryOp::Iadd, i, one);
    b.jump(header, &[next_i, acc]);
    b.switch_to_block(exit);
    b.ret(&[sum]);
    b.finish();
    verify::verify(&f).unwrap();
    let wasm = compile_module(&[f], &Config::default(), |_| None).unwrap();
    let wat = wasmprinter::print_bytes(&wasm).unwrap();
    let locals = wat.lines().find(|line| line.contains("(local ")).unwrap();
    assert!(locals.matches("i32").count() < 10, "{locals}");
    node(&format!(
        r#"
const env = {{ memory: new WebAssembly.Memory({{ initial: 1 }}),
               table: new WebAssembly.Table({{ initial: 0, element: 'anyfunc' }}) }};
const m = new WebAssembly.Module(new Uint8Array({wasm:?}));
const run = new WebAssembly.Instance(m, {{env}}).exports.f0;
for (const n of [-1, 0, 3, 10]) if (run(n) !== (n + 1) * 48) throw Error('live range');
"#
    ));
}

#[test]
fn guards_preserve_nan_and_canonical_boolean_results() {
    use crate::FloatCC;
    let mut f = Function::new(
        "guards",
        Signature::new(vec![Type::I32, Type::F32, Type::F32], vec![Type::I32]),
    );
    let mut b = FunctionBuilder::new(&mut f);
    let entry = b.create_entry_block();
    let args = b.block_params(entry).to_vec();
    let zero = b.iconst(Type::I32, 0);
    let skip = b.create_block();
    let compare = b.create_block();
    let yes = b.create_block();
    let pass = b.icmp(IntCC::Ne, args[0], zero);
    b.brif(pass, compare, &[], skip, &[]);
    b.switch_to_block(compare);
    let lt = b.fcmp(FloatCC::Lt, args[1], args[2]);
    b.brif(lt, yes, &[], skip, &[]);
    b.switch_to_block(yes);
    let canonical = b.icmp(IntCC::Ne, args[0], zero);
    b.ret(&[canonical]);
    b.switch_to_block(skip);
    b.ret(&[zero]);
    b.finish();
    verify::verify(&f).unwrap();
    let wasm = compile_module(&[f], &Config::default(), |_| None).unwrap();
    let wat = wasmprinter::print_bytes(&wasm).unwrap();
    assert_eq!(wat.matches("i32.ne").count(), 1, "{wat}");
    node(&format!(
        r#"
const env = {{ memory: new WebAssembly.Memory({{ initial: 1 }}),
               table: new WebAssembly.Table({{ initial: 0, element: 'anyfunc' }}) }};
const run = new WebAssembly.Instance(new WebAssembly.Module(new Uint8Array({wasm:?})), {{env}}).exports.f0;
for (const n of [0, -1, 100]) for (const x of [NaN, -1, 2])
  if (run(n, x, 1) !== Number(n !== 0 && x < 1)) throw Error('guard');
"#
    ));
}

#[test]
fn stackified_loads_observe_old_values_and_conditional_edges_still_trap() {
    use crate::MemKind;
    let sig = Signature::new(vec![Type::I32, Type::I32], vec![Type::I32]);
    let mut sum = Function::new("sum", sig.clone());
    let mut b = FunctionBuilder::new(&mut sum);
    let entry = b.create_entry_block();
    let args = b.block_params(entry).to_vec();
    let x = b.load(MemKind::I32, args[0], 0);
    let y = b.load(MemKind::I32, args[0], 4);
    let diff = b.binary(BinaryOp::Isub, x, y);
    b.store(MemKind::I32, args[1], diff, 0);
    let old = b.load(MemKind::I32, args[1], 0);
    let zero = b.iconst(Type::I32, 0);
    b.store(MemKind::I32, args[1], zero, 0);
    b.ret(&[old]);
    b.finish();
    let mut check = Function::new("check", sig);
    let mut b = FunctionBuilder::new(&mut check);
    let entry = b.create_entry_block();
    let args = b.block_params(entry).to_vec();
    let exit = b.create_block();
    let result = b.append_block_param(exit, Type::I32);
    let value = b.load(MemKind::I32, args[0], 0);
    b.brif(args[1], exit, &[value], exit, &[args[1]]);
    b.switch_to_block(exit);
    b.ret(&[result]);
    b.finish();
    verify::verify(&sum).unwrap();
    verify::verify(&check).unwrap();
    let wasm = compile_module(&[sum, check], &Config { ptr32: true }, |_| None).unwrap();
    let wat = wasmprinter::print_bytes(&wasm).unwrap();
    assert_eq!(wat.matches("local.set").count(), 2, "{wat}");
    node(&format!(
        r#"
const env = {{ memory: new WebAssembly.Memory({{ initial: 1 }}),
               table: new WebAssembly.Table({{ initial: 0, element: 'anyfunc' }}) }};
const e = new WebAssembly.Instance(new WebAssembly.Module(new Uint8Array({wasm:?})), {{env}}).exports;
const mem = new Int32Array(env.memory.buffer);
mem[0] = 15; mem[1] = 7;
if (e.f0(0, 0) !== 8 || mem[0] !== 0) throw Error('aliasing store');
if (e.f1(4, 1) !== 7 || e.f1(4, 0) !== 0) throw Error('exit');
let trapped = false;
try {{ e.f1(65536, 0); }} catch (err) {{ trapped = err instanceof WebAssembly.RuntimeError; }}
if (!trapped) throw Error('conditional load unexpectedly skipped');
"#
    ));
}
