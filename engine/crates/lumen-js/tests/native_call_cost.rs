//! Native call cost: heap allocations per call from bytecode into built-ins and `lumen_bind`
//! natives must be zero, and the timings are printed for profiling (`--nocapture`, `--profile
//! fast`). `LUMEN_CALL_BENCH_N` sets the loop count; `LUMEN_CALL_TRACE=1` prints the backtrace of
//! the first allocation inside each measured loop.
#![cfg(feature = "embed")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use lumen_js::Engine;
use lumen_bind::{Field, FromArg, IntoRet, Kind, RecordHost, Slot};

struct Counting;

static ALLOCS: AtomicU64 = AtomicU64::new(0);
static TRACE_AT: AtomicU64 = AtomicU64::new(u64::MAX);

thread_local! {
    static IN_TRACE: Cell<bool> = const { Cell::new(false) };
}

fn note_alloc() {
    let k = ALLOCS.fetch_add(1, Ordering::Relaxed);
    if k == TRACE_AT.load(Ordering::Relaxed) && !IN_TRACE.with(|t| t.replace(true)) {
        eprintln!("{}", std::backtrace::Backtrace::force_capture());
        IN_TRACE.with(|t| t.set(false));
    }
}

// SAFETY: forwards to the system allocator, counting on the way.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note_alloc();
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note_alloc();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// A record type: `{x, y, z}` in JS.
#[derive(Default, Clone, Copy)]
pub struct Vec3 {
    x: f64,
    y: f64,
    z: f64,
}

const VEC3_FIELDS: &[Field] = &[Field::new("x", "x"), Field::new("y", "y"), Field::new("z", "z")];

impl<'a, H: RecordHost> FromArg<'a, H> for Vec3 {
    fn from_arg(cx: &'a H::Cx<'_>, v: &'a H::Value, at: Slot) -> Result<Vec3, H::Error> {
        if H::kind(cx, v) != Kind::Record {
            return Err(H::arg_error(cx, at, "must be a record"));
        }
        let mut out = [0.0; 3];
        for (k, f) in VEC3_FIELDS.iter().enumerate() {
            if let Some(x) = H::field(cx, v, *f, at)? {
                out[k] = H::to_f64(cx, &x, at)?;
            }
        }
        Ok(Vec3 { x: out[0], y: out[1], z: out[2] })
    }
}

impl<H: RecordHost> IntoRet<H> for Vec3 {
    fn into_ret(self, ctx: &mut H::Ctx) -> Result<H::Value, H::Error> {
        let values = [H::from_f64(ctx, self.x), H::from_f64(ctx, self.y), H::from_f64(ctx, self.z)];
        H::record(ctx, VEC3_FIELDS, &values)
    }
}

/// An array argument read element by element (`H::to_seq`) without building a vector.
pub struct SeqSum(f64);

impl<'a, H: lumen_bind::Host> FromArg<'a, H> for SeqSum {
    fn from_arg(cx: &'a H::Cx<'_>, v: &'a H::Value, at: Slot) -> Result<SeqSum, H::Error> {
        let mut sum = 0.0;
        for (k, x) in H::to_seq(cx, v, at)?.iter().enumerate() {
            sum += H::to_f64(cx, x, at.elem(k as u32))?;
        }
        Ok(SeqSum(sum))
    }
}

#[lumen_bind::module(name = "host")]
pub mod host {
    use super::{SeqSum, Vec3};
    #[op]
    pub fn vsum(v: Vec3) -> f64 {
        v.x + v.y + v.z
    }
    #[op]
    pub fn vmake(x: f64) -> Vec3 {
        Vec3 { x, y: x + 1.0, z: x + 2.0 }
    }
    #[op]
    pub fn count() -> u32 {
        7
    }
    #[op]
    pub fn alive(id: u64) -> bool {
        id != 0
    }
    #[op]
    pub fn add4(a: f64, b: f64, c: f64, d: f64) -> f64 {
        a + b + c + d
    }
    #[op]
    pub fn asum(v: SeqSum) -> f64 {
        v.0
    }
    #[op]
    pub fn sum3(v: &[u8]) -> f64 {
        v.len() as f64
    }
}

fn eval(e: &mut Engine, code: &str) {
    match e.eval_value(code) {
        Ok(Ok(_)) => {}
        Ok(Err(_)) => panic!("{code}: threw"),
        Err(err) => panic!("{code}: {}", err.message),
    }
}

struct Sample {
    ns: f64,
    allocs: u64,
}

fn run(e: &mut Engine, code: &str, trace: bool) -> Sample {
    let a0 = ALLOCS.load(Ordering::Relaxed);
    // The parse allocates first; the 10000th allocation is inside the loop.
    TRACE_AT.store(if trace { a0 + 10_001 } else { u64::MAX }, Ordering::Relaxed);
    let t = Instant::now();
    eval(e, code);
    let ns = t.elapsed().as_secs_f64() * 1e9;
    TRACE_AT.store(u64::MAX, Ordering::Relaxed);
    Sample { ns, allocs: ALLOCS.load(Ordering::Relaxed) - a0 }
}

#[test]
fn native_calls_do_not_allocate() {
    let n: u64 = std::env::var("LUMEN_CALL_BENCH_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(if cfg!(debug_assertions) { 20_000 } else { 1_000_000 });
    let trace = std::env::var_os("LUMEN_CALL_TRACE").is_some();
    let mut e = Engine::new();
    e.define_module::<host::Module>().ok().unwrap();
    eval(
        &mut e,
        "globalThis.v = new Float32Array([1, 2, 3]); globalThis.f = function (x) { return x; };
         globalThis.p = { x: 1, y: 2, z: 3 }; globalThis.a = [1, 2, 3, 4, 5, 6, 7, 8];",
    );
    let cases = [
        ("load Math (no call)", "Math;"),
        ("load Math.abs (no call)", "Math.abs;"),
        ("load host.count (no call)", "host.count;"),
        ("load p.x (no call)", "p.x;"),
        ("Math.abs(i)", "Math.abs(i);"),
        ("plain JS f(i)", "f(i);"),
        ("host.count()", "host.count();"),
        ("host.alive(i)", "host.alive(i);"),
        ("host.add4(i, 1, 2, 3)", "host.add4(i, 1, 2, 3);"),
        ("host.sum3(v)", "host.sum3(v);"),
        ("host.asum([8 numbers])", "host.asum(a);"),
        ("host.vsum({x, y, z})", "host.vsum(p);"),
        ("host.vmake(i) -> {x, y, z}", "host.vmake(i);"),
    ];
    // Each loop is defined once (`globalThis.bench`) and then run several times, so parsing and
    // compiling stay out of the measured runs; the fastest run counts (the first one after a build
    // is often slow) and the allocations are the fewest seen.
    let wrap = std::env::var_os("LUMEN_CALL_TOPLEVEL").is_none();
    let measure = |e: &mut Engine, body: &str, trace: bool| {
        let l = format!("for (let i = 0; i < {n}; i++) {{ {body} }}");
        let call = if wrap {
            eval(e, &format!("globalThis.bench = function () {{ {l} }};"));
            run(e, "bench();", false);
            "bench();".to_string()
        } else {
            l
        };
        let mut s = run(e, &call, trace);
        for _ in 0..4 {
            let t = run(e, &call, false);
            s.ns = s.ns.min(t.ns);
            s.allocs = s.allocs.min(t.allocs);
        }
        s
    };
    let base = measure(&mut e, "", false);
    eprintln!("{n} calls, loop {:.1} ns/iteration", base.ns / n as f64);
    let mut worst = 0.0f64;
    let only = std::env::var("LUMEN_CALL_ONLY").unwrap_or_default();
    for (name, body) in cases {
        if !name.contains(only.as_str()) {
            continue;
        }
        let s = measure(&mut e, body, trace);
        let ns = (s.ns - base.ns).max(0.0) / n as f64;
        let allocs = s.allocs.saturating_sub(base.allocs) as f64 / n as f64;
        eprintln!("{name:<28} {ns:>8.1} ns {allocs:>8.3} allocs");
        if name != "plain JS f(i)" && !name.contains("->") && wrap {
            worst = worst.max(allocs);
        }
    }
    assert!(worst < 0.01, "a native call allocates ({worst:.3} per call)");
}

#[test]
fn records_round_trip() {
    let mut e = Engine::new();
    e.define_module::<host::Module>().ok().unwrap();
    for (src, want) in [
        ("host.vsum({ x: 1, y: 2, z: 3 })", "6"),
        ("host.vsum({ z: 5 })", "5"),
        ("JSON.stringify(host.vmake(1))", r#"{"x":1,"y":2,"z":3}"#),
        ("Object.keys(host.vmake(0)).join()", "x,y,z"),
        // Records built from the shared shape stay independent objects.
        ("let a = host.vmake(1), b = host.vmake(1); a.x = 9; delete a.y; a.w = 1; [b.x, b.y, 'y' in a, a.w].join()", "1,2,false,1"),
        ("Object.getPrototypeOf(host.vmake(1)) === Object.prototype", "true"),
        ("host.vsum(host.vmake(10))", "33"),
    ] {
        match e.eval(src, false).unwrap() {
            lumen_js::Completion::Value(v) => assert_eq!(v, want, "{src}"),
            lumen_js::Completion::Throw { name, message } => panic!("{src}: {name}: {message}"),
        }
    }
}
