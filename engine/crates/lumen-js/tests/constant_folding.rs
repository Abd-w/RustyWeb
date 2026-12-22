//! Constant expressions and conditions, and the `Math` functions called in place, on every tier:
//! exact results, ordinary coercions, and scripts that replace what they call.

use lumen_js::{bytecode::Tier, Completion, Engine, JitMode};

fn check(source: &str, expected: &str) {
    let configs = [
        (Tier::Interp, 0, JitMode::Disabled),
        (Tier::Bytecode, 0, JitMode::Disabled),
        (Tier::Bytecode, 3, JitMode::Disabled),
        (Tier::Bytecode, 0, JitMode::Hot),
        (Tier::Bytecode, 0, JitMode::Eager),
    ];
    for (tier, threshold, jit) in configs {
        let mut engine = Engine::new();
        engine.set_tier(tier);
        engine.set_tier_threshold(threshold);
        engine.set_jit_mode(jit);
        let got = match engine.eval(source, false).expect("evaluate") {
            Completion::Value(value) => value,
            Completion::Throw { name, message } => panic!("{name}: {message}"),
        };
        assert_eq!(got, expected, "{tier:?} threshold {threshold} {jit:?}");
    }
}

/// `show` tells -0 from 0; `warm(f, ...args)` calls `f` often enough to compile it.
const PRELUDE: &str = "
    const show = x => Object.is(x, -0) ? '-0' : String(x);
    const warm = (f, ...args) => { let r; for (let i = 0; i < 20000; i++) r = f(...args); return r; };
";

fn check_with(source: &str, expected: &str) {
    check(&format!("(() => {{ {PRELUDE} {source} }})()"), expected);
}

#[test]
fn constant_expressions() {
    check_with(
        "const f = i => [i * (2 / 4), 0 * -1, 1 / 0, 0 / 0, 2 ** 0.5, 7 % -2, -7 % 7, 1 << 33, -1 >>> 0, 5 & 3 | 8, ~5, 1.9 | 0,
            1 < 2, NaN != NaN, 1 == 1, '1' == 1, null == undefined, null == 0, !0, -(0), typeof (1 + 1), 'a' + 1, 1 + 'a'].map(show).join();
         return f(3) + '|' + (warm(f, 3) === f(3));",
        "1.5,-0,Infinity,NaN,1.4142135623730951,1,-0,2,4294967295,9,-6,1,true,true,true,true,true,false,true,-0,number,a1,1a|true",
    );
}

#[test]
fn constant_conditions_keep_hoisting() {
    check_with(
        "const f = () => {
            const out = [typeof later, hoisted];
            if (false) { var hoisted = 1; out.push('dead'); } else out.push('else');
            if (true) out.push('then'); else { out.push('dead'); }
            while (false) out.push('dead');
            do { out.push('once'); } while (false);
            for (; true;) { out.push('loop'); break; }
            out.push(true ? 'a' : 'b', false && out.push('dead'), 0 || 'or', null ?? 'nullish');
            switch (1) { case 2: out.push('dead'); case 1: out.push('one'); case 3: out.push('three'); }
            return out.join();
            function later() {}
            out.push('unreachable');
         };
         const r = f();
         return r + '|' + (warm(f) === r);",
        "function,,else,then,once,loop,a,false,or,nullish,one,three|true",
    );
}

#[test]
fn completion_values_of_constant_conditions() {
    check("if (false) 1; else 2", "2");
    check("3; if (false) 1;", "undefined");
    check("1; do { 2; } while (false)", "2");
    check("1; while (false) 2;", "undefined");
}

#[test]
fn errors_in_constant_code_are_raised_when_it_runs() {
    check_with(
        "const raised = f => { try { return f(); } catch (e) { return e.name; } };
         return [raised(() => 1n + 1), raised(() => 1n / 0n), raised(() => null.x), raised(() => { if (false) null.x; return 'ok'; }),
            raised(() => { if (true) { x; } let x = 1; })].join();",
        "TypeError,RangeError,TypeError,ok,ReferenceError",
    );
}

#[test]
fn math_results_are_exact() {
    check_with(
        "const fs = [x => Math.floor(x), x => Math.ceil(x), x => Math.round(x), x => Math.trunc(x), x => Math.sign(x), x => Math.abs(x), x => Math.sqrt(x),
            x => Math.max(x, 0), x => Math.min(x, 0), x => Math.max(0, x), x => Math.min(0, x), x => Math.clz32(x), x => Math.imul(x, 3)];
         const xs = [-0, 0, 0.5, -0.5, 2.5, -2.5, 0.49999999999999994, NaN, Infinity, -Infinity, 4294967295];
         return fs.map(f => { warm(f, 1.5); return xs.map(x => show(f(x))).join(); }).join(';');",
        "-0,0,0,-1,2,-3,0,NaN,Infinity,-Infinity,4294967295;\
         -0,0,1,-0,3,-2,1,NaN,Infinity,-Infinity,4294967295;\
         -0,0,1,-0,3,-2,0,NaN,Infinity,-Infinity,4294967295;\
         -0,0,0,-0,2,-2,0,NaN,Infinity,-Infinity,4294967295;\
         -0,0,1,-1,1,-1,1,NaN,1,-1,1;\
         0,0,0.5,0.5,2.5,2.5,0.49999999999999994,NaN,Infinity,Infinity,4294967295;\
         -0,0,0.7071067811865476,NaN,1.5811388300841898,NaN,0.7071067811865475,NaN,Infinity,NaN,65535.999992370605;\
         0,0,0.5,0,2.5,0,0.49999999999999994,NaN,Infinity,0,4294967295;\
         -0,0,0,-0.5,0,-2.5,0,NaN,0,-Infinity,0;\
         0,0,0.5,0,2.5,0,0.49999999999999994,NaN,Infinity,0,4294967295;\
         -0,0,0,-0.5,0,-2.5,0,NaN,0,-Infinity,0;\
         32,32,32,32,30,0,32,32,32,32,0;\
         0,0,0,0,6,-6,0,0,0,0,-3",
    );
}

#[test]
fn math_coerces_and_counts_arguments_as_ever() {
    check_with(
        "const log = [];
         const obj = n => ({ valueOf() { log.push(n); return n; } });
         const floor = x => Math.floor(x), max = (a, b) => Math.max(a, b);
         warm(floor, 1.5); warm(max, 1, 2);
         const out = [floor('2.7'), floor(obj(3.5)), floor(null), floor(undefined), floor(true), floor([4.5]), max(obj(1), obj(2)), max('3', 2),
            Math.max(), Math.min(), Math.max(1, 2, 3), Math.max(7), Math.floor(), Math.floor(1.5, obj(9)), Math.pow(2), Math.pow(1, NaN), Math.pow(-1, Infinity)];
         try { floor(1n); } catch (e) { out.push(e.name); }
         try { floor(Symbol()); } catch (e) { out.push(e.name); }
         return out.map(show).join() + '|' + log.join();",
        "2,3,0,NaN,1,4,2,3,-Infinity,Infinity,3,7,NaN,1,NaN,NaN,NaN,TypeError,TypeError|3.5,1,2",
    );
}

#[test]
fn replaced_math_functions_are_called() {
    check_with(
        "const f = x => Math.floor(x), out = [warm(f, 2.5)];
         const floor = Math.floor;
         Math.floor = x => 'mine ' + x;
         out.push(f(2.5), warm(f, 2.5));
         Math.floor = Math.ceil;
         out.push(f(2.5), warm(f, 2.5));
         Math.floor = floor;
         out.push(f(2.5));
         const real = globalThis.Math;
         globalThis.Math = { floor: () => 'other', PI: 3 };
         out.push(f(2.5), Math.PI);
         globalThis.Math = real;
         out.push(f(2.5));
         const local = (Math => x => Math.floor(x))({ floor: () => 'local' });
         out.push(warm(local, 2.5));
         return out.join();",
        "2,mine 2.5,mine 2.5,3,3,2,other,3,2,local",
    );
}
