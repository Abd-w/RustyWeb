//! Differential-probe regressions: each case agrees with V8/spec output on every tier.
use lumen_js::{bytecode::Tier, Completion, Engine, JitMode};

fn run(engine: &mut Engine, source: &str) -> String {
    match engine.eval(source, false).expect("evaluate") {
        Completion::Value(value) => value,
        Completion::Throw { name, message } => panic!("{name}: {message}"),
    }
}

fn check(source: &str, expected: &str) {
    let configs = [
        (Tier::Interp, 0, JitMode::Disabled),
        (Tier::Bytecode, 0, JitMode::Disabled),
        (Tier::Bytecode, 3, JitMode::Disabled),
        (Tier::Bytecode, 0, JitMode::Eager),
    ];
    for (tier, threshold, jit) in configs {
        let mut engine = Engine::new();
        engine.set_tier(tier);
        engine.set_tier_threshold(threshold);
        engine.set_jit_mode(jit);
        let got = run(&mut engine, source);
        assert_eq!(got, expected, "{tier:?} threshold {threshold} {jit:?}");
    }
}

#[test]
fn js_whitespace_excludes_next_line() {
    check(
        r#"[
            '\u0085a'.trim().length, 'a\u0085'.trimEnd().length, '\u0085a'.trimStart().length,
            Number("\u0085"), Number("\u0085 1"), Number("\ufeff 1 \u2003"),
            parseInt('\u008512'), parseFloat('\u00851.5')
        ].join()"#,
        "2,2,2,NaN,NaN,1,NaN,NaN",
    );
}

#[test]
fn string_raw_accepts_string_raw_property() {
    check(
        "String.raw({raw:'abc'},1,2) + '|' + String.raw({raw:{length:2,0:'x',1:'y'}},'S')",
        "a1b2c|xSy",
    );
}

#[test]
fn date_iso_fields_out_of_range_are_nan() {
    check(
        r#"['2020-13-01','2020-01-32','2020-00-10','2020-01-00','2020-01-01T24:00:01Z',
            '2020-01-01T25:00:00Z','2020-01-01T10:60:00Z','2020-01-01T10:00:60Z']
            .map(s => Date.parse(s)).join() + '|' + Date.parse('2020-01-01T24:00:00Z')"#,
        "NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN|1577923200000",
    );
}

#[test]
fn huge_radix_literals_round_to_nearest() {
    check(
        "[0xFFFFFFFFFFFFFFFFF, 0b1111111111111111111111111111111111111111111111111111111111111111111, 0o7777777777777777777777777].join()",
        "295147905179352830000,147573952589676410000,3.777893186295716e+22",
    );
}

#[test]
fn radix_to_string_uses_shortest_digits() {
    check(
        "[(0.1).toString(3), (1/3).toString(5), (123.456).toString(36), (-255).toString(2), (0.5).toString(2), (2**53).toString(2).length].join()",
        "0.0022002200220022002200220022002201,0.13131313131313131313131,3f.gez4w97ry,-11111111,0.1,54",
    );
}

#[test]
fn cyclic_array_join_yields_empty_string() {
    check(
        r#"var a = [1]; a.push(a); var b = [a, 2];
        [a.join(), String(a), b.join(), a.toLocaleString(), [[],[[]]].join()].join('|')"#,
        "1,|1,|1,,2|1,|,",
    );
}

#[test]
fn for_await_sync_iterator_close_takes_spec_ticks() {
    for tier in [Tier::Interp, Tier::Bytecode] {
        let mut engine = Engine::new();
        engine.set_tier(tier);
        engine.set_tier_threshold(0);
        run(
            &mut engine,
            r#"
            var log = [];
            var it = { [Symbol.iterator]() { return {
                next() { return { value: Promise.resolve(1), done: false }; },
                return() { log.push('ret'); return {}; } }; } };
            (async () => { for await (var v of it) { log.push('body'); break; } log.push('done'); })();
            var n = 0;
            (function f() { log.push('t' + n); if (++n < 8) Promise.resolve().then(f); })();
            "#,
        );
        assert_eq!(
            run(&mut engine, "log.join(' ')"),
            "t0 t1 body ret t2 t3 done t4 t5 t6 t7",
            "{tier:?}"
        );
    }
}

#[test]
fn parenthesized_optional_chain_callee_keeps_receiver() {
    check(
        r#"
        var o = { f() { return this === o; }, g: { h() { return this === o.g; } } };
        function t() {
            return [(o?.f)(), (o.g?.h)(), (o?.g.h)(), (o?.["f"])(), (o?.f)?.(), ((o?.f))(),
                    (o?.g?.h)()].join();
        }
        t() + '|' + t()
        "#,
        "true,true,true,true,true,true,true|true,true,true,true,true,true,true",
    );
}
