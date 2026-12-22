//! Math functions (`Lang::math_call`): called without the native call protocol by the
//! interpreter, and in place by native code, with the results of the ordinary call.

mod support;

use std::rc::Rc;

use lumen_vm::bytecode::jit::JitMode;
use lumen_vm::bytecode::*;

/// The same checks on the language with floats only and the one with integers of its own.
macro_rules! suite {
    ($toy:ident, $($case:ident)*) => {
        mod $toy {
            use super::support::$toy::*;
            use super::*;

            fn toy(mode: JitMode) -> Toy {
                Toy {
                    jit: ToyJit(mode),
                    ..Toy::default()
                }
            }

            /// `f(g, n, x, y)`: call `g` with the first `argc` of `x` and `y`, `n` times; the last result.
            fn repeat(argc: u8) -> Value {
                let mut b = Builder::<Toy>::new("repeat", 4, false);
                b.abc(Op::LoadNil, 4, 0, 0);
                b.abc(Op::Move, 5, 1, 0);
                b.load_int(6, 1).unwrap();
                b.load_int(7, 1).unwrap();
                let exit = b.jump(Op::ForNPrep, 5);
                let body = b.pc();
                b.abc(Op::Move, 8, 0, 0);
                b.abc(Op::Move, 9, 2, 0);
                b.abc(Op::Move, 10, 3, 0);
                b.abc(Op::Call, 8, argc + 1, 2);
                b.abc(Op::Move, 4, 8, 0);
                b.jump_to(Op::ForNLoop, 5, None, body).unwrap();
                b.here(exit).unwrap();
                b.abc(Op::Return, 4, 2, 0);
                func(build(b))
            }

            fn proto_of(f: &Value) -> Rc<Proto<Toy>> {
                match f {
                    Value::Func(c) => c.proto.clone(),
                    _ => panic!("not a function"),
                }
            }

            /// Warm a call site up on `g(warm)`, then check `cases` (a function, its arguments and
            /// the result as text), interpreted, interpreted then compiled, and compiled at once.
            fn check(g: NativeFn, warm: &[Value], cases: &[(NativeFn, &[Value], &str)]) {
                let args = |g: NativeFn, n: i64, xs: &[Value]| {
                    let mut out = vec![Value::Native(g), Toy::from_int(n)];
                    out.extend_from_slice(xs);
                    out.resize(4, Value::Nil);
                    out
                };
                for mode in [JitMode::Off, JitMode::On, JitMode::Eager] {
                    let f = repeat(warm.len() as u8);
                    let mut vm = toy(mode);
                    run_fn(&mut vm, f.clone(), &args(g, 100_000, warm)).unwrap();
                    assert_eq!(vm.math_calls, 0, "{mode:?}");
                    if mode == JitMode::On {
                        assert!(proto_of(&f).jit.has_code());
                    }
                    for &(g, xs, want) in cases {
                        let got = match run_fn(&mut vm, f.clone(), &args(g, 3, xs)) {
                            Ok(v) => format!("{:?}", v[0]),
                            Err(e) => format!("error {e:?}"),
                        };
                        assert_eq!(got, want, "{xs:?} {mode:?}");
                    }
                }
            }

            $($case!();)*
        }
    };
}

macro_rules! floats {
    () => {
        #[test]
        fn one_argument() {
            check(n_floor, &[num(2.5)], &[
                (n_floor, &[num(-2.5)], "-3"),
                (n_floor, &[num(-0.0)], "-0"),
                (n_floor, &[num(f64::NAN)], "NaN"),
                (n_floor, &[num(1e300)], &format!("{}", 1e300)),
                (n_floor, &[Value::Nil], "error \"floor of Some(nil)\""),
            ]);
        }

        #[test]
        fn another_function_at_the_site() {
            check(n_floor, &[num(2.5)], &[(n_sqrt, &[num(6.25)], "2.5"), (n_count, &[num(6.25)], "1"), (n_floor, &[num(6.25)], "6")]);
        }

        #[test]
        fn results_that_are_not_finite() {
            check(n_sqrt, &[num(6.25)], &[
                (n_sqrt, &[num(-1.0)], "error \"domain\""),
                (n_sqrt, &[num(f64::INFINITY)], "inf"),
                (n_sqrt, &[num(f64::NAN)], "NaN"),
                (n_sqrt, &[num(0.0)], "0"),
            ]);
        }

        #[test]
        fn two_arguments() {
            check(n_min, &[num(2.5), num(1.5)], &[
                (n_min, &[num(0.0), num(-0.0)], "0"),
                (n_min, &[num(-0.0), num(0.0)], "-0"),
                (n_min, &[num(f64::NAN), num(1.0)], "NaN"),
                (n_min, &[num(1.0), num(f64::NAN)], "1"),
                (n_min, &[Value::str("x"), num(1.0)], "error \"not a number\""),
            ]);
        }

        /// A function the site does not expect with that many arguments.
        #[test]
        fn argument_counts() {
            check(n_min, &[num(2.5), num(1.5)], &[(n_floor, &[num(2.5), num(1.5)], "2")]);
        }
    };
}

macro_rules! integers {
    () => {
        #[test]
        fn integers_stay_integers() {
            let i = Value::Int;
            check(n_floor, &[i(7)], &[(n_floor, &[i(i64::MIN)], "-9223372036854775808i"), (n_floor, &[num(7.5)], "7")]);
            check(n_min, &[i(7), i(3)], &[
                (n_min, &[i(-1), i(i64::MAX)], "-1i"),
                (n_min, &[i(2), num(1.5)], "1.5"),
                (n_min, &[num(2.5), i(2)], "2i"),
            ]);
            check(n_sqrt, &[i(9)], &[(n_sqrt, &[i(16)], "4"), (n_sqrt, &[num(6.25)], "2.5"), (n_sqrt, &[i(-1)], "error \"domain\"")]);
        }
    };
}

suite!(toy, floats);
suite!(itoy, floats integers);
