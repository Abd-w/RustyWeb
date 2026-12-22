use super::*;
use crate::tests::{
    lane_ops_expected, lane_ops_function, lane_ops_inputs, same_lanes, vector_op_function,
    vector_pairs, VECTOR_OPS,
};
use crate::{BinaryOp, CheckedOp, ConvOp, FunctionBuilder, IntCC, MemKind};

unsafe fn invoke(code: *const u8, abi: Abi, args: [u64; 3]) -> u64 {
    if abi.win64 {
        let f: unsafe extern "win64" fn(u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(code) };
        unsafe { f(args[0], args[1], args[2]) }
    } else {
        let f: unsafe extern "sysv64" fn(u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(code) };
        unsafe { f(args[0], args[1], args[2]) }
    }
}

#[test]
fn vectors_match_ir_on_both_abis_with_baseline_and_host_features() {
    let mut pairs = vector_pairs();
    pairs.push((
        (f64::NEG_INFINITY.to_bits() as u128) << 64 | f64::MIN_POSITIVE.to_bits() as u128,
        f64::INFINITY.to_bits() as u128 | (1u128) << 64,
    ));
    for abi in [regs::win64(), regs::sysv()] {
        for features in [Features::default(), Features::host()] {
            for op in VECTOR_OPS {
                let f = vector_op_function(op);
                let config = Config { abi, features, traps: None };
                let compiled = compile(&f, &config).unwrap();
                let memory = crate::jitmem::ExecMemory::new(&compiled.code).unwrap();
                for &(a, c) in &pairs {
                    for offset in 0..16 {
                        let mut left = [0; 32];
                        let mut right = [0; 32];
                        let mut out = [0xa5; 32];
                        left[offset..offset + 16].copy_from_slice(&a.to_le_bytes());
                        right[offset..offset + 16].copy_from_slice(&c.to_le_bytes());
                        unsafe {
                            invoke(
                                memory.as_ptr(),
                                abi,
                                [
                                    left.as_ptr().add(offset) as u64,
                                    right.as_ptr().add(offset) as u64,
                                    out.as_mut_ptr().add(offset) as u64,
                                ],
                            );
                        }
                        let actual =
                            u128::from_le_bytes(out[offset..offset + 16].try_into().unwrap());
                        let expected = crate::eval::vector(op, a, c);
                        assert!(same_lanes(op, actual, expected), "{op:?}: {actual:x} != {expected:x}");
                        assert!(out[..offset]
                            .iter()
                            .chain(&out[offset + 16..])
                            .all(|x| *x == 0xa5));
                    }
                }
            }
        }
    }
}

#[test]
fn lane_ops_match_ir() {
    let f = lane_ops_function();
    let (v, scalars) = lane_ops_inputs();
    let expected = lane_ops_expected(v, &scalars);
    for abi in [regs::win64(), regs::sysv()] {
        for features in [Features::default(), Features::host()] {
            let compiled = compile(&f, &Config { abi, features, traps: None }).unwrap();
            let memory = crate::jitmem::ExecMemory::new(&compiled.code).unwrap();
            let input = v.to_le_bytes();
            let mut out = vec![0xa5u8; 256];
            unsafe {
                invoke(
                    memory.as_ptr(),
                    abi,
                    [input.as_ptr() as u64, scalars.as_ptr() as u64, out.as_mut_ptr() as u64],
                );
            }
            assert_eq!(out, expected);
        }
    }
}

#[test]
fn vector_c_abi_is_rejected() {
    let mut f = Function::new(
        "invalid",
        Signature::new(vec![Type::V128], vec![Type::V128]),
    );
    let mut b = FunctionBuilder::new(&mut f);
    let e = b.create_entry_block();
    let v = b.block_params(e)[0];
    b.ret(&[v]);
    b.finish();
    assert!(compile(&f, &Config::host(None))
        .err()
        .unwrap()
        .contains("internal values"));
    assert!(trampoline(&f.sig, &Config::host(None))
        .unwrap_err()
        .contains("internal values"));
}

#[test]
fn aligned_loops_and_prefetch_execute_with_the_same_results() {
    use crate::IntCC;
    let mut f = Function::new(
        "aligned",
        Signature::new(vec![Type::I64; 3], vec![Type::I64]),
    );
    let mut b = FunctionBuilder::new(&mut f);
    let e = b.create_entry_block();
    let p = b.block_params(e).to_vec();
    let head = b.create_block();
    let body = b.create_block();
    let done = b.create_block();
    let i = b.append_block_param(head, Type::I64);
    let z = b.iconst(Type::I64, 0);
    b.jump(head, &[z]);
    b.switch_to_block(head);
    let test = b.icmp(IntCC::Ult, i, p[1]);
    b.brif(test, body, &[], done, &[]);
    b.switch_to_block(body);
    b.prefetch(p[0], 0);
    let one = b.iconst(Type::I64, 1);
    let next = b.binary(BinaryOp::Iadd, i, one);
    b.jump(head, &[next]);
    b.switch_to_block(done);
    b.ret(&[i]);
    b.finish();
    for abi in [regs::win64(), regs::sysv()] {
        let cfg = Config {
            abi,
            features: Features::default(),
            traps: None,
        };
        let c = compile_owned_aligned(f.clone(), &cfg, 64).unwrap();
        assert!(c.code.windows(2).any(|p| p == [0x0f, 0x18]));
        let (mem, addrs) = load_aligned(&[c], 64, |_, _| None).unwrap();
        assert_eq!(addrs[0] % 64, 0);
        let input = [0u8; 16];
        assert_eq!(
            unsafe { invoke(mem.as_ptr(), abi, [input.as_ptr() as u64, 2048, 0]) },
            2048
        );
    }
}

unsafe fn clobber_callers() {
    unsafe {
        core::arch::asm!("pxor xmm0,xmm0", "pxor xmm1,xmm1", "pxor xmm2,xmm2",
        "pxor xmm3,xmm3", "pxor xmm4,xmm4", "pxor xmm5,xmm5", out("xmm0") _,out("xmm1") _,out("xmm2") _,
        out("xmm3") _,out("xmm4") _,out("xmm5") _, options(nostack));
    }
}
extern "win64" fn win_helper() {
    unsafe {
        clobber_callers();
    }
}
extern "sysv64" fn sysv_helper() {
    unsafe {
        clobber_callers();
        core::arch::asm!("pxor xmm6,xmm6", "pxor xmm7,xmm7",
        "pxor xmm8,xmm8", "pxor xmm9,xmm9", "pxor xmm10,xmm10", "pxor xmm11,xmm11",
        "pxor xmm12,xmm12", "pxor xmm13,xmm13", "pxor xmm14,xmm14", "pxor xmm15,xmm15",
        out("xmm6") _,out("xmm7") _,
        out("xmm8") _,out("xmm9") _,out("xmm10") _,out("xmm11") _,out("xmm12") _,
        out("xmm13") _,out("xmm14") _,out("xmm15") _, options(nostack));
    }
}

#[test]
fn full_vectors_survive_spills_calls_and_block_arguments() {
    for abi in [regs::win64(), regs::sysv()] {
        let mut f = Function::new("spill", Signature::new(vec![Type::I64; 3], vec![Type::I64]));
        let mut b = FunctionBuilder::new(&mut f);
        let entry = b.create_entry_block();
        let p = b.block_params(entry).to_vec();
        let values: Vec<_> = (0..40)
            .map(|k| b.load(MemKind::V128, p[0], k * 16))
            .collect();
        let helper = b.func.import_function(Signature::default(), 1);
        b.call_fn(helper, &[]);
        let next = b.create_block();
        let params: Vec<_> = (0..40)
            .map(|_| b.append_block_param(next, Type::V128))
            .collect();
        b.jump(next, &values);
        b.switch_to_block(next);
        for (k, v) in params.into_iter().enumerate() {
            b.store(MemKind::V128, p[1], v, k as i32 * 16);
        }
        let z = b.iconst(Type::I64, 0);
        b.ret(&[z]);
        b.finish();
        let mut compiled = compile(
            &f,
            &Config {
                abi,
                features: Features::default(),
                traps: None,
            },
        )
        .unwrap();
        compiled
            .link(|_| {
                Some(if abi.win64 {
                    win_helper as *const () as u64
                } else {
                    sysv_helper as *const () as u64
                })
            })
            .unwrap();
        let memory = crate::jitmem::ExecMemory::new(&compiled.code).unwrap();
        let input: Vec<u8> = (0..640).map(|i| ((i * 17 + i / 7) ^ 0xa5) as u8).collect();
        let mut out = vec![0; 640];
        unsafe {
            invoke(
                memory.as_ptr(),
                abi,
                [input.as_ptr() as u64, out.as_mut_ptr() as u64, 0],
            );
        }
        assert_eq!(out, input);
    }
}

#[test]
fn checked_i32_uses_native_flags_and_matches_wrapped_results() {
    for abi in [regs::win64(), regs::sysv()] {
        for op in [CheckedOp::IaddOv, CheckedOp::IsubOv, CheckedOp::ImulOv] {
            let mut f = Function::new(
                "checked",
                Signature::new(vec![Type::I32; 3], vec![Type::I64]),
            );
            let mut b = FunctionBuilder::new(&mut f);
            let entry = b.create_entry_block();
            let p = b.block_params(entry).to_vec();
            let (r, o) = b.checked_binary(op, p[0], p[1]);
            let r = b.convert(ConvOp::Uext, Type::I64, r);
            let o = b.convert(ConvOp::Uext, Type::I64, o);
            let n = b.iconst(Type::I64, 32);
            let o = b.binary(BinaryOp::Ishl, o, n);
            let r = b.binary(BinaryOp::Bor, r, o);
            b.ret(&[r]);
            b.finish();
            let compiled = compile(
                &f,
                &Config {
                    abi,
                    features: Features::default(),
                    traps: None,
                },
            )
            .unwrap();
            let memory = crate::jitmem::ExecMemory::new(&compiled.code).unwrap();
            for a in [i32::MIN, i32::MAX, -50000, -1, 0, 1, 50000] {
                for c in [i32::MIN, i32::MAX, -50000, -1, 0, 1, 50000] {
                    let (r, o) = match op {
                        CheckedOp::IaddOv => a.overflowing_add(c),
                        CheckedOp::IsubOv => a.overflowing_sub(c),
                        CheckedOp::ImulOv => a.overflowing_mul(c),
                    };
                    let actual = unsafe {
                        invoke(memory.as_ptr(), abi, [a as u32 as u64, c as u32 as u64, 0])
                    };
                    assert_eq!(actual, r as u32 as u64 | ((o as u64) << 32));
                }
            }
        }
    }
}


/// `brif (overflow ^ 1)` on I64 add / sub: inverted, fused to `add; jo` (no `seto`), and
/// matching Rust's overflowing arithmetic.
#[test]
fn checked_i64_branch_fuses_to_jo_and_matches_wrapped_results() {
    const SENTINEL: u64 = 0xdead_beef;
    for abi in [regs::win64(), regs::sysv()] {
        for op in [CheckedOp::IaddOv, CheckedOp::IsubOv] {
            let mut f = Function::new(
                "checked64",
                Signature::new(vec![Type::I64; 3], vec![Type::I64]),
            );
            let mut b = FunctionBuilder::new(&mut f);
            let entry = b.create_entry_block();
            let p = b.block_params(entry).to_vec();
            let (r, o) = b.checked_binary(op, p[0], p[1]);
            let one = b.iconst(Type::I32, 1);
            let ok = b.binary(BinaryOp::Bxor, o, one);
            let fine = b.create_block();
            let bad = b.create_block();
            b.brif(ok, fine, &[], bad, &[]);
            b.switch_to_block(fine);
            b.ret(&[r]);
            b.switch_to_block(bad);
            let s = b.iconst(Type::I64, SENTINEL as i64);
            b.ret(&[s]);
            b.finish();
            crate::opt::optimize(&mut f);
            let compiled = compile(
                &f,
                &Config {
                    abi,
                    features: Features::default(),
                    traps: None,
                },
            )
            .unwrap();
            let code = &compiled.code;
            assert!(
                !code.windows(2).any(|w| w == [0x0f, 0x90]),
                "seto in fused overflow branch: {code:02x?}"
            );
            let memory = crate::jitmem::ExecMemory::new(code).unwrap();
            let vals = [i64::MIN, i64::MAX, -(1 << 40), -1, 0, 1, 1 << 40, i64::MAX - 3];
            for a in vals {
                for c in vals {
                    let (r, o) = match op {
                        CheckedOp::IaddOv => a.overflowing_add(c),
                        _ => a.overflowing_sub(c),
                    };
                    let want = if o { SENTINEL } else { r as u64 };
                    let actual = unsafe { invoke(memory.as_ptr(), abi, [a as u64, c as u64, 0]) };
                    assert_eq!(actual, want, "{op:?} {a} {c}");
                }
            }
        }
    }
}

/// Branch instructions in `code`: (unconditional jumps, conditional jumps, backward jumps).
fn branches(code: &[u8]) -> (usize, usize, usize) {
    use iced_x86::{Decoder, DecoderOptions, Mnemonic};
    let mut d = Decoder::new(64, code, DecoderOptions::NONE);
    let (mut jmp, mut jcc, mut back_jmp) = (0, 0, 0);
    while d.can_decode() {
        let i = d.decode();
        if i.mnemonic() == Mnemonic::Jmp {
            jmp += 1;
            back_jmp += (i.near_branch_target() <= i.ip()) as usize;
        } else if format!("{:?}", i.mnemonic()).starts_with('J') {
            jcc += 1;
        }
    }
    (jmp, jcc, back_jmp)
}

/// A loop header that only jumps on to its test (as front ends emit for loop entries and
/// versioned loops) still rotates: the back edge falls into the test, one branch per iteration.
/// Empty forwarding blocks (split critical edges) are branched through, not to.
#[test]
fn split_loop_headers_rotate_and_empty_blocks_are_threaded() {
    let mut f = Function::new("rot", Signature::new(vec![Type::I64], vec![Type::I64]));
    let mut b = FunctionBuilder::new(&mut f);
    let entry = b.create_entry_block();
    let n = b.block_params(entry)[0];
    let header = b.create_block();
    let test = b.create_block();
    let body = b.create_block();
    let exit = b.create_block();
    b.append_block_param(header, Type::I64);
    b.append_block_param(header, Type::I64);
    let zero = b.iconst(Type::I64, 0);
    b.jump(header, &[zero, zero]);
    b.switch_to_block(header);
    let hp = b.block_params(header).to_vec();
    b.jump(test, &[]);
    b.switch_to_block(test);
    let more = b.icmp(IntCC::Slt, hp[0], n);
    b.brif(more, body, &[], exit, &[]);
    b.switch_to_block(body);
    let s = b.binary(BinaryOp::Iadd, hp[1], hp[0]);
    let one = b.iconst(Type::I64, 1);
    let i = b.binary(BinaryOp::Iadd, hp[0], one);
    b.jump(header, &[i, s]);
    b.switch_to_block(exit);
    b.ret(&[hp[1]]);
    b.finish();
    for abi in [regs::win64(), regs::sysv()] {
        let compiled = compile(
            &f,
            &Config {
                abi,
                features: Features::default(),
                traps: None,
            },
        )
        .unwrap();
        let (jmp, jcc, back) = branches(&compiled.code);
        assert!(jmp <= 1 && jcc <= 1 && back == 0, "jmp {jmp} jcc {jcc} back {back}");
        let memory = crate::jitmem::ExecMemory::new(&compiled.code).unwrap();
        for k in [0u64, 1, 10, 1000] {
            let got = unsafe { invoke(memory.as_ptr(), abi, [k, 0, 0]) };
            assert_eq!(got, k * k.saturating_sub(1) / 2);
        }
    }
}

/// A branch on `cmp | cmp` or `cmp & cmp` (integer and float, NaN included) branches twice
/// instead of materializing the booleans with `setcc`.
#[test]
fn branches_on_combined_compares_test_twice_without_setcc() {
    use crate::FloatCC;
    for op in [BinaryOp::Bor, BinaryOp::Band] {
        for fcc in [FloatCC::Lt, FloatCC::Eq, FloatCC::Ne, FloatCC::Ge] {
            let mut f = Function::new("or", Signature::new(vec![Type::I64; 3], vec![Type::I64]));
            let mut b = FunctionBuilder::new(&mut f);
            let entry = b.create_entry_block();
            let p = b.block_params(entry).to_vec();
            let x = b.convert(ConvOp::Bitcast, Type::F64, p[1]);
            let y = b.convert(ConvOp::Bitcast, Type::F64, p[2]);
            let ten = b.iconst(Type::I64, 10);
            let c1 = b.icmp(IntCC::Sle, p[0], ten);
            let c2 = b.fcmp(fcc, x, y);
            let c = b.binary(op, c1, c2);
            let yes = b.create_block();
            let no = b.create_block();
            b.brif(c, yes, &[], no, &[]);
            b.switch_to_block(yes);
            let k = b.iconst(Type::I64, 1);
            b.ret(&[k]);
            b.switch_to_block(no);
            let k = b.iconst(Type::I64, 2);
            b.ret(&[k]);
            b.finish();
            for abi in [regs::win64(), regs::sysv()] {
                let compiled = compile(
                    &f,
                    &Config {
                        abi,
                        features: Features::default(),
                        traps: None,
                    },
                )
                .unwrap();
                // setcc is 0f 9x.
                assert!(
                    !compiled.code.windows(2).any(|w| w[0] == 0x0f && w[1] & 0xf0 == 0x90),
                    "setcc in {op:?} {fcc:?}"
                );
                let memory = crate::jitmem::ExecMemory::new(&compiled.code).unwrap();
                let fs = [1.0f64, 2.0, f64::NAN];
                for i in [5i64, 10, 11] {
                    for xa in fs {
                        for ya in fs {
                            let a = i <= 10;
                            let c = match fcc {
                                FloatCC::Lt => xa < ya,
                                FloatCC::Eq => xa == ya,
                                FloatCC::Ne => xa != ya,
                                _ => xa >= ya,
                            };
                            let r = if op == BinaryOp::Bor { a || c } else { a && c };
                            let want = if r { 1 } else { 2 };
                            let args = [i as u64, xa.to_bits(), ya.to_bits()];
                            let got = unsafe { invoke(memory.as_ptr(), abi, args) };
                            assert_eq!(got, want, "{op:?} {fcc:?} {i} {xa} {ya}");
                        }
                    }
                }
            }
        }
    }
}

/// A conditional branch over an empty forwarding block (a split critical edge laid out right
/// after it) is one `jcc` to the destination; the empty block emits nothing.
#[test]
fn empty_forwarding_blocks_emit_nothing() {
    let mut f = Function::new("fwd", Signature::new(vec![Type::I64; 3], vec![Type::I64]));
    let mut b = FunctionBuilder::new(&mut f);
    let entry = b.create_entry_block();
    let p = b.block_params(entry).to_vec();
    let empty = b.create_block();
    let work = b.create_block();
    let join = b.create_block();
    let four = b.iconst(Type::I64, 4);
    let c = b.icmp(IntCC::Ult, p[0], four);
    b.brif(c, empty, &[], work, &[]);
    b.switch_to_block(empty);
    b.jump(join, &[]);
    b.switch_to_block(work);
    let one = b.iconst(Type::I64, 1);
    let s = b.binary(BinaryOp::Ushr, p[1], p[0]);
    let t = b.binary(BinaryOp::Band, s, one);
    b.store(MemKind::I64, p[2], t, 0);
    b.jump(join, &[]);
    b.switch_to_block(join);
    let k = b.iconst(Type::I64, 9);
    b.ret(&[k]);
    b.finish();
    for abi in [regs::win64(), regs::sysv()] {
        let compiled = compile(
            &f,
            &Config {
                abi,
                features: Features::default(),
                traps: None,
            },
        )
        .unwrap();
        let (jmp, jcc, _) = branches(&compiled.code);
        assert_eq!((jmp, jcc), (0, 1), "{:02x?}", compiled.code);
        let memory = crate::jitmem::ExecMemory::new(&compiled.code).unwrap();
        let mut slot = 0u64;
        let out = &mut slot as *mut u64 as u64;
        assert_eq!(unsafe { invoke(memory.as_ptr(), abi, [2, 0xff, out]) }, 9);
        assert_eq!(slot, 0);
        assert_eq!(unsafe { invoke(memory.as_ptr(), abi, [5, 0x20, out]) }, 9);
        assert_eq!(slot, 1);
    }
}

/// Additions whose operands stay live are three-operand `lea`s, wrapping like `add`.
#[test]
fn adds_with_live_operands_use_lea_and_wrap() {
    for ty in [Type::I32, Type::I64] {
        let mut f = Function::new("lea", Signature::new(vec![ty; 3], vec![ty]));
        let mut b = FunctionBuilder::new(&mut f);
        let entry = b.create_entry_block();
        let p = b.block_params(entry).to_vec();
        let k = b.iconst(ty, 5);
        let s = b.binary(BinaryOp::Iadd, p[0], k);
        let k7 = b.iconst(ty, 7);
        let d = b.binary(BinaryOp::Isub, p[1], k7);
        let t = b.binary(BinaryOp::Iadd, p[0], p[1]);
        let x = b.binary(BinaryOp::Bxor, s, p[0]);
        let y = b.binary(BinaryOp::Bxor, d, p[1]);
        let z = b.binary(BinaryOp::Bxor, x, y);
        let r = b.binary(BinaryOp::Imul, z, t);
        b.ret(&[r]);
        b.finish();
        for abi in [regs::win64(), regs::sysv()] {
            let compiled = compile(
                &f,
                &Config {
                    abi,
                    features: Features::default(),
                    traps: None,
                },
            )
            .unwrap();
            assert!(compiled.code.contains(&0x8d), "no lea");
            let memory = crate::jitmem::ExecMemory::new(&compiled.code).unwrap();
            for a in [0u64, 3, u32::MAX as u64, i64::MAX as u64, u64::MAX - 2] {
                for c in [0u64, 6, 0x8000_0000, u64::MAX] {
                    let want = if ty == Type::I32 {
                        let (a, c) = (a as u32, c as u32);
                        let z = (a.wrapping_add(5) ^ a) ^ (c.wrapping_sub(7) ^ c);
                        z.wrapping_mul(a.wrapping_add(c)) as u64
                    } else {
                        let z = (a.wrapping_add(5) ^ a) ^ (c.wrapping_sub(7) ^ c);
                        z.wrapping_mul(a.wrapping_add(c))
                    };
                    let got = unsafe { invoke(memory.as_ptr(), abi, [a, c, 0]) };
                    assert_eq!(got, want, "{ty:?} {a:x} {c:x}");
                }
            }
        }
    }
}

/// `((k >> s) & 1) ==/!= 0` branches with `bt` (a tag-set membership test).
#[test]
fn single_bit_tests_use_bt() {
    for ty in [Type::I64, Type::I32] {
        for cc in [IntCC::Ne, IntCC::Eq] {
            let mut f = Function::new("bt", Signature::new(vec![ty; 3], vec![Type::I64]));
            let mut b = FunctionBuilder::new(&mut f);
            let entry = b.create_entry_block();
            let p = b.block_params(entry).to_vec();
            let sh = b.binary(BinaryOp::Ushr, p[0], p[1]);
            let one = b.iconst(ty, 1);
            let bit = b.binary(BinaryOp::Band, sh, one);
            let zero = b.iconst(ty, 0);
            let c = b.icmp(cc, bit, zero);
            let yes = b.create_block();
            let no = b.create_block();
            b.brif(c, yes, &[], no, &[]);
            b.switch_to_block(yes);
            let k = b.iconst(Type::I64, 1);
            b.ret(&[k]);
            b.switch_to_block(no);
            let k = b.iconst(Type::I64, 2);
            b.ret(&[k]);
            b.finish();
            for abi in [regs::win64(), regs::sysv()] {
                let compiled = compile(
                    &f,
                    &Config {
                        abi,
                        features: Features::default(),
                        traps: None,
                    },
                )
                .unwrap();
                assert!(compiled.code.windows(2).any(|w| w == [0x0f, 0xa3]), "no bt");
                let memory = crate::jitmem::ExecMemory::new(&compiled.code).unwrap();
                let width = if ty == Type::I64 { 64 } else { 32 };
                for k in [0u64, 0x1fff0, 0x8000_0000, u64::MAX, 0x8000_0000_0000_0001] {
                    for s in [0u64, 4, 5, 16, 17, 31, 63, 64, 70] {
                        let kv = if width == 32 { k as u32 as u64 } else { k };
                        let set = (kv >> (s % width)) & 1 != 0;
                        let want = if set == (cc == IntCC::Ne) { 1 } else { 2 };
                        let got = unsafe { invoke(memory.as_ptr(), abi, [kv, s, 0]) };
                        assert_eq!(got, want, "{ty:?} {cc:?} {k:x} {s}");
                    }
                }
            }
        }
    }
}

#[test]
fn atomics_are_inline_and_sequentially_consistent() {
    use core::sync::atomic::{AtomicU32, Ordering};
    for abi in [regs::win64(), regs::sysv()] {
        for id in [crate::atomics::ADD32, crate::atomics::COMPARE_EXCHANGE32] {
            let mut f = Function::new(
                "atomic",
                Signature::new(vec![Type::I64, Type::I32, Type::I32], vec![Type::I32]),
            );
            let mut b = FunctionBuilder::new(&mut f);
            let entry = b.create_entry_block();
            let p = b.block_params(entry).to_vec();
            let sig = crate::atomics::signature(id).unwrap();
            let count = sig.params.len();
            let intrinsic = b.func.import_function(sig, id);
            let r = b.call_fn(intrinsic, &p[..count]);
            b.ret(&r);
            b.finish();
            let compiled = compile(
                &f,
                &Config {
                    abi,
                    features: Features::default(),
                    traps: None,
                },
            )
            .unwrap();
            assert!(compiled.relocs.is_empty());
            assert!(compiled.code.windows(2).any(|x| x == [0xf0, 0x0f]));
            let memory = crate::jitmem::ExecMemory::new(&compiled.code).unwrap();
            let value = AtomicU32::new(u32::MAX);
            let ptr = &value as *const AtomicU32 as u64;
            let old = unsafe { invoke(memory.as_ptr(), abi, [ptr, 1, 7]) };
            assert_eq!(old, u32::MAX as u64);
            if id == crate::atomics::ADD32 {
                assert_eq!(value.load(Ordering::SeqCst), 0);
            } else {
                assert_eq!(value.load(Ordering::SeqCst), u32::MAX);
                assert_eq!(
                    unsafe { invoke(memory.as_ptr(), abi, [ptr, u32::MAX as u64, 7]) },
                    u32::MAX as u64
                );
                assert_eq!(value.load(Ordering::SeqCst), 7);
            }
        }
    }
}
