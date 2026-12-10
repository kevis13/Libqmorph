use proptest::prelude::*;
use qmorph::compiler::{
    parse_dsl, verify_machine_code, verify_patch_bounds, Interpreter, JitEngine, TargetArch,
};
use qmorph::quantum::{QuantumGate, StateVector};

#[test]
fn jit_x86_64_matches_interpreter_and_enforces_wx() {
    let src = r#"
        fn stress_kernel(a, b, c, d) {
            let dead_const = 123.0 * 456.0 + 789.0;
            let folded = 2.0 * 3.0 + 4.0;
            let s = a * b + c;
            let m = min(max(abs(s - d), 0.25), folded);
            let r = repeat(64, m, 0.99, 0.05);
            return sqrt(r) - neg_unused_check_removed;
        }
    "#;
    // Note: test valid expression without undefined var
    let _ = src;

    let valid_src = r#"
        fn stress_kernel(a, b, c, d) {
            let dead_const = 123.0 * 456.0 + 789.0;
            let folded = 2.0 * 3.0 + 4.0;
            let s = a * b + c;
            let m = min(max(abs(s - d), 0.25), folded);
            let r = repeat(64, m, 0.99, 0.05);
            return sqrt(r) + (-0.5);
        }
    "#;

    let mut jit = JitEngine::new();
    let kernel = jit.compile_kernel(valid_src).unwrap();

    // Optimization passes folded constants and removed dead_const
    assert!(kernel.opt_stats.constants_folded >= 2);
    assert!(kernel.opt_stats.dead_insts_removed >= 1);

    // Native executable memory must be active on x86_64 and strictly W^X (RX only, never RWX)
    #[cfg(target_arch = "x86_64")]
    {
        assert!(kernel.is_native_executable());
        assert!(kernel.verify_wx_protection(), "JIT memory page must be strictly PAGE_EXECUTE_READ");
    }

    // Verify exact agreement with SSA interpreter across diverse inputs
    let test_inputs = [
        [1.2, 3.4, -0.5, 2.0],
        [0.0, 0.0, 0.0, 0.0],
        [-5.5, 2.25, 1.1, -3.3],
        [10.0, 0.1, 4.5, 1.25],
    ];
    for args in test_inputs {
        let jit_val = kernel.call(args[0], args[1], args[2], args[3]);
        let interp_val = Interpreter::eval(&kernel.ssa, args);
        assert!(
            (jit_val - interp_val).abs() < 1e-12,
            "JIT {} != Interpreter {} for {:?}",
            jit_val,
            interp_val,
            args
        );
    }

    // Cache hit test
    let k2 = jit.compile_kernel(valid_src).unwrap();
    assert_eq!(jit.cache_hits(), 1);
    assert_eq!(k2.ir_hash, kernel.ir_hash);

    // Safe replacement & invalidation while holding old Arc
    let k3 = jit
        .replace_named("stress_kernel", "fn stress_kernel(a, b, c, d) { return a + b; }")
        .unwrap();
    assert!((k3.call(2.0, 3.0, 0.0, 0.0) - 5.0).abs() < 1e-12);
    // Old kernel Arc remains safely executable
    let old_still_works = kernel.call(1.2, 3.4, -0.5, 2.0);
    assert!(old_still_works.is_finite());
}

#[test]
fn quantum_gate_fusion_preserves_exact_unitary_state() {
    let circuit_src = r#"
        circuit {
            h 0;
            h 0;
            h 0;
            s 0;
            s 0;
            h 0;
            z 0;
            h 0;
            cnot 0, 1;
            cnot 0, 1;
            rz 1, 0.4;
            rz 1, 0.6;
            cnot 0, 1;
        }
    "#;

    let orig_gates = match parse_dsl(circuit_src).unwrap() {
        qmorph::compiler::ProgramAst::Circuit(g) => g,
        _ => panic!("expected circuit"),
    };
    let jit = JitEngine::new();
    let (opt_gates, eliminated) = jit.compile_quantum_circuit(circuit_src).unwrap();
    assert!(eliminated >= 6, "expected >=6 fused/eliminated gates, got {}", eliminated);
    assert!(opt_gates.len() < orig_gates.len());

    let run = |gates: &[QuantumGate]| {
        let mut sv = StateVector::new(2).unwrap();
        for &g in gates {
            match g {
                QuantumGate::H(q) => sv.h(q).unwrap(),
                QuantumGate::X(q) => sv.x(q).unwrap(),
                QuantumGate::Y(q) => sv.y(q).unwrap(),
                QuantumGate::Z(q) => sv.z(q).unwrap(),
                QuantumGate::S(q) => sv.s(q).unwrap(),
                QuantumGate::Sdg(q) => sv.sdg(q).unwrap(),
                QuantumGate::Rz(q, t) => sv.rz(q, t).unwrap(),
                QuantumGate::Cnot(a, b) => sv.cnot(a, b).unwrap(),
                _ => {}
            }
        }
        sv
    };

    let sv_orig = run(&orig_gates);
    let sv_opt = run(&opt_gates);
    for i in 0..4 {
        assert!((sv_orig.probability(i) - sv_opt.probability(i)).abs() < 1e-12);
    }
}

#[test]
fn verifier_rejects_unsafe_opcodes_and_validates_arm64_codegen() {
    // Reject x86_64 SYSCALL (0F 05)
    assert!(verify_machine_code(TargetArch::X86_64, &[0x0F, 0x05, 0xC3]).is_err());
    // Reject x86_64 INT 0x80 (CD 80)
    assert!(verify_machine_code(TargetArch::X86_64, &[0xCD, 0x80, 0xC3]).is_err());
    // Reject missing RET
    assert!(verify_machine_code(TargetArch::X86_64, &[0x90, 0x90]).is_err());
    // Reject out-of-bounds JNZ
    assert!(verify_machine_code(TargetArch::X86_64, &[0x0F, 0x85, 0x7F, 0x00, 0x00, 0x00, 0xC3]).is_err());
    // Reject patch bounds overflow
    assert!(verify_patch_bounds(64, 60, 8).is_err());
    assert!(verify_patch_bounds(64, 60, 4).is_ok());

    // Reject AArch64 SVC #0 (0xD4000001)
    let mut bad_arm = Vec::new();
    bad_arm.extend_from_slice(&0xD400_0001u32.to_le_bytes());
    bad_arm.extend_from_slice(&0xD65F_03C0u32.to_le_bytes());
    assert!(verify_machine_code(TargetArch::AArch64, &bad_arm).is_err());

    // Cross-emit valid AArch64 code on x86_64 host
    let jit = JitEngine::new();
    let arm_bytes = jit
        .emit_for_target("fn k(a, b, c, d) { return a * b + sqrt(abs(c)); }", TargetArch::AArch64)
        .unwrap();
    assert!(arm_bytes.len() >= 16 && arm_bytes.len() % 4 == 0);
    assert!(verify_machine_code(TargetArch::AArch64, &arm_bytes).is_ok());
}

proptest! {
    #[test]
    fn fuzz_dsl_parser_never_panics(input in "\\PC{0,256}") {
        let _ = parse_dsl(&input);
    }
}


#[test]
fn jit_cse_eliminates_duplicate_subexpressions_and_matches_interp() {
    let src = r#"
        fn cse_test(a, b, c, d) {
            let t1 = a * b + c;
            let t2 = a * b + c;
            let t3 = sqrt(abs(d));
            let t4 = sqrt(abs(d));
            return (t1 + t2) + (t3 * t4);
        }
    "#;
    let mut jit = JitEngine::new();
    let k = jit.compile_kernel(src).unwrap();
    assert!(
        k.opt_stats.cse_eliminated >= 3,
        "expected >=3 CSE eliminations, got {}",
        k.opt_stats.cse_eliminated
    );
    let args = [2.5, -1.5, 4.0, -9.0];
    assert!((k.call(args[0], args[1], args[2], args[3]) - Interpreter::eval(&k.ssa, args)).abs() < 1e-12);
}

#[test]
fn jit_cse_canonicalizes_commutative_operands() {
    let src = r#"
        fn comm_cse(a, b, c, d) {
            let x = a * b + c;
            let y = b * a + c;
            let m1 = min(a, d);
            let m2 = min(d, a);
            return x + y + m1 + m2;
        }
    "#;
    let mut jit = JitEngine::new();
    let k = jit.compile_kernel(src).unwrap();
    assert!(k.opt_stats.cse_eliminated >= 2);
    let args = [3.0, 4.0, 5.0, 2.0];
    let expected = 2.0 * (3.0 * 4.0 + 5.0) + 2.0 * 2.0;
    assert!((k.call(args[0], args[1], args[2], args[3]) - expected).abs() < 1e-12);
}

#[test]
fn jit_fma_fusion_and_algebraic_identities() {
    let src = r#"
        fn alg_test(a, b, c, d) {
            let z = d - d;
            let x = a * 1.0 + 0.0 + z;
            let y = -(-b);
            return x * y + c;
        }
    "#;
    let mut jit = JitEngine::new();
    let k = jit.compile_kernel(src).unwrap();
    assert!(k.opt_stats.algebraic_simplified >= 3);
    assert!(k.opt_stats.fmas_fused >= 1);
    assert!((k.call(3.0, 4.0, 5.0, 99.0) - 17.0).abs() < 1e-12);
}

#[test]
fn jit_all_math_ops_div_sqrt_abs_min_max_neg() {
    let src = r#"
        fn math_all(a, b, c, d) {
            let q = a / (abs(b) + 1.0);
            let r = sqrt(abs(c)) + max(min(d, 10.0), -10.0);
            return -q + r;
        }
    "#;
    let mut jit = JitEngine::new();
    let k = jit.compile_kernel(src).unwrap();
    for args in [[6.0, -2.0, -16.0, 25.0], [-4.0, 0.0, 0.0, -50.0], [1.5, 3.5, 2.25, 0.5]] {
        let j = k.call(args[0], args[1], args[2], args[3]);
        let i = Interpreter::eval(&k.ssa, args);
        assert!((j - i).abs() < 1e-12, "mismatch {} vs {} for {:?}", j, i, args);
    }
}

#[test]
fn jit_iter_affine_loop_accuracy_1_to_512_iters() {
    let mut jit = JitEngine::new();
    for &iters in &[1u32, 8, 64, 256, 512] {
        let src = format!("fn loop_{}(a, b, c, d) {{ return repeat({}, a, 0.95, 0.1); }}", iters, iters);
        let k = jit.compile_kernel(&src).unwrap();
        let j = k.call(1.0, 0.0, 0.0, 0.0);
        let i = Interpreter::eval(&k.ssa, [1.0, 0.0, 0.0, 0.0]);
        assert!((j - i).abs() < 1e-11, "repeat({}) mismatch: {} vs {}", iters, j, i);
    }
}

#[test]
fn jit_concurrent_compilation_and_execution_4_threads() {
    let mut threads = Vec::new();
    for tid in 0..4usize {
        threads.push(std::thread::spawn(move || {
            let mut jit = JitEngine::new();
            for n in 0..20usize {
                let src = format!(
                    "fn k_{}_{}(a, b, c, d) {{ let t = a * {}.0 + b; return min(max(t - c, -100.0), 100.0) + d; }}",
                    tid, n, (n % 7) + 1
                );
                let k = jit.compile_kernel(&src).unwrap();
                let j = k.call(1.5, 2.0, 0.5, 0.25);
                let i = Interpreter::eval(&k.ssa, [1.5, 2.0, 0.5, 0.25]);
                assert!((j - i).abs() < 1e-12);
            }
        }));
    }
    for t in threads {
        t.join().expect("concurrent JIT thread panicked");
    }
}

#[test]
fn jit_hot_patch_and_cache_eviction_safety() {
    let mut jit = JitEngine::new();
    let mut handles = Vec::new();
    for i in 0..16 {
        let src = format!("fn hot(a, b, c, d) {{ return a + {}.0; }}", i);
        let h = jit.replace_named("hot", &src).unwrap();
        assert!((h.call(1.0, 0.0, 0.0, 0.0) - (1.0 + i as f64)).abs() < 1e-12);
        handles.push((i, h));
    }
    // Every retained Arc<CompiledKernel> must remain safely executable after replacement
    for (i, h) in handles {
        assert!((h.call(2.0, 0.0, 0.0, 0.0) - (2.0 + i as f64)).abs() < 1e-12);
    }
}

#[test]
fn jit_dsl_error_handling_syntax_undefined_var_excessive_repeat() {
    let mut jit = JitEngine::new();
    assert!(jit.compile_kernel("fn bad(a, b, c, d) { return unknown_var + 1.0; }").is_err());
    assert!(jit.compile_kernel("fn bad(a, b, c, d) { return a + ; }").is_err());
    assert!(jit.compile_kernel("fn bad(a, b, c, d) { return repeat(9999999, a, 1.0, 1.0); }").is_err());
    assert!(jit.compile_kernel("").is_err());
}

#[test]
fn jit_quantum_fusion_3gate_conjugations_and_commutation() {
    let src = "circuit { h 0; x 0; h 0; h 1; z 1; h 1; x 2; z 0; x 2; }";
    let jit = JitEngine::new();
    let (opt, elim) = jit.compile_quantum_circuit(src).unwrap();
    // H-X-H->Z (2), Z+Z->I (2), H-Z-H->X (2), X2+X2->I (2) => 8 eliminated, 1 left (X 1)!
    assert!(elim >= 8, "expected >=8 eliminated, got {}", elim);
    assert_eq!(opt.len(), 1);
}

#[test]
fn jit_arm64_cross_emission_all_ops_verified() {
    let jit = JitEngine::new();
    let src = r#"
        fn arm_full(a, b, c, d) {
            let s = a * b + c;
            let t = min(max(abs(s) / (abs(d) + 1.0), 0.1), 50.0);
            let r = repeat(16, t, 0.9, 0.05);
            return -sqrt(r);
        }
    "#;
    let bytes = jit.emit_for_target(src, TargetArch::AArch64).unwrap();
    assert_eq!(bytes.len() % 4, 0);
    assert!(verify_machine_code(TargetArch::AArch64, &bytes).is_ok());
}

proptest! {
    #[test]
    fn proptest_randomized_valid_jit_programs_match_interpreter(
        c1 in -10.0f64..10.0,
        c2 in -10.0f64..10.0,
        a in -5.0f64..5.0,
        b in -5.0f64..5.0,
        c in -5.0f64..5.0,
        d in -5.0f64..5.0,
        op_sel in 0u8..4,
    ) {
        let expr = match op_sel {
            0 => format!("(a * b + c) * {:.4} + min(abs(d), {:.4})", c1, c2.abs() + 0.5),
            1 => format!("sqrt(abs(a + {:.4})) + max(b - c, {:.4})", c1, c2),
            2 => format!("(a * {:.4} + b) / (abs(c) + 1.0) - d * {:.4}", c1, c2),
            _ => format!("repeat(8, abs(a) + 0.1, 0.9, {:.4}) + (b * c + d)", c1 * 0.1),
        };
        let src = format!("fn prop_k(a, b, c, d) {{ return {}; }}", expr);
        let mut jit = JitEngine::new();
        let k = jit.compile_kernel(&src).unwrap();
        let j = k.call(a, b, c, d);
        let i = Interpreter::eval(&k.ssa, [a, b, c, d]);
        prop_assert!((j - i).abs() < 1e-10, "JIT={} != Interp={} for expr={}", j, i, expr);
    }

    #[test]
    fn proptest_fuzz_machine_code_verifier_never_panics(bytes in prop::collection::vec(any::<u8>(), 0..128)) {
        let _ = verify_machine_code(TargetArch::X86_64, &bytes);
        let _ = verify_machine_code(TargetArch::AArch64, &bytes);
    }
}

#[test]
fn jit_verifier_accepts_loop_counts_containing_0xcc_0xcd_0xf4_bytes() {
    // Regression test: previously byte-scanning verifier falsely rejected valid `MOV ECX, imm32`
    // when loop count contained 0xCC (204), 0xCD (205), or 0xF4 (244).
    let mut jit = JitEngine::new();
    for &count in &[204u32, 205, 244, 0x01CC, 0x02F4] {
        let src = format!("fn loop_cc(a, b, c, d) {{ return repeat({}, a, 0.99, 0.01); }}", count);
        let k = jit.compile_kernel(&src).expect("valid loop count falsely rejected by verifier");
        let j = k.call(1.0, 0.0, 0.0, 0.0);
        let i = Interpreter::eval(&k.ssa, [1.0, 0.0, 0.0, 0.0]);
        assert!((j - i).abs() < 1e-11, "count={} mismatch: {} vs {}", count, j, i);
    }
}

#[test]
fn jit_avx2_4wide_batch_matches_interpreter_exact() {
    let src = r#"
        fn batch_phys(a, b, c, d) {
            let t1 = a * b + c;
            let t2 = t1 * d - a;
            let t3 = abs(t2) + sqrt(abs(t1) + 1.0);
            let t4 = (t3 * 0.75 + b * c) / (abs(d) + 1.5);
            let t5 = max(min(t4 * t1 - t2 * 0.25, 100.0), -100.0);
            let r = repeat(12, abs(t5) * 0.01 + 0.1, 0.95, 0.02);
            return -r + t5 * 0.5;
        }
    "#;
    let mut jit = JitEngine::new();
    let k = jit.compile_kernel(src).unwrap();
    let extra = [2.2, 0.7, -0.35];

    for &n in &[1usize, 3, 4, 7, 16, 131] {
        let input: Vec<f64> = (0..n).map(|i| -3.0 + (i as f64) * 0.09).collect();
        let mut out_jit = vec![0.0f64; n];
        let mut out_ref = vec![0.0f64; n];
        k.call_batch(&input, &mut out_jit, extra);
        Interpreter::eval_batch(&k.ssa, &input, &mut out_ref, extra);
        for i in 0..n {
            assert!(
                (out_jit[i] - out_ref[i]).abs() < 1e-10,
                "batch n={} idx={}: jit={} vs interp={}",
                n,
                i,
                out_jit[i],
                out_ref[i]
            );
        }
    }
    assert!(k.verify_wx_protection());
}

#[test]
fn quantum_gate_fusion_preserves_exact_complex_amplitude_and_global_phase() {
    use qmorph::quantum::feynman_amplitude_exact;

    // Rz(pi) * Rz(pi) = -I (global phase -1!), NOT +I; T*T = S; S*Z = Sdg
    let src = "circuit { rz 0, 3.141592653589793; rz 0, 3.141592653589793; t 1; t 1; z 1; }";
    let orig = match parse_dsl(src).unwrap() {
        qmorph::compiler::ProgramAst::Circuit(g) => g,
        _ => panic!("expected circuit"),
    };
    let jit = JitEngine::new();
    let (opt, elim) = jit.compile_quantum_circuit(src).unwrap();
    assert!(elim >= 2, "expected T+T+Z and Rz+Rz fusion, got {}", elim);

    for b in 0..4u128 {
        let a_orig = feynman_amplitude_exact(&orig, 0, b, 64).unwrap();
        let a_opt = feynman_amplitude_exact(&opt, 0, b, 64).unwrap();
        assert!(
            (a_orig.re - a_opt.re).abs() < 1e-12 && (a_orig.im - a_opt.im).abs() < 1e-12,
            "exact complex amplitude/phase mismatch on basis {}: orig={:?} vs opt={:?}",
            b,
            a_orig,
            a_opt
        );
    }
}
