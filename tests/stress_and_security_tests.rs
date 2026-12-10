//! Stress, Concurrency, Security Hardening, and Numerical Optimization Regression Tests.

use qmorph::abi::*;
use qmorph::engine::{EngineConfig, QmorphEngine};
use qmorph::error::{QM_ERR_INVALID_ARG, QM_ERR_OUT_OF_MEMORY, QM_OK};
use qmorph::geometry::{smin_poly, validate_glb_bytes, SdfPrimitive, SdfScene};
use qmorph::platform::HardwareCapabilities;
use qmorph::rng::DeterministicRng;
use qmorph::science::simd::gray_scott_row_f32_scalar;
use qmorph::science::{FluidBoundary, FluidGrid3D};

#[test]
fn conjugate_gradient_projection_drives_divergence_near_zero() {
    let caps = HardwareCapabilities::detect();
    let n = 12;
    let mut fluid = FluidGrid3D::new(n, n, n, 1.0, 0.02, FluidBoundary::Periodic, None).unwrap();
    let k = std::f32::consts::TAU / (n as f32);

    // Non-divergence-free 3D velocity field
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let i = fluid.idx(x, y, z);
                let fx = x as f32 * k;
                let fy = y as f32 * k;
                let fz = z as f32 * k;
                fluid.ux.front_mut()[i] = (fx).cos() + 0.5 * (fy).sin();
                fluid.uy.front_mut()[i] = (fy).cos() - 0.3 * (fz).sin();
                fluid.uz.front_mut()[i] = 0.4 * (fz).cos();
            }
        }
    }

    let (iters, resid) = fluid.project_conjugate_gradient(60, 1e-4, caps.simd_backend);
    assert!(iters > 0 && iters <= 60);
    assert!(resid < 1e-3, "CG residual did not converge: {}", resid);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn gray_scott_avx2_matches_scalar_reference() {
    if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
        return;
    }
    let n = 75;
    let mut rng = DeterministicRng::from_seed(1337);
    let mk = |rng: &mut DeterministicRng| -> Vec<f32> { (0..n).map(|_| rng.next_f32()).collect() };
    let uc = mk(&mut rng); let uxm = mk(&mut rng); let uxp = mk(&mut rng);
    let uym = mk(&mut rng); let uyp = mk(&mut rng); let uzm = mk(&mut rng); let uzp = mk(&mut rng);
    let vc = mk(&mut rng); let vxm = mk(&mut rng); let vxp = mk(&mut rng);
    let vym = mk(&mut rng); let vyp = mk(&mut rng); let vzm = mk(&mut rng); let vzp = mk(&mut rng);

    let (mut uo_s, mut vo_s) = (vec![0.0; n], vec![0.0; n]);
    let (mut uo_v, mut vo_v) = (vec![0.0; n], vec![0.0; n]);

    gray_scott_row_f32_scalar(
        &uc, &uxm, &uxp, &uym, &uyp, &uzm, &uzp,
        &vc, &vxm, &vxp, &vym, &vyp, &vzm, &vzp,
        0.04, 0.02, 0.035, 0.10, 0.25, &mut uo_s, &mut vo_s,
    );
    unsafe {
        qmorph::science::simd::gray_scott_row_f32_avx2(
            &uc, &uxm, &uxp, &uym, &uyp, &uzm, &uzp,
            &vc, &vxm, &vxp, &vym, &vyp, &vzm, &vzp,
            0.04, 0.02, 0.035, 0.10, 0.25, &mut uo_v, &mut vo_v,
        );
    }
    for i in 0..n {
        assert!((uo_s[i] - uo_v[i]).abs() < 1e-5, "u mismatch at {}: {} vs {}", i, uo_s[i], uo_v[i]);
        assert!((vo_s[i] - vo_v[i]).abs() < 1e-5, "v mismatch at {}: {} vs {}", i, vo_s[i], vo_v[i]);
    }
}

#[test]
fn sdf_aabb_culling_is_mathematically_exact() {
    let mut scene = SdfScene::new(0.35);
    let mut rng = DeterministicRng::from_seed(9001);
    for _ in 0..24 {
        scene.push(SdfPrimitive::Capsule {
            a: [rng.next_f32() * 6.0 - 3.0, rng.next_f32() * 6.0 - 3.0, rng.next_f32() * 6.0 - 3.0],
            b: [rng.next_f32() * 6.0 - 3.0, rng.next_f32() * 6.0 - 3.0, rng.next_f32() * 6.0 - 3.0],
            radius: 0.2 + rng.next_f32() * 0.3,
        });
    }

    for _ in 0..400 {
        let p = [rng.next_f32() * 8.0 - 4.0, rng.next_f32() * 8.0 - 4.0, rng.next_f32() * 8.0 - 4.0];
        let culled = scene.eval(p);
        let mut brute = scene.primitives[0].eval(p);
        for prim in &scene.primitives[1..] {
            brute = smin_poly(brute, prim.eval(p), scene.smooth_k);
        }
        assert!((culled - brute).abs() < 1e-5, "AABB culling mismatch: {} vs {}", culled, brute);
    }
}

#[test]
fn engine_maintains_nonzero_bipartite_entanglement_across_ticks() {
    let mut eng = QmorphEngine::new(EngineConfig {
        seed: 2026,
        grid_nx: 8,
        grid_ny: 8,
        grid_nz: 8,
        initial_population: 16,
        max_population: 64,
        num_qubits: 64,
        operator_interval: 0,
        ..Default::default()
    })
    .unwrap();
    assert!(eng.telemetry.entanglement_entropy >= 31.0, "initial entanglement should be ~32 ebits");
    let tel = eng.step(150).unwrap();
    assert!(
        tel.entanglement_entropy >= 31.0,
        "entanglement degraded to {} after 150 ticks (4+ full cycles)",
        tel.entanglement_entropy
    );
}

#[test]
fn security_memory_budget_and_overflow_bounds_enforced() {
    // Tight memory budget cleanly returns OutOfMemory without panicking
    let oom = QmorphEngine::new(EngineConfig {
        memory_budget_bytes: 4096,
        ..Default::default()
    });
    assert!(oom.is_err());

    // Huge grid dimension overflow rejected cleanly
    let huge = QmorphEngine::new(EngineConfig {
        grid_nx: 10000,
        grid_ny: 10000,
        grid_nz: 10000,
        ..Default::default()
    });
    assert!(huge.is_err());

    // C-ABI guards
    unsafe {
        let mut cfg = std::mem::zeroed::<QmorphConfigC>();
        qmorph_default_config(&mut cfg);
        cfg.memory_budget_bytes = 2048;
        let mut h: *mut QmorphHandle = std::ptr::null_mut();
        assert_eq!(qmorph_init(&cfg, &mut h), QM_ERR_OUT_OF_MEMORY);
        assert!(h.is_null());

        qmorph_default_config(&mut cfg);
        cfg.grid_nx = 8;
        cfg.grid_ny = 8;
        cfg.grid_nz = 8;
        cfg.initial_population = 16;
        cfg.max_population = 64;
        assert_eq!(qmorph_init(&cfg, &mut h), QM_OK);
        // Excessive ticks rejected
        assert_eq!(qmorph_step(h, 2_000_000), QM_ERR_INVALID_ARG);
        // NaN field rejected
        assert_eq!(qmorph_set_field(h, 0, f32::NAN, 0.5, 0.5, 0.5), QM_ERR_INVALID_ARG);
        qmorph_destroy(h);
    }
}

#[test]
fn stress_repeated_init_destroy_and_concurrent_handles() {
    // 25 repeated init/step/destroy cycles
    for cycle in 0..25u64 {
        unsafe {
            let mut cfg = std::mem::zeroed::<QmorphConfigC>();
            qmorph_default_config(&mut cfg);
            cfg.seed = 1000 + cycle;
            cfg.grid_nx = 8;
            cfg.grid_ny = 8;
            cfg.grid_nz = 8;
            cfg.initial_population = 16;
            cfg.max_population = 64;
            let mut h: *mut QmorphHandle = std::ptr::null_mut();
            assert_eq!(qmorph_init(&cfg, &mut h), QM_OK);
            assert_eq!(qmorph_step(h, 4), QM_OK);
            qmorph_destroy(h);
        }
    }

    // 4 concurrent OS threads running independent C-ABI engine handles + GLB export
    let mut threads = Vec::new();
    for tid in 0..4u64 {
        threads.push(std::thread::spawn(move || unsafe {
            let mut cfg = std::mem::zeroed::<QmorphConfigC>();
            qmorph_default_config(&mut cfg);
            cfg.seed = 9000 + tid;
            cfg.grid_nx = 8;
            cfg.grid_ny = 8;
            cfg.grid_nz = 8;
            cfg.initial_population = 24;
            cfg.max_population = 96;
            let mut h: *mut QmorphHandle = std::ptr::null_mut();
            assert_eq!(qmorph_init(&cfg, &mut h), QM_OK);
            assert_eq!(qmorph_step(h, 25), QM_OK);
            let mut tel = QmorphTelemetryC::default();
            assert_eq!(qmorph_get_telemetry(h, &mut tel), QM_OK);
            assert_eq!(tel.tick, 25);
            assert!(tel.mean_atp.is_finite() && tel.cfl_number.is_finite());

            let mut mb = QmorphMeshBufferC {
                data: std::ptr::null_mut(),
                len: 0,
                vertex_count: 0,
                triangle_count: 0,
                is_watertight: 0,
            };
            assert_eq!(qmorph_export_mesh(h, 14, 0, &mut mb), QM_OK);
            let slice = std::slice::from_raw_parts(mb.data, mb.len);
            validate_glb_bytes(slice).unwrap();
            assert_eq!(mb.is_watertight, 1);
            qmorph_free_mesh(&mut mb);
            qmorph_destroy(h);
        }));
    }
    for t in threads {
        t.join().expect("concurrent engine thread panicked");
    }
}

#[test]
fn stress_sustained_300_ticks_high_mutation_and_dense_population() {
    let mut eng = QmorphEngine::new(EngineConfig {
        seed: 77777,
        grid_nx: 12,
        grid_ny: 12,
        grid_nz: 12,
        initial_population: 128,
        max_population: 256,
        num_qubits: 64,
        base_mutation_rate: 0.08,
        operator_interval: 50, // tests deterministic fallback operator under sustained load
        ..Default::default()
    })
    .unwrap();

    let init_peak = eng.telemetry.peak_memory_bytes;
    let tel = eng.step(300).unwrap();

    assert_eq!(tel.tick, 300);
    assert!(tel.mean_atp.is_finite() && tel.mean_shear.is_finite() && tel.cfl_number.is_finite());
    assert!(tel.max_divergence < 0.05, "sustained divergence drift: {}", tel.max_divergence);
    // Tracked arena memory must remain strictly flat (zero arena leak!)
    assert_eq!(tel.peak_memory_bytes, init_peak, "arena memory grew during sustained ticks");
    assert!(tel.operator_calls >= 6);
    assert_eq!(tel.operator_rejections, 0);

    // Watertight mesh still extracts cleanly after 300 ticks
    let (glb, rep) = eng.export_mesh_bytes(16, 0).unwrap();
    assert!(rep.is_valid && rep.is_watertight);
    validate_glb_bytes(&glb).unwrap();
}


#[test]
fn operator_adversarial_shell_injection_and_raw_bytes_rejected() {
    let mut disp = qmorph::operator::BinaryDispatcher::new(qmorph::operator::NeedleRuntime::unloaded());
    let payloads = [
        r#"{"name":"exec_bin","arguments":{"kernel_id":"$(rm -rf /)","intensity":0.5}}"#,
        r#"{"name":"exec_bin","arguments":{"kernel_id":"\x90\x90\x0f\x05\xc3","intensity":0.5}}"#,
        r#"{"name":"exec_bin","arguments":{"kernel_id":"../etc/passwd","intensity":0.5}}"#,
        r#"{"name":"system","arguments":{"cmd":"whoami"}}"#,
        r#"{"name":"emit_mesh","arguments":{"resolution":24,"format":"exe;calc"}}"#,
        r#"{"name":"patch_dna","arguments":{"target_group":"all;DROP TABLE","gene_idx":0,"delta":0.1}}"#,
    ];
    for p in payloads {
        assert!(disp.validate_raw_output(p).is_err(), "adversarial payload was NOT rejected: {}", p);
    }
    assert_eq!(disp.metrics.accepted_actions, 0);
    assert_eq!(disp.metrics.rejected_calls, payloads.len() as u64);
}

#[test]
fn operator_adversarial_nan_inf_out_of_range_args_rejected() {
    let mut disp = qmorph::operator::BinaryDispatcher::new(qmorph::operator::NeedleRuntime::unloaded());
    let bad = [
        r#"{"name":"exec_bin","arguments":{"kernel_id":"advect_fast","intensity":1.5}}"#,
        r#"{"name":"exec_bin","arguments":{"kernel_id":"advect_fast","intensity":-0.1}}"#,
        r#"{"name":"patch_dna","arguments":{"target_group":"all","gene_idx":99,"delta":0.1}}"#,
        r#"{"name":"patch_dna","arguments":{"target_group":"all","gene_idx":0,"delta":5.0}}"#,
        r#"{"name":"set_field","arguments":{"field":9,"x":0.5,"y":0.5,"z":0.5,"val":0.5}}"#,
        r#"{"name":"set_field","arguments":{"field":0,"x":1.5,"y":0.5,"z":0.5,"val":0.5}}"#,
        r#"{"name":"step","arguments":{"ticks":0,"mut":0.05}}"#,
        r#"{"name":"step","arguments":{"ticks":999999,"mut":0.05}}"#,
        r#"{"name":"step","arguments":{"ticks":100,"mut":0.99}}"#,
        r#"{"name":"emit_mesh","arguments":{"resolution":256,"format":"glb"}}"#,
    ];
    for p in bad {
        assert!(disp.validate_raw_output(p).is_err(), "out-of-range payload accepted: {}", p);
    }
}

#[test]
fn operator_adversarial_unknown_tools_and_malformed_json_rejected() {
    let mut disp = qmorph::operator::BinaryDispatcher::new(qmorph::operator::NeedleRuntime::unloaded());
    for p in [
        "{not valid json",
        "[]",
        r#"{"function_calls":"not_an_array"}"#,
        r#"{"foo":"bar"}"#,
        r#"{"name":"exec_bin"}"#,
    ] {
        assert!(disp.validate_raw_output(p).is_err());
    }
}

#[test]
fn operator_execution_budget_enforced_and_window_reset() {
    let mut disp = qmorph::operator::BinaryDispatcher::new(qmorph::operator::NeedleRuntime::unloaded());
    disp.max_actions_per_window = 3;
    let ok_call = r#"{"name":"step","arguments":{"ticks":10,"mut":0.02}}"#;
    for _ in 0..3 {
        assert!(disp.validate_raw_output(ok_call).is_ok());
    }
    assert!(disp.validate_raw_output(ok_call).is_err());
    assert_eq!(disp.metrics.budget_exhausted, 1);
    disp.reset_window_budget();
    assert!(disp.validate_raw_output(ok_call).is_ok());
}

#[test]
fn operator_telemetry_sanity_gate_abstains_on_corrupt_and_conflict() {
    use qmorph::operator::{BinaryDispatcher, NeedleRuntime, OperatorAction};
    let mut disp = BinaryDispatcher::new(NeedleRuntime::unloaded());
    assert_eq!(disp.decide(10, f32::NAN, 0.2, 50, 0.1, 0.5, "SURVIVE"), vec![OperatorAction::Abstain]);
    assert_eq!(disp.decide(10, 0.5, 0.2, 0, 0.1, 0.5, "SURVIVE"), vec![OperatorAction::Abstain]);
    assert_eq!(disp.decide(10, 0.5, 0.2, 50, -0.5, 0.5, "STABILIZE"), vec![OperatorAction::Abstain]);
    assert_eq!(disp.decide(10, 0.1, 1.2, 4, 1.3, 0.1, "CONFLICT_EMIT_AND_FREEZE"), vec![OperatorAction::Abstain]);
    assert_eq!(disp.decide(10, 0.7, 0.2, 80, 0.1, 0.7, "MONITOR_ONLY"), vec![OperatorAction::Abstain]);
}

#[test]
fn operator_calibrated_confidence_scores_aligned_vs_misaligned() {
    use qmorph::operator::{BinaryDispatcher, OperatorAction};
    let aligned = BinaryDispatcher::calibrated_confidence(
        None,
        &OperatorAction::SetField { field: 0, x: 0.5, y: 0.5, z: 0.5, val: 0.8 },
        0.10, 0.2, 80, 0.1, 0.6, "SURVIVE",
    );
    let misaligned = BinaryDispatcher::calibrated_confidence(
        None,
        &OperatorAction::EmitMesh { resolution: 24, format: 0 },
        0.10, 0.2, 5, 0.1, 0.6, "SURVIVE",
    );
    assert!(aligned > 0.9);
    assert!(misaligned < 0.35);
}

#[test]
fn engine_deterministic_snapshot_replay_100_ticks_exact() {
    let cfg = EngineConfig {
        seed: 0xFACE_B00C,
        grid_nx: 8,
        grid_ny: 8,
        grid_nz: 8,
        initial_population: 24,
        max_population: 96,
        num_qubits: 32,
        operator_interval: 0,
        ..Default::default()
    };
    let mut e1 = QmorphEngine::new(cfg.clone()).unwrap();
    e1.step(40).unwrap();
    let snap = e1.snapshot();
    let t1 = e1.step(60).unwrap();

    let mut e2 = QmorphEngine::from_snapshot(snap).unwrap();
    let t2 = e2.step(60).unwrap();
    assert_eq!(t1.tick, t2.tick);
    assert_eq!(t1.population, t2.population);
    assert_eq!(t1.mean_atp.to_bits(), t2.mean_atp.to_bits());
    assert_eq!(t1.mean_shear.to_bits(), t2.mean_shear.to_bits());
    assert_eq!(t1.entanglement_entropy.to_bits(), t2.entanglement_entropy.to_bits());
}

#[test]
fn engine_long_running_1500_ticks_zero_memory_leak_and_finite() {
    let mut eng = QmorphEngine::new(EngineConfig {
        seed: 1500,
        grid_nx: 8,
        grid_ny: 8,
        grid_nz: 8,
        initial_population: 32,
        max_population: 128,
        num_qubits: 32,
        operator_interval: 100,
        ..Default::default()
    })
    .unwrap();
    let init_peak = eng.telemetry.peak_memory_bytes;
    let tel = eng.step(1500).unwrap();
    assert_eq!(tel.tick, 1500);
    assert_eq!(tel.peak_memory_bytes, init_peak, "arena memory grew during 1,500-tick run");
    assert!(tel.mean_atp.is_finite() && tel.cfl_number.is_finite() && tel.max_divergence < 0.05);
    assert!(tel.entanglement_entropy >= 15.0);
}

#[test]
fn c_abi_null_pointer_and_invalid_enum_fuzzing_safe() {
    use qmorph::error::QM_ERR_NULL_PTR;
    unsafe {
        assert_eq!(qmorph_init(std::ptr::null(), std::ptr::null_mut()), QM_ERR_NULL_PTR);
        assert_eq!(qmorph_step(std::ptr::null_mut(), 1), QM_ERR_NULL_PTR);
        assert_eq!(qmorph_set_field(std::ptr::null_mut(), 0, 0.5, 0.5, 0.5, 0.5), QM_ERR_NULL_PTR);
        assert_eq!(qmorph_patch_dna(std::ptr::null_mut(), std::ptr::null()), QM_ERR_NULL_PTR);
        assert_eq!(qmorph_get_telemetry(std::ptr::null(), std::ptr::null_mut()), QM_ERR_NULL_PTR);
        assert_eq!(qmorph_export_mesh(std::ptr::null_mut(), 16, 0, std::ptr::null_mut()), QM_ERR_NULL_PTR);
        qmorph_destroy(std::ptr::null_mut());
    }
}

#[test]
fn c_abi_patch_dna_and_set_field_bounds_enforced() {
    unsafe {
        let mut cfg = std::mem::zeroed::<QmorphConfigC>();
        qmorph_default_config(&mut cfg);
        cfg.grid_nx = 8; cfg.grid_ny = 8; cfg.grid_nz = 8;
        cfg.initial_population = 16; cfg.max_population = 64;
        let mut h: *mut QmorphHandle = std::ptr::null_mut();
        assert_eq!(qmorph_init(&cfg, &mut h), QM_OK);
        assert_eq!(qmorph_set_field(h, 99, 0.5, 0.5, 0.5, 0.5), QM_ERR_INVALID_ARG);
        assert_eq!(qmorph_set_field(h, 0, 0.5, 0.5, 0.5, f32::INFINITY), QM_ERR_INVALID_ARG);
        let bad_gene = QmorphDnaPatchC { target_group: 0, gene_index: 99, delta: 0.1 };
        let nan_delta = QmorphDnaPatchC { target_group: 0, gene_index: 2, delta: f32::NAN };
        let good_patch = QmorphDnaPatchC { target_group: 0, gene_index: 3, delta: 0.25 };
        assert_eq!(qmorph_patch_dna(h, &bad_gene), QM_ERR_INVALID_ARG);
        assert_eq!(qmorph_patch_dna(h, &nan_delta), QM_ERR_INVALID_ARG);
        assert_eq!(qmorph_patch_dna(h, &good_patch), QM_OK);
        qmorph_destroy(h);
    }
}

#[test]
fn memory_tracker_enforces_hard_budget_across_double_buffers() {
    let tracker = qmorph::memory::MemoryTracker::new(8192);
    let b1 = qmorph::memory::DoubleBuffer::<f32>::new_zeroed(512, Some(tracker.clone()));
    assert!(b1.is_ok()); // 2 * 512 * 4 = 4096 bytes <= 8192
    let b2 = qmorph::memory::DoubleBuffer::<f32>::new_zeroed(1024, Some(tracker.clone()));
    assert!(b2.is_err()); // would exceed 8192 budget
}

#[test]
fn engine_config_validation_rejects_bad_dt_and_grid_and_clamps_qubits() {
    assert!(QmorphEngine::new(EngineConfig { dt: 0.0, ..Default::default() }).is_err());
    assert!(QmorphEngine::new(EngineConfig { dt: -0.05, ..Default::default() }).is_err());
    assert!(QmorphEngine::new(EngineConfig { dt: f32::NAN, ..Default::default() }).is_err());
    assert!(QmorphEngine::new(EngineConfig { grid_nx: 2, ..Default::default() }).is_err());
    // Out-of-range num_qubits safely clamps into [4, 256]
    let e = QmorphEngine::new(EngineConfig { num_qubits: 0, grid_nx: 8, grid_ny: 8, grid_nz: 8, initial_population: 8, max_population: 16, ..Default::default() }).unwrap();
    assert_eq!(e.stabilizer.num_qubits(), 4);
}

proptest::proptest! {
    #[test]
    fn proptest_fuzz_operator_json_dispatcher_never_panics(s in "\\PC{0,256}") {
        let mut disp = qmorph::operator::BinaryDispatcher::new(qmorph::operator::NeedleRuntime::unloaded());
        let _ = disp.validate_raw_output(&s);
    }

    #[test]
    fn proptest_fuzz_glb_validator_never_panics(bytes in proptest::collection::vec(proptest::prelude::any::<u8>(), 0..256)) {
        let _ = validate_glb_bytes(&bytes);
    }
}
