//! Comprehensive Numerical Reliability, Stability, Replay Determinism & Boundary Validation Tests.

use qmorph::biology::REPRODUCTIVE_ISOLATION_BITS;
use qmorph::compiler::{Interpreter, JitEngine};
use qmorph::engine::{EngineConfig, QmorphEngine};
use qmorph::gpu::GpuContext;
use qmorph::platform::SimdBackend;
use qmorph::quantum::{Complex64, StateVector};
use qmorph::science::{BoundaryCondition, FieldKind, FluidBoundary, FluidGrid3D, PbdSystem, ScalarFieldGrid};

#[test]
fn numerical_nan_inf_and_invalid_domain_inputs_rejected_across_subsystems() {
    // 1. Engine config validation
    assert!(QmorphEngine::new(EngineConfig { dt: 0.0, ..Default::default() }).is_err());
    assert!(QmorphEngine::new(EngineConfig { dt: -0.05, ..Default::default() }).is_err());
    assert!(QmorphEngine::new(EngineConfig { dt: f32::NAN, ..Default::default() }).is_err());
    assert!(QmorphEngine::new(EngineConfig { dt: f32::INFINITY, ..Default::default() }).is_err());

    // 2. Quantum statevector non-unitary & non-finite rejection
    let mut sv = StateVector::new(2).unwrap();
    let non_unitary = [[Complex64::new(2.0, 0.0), Complex64::ZERO], [Complex64::ZERO, Complex64::ONE]];
    assert!(sv.apply_unitary_checked(0, non_unitary, 1e-10).is_err());
    assert!(sv.rx(0, f64::NAN).is_err());
    assert!(sv.ry(0, f64::INFINITY).is_err());
    assert!(sv.rz(0, f64::NEG_INFINITY).is_err());

    // 3. Fluid & PDE NaN / invalid parameter rejection
    assert!(FluidGrid3D::new(8, 8, 8, f32::NAN, 0.05, FluidBoundary::NoSlip, None).is_err());
    let mut fluid = FluidGrid3D::new(8, 8, 8, 1.0, 0.05, FluidBoundary::NoSlip, None).unwrap();
    assert!(fluid.step(f32::INFINITY, 10).is_err());
    assert!(fluid.step(-0.01, 10).is_err());

    let mut fields = ScalarFieldGrid::new(8, 8, 8, 1.0, None).unwrap();
    assert!(fields.deposit_normalized(FieldKind::Nutrient, f32::NAN, 0.5, 0.5, 1.0).is_err());
    assert!(fields.deposit_normalized(FieldKind::Nutrient, 0.5, 0.5, 0.5, f32::INFINITY).is_err());

    // 4. PBD invalid dt / capacity rejection
    let mut pbd = PbdSystem::new(8, [8.0, 8.0, 8.0], 1.0, None).unwrap();
    assert!(pbd.step(0.0, 2, None, SimdBackend::Scalar).is_err());
    assert!(pbd.step(f32::NAN, 2, None, SimdBackend::Scalar).is_err());
}

#[test]
fn multi_seed_determinism_and_snapshot_replay_bitwise_exact() {
    for &seed in &[101u64, 2026u64, 999999u64] {
        let cfg = EngineConfig {
            seed,
            grid_nx: 10,
            grid_ny: 10,
            grid_nz: 10,
            initial_population: 32,
            max_population: 96,
            num_qubits: 32,
            operator_interval: 0,
            dt: 0.05,
            base_mutation_rate: 0.02,
            ..Default::default()
        };

        let mut e1 = QmorphEngine::new(cfg.clone()).unwrap();
        let mut e2 = QmorphEngine::new(cfg).unwrap();

        e1.step(20).unwrap();
        e2.step(20).unwrap();

        // Snapshot e1 at tick 20, serialize to JSON, deserialize, and advance both 20 more ticks
        let bytes = e1.save_state_json().unwrap();
        let mut e_replayed = QmorphEngine::load_state_json(&bytes).unwrap();

        let t1 = e1.step(20).unwrap();
        let t2 = e2.step(20).unwrap();
        let tr = e_replayed.step(20).unwrap();

        assert_eq!(t1.population, t2.population);
        assert_eq!(t1.population, tr.population);
        assert_eq!(t1.total_divisions, tr.total_divisions);
        assert_eq!(t1.total_deaths, tr.total_deaths);
        assert_eq!(t1.total_atp.to_bits(), t2.total_atp.to_bits());
        assert_eq!(
            e1.population.total_atp().to_bits(),
            e_replayed.population.total_atp().to_bits(),
            "Snapshot replay diverged on seed {}",
            seed
        );
    }
}

#[test]
fn long_horizon_200_tick_stability_conservation_and_bounded_drift() {
    let mut eng = QmorphEngine::new(EngineConfig {
        seed: 424242,
        grid_nx: 12,
        grid_ny: 12,
        grid_nz: 12,
        initial_population: 96,
        max_population: 256,
        num_qubits: 64,
        operator_interval: 0,
        dt: 0.05,
        base_mutation_rate: 0.02,
        ..Default::default()
    })
    .unwrap();

    for t in 1..=200 {
        if t % 5 == 0 {
            eng.set_field(0, 0.3, 0.4, 0.5, 1.2).unwrap();
            eng.set_field(0, 0.7, 0.6, 0.5, 1.2).unwrap();
        }
        let tel = eng.step(1).unwrap();
        assert!(tel.mean_atp.is_finite() && tel.mean_atp >= 0.0);
        assert!(tel.max_divergence.is_finite() && tel.max_divergence < 0.25);
        assert!(tel.cfl_number.is_finite() && tel.cfl_number < 2.0);
        assert!(tel.entanglement_entropy.is_finite() && (tel.entanglement_entropy - 32.0).abs() < 1e-4);
    }

    // Exact f64 ATP conservation over 200 full coupled ticks
    let live = eng.population.total_atp();
    let expected = eng.population.ledger.expected_live_atp();
    let err = (live - expected).abs();
    assert!(
        err < 1e-9,
        "200-tick ATP conservation drift exceeded 1e-9: live={} expected={} err={:.3e}",
        live,
        expected,
        err
    );

    // Every scalar field voxel and particle coordinate must remain strictly finite
    assert!(eng.fields.nutrient.front().iter().all(|v| v.is_finite() && *v >= 0.0));
    assert!(eng.fields.gs_u.front().iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    assert!(eng.fields.gs_v.front().iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    for i in 0..eng.pbd.count {
        assert!(eng.pbd.x[i].is_finite() && eng.pbd.y[i].is_finite() && eng.pbd.z[i].is_finite());
    }

    // Speciation analyzer runs cleanly on evolved population
    let spec = eng.population.analyze_speciation(REPRODUCTIVE_ISOLATION_BITS);
    assert!(spec.population == eng.population.cells.len());
    assert!(spec.fst_fixation_index.is_finite() && (0.0..=1.0).contains(&spec.fst_fixation_index));
}

#[test]
fn jit_scalar_batch_and_interpreter_numerical_equivalence_across_edge_values() {
    let src = r#"
        fn stress_kernel(a, b, c, d) {
            let x = a * b + c;
            let y = sqrt(abs(x) + 1e-6) / (abs(d) + 1.0);
            let z = max(min(y - a * 0.25, 50.0), -50.0);
            return z * z + abs(b - c);
        }
    "#;
    let mut jit = JitEngine::new();
    let k = jit.compile_kernel(src).unwrap();

    let inputs = [-1e4, -10.5, -1.0, -1e-6, 0.0, 1e-6, 0.5, 3.141592653589793, 1e4, 42.0, -0.125, 7.77];
    let extra = [1.25, -0.75, 2.5];
    let mut batch_out = vec![0.0f64; inputs.len()];
    k.call_batch(&inputs, &mut batch_out, extra);

    for (i, &a) in inputs.iter().enumerate() {
        let r_interp = Interpreter::eval(&k.ssa, [a, extra[0], extra[1], extra[2]]);
        let r_scalar = k.call(a, extra[0], extra[1], extra[2]);
        let r_batch = batch_out[i];
        let scale = r_interp.abs().max(1.0);
        assert!(
            (r_scalar - r_interp).abs() / scale < 1e-12,
            "JIT scalar mismatch at {}: {} vs {}",
            a,
            r_scalar,
            r_interp
        );
        assert!(
            (r_batch - r_interp).abs() / scale < 1e-12,
            "JIT batch mismatch at {}: {} vs {}",
            a,
            r_batch,
            r_interp
        );
    }
}

#[test]
fn optional_gpu_cpu_diffusion_and_gray_scott_parity_within_float32_tolerance() {
    let Some(ctx) = GpuContext::global() else {
        return; // Pure CPU environment — optional GPU parity skipped gracefully
    };
    let n = 16usize;
    let mut g = ScalarFieldGrid::new(n, n, n, 1.0, None).unwrap();
    g.deposit_normalized(FieldKind::Heat, 0.5, 0.5, 0.5, 2.0).unwrap();
    let h0 = g.heat.front().to_vec();
    for _ in 0..8 {
        ScalarFieldGrid::step_diffusion_field(
            &mut g.heat,
            n,
            n,
            n,
            1.0,
            0.12,
            0.5,
            BoundaryCondition::Neumann,
            SimdBackend::Avx2Fma,
        )
        .unwrap();
    }
    let (gh, _) = ctx
        .diffuse_3d(&h0, n, n, n, 0.12 * 0.5, 8, BoundaryCondition::Neumann)
        .unwrap();
    let max_diff = g
        .heat
        .front()
        .iter()
        .zip(gh.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-5, "CPU vs Vulkan GPU diffusion parity exceeded 1e-5: {}", max_diff);
}
