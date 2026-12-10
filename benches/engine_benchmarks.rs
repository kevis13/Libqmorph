use criterion::{black_box, criterion_group, criterion_main, Criterion};
use qmorph::compiler::{Interpreter, JitEngine};
use qmorph::engine::{EngineConfig, QmorphEngine};
use qmorph::geometry::{extract_dual_contouring, MorphogeneticTree};
use qmorph::platform::{HardwareCapabilities, SimdBackend};
use qmorph::quantum::StabilizerTableau;
use qmorph::rng::DeterministicRng;
use qmorph::science::{BoundaryCondition, FluidBoundary, FluidGrid3D, ScalarFieldGrid};

fn bench_quantum_stabilizer(c: &mut Criterion) {
    c.bench_function("quantum_stabilizer_128q_128_gates", |b| {
        b.iter(|| {
            let mut tab = StabilizerTableau::new(128).unwrap();
            for q in (0..128).step_by(2) {
                tab.h(q).unwrap();
                tab.cnot(q, q + 1).unwrap();
            }
            let mut rng = DeterministicRng::from_seed(1);
            black_box(tab.measure_z(0, &mut rng).unwrap())
        });
    });
}

fn bench_jit_vs_interpreter(c: &mut Criterion) {
    let src = r#"
        fn bench_k(a, b, c, d) {
            let s = a * b + c;
            let r = repeat(256, s, 0.995, 0.01);
            return sqrt(abs(r) + 1.0) + d;
        }
    "#;
    let mut jit = JitEngine::new();
    let kernel = jit.compile_kernel(src).unwrap();

    c.bench_function("jit_native_x86_64_256_iter", |b| {
        b.iter(|| black_box(kernel.call(black_box(1.5), black_box(2.2), black_box(0.7), black_box(0.3))))
    });

    c.bench_function("ssa_interpreter_256_iter", |b| {
        b.iter(|| {
            black_box(Interpreter::eval(
                &kernel.ssa,
                [black_box(1.5), black_box(2.2), black_box(0.7), black_box(0.3)],
            ))
        })
    });

    // Straight-line multi-op physics expression (highlights JIT elimination of interpreter dispatch + Vec alloc)
    let expr_src = r#"
        fn flux_expr(a, b, c, d) {
            let t1 = a * b + c;
            let t2 = t1 * d - a;
            let t3 = abs(t2) + sqrt(abs(t1) + 1.0);
            let t4 = (t3 * 0.75 + b * c) / (abs(d) + 1.5);
            let t5 = max(min(t4 * t1 - t2 * 0.25, 100.0), -100.0);
            let t6 = t5 * a + t4 * b - t3 * c + t2 * d;
            return sqrt(abs(t6) + 1.0) + t5 * 0.125;
        }
    "#;
    let expr_k = jit.compile_kernel(expr_src).unwrap();
    c.bench_function("jit_native_x86_64_straight_line_expr", |b| {
        b.iter(|| black_box(expr_k.call(black_box(1.5), black_box(2.2), black_box(0.7), black_box(0.3))))
    });
    c.bench_function("ssa_interpreter_straight_line_expr", |b| {
        b.iter(|| {
            black_box(Interpreter::eval(
                &expr_k.ssa,
                [black_box(1.5), black_box(2.2), black_box(0.7), black_box(0.3)],
            ))
        })
    });
}

fn bench_simd_vs_scalar_diffusion(c: &mut Criterion) {
    let caps = HardwareCapabilities::detect();
    let mut g_scalar = ScalarFieldGrid::new(24, 24, 24, 1.0, None).unwrap();
    let mut g_simd = ScalarFieldGrid::new(24, 24, 24, 1.0, None).unwrap();

    c.bench_function("pde_3d_diffusion_24cubed_scalar", |b| {
        b.iter(|| {
            ScalarFieldGrid::step_diffusion_field(
                &mut g_scalar.heat,
                24,
                24,
                24,
                1.0,
                0.12,
                0.05,
                BoundaryCondition::Neumann,
                SimdBackend::Scalar,
            )
            .unwrap();
        });
    });

    if caps.simd_backend == SimdBackend::Avx2Fma {
        c.bench_function("pde_3d_diffusion_24cubed_avx2_fma", |b| {
            b.iter(|| {
                ScalarFieldGrid::step_diffusion_field(
                    &mut g_simd.heat,
                    24,
                    24,
                    24,
                    1.0,
                    0.12,
                    0.05,
                    BoundaryCondition::Neumann,
                    SimdBackend::Avx2Fma,
                )
                .unwrap();
            });
        });
    }
}

fn bench_fluid_and_geometry(c: &mut Criterion) {
    let mut fluid = FluidGrid3D::new(12, 12, 12, 1.0, 0.05, FluidBoundary::DrivenLid { lid_ux: 0.5 }, None).unwrap();
    c.bench_function("navier_stokes_12cubed_step", |b| {
        b.iter(|| black_box(fluid.step(0.05, 10).unwrap()));
    });

    let mut tree = MorphogeneticTree::generate_lsystem([0.0, 0.0, 0.0], 3, 1.2, 0.3, 0.5);
    tree.propagate_mechanical_stress([1.0, -0.5, 0.2]);
    tree.apply_load_bearing_growth(0.2);
    let scene = tree.to_sdf_scene(0.25);

    c.bench_function("geometry_dual_contouring_18cubed", |b| {
        b.iter(|| black_box(extract_dual_contouring(&scene, 18).unwrap()));
    });
}

fn bench_full_engine_tick(c: &mut Criterion) {
    let mut eng = QmorphEngine::new(EngineConfig {
        grid_nx: 12,
        grid_ny: 12,
        grid_nz: 12,
        initial_population: 64,
        max_population: 256,
        num_qubits: 64,
        operator_interval: 0,
        ..Default::default()
    })
    .unwrap();

    c.bench_function("full_engine_tick_12cubed_64cells_64q", |b| {
        b.iter(|| black_box(eng.step(1).unwrap()));
    });
}

criterion_group!(
    benches,
    bench_quantum_stabilizer,
    bench_jit_vs_interpreter,
    bench_simd_vs_scalar_diffusion,
    bench_fluid_and_geometry,
    bench_full_engine_tick
);
criterion_main!(benches);
