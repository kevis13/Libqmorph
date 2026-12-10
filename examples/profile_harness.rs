//! Reproducible profiling and allocation-counting harness for libqmorph.
//! Measures exact heap allocations per tick, median/p95 latency, throughput, and peak memory
//! across every individual subsystem and the unified 11-step engine loop.

use qmorph::biology::BioPopulation;
use qmorph::compiler::{Interpreter, JitEngine};
use qmorph::engine::{EngineConfig, QmorphEngine};
use qmorph::geometry::{extract_dual_contouring, MorphogeneticTree};
use qmorph::platform::{HardwareCapabilities, SimdBackend};
use qmorph::quantum::StabilizerTableau;
use qmorph::rng::DeterministicRng;
use qmorph::science::{BoundaryCondition, FluidBoundary, FluidGrid3D, PbdSystem, ScalarFieldGrid};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

struct CountingAlloc;

static ALLOC_COUNT: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);
static LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = System.alloc(layout);
        if !p.is_null() {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
            let cur = LIVE_BYTES.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            let mut pk = PEAK_BYTES.load(Ordering::Relaxed);
            while cur > pk {
                match PEAK_BYTES.compare_exchange_weak(pk, cur, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => break,
                    Err(v) => pk = v,
                }
            }
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout);
        LIVE_BYTES.fetch_sub(layout.size(), Ordering::Relaxed);
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn reset_alloc_counters() {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
}

fn snap_allocs() -> (u64, u64) {
    (
        ALLOC_COUNT.load(Ordering::SeqCst),
        ALLOC_BYTES.load(Ordering::SeqCst),
    )
}

fn stats_us(mut times_ns: Vec<u128>) -> (f64, f64, f64) {
    times_ns.sort_unstable();
    let n = times_ns.len();
    let med = times_ns[n / 2] as f64 / 1000.0;
    let p95 = times_ns[(n * 95 / 100).min(n - 1)] as f64 / 1000.0;
    let mean = (times_ns.iter().sum::<u128>() as f64 / n as f64) / 1000.0;
    (med, p95, mean)
}

fn main() {
    let caps = HardwareCapabilities::detect();
    println!("=== LIBQMORPH PROFILE HARNESS ===");
    println!(
        "Host: {} {} | SIMD: {:?} | Cores: {} | AVX512: {}",
        caps.arch, caps.os, caps.simd_backend, caps.logical_cores, caps.has_avx512f
    );

    // 1. Quantum 128-qubit Stabilizer (128 Clifford gates + measurement + entanglement)
    {
        let mut times = Vec::with_capacity(50);
        for _ in 0..5 {
            let mut tab = StabilizerTableau::new(128).unwrap();
            for q in (0..128).step_by(2) {
                tab.h(q).unwrap();
                tab.cnot(q, q + 1).unwrap();
            }
        }
        reset_alloc_counters();
        let mut rng = DeterministicRng::from_seed(1);
        let evens: Vec<usize> = (0..128).step_by(2).collect();
        for _ in 0..50 {
            let t0 = Instant::now();
            let mut tab = StabilizerTableau::new(128).unwrap();
            for q in (0..128).step_by(2) {
                tab.h(q).unwrap();
                tab.cnot(q, q + 1).unwrap();
            }
            let _ = tab.bipartite_entanglement_entropy(&evens).unwrap();
            let _ = tab.measure_z(0, &mut rng).unwrap();
            times.push(t0.elapsed().as_nanos());
        }
        let (ac, ab) = snap_allocs();
        let (med, p95, _) = stats_us(times);
        println!(
            "[QUANTUM 128q+Ent+Meas] median={:.2} us | p95={:.2} us | allocs/op={:.1} ({:.1} KB/op)",
            med,
            p95,
            ac as f64 / 50.0,
            ab as f64 / (50.0 * 1024.0)
        );
    }

    // 2. JIT Compile, Cached JIT, JIT Exec vs Interpreter Exec
    {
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
        let mut compile_times = Vec::with_capacity(40);
        for _ in 0..40 {
            let mut jit = JitEngine::new();
            let t0 = Instant::now();
            let _ = jit.compile_kernel(expr_src).unwrap();
            compile_times.push(t0.elapsed().as_nanos());
        }
        let (c_med, c_p95, _) = stats_us(compile_times);

        let mut jit = JitEngine::new();
        let k = jit.compile_kernel(expr_src).unwrap();
        let mut cache_times = Vec::with_capacity(200);
        for _ in 0..200 {
            let t0 = Instant::now();
            let _ = jit.compile_kernel(expr_src).unwrap();
            cache_times.push(t0.elapsed().as_nanos());
        }
        let (ch_med, ch_p95, _) = stats_us(cache_times);

        let iters = 500_000usize;
        let mut acc_j = 0.0f64;
        let t0 = Instant::now();
        for i in 0..iters {
            let x = 1.0 + (i & 255) as f64 * 0.01;
            acc_j += k.call(x, 2.2, 0.7, 0.3);
        }
        let jit_ns = t0.elapsed().as_nanos() as f64 / iters as f64;

        let mut acc_i = 0.0f64;
        reset_alloc_counters();
        let t1 = Instant::now();
        for i in 0..iters {
            let x = 1.0 + (i & 255) as f64 * 0.01;
            acc_i += Interpreter::eval(&k.ssa, [x, 2.2, 0.7, 0.3]);
        }
        let interp_ns = t1.elapsed().as_nanos() as f64 / iters as f64;
        let (i_ac, _) = snap_allocs();
        assert!((acc_j - acc_i).abs() < 1e-6);

        // 4-wide AVX2+FMA packed-f64 batch JIT benchmark (compiling batch variant separately)
        let batch_n = 4096usize;
        let batch_in: Vec<f64> = (0..batch_n).map(|i| 1.0 + (i & 255) as f64 * 0.01).collect();
        let mut batch_out = vec![0.0f64; batch_n];
        let t_bc = Instant::now();
        k.call_batch(&batch_in, &mut batch_out, [2.2, 0.7, 0.3]);
        let batch_first_us = t_bc.elapsed().as_secs_f64() * 1e6;

        let batch_reps = 200usize;
        let t_b = Instant::now();
        for _ in 0..batch_reps {
            k.call_batch(&batch_in, &mut batch_out, [2.2, 0.7, 0.3]);
        }
        let batch_ns = t_b.elapsed().as_nanos() as f64 / (batch_reps * batch_n) as f64;
        let mut max_batch_err = 0.0f64;
        for i in 0..batch_n {
            let r = Interpreter::eval(&k.ssa, [batch_in[i], 2.2, 0.7, 0.3]);
            max_batch_err = max_batch_err.max((batch_out[i] - r).abs());
        }
        assert!(max_batch_err < 1e-11, "batch JIT parity err={}", max_batch_err);

        println!(
            "[JIT] compile_med={:.2} us (p95={:.2} us) | cache_hit_med={:.2} us (p95={:.2} us) | code_bytes={} | jit={:.1} ns vs interp={:.1} ns ({:.2}x) | avx2_batch={:.2} ns/elem ({:.2}x vs interp, first_call={:.1} us, err={:.1e}) | interp_allocs/call={:.2}",
            c_med, c_p95, ch_med, ch_p95, k.code_len(), jit_ns, interp_ns, interp_ns / jit_ns.max(0.1), batch_ns, interp_ns / batch_ns.max(0.05), batch_first_us, max_batch_err, i_ac as f64 / iters as f64
        );
    }

    // 3. PDE 3D Diffusion (24^3) + Gray-Scott (16^3) + Navier-Stokes (16^3)
    {
        let mut fields24 = ScalarFieldGrid::new(24, 24, 24, 1.0, None).unwrap();
        let mut t_s = Vec::with_capacity(40);
        let mut t_v = Vec::with_capacity(40);
        for _ in 0..40 {
            let t0 = Instant::now();
            ScalarFieldGrid::step_diffusion_field(&mut fields24.heat, 24, 24, 24, 1.0, 0.12, 0.05, BoundaryCondition::Neumann, SimdBackend::Scalar).unwrap();
            t_s.push(t0.elapsed().as_nanos());

            let t1 = Instant::now();
            ScalarFieldGrid::step_diffusion_field(&mut fields24.heat, 24, 24, 24, 1.0, 0.12, 0.05, BoundaryCondition::Neumann, caps.simd_backend).unwrap();
            t_v.push(t1.elapsed().as_nanos());
        }
        let (sm, sp, _) = stats_us(t_s);
        let (vm, vp, _) = stats_us(t_v);
        println!("[PDE DIFF 24^3] scalar_med={:.2} us (p95={:.2}) | simd_med={:.2} us (p95={:.2}) | speedup={:.2}x", sm, sp, vm, vp, sm / vm.max(0.01));

        let mut fields16 = ScalarFieldGrid::new(16, 16, 16, 1.0, None).unwrap();
        let mut t_gs = Vec::with_capacity(40);
        for _ in 0..40 {
            let t0 = Instant::now();
            fields16.step_gray_scott(0.16, 0.08, 0.035, 0.065, 0.05, caps.simd_backend).unwrap();
            t_gs.push(t0.elapsed().as_nanos());
        }
        let (gsm, gsp, _) = stats_us(t_gs);
        println!("[PDE GRAY-SCOTT 16^3] median={:.2} us | p95={:.2} us", gsm, gsp);

        let mut fluid16 = FluidGrid3D::new(16, 16, 16, 1.0, 0.05, FluidBoundary::DrivenLid { lid_ux: 0.6 }, None).unwrap();
        fluid16.apply_boundary_conditions();
        for _ in 0..5 { fluid16.step(0.05, 10).unwrap(); }
        reset_alloc_counters();
        let mut t_ns = Vec::with_capacity(30);
        for _ in 0..30 {
            let t0 = Instant::now();
            fluid16.step(0.05, 10).unwrap();
            t_ns.push(t0.elapsed().as_nanos());
        }
        let (ns_ac, _) = snap_allocs();
        let (nsm, nsp, _) = stats_us(t_ns);
        println!(
            "[NAVIER-STOKES 16^3] median={:.2} us | p95={:.2} us | max_div={:.5} | allocs/step={:.1}",
            nsm, nsp, fluid16.diagnostics.max_divergence, ns_ac as f64 / 30.0
        );
    }

    // 4. Bio-VM + PBD (512 cells)
    {
        let mut rng = DeterministicRng::from_seed(42);
        let mut fields = ScalarFieldGrid::new(12, 12, 12, 1.0, None).unwrap();
        let fluid = FluidGrid3D::new(12, 12, 12, 1.0, 0.05, FluidBoundary::NoSlip, None).unwrap();
        let mut pbd = PbdSystem::new(512, [12.0, 12.0, 12.0], 1.0, None).unwrap();
        let mut pop = BioPopulation::new(512, 512, &mut pbd, &mut rng).unwrap();

        for _ in 0..3 {
            let _ = pop.step_vm_and_grn(0.05, &mut fields, &fluid, &mut pbd).unwrap();
            pbd.step(0.05, 3, Some(&fluid), caps.simd_backend).unwrap();
        }
        reset_alloc_counters();
        let mut t_bio = Vec::with_capacity(40);
        let mut t_pbd = Vec::with_capacity(40);
        for _ in 0..40 {
            let t0 = Instant::now();
            let _ = pop.step_vm_and_grn(0.05, &mut fields, &fluid, &mut pbd).unwrap();
            t_bio.push(t0.elapsed().as_nanos());

            let t1 = Instant::now();
            pbd.step(0.05, 3, Some(&fluid), caps.simd_backend).unwrap();
            t_pbd.push(t1.elapsed().as_nanos());
        }
        let (bp_ac, bp_ab) = snap_allocs();
        let (bm, bp, _) = stats_us(t_bio);
        let (pm, pp, _) = stats_us(t_pbd);
        println!(
            "[BIO-VM 512 cells] median={:.2} us (p95={:.2}) | throughput={:.0} cells/ms",
            bm, bp, (pop.len() as f64) / (bm / 1000.0)
        );
        println!(
            "[PBD 512 particles] median={:.2} us (p95={:.2}) | bio+pbd allocs/tick={:.1} ({:.1} KB/tick)",
            pm, pp, bp_ac as f64 / 40.0, bp_ab as f64 / (40.0 * 1024.0)
        );
    }

    // 5. Geometry Dual Contouring (24^3 L-system)
    {
        let mut tree = MorphogeneticTree::generate_lsystem([0.0, 0.0, 0.0], 3, 1.2, 0.3, 0.5);
        tree.propagate_mechanical_stress([1.0, -0.5, 0.2]);
        tree.apply_load_bearing_growth(0.2);
        let scene = tree.to_sdf_scene(0.25);

        let _ = extract_dual_contouring(&scene, 24).unwrap();
        reset_alloc_counters();
        let mut t_geo = Vec::with_capacity(15);
        let mut last_tris = 0usize;
        for _ in 0..15 {
            let t0 = Instant::now();
            let m = extract_dual_contouring(&scene, 24).unwrap();
            last_tris = m.triangle_count();
            t_geo.push(t0.elapsed().as_nanos());
        }
        let (ga, gb) = snap_allocs();
        let (gm, gp, _) = stats_us(t_geo);
        println!(
            "[GEOMETRY DC 24^3] median={:.2} ms | p95={:.2} ms | tris={} | allocs/extract={:.1} ({:.1} KB)",
            gm / 1000.0, gp / 1000.0, last_tris, ga as f64 / 15.0, gb as f64 / (15.0 * 1024.0)
        );
    }

    // 6. Full Unified Engine Tick (12^3, 64 cells, 64 qubits) + Exact Allocations/Tick
    {
        let mut eng = QmorphEngine::new(EngineConfig {
            seed: 20261127,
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

        // Warmup 10 ticks
        eng.step(10).unwrap();
        reset_alloc_counters();
        let ticks = 100usize;
        let mut t_eng = Vec::with_capacity(ticks);
        for _ in 0..ticks {
            let t0 = Instant::now();
            eng.step(1).unwrap();
            t_eng.push(t0.elapsed().as_nanos());
        }
        let (ea, eb) = snap_allocs();
        let (em, ep, emean) = stats_us(t_eng);
        println!(
            "[FULL ENGINE 12^3/64q] median={:.2} us ({:.1} ticks/s) | p95={:.2} us | mean={:.2} us | allocs/tick={:.1} ({:.1} KB/tick) | ent={:.2} | pop={} | arena_peak={} B | global_peak_heap={:.2} MB",
            em,
            1_000_000.0 / emean,
            ep,
            emean,
            ea as f64 / ticks as f64,
            eb as f64 / (ticks as f64 * 1024.0),
            eng.telemetry.entanglement_entropy,
            eng.telemetry.population,
            eng.telemetry.peak_memory_bytes,
            PEAK_BYTES.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0)
        );
    }
}
