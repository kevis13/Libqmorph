//! Comprehensive CPU/SIMD/Multithreading/GPU Scaling Benchmark Harness for `libqmorph`.
//! Measures:
//! 1. 3D Diffusion & Gray-Scott across 12^3, 24^3, 32^3, 48^3, 64^3 (Scalar vs AVX2+FMA vs Vulkan GPU)
//! 2. Population scaling across 64, 512, 2,048, 10,000, 50,000 particles/cells (CPU vs Vulkan GPU PBD)
//! 3. Multi-core Rayon thread scaling across 1, 2, 4, 8 threads
//! 4. Multi-resolution Dual Contouring across 16^3, 24^3, 32^3, 48^3

use qmorph::biology::BioPopulation;
use qmorph::geometry::{extract_dual_contouring, MorphogeneticTree};
use qmorph::gpu::{GpuContext, GpuParticleState};
use qmorph::platform::{HardwareCapabilities, SimdBackend};
use qmorph::rng::DeterministicRng;
use qmorph::science::{BoundaryCondition, FluidBoundary, FluidGrid3D, PbdSystem, ScalarFieldGrid};
use std::time::Instant;

fn median_us<F: FnMut()>(iters: usize, mut f: F) -> f64 {
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    times[times.len() / 2]
}

fn main() {
    let caps = HardwareCapabilities::detect();
    let gpu = GpuContext::global();
    println!("=== LIBQMORPH SCALING BENCHMARK SUITE ===");
    println!(
        "Host: {}/{} | cores={} | SIMD={:?} | VulkanGPU={}",
        caps.os,
        caps.arch,
        caps.logical_cores,
        caps.simd_backend,
        gpu.map(|g| g.info.name.as_str()).unwrap_or("NONE")
    );

    println!("\n--- 1. 3D DIFFUSION (10 steps): Scalar vs Plane-AVX2+FMA vs Vulkan GPU ---");
    for &n in &[16usize, 24, 32, 48, 64] {
        let mut g_s = ScalarFieldGrid::new(n, n, n, 1.0, None).unwrap();
        let mut g_v = ScalarFieldGrid::new(n, n, n, 1.0, None).unwrap();
        let init = g_s.heat.front().to_vec();
        let steps = 10;

        let us_scalar = median_us(3, || {
            for _ in 0..steps {
                ScalarFieldGrid::step_diffusion_field(
                    &mut g_s.heat, n, n, n, 1.0, 0.12, 1.0, BoundaryCondition::Neumann, SimdBackend::Scalar,
                ).unwrap();
            }
        });
        let us_avx2 = median_us(3, || {
            for _ in 0..steps {
                ScalarFieldGrid::step_diffusion_field(
                    &mut g_v.heat, n, n, n, 1.0, 0.12, 1.0, BoundaryCondition::Neumann, SimdBackend::Avx2Fma,
                ).unwrap();
            }
        });
        let gpu_str = if let Some(ctx) = gpu {
            let _ = ctx.diffuse_3d(&init, n, n, n, 0.12, 2, BoundaryCondition::Neumann);
            let (_, t) = ctx.diffuse_3d(&init, n, n, n, 0.12, steps, BoundaryCondition::Neumann).unwrap();
            format!(
                "GPU compute={:7.1}us e2e={:7.1}us (x{:.2} vs AVX2)",
                t.compute_us,
                t.total_us,
                us_avx2 / t.total_us.max(1.0)
            )
        } else {
            "GPU N/A".into()
        };
        println!(
            "  {:2}x{:2}x{:2} ({:6} vox) | Scalar={:8.1}us | AVX2={:8.1}us ({:.2}x) | {}",
            n, n, n, n * n * n, us_scalar, us_avx2, us_scalar / us_avx2.max(1.0), gpu_str
        );
    }

    println!("\n--- 2. 3D GRAY-SCOTT (20 steps): Scalar vs Plane-AVX2+FMA vs Vulkan GPU ---");
    for &n in &[16usize, 32, 64] {
        let mut g_s = ScalarFieldGrid::new(n, n, n, 1.0, None).unwrap();
        let mut g_v = ScalarFieldGrid::new(n, n, n, 1.0, None).unwrap();
        let u0 = g_s.gs_u.front().to_vec();
        let v0 = g_s.gs_v.front().to_vec();
        let steps = 20;

        let us_scalar = median_us(2, || {
            for _ in 0..steps {
                g_s.step_gray_scott(0.16, 0.08, 0.035, 0.065, 0.5, SimdBackend::Scalar).unwrap();
            }
        });
        let us_avx2 = median_us(2, || {
            for _ in 0..steps {
                g_v.step_gray_scott(0.16, 0.08, 0.035, 0.065, 0.5, SimdBackend::Avx2Fma).unwrap();
            }
        });
        let gpu_str = if let Some(ctx) = gpu {
            let _ = ctx.gray_scott_3d(&u0, &v0, n, n, n, 1.0, 0.16, 0.08, 0.035, 0.065, 0.5, 2);
            let (_, _, t) = ctx.gray_scott_3d(&u0, &v0, n, n, n, 1.0, 0.16, 0.08, 0.035, 0.065, 0.5, steps).unwrap();
            format!(
                "GPU compute={:7.1}us e2e={:7.1}us (x{:.2} compute / x{:.2} e2e)",
                t.compute_us,
                t.total_us,
                us_avx2 / t.compute_us.max(1.0),
                us_avx2 / t.total_us.max(1.0)
            )
        } else {
            "GPU N/A".into()
        };
        println!(
            "  {:2}^3 ({:6} vox) | Scalar={:9.1}us | AVX2={:9.1}us ({:.2}x) | {}",
            n, n * n * n, us_scalar, us_avx2, us_scalar / us_avx2.max(1.0), gpu_str
        );
    }

    println!("\n--- 3. POPULATION & PBD SCALING (64 .. 50,000) ---");
    for &n in &[64usize, 512, 2_048, 10_000, 12_000] {
        let mut rng = DeterministicRng::from_seed(700 + n as u64);
        let mut fields = ScalarFieldGrid::new(24, 24, 24, 1.0, None).unwrap();
        let fluid = FluidGrid3D::new(24, 24, 24, 1.0, 0.05, FluidBoundary::NoSlip, None).unwrap();
        let mut pbd = PbdSystem::new(n + 16, [24.0, 24.0, 24.0], 1.0, None).unwrap();
        let mut pop = BioPopulation::new(n, n + 16, &mut pbd, &mut rng).unwrap();
        let bio_us = median_us(3, || {
            let _ = pop.step_vm_and_grn(0.05, &mut fields, &fluid, &mut pbd).unwrap();
        });
        let pbd_us = median_us(3, || {
            let _ = pbd.step(0.05, 2, Some(&fluid), SimdBackend::Avx2Fma).unwrap();
        });
        println!(
            "  N={:5} cells | Bio-VM+GRN={:8.1}us ({:6.0} cells/ms) | PBD-CPU={:8.1}us",
            n, bio_us, (n as f64) / (bio_us / 1e3).max(1e-6), pbd_us
        );
    }

    // 50,000 particles GPU vs CPU PBD integration (10 substeps)
    if let Some(ctx) = gpu {
        for &n in &[10_000usize, 50_000] {
            let parts: Vec<GpuParticleState> = (0..n)
                .map(|i| GpuParticleState {
                    pos_r: [(i % 20) as f32 + 1.0, ((i / 20) % 20) as f32 + 1.0, 5.0, 0.25],
                    vel_im: [0.3, -0.2, 0.1, 1.0],
                    force: [0.05, -0.05, 0.02, 0.0],
                })
                .collect();
            let mut cpu_parts = parts.clone();
            let cpu_us = median_us(3, || {
                for _ in 0..10 {
                    for p in &mut cpu_parts {
                        for k in 0..3 {
                            p.vel_im[k] = (p.vel_im[k] + p.force[k] * 0.05) * 0.96;
                            p.pos_r[k] = (p.pos_r[k] + p.vel_im[k] * 0.05).clamp(0.25, 23.75);
                        }
                    }
                }
            });
            let _ = ctx.pbd_integrate(&parts, 0.05, 0.96, [24.0; 3], 2);
            let (_, gt) = ctx.pbd_integrate(&parts, 0.05, 0.96, [24.0; 3], 10).unwrap();
            println!(
                "  PBD Integrate N={:5} x10 | CPU={:7.1}us | GPU compute={:7.1}us e2e={:7.1}us",
                n, cpu_us, gt.compute_us, gt.total_us
            );
        }
    }

    println!("\n--- 4. MULTI-RESOLUTION DUAL CONTOURING (16^3 .. 48^3) ---");
    let mut tree = MorphogeneticTree::generate_lsystem([0.0, 0.0, 0.0], 3, 1.2, 0.3, 0.5);
    tree.propagate_mechanical_stress([1.5, -0.8, 0.4]);
    tree.apply_load_bearing_growth(0.25);
    let scene = tree.to_sdf_scene(0.25);
    for &res in &[16usize, 24, 32, 48] {
        let mut tris = 0;
        let us = median_us(3, || {
            let m = extract_dual_contouring(&scene, res).unwrap();
            tris = m.triangle_count();
        });
        let gpu_sdf_str = if let Some(ctx) = gpu {
            let (lo, hi) = scene.bounding_box(0.5);
            let step = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(hi[2] - lo[2]) / (res as f32);
            let (_, _, gt) = ctx.sdf_and_dc_classify_3d(&scene, lo, step, res).unwrap();
            format!(" | GPU SDF+Classify compute={:.1}us e2e={:.1}us", gt.compute_us, gt.total_us)
        } else {
            String::new()
        };
        println!("  DC {:2}^3 | CPU full={:8.2}ms | tris={:5}{}", res, us / 1e3, tris, gpu_sdf_str);
    }

    println!("\n--- 5. RAYON THREAD SCALING (1, 2, 4, 8 threads) on 32^3 Gray-Scott x10 + 32^3 DC + 10k Bio/PBD ---");
    for &threads in &[1usize, 2, 4, 8] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        let (gs_ms, dc_ms, bio10k_ms, pbd10k_ms) = pool.install(|| {
            let mut g = ScalarFieldGrid::new(32, 32, 32, 1.0, None).unwrap();
            let t_gs = median_us(3, || {
                for _ in 0..10 {
                    g.step_gray_scott(0.16, 0.08, 0.035, 0.065, 0.5, SimdBackend::Avx2Fma).unwrap();
                }
            }) / 1e3;
            let t_dc = median_us(3, || {
                let _ = extract_dual_contouring(&scene, 32).unwrap();
            }) / 1e3;
            let mut rng = DeterministicRng::from_seed(900 + threads as u64);
            let mut fields = ScalarFieldGrid::new(24, 24, 24, 1.0, None).unwrap();
            let fluid = FluidGrid3D::new(24, 24, 24, 1.0, 0.05, FluidBoundary::NoSlip, None).unwrap();
            let mut pbd = PbdSystem::new(10_016, [24.0, 24.0, 24.0], 1.0, None).unwrap();
            let mut pop = BioPopulation::new(10_000, 10_016, &mut pbd, &mut rng).unwrap();
            let t_bio = median_us(3, || {
                let _ = pop.step_vm_and_grn(0.05, &mut fields, &fluid, &mut pbd).unwrap();
            }) / 1e3;
            let t_pbd = median_us(3, || {
                let _ = pbd.step(0.05, 2, Some(&fluid), SimdBackend::Avx2Fma).unwrap();
            }) / 1e3;
            (t_gs, t_dc, t_bio, t_pbd)
        });
        println!(
            "  threads={} | Gray-Scott 32^3 x10={:6.2}ms | DC 32^3={:6.2}ms | Bio10k={:6.2}ms | PBD10k={:6.2}ms",
            threads, gs_ms, dc_ms, bio10k_ms, pbd10k_ms
        );
    }
}
