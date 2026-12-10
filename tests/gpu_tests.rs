//! End-to-end verification of the headless Vulkan GPU compute backend (`src/gpu/`)
//! against CPU reference implementations across all 7 WGSL compute pipelines.

use qmorph::geometry::{SdfPrimitive, SdfScene};
use qmorph::gpu::{GpuContext, GpuFeynmanGate, GpuParticleState};
use qmorph::platform::{HardwareCapabilities, SimdBackend};
use qmorph::quantum::StateVector;
use qmorph::science::{BoundaryCondition, FluidBoundary, FluidGrid3D, ScalarFieldGrid};
use std::time::Instant;

#[test]
fn test_gpu_context_initializes_and_capabilities_honest() {
    let caps = HardwareCapabilities::detect();
    if caps.has_vulkan_runtime {
        let ctx = GpuContext::global().expect("Vulkan runtime present but GpuContext::global() failed");
        assert!(caps.gpu_compute_enabled);
        assert_ne!(caps.feature_bitmask() & (1 << 8), 0);
        println!(
            "[GPU] Verified Vulkan adapter: {} ({}, backend={}, max_wg_invocations={})",
            ctx.info.name,
            ctx.info.device_type,
            ctx.info.backend,
            ctx.info.max_compute_invocations_per_workgroup
        );
    } else {
        assert!(!caps.gpu_compute_enabled);
    }
}

#[test]
fn test_gpu_diffuse_3d_matches_cpu_reference() {
    let Some(gpu) = GpuContext::global() else {
        eprintln!("[GPU] Skipping test_gpu_diffuse_3d_matches_cpu_reference (no Vulkan adapter)");
        return;
    };

    let (nx, ny, nz) = (16, 16, 16);
    let mut cpu_grid = ScalarFieldGrid::new(nx, ny, nz, 1.0, None).unwrap();
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let i = (z * ny + y) * nx + x;
                let dx = x as f32 - 8.0;
                let dy = y as f32 - 8.0;
                let dz = z as f32 - 8.0;
                cpu_grid.heat.front_mut()[i] = (-0.15 * (dx * dx + dy * dy + dz * dz)).exp();
            }
        }
    }
    let init = cpu_grid.heat.front().to_vec();

    // 10 explicit steps with coeff = 0.12 (diffusivity=0.12, dt=1.0, dx=1.0 -> 1 substep per step)
    for _ in 0..10 {
        ScalarFieldGrid::step_diffusion_field(
            &mut cpu_grid.heat,
            nx,
            ny,
            nz,
            1.0,
            0.12,
            1.0,
            BoundaryCondition::Neumann,
            SimdBackend::Scalar,
        )
        .unwrap();
    }

    let (gpu_out, timing) = gpu
        .diffuse_3d(&init, nx, ny, nz, 0.12, 10, BoundaryCondition::Neumann)
        .unwrap();

    let max_err = cpu_grid
        .heat
        .front()
        .iter()
        .zip(gpu_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    println!(
        "[GPU] diffuse_3d 16^3 x10: max_err={:.3e} | upload={:.1}us compute={:.1}us readback={:.1}us total={:.1}us",
        max_err, timing.upload_us, timing.compute_us, timing.readback_us, timing.total_us
    );
    assert!(max_err < 1e-5, "GPU vs CPU diffuse_3d mismatch: {}", max_err);
}

#[test]
fn test_gpu_gray_scott_3d_matches_cpu_reference() {
    let Some(gpu) = GpuContext::global() else {
        return;
    };

    let (nx, ny, nz) = (16, 16, 16);
    let mut cpu = ScalarFieldGrid::new(nx, ny, nz, 1.0, None).unwrap();
    let u0 = cpu.gs_u.front().to_vec();
    let v0 = cpu.gs_v.front().to_vec();

    let (du, dv, feed, kill, dt) = (0.16f32, 0.08f32, 0.035f32, 0.065f32, 0.5f32);
    for _ in 0..8 {
        cpu.step_gray_scott(du, dv, feed, kill, dt, SimdBackend::Scalar)
            .unwrap();
    }

    let (gu, gv, timing) = gpu
        .gray_scott_3d(&u0, &v0, nx, ny, nz, 1.0, du, dv, feed, kill, dt, 8)
        .unwrap();

    let err_u = cpu
        .gs_u
        .front()
        .iter()
        .zip(gu.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let err_v = cpu
        .gs_v
        .front()
        .iter()
        .zip(gv.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    println!(
        "[GPU] gray_scott_3d 16^3 x8: err_u={:.3e} err_v={:.3e} | compute={:.1}us total={:.1}us",
        err_u, err_v, timing.compute_us, timing.total_us
    );
    assert!(err_u < 1e-4, "Gray-Scott U mismatch: {}", err_u);
    assert!(err_v < 1e-4, "Gray-Scott V mismatch: {}", err_v);
}

#[test]
fn test_gpu_fluid_advect_3d_matches_cpu_reference() {
    let Some(gpu) = GpuContext::global() else {
        return;
    };

    let (nx, ny, nz) = (16, 16, 16);
    let dx = 1.0f32;
    let dt = 0.05f32;
    let mut fluid = FluidGrid3D::new(nx, ny, nz, dx, 0.0, FluidBoundary::Periodic, None).unwrap();
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let i = fluid.idx(x, y, z);
                let fx = x as f32 * 0.3927;
                let fy = y as f32 * 0.3927;
                let fz = z as f32 * 0.3927;
                fluid.ux.front_mut()[i] = fx.sin() * fy.cos();
                fluid.uy.front_mut()[i] = -fx.cos() * fy.sin();
                fluid.uz.front_mut()[i] = 0.25 * fz.sin();
            }
        }
    }
    let ux0 = fluid.ux.front().to_vec();
    let uy0 = fluid.uy.front().to_vec();
    let uz0 = fluid.uz.front().to_vec();

    // CPU semi-Lagrangian advection only (exact counterpart to GPU fluid_advect_3d)
    fluid.advect_velocity(dt);

    let (gux, guy, guz, timing) = gpu
        .fluid_advect_3d(&ux0, &uy0, &uz0, nx, ny, nz, dx, dt, true)
        .unwrap();

    let err_x = fluid.ux.front().iter().zip(gux.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let err_y = fluid.uy.front().iter().zip(guy.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let err_z = fluid.uz.front().iter().zip(guz.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);

    println!(
        "[GPU] fluid_advect_3d 16^3: max_err=({:.3e},{:.3e},{:.3e}) | compute={:.1}us total={:.1}us",
        err_x, err_y, err_z, timing.compute_us, timing.total_us
    );
    assert!(err_x < 1e-4 && err_y < 1e-4 && err_z < 1e-4);
}

#[test]
fn test_gpu_pbd_integrate_matches_cpu_reference() {
    let Some(gpu) = GpuContext::global() else {
        return;
    };

    let n = 10_000usize;
    let dt = 0.05f32;
    let drag = 0.96f32;
    let dom = [20.0f32, 20.0, 20.0];

    let mut init = Vec::with_capacity(n);
    for i in 0..n {
        let f = i as f32 * 0.013;
        init.push(GpuParticleState {
            pos_r: [2.0 + (f * 3.1).sin().abs() * 14.0, 2.0 + (f * 2.7).cos().abs() * 14.0, 5.0 + (f * 1.9).sin().abs() * 8.0, 0.25],
            vel_im: [0.4 * f.sin(), -0.3 * f.cos(), 0.2 * (f * 0.5).sin(), 1.0],
            force: [0.1, -0.2, 0.05, 0.0],
        });
    }

    // CPU reference for 5 substeps
    let mut cpu = init.clone();
    for _ in 0..5 {
        for p in &mut cpu {
            let im = p.vel_im[3];
            let r = p.pos_r[3];
            for k in 0..3 {
                p.vel_im[k] = (p.vel_im[k] + p.force[k] * dt * im) * drag;
                let np = p.pos_r[k] + p.vel_im[k] * dt;
                let cl = np.clamp(r, (dom[k] - r).max(r));
                if cl != np {
                    p.vel_im[k] = -p.vel_im[k] * 0.25;
                }
                p.pos_r[k] = cl;
            }
        }
    }

    let (gpu_out, timing) = gpu.pbd_integrate(&init, dt, drag, dom, 5).unwrap();
    let max_err = cpu
        .iter()
        .zip(gpu_out.iter())
        .map(|(a, b)| {
            (a.pos_r[0] - b.pos_r[0])
                .abs()
                .max((a.pos_r[1] - b.pos_r[1]).abs())
                .max((a.pos_r[2] - b.pos_r[2]).abs())
        })
        .fold(0.0f32, f32::max);

    println!(
        "[GPU] pbd_integrate 10,000 particles x5: max_err={:.3e} | compute={:.1}us total={:.1}us",
        max_err, timing.compute_us, timing.total_us
    );
    assert!(max_err < 1e-4, "PBD GPU mismatch: {}", max_err);
}

#[test]
fn test_gpu_feynman_paths_matches_exact_statevector() {
    let Some(gpu) = GpuContext::global() else {
        return;
    };

    // 10-qubit IQP non-Clifford circuit: H^{⊗10} -> Rz/T + CZ -> H^{⊗10}
    let n = 10usize;
    let gates = vec![
        GpuFeynmanGate { qubit: 0, partner: 0, kind: 0, angle: std::f32::consts::FRAC_PI_4 },
        GpuFeynmanGate { qubit: 1, partner: 0, kind: 0, angle: 0.73 },
        GpuFeynmanGate { qubit: 2, partner: 0, kind: 0, angle: -1.12 },
        GpuFeynmanGate { qubit: 5, partner: 0, kind: 0, angle: 0.41 },
        GpuFeynmanGate { qubit: 0, partner: 1, kind: 1, angle: 0.0 },
        GpuFeynmanGate { qubit: 2, partner: 5, kind: 1, angle: 0.0 },
        GpuFeynmanGate { qubit: 4, partner: 9, kind: 1, angle: 0.0 },
    ];

    let mut sv = StateVector::new(n).unwrap();
    for q in 0..n {
        sv.h(q).unwrap();
    }
    for g in &gates {
        if g.kind == 0 {
            sv.rz(g.qubit as usize, g.angle as f64).unwrap();
        } else {
            sv.cz(g.qubit as usize, g.partner as usize).unwrap();
        }
    }
    for q in 0..n {
        sv.h(q).unwrap();
    }

    for &target in &[0u32, 7u32, 315u32] {
        let (amp, timing) = gpu.feynman_iqp_amplitude(n as u32, target, &gates).unwrap();
        let ref_amp = sv.amplitude(target as usize);
        let err = ((amp[0] - ref_amp.re).powi(2) + (amp[1] - ref_amp.im).powi(2)).sqrt();
        println!(
            "[GPU] feynman 10q (1024 paths) target={}: gpu=({:.5},{:.5}) sv=({:.5},{:.5}) err={:.3e} | compute={:.1}us",
            target, amp[0], amp[1], ref_amp.re, ref_amp.im, err, timing.compute_us
        );
        assert!(err < 1e-4, "Feynman GPU amplitude mismatch: {}", err);
    }
}

#[test]
fn test_gpu_sdf_and_dc_classify_matches_cpu_reference() {
    let Some(gpu) = GpuContext::global() else {
        return;
    };

    let mut scene = SdfScene::new(0.18);
    scene.push(SdfPrimitive::Sphere { center: [0.0, 0.0, 0.0], radius: 0.9 });
    scene.push(SdfPrimitive::Capsule { a: [-0.8, 0.0, 0.0], b: [0.8, 0.7, 0.2], radius: 0.35 });
    scene.push(SdfPrimitive::Box { center: [0.4, -0.5, -0.3], half_extents: [0.4, 0.3, 0.5] });

    let res = 24usize;
    let origin = [-1.5f32, -1.5, -1.5];
    let step = 3.0 / (res as f32);

    let (gpu_sdf, gpu_masks, timing) = gpu.sdf_and_dc_classify_3d(&scene, origin, step, res).unwrap();

    let dim = res + 1;
    let mut max_sdf_err = 0.0f32;
    for z in 0..dim {
        for y in 0..dim {
            for x in 0..dim {
                let p = [origin[0] + x as f32 * step, origin[1] + y as f32 * step, origin[2] + z as f32 * step];
                let cpu_d = scene.eval(p);
                let g_d = gpu_sdf[(z * dim + y) * dim + x];
                max_sdf_err = max_sdf_err.max((cpu_d - g_d).abs());
            }
        }
    }

    let mut active_cells = 0usize;
    let mut mask_mismatches = 0usize;
    let cidx = |x: usize, y: usize, z: usize| (z * dim + y) * dim + x;
    for z in 0..res {
        for y in 0..res {
            for x in 0..res {
                let mut m = 0u32;
                if gpu_sdf[cidx(x, y, z)] < 0.0 { m |= 1; }
                if gpu_sdf[cidx(x + 1, y, z)] < 0.0 { m |= 2; }
                if gpu_sdf[cidx(x, y + 1, z)] < 0.0 { m |= 4; }
                if gpu_sdf[cidx(x + 1, y + 1, z)] < 0.0 { m |= 8; }
                if gpu_sdf[cidx(x, y, z + 1)] < 0.0 { m |= 16; }
                if gpu_sdf[cidx(x + 1, y, z + 1)] < 0.0 { m |= 32; }
                if gpu_sdf[cidx(x, y + 1, z + 1)] < 0.0 { m |= 64; }
                if gpu_sdf[cidx(x + 1, y + 1, z + 1)] < 0.0 { m |= 128; }
                if m != 0 && m != 0xFF {
                    active_cells += 1;
                }
                if gpu_masks[(z * res + y) * res + x] != m {
                    mask_mismatches += 1;
                }
            }
        }
    }

    println!(
        "[GPU] sdf+dc_classify 24^3: max_sdf_err={:.3e}, active_cells={}, mask_mismatches={} | compute={:.1}us total={:.1}us",
        max_sdf_err, active_cells, mask_mismatches, timing.compute_us, timing.total_us
    );
    assert!(max_sdf_err < 1e-4);
    assert_eq!(mask_mismatches, 0);
    assert!(active_cells > 100);
}

#[test]
fn test_gpu_vs_cpu_large_grid_gray_scott_benchmark() {
    let Some(gpu) = GpuContext::global() else {
        return;
    };

    let (nx, ny, nz) = (64, 64, 64);
    let steps = 20usize;
    let mut cpu = ScalarFieldGrid::new(nx, ny, nz, 1.0, None).unwrap();
    let u0 = cpu.gs_u.front().to_vec();
    let v0 = cpu.gs_v.front().to_vec();

    // Warmup GPU pipeline
    let _ = gpu.gray_scott_3d(&u0, &v0, nx, ny, nz, 1.0, 0.16, 0.08, 0.035, 0.065, 0.5, 2).unwrap();

    let t_cpu = Instant::now();
    for _ in 0..steps {
        cpu.step_gray_scott(0.16, 0.08, 0.035, 0.065, 0.5, SimdBackend::Avx2Fma)
            .unwrap();
    }
    let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1e3;

    let (_, _, timing) = gpu
        .gray_scott_3d(&u0, &v0, nx, ny, nz, 1.0, 0.16, 0.08, 0.035, 0.065, 0.5, steps)
        .unwrap();
    println!(
        "[GPU BENCH] Gray-Scott 64^3 (262,144 voxels) x{} steps | CPU(AVX2+Rayon)={:.2}ms | GPU compute={:.2}ms total={:.2}ms (speedup={:.2}x compute / {:.2}x e2e)",
        steps,
        cpu_ms,
        timing.compute_us / 1e3,
        timing.total_us / 1e3,
        cpu_ms / (timing.compute_us / 1e3).max(1e-6),
        cpu_ms / (timing.total_us / 1e3).max(1e-6)
    );
}
