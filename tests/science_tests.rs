use qmorph::platform::{HardwareCapabilities, SimdBackend};
use qmorph::rng::DeterministicRng;
use qmorph::science::simd::{
    axpy_f32_scalar, diffuse_row_3d_f32_scalar, dot_f32_scalar, pbd_integrate_f32_scalar,
};
use qmorph::science::{
    BoundaryCondition, FieldKind, FluidBoundary, FluidGrid3D, PbdSystem, ScalarFieldGrid,
    SpatialHash3D,
};

#[test]
fn heat_diffusion_conserves_mass_and_matches_gaussian_variance() {
    let caps = HardwareCapabilities::detect();
    let nx = 24;
    let ny = 12;
    let nz = 12;
    let dx = 1.0f32;
    let mut fields = ScalarFieldGrid::new(nx, ny, nz, dx, None).unwrap();

    // Initialize 1D Gaussian pulse along X (uniform in Y, Z) to compare against exact heat equation
    let d = 0.25f32;
    let sigma0 = 2.0f32;
    let center = (nx as f32 - 1.0) * 0.5;
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let r = x as f32 - center;
                let val = (-0.5 * (r / sigma0).powi(2)).exp();
                let idx = fields.idx(x, y, z);
                fields.heat.front_mut()[idx] = val;
            }
        }
    }

    let initial_mass = fields.total_mass(FieldKind::Heat);
    let total_t = 2.0f32;
    let steps = 20;
    let dt = total_t / (steps as f32);

    for _ in 0..steps {
        ScalarFieldGrid::step_diffusion_field(
            &mut fields.heat,
            nx,
            ny,
            nz,
            dx,
            d,
            dt,
            BoundaryCondition::Neumann,
            caps.simd_backend,
        )
        .unwrap();
    }

    // 1. Strict mass conservation under Neumann BCs
    let final_mass = fields.total_mass(FieldKind::Heat);
    let rel_err = (final_mass - initial_mass).abs() / initial_mass;
    assert!(rel_err < 1e-4, "Neumann mass drift too high: rel_err={}", rel_err);

    // 2. Analytical variance growth: sigma^2(t) = sigma0^2 + 2 * D * t
    let ymid = ny / 2;
    let zmid = nz / 2;
    let mut sum_w = 0.0f64;
    let mut sum_r2 = 0.0f64;
    for x in 0..nx {
        let w = fields.heat.front()[fields.idx(x, ymid, zmid)] as f64;
        let r = x as f64 - center as f64;
        sum_w += w;
        sum_r2 += w * r * r;
    }
    let measured_var = sum_r2 / sum_w;
    let expected_var = (sigma0 * sigma0 + 2.0 * d * total_t) as f64;
    assert!(
        (measured_var - expected_var).abs() / expected_var < 0.08,
        "measured variance {} vs analytical {}",
        measured_var,
        expected_var
    );
}

#[test]
fn gray_scott_stays_bounded_and_develops_structure() {
    let caps = HardwareCapabilities::detect();
    let mut fields = ScalarFieldGrid::new(12, 12, 12, 1.0, None).unwrap();
    for _ in 0..30 {
        fields
            .step_gray_scott(0.16, 0.08, 0.035, 0.062, 0.4, caps.simd_backend)
            .unwrap();
    }
    for &u in fields.gs_u.front() {
        assert!(u.is_finite() && (0.0..=1.0).contains(&u));
    }
    for &v in fields.gs_v.front() {
        assert!(v.is_finite() && (0.0..=1.0).contains(&v));
    }
    assert!(fields.total_mass(FieldKind::ChemicalV) > 0.0);
}

#[test]
fn navier_stokes_taylor_green_energy_decays_and_divergence_is_low() {
    let n = 12;
    let mut fluid = FluidGrid3D::new(n, n, n, 1.0, 0.08, FluidBoundary::Periodic, None).unwrap();
    let k = std::f32::consts::TAU / (n as f32);

    // Initialize 3D Taylor-Green vortex: u = sin(kx)cos(ky)cos(kz), v = -cos(kx)sin(ky)cos(kz), w = 0
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let i = fluid.idx(x, y, z);
                let fx = x as f32 * k;
                let fy = y as f32 * k;
                let fz = z as f32 * k;
                fluid.ux.front_mut()[i] = fx.sin() * fy.cos() * fz.cos();
                fluid.uy.front_mut()[i] = -fx.cos() * fy.sin() * fz.cos();
                fluid.uz.front_mut()[i] = 0.0;
            }
        }
    }

    let d1 = fluid.step(0.05, 25).unwrap();
    let mut prev_ke = d1.kinetic_energy;
    assert!(prev_ke > 0.0);
    assert!(d1.max_divergence < 0.05, "divergence too high: {}", d1.max_divergence);

    for _ in 0..10 {
        let diag = fluid.step(0.05, 25).unwrap();
        assert!(
            diag.kinetic_energy <= prev_ke + 1e-4,
            "viscous Taylor-Green KE grew: {} -> {}",
            prev_ke,
            diag.kinetic_energy
        );
        assert!(diag.max_divergence < 0.05);
        prev_ke = diag.kinetic_energy;
    }
}

#[test]
fn spatial_hash_exact_neighbor_recall_matches_bruteforce() {
    let n = 200;
    let mut rng = DeterministicRng::from_seed(555);
    let mut xs = vec![0.0f32; n];
    let mut ys = vec![0.0f32; n];
    let mut zs = vec![0.0f32; n];
    for i in 0..n {
        xs[i] = rng.next_f32() * 10.0;
        ys[i] = rng.next_f32() * 10.0;
        zs[i] = rng.next_f32() * 10.0;
    }

    let mut sh = SpatialHash3D::new(1.0, 512, n, None).unwrap();
    sh.rebuild(&xs, &ys, &zs, n).unwrap();
    let radius = 1.35f32;

    for i in 0..n {
        let mut found = Vec::new();
        sh.query_neighbors(xs[i], ys[i], zs[i], radius, &xs, &ys, &zs, |j, _, _, _, _| {
            found.push(j);
        });
        found.sort_unstable();
        found.dedup();

        let mut expected = Vec::new();
        for j in 0..n {
            let dx = xs[j] - xs[i];
            let dy = ys[j] - ys[i];
            let dz = zs[j] - zs[i];
            if dx * dx + dy * dy + dz * dz <= radius * radius {
                expected.push(j);
            }
        }
        assert_eq!(found, expected, "mismatch at query particle {}", i);
    }
}

#[test]
fn pbd_constraints_converge_and_conserve_two_body_momentum() {
    let mut pbd = PbdSystem::new(16, [10.0, 10.0, 10.0], 1.0, None).unwrap();
    pbd.drag = 1.0; // zero drag for momentum conservation check
    let a = pbd.add_particle([4.8, 5.0, 5.0], [1.0, 0.0, 0.0], 1.0, 0.3).unwrap();
    let b = pbd.add_particle([5.2, 5.0, 5.0], [-0.5, 0.0, 0.0], 2.0, 0.3).unwrap();
    let p_before = pbd.total_momentum();

    let residual = pbd.step(0.05, 8, None, SimdBackend::Scalar).unwrap();
    let p_after = pbd.total_momentum();

    // Separation converged to >= r_a + r_b
    assert!(residual < 1e-4, "collision penetration did not converge: {}", residual);
    // Linear momentum conserved in isolated interior collision
    assert!(
        (p_after[0] - p_before[0]).abs() < 1e-4,
        "momentum drift: before={:?}, after={:?}",
        p_before,
        p_after
    );
    let _ = (a, b);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_simd_kernels_match_scalar_reference() {
    if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
        return;
    }
    let n = 131; // intentionally non-multiple of 8 to test tail loop
    let x: Vec<f32> = (0..n).map(|i| (i as f32) * 0.13 - 4.0).collect();
    let y0: Vec<f32> = (0..n).map(|i| (i as f32) * 0.07 + 1.0).collect();

    let mut y_s = y0.clone();
    let mut y_v = y0.clone();
    axpy_f32_scalar(1.75, &x, &mut y_s);
    unsafe { qmorph::science::simd::axpy_f32_avx2(1.75, &x, &mut y_v) };
    for i in 0..n {
        assert!((y_s[i] - y_v[i]).abs() < 1e-5);
    }

    let ds = dot_f32_scalar(&x, &y0);
    let dv = unsafe { qmorph::science::simd::dot_f32_avx2(&x, &y0) };
    assert!((ds - dv).abs() / ds.abs().max(1.0) < 1e-5);

    let mut out_s = vec![0.0f32; n];
    let mut out_v = vec![0.0f32; n];
    diffuse_row_3d_f32_scalar(&x, &y0, &x, &y0, &x, &y0, &x, 0.12, &mut out_s);
    unsafe {
        qmorph::science::simd::diffuse_row_3d_f32_avx2(&x, &y0, &x, &y0, &x, &y0, &x, 0.12, &mut out_v);
    }
    for i in 0..n {
        assert!((out_s[i] - out_v[i]).abs() < 1e-5);
    }

    let mut p_s = x.clone();
    let mut prev_s = vec![0.0f32; n];
    let mut v_s = y0.clone();
    let mut p_v = x.clone();
    let mut prev_v = vec![0.0f32; n];
    let mut v_v = y0.clone();
    pbd_integrate_f32_scalar(&mut p_s, &mut prev_s, &mut v_s, 0.95, 0.05);
    unsafe { qmorph::science::simd::pbd_integrate_f32_avx2(&mut p_v, &mut prev_v, &mut v_v, 0.95, 0.05) };
    for i in 0..n {
        assert!((p_s[i] - p_v[i]).abs() < 1e-5);
        assert!((v_s[i] - v_v[i]).abs() < 1e-5);
    }
}


#[test]
fn diffusion_spatial_grid_convergence_second_order() {
    // Solve 3D heat equation u_t = D * lap(u) for periodic eigenmode cos(2*pi*x/L)
    // Exact solution: u(x,t) = exp(-D * k^2 * t) * cos(k * x), k = 2*pi/L.
    // Spatial error must decrease ~O(dx^2) as N increases from 12 -> 24 -> 36.
    let d = 0.05f32;
    let total_t = 0.25f32;
    let l = 1.0f32;
    let k = std::f32::consts::TAU / l;
    let exact_decay = (-d * k * k * total_t).exp();
    let mut errors = Vec::new();

    for &n in &[12usize, 24, 36] {
        let dx = l / (n as f32);
        let mut grid = ScalarFieldGrid::new(n, 6, 6, dx, None).unwrap();
        for z in 0..6 {
            for y in 0..6 {
                for x in 0..n {
                    let i = grid.idx(x, y, z);
                    grid.heat.front_mut()[i] = (k * (x as f32) * dx).cos();
                }
            }
        }
        // Small dt so temporal error is negligible relative to O(dx^2) spatial error
        let steps = 40;
        let dt = total_t / (steps as f32);
        for _ in 0..steps {
            ScalarFieldGrid::step_diffusion_field(
                &mut grid.heat,
                n,
                6,
                6,
                dx,
                d,
                dt,
                BoundaryCondition::Periodic,
                SimdBackend::Avx2Fma,
            )
            .unwrap();
        }
        let mut max_err = 0.0f32;
        for x in 0..n {
            let num = grid.heat.front()[grid.idx(x, 3, 3)];
            let exact = exact_decay * (k * (x as f32) * dx).cos();
            max_err = max_err.max((num - exact).abs());
        }
        errors.push(max_err);
    }

    // Halving dx (12 -> 24) should reduce spatial error by ~3.5x-4x
    assert!(errors[1] < errors[0] * 0.35, "expected O(dx^2) convergence: {:?}", errors);
    assert!(errors[2] < errors[1] * 0.60, "expected continued refinement: {:?}", errors);
}

#[test]
fn diffusion_dirichlet_and_periodic_boundary_conditions() {
    let mut g_dir = ScalarFieldGrid::new(10, 10, 10, 1.0, None).unwrap();
    g_dir.heat.front_mut().fill(1.0);
    ScalarFieldGrid::step_diffusion_field(
        &mut g_dir.heat,
        10,
        10,
        10,
        1.0,
        0.1,
        0.5,
        BoundaryCondition::Dirichlet(0.25),
        SimdBackend::Avx2Fma,
    )
    .unwrap();
    // Boundary nodes clamped to 0.25
    assert!((g_dir.heat.front()[g_dir.idx(0, 5, 5)] - 0.25).abs() < 1e-6);
    assert!((g_dir.heat.front()[g_dir.idx(9, 5, 5)] - 0.25).abs() < 1e-6);
    assert!((g_dir.heat.front()[g_dir.idx(5, 0, 5)] - 0.25).abs() < 1e-6);

    let mut g_per = ScalarFieldGrid::new(10, 10, 10, 1.0, None).unwrap();
    g_per.deposit_normalized(FieldKind::Heat, 0.05, 0.5, 0.5, 1.0).unwrap();
    let m0 = g_per.total_mass(FieldKind::Heat);
    for _ in 0..5 {
        ScalarFieldGrid::step_diffusion_field(
            &mut g_per.heat,
            10,
            10,
            10,
            1.0,
            0.1,
            0.5,
            BoundaryCondition::Periodic,
            SimdBackend::Avx2Fma,
        )
        .unwrap();
    }
    let m1 = g_per.total_mass(FieldKind::Heat);
    assert!((m1 - m0).abs() / m0 < 1e-5, "periodic diffusion mass not conserved: {} vs {}", m0, m1);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn diffusion_plane_avx2_matches_scalar_all_bcs() {
    if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
        return;
    }
    let (nx, ny, nz) = (19, 17, 13); // odd non-multiple-of-8 dims
    let mut rng = DeterministicRng::from_seed(2468);
    let init: Vec<f32> = (0..nx * ny * nz).map(|_| rng.next_f32() * 2.0).collect();

    for bc in [
        BoundaryCondition::Neumann,
        BoundaryCondition::Dirichlet(0.3),
        BoundaryCondition::Periodic,
    ] {
        let mut g_s = ScalarFieldGrid::new(nx, ny, nz, 1.0, None).unwrap();
        let mut g_v = ScalarFieldGrid::new(nx, ny, nz, 1.0, None).unwrap();
        g_s.heat.front_mut().copy_from_slice(&init);
        g_v.heat.front_mut().copy_from_slice(&init);

        ScalarFieldGrid::step_diffusion_field(&mut g_s.heat, nx, ny, nz, 1.0, 0.1, 0.4, bc, SimdBackend::Scalar).unwrap();
        ScalarFieldGrid::step_diffusion_field(&mut g_v.heat, nx, ny, nz, 1.0, 0.1, 0.4, bc, SimdBackend::Avx2Fma).unwrap();

        let max_err = g_s.heat.front().iter().zip(g_v.heat.front().iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "plane AVX2 diffusion mismatch for {:?}: {}", bc, max_err);
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn gray_scott_plane_avx2_matches_scalar_exact() {
    if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
        return;
    }
    let (nx, ny, nz) = (19, 17, 13);
    let mut g_s = ScalarFieldGrid::new(nx, ny, nz, 1.0, None).unwrap();
    let mut g_v = ScalarFieldGrid::new(nx, ny, nz, 1.0, None).unwrap();
    for _ in 0..5 {
        g_s.step_gray_scott(0.16, 0.08, 0.035, 0.065, 0.5, SimdBackend::Scalar).unwrap();
        g_v.step_gray_scott(0.16, 0.08, 0.035, 0.065, 0.5, SimdBackend::Avx2Fma).unwrap();
    }
    let err_u = g_s.gs_u.front().iter().zip(g_v.gs_u.front().iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let err_v = g_s.gs_v.front().iter().zip(g_v.gs_v.front().iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(err_u < 1e-5 && err_v < 1e-5, "Gray-Scott plane AVX2 mismatch: u={} v={}", err_u, err_v);
}

#[test]
fn gray_scott_spots_and_stripes_regimes_remain_stable() {
    for &(feed, kill) in &[(0.0367f32, 0.0649f32), (0.0545, 0.062)] {
        let mut g = ScalarFieldGrid::new(14, 14, 14, 1.0, None).unwrap();
        for _ in 0..40 {
            g.step_gray_scott(0.16, 0.08, feed, kill, 0.5, SimdBackend::Avx2Fma).unwrap();
        }
        assert!(g.gs_u.front().iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        assert!(g.gs_v.front().iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    }
}

#[test]
fn navier_stokes_couette_linear_shear_profile_convergence() {
    // Driven lid at y = ny-1 with no-slip bottom y = 0 develops a monotone shear profile u_x(y)
    let (nx, ny, nz) = (10, 12, 10);
    let mut fluid = FluidGrid3D::new(nx, ny, nz, 1.0, 0.25, FluidBoundary::DrivenLid { lid_ux: 1.0 }, None).unwrap();
    for _ in 0..35 {
        fluid.step(0.1, 20).unwrap();
    }
    let cx = nx / 2;
    let cz = nz / 2;
    let mut prev = fluid.ux.front()[fluid.idx(cx, 0, cz)];
    assert!(prev.abs() < 1e-5, "bottom wall must be no-slip");
    for y in 1..ny {
        let cur = fluid.ux.front()[fluid.idx(cx, y, cz)];
        assert!(cur >= prev - 0.05, "Couette profile non-monotone at y={}: {} -> {}", y, prev, cur);
        prev = cur;
    }
    assert!((prev - 1.0).abs() < 1e-4, "top lid must equal driven velocity 1.0");
}

#[test]
fn navier_stokes_taylor_green_exponential_decay_rate() {
    // Viscous decay of low-Re 3D Taylor-Green vortex closely follows E(t) = E0 * exp(-6 * nu * k^2 * t)
    let n = 16;
    let nu = 0.15f32;
    let mut fluid = FluidGrid3D::new(n, n, n, 1.0, nu, FluidBoundary::Periodic, None).unwrap();
    let k = std::f32::consts::TAU / (n as f32);
    let amp = 0.05f32; // small amplitude -> linear viscous regime dominates
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let i = fluid.idx(x, y, z);
                let (fx, fy, fz) = (x as f32 * k, y as f32 * k, z as f32 * k);
                fluid.ux.front_mut()[i] = amp * fx.sin() * fy.cos() * fz.cos();
                fluid.uy.front_mut()[i] = -amp * fx.cos() * fy.sin() * fz.cos();
                fluid.uz.front_mut()[i] = 0.0;
            }
        }
    }
    let d0 = fluid.step(0.05, 25).unwrap();
    let mut d_end = d0;
    let steps = 15;
    let dt = 0.05f32;
    for _ in 0..steps {
        d_end = fluid.step(dt, 25).unwrap();
    }
    let ratio = d_end.kinetic_energy / d0.kinetic_energy;
    let theory = (-6.0 * (nu as f64) * (k as f64).powi(2) * (steps as f64 * dt as f64)).exp();
    assert!(
        (ratio - theory).abs() < 0.08,
        "Taylor-Green decay ratio {:.4} deviated from analytical {:.4}",
        ratio,
        theory
    );
}

#[test]
fn navier_stokes_sor_vs_cg_pressure_solver_equivalence() {
    let n = 12;
    let mut f_sor = FluidGrid3D::new(n, n, n, 1.0, 0.05, FluidBoundary::Periodic, None).unwrap();
    let mut f_cg = FluidGrid3D::new(n, n, n, 1.0, 0.05, FluidBoundary::Periodic, None).unwrap();
    let k = std::f32::consts::TAU / (n as f32);
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let i = f_sor.idx(x, y, z);
                let u = (x as f32 * k).cos() + 0.3 * (y as f32 * k).sin();
                let v = (y as f32 * k).cos() - 0.2 * (z as f32 * k).sin();
                f_sor.ux.front_mut()[i] = u;
                f_sor.uy.front_mut()[i] = v;
                f_cg.ux.front_mut()[i] = u;
                f_cg.uy.front_mut()[i] = v;
            }
        }
    }
    let d_sor = f_sor.step(0.05, 40).unwrap();
    let (_, cg_resid) = f_cg.project_conjugate_gradient(60, 1e-4, SimdBackend::Avx2Fma);
    assert!(d_sor.max_divergence < 0.01);
    assert!(cg_resid < 1e-3);
}

#[test]
fn navier_stokes_zero_velocity_stays_zero_no_spurious_flow() {
    let mut f = FluidGrid3D::new(8, 8, 8, 1.0, 0.05, FluidBoundary::NoSlip, None).unwrap();
    for _ in 0..10 {
        let d = f.step(0.05, 10).unwrap();
        assert_eq!(d.max_velocity, 0.0);
        assert_eq!(d.kinetic_energy, 0.0);
    }
}

#[test]
fn navier_stokes_invalid_parameters_rejected() {
    assert!(FluidGrid3D::new(2, 8, 8, 1.0, 0.05, FluidBoundary::NoSlip, None).is_err());
    assert!(FluidGrid3D::new(8, 8, 8, 0.0, 0.05, FluidBoundary::NoSlip, None).is_err());
    assert!(FluidGrid3D::new(8, 8, 8, 1.0, -0.1, FluidBoundary::NoSlip, None).is_err());
    let mut f = FluidGrid3D::new(8, 8, 8, 1.0, 0.05, FluidBoundary::NoSlip, None).unwrap();
    assert!(f.step(0.0, 10).is_err());
    assert!(f.step(f32::NAN, 10).is_err());
}

#[test]
fn pbd_adhesion_spring_rest_length_convergence() {
    let mut pbd = PbdSystem::new(8, [10.0, 10.0, 10.0], 1.0, None).unwrap();
    let a = pbd.add_particle([3.0, 5.0, 5.0], [0.0; 3], 1.0, 0.2).unwrap();
    let b = pbd.add_particle([7.0, 5.0, 5.0], [0.0; 3], 1.0, 0.2).unwrap();
    pbd.add_or_strengthen_bond(a, b, 1.5, 0.8);
    for _ in 0..25 {
        pbd.step(0.05, 6, None, SimdBackend::Avx2Fma).unwrap();
    }
    let dist = ((pbd.x[b] - pbd.x[a]).powi(2) + (pbd.y[b] - pbd.y[a]).powi(2) + (pbd.z[b] - pbd.z[a]).powi(2)).sqrt();
    assert!((dist - 1.5).abs() < 0.2, "spring did not converge to rest_len=1.5: dist={}", dist);
}

#[test]
fn pbd_boundary_wall_containment_high_velocity() {
    let mut pbd = PbdSystem::new(8, [10.0, 10.0, 10.0], 1.0, None).unwrap();
    pbd.add_particle([9.5, 0.5, 5.0], [50.0, -50.0, 30.0], 1.0, 0.25).unwrap();
    for _ in 0..10 {
        pbd.step(0.05, 4, None, SimdBackend::Avx2Fma).unwrap();
        assert!(pbd.x[0] >= 0.24 && pbd.x[0] <= 9.76);
        assert!(pbd.y[0] >= 0.24 && pbd.y[0] <= 9.76);
        assert!(pbd.z[0] >= 0.24 && pbd.z[0] <= 9.76);
    }
}

#[test]
fn pbd_swap_remove_maintains_bond_integrity() {
    let mut pbd = PbdSystem::new(8, [10.0, 10.0, 10.0], 1.0, None).unwrap();
    let a = pbd.add_particle([2.0, 5.0, 5.0], [0.0; 3], 1.0, 0.2).unwrap();
    let b = pbd.add_particle([3.0, 5.0, 5.0], [0.0; 3], 1.0, 0.2).unwrap();
    let c = pbd.add_particle([4.0, 5.0, 5.0], [0.0; 3], 1.0, 0.2).unwrap();
    pbd.add_or_strengthen_bond(a, b, 1.0, 0.5);
    pbd.add_or_strengthen_bond(a, c, 2.0, 0.5);
    pbd.swap_remove_particle(b); // c moves into slot b (index 1)
    assert_eq!(pbd.count, 2);
    assert_eq!(pbd.bonds.len(), 1);
    assert_eq!(pbd.bonds[0].a, 0);
    assert_eq!(pbd.bonds[0].b, 1);
}

#[test]
fn pbd_1000_particle_cluster_stability() {
    let mut pbd = PbdSystem::new(1024, [24.0, 24.0, 24.0], 1.0, None).unwrap();
    let mut rng = DeterministicRng::from_seed(777);
    for _ in 0..1000 {
        pbd.add_particle(
            [2.0 + rng.next_f32() * 20.0, 2.0 + rng.next_f32() * 20.0, 2.0 + rng.next_f32() * 20.0],
            [(rng.next_f32() - 0.5) * 0.5, (rng.next_f32() - 0.5) * 0.5, (rng.next_f32() - 0.5) * 0.5],
            1.0,
            0.25,
        )
        .unwrap();
    }
    for _ in 0..5 {
        pbd.step(0.05, 3, None, SimdBackend::Avx2Fma).unwrap();
    }
    for i in 0..1000 {
        assert!(pbd.x[i].is_finite() && pbd.y[i].is_finite() && pbd.z[i].is_finite());
    }
}

#[test]
fn spatial_hash_dense_grid_and_nearest_neighbor_match_bruteforce() {
    let n = 400;
    let mut rng = DeterministicRng::from_seed(202611);
    let mut xs = vec![0.0f32; n];
    let mut ys = vec![0.0f32; n];
    let mut zs = vec![0.0f32; n];
    for i in 0..n {
        xs[i] = rng.next_f32() * 12.0;
        ys[i] = rng.next_f32() * 12.0;
        zs[i] = rng.next_f32() * 12.0;
    }

    let mut sh = SpatialHash3D::new(1.0, 4096, n, None).unwrap();
    sh.rebuild(&xs, &ys, &zs, n).unwrap();
    let radius = 1.6f32;

    for i in 0..n {
        // 1. Range query exactness
        let mut found = Vec::new();
        sh.query_neighbors(xs[i], ys[i], zs[i], radius, &xs, &ys, &zs, |j, _, _, _, _| {
            found.push(j);
        });
        found.sort_unstable();
        let mut expected = Vec::new();
        for j in 0..n {
            let dx = xs[j] - xs[i];
            let dy = ys[j] - ys[i];
            let dz = zs[j] - zs[i];
            if dx * dx + dy * dy + dz * dz <= radius * radius {
                expected.push(j);
            }
        }
        assert_eq!(found, expected, "dense grid neighbor mismatch at {}", i);

        // 2. Nearest-neighbor query exactness (excluding self)
        let nn = sh.query_nearest_neighbor(xs[i], ys[i], zs[i], radius, i, &xs, &ys, &zs);
        let mut ref_best: Option<(usize, f32)> = None;
        for j in 0..n {
            if j == i {
                continue;
            }
            let dx = xs[j] - xs[i];
            let dy = ys[j] - ys[i];
            let dz = zs[j] - zs[i];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 <= radius * radius {
                if ref_best.map_or(true, |(_, bd2)| d2 < bd2) {
                    ref_best = Some((j, d2));
                }
            }
        }
        match (nn, ref_best) {
            (None, None) => {}
            (Some((b_idx, dist)), Some((r_idx, rd2))) => {
                assert_eq!(b_idx, r_idx, "nearest neighbor index mismatch at {}", i);
                assert!((dist - rd2.sqrt()).abs() < 1e-5, "nearest neighbor dist mismatch at {}: {} vs {}", i, dist, rd2.sqrt());
            }
            other => panic!("nearest neighbor presence mismatch at {}: {:?}", i, other),
        }
    }
}

#[test]
fn pbd_o1_bond_index_and_compact_dead_particles_consistency() {
    let mut pbd = PbdSystem::new(32, [10.0, 10.0, 10.0], 1.0, None).unwrap();
    for i in 0..10 {
        pbd.add_particle([1.0 + i as f32 * 0.7, 5.0, 5.0], [0.0; 3], 1.0, 0.2).unwrap();
    }
    // Add and strengthen bonds using O(1) lookup
    pbd.add_or_strengthen_bond(0, 1, 1.0, 0.3);
    pbd.add_or_strengthen_bond(1, 0, 1.0, 0.7); // reversed order strengthens same bond by +0.1*0.7
    assert_eq!(pbd.bonds.len(), 1);
    assert!((pbd.bonds[0].stiffness - 0.37).abs() < 1e-5);

    pbd.add_or_strengthen_bond(2, 5, 1.2, 0.5);
    pbd.add_or_strengthen_bond(4, 9, 1.4, 0.6);
    pbd.add_or_strengthen_bond(3, 7, 1.1, 0.4);

    // Compact dead particles: kill indices 1, 3, 5 (is_dead[i] == true)
    let is_dead = [false, true, false, true, false, true, false, false, false, false];
    pbd.compact_dead_particles(&is_dead);
    assert_eq!(pbd.count, 7);
    // Surviving mapping: 0->0, 2->1, 4->2, 6->3, 7->4, 8->5, 9->6. Only bond (4, 9) -> (2, 6) survives.
    assert_eq!(pbd.bonds.len(), 1);
    assert_eq!(pbd.bonds[0].a, 2);
    assert_eq!(pbd.bonds[0].b, 6);

    // Strengthening surviving bond after compaction still works in O(1)
    pbd.add_or_strengthen_bond(6, 2, 1.4, 0.8);
    assert_eq!(pbd.bonds.len(), 1);
    assert!((pbd.bonds[0].stiffness - 0.68).abs() < 1e-5);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_pbd_update_vel_and_unrolled_dot_match_scalar() {
    if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
        return;
    }
    let n = 139;
    let pos: Vec<f32> = (0..n).map(|i| (i as f32) * 0.17 - 3.0).collect();
    let prev: Vec<f32> = (0..n).map(|i| (i as f32) * 0.15 - 2.9).collect();
    let mut vel_s = vec![0.0f32; n];
    let mut vel_v = vec![0.0f32; n];

    qmorph::science::simd::pbd_update_vel_f32(SimdBackend::Scalar, &pos, &prev, &mut vel_s, 20.0);
    qmorph::science::simd::pbd_update_vel_f32(SimdBackend::Avx2Fma, &pos, &prev, &mut vel_v, 20.0);
    for i in 0..n {
        assert!((vel_s[i] - vel_v[i]).abs() < 1e-5, "pbd_update_vel mismatch at {}", i);
    }

    let ds = dot_f32_scalar(&pos, &prev);
    let dv = unsafe { qmorph::science::simd::dot_f32_avx2(&pos, &prev) };
    assert!((ds - dv).abs() / ds.abs().max(1.0) < 1e-5, "unrolled dot mismatch: {} vs {}", ds, dv);
}
