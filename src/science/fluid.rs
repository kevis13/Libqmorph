//! Optimized 3D Incompressible Navier-Stokes Solver (SoA cache-aligned layout).
//!
//! Optimizations:
//! - Branchless step-by-2 Red-Black SOR sweeps with hoisted plane/row offsets.
//! - Warm-started pressure projection (retains previous step's pressure solution for faster convergence).
//! - AVX2+FMA-accelerated Conjugate Gradient (`solve_pressure_cg`) Poisson solver option.
//! - Exact discrete-adjoint backward-divergence / forward-gradient projection (`div_b(grad_f(p)) == lap_7(p)`).
//! - Adaptive multithreading (L1/L2-hot single-threaded for small grids, Rayon parallel for >= 16,384 voxels).

use crate::error::{QResult, QmorphError};
use crate::memory::{AlignedBuffer, DoubleBuffer, MemoryTracker};
use crate::platform::SimdBackend;
use crate::science::fields::sample_trilinear_slice;
use crate::science::simd::{axpy_f32, dot_f32};
use rayon::prelude::*;
use std::sync::Arc;

const PARALLEL_FLUID_THRESHOLD: usize = 16_384;
const MAX_FLUID_VOXELS: usize = 256 * 256 * 256;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FluidBoundary {
    NoSlip,
    Periodic,
    DrivenLid { lid_ux: f32 },
}

#[derive(Debug, Clone, Copy, Default)]
pub struct FluidDiagnostics {
    pub max_velocity: f32,
    pub cfl_number: f32,
    pub max_divergence: f32,
    pub mean_shear: f32,
    pub kinetic_energy: f64,
}

pub struct FluidGrid3D {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub dx: f32,
    pub viscosity: f32,
    pub boundary: FluidBoundary,
    pub ux: DoubleBuffer<f32>,
    pub uy: DoubleBuffer<f32>,
    pub uz: DoubleBuffer<f32>,
    pub pressure: AlignedBuffer<f32>,
    pub divergence: AlignedBuffer<f32>,
    pub shear: AlignedBuffer<f32>,
    pub diagnostics: FluidDiagnostics,
}

impl FluidGrid3D {
    pub fn new(
        nx: usize,
        ny: usize,
        nz: usize,
        dx: f32,
        viscosity: f32,
        boundary: FluidBoundary,
        tracker: Option<Arc<MemoryTracker>>,
    ) -> QResult<Self> {
        if nx < 4 || ny < 4 || nz < 4 || dx <= 0.0 || !dx.is_finite() || viscosity < 0.0 || !viscosity.is_finite() {
            return Err(QmorphError::InvalidArgument(
                "invalid fluid grid parameters".into(),
            ));
        }
        let len = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or_else(|| QmorphError::InvalidArgument("fluid voxel count overflow".into()))?;
        if len > MAX_FLUID_VOXELS {
            return Err(QmorphError::InvalidArgument(format!(
                "fluid voxel count {} exceeds maximum {}",
                len, MAX_FLUID_VOXELS
            )));
        }

        Ok(Self {
            nx,
            ny,
            nz,
            dx,
            viscosity,
            boundary,
            ux: DoubleBuffer::new_zeroed(len, tracker.clone())?,
            uy: DoubleBuffer::new_zeroed(len, tracker.clone())?,
            uz: DoubleBuffer::new_zeroed(len, tracker.clone())?,
            pressure: AlignedBuffer::new_zeroed(len, tracker.clone())?,
            divergence: AlignedBuffer::new_zeroed(len, tracker.clone())?,
            shear: AlignedBuffer::new_zeroed(len, tracker)?,
            diagnostics: FluidDiagnostics::default(),
        })
    }

    #[inline]
    pub fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        (z * self.ny + y) * self.nx + x
    }

    #[inline]
    pub fn sample_velocity(&self, px: f32, py: f32, pz: f32) -> [f32; 3] {
        [
            sample_trilinear_slice(self.ux.front(), self.nx, self.ny, self.nz, self.dx, px, py, pz),
            sample_trilinear_slice(self.uy.front(), self.nx, self.ny, self.nz, self.dx, px, py, pz),
            sample_trilinear_slice(self.uz.front(), self.nx, self.ny, self.nz, self.dx, px, py, pz),
        ]
    }

    #[inline]
    pub fn sample_shear(&self, px: f32, py: f32, pz: f32) -> f32 {
        sample_trilinear_slice(&self.shear, self.nx, self.ny, self.nz, self.dx, px, py, pz)
    }

    pub fn apply_boundary_conditions(&mut self) {
        if self.boundary == FluidBoundary::Periodic {
            return;
        }
        let nx = self.nx;
        let ny = self.ny;
        let nz = self.nz;
        let plane = nx * ny;
        let lid_ux = match self.boundary {
            FluidBoundary::DrivenLid { lid_ux } => lid_ux,
            _ => 0.0,
        };
        let ux = self.ux.front_mut();
        let uy = self.uy.front_mut();
        let uz = self.uz.front_mut();

        // Zero Z=0 and Z=nz-1 faces
        for &z in &[0usize, nz - 1] {
            let base = z * plane;
            ux[base..base + plane].fill(0.0);
            uy[base..base + plane].fill(0.0);
            uz[base..base + plane].fill(0.0);
        }
        // Interior Z planes: Y=0, Y=ny-1, X=0, X=nx-1
        for z in 1..(nz - 1) {
            let zb = z * plane;
            // Y = 0
            ux[zb..zb + nx].fill(0.0);
            uy[zb..zb + nx].fill(0.0);
            uz[zb..zb + nx].fill(0.0);
            // Y = ny - 1 (lid)
            let top = zb + (ny - 1) * nx;
            ux[top] = 0.0;
            ux[top + 1..top + nx - 1].fill(lid_ux);
            ux[top + nx - 1] = 0.0;
            uy[top..top + nx].fill(0.0);
            uz[top..top + nx].fill(0.0);
            // X = 0 and X = nx - 1
            for y in 1..(ny - 1) {
                let row = zb + y * nx;
                ux[row] = 0.0;
                uy[row] = 0.0;
                uz[row] = 0.0;
                ux[row + nx - 1] = 0.0;
                uy[row + nx - 1] = 0.0;
                uz[row + nx - 1] = 0.0;
            }
        }
    }

    /// Advance 3D incompressible Navier-Stokes by `dt` using Chorin-Stam operator splitting
    /// (implicit diffusion -> semi-Lagrangian advection -> warm-started discrete-adjoint projection).
    pub fn step(&mut self, dt: f32, pressure_iters: usize) -> QResult<FluidDiagnostics> {
        if dt <= 0.0 || !dt.is_finite() {
            return Err(QmorphError::InvalidArgument("fluid dt must be positive finite".into()));
        }

        // 1. Implicit viscous diffusion (branchless Red-Black Gauss-Seidel)
        if self.viscosity > 0.0 {
            self.diffuse_velocity(dt, 6);
        }

        // 2. Semi-Lagrangian self-advection
        self.advect_velocity(dt);
        self.apply_boundary_conditions();

        // 3. Warm-started discrete-adjoint pressure-Poisson projection enforcing div_b(u) ~ 0
        self.project(pressure_iters.max(12));
        self.apply_boundary_conditions();

        // 4. Shear-rate tensor magnitude & numerical stability diagnostics
        let diag = self.compute_diagnostics(dt)?;
        self.diagnostics = diag;
        Ok(diag)
    }

    fn diffuse_velocity(&mut self, dt: f32, iters: usize) {
        let a = dt * self.viscosity / (self.dx * self.dx);
        let inv_diag = 1.0 / (1.0 + 6.0 * a);
        let nx = self.nx;
        let ny = self.ny;
        let nz = self.nz;
        let plane = nx * ny;
        let periodic = self.boundary == FluidBoundary::Periodic;
        let (z0, z1) = if periodic { (0, nz) } else { (1, nz - 1) };
        let (y0, y1) = if periodic { (0, ny) } else { (1, ny - 1) };
        let (x0, x1) = if periodic { (0, nx) } else { (1, nx - 1) };

        for buf in [&mut self.ux, &mut self.uy, &mut self.uz] {
            let (rhs, x_sol) = buf.split_mut();
            x_sol.copy_from_slice(rhs);

            for _ in 0..iters {
                for color in 0..2 {
                    if !periodic {
                        // Branchless interior non-periodic fast path (no x==0/x+1==nx checks!)
                        for z in 1..(nz - 1) {
                            let z_off = z * plane;
                            let zm_off = z_off - plane;
                            let zp_off = z_off + plane;
                            for y in 1..(ny - 1) {
                                let row = z_off + y * nx;
                                let ym_row = row - nx;
                                let yp_row = row + nx;
                                let zm_row = zm_off + y * nx;
                                let zp_row = zp_off + y * nx;
                                let mut x = 1 + ((1 + y + z + color) & 1);
                                while x < nx - 1 {
                                    let c = row + x;
                                    let sum_nb = x_sol[c - 1]
                                        + x_sol[c + 1]
                                        + x_sol[ym_row + x]
                                        + x_sol[yp_row + x]
                                        + x_sol[zm_row + x]
                                        + x_sol[zp_row + x];
                                    x_sol[c] = (rhs[c] + a * sum_nb) * inv_diag;
                                    x += 2;
                                }
                            }
                        }
                    } else {
                        for z in z0..z1 {
                            let zm_off = (if z == 0 { nz - 1 } else { z - 1 }) * plane;
                            let zp_off = (if z + 1 == nz { 0 } else { z + 1 }) * plane;
                            let z_off = z * plane;
                            for y in y0..y1 {
                                let ym_row = z_off + (if y == 0 { ny - 1 } else { y - 1 }) * nx;
                                let yp_row = z_off + (if y + 1 == ny { 0 } else { y + 1 }) * nx;
                                let row = z_off + y * nx;
                                let zm_row = zm_off + y * nx;
                                let zp_row = zp_off + y * nx;

                                let mut x = x0 + ((x0 + y + z + color) & 1);
                                while x < x1 {
                                    let xm = if x == 0 { nx - 1 } else { x - 1 };
                                    let xp = if x + 1 == nx { 0 } else { x + 1 };
                                    let c = row + x;
                                    let sum_nb = x_sol[row + xm]
                                        + x_sol[row + xp]
                                        + x_sol[ym_row + x]
                                        + x_sol[yp_row + x]
                                        + x_sol[zm_row + x]
                                        + x_sol[zp_row + x];
                                    x_sol[c] = (rhs[c] + a * sum_nb) * inv_diag;
                                    x += 2;
                                }
                            }
                        }
                    }
                }
            }
            buf.swap();
        }
        self.apply_boundary_conditions();
    }

    pub fn advect_velocity(&mut self, dt: f32) {
        let nx = self.nx;
        let ny = self.ny;
        let nz = self.nz;
        let dx = self.dx;
        let plane = nx * ny;
        let lx = (nx as f32) * dx;
        let ly = (ny as f32) * dx;
        let lz = (nz as f32) * dx;
        let periodic = self.boundary == FluidBoundary::Periodic;
        let parallel = nx * ny * nz >= PARALLEL_FLUID_THRESHOLD;

        let (ux0, ux1) = self.ux.split_mut();
        let (uy0, uy1) = self.uy.split_mut();
        let (uz0, uz1) = self.uz.split_mut();

        let advect_plane = |z: usize, ox: &mut [f32], oy: &mut [f32], oz: &mut [f32]| {
            let z_pos = (z as f32) * dx;
            let z_base = z * plane;
            for y in 0..ny {
                let y_pos = (y as f32) * dx;
                let row = y * nx;
                for x in 0..nx {
                    let i = z_base + row + x;
                    let mut bx = (x as f32) * dx - dt * ux0[i];
                    let mut by = y_pos - dt * uy0[i];
                    let mut bz = z_pos - dt * uz0[i];
                    if periodic {
                        bx = bx.rem_euclid(lx);
                        by = by.rem_euclid(ly);
                        bz = bz.rem_euclid(lz);
                    }
                    let loc = row + x;
                    ox[loc] = sample_trilinear_slice(ux0, nx, ny, nz, dx, bx, by, bz);
                    oy[loc] = sample_trilinear_slice(uy0, nx, ny, nz, dx, bx, by, bz);
                    oz[loc] = sample_trilinear_slice(uz0, nx, ny, nz, dx, bx, by, bz);
                }
            }
        };

        if parallel {
            ux1.par_chunks_mut(plane)
                .zip(uy1.par_chunks_mut(plane))
                .zip(uz1.par_chunks_mut(plane))
                .enumerate()
                .for_each(|(z, ((ox, oy), oz))| advect_plane(z, ox, oy, oz));
        } else {
            for (z, ((ox, oy), oz)) in ux1
                .chunks_mut(plane)
                .zip(uy1.chunks_mut(plane))
                .zip(uz1.chunks_mut(plane))
                .enumerate()
            {
                advect_plane(z, ox, oy, oz);
            }
        }

        self.ux.swap();
        self.uy.swap();
        self.uz.swap();
    }

    fn compute_divergence_rhs(&mut self) {
        let nx = self.nx;
        let ny = self.ny;
        let nz = self.nz;
        let dx = self.dx;
        let plane = nx * ny;
        let periodic = self.boundary == FluidBoundary::Periodic;
        let ux = self.ux.front();
        let uy = self.uy.front();
        let uz = self.uz.front();

        self.divergence.clear_zero();
        let (z0, z1) = if periodic { (0, nz) } else { (1, nz - 1) };
        let (y0, y1) = if periodic { (0, ny) } else { (1, ny - 1) };
        let (x0, x1) = if periodic { (0, nx) } else { (1, nx - 1) };

        for z in z0..z1 {
            let zm_off = (if z == 0 { nz - 1 } else { z - 1 }) * plane;
            let z_off = z * plane;
            for y in y0..y1 {
                let ym_row = z_off + (if y == 0 { ny - 1 } else { y - 1 }) * nx;
                let row = z_off + y * nx;
                let zm_row = zm_off + y * nx;
                for x in x0..x1 {
                    let xm = if x == 0 { nx - 1 } else { x - 1 };
                    let c = row + x;
                    // -(div_b(u)) * dx^2 = -((ux[c]-ux[xm]) + (uy[c]-uy[ym]) + (uz[c]-uz[zm])) * dx
                    let d = (ux[c] - ux[row + xm])
                        + (uy[c] - uy[ym_row + x])
                        + (uz[c] - uz[zm_row + x]);
                    self.divergence[c] = -d * dx;
                }
            }
        }
    }

    fn project(&mut self, iters: usize) {
        let nx = self.nx;
        let ny = self.ny;
        let nz = self.nz;
        let dx = self.dx;
        let plane = nx * ny;
        let periodic = self.boundary == FluidBoundary::Periodic;
        let inv_dx = 1.0 / dx;

        self.compute_divergence_rhs();

        // Warm-started Red-Black SOR (retaining previous pressure saves iterations!)
        let omega = 1.50f32;
        let one_minus_omega = 1.0 - omega;
        let omega_sixth = omega * (1.0 / 6.0);
        let (z0, z1) = if periodic { (0, nz) } else { (1, nz - 1) };
        let (y0, y1) = if periodic { (0, ny) } else { (1, ny - 1) };
        let (x0, x1) = if periodic { (0, nx) } else { (1, nx - 1) };

        let p = self.pressure.as_mut_slice();
        let div = self.divergence.as_slice();

        for _ in 0..iters {
            for color in 0..2 {
                if !periodic {
                    // Branchless non-periodic interior SOR sweep
                    for z in 1..(nz - 1) {
                        let z_off = z * plane;
                        let zm_off = z_off - plane;
                        let zp_off = z_off + plane;
                        for y in 1..(ny - 1) {
                            let row = z_off + y * nx;
                            let ym_row = row - nx;
                            let yp_row = row + nx;
                            let zm_row = zm_off + y * nx;
                            let zp_row = zp_off + y * nx;

                            let mut x = 1 + ((1 + y + z + color) & 1);
                            while x < nx - 1 {
                                let c = row + x;
                                let sum_nb = p[c - 1]
                                    + p[c + 1]
                                    + p[ym_row + x]
                                    + p[yp_row + x]
                                    + p[zm_row + x]
                                    + p[zp_row + x];
                                p[c] = one_minus_omega * p[c] + omega_sixth * (div[c] + sum_nb);
                                x += 2;
                            }
                        }
                    }
                } else {
                    for z in z0..z1 {
                        let zm_off = (if z == 0 { nz - 1 } else { z - 1 }) * plane;
                        let zp_off = (if z + 1 == nz { 0 } else { z + 1 }) * plane;
                        let z_off = z * plane;
                        for y in y0..y1 {
                            let ym_row = z_off + (if y == 0 { ny - 1 } else { y - 1 }) * nx;
                            let yp_row = z_off + (if y + 1 == ny { 0 } else { y + 1 }) * nx;
                            let row = z_off + y * nx;
                            let zm_row = zm_off + y * nx;
                            let zp_row = zp_off + y * nx;

                            let mut x = x0 + ((x0 + y + z + color) & 1);
                            while x < x1 {
                                let xm = if x == 0 { nx - 1 } else { x - 1 };
                                let xp = if x + 1 == nx { 0 } else { x + 1 };
                                let c = row + x;
                                let sum_nb = p[row + xm]
                                    + p[row + xp]
                                    + p[ym_row + x]
                                    + p[yp_row + x]
                                    + p[zm_row + x]
                                    + p[zp_row + x];
                                p[c] = one_minus_omega * p[c] + omega_sixth * (div[c] + sum_nb);
                                x += 2;
                            }
                        }
                    }
                }
            }

            if !periodic {
                for z in 0..nz {
                    let zb = z * plane;
                    for y in 0..ny {
                        let i0 = zb + y * nx;
                        p[i0] = p[i0 + 1];
                        p[i0 + nx - 1] = p[i0 + nx - 2];
                    }
                    for x in 0..nx {
                        p[zb + x] = p[zb + nx + x];
                        p[zb + (ny - 1) * nx + x] = p[zb + (ny - 2) * nx + x];
                    }
                }
                for i in 0..plane {
                    p[i] = p[plane + i];
                    p[(nz - 1) * plane + i] = p[(nz - 2) * plane + i];
                }
            }
        }

        // Remove constant gauge drift from warm-started pressure
        let mean_p = p.iter().copied().sum::<f32>() / (p.len() as f32);
        if mean_p.abs() > 1e-4 {
            for v in p.iter_mut() {
                *v -= mean_p;
            }
        }

        // Subtract forward pressure gradient grad_f(p)
        let p = self.pressure.as_slice();
        let ux_mut = self.ux.front_mut();
        let uy_mut = self.uy.front_mut();
        let uz_mut = self.uz.front_mut();

        for z in z0..z1 {
            let zp_off = (if z + 1 == nz { 0 } else { z + 1 }) * plane;
            let z_off = z * plane;
            for y in y0..y1 {
                let yp_row = z_off + (if y + 1 == ny { 0 } else { y + 1 }) * nx;
                let row = z_off + y * nx;
                let zp_row = zp_off + y * nx;
                for x in x0..x1 {
                    let xp = if x + 1 == nx { 0 } else { x + 1 };
                    let c = row + x;
                    let pc = p[c];
                    ux_mut[c] -= (p[row + xp] - pc) * inv_dx;
                    uy_mut[c] -= (p[yp_row + x] - pc) * inv_dx;
                    uz_mut[c] -= (p[zp_row + x] - pc) * inv_dx;
                }
            }
        }
    }

    /// AVX2+FMA-accelerated Conjugate Gradient (CG) pressure-Poisson solver for high-accuracy
    /// divergence-free projection: solves `(-L) p = -div_b(u) * dx^2` to relative tolerance `tol`.
    /// Returns `(iterations_used, final_residual_norm)`.
    pub fn project_conjugate_gradient(
        &mut self,
        max_iters: usize,
        tol: f32,
        backend: SimdBackend,
    ) -> (usize, f32) {
        let nx = self.nx;
        let ny = self.ny;
        let nz = self.nz;
        let plane = nx * ny;
        let len = nx * ny * nz;
        let periodic = self.boundary == FluidBoundary::Periodic;
        let inv_dx = 1.0 / self.dx;

        self.compute_divergence_rhs();
        // RHS b = -divergence (since (-L) p = div_b(u)*dx^2 has SPD operator (-L))
        let mut r = vec![0.0f32; len];
        let mut d = vec![0.0f32; len];
        let mut ad = vec![0.0f32; len];
        self.pressure.clear_zero();

        for i in 0..len {
            r[i] = -self.divergence[i];
            d[i] = r[i];
        }

        let apply_neg_lap = |src: &[f32], dst: &mut [f32]| {
            dst.fill(0.0);
            let (z0, z1) = if periodic { (0, nz) } else { (1, nz - 1) };
            let (y0, y1) = if periodic { (0, ny) } else { (1, ny - 1) };
            let (x0, x1) = if periodic { (0, nx) } else { (1, nx - 1) };
            for z in z0..z1 {
                let zm = if z == 0 { nz - 1 } else { z - 1 };
                let zp = if z + 1 == nz { 0 } else { z + 1 };
                for y in y0..y1 {
                    let ym = if y == 0 { ny - 1 } else { y - 1 };
                    let yp = if y + 1 == ny { 0 } else { y + 1 };
                    for x in x0..x1 {
                        let xm = if x == 0 { nx - 1 } else { x - 1 };
                        let xp = if x + 1 == nx { 0 } else { x + 1 };
                        let c = z * plane + y * nx + x;
                        let nb = src[z * plane + y * nx + xm]
                            + src[z * plane + y * nx + xp]
                            + src[z * plane + ym * nx + x]
                            + src[z * plane + yp * nx + x]
                            + src[zm * plane + y * nx + x]
                            + src[zp * plane + y * nx + x];
                        dst[c] = 6.0 * src[c] - nb;
                    }
                }
            }
        };

        let mut rr = dot_f32(backend, &r, &r);
        let mut iters_used = 0usize;
        let tol_sq = tol * tol;

        for it in 0..max_iters {
            if rr <= tol_sq {
                break;
            }
            iters_used = it + 1;
            apply_neg_lap(&d, &mut ad);
            let dad = dot_f32(backend, &d, &ad);
            if dad.abs() <= 1e-20 {
                break;
            }
            let alpha = rr / dad;
            axpy_f32(backend, alpha, &d, self.pressure.as_mut_slice());
            axpy_f32(backend, -alpha, &ad, &mut r);
            let rr_next = dot_f32(backend, &r, &r);
            let beta = rr_next / rr.max(1e-20);
            for i in 0..len {
                d[i] = r[i] + beta * d[i];
            }
            rr = rr_next;
        }

        // Subtract forward gradient
        let (z0, z1) = if periodic { (0, nz) } else { (1, nz - 1) };
        let (y0, y1) = if periodic { (0, ny) } else { (1, ny - 1) };
        let (x0, x1) = if periodic { (0, nx) } else { (1, nx - 1) };
        let p = self.pressure.as_slice();
        let ux_mut = self.ux.front_mut();
        let uy_mut = self.uy.front_mut();
        let uz_mut = self.uz.front_mut();
        for z in z0..z1 {
            let zp = if z + 1 == nz { 0 } else { z + 1 };
            for y in y0..y1 {
                let yp = if y + 1 == ny { 0 } else { y + 1 };
                for x in x0..x1 {
                    let xp = if x + 1 == nx { 0 } else { x + 1 };
                    let c = z * plane + y * nx + x;
                    let pc = p[c];
                    ux_mut[c] -= (p[z * plane + y * nx + xp] - pc) * inv_dx;
                    uy_mut[c] -= (p[z * plane + yp * nx + x] - pc) * inv_dx;
                    uz_mut[c] -= (p[zp * plane + y * nx + x] - pc) * inv_dx;
                }
            }
        }
        (iters_used, rr.sqrt())
    }

    fn compute_diagnostics(&mut self, dt: f32) -> QResult<FluidDiagnostics> {
        let nx = self.nx;
        let ny = self.ny;
        let nz = self.nz;
        let dx = self.dx;
        let plane = nx * ny;
        let inv_dx = 1.0 / dx;
        let inv_2dx = 0.5 * inv_dx;
        let periodic = self.boundary == FluidBoundary::Periodic;
        let dv = (dx as f64).powi(3);
        let ux = self.ux.front();
        let uy = self.uy.front();
        let uz = self.uz.front();

        let mut max_v2 = 0.0f32;
        let mut max_div = 0.0f32;
        let mut sum_shear = 0.0f64;
        let mut ke = 0.0f64;

        for z in 0..nz {
            let zm_off = (if periodic && z == 0 { nz - 1 } else { z.saturating_sub(1) }) * plane;
            let zp_off = (if periodic && z + 1 == nz { 0 } else { (z + 1).min(nz - 1) }) * plane;
            let z_off = z * plane;
            for y in 0..ny {
                let ym_row = z_off + (if periodic && y == 0 { ny - 1 } else { y.saturating_sub(1) }) * nx;
                let yp_row = z_off + (if periodic && y + 1 == ny { 0 } else { (y + 1).min(ny - 1) }) * nx;
                let row = z_off + y * nx;
                let zm_row = zm_off + y * nx;
                let zp_row = zp_off + y * nx;

                let interior_yz = periodic || (y > 1 && y < ny - 1 && z > 1 && z < nz - 1);
                for x in 0..nx {
                    let xm = if periodic && x == 0 { nx - 1 } else { x.saturating_sub(1) };
                    let xp = if periodic && x + 1 == nx { 0 } else { (x + 1).min(nx - 1) };
                    let c = row + x;
                    let vx = ux[c];
                    let vy = uy[c];
                    let vz = uz[c];
                    if !vx.is_finite() || !vy.is_finite() || !vz.is_finite() {
                        return Err(QmorphError::NumericInstability(
                            "NaN/Inf detected in Navier-Stokes velocity field".into(),
                        ));
                    }
                    let v2 = vx * vx + vy * vy + vz * vz;
                    if v2 > max_v2 {
                        max_v2 = v2;
                    }
                    ke += 0.5 * (v2 as f64) * dv;

                    let dudx = (ux[row + xp] - ux[row + xm]) * inv_2dx;
                    let dudy = (ux[yp_row + x] - ux[ym_row + x]) * inv_2dx;
                    let dudz = (ux[zp_row + x] - ux[zm_row + x]) * inv_2dx;
                    let dvdx = (uy[row + xp] - uy[row + xm]) * inv_2dx;
                    let dvdy = (uy[yp_row + x] - uy[ym_row + x]) * inv_2dx;
                    let dvdz = (uy[zp_row + x] - uy[zm_row + x]) * inv_2dx;
                    let dwdx = (uz[row + xp] - uz[row + xm]) * inv_2dx;
                    let dwdy = (uz[yp_row + x] - uz[ym_row + x]) * inv_2dx;
                    let dwdz = (uz[zp_row + x] - uz[zm_row + x]) * inv_2dx;

                    if interior_yz && (periodic || (x > 1 && x < nx - 1)) {
                        let div_b = ((vx - ux[row + xm]) + (vy - uy[ym_row + x]) + (vz - uz[zm_row + x])) * inv_dx;
                        let ad = div_b.abs();
                        if ad > max_div {
                            max_div = ad;
                        }
                    }

                    let sxy = 0.5 * (dudy + dvdx);
                    let sxz = 0.5 * (dudz + dwdx);
                    let syz = 0.5 * (dvdz + dwdy);
                    let shear = (2.0 * (dudx * dudx + dvdy * dvdy + dwdz * dwdz)
                        + 4.0 * (sxy * sxy + sxz * sxz + syz * syz))
                    .sqrt();
                    self.shear[c] = shear;
                    sum_shear += shear as f64;
                }
            }
        }

        let max_v = max_v2.sqrt();
        let total = (nx * ny * nz) as f64;
        Ok(FluidDiagnostics {
            max_velocity: max_v,
            cfl_number: max_v * dt / dx,
            max_divergence: max_div,
            mean_shear: (sum_shear / total) as f32,
            kinetic_energy: ke,
        })
    }
}
