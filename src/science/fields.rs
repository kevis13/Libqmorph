//! 3D Scalar PDE Fields: Heat/Nutrient/Enzyme Diffusion and Gray-Scott Reaction-Diffusion.
//! Uses 64-byte cache-aligned double buffers, hoisted AVX2+FMA stencils, and adaptive
//! multithreading (single-threaded L1/L2-hot below 32^3 voxels; Rayon parallel above).

use crate::error::{QResult, QmorphError};
use crate::memory::{DoubleBuffer, MemoryTracker};
use crate::platform::SimdBackend;
#[cfg(not(target_arch = "x86_64"))]
use crate::science::simd::diffuse_row_3d_f32;
use crate::science::simd::{gray_scott_row_f32, host_has_avx2_fma};
use rayon::prelude::*;
use std::sync::Arc;

const PARALLEL_VOXEL_THRESHOLD: usize = 32_768;
const MAX_GRID_VOXELS: usize = 256 * 256 * 256;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BoundaryCondition {
    Neumann,
    Dirichlet(f32),
    Periodic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldKind {
    Nutrient = 0,
    Enzyme = 1,
    Heat = 2,
    ChemicalV = 3,
}

pub struct ScalarFieldGrid {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub dx: f32,
    pub nutrient: DoubleBuffer<f32>,
    pub enzyme: DoubleBuffer<f32>,
    pub heat: DoubleBuffer<f32>,
    pub gs_u: DoubleBuffer<f32>,
    pub gs_v: DoubleBuffer<f32>,
}

impl ScalarFieldGrid {
    pub fn new(
        nx: usize,
        ny: usize,
        nz: usize,
        dx: f32,
        tracker: Option<Arc<MemoryTracker>>,
    ) -> QResult<Self> {
        if nx < 4 || ny < 4 || nz < 4 || dx <= 0.0 || !dx.is_finite() {
            return Err(QmorphError::InvalidArgument(
                "grid dimensions must be >= 4 and dx > 0".into(),
            ));
        }
        let len = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or_else(|| QmorphError::InvalidArgument("grid voxel count overflow".into()))?;
        if len > MAX_GRID_VOXELS {
            return Err(QmorphError::InvalidArgument(format!(
                "grid voxel count {} exceeds maximum {}",
                len, MAX_GRID_VOXELS
            )));
        }

        let nutrient = DoubleBuffer::from_val(len, 0.75, tracker.clone())?;
        let enzyme = DoubleBuffer::new_zeroed(len, tracker.clone())?;
        let heat = DoubleBuffer::from_val(len, 0.2, tracker.clone())?;
        let gs_u = DoubleBuffer::from_val(len, 1.0, tracker.clone())?;
        let mut gs_v = DoubleBuffer::new_zeroed(len, tracker)?;

        let cx = nx / 2;
        let cy = ny / 2;
        let cz = nz / 2;
        for z in cz.saturating_sub(1)..=(cz + 1).min(nz - 1) {
            for y in cy.saturating_sub(1)..=(cy + 1).min(ny - 1) {
                for x in cx.saturating_sub(1)..=(cx + 1).min(nx - 1) {
                    let idx = (z * ny + y) * nx + x;
                    gs_v.front_mut()[idx] = 0.25;
                }
            }
        }

        Ok(Self {
            nx,
            ny,
            nz,
            dx,
            nutrient,
            enzyme,
            heat,
            gs_u,
            gs_v,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.nx * self.ny * self.nz
    }

    #[inline]
    pub fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        (z * self.ny + y) * self.nx + x
    }

    pub fn field_front(&self, kind: FieldKind) -> &[f32] {
        match kind {
            FieldKind::Nutrient => self.nutrient.front(),
            FieldKind::Enzyme => self.enzyme.front(),
            FieldKind::Heat => self.heat.front(),
            FieldKind::ChemicalV => self.gs_v.front(),
        }
    }

    pub fn field_front_mut(&mut self, kind: FieldKind) -> &mut [f32] {
        match kind {
            FieldKind::Nutrient => self.nutrient.front_mut(),
            FieldKind::Enzyme => self.enzyme.front_mut(),
            FieldKind::Heat => self.heat.front_mut(),
            FieldKind::ChemicalV => self.gs_v.front_mut(),
        }
    }

    pub fn deposit_normalized(&mut self, kind: FieldKind, rx: f32, ry: f32, rz: f32, val: f32) -> QResult<()> {
        if !rx.is_finite() || !ry.is_finite() || !rz.is_finite() || !val.is_finite() {
            return Err(QmorphError::InvalidArgument("non-finite field deposit".into()));
        }
        let cx = (rx.clamp(0.0, 1.0) * (self.nx - 1) as f32).round() as isize;
        let cy = (ry.clamp(0.0, 1.0) * (self.ny - 1) as f32).round() as isize;
        let cz = (rz.clamp(0.0, 1.0) * (self.nz - 1) as f32).round() as isize;
        let nx_u = self.nx;
        let ny_u = self.ny;
        let nx = nx_u as isize;
        let ny = ny_u as isize;
        let nz = self.nz as isize;
        let buf = self.field_front_mut(kind);

        for dz in -1..=1 {
            let z = (cz + dz).clamp(0, nz - 1) as usize;
            for dy in -1..=1 {
                let y = (cy + dy).clamp(0, ny - 1) as usize;
                for dx in -1..=1 {
                    let x = (cx + dx).clamp(0, nx - 1) as usize;
                    let r2 = (dx * dx + dy * dy + dz * dz) as f32;
                    let w = (-0.5 * r2).exp();
                    let idx = (z * ny_u + y) * nx_u + x;
                    buf[idx] = (buf[idx] + val * w).clamp(0.0, 4.0);
                }
            }
        }
        Ok(())
    }

    #[inline]
    pub fn sample_trilinear(&self, kind: FieldKind, px: f32, py: f32, pz: f32) -> f32 {
        let data = self.field_front(kind);
        sample_trilinear_slice(data, self.nx, self.ny, self.nz, self.dx, px, py, pz)
    }

    /// Fast direct central-difference voxel gradient (6 indexed reads vs 48 trilinear loads).
    #[inline]
    pub fn sample_gradient(&self, kind: FieldKind, px: f32, py: f32, pz: f32) -> [f32; 3] {
        let data = self.field_front(kind);
        let nx = self.nx;
        let ny = self.ny;
        let nz = self.nz;
        let inv_dx = 1.0 / self.dx;
        let ix = ((px * inv_dx).round() as isize).clamp(0, nx as isize - 1) as usize;
        let iy = ((py * inv_dx).round() as isize).clamp(0, ny as isize - 1) as usize;
        let iz = ((pz * inv_dx).round() as isize).clamp(0, nz as isize - 1) as usize;

        let xm = ix.saturating_sub(1);
        let xp = (ix + 1).min(nx - 1);
        let ym = iy.saturating_sub(1);
        let yp = (iy + 1).min(ny - 1);
        let zm = iz.saturating_sub(1);
        let zp = (iz + 1).min(nz - 1);

        let inv2h = 0.5 * inv_dx;
        let plane = nx * ny;
        let gx = (data[iz * plane + iy * nx + xp] - data[iz * plane + iy * nx + xm]) * inv2h;
        let gy = (data[iz * plane + yp * nx + ix] - data[iz * plane + ym * nx + ix]) * inv2h;
        let gz = (data[zp * plane + iy * nx + ix] - data[zm * plane + iy * nx + ix]) * inv2h;
        [gx, gy, gz]
    }

    #[inline]
    pub fn extract_conservative(&mut self, kind: FieldKind, px: f32, py: f32, pz: f32, requested: f32) -> f32 {
        if requested <= 0.0 {
            return 0.0;
        }
        let inv_dx = 1.0 / self.dx;
        let ix = ((px * inv_dx).floor() as isize).clamp(0, self.nx as isize - 1) as usize;
        let iy = ((py * inv_dx).floor() as isize).clamp(0, self.ny as isize - 1) as usize;
        let iz = ((pz * inv_dx).floor() as isize).clamp(0, self.nz as isize - 1) as usize;
        let idx = self.idx(ix, iy, iz);
        let buf = self.field_front_mut(kind);
        let taken = buf[idx].min(requested).max(0.0);
        buf[idx] -= taken;
        taken
    }

    #[inline]
    pub fn add_voxel_conservative(&mut self, kind: FieldKind, px: f32, py: f32, pz: f32, amount: f32) {
        if amount <= 0.0 || !amount.is_finite() {
            return;
        }
        let inv_dx = 1.0 / self.dx;
        let ix = ((px * inv_dx).floor() as isize).clamp(0, self.nx as isize - 1) as usize;
        let iy = ((py * inv_dx).floor() as isize).clamp(0, self.ny as isize - 1) as usize;
        let iz = ((pz * inv_dx).floor() as isize).clamp(0, self.nz as isize - 1) as usize;
        let idx = self.idx(ix, iy, iz);
        self.field_front_mut(kind)[idx] += amount;
    }

    /// Explicit 3D diffusion step with automatic Fourier sub-stepping, adaptive threading, and SIMD.
    pub fn step_diffusion_field(
        buf: &mut DoubleBuffer<f32>,
        nx: usize,
        ny: usize,
        nz: usize,
        dx: f32,
        diffusivity: f32,
        dt: f32,
        bc: BoundaryCondition,
        backend: SimdBackend,
    ) -> QResult<()> {
        if diffusivity < 0.0 || dt <= 0.0 || !diffusivity.is_finite() || !dt.is_finite() {
            return Err(QmorphError::InvalidArgument("invalid diffusion parameters".into()));
        }
        if diffusivity == 0.0 {
            return Ok(());
        }
        let r_total = diffusivity * dt / (dx * dx);
        let substeps = ((r_total / 0.15).ceil() as usize).max(1);
        if substeps > 64 {
            return Err(QmorphError::NumericInstability(format!(
                "diffusion Fourier number {} requires {} substeps (>64 limit)",
                r_total, substeps
            )));
        }
        let coeff = r_total / (substeps as f32);
        let plane = nx * ny;
        let parallel = nx * ny * nz >= PARALLEL_VOXEL_THRESHOLD;
        let use_avx2 = backend == SimdBackend::Avx2Fma && host_has_avx2_fma();

        let (bc_mode, dirichlet_val) = match bc {
            BoundaryCondition::Neumann => (0u8, 0.0f32),
            BoundaryCondition::Dirichlet(v) => (1u8, v),
            BoundaryCondition::Periodic => (2u8, 0.0f32),
        };

        let process_plane = |z: usize, src: &[f32], out_plane: &mut [f32]| {
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe {
                    crate::science::simd::diffuse_plane_3d_f32_avx2(
                        src,
                        out_plane,
                        z,
                        nx,
                        ny,
                        nz,
                        coeff,
                        bc_mode,
                        dirichlet_val,
                    );
                }
                return;
            }
            let _ = (use_avx2, bc_mode, dirichlet_val);

            let zm_z = match bc {
                BoundaryCondition::Periodic => if z == 0 { nz - 1 } else { z - 1 },
                _ => z.saturating_sub(1),
            };
            let zp_z = match bc {
                BoundaryCondition::Periodic => if z + 1 == nz { 0 } else { z + 1 },
                _ => (z + 1).min(nz - 1),
            };

            for y in 0..ny {
                let row_off = y * nx;
                if let BoundaryCondition::Dirichlet(bval) = bc {
                    if z == 0 || z == nz - 1 || y == 0 || y == ny - 1 {
                        out_plane[row_off..row_off + nx].fill(bval);
                        continue;
                    }
                }
                let ym_y = match bc {
                    BoundaryCondition::Periodic => if y == 0 { ny - 1 } else { y - 1 },
                    _ => y.saturating_sub(1),
                };
                let yp_y = match bc {
                    BoundaryCondition::Periodic => if y + 1 == ny { 0 } else { y + 1 },
                    _ => (y + 1).min(ny - 1),
                };

                let c_row = &src[z * plane + row_off..z * plane + row_off + nx];
                let ym_row = &src[z * plane + ym_y * nx..z * plane + ym_y * nx + nx];
                let yp_row = &src[z * plane + yp_y * nx..z * plane + yp_y * nx + nx];
                let zm_row = &src[zm_z * plane + row_off..zm_z * plane + row_off + nx];
                let zp_row = &src[zp_z * plane + row_off..zp_z * plane + row_off + nx];
                let out_row = &mut out_plane[row_off..row_off + nx];

                #[cfg(target_arch = "x86_64")]
                crate::science::simd::diffuse_row_3d_f32_scalar(
                    &c_row[1..nx - 1],
                    &c_row[0..nx - 2],
                    &c_row[2..nx],
                    &ym_row[1..nx - 1],
                    &yp_row[1..nx - 1],
                    &zm_row[1..nx - 1],
                    &zp_row[1..nx - 1],
                    coeff,
                    &mut out_row[1..nx - 1],
                );
                #[cfg(not(target_arch = "x86_64"))]
                diffuse_row_3d_f32(
                    backend,
                    &c_row[1..nx - 1],
                    &c_row[0..nx - 2],
                    &c_row[2..nx],
                    &ym_row[1..nx - 1],
                    &yp_row[1..nx - 1],
                    &zm_row[1..nx - 1],
                    &zp_row[1..nx - 1],
                    coeff,
                    &mut out_row[1..nx - 1],
                );

                match bc {
                    BoundaryCondition::Dirichlet(bval) => {
                        out_row[0] = bval;
                        out_row[nx - 1] = bval;
                    }
                    BoundaryCondition::Neumann => {
                        let c0 = c_row[0];
                        out_row[0] = c0 + coeff * (c0 + c_row[1] + ym_row[0] + yp_row[0] + zm_row[0] + zp_row[0] - 6.0 * c0);
                        let cn = c_row[nx - 1];
                        out_row[nx - 1] = cn + coeff * (c_row[nx - 2] + cn + ym_row[nx - 1] + yp_row[nx - 1] + zm_row[nx - 1] + zp_row[nx - 1] - 6.0 * cn);
                    }
                    BoundaryCondition::Periodic => {
                        let c0 = c_row[0];
                        out_row[0] = c0 + coeff * (c_row[nx - 1] + c_row[1] + ym_row[0] + yp_row[0] + zm_row[0] + zp_row[0] - 6.0 * c0);
                        let cn = c_row[nx - 1];
                        out_row[nx - 1] = cn + coeff * (c_row[nx - 2] + c_row[0] + ym_row[nx - 1] + yp_row[nx - 1] + zm_row[nx - 1] + zp_row[nx - 1] - 6.0 * cn);
                    }
                }
            }
        };

        for _ in 0..substeps {
            let (src, dst) = buf.split_mut();
            if parallel {
                dst.par_chunks_mut(plane)
                    .enumerate()
                    .for_each(|(z, out_plane)| process_plane(z, src, out_plane));
            } else {
                for (z, out_plane) in dst.chunks_mut(plane).enumerate() {
                    process_plane(z, src, out_plane);
                }
            }
            buf.swap();
        }
        Ok(())
    }

    /// AVX2+FMA accelerated 3D Gray-Scott reaction-diffusion with adaptive multithreading.
    pub fn step_gray_scott(
        &mut self,
        du: f32,
        dv: f32,
        feed: f32,
        kill: f32,
        dt: f32,
        backend: SimdBackend,
    ) -> QResult<()> {
        let max_d = du.max(dv);
        let r = max_d * dt / (self.dx * self.dx);
        let substeps = ((r / 0.14).ceil() as usize).max(1);
        if substeps > 32 {
            return Err(QmorphError::NumericInstability(
                "Gray-Scott timestep exceeds explicit stability bound".into(),
            ));
        }
        let sub_dt = dt / (substeps as f32);
        let inv_dx2 = 1.0 / (self.dx * self.dx);
        let du_c = sub_dt * du * inv_dx2;
        let dv_c = sub_dt * dv * inv_dx2;
        let fk = feed + kill;
        let nx = self.nx;
        let ny = self.ny;
        let nz = self.nz;
        let plane = nx * ny;
        let use_avx2 = backend == SimdBackend::Avx2Fma && host_has_avx2_fma();
        let parallel = nx * ny * nz >= 4_096;

        let process_plane = |z: usize, u_src: &[f32], v_src: &[f32], uo_plane: &mut [f32], vo_plane: &mut [f32]| {
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe {
                    crate::science::simd::gray_scott_plane_3d_f32_avx2(
                        u_src, v_src, uo_plane, vo_plane, z, nx, ny, nz, du_c, dv_c, feed, fk,
                        sub_dt,
                    );
                }
                return;
            }
            let zm = if z == 0 { nz - 1 } else { z - 1 };
            let zp = if z + 1 == nz { 0 } else { z + 1 };
            for y in 0..ny {
                let ym = if y == 0 { ny - 1 } else { y - 1 };
                let yp = if y + 1 == ny { 0 } else { y + 1 };
                let row = y * nx;

                let uc = &u_src[z * plane + row..z * plane + row + nx];
                let uym = &u_src[z * plane + ym * nx..z * plane + ym * nx + nx];
                let uyp = &u_src[z * plane + yp * nx..z * plane + yp * nx + nx];
                let uzm = &u_src[zm * plane + row..zm * plane + row + nx];
                let uzp = &u_src[zp * plane + row..zp * plane + row + nx];

                let vc = &v_src[z * plane + row..z * plane + row + nx];
                let vym = &v_src[z * plane + ym * nx..z * plane + ym * nx + nx];
                let vyp = &v_src[z * plane + yp * nx..z * plane + yp * nx + nx];
                let vzm = &v_src[zm * plane + row..zm * plane + row + nx];
                let vzp = &v_src[zp * plane + row..zp * plane + row + nx];

                let uo = &mut uo_plane[row..row + nx];
                let vo = &mut vo_plane[row..row + nx];

                // Branchless vectorized interior x in [1..nx-1]
                gray_scott_row_f32(
                    use_avx2,
                    &uc[1..nx - 1], &uc[0..nx - 2], &uc[2..nx], &uym[1..nx - 1], &uyp[1..nx - 1], &uzm[1..nx - 1], &uzp[1..nx - 1],
                    &vc[1..nx - 1], &vc[0..nx - 2], &vc[2..nx], &vym[1..nx - 1], &vyp[1..nx - 1], &vzm[1..nx - 1], &vzp[1..nx - 1],
                    du_c, dv_c, feed, fk, sub_dt,
                    &mut uo[1..nx - 1], &mut vo[1..nx - 1],
                );

                // Periodic x = 0 and x = nx - 1 endpoints
                for &(x, xm, xp) in &[(0usize, nx - 1, 1usize), (nx - 1, nx - 2, 0usize)] {
                    let u = uc[x];
                    let v = vc[x];
                    let lu = uc[xm] + uc[xp] + uym[x] + uyp[x] + uzm[x] + uzp[x] - 6.0 * u;
                    let lv = vc[xm] + vc[xp] + vym[x] + vyp[x] + vzm[x] + vzp[x] - 6.0 * v;
                    let uvv = u * v * v;
                    uo[x] = (u + du_c * lu + sub_dt * (-uvv + feed * (1.0 - u))).clamp(0.0, 1.0);
                    vo[x] = (v + dv_c * lv + sub_dt * (uvv - fk * v)).clamp(0.0, 1.0);
                }
            }
        };

        for _ in 0..substeps {
            let (u_src, u_dst) = self.gs_u.split_mut();
            let (v_src, v_dst) = self.gs_v.split_mut();
            if parallel {
                u_dst
                    .par_chunks_mut(plane)
                    .zip(v_dst.par_chunks_mut(plane))
                    .enumerate()
                    .for_each(|(z, (uo, vo))| process_plane(z, u_src, v_src, uo, vo));
            } else {
                for (z, (uo, vo)) in u_dst.chunks_mut(plane).zip(v_dst.chunks_mut(plane)).enumerate() {
                    process_plane(z, u_src, v_src, uo, vo);
                }
            }
            self.gs_u.swap();
            self.gs_v.swap();
        }
        Ok(())
    }

    pub fn step_all_fields(&mut self, dt: f32, backend: SimdBackend) -> QResult<()> {
        let nx = self.nx;
        let ny = self.ny;
        let nz = self.nz;
        let dx = self.dx;
        Self::step_diffusion_field(&mut self.nutrient, nx, ny, nz, dx, 0.08, dt, BoundaryCondition::Neumann, backend)?;
        Self::step_diffusion_field(&mut self.enzyme, nx, ny, nz, dx, 0.05, dt, BoundaryCondition::Neumann, backend)?;
        Self::step_diffusion_field(&mut self.heat, nx, ny, nz, dx, 0.12, dt, BoundaryCondition::Neumann, backend)?;
        self.step_gray_scott(0.16, 0.08, 0.035, 0.065, dt * 0.5, backend)?;
        Ok(())
    }

    pub fn total_mass(&self, kind: FieldKind) -> f64 {
        self.field_front(kind).iter().map(|&v| v as f64).sum()
    }

    pub fn mean_value(&self, kind: FieldKind) -> f32 {
        (self.total_mass(kind) / self.len() as f64) as f32
    }
}

#[inline]
pub fn sample_trilinear_slice(
    data: &[f32],
    nx: usize,
    ny: usize,
    nz: usize,
    dx: f32,
    px: f32,
    py: f32,
    pz: f32,
) -> f32 {
    let inv_dx = 1.0 / dx;
    let fx = (px * inv_dx).clamp(0.0, (nx - 1) as f32 - 1e-4);
    let fy = (py * inv_dx).clamp(0.0, (ny - 1) as f32 - 1e-4);
    let fz = (pz * inv_dx).clamp(0.0, (nz - 1) as f32 - 1e-4);

    let x0 = fx as usize;
    let y0 = fy as usize;
    let z0 = fz as usize;
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let z1 = (z0 + 1).min(nz - 1);

    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let tz = fz - z0 as f32;

    let plane = nx * ny;
    let r00 = z0 * plane + y0 * nx;
    let r10 = z0 * plane + y1 * nx;
    let r01 = z1 * plane + y0 * nx;
    let r11 = z1 * plane + y1 * nx;

    let c000 = data[r00 + x0];
    let c100 = data[r00 + x1];
    let c010 = data[r10 + x0];
    let c110 = data[r10 + x1];
    let c001 = data[r01 + x0];
    let c101 = data[r01 + x1];
    let c011 = data[r11 + x0];
    let c111 = data[r11 + x1];

    let c00 = c000 + (c100 - c000) * tx;
    let c10 = c010 + (c110 - c010) * tx;
    let c01 = c001 + (c101 - c001) * tx;
    let c11 = c011 + (c111 - c011) * tx;

    let c0 = c00 + (c10 - c00) * ty;
    let c1 = c01 + (c11 - c01) * ty;
    c0 + (c1 - c0) * tz
}
