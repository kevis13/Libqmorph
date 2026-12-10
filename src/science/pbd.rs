//! Position-Based Dynamics (PBD) particle mechanics in cache-aligned Structure-of-Arrays (SoA)
//! layout with O(1) bond lookup, O(N+B) batch death compaction, parallel collision-pair
//! discovery, SIMD integration/velocity update, fluid drag coupling, and boundary constraints.

use crate::error::{QResult, QmorphError};
use crate::memory::{AlignedBuffer, MemoryTracker};
use crate::platform::SimdBackend;
use crate::science::fluid::FluidGrid3D;
use crate::science::simd::{pbd_integrate_f32, pbd_update_vel_f32};
use crate::science::spatial_hash::SpatialHash3D;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

const PARALLEL_PBD_THRESHOLD: usize = 1024;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SpringBond {
    pub a: u32,
    pub b: u32,
    pub rest_len: f32,
    pub stiffness: f32,
}

#[inline]
fn pack_bond_key(lo: u32, hi: u32) -> u64 {
    ((lo as u64) << 32) | (hi as u64)
}

pub struct PbdSystem {
    pub max_particles: usize,
    pub count: usize,
    pub domain_size: [f32; 3],
    pub drag: f32,
    pub x: AlignedBuffer<f32>,
    pub y: AlignedBuffer<f32>,
    pub z: AlignedBuffer<f32>,
    pub prev_x: AlignedBuffer<f32>,
    pub prev_y: AlignedBuffer<f32>,
    pub prev_z: AlignedBuffer<f32>,
    pub vx: AlignedBuffer<f32>,
    pub vy: AlignedBuffer<f32>,
    pub vz: AlignedBuffer<f32>,
    pub inv_mass: AlignedBuffer<f32>,
    pub radius: AlignedBuffer<f32>,
    pub bonds: Vec<SpringBond>,
    bond_index: HashMap<u64, usize>,
    pub spatial_hash: SpatialHash3D,
    collision_pairs: Vec<(usize, usize)>,
    pub last_max_residual: f32,
}

impl PbdSystem {
    pub fn new(
        max_particles: usize,
        domain_size: [f32; 3],
        cell_size: f32,
        tracker: Option<Arc<MemoryTracker>>,
    ) -> QResult<Self> {
        let cap = max_particles.max(16);
        // Ensure spatial hash table_size can accommodate dense 3D domain cells without collisions
        let dom_cells = ((domain_size[0] / cell_size).ceil() as usize + 2)
            .saturating_mul((domain_size[1] / cell_size).ceil() as usize + 2)
            .saturating_mul((domain_size[2] / cell_size).ceil() as usize + 2);
        let table_sz = (cap * 2).max(dom_cells.min(65_536)).max(256);

        Ok(Self {
            max_particles: cap,
            count: 0,
            domain_size,
            drag: 0.96,
            x: AlignedBuffer::new_zeroed(cap, tracker.clone())?,
            y: AlignedBuffer::new_zeroed(cap, tracker.clone())?,
            z: AlignedBuffer::new_zeroed(cap, tracker.clone())?,
            prev_x: AlignedBuffer::new_zeroed(cap, tracker.clone())?,
            prev_y: AlignedBuffer::new_zeroed(cap, tracker.clone())?,
            prev_z: AlignedBuffer::new_zeroed(cap, tracker.clone())?,
            vx: AlignedBuffer::new_zeroed(cap, tracker.clone())?,
            vy: AlignedBuffer::new_zeroed(cap, tracker.clone())?,
            vz: AlignedBuffer::new_zeroed(cap, tracker.clone())?,
            inv_mass: AlignedBuffer::from_val(cap, 1.0, tracker.clone())?,
            radius: AlignedBuffer::from_val(cap, 0.25, tracker.clone())?,
            bonds: Vec::with_capacity(cap * 2),
            bond_index: HashMap::with_capacity(cap * 2),
            spatial_hash: SpatialHash3D::new(cell_size, table_sz, cap, tracker)?,
            collision_pairs: Vec::with_capacity(cap * 4),
            last_max_residual: 0.0,
        })
    }

    /// Rebuild O(1) bond lookup table from `self.bonds` (e.g., after snapshot restore).
    pub fn rebuild_bond_index(&mut self) {
        self.bond_index.clear();
        self.bond_index.reserve(self.bonds.len());
        for (i, b) in self.bonds.iter().enumerate() {
            let (lo, hi) = if b.a < b.b { (b.a, b.b) } else { (b.b, b.a) };
            self.bond_index.insert(pack_bond_key(lo, hi), i);
        }
    }

    pub fn add_particle(
        &mut self,
        pos: [f32; 3],
        vel: [f32; 3],
        mass: f32,
        radius: f32,
    ) -> QResult<usize> {
        if self.count >= self.max_particles {
            return Err(QmorphError::OutOfMemory {
                requested: self.count + 1,
                budget: self.max_particles,
            });
        }
        let i = self.count;
        self.x[i] = pos[0].clamp(radius, (self.domain_size[0] - radius).max(radius));
        self.y[i] = pos[1].clamp(radius, (self.domain_size[1] - radius).max(radius));
        self.z[i] = pos[2].clamp(radius, (self.domain_size[2] - radius).max(radius));
        self.prev_x[i] = self.x[i];
        self.prev_y[i] = self.y[i];
        self.prev_z[i] = self.z[i];
        self.vx[i] = vel[0];
        self.vy[i] = vel[1];
        self.vz[i] = vel[2];
        self.inv_mass[i] = if mass > 0.0 { 1.0 / mass } else { 0.0 };
        self.radius[i] = radius.max(0.05);
        self.count += 1;
        Ok(i)
    }

    /// Swap-remove particle at `idx`, updating bond endpoints and O(1) index consistently.
    pub fn swap_remove_particle(&mut self, idx: usize) {
        if idx >= self.count {
            return;
        }
        let last = self.count - 1;
        if idx != last {
            self.x[idx] = self.x[last];
            self.y[idx] = self.y[last];
            self.z[idx] = self.z[last];
            self.prev_x[idx] = self.prev_x[last];
            self.prev_y[idx] = self.prev_y[last];
            self.prev_z[idx] = self.prev_z[last];
            self.vx[idx] = self.vx[last];
            self.vy[idx] = self.vy[last];
            self.vz[idx] = self.vz[last];
            self.inv_mass[idx] = self.inv_mass[last];
            self.radius[idx] = self.radius[last];
        }
        self.count -= 1;

        let rm = idx as u32;
        let moved = last as u32;
        self.bonds.retain_mut(|b| {
            if b.a == rm || b.b == rm {
                return false;
            }
            if b.a == moved {
                b.a = rm;
            }
            if b.b == moved {
                b.b = rm;
            }
            if b.a > b.b {
                std::mem::swap(&mut b.a, &mut b.b);
            }
            b.a != b.b
        });
        self.rebuild_bond_index();
    }

    /// O(N + B) batch compaction of dead particles & bonds (eliminates O(D * B) mass-mortality stalls).
    pub fn compact_dead_particles(&mut self, is_dead: &[bool]) {
        let n = self.count.min(is_dead.len());
        let mut remap = vec![u32::MAX; n];
        let mut write = 0usize;
        for read in 0..n {
            if !is_dead[read] {
                remap[read] = write as u32;
                if write != read {
                    self.x[write] = self.x[read];
                    self.y[write] = self.y[read];
                    self.z[write] = self.z[read];
                    self.prev_x[write] = self.prev_x[read];
                    self.prev_y[write] = self.prev_y[read];
                    self.prev_z[write] = self.prev_z[read];
                    self.vx[write] = self.vx[read];
                    self.vy[write] = self.vy[read];
                    self.vz[write] = self.vz[read];
                    self.inv_mass[write] = self.inv_mass[read];
                    self.radius[write] = self.radius[read];
                }
                write += 1;
            }
        }
        self.count = write;

        self.bond_index.clear();
        let mut out_bonds = 0usize;
        for i in 0..self.bonds.len() {
            let mut b = self.bonds[i];
            let a = b.a as usize;
            let bb = b.b as usize;
            if a >= n || bb >= n {
                continue;
            }
            let na = remap[a];
            let nb = remap[bb];
            if na == u32::MAX || nb == u32::MAX || na == nb {
                continue;
            }
            let (lo, hi) = if na < nb { (na, nb) } else { (nb, na) };
            let key = pack_bond_key(lo, hi);
            if self.bond_index.contains_key(&key) {
                continue;
            }
            b.a = lo;
            b.b = hi;
            self.bond_index.insert(key, out_bonds);
            self.bonds[out_bonds] = b;
            out_bonds += 1;
        }
        self.bonds.truncate(out_bonds);
    }

    /// O(1) amortized adhesion bond creation or strengthening.
    pub fn add_or_strengthen_bond(&mut self, a: usize, b: usize, rest_len: f32, stiffness: f32) {
        if a == b || a >= self.count || b >= self.count {
            return;
        }
        if self.bond_index.len() != self.bonds.len() {
            self.rebuild_bond_index();
        }
        let (lo, hi) = if a < b { (a as u32, b as u32) } else { (b as u32, a as u32) };
        let key = pack_bond_key(lo, hi);
        let k = stiffness.clamp(0.05, 0.95);
        if let Some(&idx) = self.bond_index.get(&key) {
            self.bonds[idx].stiffness = (self.bonds[idx].stiffness + 0.1 * k).min(0.95);
        } else if self.bonds.len() < self.max_particles * 4 {
            let idx = self.bonds.len();
            self.bonds.push(SpringBond {
                a: lo,
                b: hi,
                rest_len: rest_len.max(0.1),
                stiffness: k,
            });
            self.bond_index.insert(key, idx);
        }
    }

    pub fn rebuild_spatial_hash(&mut self) -> QResult<()> {
        self.spatial_hash
            .rebuild(&self.x, &self.y, &self.z, self.count)
    }

    pub fn step(
        &mut self,
        dt: f32,
        solver_iters: usize,
        fluid: Option<&FluidGrid3D>,
        backend: SimdBackend,
    ) -> QResult<f32> {
        if dt <= 0.0 || !dt.is_finite() {
            return Err(QmorphError::InvalidArgument("PBD dt must be positive finite".into()));
        }
        if self.count == 0 {
            self.last_max_residual = 0.0;
            return Ok(0.0);
        }
        let n = self.count;

        // 1. Optional fluid drag coupling (parallelized for large N, strictly deterministic)
        if let Some(f) = fluid {
            let drag_coeff = (1.5 * dt).min(0.5);
            if n >= PARALLEL_PBD_THRESHOLD {
                let xs = &self.x[..n];
                let ys = &self.y[..n];
                let zs = &self.z[..n];
                let ims = &self.inv_mass[..n];
                let vxs = &mut self.vx[..n];
                let vys = &mut self.vy[..n];
                let vzs = &mut self.vz[..n];
                vxs.par_iter_mut()
                    .zip(vys.par_iter_mut())
                    .zip(vzs.par_iter_mut())
                    .enumerate()
                    .for_each(|(i, ((vx, vy), vz))| {
                        if ims[i] == 0.0 {
                            return;
                        }
                        let fv = f.sample_velocity(xs[i], ys[i], zs[i]);
                        *vx += (fv[0] - *vx) * drag_coeff;
                        *vy += (fv[1] - *vy) * drag_coeff;
                        *vz += (fv[2] - *vz) * drag_coeff;
                    });
            } else {
                for i in 0..n {
                    if self.inv_mass[i] == 0.0 {
                        continue;
                    }
                    let fv = f.sample_velocity(self.x[i], self.y[i], self.z[i]);
                    self.vx[i] += (fv[0] - self.vx[i]) * drag_coeff;
                    self.vy[i] += (fv[1] - self.vy[i]) * drag_coeff;
                    self.vz[i] += (fv[2] - self.vz[i]) * drag_coeff;
                }
            }
        }

        // 2. Vectorized AVX2+FMA / NEON / scalar prediction step
        let damp = self.drag;
        pbd_integrate_f32(backend, &mut self.x[..n], &mut self.prev_x[..n], &mut self.vx[..n], damp, dt);
        pbd_integrate_f32(backend, &mut self.y[..n], &mut self.prev_y[..n], &mut self.vy[..n], damp, dt);
        pbd_integrate_f32(backend, &mut self.z[..n], &mut self.prev_z[..n], &mut self.vz[..n], damp, dt);

        // 3. Rebuild dense/hash spatial index ONCE per step and discover candidate collision pairs ONCE
        // (with 15% broad-phase margin so pairs remain valid across all solver iterations -> 3x fewer queries!)
        self.spatial_hash.rebuild(&self.x, &self.y, &self.z, n)?;
        let max_r = self.radius[..n].iter().copied().fold(0.25f32, f32::max);
        let broad_r = 2.0 * max_r * 1.15;

        self.collision_pairs.clear();
        if n >= PARALLEL_PBD_THRESHOLD {
            let xs = self.x.as_slice();
            let ys = self.y.as_slice();
            let zs = self.z.as_slice();
            let sh = &self.spatial_hash;
            // Deterministic chunked parallel pair discovery (preserves exact particle index ordering!)
            let chunk_size = 256;
            let num_chunks = (n + chunk_size - 1) / chunk_size;
            let chunk_pairs: Vec<Vec<(usize, usize)>> = (0..num_chunks)
                .into_par_iter()
                .map(|c| {
                    let start = c * chunk_size;
                    let end = (start + chunk_size).min(n);
                    let mut local = Vec::with_capacity((end - start) * 2);
                    for i in start..end {
                        sh.query_neighbors(xs[i], ys[i], zs[i], broad_r, xs, ys, zs, |j, _, _, _, _| {
                            if j > i {
                                local.push((i, j));
                            }
                        });
                    }
                    local
                })
                .collect();
            for chunk in chunk_pairs {
                self.collision_pairs.extend_from_slice(&chunk);
            }
        } else {
            for i in 0..n {
                self.spatial_hash.query_neighbors(
                    self.x[i],
                    self.y[i],
                    self.z[i],
                    broad_r,
                    &self.x,
                    &self.y,
                    &self.z,
                    |j, _, _, _, _| {
                        if j > i {
                            self.collision_pairs.push((i, j));
                        }
                    },
                );
            }
        }

        // 4. Iterative PBD constraint projection
        let mut max_residual = 0.0f32;
        let lx = self.domain_size[0];
        let ly = self.domain_size[1];
        let lz = self.domain_size[2];

        for _ in 0..solver_iters.max(1) {
            max_residual = 0.0;

            // 4a. Spring / adhesion distance constraints
            for bond in &self.bonds {
                let a = bond.a as usize;
                let b = bond.b as usize;
                if a >= n || b >= n {
                    continue;
                }
                let wa = self.inv_mass[a];
                let wb = self.inv_mass[b];
                let wsum = wa + wb;
                if wsum <= 0.0 {
                    continue;
                }
                let dx = self.x[b] - self.x[a];
                let dy = self.y[b] - self.y[a];
                let dz = self.z[b] - self.z[a];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                if dist < 1e-6 {
                    continue;
                }
                let c = dist - bond.rest_len;
                max_residual = max_residual.max(c.abs());
                let corr = (bond.stiffness * c) / (wsum * dist);
                let cx = corr * dx;
                let cy = corr * dy;
                let cz = corr * dz;
                self.x[a] += wa * cx;
                self.y[a] += wa * cy;
                self.z[a] += wa * cz;
                self.x[b] -= wb * cx;
                self.y[b] -= wb * cy;
                self.z[b] -= wb * cz;
            }

            // 4b. Sphere-sphere collision constraints over precomputed candidate pairs
            for &(i, j) in &self.collision_pairs {
                let dx = self.x[j] - self.x[i];
                let dy = self.y[j] - self.y[i];
                let dz = self.z[j] - self.z[i];
                let min_d = self.radius[i] + self.radius[j];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < min_d * min_d {
                    let dist = d2.sqrt();
                    let pen = min_d - dist;
                    max_residual = max_residual.max(pen);
                    let wi = self.inv_mass[i];
                    let wj = self.inv_mass[j];
                    let wsum = wi + wj;
                    if wsum <= 0.0 {
                        continue;
                    }
                    let (nx, ny, nz) = if dist > 1e-6 {
                        (dx / dist, dy / dist, dz / dist)
                    } else {
                        (1.0, 0.0, 0.0)
                    };
                    let s = pen / wsum;
                    self.x[i] -= wi * s * nx;
                    self.y[i] -= wi * s * ny;
                    self.z[i] -= wi * s * nz;
                    self.x[j] += wj * s * nx;
                    self.y[j] += wj * s * ny;
                    self.z[j] += wj * s * nz;
                }
            }

            // 4c. Domain box boundary constraints
            for i in 0..n {
                let r = self.radius[i];
                self.x[i] = self.x[i].clamp(r, (lx - r).max(r));
                self.y[i] = self.y[i].clamp(r, (ly - r).max(r));
                self.z[i] = self.z[i].clamp(r, (lz - r).max(r));
            }
        }

        // 5. Vectorized SIMD velocity update from corrected positions
        let inv_dt = 1.0 / dt;
        pbd_update_vel_f32(backend, &self.x[..n], &self.prev_x[..n], &mut self.vx[..n], inv_dt);
        pbd_update_vel_f32(backend, &self.y[..n], &self.prev_y[..n], &mut self.vy[..n], inv_dt);
        pbd_update_vel_f32(backend, &self.z[..n], &self.prev_z[..n], &mut self.vz[..n], inv_dt);

        self.last_max_residual = max_residual;
        Ok(max_residual)
    }

    pub fn total_momentum(&self) -> [f64; 3] {
        let mut p = [0.0f64; 3];
        for i in 0..self.count {
            if self.inv_mass[i] > 0.0 {
                let m = 1.0 / (self.inv_mass[i] as f64);
                p[0] += m * (self.vx[i] as f64);
                p[1] += m * (self.vy[i] as f64);
                p[2] += m * (self.vz[i] as f64);
            }
        }
        p
    }
}
