//! High-performance 3D Spatial Index with zero per-step heap allocations.
//!
//! Automatically uses direct collision-free dense 3D cell indexing when the active particle
//! bounding box fits inside `table_size` (all standard 12^3..64^3 simulation domains), and
//! transparently falls back to prime spatial hashing for unbounded sparse coordinate ranges.

use crate::error::{QResult, QmorphError};
use crate::memory::{AlignedBuffer, MemoryTracker};
use std::sync::Arc;

pub struct SpatialHash3D {
    cell_size: f32,
    inv_cell_size: f32,
    table_size: usize,
    cell_counts: AlignedBuffer<u32>,
    cell_starts: AlignedBuffer<u32>,
    cell_cursors: AlignedBuffer<u32>,
    sorted_indices: AlignedBuffer<u32>,
    active_count: usize,
    // Dense 3D grid fast-path metadata (zero collisions, contiguous X-row cache locality!)
    dense_mode: bool,
    min_cx: i32,
    min_cy: i32,
    min_cz: i32,
    grid_nx: usize,
    grid_ny: usize,
    grid_nz: usize,
    dense_cells: usize,
}

impl SpatialHash3D {
    pub fn new(
        cell_size: f32,
        table_size: usize,
        max_particles: usize,
        tracker: Option<Arc<MemoryTracker>>,
    ) -> QResult<Self> {
        if cell_size <= 0.0 || !cell_size.is_finite() || table_size < 16 {
            return Err(QmorphError::InvalidArgument(
                "invalid spatial hash configuration".into(),
            ));
        }
        let ts = table_size.next_power_of_two();
        Ok(Self {
            cell_size,
            inv_cell_size: 1.0 / cell_size,
            table_size: ts,
            cell_counts: AlignedBuffer::new_zeroed(ts, tracker.clone())?,
            cell_starts: AlignedBuffer::new_zeroed(ts + 1, tracker.clone())?,
            cell_cursors: AlignedBuffer::new_zeroed(ts, tracker.clone())?,
            sorted_indices: AlignedBuffer::new_zeroed(max_particles.max(1), tracker)?,
            active_count: 0,
            dense_mode: false,
            min_cx: 0,
            min_cy: 0,
            min_cz: 0,
            grid_nx: 0,
            grid_ny: 0,
            grid_nz: 0,
            dense_cells: 0,
        })
    }

    #[inline]
    pub fn cell_size(&self) -> f32 {
        self.cell_size
    }

    #[inline]
    fn cell_coord(&self, v: f32) -> i32 {
        (v * self.inv_cell_size).floor() as i32
    }

    #[inline]
    fn hash_cell(&self, cx: i32, cy: i32, cz: i32) -> usize {
        let h = (cx.wrapping_mul(73_856_093))
            ^ (cy.wrapping_mul(19_349_663))
            ^ (cz.wrapping_mul(83_492_791));
        (h as usize) & (self.table_size - 1)
    }

    #[inline]
    fn dense_idx(&self, cx: i32, cy: i32, cz: i32) -> usize {
        let lx = (cx - self.min_cx) as usize;
        let ly = (cy - self.min_cy) as usize;
        let lz = (cz - self.min_cz) as usize;
        (lz * self.grid_ny + ly) * self.grid_nx + lx
    }

    /// O(N) zero-allocation counting-sort spatial index rebuild.
    pub fn rebuild(&mut self, xs: &[f32], ys: &[f32], zs: &[f32], count: usize) -> QResult<()> {
        if count > self.sorted_indices.len() {
            return Err(QmorphError::OutOfMemory {
                requested: count,
                budget: self.sorted_indices.len(),
            });
        }
        self.active_count = count;
        if count == 0 {
            self.dense_mode = false;
            return Ok(());
        }

        // Compute integer cell bounding box to check if collision-free dense 3D mode fits
        let mut min_cx = i32::MAX;
        let mut max_cx = i32::MIN;
        let mut min_cy = i32::MAX;
        let mut max_cy = i32::MIN;
        let mut min_cz = i32::MAX;
        let mut max_cz = i32::MIN;
        for i in 0..count {
            let cx = self.cell_coord(xs[i]);
            let cy = self.cell_coord(ys[i]);
            let cz = self.cell_coord(zs[i]);
            if cx < min_cx { min_cx = cx; }
            if cx > max_cx { max_cx = cx; }
            if cy < min_cy { min_cy = cy; }
            if cy > max_cy { max_cy = cy; }
            if cz < min_cz { min_cz = cz; }
            if cz > max_cz { max_cz = cz; }
        }

        let span_x = (max_cx as i64 - min_cx as i64 + 1) as usize;
        let span_y = (max_cy as i64 - min_cy as i64 + 1) as usize;
        let span_z = (max_cz as i64 - min_cz as i64 + 1) as usize;
        let dense_total = span_x
            .checked_mul(span_y)
            .and_then(|v| v.checked_mul(span_z))
            .unwrap_or(usize::MAX);

        if dense_total <= self.table_size {
            self.dense_mode = true;
            self.min_cx = min_cx;
            self.min_cy = min_cy;
            self.min_cz = min_cz;
            self.grid_nx = span_x;
            self.grid_ny = span_y;
            self.grid_nz = span_z;
            self.dense_cells = dense_total;

            self.cell_counts.as_mut_slice()[..dense_total].fill(0);
            for i in 0..count {
                let h = self.dense_idx(
                    self.cell_coord(xs[i]),
                    self.cell_coord(ys[i]),
                    self.cell_coord(zs[i]),
                );
                self.cell_counts[h] += 1;
            }

            let mut sum = 0u32;
            for h in 0..dense_total {
                self.cell_starts[h] = sum;
                self.cell_cursors[h] = sum;
                sum += self.cell_counts[h];
            }
            self.cell_starts[dense_total] = sum;

            for i in 0..count {
                let h = self.dense_idx(
                    self.cell_coord(xs[i]),
                    self.cell_coord(ys[i]),
                    self.cell_coord(zs[i]),
                );
                let slot = self.cell_cursors[h] as usize;
                self.sorted_indices[slot] = i as u32;
                self.cell_cursors[h] += 1;
            }
        } else {
            self.dense_mode = false;
            self.cell_counts.clear_zero();

            for i in 0..count {
                let h = self.hash_cell(
                    self.cell_coord(xs[i]),
                    self.cell_coord(ys[i]),
                    self.cell_coord(zs[i]),
                );
                self.cell_counts[h] += 1;
            }

            let mut sum = 0u32;
            for h in 0..self.table_size {
                self.cell_starts[h] = sum;
                self.cell_cursors[h] = sum;
                sum += self.cell_counts[h];
            }
            self.cell_starts[self.table_size] = sum;

            for i in 0..count {
                let h = self.hash_cell(
                    self.cell_coord(xs[i]),
                    self.cell_coord(ys[i]),
                    self.cell_coord(zs[i]),
                );
                let slot = self.cell_cursors[h] as usize;
                self.sorted_indices[slot] = i as u32;
                self.cell_cursors[h] += 1;
            }
        }
        Ok(())
    }

    /// Query all particles within `radius` of `(qx, qy, qz)` using exact cell-range traversal.
    /// Invokes `f(neighbor_idx, dx, dy, dz, dist_sq)` for each matching particle.
    pub fn query_neighbors<F>(
        &self,
        qx: f32,
        qy: f32,
        qz: f32,
        radius: f32,
        xs: &[f32],
        ys: &[f32],
        zs: &[f32],
        mut f: F,
    ) where
        F: FnMut(usize, f32, f32, f32, f32),
    {
        if self.active_count == 0 || radius < 0.0 {
            return;
        }
        let r2 = radius * radius;
        let q_min_cx = self.cell_coord(qx - radius);
        let q_max_cx = self.cell_coord(qx + radius);
        let q_min_cy = self.cell_coord(qy - radius);
        let q_max_cy = self.cell_coord(qy + radius);
        let q_min_cz = self.cell_coord(qz - radius);
        let q_max_cz = self.cell_coord(qz + radius);

        if self.dense_mode {
            // Collision-free clamped dense 3D traversal (contiguous X-runs in `sorted_indices`!)
            let lo_x = q_min_cx.max(self.min_cx);
            let hi_x = q_max_cx.min(self.min_cx + self.grid_nx as i32 - 1);
            let lo_y = q_min_cy.max(self.min_cy);
            let hi_y = q_max_cy.min(self.min_cy + self.grid_ny as i32 - 1);
            let lo_z = q_min_cz.max(self.min_cz);
            let hi_z = q_max_cz.min(self.min_cz + self.grid_nz as i32 - 1);
            if lo_x > hi_x || lo_y > hi_y || lo_z > hi_z {
                return;
            }
            let nx = self.grid_nx;
            let ny = self.grid_ny;
            let starts = self.cell_starts.as_slice();
            let sorted = self.sorted_indices.as_slice();
            let lx0 = (lo_x - self.min_cx) as usize;
            let lx1 = (hi_x - self.min_cx) as usize;

            for cz in lo_z..=hi_z {
                let z_off = ((cz - self.min_cz) as usize) * ny;
                for cy in lo_y..=hi_y {
                    let row_base = (z_off + (cy - self.min_cy) as usize) * nx;
                    // Entire contiguous X-span [lx0..=lx1] maps to one contiguous slice in `sorted_indices`!
                    let start = starts[row_base + lx0] as usize;
                    let end = starts[row_base + lx1 + 1] as usize;
                    for &raw_idx in &sorted[start..end] {
                        let idx = raw_idx as usize;
                        let dx = xs[idx] - qx;
                        let dy = ys[idx] - qy;
                        let dz = zs[idx] - qz;
                        let d2 = dx * dx + dy * dy + dz * dz;
                        if d2 <= r2 {
                            f(idx, dx, dy, dz, d2);
                        }
                    }
                }
            }
            return;
        }

        // Prime-hash fallback for sparse unbounded coordinates with full deduplication
        let mut visited_stack = [usize::MAX; 128];
        let mut vlen = 0usize;
        let mut visited_heap: Option<Vec<usize>> = None;

        for cz in q_min_cz..=q_max_cz {
            for cy in q_min_cy..=q_max_cy {
                for cx in q_min_cx..=q_max_cx {
                    let h = self.hash_cell(cx, cy, cz);
                    if let Some(ref mut vh) = visited_heap {
                        if vh.contains(&h) {
                            continue;
                        }
                        vh.push(h);
                    } else if visited_stack[..vlen].contains(&h) {
                        continue;
                    } else if vlen < visited_stack.len() {
                        visited_stack[vlen] = h;
                        vlen += 1;
                    } else {
                        let mut vh = Vec::with_capacity(256);
                        vh.extend_from_slice(&visited_stack);
                        vh.push(h);
                        visited_heap = Some(vh);
                    }
                    let start = self.cell_starts[h] as usize;
                    let end = self.cell_starts[h + 1] as usize;
                    for slot in start..end {
                        let idx = self.sorted_indices[slot] as usize;
                        let dx = xs[idx] - qx;
                        let dy = ys[idx] - qy;
                        let dz = zs[idx] - qz;
                        let d2 = dx * dx + dy * dy + dz * dz;
                        if d2 <= r2 {
                            f(idx, dx, dy, dz, d2);
                        }
                    }
                }
            }
        }
    }

    /// Fast shrinking-radius nearest-neighbor lookup (excluding `skip_idx`).
    /// Probes the query's own cell first to tighten `best_d2` immediately, dramatically
    /// reducing scanned cells in dense populations (e.g. 10,000+ organisms).
    #[allow(clippy::too_many_arguments)]
    pub fn query_nearest_neighbor(
        &self,
        qx: f32,
        qy: f32,
        qz: f32,
        max_radius: f32,
        skip_idx: usize,
        xs: &[f32],
        ys: &[f32],
        zs: &[f32],
    ) -> Option<(usize, f32)> {
        if self.active_count <= 1 || max_radius < 0.0 {
            return None;
        }
        let mut best_idx = usize::MAX;
        let mut best_d2 = max_radius * max_radius;

        if self.dense_mode {
            let nx = self.grid_nx;
            let ny = self.grid_ny;
            let starts = self.cell_starts.as_slice();
            let sorted = self.sorted_indices.as_slice();
            let max_grid_x = self.min_cx + nx as i32 - 1;
            let max_grid_y = self.min_cy + ny as i32 - 1;
            let max_grid_z = self.min_cz + self.grid_nz as i32 - 1;

            // Step 1: Probe center cell first to rapidly shrink search radius
            let cx0 = self.cell_coord(qx);
            let cy0 = self.cell_coord(qy);
            let cz0 = self.cell_coord(qz);
            if cx0 >= self.min_cx
                && cx0 <= max_grid_x
                && cy0 >= self.min_cy
                && cy0 <= max_grid_y
                && cz0 >= self.min_cz
                && cz0 <= max_grid_z
            {
                let cell_id = self.dense_idx(cx0, cy0, cz0);
                let s0 = starts[cell_id] as usize;
                let e0 = starts[cell_id + 1] as usize;
                for &raw_idx in &sorted[s0..e0] {
                    let idx = raw_idx as usize;
                    if idx == skip_idx {
                        continue;
                    }
                    let dx = xs[idx] - qx;
                    let dy = ys[idx] - qy;
                    let dz = zs[idx] - qz;
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 < best_d2 || (d2 == best_d2 && idx < best_idx) {
                        best_d2 = d2;
                        best_idx = idx;
                    }
                }
            }

            // Step 2: Search shrunk bounding box using tightened `cur_r = best_d2.sqrt()`
            let cur_r = best_d2.sqrt();
            let lo_x = self.cell_coord(qx - cur_r).max(self.min_cx);
            let hi_x = self.cell_coord(qx + cur_r).min(max_grid_x);
            let lo_y = self.cell_coord(qy - cur_r).max(self.min_cy);
            let hi_y = self.cell_coord(qy + cur_r).min(max_grid_y);
            let lo_z = self.cell_coord(qz - cur_r).max(self.min_cz);
            let hi_z = self.cell_coord(qz + cur_r).min(max_grid_z);
            if lo_x <= hi_x && lo_y <= hi_y && lo_z <= hi_z {
                let lx0 = (lo_x - self.min_cx) as usize;
                let lx1 = (hi_x - self.min_cx) as usize;
                for cz in lo_z..=hi_z {
                    let z_off = ((cz - self.min_cz) as usize) * ny;
                    for cy in lo_y..=hi_y {
                        let row_base = (z_off + (cy - self.min_cy) as usize) * nx;
                        let start = starts[row_base + lx0] as usize;
                        let end = starts[row_base + lx1 + 1] as usize;
                        for &raw_idx in &sorted[start..end] {
                            let idx = raw_idx as usize;
                            if idx == skip_idx {
                                continue;
                            }
                            let dx = xs[idx] - qx;
                            let dy = ys[idx] - qy;
                            let dz = zs[idx] - qz;
                            let d2 = dx * dx + dy * dy + dz * dz;
                            if d2 < best_d2 || (d2 == best_d2 && idx < best_idx) {
                                best_d2 = d2;
                                best_idx = idx;
                            }
                        }
                    }
                }
            }
        } else {
            self.query_neighbors(qx, qy, qz, max_radius, xs, ys, zs, |idx, _, _, _, d2| {
                if idx != skip_idx && (d2 < best_d2 || (d2 == best_d2 && idx < best_idx)) {
                    best_d2 = d2;
                    best_idx = idx;
                }
            });
        }

        if best_idx != usize::MAX {
            Some((best_idx, best_d2.sqrt()))
        } else {
            None
        }
    }
}
