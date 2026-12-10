//! Parallel Manifold Dual Contouring with regularized QEF vertex placement,
//! flat dense O(1) cell-vertex indexing (zero HashMap), and open-addressed edge tracking.

use crate::error::{QResult, QmorphError};
use crate::geometry::sdf::SdfScene;
use rayon::prelude::*;

#[derive(Debug, Clone)]
pub struct Mesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
}

impl Mesh {
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

const CUBE_EDGES: [(usize, usize); 12] = [
    (0, 1), (2, 3), (4, 5), (6, 7),
    (0, 2), (1, 3), (4, 6), (5, 7),
    (0, 4), (1, 5), (2, 6), (3, 7),
];

const CORNER_OFFS: [(usize, usize, usize); 8] = [
    (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
    (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1),
];

/// Compact flat open-addressed u64 hash set (1 allocation, fast multiplicative hash, zero SipHash).
struct FlatEdgeSet {
    slots: Vec<u64>,
    mask: usize,
}

impl FlatEdgeSet {
    fn new(expected_edges: usize) -> Self {
        let cap = (expected_edges.max(64) * 2).next_power_of_two();
        Self {
            slots: vec![u64::MAX; cap],
            mask: cap - 1,
        }
    }

    #[inline]
    fn pack(a: u32, b: u32) -> u64 {
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        ((lo as u64) << 32) | (hi as u64)
    }

    #[inline]
    fn hash(k: u64) -> usize {
        (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize
    }

    #[inline]
    fn contains(&self, key: u64) -> bool {
        let mut idx = Self::hash(key) & self.mask;
        loop {
            let s = self.slots[idx];
            if s == key {
                return true;
            }
            if s == u64::MAX {
                return false;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    fn insert(&mut self, key: u64) {
        let mut idx = Self::hash(key) & self.mask;
        loop {
            let s = self.slots[idx];
            if s == key || s == u64::MAX {
                self.slots[idx] = key;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

/// Extract a watertight 2-manifold triangle mesh from `scene` using parallel Manifold Dual Contouring.
pub fn extract_dual_contouring(scene: &SdfScene, resolution: usize) -> QResult<Mesh> {
    if resolution < 6 || resolution > 128 {
        return Err(QmorphError::InvalidArgument(format!(
            "dual contouring resolution {} outside [6..128]",
            resolution
        )));
    }
    if scene.primitives.is_empty() {
        return Err(QmorphError::MeshInvalid("empty SDF scene".into()));
    }

    let n = resolution;
    let corners = n + 1;
    let (raw_lo, raw_hi) = scene.bounding_box(0.0);
    let max_span = (raw_hi[0] - raw_lo[0])
        .max(raw_hi[1] - raw_lo[1])
        .max(raw_hi[2] - raw_lo[2])
        .max(1e-3);
    let margin = max_span * (3.0 / (n as f32));
    let (lo, hi) = scene.bounding_box(margin);
    let step = [
        (hi[0] - lo[0]) / (n as f32),
        (hi[1] - lo[1]) / (n as f32),
        (hi[2] - lo[2]) / (n as f32),
    ];
    let eps = step[0].min(step[1]).min(step[2]) * 0.25;

    let corner_plane = corners * corners;
    let corner_idx = |x: usize, y: usize, z: usize| -> usize { z * corner_plane + y * corners + x };
    let corner_pos = |x: usize, y: usize, z: usize| -> [f32; 3] {
        [
            lo[0] + (x as f32) * step[0],
            lo[1] + (y as f32) * step[1],
            lo[2] + (z as f32) * step[2],
        ]
    };

    // 1. Parallel SDF corner evaluation across Z-planes with AABB-culled `scene.eval`
    let mut sdf_vals = vec![0.0f32; corners * corners * corners];
    sdf_vals
        .par_chunks_mut(corner_plane)
        .enumerate()
        .for_each(|(z, plane)| {
            let pz = lo[2] + (z as f32) * step[2];
            let z_wall = z == 0 || z == n;
            for y in 0..corners {
                let py = lo[1] + (y as f32) * step[1];
                let yz_wall = z_wall || y == 0 || y == n;
                let row = y * corners;
                for x in 0..corners {
                    let mut d = scene.eval([lo[0] + (x as f32) * step[0], py, pz]);
                    if yz_wall || x == 0 || x == n {
                        d = d.max(1e-4);
                    }
                    plane[row + x] = d;
                }
            }
        });

    // 2. Collect active sign-changing cells and solve QEF dual vertices in parallel
    let cell_plane = n * n;
    let mut active_cells: Vec<(usize, usize, usize, u8)> = Vec::with_capacity(n * n * 4);
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let mut neg_mask = 0u8;
                for (ci, &(ox, oy, oz)) in CORNER_OFFS.iter().enumerate() {
                    if sdf_vals[corner_idx(x + ox, y + oy, z + oz)] < 0.0 {
                        neg_mask |= 1u8 << ci;
                    }
                }
                if neg_mask != 0 && neg_mask != 0xFF {
                    active_cells.push((x, y, z, neg_mask));
                }
            }
        }
    }

    if active_cells.is_empty() {
        return Err(QmorphError::MeshInvalid("SDF produced empty iso-surface".into()));
    }

    // Parallel QEF vertex solving per active cell with stack-inline output (0 per-cell heap allocs!)
    // At most 4 disconnected negative-corner components can exist in an 8-corner cube.
    type CellVert = ([f32; 3], [f32; 3], u8);
    let solved_cells: Vec<(usize, [CellVert; 4], u8)> = active_cells
        .par_iter()
        .map(|&(x, y, z, neg_mask)| {
            let mut cvals = [0.0f32; 8];
            for (ci, &(ox, oy, oz)) in CORNER_OFFS.iter().enumerate() {
                cvals[ci] = sdf_vals[corner_idx(x + ox, y + oy, z + oz)];
            }

            let mut comp = [u8::MAX; 8];
            let mut num_comps = 0u8;
            for c in 0..8 {
                if (neg_mask & (1 << c)) == 0 || comp[c] != u8::MAX {
                    continue;
                }
                let cid = num_comps;
                num_comps += 1;
                let mut stack = [0usize; 8];
                let mut sp = 0usize;
                stack[sp] = c;
                sp += 1;
                comp[c] = cid;
                while sp > 0 {
                    sp -= 1;
                    let u = stack[sp];
                    for &(e0, e1) in &CUBE_EDGES {
                        let nb = if e0 == u {
                            e1
                        } else if e1 == u {
                            e0
                        } else {
                            continue;
                        };
                        if (neg_mask & (1 << nb)) != 0 && comp[nb] == u8::MAX {
                            comp[nb] = cid;
                            stack[sp] = nb;
                            sp += 1;
                        }
                    }
                }
            }

            let cmin = corner_pos(x, y, z);
            let cmax = corner_pos(x + 1, y + 1, z + 1);
            let mut verts: [CellVert; 4] = [([0.0; 3], [0.0, 1.0, 0.0], 0); 4];
            let mut vcount = 0u8;

            for cid in 0..num_comps.min(4) {
                let mut ata = [[0.0f64; 3]; 3];
                let mut atb = [0.0f64; 3];
                let mut mass_point = [0.0f64; 3];
                let mut n_sum = [0.0f64; 3];
                let mut hit_count = 0usize;

                for &(e0, e1) in &CUBE_EDGES {
                    let d0 = cvals[e0];
                    let d1 = cvals[e1];
                    if (d0 < 0.0) == (d1 < 0.0) {
                        continue;
                    }
                    let neg_end = if d0 < 0.0 { e0 } else { e1 };
                    if comp[neg_end] != cid {
                        continue;
                    }

                    let (ox0, oy0, oz0) = CORNER_OFFS[e0];
                    let (ox1, oy1, oz1) = CORNER_OFFS[e1];
                    let mut a_p = corner_pos(x + ox0, y + oy0, z + oz0);
                    let mut b_p = corner_pos(x + ox1, y + oy1, z + oz1);
                    let mut fa = d0;
                    for _ in 0..6 {
                        let mid = [
                            0.5 * (a_p[0] + b_p[0]),
                            0.5 * (a_p[1] + b_p[1]),
                            0.5 * (a_p[2] + b_p[2]),
                        ];
                        let fm = scene.eval(mid);
                        if (fm < 0.0) == (fa < 0.0) {
                            a_p = mid;
                            fa = fm;
                        } else {
                            b_p = mid;
                        }
                    }
                    let hit = [
                        0.5 * (a_p[0] + b_p[0]),
                        0.5 * (a_p[1] + b_p[1]),
                        0.5 * (a_p[2] + b_p[2]),
                    ];
                    let nrm = scene.normal(hit, eps);

                    let nx = nrm[0] as f64;
                    let ny = nrm[1] as f64;
                    let nz = nrm[2] as f64;
                    let d = nx * (hit[0] as f64) + ny * (hit[1] as f64) + nz * (hit[2] as f64);

                    ata[0][0] += nx * nx;
                    ata[0][1] += nx * ny;
                    ata[0][2] += nx * nz;
                    ata[1][1] += ny * ny;
                    ata[1][2] += ny * nz;
                    ata[2][2] += nz * nz;
                    atb[0] += nx * d;
                    atb[1] += ny * d;
                    atb[2] += nz * d;

                    mass_point[0] += hit[0] as f64;
                    mass_point[1] += hit[1] as f64;
                    mass_point[2] += hit[2] as f64;
                    n_sum[0] += nx;
                    n_sum[1] += ny;
                    n_sum[2] += nz;
                    hit_count += 1;
                }

                let inv_h = 1.0 / (hit_count.max(1) as f64);
                let mp = [mass_point[0] * inv_h, mass_point[1] * inv_h, mass_point[2] * inv_h];

                let lambda = 0.05;
                ata[0][0] += lambda;
                ata[1][1] += lambda;
                ata[2][2] += lambda;
                ata[1][0] = ata[0][1];
                ata[2][0] = ata[0][2];
                ata[2][1] = ata[1][2];
                atb[0] += lambda * mp[0];
                atb[1] += lambda * mp[1];
                atb[2] += lambda * mp[2];

                let solved = solve_3x3(ata, atb).unwrap_or(mp);
                let vpos = [
                    (solved[0] as f32).clamp(cmin[0], cmax[0]),
                    (solved[1] as f32).clamp(cmin[1], cmax[1]),
                    (solved[2] as f32).clamp(cmin[2], cmax[2]),
                ];
                let nlen = (n_sum[0] * n_sum[0] + n_sum[1] * n_sum[1] + n_sum[2] * n_sum[2]).sqrt();
                let vnrm = if nlen > 1e-8 {
                    [
                        (n_sum[0] / nlen) as f32,
                        (n_sum[1] / nlen) as f32,
                        (n_sum[2] / nlen) as f32,
                    ]
                } else {
                    scene.normal(vpos, eps)
                };

                let mut comp_mask = 0u8;
                for c in 0..8 {
                    if comp[c] == cid {
                        comp_mask |= 1u8 << c;
                    }
                }
                verts[vcount as usize] = (vpos, vnrm, comp_mask);
                vcount += 1;
            }

            (z * cell_plane + y * n + x, verts, vcount)
        })
        .collect();

    // Populate flat dense O(1) cell-corner vertex table (zero HashMap!)
    let mut cell_corner_vertex = vec![[u32::MAX; 8]; n * n * n];
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(solved_cells.len());
    let mut normals: Vec<[f32; 3]> = Vec::with_capacity(solved_cells.len());

    for (cell_flat, verts, vcount) in solved_cells {
        let entry = &mut cell_corner_vertex[cell_flat];
        for &(vpos, vnrm, cmask) in &verts[..vcount as usize] {
            let vid = positions.len() as u32;
            positions.push(vpos);
            normals.push(vnrm);
            for c in 0..8 {
                if (cmask & (1u8 << c)) != 0 {
                    entry[c] = vid;
                }
            }
        }
    }

    let lookup_v = |cx: usize, cy: usize, cz: usize, gx: usize, gy: usize, gz: usize| -> u32 {
        let local_corner = ((gz - cz) << 2) | ((gy - cy) << 1) | (gx - cx);
        cell_corner_vertex[cz * cell_plane + cy * n + cx][local_corner]
    };

    // 3. Emit consistently wound outward-facing quads across sign-changing interior grid edges
    let mut indices: Vec<u32> = Vec::with_capacity(positions.len() * 6);
    let mut used_edges = FlatEdgeSet::new(positions.len() * 4);

    let mut emit_quad = |v0: u32, v1: u32, v2: u32, v3: u32, flip: bool| {
        let d02 = FlatEdgeSet::pack(v0, v2);
        let d13 = FlatEdgeSet::pack(v1, v3);
        let use_13 = used_edges.contains(d02) && !used_edges.contains(d13);

        if use_13 {
            used_edges.insert(d13);
            if flip {
                indices.extend_from_slice(&[v0, v3, v1, v1, v3, v2]);
            } else {
                indices.extend_from_slice(&[v0, v1, v3, v1, v2, v3]);
            }
        } else {
            used_edges.insert(d02);
            if flip {
                indices.extend_from_slice(&[v0, v2, v1, v0, v3, v2]);
            } else {
                indices.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);
            }
        }
        used_edges.insert(FlatEdgeSet::pack(v0, v1));
        used_edges.insert(FlatEdgeSet::pack(v1, v2));
        used_edges.insert(FlatEdgeSet::pack(v2, v3));
        used_edges.insert(FlatEdgeSet::pack(v3, v0));
    };

    // X-aligned edges
    for z in 1..n {
        for y in 1..n {
            for x in 0..n {
                let d0 = sdf_vals[corner_idx(x, y, z)];
                let d1 = sdf_vals[corner_idx(x + 1, y, z)];
                if (d0 < 0.0) != (d1 < 0.0) {
                    let (gx, gy, gz) = if d0 < 0.0 { (x, y, z) } else { (x + 1, y, z) };
                    let v0 = lookup_v(x, y - 1, z - 1, gx, gy, gz);
                    let v1 = lookup_v(x, y, z - 1, gx, gy, gz);
                    let v2 = lookup_v(x, y, z, gx, gy, gz);
                    let v3 = lookup_v(x, y - 1, z, gx, gy, gz);
                    emit_quad(v0, v1, v2, v3, d0 >= 0.0);
                }
            }
        }
    }

    // Y-aligned edges
    for z in 1..n {
        for y in 0..n {
            for x in 1..n {
                let d0 = sdf_vals[corner_idx(x, y, z)];
                let d1 = sdf_vals[corner_idx(x, y + 1, z)];
                if (d0 < 0.0) != (d1 < 0.0) {
                    let (gx, gy, gz) = if d0 < 0.0 { (x, y, z) } else { (x, y + 1, z) };
                    let v0 = lookup_v(x - 1, y, z - 1, gx, gy, gz);
                    let v1 = lookup_v(x - 1, y, z, gx, gy, gz);
                    let v2 = lookup_v(x, y, z, gx, gy, gz);
                    let v3 = lookup_v(x, y, z - 1, gx, gy, gz);
                    emit_quad(v0, v1, v2, v3, d0 >= 0.0);
                }
            }
        }
    }

    // Z-aligned edges
    for z in 0..n {
        for y in 1..n {
            for x in 1..n {
                let d0 = sdf_vals[corner_idx(x, y, z)];
                let d1 = sdf_vals[corner_idx(x, y, z + 1)];
                if (d0 < 0.0) != (d1 < 0.0) {
                    let (gx, gy, gz) = if d0 < 0.0 { (x, y, z) } else { (x, y, z + 1) };
                    let v0 = lookup_v(x - 1, y - 1, z, gx, gy, gz);
                    let v1 = lookup_v(x, y - 1, z, gx, gy, gz);
                    let v2 = lookup_v(x, y, z, gx, gy, gz);
                    let v3 = lookup_v(x - 1, y, z, gx, gy, gz);
                    emit_quad(v0, v1, v2, v3, d0 >= 0.0);
                }
            }
        }
    }

    if positions.is_empty() || indices.is_empty() {
        return Err(QmorphError::MeshInvalid("SDF produced empty iso-surface".into()));
    }

    Ok(Mesh {
        positions,
        normals,
        indices,
    })
}

fn solve_3x3(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if det.abs() < 1e-12 || !det.is_finite() {
        return None;
    }
    let inv_det = 1.0 / det;
    let dx = b[0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (b[1] * a[2][2] - a[1][2] * b[2])
        + a[0][2] * (b[1] * a[2][1] - a[1][1] * b[2]);
    let dy = a[0][0] * (b[1] * a[2][2] - a[1][2] * b[2])
        - b[0] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * b[2] - b[1] * a[2][0]);
    let dz = a[0][0] * (a[1][1] * b[2] - b[1] * a[2][1])
        - a[0][1] * (a[1][0] * b[2] - b[1] * a[2][0])
        + b[0] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    let res = [dx * inv_det, dy * inv_det, dz * inv_det];
    if res.iter().all(|v| v.is_finite()) {
        Some(res)
    } else {
        None
    }
}
