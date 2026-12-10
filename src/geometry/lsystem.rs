//! Parametric 3D L-System branching morphogenesis with mechanical stress propagation
//! and load-bearing Wolff's-law structural thickening.

use crate::geometry::sdf::{SdfPrimitive, SdfScene};

#[derive(Debug, Clone)]
pub struct BranchSegment {
    pub start: [f32; 3],
    pub end: [f32; 3],
    pub radius: f32,
    pub parent: Option<usize>,
    pub stress: f32,
    pub tip_load: [f32; 3],
}

impl BranchSegment {
    pub fn length(&self) -> f32 {
        let dx = self.end[0] - self.start[0];
        let dy = self.end[1] - self.start[1];
        let dz = self.end[2] - self.start[2];
        (dx * dx + dy * dy + dz * dz).sqrt().max(1e-5)
    }

    pub fn dir(&self) -> [f32; 3] {
        let l = self.length();
        [
            (self.end[0] - self.start[0]) / l,
            (self.end[1] - self.start[1]) / l,
            (self.end[2] - self.start[2]) / l,
        ]
    }
}

#[derive(Debug, Clone)]
pub struct MorphogeneticTree {
    pub segments: Vec<BranchSegment>,
}

impl MorphogeneticTree {
    /// Generate a deterministic 3D L-system branching structure rooted at `origin`.
    pub fn generate_lsystem(
        origin: [f32; 3],
        generations: usize,
        base_length: f32,
        base_radius: f32,
        branch_angle_rad: f32,
    ) -> Self {
        let mut segments = Vec::new();
        let gens = generations.clamp(1, 5);

        struct Turtle {
            pos: [f32; 3],
            dir: [f32; 3],
            right: [f32; 3],
            len: f32,
            rad: f32,
            parent: Option<usize>,
            depth: usize,
        }

        let mut stack = vec![Turtle {
            pos: origin,
            dir: [0.0, 1.0, 0.0],
            right: [1.0, 0.0, 0.0],
            len: base_length,
            rad: base_radius,
            parent: None,
            depth: 0,
        }];

        while let Some(t) = stack.pop() {
            let end = [
                t.pos[0] + t.dir[0] * t.len,
                t.pos[1] + t.dir[1] * t.len,
                t.pos[2] + t.dir[2] * t.len,
            ];
            let idx = segments.len();
            segments.push(BranchSegment {
                start: t.pos,
                end,
                radius: t.rad,
                parent: t.parent,
                stress: 0.0,
                tip_load: [0.0, 0.0, 0.0],
            });

            if t.depth + 1 < gens {
                let fwd = cross(t.right, t.dir);
                let next_len = t.len * 0.72;
                let next_rad = (t.rad * 0.75).max(0.08);
                let a = branch_angle_rad;

                // Spawn 2 symmetric 3D branches rotated alternately around right/fwd axes
                let (axis1, axis2) = if t.depth % 2 == 0 {
                    (t.right, fwd)
                } else {
                    (fwd, t.right)
                };
                for sign in [-1.0f32, 1.0f32] {
                    let nd = normalize(rotate_vec(t.dir, axis1, sign * a));
                    let nr = normalize(rotate_vec(axis2, nd, 0.6));
                    stack.push(Turtle {
                        pos: end,
                        dir: nd,
                        right: nr,
                        len: next_len,
                        rad: next_rad,
                        parent: Some(idx),
                        depth: t.depth + 1,
                    });
                }
            }
        }

        Self { segments }
    }

    /// Propagate mechanical forces and bending moments bottom-up from tips to root,
    /// computing axial + bending stress per segment.
    pub fn propagate_mechanical_stress(&mut self, external_load: [f32; 3]) {
        let n = self.segments.len();
        let mut forces = vec![[0.0f32; 3]; n];
        let mut moments = vec![[0.0f32; 3]; n];

        // Reverse order visits children strictly before parents
        for i in (0..n).rev() {
            let seg = &self.segments[i];
            let l = seg.length();
            let vol_weight = std::f32::consts::PI * seg.radius * seg.radius * l;
            forces[i][0] += external_load[0] * vol_weight + seg.tip_load[0];
            forces[i][1] += external_load[1] * vol_weight + seg.tip_load[1];
            forces[i][2] += external_load[2] * vol_weight + seg.tip_load[2];

            let arm = [
                seg.end[0] - seg.start[0],
                seg.end[1] - seg.start[1],
                seg.end[2] - seg.start[2],
            ];
            let local_m = cross(arm, forces[i]);
            moments[i][0] += local_m[0];
            moments[i][1] += local_m[1];
            moments[i][2] += local_m[2];

            // Compute combined axial + bending stress: sigma = |F_axial|/(pi r^2) + 4|M|/(pi r^3)
            let dir = seg.dir();
            let f_axial = (forces[i][0] * dir[0] + forces[i][1] * dir[1] + forces[i][2] * dir[2]).abs();
            let m_mag = (moments[i][0] * moments[i][0]
                + moments[i][1] * moments[i][1]
                + moments[i][2] * moments[i][2])
            .sqrt();
            let r = seg.radius.max(0.05);
            let area = std::f32::consts::PI * r * r;
            let section_mod = 0.25 * std::f32::consts::PI * r * r * r;
            let stress = f_axial / area + m_mag / section_mod;
            let parent = seg.parent;
            self.segments[i].stress = stress;

            if let Some(p) = parent {
                for k in 0..3 {
                    forces[p][k] += forces[i][k];
                    moments[p][k] += moments[i][k];
                }
            }
        }
    }

    /// Wolff's-law load-bearing structural thickening proportional to local stress.
    pub fn apply_load_bearing_growth(&mut self, growth_gain: f32) {
        let gain = growth_gain.clamp(0.0, 0.5);
        for seg in &mut self.segments {
            let factor = 1.0 + gain * (seg.stress / (1.0 + seg.stress));
            seg.radius = (seg.radius * factor).min(1.5);
        }
    }

    pub fn to_sdf_scene(&self, smooth_k: f32) -> SdfScene {
        let mut scene = SdfScene::new(smooth_k);
        for seg in &self.segments {
            scene.push(SdfPrimitive::Capsule {
                a: seg.start,
                b: seg.end,
                radius: seg.radius,
            });
        }
        scene
    }
}

#[inline]
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn normalize(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1e-8 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 1.0, 0.0]
    }
}

/// Rodrigues' rotation formula rotating vector `v` around unit `axis` by `angle`.
#[inline]
fn rotate_vec(v: [f32; 3], axis: [f32; 3], angle: f32) -> [f32; 3] {
    let k = normalize(axis);
    let c = angle.cos();
    let s = angle.sin();
    let kv = k[0] * v[0] + k[1] * v[1] + k[2] * v[2];
    let kxv = cross(k, v);
    [
        v[0] * c + kxv[0] * s + k[0] * kv * (1.0 - c),
        v[1] * c + kxv[1] * s + k[1] * kv * (1.0 - c),
        v[2] * c + kxv[2] * s + k[2] * kv * (1.0 - c),
    ]
}
