//! Composable 3D Signed Distance Fields (SDF) with exact AABB lower-bound spatial culling
//! and C1-continuous polynomial smooth-minimum blending.

#[derive(Debug, Clone, Copy)]
pub enum SdfPrimitive {
    Sphere {
        center: [f32; 3],
        radius: f32,
    },
    Capsule {
        a: [f32; 3],
        b: [f32; 3],
        radius: f32,
    },
    Box {
        center: [f32; 3],
        half_extents: [f32; 3],
    },
}

impl SdfPrimitive {
    #[inline]
    pub fn eval(&self, p: [f32; 3]) -> f32 {
        match *self {
            SdfPrimitive::Sphere { center, radius } => {
                let dx = p[0] - center[0];
                let dy = p[1] - center[1];
                let dz = p[2] - center[2];
                (dx * dx + dy * dy + dz * dz).sqrt() - radius
            }
            SdfPrimitive::Capsule { a, b, radius } => {
                let pax = p[0] - a[0];
                let pay = p[1] - a[1];
                let paz = p[2] - a[2];
                let bax = b[0] - a[0];
                let bay = b[1] - a[1];
                let baz = b[2] - a[2];
                let denom = bax * bax + bay * bay + baz * baz;
                let h = if denom > 1e-12 {
                    ((pax * bax + pay * bay + paz * baz) / denom).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let dx = pax - bax * h;
                let dy = pay - bay * h;
                let dz = paz - baz * h;
                (dx * dx + dy * dy + dz * dz).sqrt() - radius
            }
            SdfPrimitive::Box {
                center,
                half_extents,
            } => {
                let qx = (p[0] - center[0]).abs() - half_extents[0];
                let qy = (p[1] - center[1]).abs() - half_extents[1];
                let qz = (p[2] - center[2]).abs() - half_extents[2];
                let ox = qx.max(0.0);
                let oy = qy.max(0.0);
                let oz = qz.max(0.0);
                (ox * ox + oy * oy + oz * oz).sqrt() + qx.max(qy.max(qz)).min(0.0)
            }
        }
    }

    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        match *self {
            SdfPrimitive::Sphere { center, radius } => (
                [center[0] - radius, center[1] - radius, center[2] - radius],
                [center[0] + radius, center[1] + radius, center[2] + radius],
            ),
            SdfPrimitive::Capsule { a, b, radius } => (
                [
                    a[0].min(b[0]) - radius,
                    a[1].min(b[1]) - radius,
                    a[2].min(b[2]) - radius,
                ],
                [
                    a[0].max(b[0]) + radius,
                    a[1].max(b[1]) + radius,
                    a[2].max(b[2]) + radius,
                ],
            ),
            SdfPrimitive::Box {
                center,
                half_extents,
            } => (
                [
                    center[0] - half_extents[0],
                    center[1] - half_extents[1],
                    center[2] - half_extents[2],
                ],
                [
                    center[0] + half_extents[0],
                    center[1] + half_extents[1],
                    center[2] + half_extents[2],
                ],
            ),
        }
    }
}

/// Exact distance lower bound from point `p` to AABB `[lo, hi]` (0.0 if inside).
#[inline]
fn aabb_dist_sq(p: [f32; 3], lo: [f32; 3], hi: [f32; 3]) -> f32 {
    let dx = if p[0] < lo[0] {
        lo[0] - p[0]
    } else if p[0] > hi[0] {
        p[0] - hi[0]
    } else {
        0.0
    };
    let dy = if p[1] < lo[1] {
        lo[1] - p[1]
    } else if p[1] > hi[1] {
        p[1] - hi[1]
    } else {
        0.0
    };
    let dz = if p[2] < lo[2] {
        lo[2] - p[2]
    } else if p[2] > hi[2] {
        p[2] - hi[2]
    } else {
        0.0
    };
    dx * dx + dy * dy + dz * dz
}

/// Polynomial C1-continuous smooth minimum blending (Inigo Quilez smin).
#[inline]
pub fn smin_poly(a: f32, b: f32, k: f32) -> f32 {
    if k <= 1e-6 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

#[derive(Debug, Clone)]
pub struct SdfScene {
    pub primitives: Vec<SdfPrimitive>,
    prim_bounds: Vec<([f32; 3], [f32; 3])>,
    pub smooth_k: f32,
}

impl SdfScene {
    pub fn new(smooth_k: f32) -> Self {
        Self {
            primitives: Vec::new(),
            prim_bounds: Vec::new(),
            smooth_k: smooth_k.max(0.0),
        }
    }

    pub fn push(&mut self, prim: SdfPrimitive) {
        self.prim_bounds.push(prim.bounds());
        self.primitives.push(prim);
    }

    /// Evaluate scene SDF with exact AABB lower-bound pruning (zero approximation error:
    /// since `prim.eval(p) >= dist(p, AABB)`, if `dist(p, AABB) >= d + smooth_k` then `smin_poly`
    /// is identically equal to `d`).
    #[inline]
    pub fn eval(&self, p: [f32; 3]) -> f32 {
        if self.primitives.is_empty() {
            return 1.0;
        }
        let k = self.smooth_k;
        let mut d = self.primitives[0].eval(p);
        for i in 1..self.primitives.len() {
            let cutoff = d + k;
            if cutoff > 0.0 {
                let (lo, hi) = self.prim_bounds[i];
                if aabb_dist_sq(p, lo, hi) >= cutoff * cutoff {
                    continue;
                }
            }
            d = smin_poly(d, self.primitives[i].eval(p), k);
        }
        d
    }

    #[inline]
    pub fn normal(&self, p: [f32; 3], eps: f32) -> [f32; 3] {
        let e = eps.max(1e-4);
        let gx = self.eval([p[0] + e, p[1], p[2]]) - self.eval([p[0] - e, p[1], p[2]]);
        let gy = self.eval([p[0], p[1] + e, p[2]]) - self.eval([p[0], p[1] - e, p[2]]);
        let gz = self.eval([p[0], p[1], p[2] + e]) - self.eval([p[0], p[1], p[2] - e]);
        let len = (gx * gx + gy * gy + gz * gz).sqrt();
        if len > 1e-8 {
            [gx / len, gy / len, gz / len]
        } else {
            [0.0, 1.0, 0.0]
        }
    }

    pub fn bounding_box(&self, margin: f32) -> ([f32; 3], [f32; 3]) {
        if self.primitives.is_empty() {
            return ([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
        }
        let (mut lo, mut hi) = self.prim_bounds[0];
        for &(p_lo, p_hi) in &self.prim_bounds[1..] {
            for k in 0..3 {
                lo[k] = lo[k].min(p_lo[k]);
                hi[k] = hi[k].max(p_hi[k]);
            }
        }
        let pad = margin + self.smooth_k * 0.5;
        for k in 0..3 {
            lo[k] -= pad;
            hi[k] += pad;
        }
        (lo, hi)
    }
}
