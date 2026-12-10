//! Runtime-dispatched SIMD numerical kernels (AVX2+FMA on x86_64, NEON on aarch64,
//! and portable scalar fallback). Runtime CPU feature check is cached once via `OnceLock`
//! so hot loops pay zero detection overhead.

use crate::platform::SimdBackend;
use std::sync::OnceLock;

static AVX2_FMA_AVAILABLE: OnceLock<bool> = OnceLock::new();
static AVX512F_AVAILABLE: OnceLock<bool> = OnceLock::new();

#[inline]
pub fn host_has_avx2_fma() -> bool {
    *AVX2_FMA_AVAILABLE.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

#[inline]
pub fn host_has_avx512f() -> bool {
    *AVX512F_AVAILABLE.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            std::is_x86_feature_detected!("avx512f")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

/// y[i] += a * x[i]
#[inline]
pub fn axpy_f32(backend: SimdBackend, a: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len().min(y.len());
    #[cfg(target_arch = "x86_64")]
    if backend == SimdBackend::Avx2Fma && host_has_avx2_fma() {
        unsafe {
            axpy_f32_avx2(a, &x[..n], &mut y[..n]);
        }
        return;
    }
    let _ = backend;
    axpy_f32_scalar(a, &x[..n], &mut y[..n]);
}

#[inline]
pub fn axpy_f32_scalar(a: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len().min(y.len());
    for i in 0..n {
        y[i] = a * x[i] + y[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn axpy_f32_avx2(a: f32, x: &[f32], y: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = x.len().min(y.len());
    let va = _mm256_set1_ps(a);
    let mut i = 0usize;
    while i + 8 <= n {
        let vx = _mm256_loadu_ps(x.as_ptr().add(i));
        let vy = _mm256_loadu_ps(y.as_ptr().add(i));
        let res = _mm256_fmadd_ps(va, vx, vy);
        _mm256_storeu_ps(y.as_mut_ptr().add(i), res);
        i += 8;
    }
    while i < n {
        *y.get_unchecked_mut(i) += a * *x.get_unchecked(i);
        i += 1;
    }
}

/// Dot product sum(x[i] * y[i])
#[inline]
pub fn dot_f32(backend: SimdBackend, x: &[f32], y: &[f32]) -> f32 {
    let n = x.len().min(y.len());
    #[cfg(target_arch = "x86_64")]
    if backend == SimdBackend::Avx2Fma && host_has_avx2_fma() {
        return unsafe { dot_f32_avx2(&x[..n], &y[..n]) };
    }
    let _ = backend;
    dot_f32_scalar(&x[..n], &y[..n])
}

#[inline]
pub fn dot_f32_scalar(x: &[f32], y: &[f32]) -> f32 {
    let n = x.len().min(y.len());
    let mut acc = 0.0f32;
    for i in 0..n {
        acc += x[i] * y[i];
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn dot_f32_avx2(x: &[f32], y: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len().min(y.len());
    // 4-way unrolled FMA accumulators saturate both Skylake/Zen FMA execution ports
    let mut vacc0 = _mm256_setzero_ps();
    let mut vacc1 = _mm256_setzero_ps();
    let mut vacc2 = _mm256_setzero_ps();
    let mut vacc3 = _mm256_setzero_ps();
    let xp = x.as_ptr();
    let yp = y.as_ptr();
    let mut i = 0usize;
    while i + 32 <= n {
        vacc0 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i)), _mm256_loadu_ps(yp.add(i)), vacc0);
        vacc1 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i + 8)), _mm256_loadu_ps(yp.add(i + 8)), vacc1);
        vacc2 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i + 16)), _mm256_loadu_ps(yp.add(i + 16)), vacc2);
        vacc3 = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i + 24)), _mm256_loadu_ps(yp.add(i + 24)), vacc3);
        i += 32;
    }
    let mut vacc = _mm256_add_ps(_mm256_add_ps(vacc0, vacc1), _mm256_add_ps(vacc2, vacc3));
    while i + 8 <= n {
        vacc = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(i)), _mm256_loadu_ps(yp.add(i)), vacc);
        i += 8;
    }
    let hi = _mm256_extractf128_ps(vacc, 1);
    let lo = _mm256_castps256_ps128(vacc);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    let mut acc = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
    while i < n {
        acc += *x.get_unchecked(i) * *y.get_unchecked(i);
        i += 1;
    }
    acc
}

/// Interior 7-point 3D diffusion stencil along an x-row:
/// `out[i] = c[i] + coeff * (xm[i] + xp[i] + ym[i] + yp[i] + zm[i] + zp[i] - 6.0 * c[i])`
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diffuse_row_3d_f32(
    backend: SimdBackend,
    c: &[f32],
    xm: &[f32],
    xp: &[f32],
    ym: &[f32],
    yp: &[f32],
    zm: &[f32],
    zp: &[f32],
    coeff: f32,
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if backend == SimdBackend::Avx2Fma && host_has_avx2_fma() {
        unsafe {
            diffuse_row_3d_f32_avx2(c, xm, xp, ym, yp, zm, zp, coeff, out);
        }
        return;
    }
    let _ = backend;
    diffuse_row_3d_f32_scalar(c, xm, xp, ym, yp, zm, zp, coeff, out);
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diffuse_row_3d_f32_scalar(
    c: &[f32],
    xm: &[f32],
    xp: &[f32],
    ym: &[f32],
    yp: &[f32],
    zm: &[f32],
    zp: &[f32],
    coeff: f32,
    out: &mut [f32],
) {
    let n = out.len();
    for i in 0..n {
        let lap = xm[i] + xp[i] + ym[i] + yp[i] + zm[i] + zp[i] - 6.0 * c[i];
        out[i] = c[i] + coeff * lap;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn diffuse_row_3d_f32_avx2(
    c: &[f32],
    xm: &[f32],
    xp: &[f32],
    ym: &[f32],
    yp: &[f32],
    zm: &[f32],
    zp: &[f32],
    coeff: f32,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let n = out.len();
    let vcoeff = _mm256_set1_ps(coeff);
    let vneg6 = _mm256_set1_ps(-6.0);
    let mut i = 0usize;
    while i + 8 <= n {
        let vc = _mm256_loadu_ps(c.as_ptr().add(i));
        let mut lap = _mm256_add_ps(
            _mm256_loadu_ps(xm.as_ptr().add(i)),
            _mm256_loadu_ps(xp.as_ptr().add(i)),
        );
        lap = _mm256_add_ps(lap, _mm256_loadu_ps(ym.as_ptr().add(i)));
        lap = _mm256_add_ps(lap, _mm256_loadu_ps(yp.as_ptr().add(i)));
        lap = _mm256_add_ps(lap, _mm256_loadu_ps(zm.as_ptr().add(i)));
        lap = _mm256_add_ps(lap, _mm256_loadu_ps(zp.as_ptr().add(i)));
        lap = _mm256_fmadd_ps(vneg6, vc, lap);
        let res = _mm256_fmadd_ps(vcoeff, lap, vc);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), res);
        i += 8;
    }
    while i < n {
        let ci = *c.get_unchecked(i);
        let lap = *xm.get_unchecked(i)
            + *xp.get_unchecked(i)
            + *ym.get_unchecked(i)
            + *yp.get_unchecked(i)
            + *zm.get_unchecked(i)
            + *zp.get_unchecked(i)
            - 6.0 * ci;
        *out.get_unchecked_mut(i) = ci + coeff * lap;
        i += 1;
    }
}

/// Plane-level AVX2+FMA 3D 7-point diffusion stencil.
/// Enters `#[target_feature]` ONCE per Z-plane (instead of per row), eliminating
/// per-row call/vzeroupper boundaries and hoisting SIMD constants across all Y rows.
/// `bc_mode`: 0 = Neumann, 1 = Dirichlet, 2 = Periodic.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn diffuse_plane_3d_f32_avx2(
    src: &[f32],
    out_plane: &mut [f32],
    z: usize,
    nx: usize,
    ny: usize,
    nz: usize,
    coeff: f32,
    bc_mode: u8,
    dirichlet_val: f32,
) {
    use std::arch::x86_64::*;
    let plane = nx * ny;
    let zm_z = if bc_mode == 2 {
        if z == 0 { nz - 1 } else { z - 1 }
    } else {
        z.saturating_sub(1)
    };
    let zp_z = if bc_mode == 2 {
        if z + 1 == nz { 0 } else { z + 1 }
    } else {
        (z + 1).min(nz - 1)
    };

    if bc_mode == 1 && (z == 0 || z + 1 == nz) {
        out_plane.fill(dirichlet_val);
        return;
    }

    let vcoeff = _mm256_set1_ps(coeff);
    let vneg6 = _mm256_set1_ps(-6.0);
    let z_base = z * plane;
    let zm_base = zm_z * plane;
    let zp_base = zp_z * plane;
    let src_ptr = src.as_ptr();
    let out_ptr = out_plane.as_mut_ptr();
    let interior_n = nx - 2;

    for y in 0..ny {
        let row_off = y * nx;
        if bc_mode == 1 && (y == 0 || y + 1 == ny) {
            out_plane[row_off..row_off + nx].fill(dirichlet_val);
            continue;
        }
        let ym_y = if bc_mode == 2 {
            if y == 0 { ny - 1 } else { y - 1 }
        } else {
            y.saturating_sub(1)
        };
        let yp_y = if bc_mode == 2 {
            if y + 1 == ny { 0 } else { y + 1 }
        } else {
            (y + 1).min(ny - 1)
        };

        let c_p = src_ptr.add(z_base + row_off);
        let ym_p = src_ptr.add(z_base + ym_y * nx);
        let yp_p = src_ptr.add(z_base + yp_y * nx);
        let zm_p = src_ptr.add(zm_base + row_off);
        let zp_p = src_ptr.add(zp_base + row_off);
        let o_p = out_ptr.add(row_off);

        let mut i = 0usize;
        while i + 8 <= interior_n {
            let x = i + 1;
            let vc = _mm256_loadu_ps(c_p.add(x));
            let mut lap = _mm256_add_ps(_mm256_loadu_ps(c_p.add(x - 1)), _mm256_loadu_ps(c_p.add(x + 1)));
            lap = _mm256_add_ps(lap, _mm256_loadu_ps(ym_p.add(x)));
            lap = _mm256_add_ps(lap, _mm256_loadu_ps(yp_p.add(x)));
            lap = _mm256_add_ps(lap, _mm256_loadu_ps(zm_p.add(x)));
            lap = _mm256_add_ps(lap, _mm256_loadu_ps(zp_p.add(x)));
            lap = _mm256_fmadd_ps(vneg6, vc, lap);
            let res = _mm256_fmadd_ps(vcoeff, lap, vc);
            _mm256_storeu_ps(o_p.add(x), res);
            i += 8;
        }
        while i < interior_n {
            let x = i + 1;
            let ci = *c_p.add(x);
            let lap = *c_p.add(x - 1)
                + *c_p.add(x + 1)
                + *ym_p.add(x)
                + *yp_p.add(x)
                + *zm_p.add(x)
                + *zp_p.add(x)
                - 6.0 * ci;
            *o_p.add(x) = ci + coeff * lap;
            i += 1;
        }

        // X endpoints
        match bc_mode {
            1 => {
                *o_p = dirichlet_val;
                *o_p.add(nx - 1) = dirichlet_val;
            }
            0 => {
                let c0 = *c_p;
                *o_p = c0 + coeff * (c0 + *c_p.add(1) + *ym_p + *yp_p + *zm_p + *zp_p - 6.0 * c0);
                let cn = *c_p.add(nx - 1);
                *o_p.add(nx - 1) = cn
                    + coeff
                        * (*c_p.add(nx - 2)
                            + cn
                            + *ym_p.add(nx - 1)
                            + *yp_p.add(nx - 1)
                            + *zm_p.add(nx - 1)
                            + *zp_p.add(nx - 1)
                            - 6.0 * cn);
            }
            _ => {
                let c0 = *c_p;
                *o_p = c0
                    + coeff
                        * (*c_p.add(nx - 1) + *c_p.add(1) + *ym_p + *yp_p + *zm_p + *zp_p
                            - 6.0 * c0);
                let cn = *c_p.add(nx - 1);
                *o_p.add(nx - 1) = cn
                    + coeff
                        * (*c_p.add(nx - 2)
                            + *c_p
                            + *ym_p.add(nx - 1)
                            + *yp_p.add(nx - 1)
                            + *zm_p.add(nx - 1)
                            + *zp_p.add(nx - 1)
                            - 6.0 * cn);
            }
        }
    }
}

/// Plane-level AVX2+FMA 3D Gray-Scott reaction-diffusion stencil (hoisted across all Y rows).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gray_scott_plane_3d_f32_avx2(
    u_src: &[f32],
    v_src: &[f32],
    uo_plane: &mut [f32],
    vo_plane: &mut [f32],
    z: usize,
    nx: usize,
    ny: usize,
    nz: usize,
    du_c: f32,
    dv_c: f32,
    feed: f32,
    fk: f32,
    sub_dt: f32,
) {
    use std::arch::x86_64::*;
    let plane = nx * ny;
    let zm = if z == 0 { nz - 1 } else { z - 1 };
    let zp = if z + 1 == nz { 0 } else { z + 1 };

    let vneg6 = _mm256_set1_ps(-6.0);
    let vdu = _mm256_set1_ps(du_c);
    let vdv = _mm256_set1_ps(dv_c);
    let vfeed = _mm256_set1_ps(feed);
    let vfk = _mm256_set1_ps(fk);
    let vdt = _mm256_set1_ps(sub_dt);
    let vzero = _mm256_setzero_ps();
    let vone = _mm256_set1_ps(1.0);

    let z_base = z * plane;
    let zm_base = zm * plane;
    let zp_base = zp * plane;
    let up = u_src.as_ptr();
    let vp = v_src.as_ptr();
    let uop = uo_plane.as_mut_ptr();
    let vop = vo_plane.as_mut_ptr();
    let interior_n = nx - 2;

    for y in 0..ny {
        let ym = if y == 0 { ny - 1 } else { y - 1 };
        let yp = if y + 1 == ny { 0 } else { y + 1 };
        let row = y * nx;

        let uc = up.add(z_base + row);
        let uym = up.add(z_base + ym * nx);
        let uyp = up.add(z_base + yp * nx);
        let uzm = up.add(zm_base + row);
        let uzp = up.add(zp_base + row);

        let vc = vp.add(z_base + row);
        let vym = vp.add(z_base + ym * nx);
        let vyp = vp.add(z_base + yp * nx);
        let vzm = vp.add(zm_base + row);
        let vzp = vp.add(zp_base + row);

        let uo = uop.add(row);
        let vo = vop.add(row);

        let mut i = 0usize;
        while i + 8 <= interior_n {
            let x = i + 1;
            let vu = _mm256_loadu_ps(uc.add(x));
            let vv = _mm256_loadu_ps(vc.add(x));

            let mut lu = _mm256_add_ps(_mm256_loadu_ps(uc.add(x - 1)), _mm256_loadu_ps(uc.add(x + 1)));
            lu = _mm256_add_ps(lu, _mm256_loadu_ps(uym.add(x)));
            lu = _mm256_add_ps(lu, _mm256_loadu_ps(uyp.add(x)));
            lu = _mm256_add_ps(lu, _mm256_loadu_ps(uzm.add(x)));
            lu = _mm256_add_ps(lu, _mm256_loadu_ps(uzp.add(x)));
            lu = _mm256_fmadd_ps(vneg6, vu, lu);

            let mut lv = _mm256_add_ps(_mm256_loadu_ps(vc.add(x - 1)), _mm256_loadu_ps(vc.add(x + 1)));
            lv = _mm256_add_ps(lv, _mm256_loadu_ps(vym.add(x)));
            lv = _mm256_add_ps(lv, _mm256_loadu_ps(vyp.add(x)));
            lv = _mm256_add_ps(lv, _mm256_loadu_ps(vzm.add(x)));
            lv = _mm256_add_ps(lv, _mm256_loadu_ps(vzp.add(x)));
            lv = _mm256_fmadd_ps(vneg6, vv, lv);

            let uvv = _mm256_mul_ps(vu, _mm256_mul_ps(vv, vv));
            let react_u = _mm256_fmsub_ps(vfeed, _mm256_sub_ps(vone, vu), uvv);
            let react_v = _mm256_fnmadd_ps(vfk, vv, uvv);

            let un = _mm256_fmadd_ps(vdt, react_u, _mm256_fmadd_ps(vdu, lu, vu));
            let vn = _mm256_fmadd_ps(vdt, react_v, _mm256_fmadd_ps(vdv, lv, vv));

            _mm256_storeu_ps(uo.add(x), _mm256_min_ps(vone, _mm256_max_ps(vzero, un)));
            _mm256_storeu_ps(vo.add(x), _mm256_min_ps(vone, _mm256_max_ps(vzero, vn)));
            i += 8;
        }
        while i < interior_n {
            let x = i + 1;
            let u = *uc.add(x);
            let v = *vc.add(x);
            let lu = *uc.add(x - 1) + *uc.add(x + 1) + *uym.add(x) + *uyp.add(x) + *uzm.add(x) + *uzp.add(x) - 6.0 * u;
            let lv = *vc.add(x - 1) + *vc.add(x + 1) + *vym.add(x) + *vyp.add(x) + *vzm.add(x) + *vzp.add(x) - 6.0 * v;
            let uvv = u * v * v;
            *uo.add(x) = (u + du_c * lu + sub_dt * (-uvv + feed * (1.0 - u))).clamp(0.0, 1.0);
            *vo.add(x) = (v + dv_c * lv + sub_dt * (uvv - fk * v)).clamp(0.0, 1.0);
            i += 1;
        }

        for &(x, xm, xp) in &[(0usize, nx - 1, 1usize), (nx - 1, nx - 2, 0usize)] {
            let u = *uc.add(x);
            let v = *vc.add(x);
            let lu = *uc.add(xm) + *uc.add(xp) + *uym.add(x) + *uyp.add(x) + *uzm.add(x) + *uzp.add(x) - 6.0 * u;
            let lv = *vc.add(xm) + *vc.add(xp) + *vym.add(x) + *vyp.add(x) + *vzm.add(x) + *vzp.add(x) - 6.0 * v;
            let uvv = u * v * v;
            *uo.add(x) = (u + du_c * lu + sub_dt * (-uvv + feed * (1.0 - u))).clamp(0.0, 1.0);
            *vo.add(x) = (v + dv_c * lv + sub_dt * (uvv - fk * v)).clamp(0.0, 1.0);
        }
    }
}

/// 8-gene GRN 8x8 matrix-vector product via AVX2 (computes all 8 dot products in 2x4-row SIMD).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn grn_matvec8_avx2(weights: &[[f32; 8]; 8], expr: &[f32; 8], out: &mut [f32; 8]) {
    use std::arch::x86_64::*;
    let ve = _mm256_loadu_ps(expr.as_ptr());

    let p0 = _mm256_mul_ps(_mm256_loadu_ps(weights[0].as_ptr()), ve);
    let p1 = _mm256_mul_ps(_mm256_loadu_ps(weights[1].as_ptr()), ve);
    let p2 = _mm256_mul_ps(_mm256_loadu_ps(weights[2].as_ptr()), ve);
    let p3 = _mm256_mul_ps(_mm256_loadu_ps(weights[3].as_ptr()), ve);
    let h01 = _mm256_hadd_ps(p0, p1);
    let h23 = _mm256_hadd_ps(p2, p3);
    let s03 = _mm256_hadd_ps(h01, h23);
    let r03 = _mm_add_ps(_mm256_castps256_ps128(s03), _mm256_extractf128_ps(s03, 1));
    _mm_storeu_ps(out.as_mut_ptr(), r03);

    let p4 = _mm256_mul_ps(_mm256_loadu_ps(weights[4].as_ptr()), ve);
    let p5 = _mm256_mul_ps(_mm256_loadu_ps(weights[5].as_ptr()), ve);
    let p6 = _mm256_mul_ps(_mm256_loadu_ps(weights[6].as_ptr()), ve);
    let p7 = _mm256_mul_ps(_mm256_loadu_ps(weights[7].as_ptr()), ve);
    let h45 = _mm256_hadd_ps(p4, p5);
    let h67 = _mm256_hadd_ps(p6, p7);
    let s47 = _mm256_hadd_ps(h45, h67);
    let r47 = _mm_add_ps(_mm256_castps256_ps128(s47), _mm256_extractf128_ps(s47, 1));
    _mm_storeu_ps(out.as_mut_ptr().add(4), r47);
}

/// Vectorized interior 3D Gray-Scott reaction-diffusion row kernel (8 voxels wide with AVX2+FMA).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gray_scott_row_f32(
    use_avx2: bool,
    uc: &[f32], uxm: &[f32], uxp: &[f32], uym: &[f32], uyp: &[f32], uzm: &[f32], uzp: &[f32],
    vc: &[f32], vxm: &[f32], vxp: &[f32], vym: &[f32], vyp: &[f32], vzm: &[f32], vzp: &[f32],
    du_c: f32, dv_c: f32, feed: f32, fk: f32, sub_dt: f32,
    uo: &mut [f32], vo: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        unsafe {
            gray_scott_row_f32_avx2(
                uc, uxm, uxp, uym, uyp, uzm, uzp,
                vc, vxm, vxp, vym, vyp, vzm, vzp,
                du_c, dv_c, feed, fk, sub_dt, uo, vo,
            );
        }
        return;
    }
    let _ = use_avx2;
    gray_scott_row_f32_scalar(
        uc, uxm, uxp, uym, uyp, uzm, uzp,
        vc, vxm, vxp, vym, vyp, vzm, vzp,
        du_c, dv_c, feed, fk, sub_dt, uo, vo,
    );
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gray_scott_row_f32_scalar(
    uc: &[f32], uxm: &[f32], uxp: &[f32], uym: &[f32], uyp: &[f32], uzm: &[f32], uzp: &[f32],
    vc: &[f32], vxm: &[f32], vxp: &[f32], vym: &[f32], vyp: &[f32], vzm: &[f32], vzp: &[f32],
    du_c: f32, dv_c: f32, feed: f32, fk: f32, sub_dt: f32,
    uo: &mut [f32], vo: &mut [f32],
) {
    let n = uo.len();
    for i in 0..n {
        let u = uc[i];
        let v = vc[i];
        let lu = uxm[i] + uxp[i] + uym[i] + uyp[i] + uzm[i] + uzp[i] - 6.0 * u;
        let lv = vxm[i] + vxp[i] + vym[i] + vyp[i] + vzm[i] + vzp[i] - 6.0 * v;
        let uvv = u * v * v;
        uo[i] = (u + du_c * lu + sub_dt * (-uvv + feed * (1.0 - u))).clamp(0.0, 1.0);
        vo[i] = (v + dv_c * lv + sub_dt * (uvv - fk * v)).clamp(0.0, 1.0);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gray_scott_row_f32_avx2(
    uc: &[f32], uxm: &[f32], uxp: &[f32], uym: &[f32], uyp: &[f32], uzm: &[f32], uzp: &[f32],
    vc: &[f32], vxm: &[f32], vxp: &[f32], vym: &[f32], vyp: &[f32], vzm: &[f32], vzp: &[f32],
    du_c: f32, dv_c: f32, feed: f32, fk: f32, sub_dt: f32,
    uo: &mut [f32], vo: &mut [f32],
) {
    use std::arch::x86_64::*;
    let n = uo.len();
    let vneg6 = _mm256_set1_ps(-6.0);
    let vdu = _mm256_set1_ps(du_c);
    let vdv = _mm256_set1_ps(dv_c);
    let vfeed = _mm256_set1_ps(feed);
    let vfk = _mm256_set1_ps(fk);
    let vdt = _mm256_set1_ps(sub_dt);
    let vzero = _mm256_setzero_ps();
    let vone = _mm256_set1_ps(1.0);

    let mut i = 0usize;
    while i + 8 <= n {
        let vu = _mm256_loadu_ps(uc.as_ptr().add(i));
        let vv = _mm256_loadu_ps(vc.as_ptr().add(i));

        let mut lu = _mm256_add_ps(_mm256_loadu_ps(uxm.as_ptr().add(i)), _mm256_loadu_ps(uxp.as_ptr().add(i)));
        lu = _mm256_add_ps(lu, _mm256_loadu_ps(uym.as_ptr().add(i)));
        lu = _mm256_add_ps(lu, _mm256_loadu_ps(uyp.as_ptr().add(i)));
        lu = _mm256_add_ps(lu, _mm256_loadu_ps(uzm.as_ptr().add(i)));
        lu = _mm256_add_ps(lu, _mm256_loadu_ps(uzp.as_ptr().add(i)));
        lu = _mm256_fmadd_ps(vneg6, vu, lu);

        let mut lv = _mm256_add_ps(_mm256_loadu_ps(vxm.as_ptr().add(i)), _mm256_loadu_ps(vxp.as_ptr().add(i)));
        lv = _mm256_add_ps(lv, _mm256_loadu_ps(vym.as_ptr().add(i)));
        lv = _mm256_add_ps(lv, _mm256_loadu_ps(vyp.as_ptr().add(i)));
        lv = _mm256_add_ps(lv, _mm256_loadu_ps(vzm.as_ptr().add(i)));
        lv = _mm256_add_ps(lv, _mm256_loadu_ps(vzp.as_ptr().add(i)));
        lv = _mm256_fmadd_ps(vneg6, vv, lv);

        let uvv = _mm256_mul_ps(vu, _mm256_mul_ps(vv, vv));
        let react_u = _mm256_fmsub_ps(vfeed, _mm256_sub_ps(vone, vu), uvv);
        let react_v = _mm256_fnmadd_ps(vfk, vv, uvv);

        let un = _mm256_fmadd_ps(vdt, react_u, _mm256_fmadd_ps(vdu, lu, vu));
        let vn = _mm256_fmadd_ps(vdt, react_v, _mm256_fmadd_ps(vdv, lv, vv));

        _mm256_storeu_ps(uo.as_mut_ptr().add(i), _mm256_min_ps(vone, _mm256_max_ps(vzero, un)));
        _mm256_storeu_ps(vo.as_mut_ptr().add(i), _mm256_min_ps(vone, _mm256_max_ps(vzero, vn)));
        i += 8;
    }
    while i < n {
        let u = *uc.get_unchecked(i);
        let v = *vc.get_unchecked(i);
        let lu = *uxm.get_unchecked(i) + *uxp.get_unchecked(i)
            + *uym.get_unchecked(i) + *uyp.get_unchecked(i)
            + *uzm.get_unchecked(i) + *uzp.get_unchecked(i) - 6.0 * u;
        let lv = *vxm.get_unchecked(i) + *vxp.get_unchecked(i)
            + *vym.get_unchecked(i) + *vyp.get_unchecked(i)
            + *vzm.get_unchecked(i) + *vzp.get_unchecked(i) - 6.0 * v;
        let uvv = u * v * v;
        *uo.get_unchecked_mut(i) = (u + du_c * lu + sub_dt * (-uvv + feed * (1.0 - u))).clamp(0.0, 1.0);
        *vo.get_unchecked_mut(i) = (v + dv_c * lv + sub_dt * (uvv - fk * v)).clamp(0.0, 1.0);
        i += 1;
    }
}

/// Vectorized PBD SoA position prediction:
/// `prev[i] = pos[i]; vel[i] *= damping; pos[i] += vel[i] * dt;`
#[inline]
pub fn pbd_integrate_f32(
    backend: SimdBackend,
    pos: &mut [f32],
    prev: &mut [f32],
    vel: &mut [f32],
    damping: f32,
    dt: f32,
) {
    let n = pos.len().min(prev.len()).min(vel.len());
    #[cfg(target_arch = "x86_64")]
    if backend == SimdBackend::Avx2Fma && host_has_avx2_fma() {
        unsafe {
            pbd_integrate_f32_avx2(&mut pos[..n], &mut prev[..n], &mut vel[..n], damping, dt);
        }
        return;
    }
    let _ = backend;
    pbd_integrate_f32_scalar(&mut pos[..n], &mut prev[..n], &mut vel[..n], damping, dt);
}

#[inline]
pub fn pbd_integrate_f32_scalar(
    pos: &mut [f32],
    prev: &mut [f32],
    vel: &mut [f32],
    damping: f32,
    dt: f32,
) {
    let n = pos.len().min(prev.len()).min(vel.len());
    for i in 0..n {
        prev[i] = pos[i];
        vel[i] *= damping;
        pos[i] += vel[i] * dt;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn pbd_integrate_f32_avx2(
    pos: &mut [f32],
    prev: &mut [f32],
    vel: &mut [f32],
    damping: f32,
    dt: f32,
) {
    use std::arch::x86_64::*;
    let n = pos.len().min(prev.len()).min(vel.len());
    let vdamp = _mm256_set1_ps(damping);
    let vdt = _mm256_set1_ps(dt);
    let mut i = 0usize;
    while i + 8 <= n {
        let vp = _mm256_loadu_ps(pos.as_ptr().add(i));
        let vv = _mm256_mul_ps(_mm256_loadu_ps(vel.as_ptr().add(i)), vdamp);
        let vp_next = _mm256_fmadd_ps(vv, vdt, vp);
        _mm256_storeu_ps(prev.as_mut_ptr().add(i), vp);
        _mm256_storeu_ps(vel.as_mut_ptr().add(i), vv);
        _mm256_storeu_ps(pos.as_mut_ptr().add(i), vp_next);
        i += 8;
    }
    while i < n {
        let p = *pos.get_unchecked(i);
        let v = *vel.get_unchecked(i) * damping;
        *prev.get_unchecked_mut(i) = p;
        *vel.get_unchecked_mut(i) = v;
        *pos.get_unchecked_mut(i) = p + v * dt;
        i += 1;
    }
}

/// Vectorized PBD velocity derivation from corrected positions: `vel[i] = (pos[i] - prev[i]) * inv_dt`.
#[inline]
pub fn pbd_update_vel_f32(
    backend: SimdBackend,
    pos: &[f32],
    prev: &[f32],
    vel: &mut [f32],
    inv_dt: f32,
) {
    let n = pos.len().min(prev.len()).min(vel.len());
    #[cfg(target_arch = "x86_64")]
    if (backend == SimdBackend::Avx2Fma || backend == SimdBackend::Avx512) && host_has_avx2_fma() {
        unsafe {
            pbd_update_vel_f32_avx2(&pos[..n], &prev[..n], &mut vel[..n], inv_dt);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if backend == SimdBackend::Neon {
        unsafe {
            pbd_update_vel_f32_neon(&pos[..n], &prev[..n], &mut vel[..n], inv_dt);
        }
        return;
    }
    let _ = backend;
    pbd_update_vel_f32_scalar(&pos[..n], &prev[..n], &mut vel[..n], inv_dt);
}

#[inline]
pub fn pbd_update_vel_f32_scalar(pos: &[f32], prev: &[f32], vel: &mut [f32], inv_dt: f32) {
    let n = pos.len().min(prev.len()).min(vel.len());
    for i in 0..n {
        vel[i] = (pos[i] - prev[i]) * inv_dt;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn pbd_update_vel_f32_avx2(pos: &[f32], prev: &[f32], vel: &mut [f32], inv_dt: f32) {
    use std::arch::x86_64::*;
    let n = pos.len().min(prev.len()).min(vel.len());
    let vinv = _mm256_set1_ps(inv_dt);
    let mut i = 0usize;
    while i + 8 <= n {
        let vp = _mm256_loadu_ps(pos.as_ptr().add(i));
        let vpr = _mm256_loadu_ps(prev.as_ptr().add(i));
        let vv = _mm256_mul_ps(_mm256_sub_ps(vp, vpr), vinv);
        _mm256_storeu_ps(vel.as_mut_ptr().add(i), vv);
        i += 8;
    }
    while i < n {
        *vel.get_unchecked_mut(i) = (*pos.get_unchecked(i) - *prev.get_unchecked(i)) * inv_dt;
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn pbd_update_vel_f32_neon(pos: &[f32], prev: &[f32], vel: &mut [f32], inv_dt: f32) {
    use std::arch::aarch64::*;
    let n = pos.len().min(prev.len()).min(vel.len());
    let vinv = vdupq_n_f32(inv_dt);
    let mut i = 0usize;
    while i + 4 <= n {
        let vp = vld1q_f32(pos.as_ptr().add(i));
        let vpr = vld1q_f32(prev.as_ptr().add(i));
        let vv = vmulq_f32(vsubq_f32(vp, vpr), vinv);
        vst1q_f32(vel.as_mut_ptr().add(i), vv);
        i += 4;
    }
    while i < n {
        *vel.get_unchecked_mut(i) = (*pos.get_unchecked(i) - *prev.get_unchecked(i)) * inv_dt;
        i += 1;
    }
}
