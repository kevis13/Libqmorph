//! WGSL Compute Shaders for the `libqmorph` Vulkan GPU Backend.
//! All shaders are compiled purely in-process via `wgpu` + `naga` (no external SDK required)
//! and numerically match their CPU reference implementations.

/// 1. 3D 6-neighbor explicit scalar diffusion (Neumann=0, Dirichlet=1, Periodic=2).
pub const DIFFUSE_3D_WGSL: &str = r#"
struct DiffuseParams {
    nx: u32,
    ny: u32,
    nz: u32,
    bc_mode: u32,
    coeff: f32,
    dirichlet_val: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: DiffuseParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

fn idx(x: u32, y: u32, z: u32) -> u32 {
    return (z * params.ny + y) * params.nx + x;
}

@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let z = gid.z;
    if (x >= params.nx || y >= params.ny || z >= params.nz) {
        return;
    }

    let id = idx(x, y, z);

    if (params.bc_mode == 1u) {
        if (x == 0u || x + 1u == params.nx || y == 0u || y + 1u == params.ny || z == 0u || z + 1u == params.nz) {
            dst[id] = params.dirichlet_val;
            return;
        }
    }

    var xm: u32;
    var xp: u32;
    var ym: u32;
    var yp: u32;
    var zm: u32;
    var zp: u32;

    if (params.bc_mode == 2u) {
        xm = select(x - 1u, params.nx - 1u, x == 0u);
        xp = select(x + 1u, 0u, x + 1u == params.nx);
        ym = select(y - 1u, params.ny - 1u, y == 0u);
        yp = select(y + 1u, 0u, y + 1u == params.ny);
        zm = select(z - 1u, params.nz - 1u, z == 0u);
        zp = select(z + 1u, 0u, z + 1u == params.nz);
    } else {
        xm = select(x - 1u, 0u, x == 0u);
        xp = select(x + 1u, params.nx - 1u, x + 1u == params.nx);
        ym = select(y - 1u, 0u, y == 0u);
        yp = select(y + 1u, params.ny - 1u, y + 1u == params.ny);
        zm = select(z - 1u, 0u, z == 0u);
        zp = select(z + 1u, params.nz - 1u, z + 1u == params.nz);
    }

    let c = src[id];
    let lap = src[idx(xm, y, z)] + src[idx(xp, y, z)]
            + src[idx(x, ym, z)] + src[idx(x, yp, z)]
            + src[idx(x, y, zm)] + src[idx(x, y, zp)]
            - 6.0 * c;
    dst[id] = c + params.coeff * lap;
}
"#;

/// 2. 3D Periodic Gray-Scott Reaction-Diffusion (matches `ScalarFieldGrid::step_gray_scott`).
pub const GRAY_SCOTT_3D_WGSL: &str = r#"
struct GsParams {
    nx: u32,
    ny: u32,
    nz: u32,
    _pad: u32,
    du_c: f32,
    dv_c: f32,
    feed: f32,
    fk: f32,
    sub_dt: f32,
    _p1: f32,
    _p2: f32,
    _p3: f32,
};

@group(0) @binding(0) var<uniform> params: GsParams;
@group(0) @binding(1) var<storage, read> u_src: array<f32>;
@group(0) @binding(2) var<storage, read> v_src: array<f32>;
@group(0) @binding(3) var<storage, read_write> u_dst: array<f32>;
@group(0) @binding(4) var<storage, read_write> v_dst: array<f32>;

fn idx(x: u32, y: u32, z: u32) -> u32 {
    return (z * params.ny + y) * params.nx + x;
}

@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let z = gid.z;
    if (x >= params.nx || y >= params.ny || z >= params.nz) {
        return;
    }

    let xm = select(x - 1u, params.nx - 1u, x == 0u);
    let xp = select(x + 1u, 0u, x + 1u == params.nx);
    let ym = select(y - 1u, params.ny - 1u, y == 0u);
    let yp = select(y + 1u, 0u, y + 1u == params.ny);
    let zm = select(z - 1u, params.nz - 1u, z == 0u);
    let zp = select(z + 1u, 0u, z + 1u == params.nz);

    let id = idx(x, y, z);
    let u = u_src[id];
    let v = v_src[id];

    let lu = u_src[idx(xm, y, z)] + u_src[idx(xp, y, z)]
           + u_src[idx(x, ym, z)] + u_src[idx(x, yp, z)]
           + u_src[idx(x, y, zm)] + u_src[idx(x, y, zp)]
           - 6.0 * u;
    let lv = v_src[idx(xm, y, z)] + v_src[idx(xp, y, z)]
           + v_src[idx(x, ym, z)] + v_src[idx(x, yp, z)]
           + v_src[idx(x, y, zm)] + v_src[idx(x, y, zp)]
           - 6.0 * v;

    let uvv = u * v * v;
    let nu = u + params.du_c * lu + params.sub_dt * (-uvv + params.feed * (1.0 - u));
    let nv = v + params.dv_c * lv + params.sub_dt * (uvv - params.fk * v);
    u_dst[id] = clamp(nu, 0.0, 1.0);
    v_dst[id] = clamp(nv, 0.0, 1.0);
}
"#;

/// 3. 3D Semi-Lagrangian Fluid Advection (matches `FluidGrid3D::advect_velocity`).
pub const FLUID_ADVECT_3D_WGSL: &str = r#"
struct AdvectParams {
    nx: u32,
    ny: u32,
    nz: u32,
    periodic: u32,
    dx: f32,
    dt: f32,
    _p0: f32,
    _p1: f32,
};

@group(0) @binding(0) var<uniform> params: AdvectParams;
@group(0) @binding(1) var<storage, read> ux_in: array<f32>;
@group(0) @binding(2) var<storage, read> uy_in: array<f32>;
@group(0) @binding(3) var<storage, read> uz_in: array<f32>;
@group(0) @binding(4) var<storage, read_write> ux_out: array<f32>;
@group(0) @binding(5) var<storage, read_write> uy_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> uz_out: array<f32>;

fn idx(x: u32, y: u32, z: u32) -> u32 {
    return (z * params.ny + y) * params.nx + x;
}

fn rem_euclid(v: f32, m: f32) -> f32 {
    let r = v - floor(v / m) * m;
    return select(r, 0.0, r >= m);
}

fn sample_trilinear_ux(px: f32, py: f32, pz: f32) -> vec3<f32> {
    let inv_dx = 1.0 / params.dx;
    let fx = clamp(px * inv_dx, 0.0, f32(params.nx - 1u));
    let fy = clamp(py * inv_dx, 0.0, f32(params.ny - 1u));
    let fz = clamp(pz * inv_dx, 0.0, f32(params.nz - 1u));

    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let z0 = u32(floor(fz));
    let x1 = min(x0 + 1u, params.nx - 1u);
    let y1 = min(y0 + 1u, params.ny - 1u);
    let z1 = min(z0 + 1u, params.nz - 1u);

    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let tz = fz - f32(z0);

    let i000 = idx(x0, y0, z0);
    let i100 = idx(x1, y0, z0);
    let i010 = idx(x0, y1, z0);
    let i110 = idx(x1, y1, z0);
    let i001 = idx(x0, y0, z1);
    let i101 = idx(x1, y0, z1);
    let i011 = idx(x0, y1, z1);
    let i111 = idx(x1, y1, z1);

    let c000 = vec3<f32>(ux_in[i000], uy_in[i000], uz_in[i000]);
    let c100 = vec3<f32>(ux_in[i100], uy_in[i100], uz_in[i100]);
    let c010 = vec3<f32>(ux_in[i010], uy_in[i010], uz_in[i010]);
    let c110 = vec3<f32>(ux_in[i110], uy_in[i110], uz_in[i110]);
    let c001 = vec3<f32>(ux_in[i001], uy_in[i001], uz_in[i001]);
    let c101 = vec3<f32>(ux_in[i101], uy_in[i101], uz_in[i101]);
    let c011 = vec3<f32>(ux_in[i011], uy_in[i011], uz_in[i011]);
    let c111 = vec3<f32>(ux_in[i111], uy_in[i111], uz_in[i111]);

    let c00 = mix(c000, c100, tx);
    let c10 = mix(c010, c110, tx);
    let c01 = mix(c001, c101, tx);
    let c11 = mix(c011, c111, tx);
    let c0 = mix(c00, c10, ty);
    let c1 = mix(c01, c11, ty);
    return mix(c0, c1, tz);
}

@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let z = gid.z;
    if (x >= params.nx || y >= params.ny || z >= params.nz) {
        return;
    }

    let id = idx(x, y, z);
    var bx = f32(x) * params.dx - params.dt * ux_in[id];
    var by = f32(y) * params.dx - params.dt * uy_in[id];
    var bz = f32(z) * params.dx - params.dt * uz_in[id];

    if (params.periodic != 0u) {
        bx = rem_euclid(bx, f32(params.nx) * params.dx);
        by = rem_euclid(by, f32(params.ny) * params.dx);
        bz = rem_euclid(bz, f32(params.nz) * params.dx);
    }

    let v = sample_trilinear_ux(bx, by, bz);
    ux_out[id] = v.x;
    uy_out[id] = v.y;
    uz_out[id] = v.z;
}
"#;

/// 4. Parallel PBD Particle Integration with Drag + Boundary Constraints (10k-50k+ particles).
pub const PBD_INTEGRATE_WGSL: &str = r#"
struct PbdParams {
    count: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    dt: f32,
    drag: f32,
    dom_x: f32,
    dom_y: f32,
    dom_z: f32,
    _p3: f32,
    _p4: f32,
    _p5: f32,
};

struct ParticleState {
    pos_r: vec4<f32>,   // xyz = pos, w = radius
    vel_im: vec4<f32>,  // xyz = vel, w = inv_mass
    force: vec4<f32>,   // xyz = external fluid/chemotaxis force, w = unused
};

@group(0) @binding(0) var<uniform> params: PbdParams;
@group(0) @binding(1) var<storage, read_write> particles: array<ParticleState>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.count) {
        return;
    }

    var p = particles[i];
    let inv_m = p.vel_im.w;
    if (inv_m <= 0.0) {
        return;
    }

    var v = (p.vel_im.xyz + p.force.xyz * (params.dt * inv_m)) * params.drag;
    var pos = p.pos_r.xyz + v * params.dt;
    let r = p.pos_r.w;

    let max_b = vec3<f32>(
        max(params.dom_x - r, r),
        max(params.dom_y - r, r),
        max(params.dom_z - r, r)
    );
    let clamped = clamp(pos, vec3<f32>(r, r, r), max_b);
    // Reflect velocity slightly if hitting domain walls
    if (clamped.x != pos.x) { v.x = -v.x * 0.25; }
    if (clamped.y != pos.y) { v.y = -v.y * 0.25; }
    if (clamped.z != pos.z) { v.z = -v.z * 0.25; }

    p.pos_r = vec4<f32>(clamped, r);
    p.vel_im = vec4<f32>(v, inv_m);
    particles[i] = p;
}
"#;

/// 5. Parallel Independent Feynman Quantum Path-Integral Evaluation.
/// Evaluates `num_paths` independent branch configurations of a non-Clifford circuit
/// (layered H, Rz(angle), and CZ entanglement gates) directly in parallel on the GPU.
pub const FEYNMAN_PATHS_WGSL: &str = r#"
struct FeynmanParams {
    num_paths: u32,
    num_qubits: u32,
    target_state: u32,
    num_rz_gates: u32,
    norm_factor: f32,
    _p0: f32,
    _p1: f32,
    _p2: f32,
};

// Packed gate descriptors: (qubit, partner_or_0, kind: 0=Rz, 1=CZ, angle)
struct GateDesc {
    qubit: u32,
    partner: u32,
    kind: u32,
    angle: f32,
};

@group(0) @binding(0) var<uniform> params: FeynmanParams;
@group(0) @binding(1) var<storage, read> gates: array<GateDesc>;
@group(0) @binding(2) var<storage, read_write> out_amps: array<vec2<f32>>;

const PI: f32 = 3.14159265358979323846;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let path_idx = gid.x;
    if (path_idx >= params.num_paths) {
        return;
    }

    // Intermediate computational basis state `s` after first layer of Hadamards (|0..0> -> |+..+>)
    let s = path_idx;
    var phase: f32 = 0.0;

    // Apply all diagonal non-Clifford Rz(theta) and entangling CZ gates on basis state `s`
    for (var g: u32 = 0u; g < params.num_rz_gates; g = g + 1u) {
        let gate = gates[g];
        let bq = (s >> gate.qubit) & 1u;
        if (gate.kind == 0u) {
            // Rz(theta): exp(-i theta/2) for |0>, exp(+i theta/2) for |1>
            phase = phase + select(-0.5 * gate.angle, 0.5 * gate.angle, bq == 1u);
        } else {
            // CZ(q, partner): phase += PI if both bits are 1
            let bp = (s >> gate.partner) & 1u;
            if (bq == 1u && bp == 1u) {
                phase = phase + PI;
            }
        }
    }

    // Final Hadamard layer projection onto `target_state`: sign = (-1)^(popcount(s & target_state))
    let overlap = countOneBits(s & params.target_state);
    if ((overlap & 1u) == 1u) {
        phase = phase + PI;
    }

    out_amps[path_idx] = vec2<f32>(cos(phase) * params.norm_factor, sin(phase) * params.norm_factor);
}
"#;

/// 6. Parallel 3D Smooth-Min SDF Evaluation over an entire `(res+1)^3` corner grid.
/// Primitive kinds: 0 = Sphere (p0=center, p1.x=radius), 1 = Capsule (p0=a, p1=b, extra.x=radius),
/// 2 = Box (p0=center, p1=half_extents).
pub const SDF_EVAL_3D_WGSL: &str = r#"
struct SdfParams {
    dim: u32,
    num_prims: u32,
    _p0: u32,
    _p1: u32,
    origin_x: f32,
    origin_y: f32,
    origin_z: f32,
    step: f32,
    smooth_k: f32,
    _p2: f32,
    _p3: f32,
    _p4: f32,
};

struct GpuSdfPrimitive {
    p0: vec4<f32>,    // xyz = center or a, w = kind (0=sphere, 1=capsule, 2=box)
    p1: vec4<f32>,    // xyz = b or half_extents, w = radius
};

@group(0) @binding(0) var<uniform> params: SdfParams;
@group(0) @binding(1) var<storage, read> prims: array<GpuSdfPrimitive>;
@group(0) @binding(2) var<storage, read_write> out_sdf: array<f32>;

fn smin_poly(a: f32, b: f32, k: f32) -> f32 {
    if (k <= 1e-6) {
        return min(a, b);
    }
    let h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}

fn eval_prim(prim: GpuSdfPrimitive, p: vec3<f32>) -> f32 {
    let kind = u32(prim.p0.w + 0.5);
    if (kind == 0u) {
        return length(p - prim.p0.xyz) - prim.p1.w;
    } else if (kind == 1u) {
        let pa = p - prim.p0.xyz;
        let ba = prim.p1.xyz - prim.p0.xyz;
        let denom = dot(ba, ba);
        var h: f32 = 0.0;
        if (denom > 1e-12) {
            h = clamp(dot(pa, ba) / denom, 0.0, 1.0);
        }
        return length(pa - ba * h) - prim.p1.w;
    } else {
        let q = abs(p - prim.p0.xyz) - prim.p1.xyz;
        return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
    }
}

@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let z = gid.z;
    if (x >= params.dim || y >= params.dim || z >= params.dim) {
        return;
    }

    let pos = vec3<f32>(
        params.origin_x + f32(x) * params.step,
        params.origin_y + f32(y) * params.step,
        params.origin_z + f32(z) * params.step
    );

    var d: f32 = 1e9;
    if (params.num_prims > 0u) {
        d = eval_prim(prims[0], pos);
        for (var i: u32 = 1u; i < params.num_prims; i = i + 1u) {
            let pd = eval_prim(prims[i], pos);
            d = smin_poly(d, pd, params.smooth_k);
        }
    }

    let id = (z * params.dim + y) * params.dim + x;
    out_sdf[id] = d;
}
"#;

/// 7. Parallel Dual Contouring Stage-1 Cell Classification.
/// Reads `(res+1)^3` SDF corner buffer and emits packed 8-bit corner sign masks for all `res^3` cells.
pub const DC_CLASSIFY_3D_WGSL: &str = r#"
struct DcParams {
    res: u32,
    dim: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> params: DcParams;
@group(0) @binding(1) var<storage, read> sdf_corners: array<f32>;
@group(0) @binding(2) var<storage, read_write> cell_masks: array<u32>;

fn cidx(x: u32, y: u32, z: u32) -> u32 {
    return (z * params.dim + y) * params.dim + x;
}

@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let z = gid.z;
    if (x >= params.res || y >= params.res || z >= params.res) {
        return;
    }

    var mask: u32 = 0u;
    if (sdf_corners[cidx(x,      y,      z     )] < 0.0) { mask = mask | 1u; }
    if (sdf_corners[cidx(x + 1u, y,      z     )] < 0.0) { mask = mask | 2u; }
    if (sdf_corners[cidx(x,      y + 1u, z     )] < 0.0) { mask = mask | 4u; }
    if (sdf_corners[cidx(x + 1u, y + 1u, z     )] < 0.0) { mask = mask | 8u; }
    if (sdf_corners[cidx(x,      y,      z + 1u)] < 0.0) { mask = mask | 16u; }
    if (sdf_corners[cidx(x + 1u, y,      z + 1u)] < 0.0) { mask = mask | 32u; }
    if (sdf_corners[cidx(x,      y + 1u, z + 1u)] < 0.0) { mask = mask | 64u; }
    if (sdf_corners[cidx(x + 1u, y + 1u, z + 1u)] < 0.0) { mask = mask | 128u; }

    let cell_id = (z * params.res + y) * params.res + x;
    cell_masks[cell_id] = mask;
}
"#;
