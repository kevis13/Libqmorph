//! Stable C99-compatible ABI matching `include/qmorph.h`.
//! Every entry point validates pointers, catches Rust panics at the FFI boundary,
//! and enforces explicit ownership & lifetime semantics.

use crate::engine::{EngineConfig, QmorphEngine, TelemetrySnapshot};
use crate::error::{QM_ERR_INTERNAL_PANIC, QM_ERR_NULL_PTR, QM_OK};
use crate::platform::HardwareCapabilities;
use std::ffi::{c_char, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;

static VERSION_CSTR: &[u8] = b"libqmorph 0.1.0\0";

#[repr(C)]
pub struct QmorphHandle {
    inner: QmorphEngine,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QmorphConfigC {
    pub seed: u64,
    pub grid_nx: u32,
    pub grid_ny: u32,
    pub grid_nz: u32,
    pub initial_population: u32,
    pub max_population: u32,
    pub num_qubits: u32,
    pub num_threads: u32,
    pub operator_interval: u32,
    pub memory_budget_bytes: u64,
    pub dt: f32,
    pub base_mutation_rate: f32,
    pub needle_lib_path: *const c_char,
    pub needle_cact_path: *const c_char,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct QmorphTelemetryC {
    pub tick: u64,
    pub population: u32,
    pub total_divisions: u32,
    pub total_deaths: u32,
    pub mean_atp: f32,
    pub total_atp: f32,
    pub mean_shear: f32,
    pub max_velocity: f32,
    pub cfl_number: f32,
    pub max_divergence: f32,
    pub mean_adhesion: f32,
    pub mean_nutrient: f32,
    pub mean_heat: f32,
    pub entanglement_entropy: f32,
    pub genetic_diversity: f32,
    pub current_memory_bytes: u64,
    pub peak_memory_bytes: u64,
    pub operator_calls: u64,
    pub operator_rejections: u64,
    pub active_bonds: u32,
    pub jit_cache_entries: u32,
}

impl From<TelemetrySnapshot> for QmorphTelemetryC {
    fn from(t: TelemetrySnapshot) -> Self {
        Self {
            tick: t.tick,
            population: t.population,
            total_divisions: t.total_divisions,
            total_deaths: t.total_deaths,
            mean_atp: t.mean_atp,
            total_atp: t.total_atp,
            mean_shear: t.mean_shear,
            max_velocity: t.max_velocity,
            cfl_number: t.cfl_number,
            max_divergence: t.max_divergence,
            mean_adhesion: t.mean_adhesion,
            mean_nutrient: t.mean_nutrient,
            mean_heat: t.mean_heat,
            entanglement_entropy: t.entanglement_entropy,
            genetic_diversity: t.genetic_diversity,
            current_memory_bytes: t.current_memory_bytes,
            peak_memory_bytes: t.peak_memory_bytes,
            operator_calls: t.operator_calls,
            operator_rejections: t.operator_rejections,
            active_bonds: t.active_bonds,
            jit_cache_entries: t.jit_cache_entries,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct QmorphCapabilitiesC {
    pub simd_backend: u32,
    pub logical_cores: u32,
    pub cache_line_bytes: u32,
    pub reserved: u32,
    pub feature_flags: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QmorphDnaPatchC {
    pub target_group: u32,
    pub gene_index: u32,
    pub delta: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QmorphMeshBufferC {
    pub data: *mut u8,
    pub len: usize,
    pub vertex_count: u32,
    pub triangle_count: u32,
    pub is_watertight: u32,
}

#[no_mangle]
pub unsafe extern "C" fn qmorph_default_config(out_config: *mut QmorphConfigC) {
    if out_config.is_null() {
        return;
    }
    let def = EngineConfig::default();
    *out_config = QmorphConfigC {
        seed: def.seed,
        grid_nx: def.grid_nx as u32,
        grid_ny: def.grid_ny as u32,
        grid_nz: def.grid_nz as u32,
        initial_population: def.initial_population as u32,
        max_population: def.max_population as u32,
        num_qubits: def.num_qubits as u32,
        num_threads: def.num_threads as u32,
        operator_interval: def.operator_interval,
        memory_budget_bytes: def.memory_budget_bytes as u64,
        dt: def.dt,
        base_mutation_rate: def.base_mutation_rate as f32,
        needle_lib_path: std::ptr::null(),
        needle_cact_path: std::ptr::null(),
    };
}

#[no_mangle]
pub unsafe extern "C" fn qmorph_init(
    config: *const QmorphConfigC,
    out_handle: *mut *mut QmorphHandle,
) -> i32 {
    if out_handle.is_null() {
        return QM_ERR_NULL_PTR;
    }
    *out_handle = std::ptr::null_mut();

    let res = catch_unwind(AssertUnwindSafe(|| {
        let cfg = if config.is_null() {
            EngineConfig::default()
        } else {
            let c = &*config;
            let opt_path = |p: *const c_char| -> Option<PathBuf> {
                if p.is_null() {
                    None
                } else {
                    CStr::from_ptr(p).to_str().ok().map(PathBuf::from)
                }
            };
            EngineConfig {
                seed: c.seed,
                grid_nx: c.grid_nx as usize,
                grid_ny: c.grid_ny as usize,
                grid_nz: c.grid_nz as usize,
                initial_population: c.initial_population as usize,
                max_population: c.max_population as usize,
                num_qubits: c.num_qubits as usize,
                num_threads: c.num_threads as usize,
                operator_interval: c.operator_interval,
                memory_budget_bytes: c.memory_budget_bytes as usize,
                dt: c.dt,
                base_mutation_rate: c.base_mutation_rate as f64,
                goal: "MAX_ADHESION".to_string(),
                needle_lib_path: opt_path(c.needle_lib_path),
                needle_cact_path: opt_path(c.needle_cact_path),
            }
        };

        match QmorphEngine::new(cfg) {
            Ok(inner) => {
                let boxed = Box::new(QmorphHandle { inner });
                *out_handle = Box::into_raw(boxed);
                QM_OK
            }
            Err(e) => e.code(),
        }
    }));

    res.unwrap_or(QM_ERR_INTERNAL_PANIC)
}

#[no_mangle]
pub unsafe extern "C" fn qmorph_destroy(handle: *mut QmorphHandle) {
    if !handle.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(Box::from_raw(handle));
        }));
    }
}

#[no_mangle]
pub unsafe extern "C" fn qmorph_step(handle: *mut QmorphHandle, ticks: u32) -> i32 {
    if handle.is_null() {
        return QM_ERR_NULL_PTR;
    }
    if ticks > 1_000_000 {
        return crate::error::QM_ERR_INVALID_ARG;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let h = &mut *handle;
        match h.inner.step(ticks) {
            Ok(_) => QM_OK,
            Err(e) => e.code(),
        }
    }))
    .unwrap_or(QM_ERR_INTERNAL_PANIC)
}

#[no_mangle]
pub unsafe extern "C" fn qmorph_reset(handle: *mut QmorphHandle, new_seed: u64) -> i32 {
    if handle.is_null() {
        return QM_ERR_NULL_PTR;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let h = &mut *handle;
        match h.inner.reset(new_seed) {
            Ok(()) => QM_OK,
            Err(e) => e.code(),
        }
    }))
    .unwrap_or(QM_ERR_INTERNAL_PANIC)
}

#[no_mangle]
pub unsafe extern "C" fn qmorph_set_field(
    handle: *mut QmorphHandle,
    field_id: u32,
    nx: f32,
    ny: f32,
    nz: f32,
    value: f32,
) -> i32 {
    if handle.is_null() {
        return QM_ERR_NULL_PTR;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let h = &mut *handle;
        match h.inner.set_field(field_id, nx, ny, nz, value) {
            Ok(()) => QM_OK,
            Err(e) => e.code(),
        }
    }))
    .unwrap_or(QM_ERR_INTERNAL_PANIC)
}

#[no_mangle]
pub unsafe extern "C" fn qmorph_get_telemetry(
    handle: *const QmorphHandle,
    out_telemetry: *mut QmorphTelemetryC,
) -> i32 {
    if handle.is_null() || out_telemetry.is_null() {
        return QM_ERR_NULL_PTR;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let h = &*handle;
        *out_telemetry = QmorphTelemetryC::from(h.inner.telemetry);
        QM_OK
    }))
    .unwrap_or(QM_ERR_INTERNAL_PANIC)
}

#[no_mangle]
pub unsafe extern "C" fn qmorph_patch_dna(
    handle: *mut QmorphHandle,
    patch: *const QmorphDnaPatchC,
) -> i32 {
    if handle.is_null() || patch.is_null() {
        return QM_ERR_NULL_PTR;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let h = &mut *handle;
        let p = &*patch;
        match h
            .inner
            .patch_dna(p.target_group, p.gene_index as usize, p.delta)
        {
            Ok(_) => QM_OK,
            Err(e) => e.code(),
        }
    }))
    .unwrap_or(QM_ERR_INTERNAL_PANIC)
}

#[no_mangle]
pub unsafe extern "C" fn qmorph_export_mesh(
    handle: *mut QmorphHandle,
    resolution: u32,
    format: u32,
    out_mesh: *mut QmorphMeshBufferC,
) -> i32 {
    if handle.is_null() || out_mesh.is_null() {
        return QM_ERR_NULL_PTR;
    }
    *out_mesh = QmorphMeshBufferC {
        data: std::ptr::null_mut(),
        len: 0,
        vertex_count: 0,
        triangle_count: 0,
        is_watertight: 0,
    };

    catch_unwind(AssertUnwindSafe(|| {
        let h = &*handle;
        match h.inner.export_mesh_bytes(resolution as usize, format) {
            Ok((bytes, report)) => {
                let mut boxed = bytes.into_boxed_slice();
                let ptr = boxed.as_mut_ptr();
                let len = boxed.len();
                std::mem::forget(boxed);
                *out_mesh = QmorphMeshBufferC {
                    data: ptr,
                    len,
                    vertex_count: report.vertex_count as u32,
                    triangle_count: report.triangle_count as u32,
                    is_watertight: if report.is_watertight { 1 } else { 0 },
                };
                QM_OK
            }
            Err(e) => e.code(),
        }
    }))
    .unwrap_or(QM_ERR_INTERNAL_PANIC)
}

#[no_mangle]
pub unsafe extern "C" fn qmorph_free_mesh(mesh: *mut QmorphMeshBufferC) {
    if mesh.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let m = &mut *mesh;
        if !m.data.is_null() && m.len > 0 {
            let slice_ptr = std::ptr::slice_from_raw_parts_mut(m.data, m.len);
            drop(Box::from_raw(slice_ptr));
        }
        m.data = std::ptr::null_mut();
        m.len = 0;
    }));
}

#[no_mangle]
pub extern "C" fn qmorph_get_version() -> *const c_char {
    VERSION_CSTR.as_ptr() as *const c_char
}

#[no_mangle]
pub unsafe extern "C" fn qmorph_get_capabilities(out_caps: *mut QmorphCapabilitiesC) -> i32 {
    if out_caps.is_null() {
        return QM_ERR_NULL_PTR;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let caps = HardwareCapabilities::detect();
        *out_caps = QmorphCapabilitiesC {
            simd_backend: caps.simd_backend as u32,
            logical_cores: caps.logical_cores as u32,
            cache_line_bytes: caps.cache_line_bytes as u32,
            reserved: 0,
            feature_flags: caps.feature_bitmask(),
        };
        QM_OK
    }))
    .unwrap_or(QM_ERR_INTERNAL_PANIC)
}
