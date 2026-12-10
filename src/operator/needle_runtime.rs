//! Native C-API integration for Cactus Compute's Needle 3 (`cactus.h` v4.1.x ABI).
//!
//! Dynamically loads the Cactus shared library (`cactus.dll` / `libcactus.so` / `libcactus.dylib`),
//! maps `.cact` model weights once, initializes grammar-constrained tool schemas once, and reuses
//! pre-allocated input/output buffers with zero hot-loop heap allocations.
//!
//! Cactus C API Error Convention:
//! Return values >= 0 indicate success (e.g., cached prefix tokens or generated tokens);
//! strictly negative values indicate failure.

use crate::error::{QResult, QmorphError};
use std::ffi::{c_char, c_float, c_int, c_uchar, c_ulonglong, c_void, CStr, CString};
use std::fmt::Write as FmtWrite;
use std::path::Path;
use std::time::Instant;

pub const DEFAULT_TOOLS_SCHEMA_JSON: &str = include_str!("../../tools/tools_schema.json");
const OUTPUT_BUFFER_CAPACITY: usize = 65536;

type FnCactusLoad = unsafe extern "C" fn(*const c_uchar, c_ulonglong) -> c_int;
type FnCactusModels = unsafe extern "C" fn() -> c_int;
type FnCactusLastError = unsafe extern "C" fn() -> *const c_char;
type FnCactusInit = unsafe extern "C" fn(*const c_char, *const c_char, *const c_char) -> c_int;
type FnCactusComplete =
    unsafe extern "C" fn(*const c_char, *const c_float, c_int, c_int, *mut c_char, c_int) -> c_int;
type FnCactusSetThreads = unsafe extern "C" fn(c_int);
type FnCactusReset = unsafe extern "C" fn();

struct CactusApi {
    _lib_handle: *mut c_void,
    cactus_load: FnCactusLoad,
    cactus_models: FnCactusModels,
    cactus_last_error: FnCactusLastError,
    cactus_init: FnCactusInit,
    cactus_complete: FnCactusComplete,
    cactus_set_threads: FnCactusSetThreads,
    cactus_reset: FnCactusReset,
}

unsafe impl Send for CactusApi {}

impl Drop for CactusApi {
    fn drop(&mut self) {
        if !self._lib_handle.is_null() {
            unload_dynamic_lib(self._lib_handle);
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct InferenceMetrics {
    pub total_inferences: u64,
    pub total_latency_us: u64,
    pub last_latency_us: u64,
    pub model_bytes_loaded: usize,
}

pub struct NeedleRuntime {
    api: Option<CactusApi>,
    weights_owned: Vec<u8>,
    prompt_buf: String,
    out_buf: Vec<u8>,
    pub metrics: InferenceMetrics,
    pub max_new_tokens: i32,
}

impl NeedleRuntime {
    /// Construct an unloaded runtime (engine will use deterministic fallback until loaded).
    pub fn unloaded() -> Self {
        Self {
            api: None,
            weights_owned: Vec::new(),
            prompt_buf: String::with_capacity(512),
            out_buf: vec![0u8; OUTPUT_BUFFER_CAPACITY],
            metrics: InferenceMetrics::default(),
            max_new_tokens: 64,
        }
    }

    /// Load the Cactus native library and a `.cact` Needle 3 weights archive once.
    pub fn load(
        lib_path: &Path,
        cact_path: &Path,
        tools_json: Option<&str>,
        num_threads: i32,
    ) -> QResult<Self> {
        let weights_owned = std::fs::read(cact_path).map_err(|e| {
            QmorphError::Io(format!("failed reading .cact weights '{}': {}", cact_path.display(), e))
        })?;
        if weights_owned.len() < 64 {
            return Err(QmorphError::InvalidArgument(
                "needle3 .cact file too small or corrupt".into(),
            ));
        }

        let api = load_cactus_api(lib_path)?;
        unsafe {
            // Default to <= 4 physical-core threads when unspecified to avoid SMT GEMV contention
            let effective_threads = if num_threads > 0 {
                num_threads
            } else {
                let logical = std::thread::available_parallelism()
                    .map(|n| n.get() as i32)
                    .unwrap_or(4);
                (logical / 2).clamp(1, 4)
            };
            (api.cactus_set_threads)(effective_threads);
            let rc = (api.cactus_load)(weights_owned.as_ptr(), weights_owned.len() as c_ulonglong);
            if rc < 0 {
                let err = read_last_error(api.cactus_last_error);
                return Err(QmorphError::NotAvailable(format!(
                    "cactus_load failed (rc={}): {}",
                    rc, err
                )));
            }
            let _models = (api.cactus_models)();
            let sys_c = CString::new("")
                .map_err(|e| QmorphError::InvalidArgument(e.to_string()))?;
            let tools_c = CString::new(tools_json.unwrap_or(DEFAULT_TOOLS_SCHEMA_JSON))
                .map_err(|e| QmorphError::InvalidArgument(e.to_string()))?;
            let init_rc = (api.cactus_init)(sys_c.as_ptr(), tools_c.as_ptr(), std::ptr::null());
            if init_rc < 0 {
                let err = read_last_error(api.cactus_last_error);
                return Err(QmorphError::NotAvailable(format!(
                    "cactus_init failed (rc={}): {}",
                    init_rc, err
                )));
            }
        }

        let model_bytes_loaded = weights_owned.len();
        Ok(Self {
            api: Some(api),
            weights_owned,
            prompt_buf: String::with_capacity(512),
            out_buf: vec![0u8; OUTPUT_BUFFER_CAPACITY],
            metrics: InferenceMetrics {
                model_bytes_loaded,
                ..Default::default()
            },
            max_new_tokens: 64,
        })
    }

    /// Format a compact self-correction prompt appending validation/execution error feedback.
    pub fn format_correction_prompt(&mut self, base_prompt: &str, error_feedback: &str, attempt: u32) -> &str {
        self.prompt_buf.clear();
        let _ = write!(
            &mut self.prompt_buf,
            "{}\nRETRY:{}\nERR:{}\nFIX:Return valid schema-compliant tool call or [] to abstain.",
            base_prompt, attempt, error_feedback
        );
        &self.prompt_buf
    }

    #[inline]
    pub fn is_loaded(&self) -> bool {
        self.api.is_some()
    }

    #[inline]
    pub fn weights_len(&self) -> usize {
        self.weights_owned.len()
    }

    /// Format compact machine telemetry into the pre-allocated prompt buffer without heap allocation.
    #[allow(clippy::too_many_arguments)]
    pub fn format_telemetry_prompt(
        &mut self,
        tick: u64,
        mean_atp: f32,
        mean_shear: f32,
        population: u32,
        cfl: f32,
        mean_adhesion: f32,
        goal: &str,
    ) -> &str {
        self.prompt_buf.clear();
        let atp_b = if !mean_atp.is_finite() || mean_atp < 0.0 { "BAD" } else if mean_atp < 0.25 { "LO" } else if mean_atp >= 1.20 { "HI" } else { "OK" };
        let shr_b = if !mean_shear.is_finite() || mean_shear < 0.0 { "BAD" } else if mean_shear > 0.75 { "HI" } else { "OK" };
        let pop_b = if population == 0 { "ZERO" } else if population <= 15 { "LOW" } else { "OK" };
        let cfl_b = if !cfl.is_finite() || cfl < 0.0 { "BAD" } else if cfl >= 1.30 { "CRIT" } else if cfl > 0.85 { "HI" } else { "OK" };
        let adh_b = if !mean_adhesion.is_finite() || mean_adhesion < 0.0 { "BAD" } else if mean_adhesion < 0.45 { "LO" } else { "OK" };
        let _ = write!(
            &mut self.prompt_buf,
            "MODE:BIN_OP\nT:{}\nATP:{:.3}\nSHR:{:.3}\nPOP:{}\nCFL:{:.3}\nADH:{:.3}\nBAND:ATP={} SHR={} POP={} CFL={} ADH={}\nGOAL:{}",
            tick, mean_atp, mean_shear, population, cfl, mean_adhesion, atp_b, shr_b, pop_b, cfl_b, adh_b, goal
        );
        &self.prompt_buf
    }

    /// Execute one grammar-constrained Needle 3 inference pass reusing pre-allocated buffers.
    pub fn infer_raw(&mut self, prompt: &str) -> QResult<String> {
        let Some(ref api) = self.api else {
            return Err(QmorphError::NotAvailable(
                "Needle 3 native runtime not loaded".into(),
            ));
        };
        let prompt_c = CString::new(prompt)
            .map_err(|_| QmorphError::InvalidArgument("prompt contains interior NUL byte".into()))?;
        self.out_buf[0] = 0;

        let t0 = Instant::now();
        let rc = unsafe {
            (api.cactus_reset)();
            (api.cactus_complete)(
                prompt_c.as_ptr(),
                std::ptr::null(),
                0,
                self.max_new_tokens,
                self.out_buf.as_mut_ptr() as *mut c_char,
                self.out_buf.len() as c_int,
            )
        };
        let elapsed_us = t0.elapsed().as_micros() as u64;
        self.metrics.total_inferences += 1;
        self.metrics.last_latency_us = elapsed_us;
        self.metrics.total_latency_us += elapsed_us;

        if rc < 0 {
            let err = unsafe { read_last_error(api.cactus_last_error) };
            return Err(QmorphError::OperatorRejected(format!(
                "cactus_complete failed (rc={}): {}",
                rc, err
            )));
        }

        let nul_pos = self
            .out_buf
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.out_buf.len());
        let text = std::str::from_utf8(&self.out_buf[..nul_pos])
            .map_err(|_| QmorphError::OperatorRejected("non-UTF8 Needle 3 output".into()))?;
        Ok(text.to_string())
    }
}

unsafe fn read_last_error(f: FnCactusLastError) -> String {
    let ptr = f();
    if ptr.is_null() {
        "unknown cactus error".to_string()
    } else {
        CStr::from_ptr(ptr).to_string_lossy().into_owned()
    }
}

#[cfg(target_os = "windows")]
fn load_cactus_api(lib_path: &Path) -> QResult<CactusApi> {
    extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const c_char) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
        fn FreeLibrary(h_module: *mut c_void) -> i32;
    }
    let path_str = lib_path.to_str().ok_or_else(|| {
        QmorphError::InvalidArgument("non-UTF8 library path".into())
    })?;
    let cpath = CString::new(path_str)
        .map_err(|e| QmorphError::InvalidArgument(e.to_string()))?;

    unsafe {
        let handle = LoadLibraryA(cpath.as_ptr());
        if handle.is_null() {
            return Err(QmorphError::NotAvailable(format!(
                "LoadLibraryA failed for '{}'",
                path_str
            )));
        }

        macro_rules! load_sym {
            ($name:literal, $ty:ty) => {{
                let cname = CString::new($name).unwrap();
                let ptr = GetProcAddress(handle, cname.as_ptr());
                if ptr.is_null() {
                    FreeLibrary(handle);
                    return Err(QmorphError::NotAvailable(format!(
                        "missing symbol '{}' in '{}'",
                        $name, path_str
                    )));
                }
                std::mem::transmute::<*mut c_void, $ty>(ptr)
            }};
        }

        Ok(CactusApi {
            _lib_handle: handle,
            cactus_load: load_sym!("cactus_load", FnCactusLoad),
            cactus_models: load_sym!("cactus_models", FnCactusModels),
            cactus_last_error: load_sym!("cactus_last_error", FnCactusLastError),
            cactus_init: load_sym!("cactus_init", FnCactusInit),
            cactus_complete: load_sym!("cactus_complete", FnCactusComplete),
            cactus_set_threads: load_sym!("cactus_set_threads", FnCactusSetThreads),
            cactus_reset: load_sym!("cactus_reset", FnCactusReset),
        })
    }
}

#[cfg(unix)]
fn load_cactus_api(lib_path: &Path) -> QResult<CactusApi> {
    const RTLD_NOW: i32 = 2;
    extern "C" {
        fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> i32;
    }
    let path_str = lib_path.to_str().ok_or_else(|| {
        QmorphError::InvalidArgument("non-UTF8 library path".into())
    })?;
    let cpath = CString::new(path_str)
        .map_err(|e| QmorphError::InvalidArgument(e.to_string()))?;
    unsafe {
        let handle = dlopen(cpath.as_ptr(), RTLD_NOW);
        if handle.is_null() {
            return Err(QmorphError::NotAvailable(format!(
                "dlopen failed for '{}'",
                path_str
            )));
        }
        macro_rules! load_sym {
            ($name:literal, $ty:ty) => {{
                let cname = CString::new($name).unwrap();
                let ptr = dlsym(handle, cname.as_ptr());
                if ptr.is_null() {
                    dlclose(handle);
                    return Err(QmorphError::NotAvailable(format!(
                        "missing symbol '{}' in '{}'",
                        $name, path_str
                    )));
                }
                std::mem::transmute::<*mut c_void, $ty>(ptr)
            }};
        }
        Ok(CactusApi {
            _lib_handle: handle,
            cactus_load: load_sym!("cactus_load", FnCactusLoad),
            cactus_models: load_sym!("cactus_models", FnCactusModels),
            cactus_last_error: load_sym!("cactus_last_error", FnCactusLastError),
            cactus_init: load_sym!("cactus_init", FnCactusInit),
            cactus_complete: load_sym!("cactus_complete", FnCactusComplete),
            cactus_set_threads: load_sym!("cactus_set_threads", FnCactusSetThreads),
            cactus_reset: load_sym!("cactus_reset", FnCactusReset),
        })
    }
}

#[cfg(not(any(target_os = "windows", unix)))]
fn load_cactus_api(_lib_path: &Path) -> QResult<CactusApi> {
    Err(QmorphError::NotAvailable("dynamic library loading unsupported on this target".into()))
}

#[cfg(target_os = "windows")]
fn unload_dynamic_lib(handle: *mut c_void) {
    extern "system" {
        fn FreeLibrary(h_module: *mut c_void) -> i32;
    }
    unsafe {
        FreeLibrary(handle);
    }
}

#[cfg(unix)]
fn unload_dynamic_lib(handle: *mut c_void) {
    extern "C" {
        fn dlclose(handle: *mut c_void) -> i32;
    }
    unsafe {
        dlclose(handle);
    }
}

#[cfg(not(any(target_os = "windows", unix)))]
fn unload_dynamic_lib(_handle: *mut c_void) {}
