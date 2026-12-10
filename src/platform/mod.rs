//! Runtime hardware capability detection and backend selection.
//! Probes actual CPU instruction sets and GPU compute runtime libraries at runtime
//! without assuming AVX-512, CUDA, Vulkan, or NEON availability.

use serde::{Deserialize, Serialize};
use std::ffi::CString;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SimdBackend {
    Scalar = 0,
    Avx2Fma = 1,
    Avx512 = 2,
    Neon = 3,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareCapabilities {
    pub arch: &'static str,
    pub os: &'static str,
    pub simd_backend: SimdBackend,
    pub has_sse42: bool,
    pub has_avx: bool,
    pub has_avx2: bool,
    pub has_fma: bool,
    pub has_avx512f: bool,
    pub has_neon: bool,
    pub has_vulkan_runtime: bool,
    pub has_cuda_driver: bool,
    /// Only true if an actual GPU compute execution backend is active and verified.
    pub gpu_compute_enabled: bool,
    pub logical_cores: usize,
    pub cache_line_bytes: usize,
}

impl HardwareCapabilities {
    pub fn detect() -> Self {
        let logical_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let (has_sse42, has_avx, has_avx2, has_fma, has_avx512f, has_neon) = (
            std::is_x86_feature_detected!("sse4.2"),
            std::is_x86_feature_detected!("avx"),
            std::is_x86_feature_detected!("avx2"),
            std::is_x86_feature_detected!("fma"),
            std::is_x86_feature_detected!("avx512f"),
            false,
        );

        #[cfg(target_arch = "aarch64")]
        let (has_sse42, has_avx, has_avx2, has_fma, has_avx512f, has_neon) = (
            false,
            false,
            false,
            false,
            false,
            std::arch::is_aarch64_feature_detected!("neon"),
        );

        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
        let (has_sse42, has_avx, has_avx2, has_fma, has_avx512f, has_neon) =
            (false, false, false, false, false, false);

        // Select the best verified SIMD kernel backend implemented for this host.
        let simd_backend = if has_avx2 && has_fma {
            SimdBackend::Avx2Fma
        } else if has_neon {
            SimdBackend::Neon
        } else {
            SimdBackend::Scalar
        };

        let has_vulkan_runtime = probe_shared_library(vulkan_lib_name());
        let has_cuda_driver = probe_shared_library(cuda_lib_name());
        let gpu_compute_enabled = has_vulkan_runtime && crate::gpu::GpuContext::global().is_some();

        Self {
            arch: std::env::consts::ARCH,
            os: std::env::consts::OS,
            simd_backend,
            has_sse42,
            has_avx,
            has_avx2,
            has_fma,
            has_avx512f,
            has_neon,
            has_vulkan_runtime,
            has_cuda_driver,
            gpu_compute_enabled,
            logical_cores,
            cache_line_bytes: 64,
        }
    }

    /// Pack capability flags into a stable 64-bit bitmask for the C-ABI.
    pub fn feature_bitmask(&self) -> u64 {
        let mut bits = 0u64;
        if self.has_sse42 { bits |= 1 << 0; }
        if self.has_avx { bits |= 1 << 1; }
        if self.has_avx2 { bits |= 1 << 2; }
        if self.has_fma { bits |= 1 << 3; }
        if self.has_avx512f { bits |= 1 << 4; }
        if self.has_neon { bits |= 1 << 5; }
        if self.has_vulkan_runtime { bits |= 1 << 6; }
        if self.has_cuda_driver { bits |= 1 << 7; }
        if self.gpu_compute_enabled { bits |= 1 << 8; }
        bits
    }
}

#[cfg(target_os = "windows")]
fn vulkan_lib_name() -> &'static str { "vulkan-1.dll" }
#[cfg(target_os = "linux")]
fn vulkan_lib_name() -> &'static str { "libvulkan.so.1" }
#[cfg(target_os = "macos")]
fn vulkan_lib_name() -> &'static str { "libvulkan.1.dylib" }
#[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
fn vulkan_lib_name() -> &'static str { "libvulkan.so" }

#[cfg(target_os = "windows")]
fn cuda_lib_name() -> &'static str { "nvcuda.dll" }
#[cfg(target_os = "linux")]
fn cuda_lib_name() -> &'static str { "libcuda.so.1" }
#[cfg(not(any(target_os = "windows", target_os = "linux")))]
fn cuda_lib_name() -> &'static str { "libcuda.so" }

#[cfg(target_os = "windows")]
fn probe_shared_library(name: &str) -> bool {
    extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const i8) -> *mut std::ffi::c_void;
        fn FreeLibrary(h_lib_module: *mut std::ffi::c_void) -> i32;
    }
    let Ok(cstr) = CString::new(name) else {
        return false;
    };
    unsafe {
        let handle = LoadLibraryA(cstr.as_ptr());
        if !handle.is_null() {
            FreeLibrary(handle);
            true
        } else {
            false
        }
    }
}

#[cfg(unix)]
fn probe_shared_library(name: &str) -> bool {
    extern "C" {
        fn dlopen(filename: *const i8, flag: i32) -> *mut std::ffi::c_void;
        fn dlclose(handle: *mut std::ffi::c_void) -> i32;
    }
    const RTLD_LAZY: i32 = 1;
    let Ok(cstr) = CString::new(name) else {
        return false;
    };
    unsafe {
        let handle = dlopen(cstr.as_ptr(), RTLD_LAZY);
        if !handle.is_null() {
            dlclose(handle);
            true
        } else {
            false
        }
    }
}

#[cfg(not(any(target_os = "windows", unix)))]
fn probe_shared_library(_name: &str) -> bool {
    false
}
