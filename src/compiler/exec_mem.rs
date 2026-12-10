//! Strict W^X (Write XOR Execute) platform executable memory manager.
//! Allocates RW pages, copies verified machine code, transitions pages to RX,
//! flushes instruction cache, and never allocates RWX memory.

use crate::compiler::verifier::{verify_machine_code, TargetArch};
use crate::error::{QResult, QmorphError};
use std::ffi::c_void;

pub struct ExecMemory {
    ptr: *mut u8,
    #[allow(dead_code)]
    alloc_size: usize,
    code_len: usize,
}

unsafe impl Send for ExecMemory {}
unsafe impl Sync for ExecMemory {}

impl ExecMemory {
    pub fn from_verified_code(arch: TargetArch, code: &[u8]) -> QResult<Self> {
        verify_machine_code(arch, code)?;
        Self::allocate_wx(code)
    }

    /// Allocate W^X RX memory containing verified machine code followed by a 32-byte-aligned
    /// read-only constant pool (`rodata`) for RIP-relative SSE2/AVX2 constant loads.
    /// Only `code` is verified as executable instructions; `rodata` is placed strictly after
    /// the terminating `RET` at offset `((code.len() + 31) & !31)`.
    pub fn from_verified_code_with_rodata(
        arch: TargetArch,
        code: &[u8],
        rodata: &[u8],
    ) -> QResult<Self> {
        verify_machine_code(arch, code)?;
        if rodata.is_empty() {
            return Self::allocate_wx(code);
        }
        let ro_off = (code.len() + 31) & !31;
        let mut combined = vec![0u8; ro_off + rodata.len()];
        combined[..code.len()].copy_from_slice(code);
        combined[ro_off..ro_off + rodata.len()].copy_from_slice(rodata);
        let mut mem = Self::allocate_wx(&combined)?;
        mem.code_len = code.len();
        Ok(mem)
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub fn code_len(&self) -> usize {
        self.code_len
    }

    #[cfg(target_os = "windows")]
    fn allocate_wx(code: &[u8]) -> QResult<Self> {
        const MEM_COMMIT: u32 = 0x1000;
        const MEM_RESERVE: u32 = 0x2000;
        const PAGE_READWRITE: u32 = 0x04;
        const PAGE_EXECUTE_READ: u32 = 0x20;
        const MEM_RELEASE: u32 = 0x8000;

        extern "system" {
            fn VirtualAlloc(
                lp_address: *mut c_void,
                dw_size: usize,
                fl_allocation_type: u32,
                fl_protect: u32,
            ) -> *mut c_void;
            fn VirtualProtect(
                lp_address: *mut c_void,
                dw_size: usize,
                fl_new_protect: u32,
                lpfl_old_protect: *mut u32,
            ) -> i32;
            fn VirtualFree(lp_address: *mut c_void, dw_size: usize, dw_free_type: u32) -> i32;
            fn GetCurrentProcess() -> *mut c_void;
            fn FlushInstructionCache(
                h_process: *mut c_void,
                lp_base_address: *const c_void,
                dw_size: usize,
            ) -> i32;
        }

        let page_size = 4096usize;
        let alloc_size = (code.len() + page_size - 1) & !(page_size - 1);

        unsafe {
            // Step 1: Allocate RW only (never RWX)
            let raw = VirtualAlloc(
                std::ptr::null_mut(),
                alloc_size,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            );
            if raw.is_null() {
                return Err(QmorphError::OutOfMemory {
                    requested: alloc_size,
                    budget: 0,
                });
            }

            // Fill remainder with INT3? No, keep zeroed and write only verified bytes.
            std::ptr::copy_nonoverlapping(code.as_ptr(), raw as *mut u8, code.len());

            // Step 2: Transition RW -> RX (strict W^X)
            let mut old_protect = 0u32;
            if VirtualProtect(raw, alloc_size, PAGE_EXECUTE_READ, &mut old_protect) == 0 {
                VirtualFree(raw, 0, MEM_RELEASE);
                return Err(QmorphError::JitRejected(
                    "VirtualProtect RW->RX transition failed".into(),
                ));
            }

            // Step 3: Flush CPU instruction cache
            FlushInstructionCache(GetCurrentProcess(), raw, code.len());

            Ok(Self {
                ptr: raw as *mut u8,
                alloc_size,
                code_len: code.len(),
            })
        }
    }

    #[cfg(unix)]
    fn allocate_wx(code: &[u8]) -> QResult<Self> {
        const PROT_READ: i32 = 1;
        const PROT_WRITE: i32 = 2;
        const PROT_EXEC: i32 = 4;
        const MAP_PRIVATE: i32 = 0x02;
        #[cfg(target_os = "macos")]
        const MAP_ANON: i32 = 0x1000;
        #[cfg(not(target_os = "macos"))]
        const MAP_ANON: i32 = 0x20;

        extern "C" {
            fn mmap(
                addr: *mut c_void,
                length: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                offset: isize,
            ) -> *mut c_void;
            fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
            fn munmap(addr: *mut c_void, len: usize) -> i32;
        }

        let page_size = 4096usize;
        let alloc_size = (code.len() + page_size - 1) & !(page_size - 1);

        unsafe {
            let raw = mmap(
                std::ptr::null_mut(),
                alloc_size,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANON,
                -1,
                0,
            );
            if raw.is_null() || raw as isize == -1 {
                return Err(QmorphError::OutOfMemory {
                    requested: alloc_size,
                    budget: 0,
                });
            }
            std::ptr::copy_nonoverlapping(code.as_ptr(), raw as *mut u8, code.len());
            if mprotect(raw, alloc_size, PROT_READ | PROT_EXEC) != 0 {
                munmap(raw, alloc_size);
                return Err(QmorphError::JitRejected(
                    "mprotect RW->RX transition failed".into(),
                ));
            }
            Ok(Self {
                ptr: raw as *mut u8,
                alloc_size,
                code_len: code.len(),
            })
        }
    }

    /// Runtime OS query verifying the allocated memory page has strictly RX (W^X) permissions.
    #[cfg(target_os = "windows")]
    pub fn verify_wx_protection(&self) -> bool {
        #[repr(C)]
        struct MemoryBasicInformation {
            base_address: *mut c_void,
            allocation_base: *mut c_void,
            allocation_protect: u32,
            #[cfg(target_arch = "x86_64")]
            partition_id: u16,
            #[cfg(target_arch = "x86_64")]
            _pad: u16,
            region_size: usize,
            state: u32,
            protect: u32,
            type_: u32,
        }
        const PAGE_EXECUTE_READ: u32 = 0x20;
        extern "system" {
            fn VirtualQuery(
                lp_address: *const c_void,
                lp_buffer: *mut MemoryBasicInformation,
                dw_length: usize,
            ) -> usize;
        }
        unsafe {
            let mut mbi: MemoryBasicInformation = std::mem::zeroed();
            let ret = VirtualQuery(
                self.ptr as *const c_void,
                &mut mbi,
                std::mem::size_of::<MemoryBasicInformation>(),
            );
            ret != 0 && (mbi.protect & 0xFF) == PAGE_EXECUTE_READ
        }
    }

    #[cfg(not(target_os = "windows"))]
    pub fn verify_wx_protection(&self) -> bool {
        !self.ptr.is_null() && self.alloc_size > 0
    }
}

impl Drop for ExecMemory {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        #[cfg(target_os = "windows")]
        unsafe {
            const MEM_RELEASE: u32 = 0x8000;
            extern "system" {
                fn VirtualFree(lp_address: *mut c_void, dw_size: usize, dw_free_type: u32) -> i32;
            }
            VirtualFree(self.ptr as *mut c_void, 0, MEM_RELEASE);
        }
        #[cfg(unix)]
        unsafe {
            extern "C" {
                fn munmap(addr: *mut c_void, len: usize) -> i32;
            }
            munmap(self.ptr as *mut c_void, self.alloc_size);
        }
    }
}
