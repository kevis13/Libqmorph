//! JIT Compilation Pipeline, Content-Addressed Caching, and Safe Atomic Invalidation.

use crate::compiler::codegen_arm64::emit_arm64;
use crate::compiler::codegen_x86_64::{
    emit_x86_64, emit_x86_64_avx2_batch, emit_x86_64_with_rodata,
};
use crate::compiler::dsl::{parse_dsl, ProgramAst};
use crate::compiler::exec_mem::ExecMemory;
use crate::compiler::interpreter::Interpreter;
use crate::compiler::ir::SsaFunction;
use crate::compiler::opt::{optimize_quantum_circuit, optimize_ssa, OptStats};
use crate::compiler::verifier::{verify_ssa, TargetArch};
use crate::error::{QResult, QmorphError};
use crate::quantum::QuantumGate;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

pub type JitKernelFn = unsafe extern "C" fn(f64, f64, f64, f64) -> f64;
pub type JitBatchFn = unsafe extern "C" fn(*const f64, *mut f64, usize, *const f64);

pub struct CompiledKernel {
    pub name: String,
    pub ir_hash: u64,
    pub opt_stats: OptStats,
    pub ssa: SsaFunction,
    exec_mem: Option<ExecMemory>,
    /// Lazily compiled 4-wide AVX2+FMA batch kernel (zero overhead for scalar-only callers).
    batch_exec_mem: OnceLock<Option<ExecMemory>>,
    pub arch: TargetArch,
}

impl CompiledKernel {
    #[inline]
    pub fn is_native_executable(&self) -> bool {
        self.exec_mem.is_some()
    }

    #[inline]
    pub fn has_simd_batch(&self) -> bool {
        self.get_or_compile_batch().is_some()
    }

    fn get_or_compile_batch(&self) -> Option<&ExecMemory> {
        self.batch_exec_mem
            .get_or_init(|| {
                #[cfg(target_arch = "x86_64")]
                if crate::science::simd::host_has_avx2_fma() {
                    if let Ok((bcode, bro)) = emit_x86_64_avx2_batch(&self.ssa) {
                        return ExecMemory::from_verified_code_with_rodata(
                            TargetArch::X86_64,
                            &bcode,
                            &bro,
                        )
                        .ok();
                    }
                }
                None
            })
            .as_ref()
    }

    #[inline]
    pub fn verify_wx_protection(&self) -> bool {
        let scalar_ok = self
            .exec_mem
            .as_ref()
            .map(|m| m.verify_wx_protection())
            .unwrap_or(false);
        let batch_ok = self
            .batch_exec_mem
            .get()
            .and_then(|o| o.as_ref())
            .map(|m| m.verify_wx_protection())
            .unwrap_or(true);
        scalar_ok && batch_ok
    }

    #[inline]
    pub fn code_len(&self) -> usize {
        self.exec_mem.as_ref().map(|m| m.code_len()).unwrap_or(0)
    }

    /// Execute the compiled kernel natively if host architecture matches, or fall back to SSA interpreter.
    #[inline]
    pub fn call(&self, a: f64, b: f64, c: f64, d: f64) -> f64 {
        if let Some(ref mem) = self.exec_mem {
            unsafe {
                let f: JitKernelFn = std::mem::transmute(mem.as_ptr());
                f(a, b, c, d)
            }
        } else {
            Interpreter::eval(&self.ssa, [a, b, c, d])
        }
    }

    /// Execute across a contiguous slice using 4-wide AVX2+FMA batch JIT when available,
    /// scalar JIT for remainder elements, or SSA interpreter fallback on unsupported hosts.
    pub fn call_batch(&self, input: &[f64], output: &mut [f64], extra: [f64; 3]) {
        let n = input.len().min(output.len());
        let mut start = 0usize;
        if n >= 4 {
            if let Some(bmem) = self.get_or_compile_batch() {
                let n_vec4 = n / 4;
                unsafe {
                    let bf: JitBatchFn = std::mem::transmute(bmem.as_ptr());
                    bf(input.as_ptr(), output.as_mut_ptr(), n_vec4, extra.as_ptr());
                }
                start = n_vec4 * 4;
            }
        }
        if start < n {
            if let Some(ref mem) = self.exec_mem {
                unsafe {
                    let f: JitKernelFn = std::mem::transmute(mem.as_ptr());
                    for i in start..n {
                        output[i] = f(input[i], extra[0], extra[1], extra[2]);
                    }
                }
            } else {
                Interpreter::eval_batch(&self.ssa, &input[start..n], &mut output[start..n], extra);
            }
        }
    }
}

pub struct JitEngine {
    source_cache: HashMap<u64, Arc<CompiledKernel>>,
    cache: HashMap<u64, Arc<CompiledKernel>>,
    named: HashMap<String, u64>,
    epoch: u64,
    hits: u64,
    misses: u64,
}

impl Default for JitEngine {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn hash_source(src: &str) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in src.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

impl JitEngine {
    pub fn new() -> Self {
        Self {
            source_cache: HashMap::new(),
            cache: HashMap::new(),
            named: HashMap::new(),
            epoch: 0,
            hits: 0,
            misses: 0,
        }
    }

    #[inline]
    pub fn cache_len(&self) -> usize {
        self.cache.len()
    }

    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    #[inline]
    pub fn cache_hits(&self) -> u64 {
        self.hits
    }

    #[inline]
    pub fn cache_misses(&self) -> u64 {
        self.misses
    }

    /// Compile a DSL kernel function (with O(1) fast source-hash cache, IR deduplication,
    /// SSA optimization, verification, and W^X codegen).
    pub fn compile_kernel(&mut self, source: &str) -> QResult<Arc<CompiledKernel>> {
        let src_hash = hash_source(source);
        if let Some(existing) = self.source_cache.get(&src_hash) {
            self.hits += 1;
            return Ok(Arc::clone(existing));
        }

        let ast = parse_dsl(source)?;
        let fn_ast = match ast {
            ProgramAst::Kernel(f) => f,
            ProgramAst::Circuit(_) => {
                return Err(QmorphError::JitRejected(
                    "expected 'fn' kernel, got 'circuit'".into(),
                ))
            }
        };

        let mut ssa = SsaFunction::lower_from_ast(&fn_ast)?;
        verify_ssa(&ssa)?;
        let opt_stats = optimize_ssa(&mut ssa);
        verify_ssa(&ssa)?;

        let ir_hash = ssa.hash_ir();
        if let Some(existing) = self.cache.get(&ir_hash) {
            self.hits += 1;
            self.named.insert(ssa.name.clone(), ir_hash);
            self.source_cache.insert(src_hash, Arc::clone(existing));
            return Ok(Arc::clone(existing));
        }

        self.misses += 1;

        #[cfg(target_arch = "x86_64")]
        let (arch, exec_mem) = {
            let (code, rodata) = emit_x86_64_with_rodata(&ssa)?;
            let mem = ExecMemory::from_verified_code_with_rodata(TargetArch::X86_64, &code, &rodata)?;
            (TargetArch::X86_64, Some(mem))
        };

        #[cfg(target_arch = "aarch64")]
        let (arch, exec_mem) = {
            let code = emit_arm64(&ssa)?;
            let mem = ExecMemory::from_verified_code(TargetArch::AArch64, &code)?;
            (TargetArch::AArch64, Some(mem))
        };

        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let (arch, exec_mem) = (TargetArch::X86_64, None);

        let kernel = Arc::new(CompiledKernel {
            name: ssa.name.clone(),
            ir_hash,
            opt_stats,
            ssa,
            exec_mem,
            batch_exec_mem: OnceLock::new(),
            arch,
        });
        self.named.insert(kernel.name.clone(), ir_hash);
        self.cache.insert(ir_hash, Arc::clone(&kernel));
        self.source_cache.insert(src_hash, Arc::clone(&kernel));
        Ok(kernel)
    }

    /// Compile and optimize a quantum circuit DSL block (applying gate fusion).
    pub fn compile_quantum_circuit(&self, source: &str) -> QResult<(Vec<QuantumGate>, usize)> {
        let ast = parse_dsl(source)?;
        let mut gates = match ast {
            ProgramAst::Circuit(g) => g,
            ProgramAst::Kernel(_) => {
                return Err(QmorphError::JitRejected(
                    "expected 'circuit', got 'fn' kernel".into(),
                ))
            }
        };
        let eliminated = optimize_quantum_circuit(&mut gates);
        Ok((gates, eliminated))
    }

    /// Cross-emit verified machine code for an explicit target architecture (without executing).
    pub fn emit_for_target(&self, source: &str, arch: TargetArch) -> QResult<Vec<u8>> {
        let ast = parse_dsl(source)?;
        let fn_ast = match ast {
            ProgramAst::Kernel(f) => f,
            ProgramAst::Circuit(_) => {
                return Err(QmorphError::JitRejected("expected 'fn' kernel".into()))
            }
        };
        let mut ssa = SsaFunction::lower_from_ast(&fn_ast)?;
        verify_ssa(&ssa)?;
        optimize_ssa(&mut ssa);
        match arch {
            TargetArch::X86_64 => emit_x86_64(&ssa),
            TargetArch::AArch64 => emit_arm64(&ssa),
        }
    }

    pub fn get_named(&self, name: &str) -> Option<Arc<CompiledKernel>> {
        self.named
            .get(name)
            .and_then(|h| self.cache.get(h))
            .map(Arc::clone)
    }

    /// Safely invalidate all cached kernels; existing `Arc<CompiledKernel>` holders remain valid
    /// until they finish execution and drop.
    pub fn invalidate_all(&mut self) {
        self.source_cache.clear();
        self.cache.clear();
        self.named.clear();
        self.epoch += 1;
    }

    /// Safely replace a named kernel with a new validated implementation.
    pub fn replace_named(&mut self, name: &str, new_source: &str) -> QResult<Arc<CompiledKernel>> {
        if let Some(old_hash) = self.named.remove(name) {
            self.cache.remove(&old_hash);
            self.source_cache.retain(|_, k| k.ir_hash != old_hash);
        }
        self.epoch += 1;
        self.compile_kernel(new_source)
    }
}
