//! Optimized native x86_64 SSE2 / AVX2+FMA3 machine-code emitter for validated SSA IR.
//!
//! Optimizations:
//! - Linear-scan XMM register allocation across caller-saved `xmm2..xmm5` + `xmm0` accumulator chaining.
//! - 32-byte-aligned RIP-relative read-only constant pool (`rodata`) eliminating GPR->XMM crossings
//!   and constant stack spills (`MOVABS` + `MOVQ` eliminated on hot path).
//! - Direct memory-operand folding (`ADDSD`/`MULSD`/`VFMADD213SD` directly from `[rip+rel32]` or `[rsp+off]`).
//! - Zero-stack-frame leaf function elision when all live SSA values fit in registers.
//! - 4-wide AVX2+FMA3 packed-`f64` (`ymm0..ymm5`) batch kernel emitter for `call_batch`.
//!
//! ABI Compliance:
//! - Scalar: Windows x64 and System V AMD64 pass `f64` params 0..3 in `xmm0..xmm3`, return in `xmm0`.
//! - Batch: `extern "C" fn(input: *const f64, output: *mut f64, n_vec4: usize, extra: *const f64)`.
//! - Only touches caller-saved registers (`rax`, `rcx`, `rdx`, `r8`, `r9`, `xmm0..xmm5`/`ymm0..ymm5`),
//!   preserving all callee-saved state on both Windows x64 and System V AMD64.

use crate::compiler::ir::{SsaFunction, SsaOp};
use crate::compiler::verifier::{verify_machine_code, verify_ssa, TargetArch};
use crate::error::QResult;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Loc {
    Reg(u8),     // xmm2..xmm5 / ymm2..ymm5
    Stack(i32),  // [rsp + off]
    Const(usize), // byte offset inside rodata
    Chained,     // produced directly in xmm0/ymm0 for immediate next instruction
}

struct RodataPool {
    bytes: Vec<u8>,
    f64_map: HashMap<u64, usize>,
    abs_off: Option<usize>,
    neg_off: Option<usize>,
    wide_lanes: usize, // 1 for scalar (8B per f64, 16B masks), 4 for AVX2 (32B per entry)
}

impl RodataPool {
    fn new(wide_lanes: usize) -> Self {
        Self {
            bytes: Vec::new(),
            f64_map: HashMap::new(),
            abs_off: None,
            neg_off: None,
            wide_lanes,
        }
    }

    fn align(&mut self, a: usize) {
        while self.bytes.len() % a != 0 {
            self.bytes.push(0);
        }
    }

    fn abs_mask(&mut self) -> usize {
        if let Some(off) = self.abs_off {
            return off;
        }
        let align = if self.wide_lanes == 4 { 32 } else { 16 };
        self.align(align);
        let off = self.bytes.len();
        let count = if self.wide_lanes == 4 { 4 } else { 2 };
        for _ in 0..count {
            self.bytes.extend_from_slice(&0x7FFF_FFFF_FFFF_FFFFu64.to_le_bytes());
        }
        self.abs_off = Some(off);
        off
    }

    fn neg_mask(&mut self) -> usize {
        if let Some(off) = self.neg_off {
            return off;
        }
        let align = if self.wide_lanes == 4 { 32 } else { 16 };
        self.align(align);
        let off = self.bytes.len();
        let count = if self.wide_lanes == 4 { 4 } else { 2 };
        for _ in 0..count {
            self.bytes.extend_from_slice(&0x8000_0000_0000_0000u64.to_le_bytes());
        }
        self.neg_off = Some(off);
        off
    }

    fn intern_f64(&mut self, v: f64) -> usize {
        let bits = v.to_bits();
        if let Some(&off) = self.f64_map.get(&bits) {
            return off;
        }
        let align = if self.wide_lanes == 4 { 32 } else { 8 };
        self.align(align);
        let off = self.bytes.len();
        for _ in 0..self.wide_lanes {
            self.bytes.extend_from_slice(&bits.to_le_bytes());
        }
        self.f64_map.insert(bits, off);
        off
    }
}

struct PatchRip {
    disp_pos: usize,    // index of 4-byte disp32 inside `code`
    next_ip: usize,     // byte offset immediately after the instruction
    rodata_off: usize,  // byte offset inside `rodata`
}

fn patch_rip_relocs(code: &mut [u8], patches: &[PatchRip]) {
    if patches.is_empty() {
        return;
    }
    let ro_base = (code.len() + 31) & !31;
    for p in patches {
        let target = ro_base + p.rodata_off;
        let rel = (target as isize - p.next_ip as isize) as i32;
        code[p.disp_pos..p.disp_pos + 4].copy_from_slice(&rel.to_le_bytes());
    }
}

/// Analyze SSA liveness and assign locations (`Reg(2..=5)`, `Stack`, `Const`, or `Chained`).
/// Returns `(locs, param_locs, stack_slots)`.
fn allocate_ssa_locs(
    func: &SsaFunction,
    pool: &mut RodataPool,
    slot_stride: i32,
    pin_extra_params: bool,
) -> (Vec<Loc>, [Option<Loc>; 4], i32) {
    let n = func.insts.len();
    let mut use_count = vec![0u32; n];
    let mut last_use = vec![0usize; n];
    use_count[func.return_val.0] += 1;
    last_use[func.return_val.0] = n;

    for (i, op) in func.insts.iter().enumerate() {
        let mut mark = |v: usize| {
            use_count[v] += 1;
            if i > last_use[v] {
                last_use[v] = i;
            }
        };
        match *op {
            SsaOp::Param(_) | SsaOp::Const(_) => {}
            SsaOp::Add(a, b)
            | SsaOp::Sub(a, b)
            | SsaOp::Mul(a, b)
            | SsaOp::Div(a, b)
            | SsaOp::Min(a, b)
            | SsaOp::Max(a, b) => {
                mark(a.0);
                mark(b.0);
            }
            SsaOp::Fma(a, b, c) => {
                mark(a.0);
                mark(b.0);
                mark(c.0);
            }
            SsaOp::Abs(a) | SsaOp::Neg(a) | SsaOp::Sqrt(a) => mark(a.0),
            SsaOp::IterAffine { init, .. } => mark(init.0),
        }
    }

    // Reserve resident registers xmm2..xmm5 (4 registers) via linear-scan live-interval expiry
    let mut locs = vec![Loc::Chained; n];
    let mut param_locs: [Option<Loc>; 4] = [None; 4];
    let mut param_last_use = [0usize; 4];
    let mut param_used = [false; 4];
    for (i, op) in func.insts.iter().enumerate() {
        if let SsaOp::Param(p) = *op {
            let pi = p as usize;
            if pi < 4 && use_count[i] > 0 {
                param_used[pi] = true;
                param_last_use[pi] = param_last_use[pi].max(last_use[i]);
            }
        }
    }

    // Active resident registers: (reg_id, expires_at_inst)
    let mut free_regs: Vec<u8> = vec![5, 4, 3, 2]; // pop yields 2, 3, 4, 5
    let mut active: Vec<(u8, usize)> = Vec::with_capacity(4);
    let mut next_slot = 0i32;

    // Assign incoming params first (preferring xmm2/xmm3 for params 2/3 when free to avoid copies!)
    for p in 0..func.num_params.min(4) as usize {
        if !param_used[p] {
            continue;
        }
        let chosen = if (p == 2 || p == 3) && free_regs.contains(&(p as u8)) {
            let pos = free_regs.iter().position(|&r| r == p as u8).unwrap();
            Some(free_regs.remove(pos))
        } else {
            free_regs.pop()
        };
        if let Some(r) = chosen {
            param_locs[p] = Some(Loc::Reg(r));
            let expire = if pin_extra_params && p >= 1 {
                usize::MAX
            } else {
                param_last_use[p]
            };
            active.push((r, expire));
        } else {
            param_locs[p] = Some(Loc::Stack(next_slot * slot_stride));
            next_slot += 1;
        }
    }

    for (i, op) in func.insts.iter().enumerate() {
        // Expire any resident register whose last use was strictly before `i`
        let mut k = 0;
        while k < active.len() {
            if active[k].1 < i {
                let (r, _) = active.swap_remove(k);
                free_regs.push(r);
            } else {
                k += 1;
            }
        }

        match *op {
            SsaOp::Param(p) => {
                locs[i] = param_locs[p as usize].unwrap_or(Loc::Chained);
                continue;
            }
            SsaOp::Const(v) => {
                let off = pool.intern_f64(v);
                locs[i] = Loc::Const(off);
                continue;
            }
            _ => {}
        }

        let chained_only = if i == n - 1 && func.return_val.0 == i && use_count[i] == 1 {
            true
        } else if use_count[i] == 1 && i + 1 < n {
            matches!(
                func.insts[i + 1],
                SsaOp::Add(a, _)
                    | SsaOp::Sub(a, _)
                    | SsaOp::Mul(a, _)
                    | SsaOp::Div(a, _)
                    | SsaOp::Min(a, _)
                    | SsaOp::Max(a, _)
                    | SsaOp::Fma(a, _, _)
                    | SsaOp::Abs(a)
                    | SsaOp::Neg(a)
                    | SsaOp::Sqrt(a)
                    if a.0 == i
            ) || matches!(func.insts[i + 1], SsaOp::IterAffine { init, .. } if init.0 == i)
        } else {
            false
        };

        if chained_only {
            locs[i] = Loc::Chained;
        } else if let Some(r) = free_regs.pop() {
            locs[i] = Loc::Reg(r);
            active.push((r, last_use[i]));
        } else {
            locs[i] = Loc::Stack(next_slot * slot_stride);
            next_slot += 1;
        }
    }

    (locs, param_locs, next_slot)
}

/// Emit standalone self-contained x86_64 code (no external rodata; ends with `RET`).
/// Preserved for `JitEngine::emit_for_target` and standalone verification.
pub fn emit_x86_64(func: &SsaFunction) -> QResult<Vec<u8>> {
    verify_ssa(func)?;
    emit_x86_64_inline_consts(func)
}

/// Emit optimized x86_64 scalar kernel + 32-byte-aligned RIP-relative constant pool (`rodata`).
pub fn emit_x86_64_with_rodata(func: &SsaFunction) -> QResult<(Vec<u8>, Vec<u8>)> {
    verify_ssa(func)?;

    #[cfg(target_arch = "x86_64")]
    let use_fma = std::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_fma = false;

    let mut pool = RodataPool::new(1);
    let (locs, param_locs, stack_slots) = allocate_ssa_locs(func, &mut pool, 8, false);

    let frame_i32 = if stack_slots == 0 {
        0
    } else {
        let raw_bytes = (stack_slots as usize) * 8;
        (((raw_bytes + 15) & !15) + 8) as i32
    };

    let mut code = Vec::with_capacity(func.insts.len() * 12 + 48);
    let mut patches: Vec<PatchRip> = Vec::new();

    if frame_i32 > 0 {
        emit_sub_rsp(&mut code, frame_i32);
    }

    // Move incoming params xmm0..xmm3 into their allocated homes safely without clobbering
    // Step 1: Spill any stack-allocated params first
    for p in 0..func.num_params.min(4) as usize {
        if let Some(Loc::Stack(off)) = param_locs[p] {
            emit_movsd_rsp_from_xmm(&mut code, off, p as u8);
        }
    }
    // Step 2: Parallel reg-to-reg moves from {0..3} -> {2..5}
    // Process in descending source order (3, 2, 1, 0) since targets are in {2..5}.
    // Resolve any cycle (only possible between 2<->3) via xmm1/xmm0 scratch if needed.
    let mut moves: Vec<(u8, u8)> = Vec::new();
    for p in 0..func.num_params.min(4) as usize {
        if let Some(Loc::Reg(dst)) = param_locs[p] {
            if dst != p as u8 {
                moves.push((p as u8, dst));
            }
        }
    }
    while !moves.is_empty() {
        // Pick a move whose `dst` is not currently a `src` of any remaining move
        if let Some(idx) = moves.iter().position(|&(_, d)| !moves.iter().any(|&(s, _)| s == d)) {
            let (s, d) = moves.remove(idx);
            emit_movsd_rr(&mut code, d, s);
        } else {
            // Break cycle using a scratch register (guaranteed xmm0 or xmm1 is not in targets {2..5})
            let (s, d) = moves.remove(0);
            emit_movsd_rr(&mut code, 0, s);
            moves.push((0, d));
        }
    }

    // Track which ValueId is currently resident in xmm0
    let mut xmm0_val: Option<usize> = None;

    let load_into_xmm = |code: &mut Vec<u8>,
                         patches: &mut Vec<PatchRip>,
                         dst_xmm: u8,
                         vid: usize,
                         cur_xmm0: Option<usize>| {
        if dst_xmm == 0 && cur_xmm0 == Some(vid) {
            return;
        }
        match locs[vid] {
            Loc::Reg(r) => {
                if r != dst_xmm {
                    emit_movsd_rr(code, dst_xmm, r);
                }
            }
            Loc::Stack(off) => emit_movsd_xmm_from_rsp(code, dst_xmm, off),
            Loc::Const(ro_off) => emit_sse2_rip(code, patches, 0xF2, 0x10, dst_xmm, ro_off),
            Loc::Chained => {
                // Value is already in xmm0
                if dst_xmm != 0 {
                    emit_movsd_rr(code, dst_xmm, 0);
                }
            }
        }
    };

    let emit_binop = |code: &mut Vec<u8>,
                      patches: &mut Vec<PatchRip>,
                      opcode: u8,
                      a: usize,
                      b: usize,
                      cur_xmm0: Option<usize>| {
        load_into_xmm(code, patches, 0, a, cur_xmm0);
        match locs[b] {
            Loc::Reg(r) => emit_sse2_binop_rr(code, opcode, 0, r),
            Loc::Stack(off) => emit_sse2_binop_mem(code, opcode, 0, off),
            Loc::Const(ro_off) => emit_sse2_rip(code, patches, 0xF2, opcode, 0, ro_off),
            Loc::Chained => emit_sse2_binop_rr(code, opcode, 0, 0),
        }
    };

    for (i, op) in func.insts.iter().enumerate() {
        match *op {
            SsaOp::Param(_) | SsaOp::Const(_) => continue,
            SsaOp::Add(a, b) => {
                emit_binop(&mut code, &mut patches, 0x58, a.0, b.0, xmm0_val);
                xmm0_val = Some(i);
            }
            SsaOp::Sub(a, b) => {
                emit_binop(&mut code, &mut patches, 0x5C, a.0, b.0, xmm0_val);
                xmm0_val = Some(i);
            }
            SsaOp::Mul(a, b) => {
                emit_binop(&mut code, &mut patches, 0x59, a.0, b.0, xmm0_val);
                xmm0_val = Some(i);
            }
            SsaOp::Div(a, b) => {
                emit_binop(&mut code, &mut patches, 0x5E, a.0, b.0, xmm0_val);
                xmm0_val = Some(i);
            }
            SsaOp::Min(a, b) => {
                emit_binop(&mut code, &mut patches, 0x5D, a.0, b.0, xmm0_val);
                xmm0_val = Some(i);
            }
            SsaOp::Max(a, b) => {
                emit_binop(&mut code, &mut patches, 0x5F, a.0, b.0, xmm0_val);
                xmm0_val = Some(i);
            }
            SsaOp::Fma(a, b, c) => {
                // xmm0 = a * b + c
                load_into_xmm(&mut code, &mut patches, 0, a.0, xmm0_val);
                let b_reg = match locs[b.0] {
                    Loc::Reg(r) => r,
                    _ => {
                        load_into_xmm(&mut code, &mut patches, 1, b.0, Some(a.0));
                        1
                    }
                };
                if use_fma {
                    // VFMADD213SD xmm0, b_reg, c_operand  => xmm0 = xmm0 * b_reg + c
                    let vex2 = 0x80 | (((!b_reg) & 0x0F) << 3) | 0x01;
                    match locs[c.0] {
                        Loc::Reg(r) => {
                            code.extend_from_slice(&[0xC4, 0xE2, vex2, 0xA9, 0xC0 | r]);
                        }
                        Loc::Stack(off) => {
                            code.extend_from_slice(&[0xC4, 0xE2, vex2, 0xA9]);
                            emit_modrm_rsp(&mut code, 0, off);
                        }
                        Loc::Const(ro_off) => {
                            code.extend_from_slice(&[0xC4, 0xE2, vex2, 0xA9, 0x05]);
                            let disp_pos = code.len();
                            code.extend_from_slice(&[0, 0, 0, 0]);
                            patches.push(PatchRip {
                                disp_pos,
                                next_ip: code.len(),
                                rodata_off: ro_off,
                            });
                        }
                        Loc::Chained => {
                            code.extend_from_slice(&[0xC4, 0xE2, vex2, 0xA9, 0xC0]);
                        }
                    }
                } else {
                    emit_sse2_binop_rr(&mut code, 0x59, 0, b_reg);
                    match locs[c.0] {
                        Loc::Reg(r) => emit_sse2_binop_rr(&mut code, 0x58, 0, r),
                        Loc::Stack(off) => emit_sse2_binop_mem(&mut code, 0x58, 0, off),
                        Loc::Const(ro_off) => emit_sse2_rip(&mut code, &mut patches, 0xF2, 0x58, 0, ro_off),
                        Loc::Chained => emit_sse2_binop_rr(&mut code, 0x58, 0, 0),
                    }
                }
                xmm0_val = Some(i);
            }
            SsaOp::Sqrt(a) => {
                load_into_xmm(&mut code, &mut patches, 0, a.0, xmm0_val);
                code.extend_from_slice(&[0xF2, 0x0F, 0x51, 0xC0]);
                xmm0_val = Some(i);
            }
            SsaOp::Abs(a) => {
                load_into_xmm(&mut code, &mut patches, 0, a.0, xmm0_val);
                let ro_off = pool.abs_mask();
                emit_sse2_rip(&mut code, &mut patches, 0x66, 0x54, 0, ro_off);
                xmm0_val = Some(i);
            }
            SsaOp::Neg(a) => {
                load_into_xmm(&mut code, &mut patches, 0, a.0, xmm0_val);
                let ro_off = pool.neg_mask();
                emit_sse2_rip(&mut code, &mut patches, 0x66, 0x57, 0, ro_off);
                xmm0_val = Some(i);
            }
            SsaOp::IterAffine {
                count,
                init,
                scale,
                bias,
            } => {
                load_into_xmm(&mut code, &mut patches, 0, init.0, xmm0_val);
                let scale_off = pool.intern_f64(scale);
                let bias_off = pool.intern_f64(bias);
                emit_sse2_rip(&mut code, &mut patches, 0xF2, 0x10, 1, scale_off);
                code.push(0xB9); // MOV ECX, count
                code.extend_from_slice(&count.to_le_bytes());

                let loop_start = code.len();
                if use_fma {
                    // VFMADD213SD xmm0, xmm1, [rip + bias_off]
                    let vex2 = 0x80 | (((!1u8) & 0x0F) << 3) | 0x01;
                    code.extend_from_slice(&[0xC4, 0xE2, vex2, 0xA9, 0x05]);
                    let disp_pos = code.len();
                    code.extend_from_slice(&[0, 0, 0, 0]);
                    patches.push(PatchRip {
                        disp_pos,
                        next_ip: code.len(),
                        rodata_off: bias_off,
                    });
                } else {
                    emit_sse2_binop_rr(&mut code, 0x59, 0, 1);
                    emit_sse2_rip(&mut code, &mut patches, 0xF2, 0x58, 0, bias_off);
                }
                code.extend_from_slice(&[0x83, 0xE9, 0x01]);
                code.extend_from_slice(&[0x0F, 0x85]);
                let next_ip = code.len() + 4;
                let rel = (loop_start as isize - next_ip as isize) as i32;
                code.extend_from_slice(&rel.to_le_bytes());
                xmm0_val = Some(i);
            }
        }

        match locs[i] {
            Loc::Reg(r) => emit_movsd_rr(&mut code, r, 0),
            Loc::Stack(off) => emit_movsd_rsp_from_xmm(&mut code, off, 0),
            Loc::Chained | Loc::Const(_) => {}
        }
    }

    load_into_xmm(&mut code, &mut patches, 0, func.return_val.0, xmm0_val);
    if frame_i32 > 0 {
        emit_add_rsp(&mut code, frame_i32);
    }
    code.push(0xC3);

    patch_rip_relocs(&mut code, &patches);
    verify_machine_code(TargetArch::X86_64, &code)?;
    Ok((code, pool.bytes))
}

/// Emit a 4-wide AVX2+FMA3 packed-`f64` (`ymm0..ymm5`) batch kernel processing `n_vec4 * 4`
/// contiguous inputs in parallel.
/// ABI: `extern "C" fn(input: *const f64, output: *mut f64, n_vec4: usize, extra: *const f64)`.
pub fn emit_x86_64_avx2_batch(func: &SsaFunction) -> QResult<(Vec<u8>, Vec<u8>)> {
    verify_ssa(func)?;

    let mut pool = RodataPool::new(4);
    let (locs, param_locs, stack_slots) = allocate_ssa_locs(func, &mut pool, 32, true);
    let frame_i32 = stack_slots * 32;

    let mut code = Vec::with_capacity(func.insts.len() * 16 + 96);
    let mut patches: Vec<PatchRip> = Vec::new();

    // Normalize SysV AMD64 args (rdi, rsi, rdx, rcx) -> Windows x64 regs (rcx, rdx, r8, r9)
    #[cfg(not(windows))]
    {
        code.extend_from_slice(&[0x49, 0x89, 0xD0]); // MOV r8, rdx
        code.extend_from_slice(&[0x49, 0x89, 0xC9]); // MOV r9, rcx
        code.extend_from_slice(&[0x48, 0x89, 0xF9]); // MOV rcx, rdi
        code.extend_from_slice(&[0x48, 0x89, 0xF2]); // MOV rdx, rsi
    }

    if frame_i32 > 0 {
        code.push(0x55); // PUSH rbp
        code.extend_from_slice(&[0x48, 0x89, 0xE5]); // MOV rbp, rsp
        code.extend_from_slice(&[0x48, 0x83, 0xE4, 0xE0]); // AND rsp, -32
        emit_sub_rsp(&mut code, frame_i32);
    }

    // Pre-broadcast extra[0..2] (params 1, 2, 3) once outside the loop
    for p in 1..func.num_params.min(4) as usize {
        if let Some(loc) = param_locs[p] {
            let extra_off = ((p - 1) * 8) as u8;
            match loc {
                Loc::Reg(r) => emit_vbroadcastsd_r9(&mut code, r, extra_off),
                Loc::Stack(off) => {
                    emit_vbroadcastsd_r9(&mut code, 0, extra_off);
                    emit_vmovapd_rsp_from_ymm(&mut code, off, 0);
                }
                Loc::Chained | Loc::Const(_) => {}
            }
        }
    }

    let load_ymm = |code: &mut Vec<u8>,
                    patches: &mut Vec<PatchRip>,
                    dst: u8,
                    vid: usize,
                    cur_ymm0: Option<usize>| {
        if dst == 0 && cur_ymm0 == Some(vid) {
            return;
        }
        match locs[vid] {
            Loc::Reg(r) => {
                if r != dst {
                    emit_vmovapd_rr(code, dst, r);
                }
            }
            Loc::Stack(off) => emit_vmovapd_ymm_from_rsp(code, dst, off),
            Loc::Const(ro_off) => emit_vmovapd_rip(code, patches, dst, ro_off),
            Loc::Chained => {
                if dst != 0 {
                    emit_vmovapd_rr(code, dst, 0);
                }
            }
        }
    };

    let emit_vbinop = |code: &mut Vec<u8>,
                       patches: &mut Vec<PatchRip>,
                       opcode: u8,
                       a: usize,
                       b: usize,
                       cur_ymm0: Option<usize>| {
        load_ymm(code, patches, 0, a, cur_ymm0);
        match locs[b] {
            Loc::Reg(r) => emit_avx_pd_rr(code, opcode, 0, 0, r),
            Loc::Stack(off) => emit_avx_pd_rsp(code, opcode, 0, 0, off),
            Loc::Const(ro_off) => emit_avx_pd_rip(code, patches, opcode, 0, 0, ro_off),
            Loc::Chained => emit_avx_pd_rr(code, opcode, 0, 0, 0),
        }
    };

    // Main 4-wide vector loop: `for _ in 0..r8`
    let outer_loop = code.len();
    let mut ymm0_val: Option<usize> = None;

    // Load input[0..4] (param 0) from [rcx]
    if let Some(loc0) = param_locs[0] {
        match loc0 {
            Loc::Reg(r) => emit_vmovupd_from_rcx(&mut code, r),
            Loc::Stack(off) => {
                emit_vmovupd_from_rcx(&mut code, 0);
                emit_vmovapd_rsp_from_ymm(&mut code, off, 0);
            }
            Loc::Chained | Loc::Const(_) => {}
        }
    }

    for (i, op) in func.insts.iter().enumerate() {
        match *op {
            SsaOp::Param(_) | SsaOp::Const(_) => continue,
            SsaOp::Add(a, b) => {
                emit_vbinop(&mut code, &mut patches, 0x58, a.0, b.0, ymm0_val);
                ymm0_val = Some(i);
            }
            SsaOp::Sub(a, b) => {
                emit_vbinop(&mut code, &mut patches, 0x5C, a.0, b.0, ymm0_val);
                ymm0_val = Some(i);
            }
            SsaOp::Mul(a, b) => {
                emit_vbinop(&mut code, &mut patches, 0x59, a.0, b.0, ymm0_val);
                ymm0_val = Some(i);
            }
            SsaOp::Div(a, b) => {
                emit_vbinop(&mut code, &mut patches, 0x5E, a.0, b.0, ymm0_val);
                ymm0_val = Some(i);
            }
            SsaOp::Min(a, b) => {
                emit_vbinop(&mut code, &mut patches, 0x5D, a.0, b.0, ymm0_val);
                ymm0_val = Some(i);
            }
            SsaOp::Max(a, b) => {
                emit_vbinop(&mut code, &mut patches, 0x5F, a.0, b.0, ymm0_val);
                ymm0_val = Some(i);
            }
            SsaOp::Fma(a, b, c) => {
                load_ymm(&mut code, &mut patches, 0, a.0, ymm0_val);
                let b_reg = match locs[b.0] {
                    Loc::Reg(r) => r,
                    _ => {
                        load_ymm(&mut code, &mut patches, 1, b.0, Some(a.0));
                        1
                    }
                };
                // VFMADD213PD ymm0, b_reg, c_operand  (W=1, L=1, pp=01, opcode=0xA8)
                let vex2 = 0x80 | (((!b_reg) & 0x0F) << 3) | 0x04 | 0x01;
                match locs[c.0] {
                    Loc::Reg(r) => code.extend_from_slice(&[0xC4, 0xE2, vex2, 0xA8, 0xC0 | r]),
                    Loc::Stack(off) => {
                        code.extend_from_slice(&[0xC4, 0xE2, vex2, 0xA8]);
                        emit_modrm_rsp(&mut code, 0, off);
                    }
                    Loc::Const(ro_off) => {
                        code.extend_from_slice(&[0xC4, 0xE2, vex2, 0xA8, 0x05]);
                        let disp_pos = code.len();
                        code.extend_from_slice(&[0, 0, 0, 0]);
                        patches.push(PatchRip {
                            disp_pos,
                            next_ip: code.len(),
                            rodata_off: ro_off,
                        });
                    }
                    Loc::Chained => code.extend_from_slice(&[0xC4, 0xE2, vex2, 0xA8, 0xC0]),
                }
                ymm0_val = Some(i);
            }
            SsaOp::Sqrt(a) => {
                load_ymm(&mut code, &mut patches, 0, a.0, ymm0_val);
                // VSQRTPD ymm0, ymm0 : C5 FD 51 C0
                code.extend_from_slice(&[0xC5, 0xFD, 0x51, 0xC0]);
                ymm0_val = Some(i);
            }
            SsaOp::Abs(a) => {
                load_ymm(&mut code, &mut patches, 0, a.0, ymm0_val);
                let ro_off = pool.abs_mask();
                emit_avx_pd_rip(&mut code, &mut patches, 0x54, 0, 0, ro_off);
                ymm0_val = Some(i);
            }
            SsaOp::Neg(a) => {
                load_ymm(&mut code, &mut patches, 0, a.0, ymm0_val);
                let ro_off = pool.neg_mask();
                emit_avx_pd_rip(&mut code, &mut patches, 0x57, 0, 0, ro_off);
                ymm0_val = Some(i);
            }
            SsaOp::IterAffine {
                count,
                init,
                scale,
                bias,
            } => {
                load_ymm(&mut code, &mut patches, 0, init.0, ymm0_val);
                let scale_off = pool.intern_f64(scale);
                let bias_off = pool.intern_f64(bias);
                emit_vmovapd_rip(&mut code, &mut patches, 1, scale_off);
                code.push(0xB8); // MOV EAX, count
                code.extend_from_slice(&count.to_le_bytes());

                let inner = code.len();
                let vex2 = 0x80 | (((!1u8) & 0x0F) << 3) | 0x04 | 0x01;
                code.extend_from_slice(&[0xC4, 0xE2, vex2, 0xA8, 0x05]);
                let disp_pos = code.len();
                code.extend_from_slice(&[0, 0, 0, 0]);
                patches.push(PatchRip {
                    disp_pos,
                    next_ip: code.len(),
                    rodata_off: bias_off,
                });
                code.extend_from_slice(&[0x83, 0xE8, 0x01]); // SUB EAX, 1
                code.extend_from_slice(&[0x0F, 0x85]);
                let next_ip = code.len() + 4;
                let rel = (inner as isize - next_ip as isize) as i32;
                code.extend_from_slice(&rel.to_le_bytes());
                ymm0_val = Some(i);
            }
        }

        match locs[i] {
            Loc::Reg(r) => emit_vmovapd_rr(&mut code, r, 0),
            Loc::Stack(off) => emit_vmovapd_rsp_from_ymm(&mut code, off, 0),
            Loc::Chained | Loc::Const(_) => {}
        }
    }

    load_ymm(&mut code, &mut patches, 0, func.return_val.0, ymm0_val);
    // VMOVUPD [rdx], ymm0 : C5 FD 11 02
    code.extend_from_slice(&[0xC5, 0xFD, 0x11, 0x02]);
    // ADD rcx, 32; ADD rdx, 32; SUB r8, 1; JNZ outer_loop
    code.extend_from_slice(&[0x48, 0x83, 0xC1, 0x20]);
    code.extend_from_slice(&[0x48, 0x83, 0xC2, 0x20]);
    code.extend_from_slice(&[0x49, 0x83, 0xE8, 0x01]);
    code.extend_from_slice(&[0x0F, 0x85]);
    let next_ip = code.len() + 4;
    let rel = (outer_loop as isize - next_ip as isize) as i32;
    code.extend_from_slice(&rel.to_le_bytes());

    if frame_i32 > 0 {
        code.extend_from_slice(&[0x48, 0x89, 0xEC]); // MOV rsp, rbp
        code.push(0x5D); // POP rbp
    }
    code.extend_from_slice(&[0xC5, 0xF8, 0x77]); // VZEROUPPER
    code.push(0xC3); // RET

    patch_rip_relocs(&mut code, &patches);
    verify_machine_code(TargetArch::X86_64, &code)?;
    Ok((code, pool.bytes))
}

/// Self-contained inline-constant scalar emitter (no external rodata required).
fn emit_x86_64_inline_consts(func: &SsaFunction) -> QResult<Vec<u8>> {
    let n = func.insts.len();
    #[cfg(target_arch = "x86_64")]
    let use_fma = std::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_fma = false;

    let mut use_count = vec![0u32; n];
    let mut needs_abs_mask = false;
    let mut needs_neg_mask = false;
    use_count[func.return_val.0] += 1;
    for op in &func.insts {
        match *op {
            SsaOp::Param(_) | SsaOp::Const(_) => {}
            SsaOp::Add(a, b)
            | SsaOp::Sub(a, b)
            | SsaOp::Mul(a, b)
            | SsaOp::Div(a, b)
            | SsaOp::Min(a, b)
            | SsaOp::Max(a, b) => {
                use_count[a.0] += 1;
                use_count[b.0] += 1;
            }
            SsaOp::Fma(a, b, c) => {
                use_count[a.0] += 1;
                use_count[b.0] += 1;
                use_count[c.0] += 1;
            }
            SsaOp::Abs(a) => {
                use_count[a.0] += 1;
                needs_abs_mask = true;
            }
            SsaOp::Neg(a) => {
                use_count[a.0] += 1;
                needs_neg_mask = true;
            }
            SsaOp::Sqrt(a) => use_count[a.0] += 1,
            SsaOp::IterAffine { init, .. } => use_count[init.0] += 1,
        }
    }

    let mut slot_of: Vec<Option<i32>> = vec![None; n];
    let mut next_slot = 0i32;
    let mut param_slots = [0i32; 4];
    for p in 0..func.num_params.min(4) as usize {
        param_slots[p] = next_slot * 8;
        next_slot += 1;
    }
    for (i, op) in func.insts.iter().enumerate() {
        if let SsaOp::Param(p) = *op {
            slot_of[i] = Some(param_slots[p as usize]);
            continue;
        }
        let chained_only = if i == n - 1 && func.return_val.0 == i && use_count[i] == 1 {
            true
        } else if use_count[i] == 1 && i + 1 < n {
            matches!(
                func.insts[i + 1],
                SsaOp::Add(a, _)
                    | SsaOp::Sub(a, _)
                    | SsaOp::Mul(a, _)
                    | SsaOp::Div(a, _)
                    | SsaOp::Min(a, _)
                    | SsaOp::Max(a, _)
                    | SsaOp::Fma(a, _, _)
                    | SsaOp::Abs(a)
                    | SsaOp::Neg(a)
                    | SsaOp::Sqrt(a)
                    if a.0 == i
            ) || matches!(func.insts[i + 1], SsaOp::IterAffine { init, .. } if init.0 == i)
        } else {
            false
        };
        if !chained_only {
            slot_of[i] = Some(next_slot * 8);
            next_slot += 1;
        }
    }

    let raw_bytes = (next_slot as usize) * 8;
    let frame_i32 = (((raw_bytes + 15) & !15) + 8) as i32;
    let mut code = Vec::with_capacity(n * 16 + 64);

    emit_sub_rsp(&mut code, frame_i32);
    for p in 0..func.num_params.min(4) {
        emit_movsd_rsp_from_xmm(&mut code, param_slots[p as usize], p);
    }
    if needs_abs_mask {
        emit_load_u64_to_xmm(&mut code, 4, 0x7FFF_FFFF_FFFF_FFFFu64);
    }
    if needs_neg_mask {
        emit_load_u64_to_xmm(&mut code, 5, 0x8000_0000_0000_0000u64);
    }

    let mut xmm0_val: Option<usize> = None;
    let load_into_xmm0 = |code: &mut Vec<u8>, vid: usize, cur_xmm0: Option<usize>| {
        if cur_xmm0 == Some(vid) {
            return;
        }
        if let Some(off) = slot_of[vid] {
            emit_movsd_xmm_from_rsp(code, 0, off);
        }
    };

    for (i, op) in func.insts.iter().enumerate() {
        match *op {
            SsaOp::Param(_) => continue,
            SsaOp::Const(v) => {
                emit_load_u64_to_xmm(&mut code, 0, v.to_bits());
                xmm0_val = Some(i);
            }
            SsaOp::Add(a, b) => {
                load_into_xmm0(&mut code, a.0, xmm0_val);
                if let Some(boff) = slot_of[b.0] {
                    emit_sse2_binop_mem(&mut code, 0x58, 0, boff);
                } else {
                    code.extend_from_slice(&[0xF2, 0x0F, 0x58, 0xC0]);
                }
                xmm0_val = Some(i);
            }
            SsaOp::Sub(a, b) => {
                load_into_xmm0(&mut code, a.0, xmm0_val);
                if let Some(boff) = slot_of[b.0] {
                    emit_sse2_binop_mem(&mut code, 0x5C, 0, boff);
                } else {
                    code.extend_from_slice(&[0xF2, 0x0F, 0x5C, 0xC0]);
                }
                xmm0_val = Some(i);
            }
            SsaOp::Mul(a, b) => {
                load_into_xmm0(&mut code, a.0, xmm0_val);
                if let Some(boff) = slot_of[b.0] {
                    emit_sse2_binop_mem(&mut code, 0x59, 0, boff);
                } else {
                    code.extend_from_slice(&[0xF2, 0x0F, 0x59, 0xC0]);
                }
                xmm0_val = Some(i);
            }
            SsaOp::Div(a, b) => {
                load_into_xmm0(&mut code, a.0, xmm0_val);
                if let Some(boff) = slot_of[b.0] {
                    emit_sse2_binop_mem(&mut code, 0x5E, 0, boff);
                } else {
                    code.extend_from_slice(&[0xF2, 0x0F, 0x5E, 0xC0]);
                }
                xmm0_val = Some(i);
            }
            SsaOp::Fma(a, b, c) => {
                load_into_xmm0(&mut code, a.0, xmm0_val);
                if let Some(boff) = slot_of[b.0] {
                    emit_movsd_xmm_from_rsp(&mut code, 1, boff);
                } else {
                    code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0xC8]);
                }
                if let Some(coff) = slot_of[c.0] {
                    emit_movsd_xmm_from_rsp(&mut code, 2, coff);
                } else {
                    code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0xD0]);
                }
                if use_fma {
                    code.extend_from_slice(&[0xC4, 0xE2, 0xF1, 0xA9, 0xC2]);
                } else {
                    code.extend_from_slice(&[0xF2, 0x0F, 0x59, 0xC1]);
                    code.extend_from_slice(&[0xF2, 0x0F, 0x58, 0xC2]);
                }
                xmm0_val = Some(i);
            }
            SsaOp::Min(a, b) => {
                load_into_xmm0(&mut code, a.0, xmm0_val);
                if let Some(boff) = slot_of[b.0] {
                    emit_sse2_binop_mem(&mut code, 0x5D, 0, boff);
                } else {
                    code.extend_from_slice(&[0xF2, 0x0F, 0x5D, 0xC0]);
                }
                xmm0_val = Some(i);
            }
            SsaOp::Max(a, b) => {
                load_into_xmm0(&mut code, a.0, xmm0_val);
                if let Some(boff) = slot_of[b.0] {
                    emit_sse2_binop_mem(&mut code, 0x5F, 0, boff);
                } else {
                    code.extend_from_slice(&[0xF2, 0x0F, 0x5F, 0xC0]);
                }
                xmm0_val = Some(i);
            }
            SsaOp::Sqrt(a) => {
                load_into_xmm0(&mut code, a.0, xmm0_val);
                code.extend_from_slice(&[0xF2, 0x0F, 0x51, 0xC0]);
                xmm0_val = Some(i);
            }
            SsaOp::Abs(a) => {
                load_into_xmm0(&mut code, a.0, xmm0_val);
                code.extend_from_slice(&[0x66, 0x0F, 0x54, 0xC4]);
                xmm0_val = Some(i);
            }
            SsaOp::Neg(a) => {
                load_into_xmm0(&mut code, a.0, xmm0_val);
                code.extend_from_slice(&[0x66, 0x0F, 0x57, 0xC5]);
                xmm0_val = Some(i);
            }
            SsaOp::IterAffine {
                count,
                init,
                scale,
                bias,
            } => {
                load_into_xmm0(&mut code, init.0, xmm0_val);
                emit_load_u64_to_xmm(&mut code, 1, scale.to_bits());
                emit_load_u64_to_xmm(&mut code, 2, bias.to_bits());
                code.push(0xB9);
                code.extend_from_slice(&count.to_le_bytes());

                let loop_start = code.len();
                if use_fma {
                    code.extend_from_slice(&[0xC4, 0xE2, 0xF1, 0xA9, 0xC2]);
                } else {
                    code.extend_from_slice(&[0xF2, 0x0F, 0x59, 0xC1]);
                    code.extend_from_slice(&[0xF2, 0x0F, 0x58, 0xC2]);
                }
                code.extend_from_slice(&[0x83, 0xE9, 0x01]);
                code.extend_from_slice(&[0x0F, 0x85]);
                let next_ip = code.len() + 4;
                let rel = (loop_start as isize - next_ip as isize) as i32;
                code.extend_from_slice(&rel.to_le_bytes());
                xmm0_val = Some(i);
            }
        }
        if let Some(dst_off) = slot_of[i] {
            emit_movsd_rsp_from_xmm(&mut code, dst_off, 0);
        }
    }

    load_into_xmm0(&mut code, func.return_val.0, xmm0_val);
    emit_add_rsp(&mut code, frame_i32);
    code.push(0xC3);
    verify_machine_code(TargetArch::X86_64, &code)?;
    Ok(code)
}

#[inline]
fn emit_sub_rsp(code: &mut Vec<u8>, frame: i32) {
    if frame <= 127 {
        code.extend_from_slice(&[0x48, 0x83, 0xEC, frame as u8]);
    } else {
        code.extend_from_slice(&[0x48, 0x81, 0xEC]);
        code.extend_from_slice(&frame.to_le_bytes());
    }
}

#[inline]
fn emit_add_rsp(code: &mut Vec<u8>, frame: i32) {
    if frame <= 127 {
        code.extend_from_slice(&[0x48, 0x83, 0xC4, frame as u8]);
    } else {
        code.extend_from_slice(&[0x48, 0x81, 0xC4]);
        code.extend_from_slice(&frame.to_le_bytes());
    }
}

#[inline]
fn emit_load_u64_to_xmm(code: &mut Vec<u8>, xmm: u8, bits: u64) {
    if bits == 0 {
        let r = xmm & 7;
        code.extend_from_slice(&[0x66, 0x0F, 0x57, 0xC0 | (r << 3) | r]);
        return;
    }
    code.extend_from_slice(&[0x48, 0xB8]);
    code.extend_from_slice(&bits.to_le_bytes());
    code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x6E, 0xC0 | ((xmm & 7) << 3)]);
}

#[inline]
fn emit_modrm_rsp(code: &mut Vec<u8>, reg: u8, disp: i32) {
    let r = (reg & 7) << 3;
    if disp == 0 {
        code.extend_from_slice(&[0x04 | r, 0x24]);
    } else if (0..=127).contains(&disp) {
        code.extend_from_slice(&[0x44 | r, 0x24, disp as u8]);
    } else {
        code.extend_from_slice(&[0x84 | r, 0x24]);
        code.extend_from_slice(&disp.to_le_bytes());
    }
}

#[inline]
fn emit_movsd_rr(code: &mut Vec<u8>, dst: u8, src: u8) {
    code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
}

#[inline]
fn emit_sse2_binop_rr(code: &mut Vec<u8>, opcode: u8, dst: u8, src: u8) {
    code.extend_from_slice(&[0xF2, 0x0F, opcode, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
}

#[inline]
fn emit_sse2_rip(code: &mut Vec<u8>, patches: &mut Vec<PatchRip>, prefix: u8, opcode: u8, reg: u8, ro_off: usize) {
    code.extend_from_slice(&[prefix, 0x0F, opcode, 0x05 | ((reg & 7) << 3)]);
    let disp_pos = code.len();
    code.extend_from_slice(&[0, 0, 0, 0]);
    patches.push(PatchRip {
        disp_pos,
        next_ip: code.len(),
        rodata_off: ro_off,
    });
}

#[inline]
fn emit_sse2_rsp_op(code: &mut Vec<u8>, opcode: u8, xmm: u8, disp: i32) {
    code.extend_from_slice(&[0xF2, 0x0F, opcode]);
    emit_modrm_rsp(code, xmm, disp);
}

#[inline]
fn emit_sse2_binop_mem(code: &mut Vec<u8>, opcode: u8, xmm: u8, disp: i32) {
    emit_sse2_rsp_op(code, opcode, xmm, disp);
}

#[inline]
fn emit_movsd_rsp_from_xmm(code: &mut Vec<u8>, disp: i32, xmm: u8) {
    emit_sse2_rsp_op(code, 0x11, xmm, disp);
}

#[inline]
fn emit_movsd_xmm_from_rsp(code: &mut Vec<u8>, xmm: u8, disp: i32) {
    emit_sse2_rsp_op(code, 0x10, xmm, disp);
}

// ---- AVX2 256-bit packed-f64 (`ymm0..ymm5`) helpers ----

#[inline]
fn emit_vmovupd_from_rcx(code: &mut Vec<u8>, dst: u8) {
    code.extend_from_slice(&[0xC5, 0xFD, 0x10, 0x01 | ((dst & 7) << 3)]);
}

#[inline]
fn emit_vbroadcastsd_r9(code: &mut Vec<u8>, dst: u8, disp8: u8) {
    // VBROADCASTSD ymm_dst, [r9 + disp8] : C4 C2 7D 19 (0x41 | dst<<3) disp8
    code.extend_from_slice(&[0xC4, 0xC2, 0x7D, 0x19, 0x41 | ((dst & 7) << 3), disp8]);
}

#[inline]
fn emit_vmovapd_rr(code: &mut Vec<u8>, dst: u8, src: u8) {
    code.extend_from_slice(&[0xC5, 0xFD, 0x28, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
}

#[inline]
fn emit_vmovapd_rsp_from_ymm(code: &mut Vec<u8>, disp: i32, src: u8) {
    code.extend_from_slice(&[0xC5, 0xFD, 0x29]);
    emit_modrm_rsp(code, src, disp);
}

#[inline]
fn emit_vmovapd_ymm_from_rsp(code: &mut Vec<u8>, dst: u8, disp: i32) {
    code.extend_from_slice(&[0xC5, 0xFD, 0x28]);
    emit_modrm_rsp(code, dst, disp);
}

#[inline]
fn emit_vmovapd_rip(code: &mut Vec<u8>, patches: &mut Vec<PatchRip>, dst: u8, ro_off: usize) {
    code.extend_from_slice(&[0xC5, 0xFD, 0x28, 0x05 | ((dst & 7) << 3)]);
    let disp_pos = code.len();
    code.extend_from_slice(&[0, 0, 0, 0]);
    patches.push(PatchRip {
        disp_pos,
        next_ip: code.len(),
        rodata_off: ro_off,
    });
}

#[inline]
fn emit_avx_pd_rr(code: &mut Vec<u8>, opcode: u8, dst: u8, src1: u8, src2: u8) {
    let vex1 = 0x80 | (((!src1) & 0x0F) << 3) | 0x04 | 0x01;
    code.extend_from_slice(&[0xC5, vex1, opcode, 0xC0 | ((dst & 7) << 3) | (src2 & 7)]);
}

#[inline]
fn emit_avx_pd_rsp(code: &mut Vec<u8>, opcode: u8, dst: u8, src1: u8, disp: i32) {
    let vex1 = 0x80 | (((!src1) & 0x0F) << 3) | 0x04 | 0x01;
    code.extend_from_slice(&[0xC5, vex1, opcode]);
    emit_modrm_rsp(code, dst, disp);
}

#[inline]
fn emit_avx_pd_rip(code: &mut Vec<u8>, patches: &mut Vec<PatchRip>, opcode: u8, dst: u8, src1: u8, ro_off: usize) {
    let vex1 = 0x80 | (((!src1) & 0x0F) << 3) | 0x04 | 0x01;
    code.extend_from_slice(&[0xC5, vex1, opcode, 0x05 | ((dst & 7) << 3)]);
    let disp_pos = code.len();
    code.extend_from_slice(&[0, 0, 0, 0]);
    patches.push(PatchRip {
        disp_pos,
        next_ip: code.len(),
        rodata_off: ro_off,
    });
}
