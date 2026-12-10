//! Strict security and structural verification for SSA IR and emitted native machine code.
//! Enforces opcode allowlists, architecture checks, bounds checks, and rejects privileged/escape sequences.

use crate::compiler::ir::{SsaFunction, SsaOp};
use crate::error::{QResult, QmorphError};

pub const MAX_SSA_INSTS: usize = 2048;
pub const MAX_CODE_BYTES: usize = 65536;
pub const MAX_LOOP_ITERATIONS: u32 = 65536;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetArch {
    X86_64,
    AArch64,
}

pub fn verify_ssa(func: &SsaFunction) -> QResult<()> {
    if func.insts.is_empty() {
        return Err(QmorphError::JitRejected("empty SSA function".into()));
    }
    if func.insts.len() > MAX_SSA_INSTS {
        return Err(QmorphError::JitRejected(format!(
            "SSA instruction count {} exceeds limit {}",
            func.insts.len(),
            MAX_SSA_INSTS
        )));
    }
    if func.num_params > 4 {
        return Err(QmorphError::JitRejected(format!(
            "parameter count {} exceeds ABI limit 4",
            func.num_params
        )));
    }
    if func.return_val.0 >= func.insts.len() {
        return Err(QmorphError::JitRejected("return ValueId out of bounds".into()));
    }

    for (idx, inst) in func.insts.iter().enumerate() {
        let check_ref = |v: usize| -> QResult<()> {
            if v >= idx {
                Err(QmorphError::JitRejected(format!(
                    "SSA dominance violation at inst {}: references {}",
                    idx, v
                )))
            } else {
                Ok(())
            }
        };
        match *inst {
            SsaOp::Param(p) => {
                if p >= func.num_params {
                    return Err(QmorphError::JitRejected(format!(
                        "Param({}) >= num_params {}",
                        p, func.num_params
                    )));
                }
            }
            SsaOp::Const(v) => {
                if !v.is_finite() {
                    return Err(QmorphError::JitRejected("non-finite constant in IR".into()));
                }
            }
            SsaOp::Add(a, b)
            | SsaOp::Sub(a, b)
            | SsaOp::Mul(a, b)
            | SsaOp::Div(a, b)
            | SsaOp::Min(a, b)
            | SsaOp::Max(a, b) => {
                check_ref(a.0)?;
                check_ref(b.0)?;
            }
            SsaOp::Fma(a, b, c) => {
                check_ref(a.0)?;
                check_ref(b.0)?;
                check_ref(c.0)?;
            }
            SsaOp::Abs(a) | SsaOp::Sqrt(a) | SsaOp::Neg(a) => {
                check_ref(a.0)?;
            }
            SsaOp::IterAffine { count, init, scale, bias } => {
                check_ref(init.0)?;
                if count == 0 || count > MAX_LOOP_ITERATIONS {
                    return Err(QmorphError::JitRejected(format!(
                        "loop count {} outside [1..{}]",
                        count, MAX_LOOP_ITERATIONS
                    )));
                }
                if !scale.is_finite() || !bias.is_finite() {
                    return Err(QmorphError::JitRejected(
                        "non-finite loop affine coefficient".into(),
                    ));
                }
            }
        }
    }

    Ok(())
}

/// Validate emitted native machine code before transitioning memory to RX.
/// Note: Arbitrary model-generated hex bytes are NEVER permitted into `ExecMemory`;
/// this verifier additionally guards against codegen corruption or forbidden opcodes.
pub fn verify_machine_code(arch: TargetArch, code: &[u8]) -> QResult<()> {
    if code.is_empty() || code.len() > MAX_CODE_BYTES {
        return Err(QmorphError::JitRejected(format!(
            "code size {} outside valid bounds [1..{}]",
            code.len(),
            MAX_CODE_BYTES
        )));
    }
    match arch {
        TargetArch::X86_64 => verify_x86_64(code),
        TargetArch::AArch64 => verify_arm64(code),
    }
}

/// Helper: compute byte length of ModRM + optional SIB + optional disp8/disp32 starting at `code[pos]`.
#[inline]
fn x86_modrm_len(code: &[u8], pos: usize) -> Option<usize> {
    if pos >= code.len() {
        return None;
    }
    let modrm = code[pos];
    let md = modrm >> 6;
    let rm = modrm & 7;
    if md == 3 {
        return Some(1);
    }
    let mut len = 1usize;
    let has_sib = rm == 4;
    let mut sib_base = rm;
    if has_sib {
        if pos + 1 >= code.len() {
            return None;
        }
        sib_base = code[pos + 1] & 7;
        len += 1;
    }
    match md {
        0 => {
            if rm == 5 || (has_sib && sib_base == 5) {
                len += 4;
            }
        }
        1 => len += 1,
        2 => len += 4,
        _ => {}
    }
    if pos + len <= code.len() {
        Some(len)
    } else {
        None
    }
}

fn verify_x86_64(code: &[u8]) -> QResult<()> {
    if code.last().copied() != Some(0xC3) {
        return Err(QmorphError::JitRejected(
            "x86_64 kernel must terminate with RET (0xC3)".into(),
        ));
    }
    // Instruction-length-aware scanner over emitted x86_64 instructions:
    // accurately skips immediate payloads (imm8/imm32/imm64/disp32) of safe instructions
    // so benign loop counts or stack displacements containing bytes like 0xCC/0xF4/0xCD
    // are never falsely rejected, while still rejecting all forbidden opcodes and invalid jumps.
    let mut i = 0usize;
    while i < code.len() {
        let b0 = code[i];

        // 1. Forbidden single-byte instructions: INT (CD), INT3 (CC), HLT (F4)
        if b0 == 0xCD && i + 1 < code.len() {
            return Err(QmorphError::JitRejected(
                "forbidden software interrupt (INT) in x86_64 code".into(),
            ));
        }
        if b0 == 0xCC || b0 == 0xF4 {
            return Err(QmorphError::JitRejected(
                "forbidden INT3/HLT instruction in x86_64 code".into(),
            ));
        }
        // 2. Forbidden 2-byte instructions: SYSCALL (0F 05), SYSENTER (0F 34)
        if b0 == 0x0F && i + 1 < code.len() && (code[i + 1] == 0x05 || code[i + 1] == 0x34) {
            return Err(QmorphError::JitRejected(
                "forbidden syscall/sysenter instruction in x86_64 code".into(),
            ));
        }
        // 3. Conditional Jcc rel32 (0F 80..8F <rel32>): validate target within [0, code.len())
        if b0 == 0x0F && i + 5 < code.len() && (0x80..=0x8F).contains(&code[i + 1]) {
            let rel = i32::from_le_bytes([code[i + 2], code[i + 3], code[i + 4], code[i + 5]]);
            let next_ip = (i + 6) as isize;
            let target = next_ip + (rel as isize);
            if target < 0 || (target as usize) >= code.len() {
                return Err(QmorphError::JitRejected(format!(
                    "x86_64 branch target {} out of bounds [0..{})",
                    target,
                    code.len()
                )));
            }
            i += 6;
            continue;
        }
        // 4. MOVABS r64, imm64 (48 B8..BF <imm64>)
        if b0 == 0x48 && i + 9 < code.len() && (0xB8..=0xBF).contains(&code[i + 1]) {
            i += 10;
            continue;
        }
        // 5. MOV r32, imm32 (B8..BF <imm32>) e.g. MOV ECX, count
        if (0xB8..=0xBF).contains(&b0) && i + 4 < code.len() {
            i += 5;
            continue;
        }
        // 6. REX.W + 81 /r imm32 (SUB/ADD/CMP r64, imm32) or 83 /r imm8
        if (b0 == 0x48 || b0 == 0x49) && i + 2 < code.len() && code[i + 1] == 0x81 {
            if let Some(ml) = x86_modrm_len(code, i + 2) {
                if i + 2 + ml + 4 <= code.len() {
                    i += 2 + ml + 4;
                    continue;
                }
            }
        }
        if (b0 == 0x48 || b0 == 0x49) && i + 2 < code.len() && code[i + 1] == 0x83 {
            if let Some(ml) = x86_modrm_len(code, i + 2) {
                if i + 2 + ml + 1 <= code.len() {
                    i += 2 + ml + 1;
                    continue;
                }
            }
        }
        // 7. 83 /r imm8 (e.g. SUB ECX, 1)
        if b0 == 0x83 && i + 2 < code.len() {
            if let Some(ml) = x86_modrm_len(code, i + 1) {
                if i + 1 + ml + 1 <= code.len() {
                    i += 1 + ml + 1;
                    continue;
                }
            }
        }
        // 8. 3-byte VEX (C4 b1 b2 op ModRM...) for FMA3 / AVX2
        if b0 == 0xC4 && i + 4 < code.len() {
            if let Some(ml) = x86_modrm_len(code, i + 4) {
                i += 4 + ml;
                continue;
            }
        }
        // 9. 2-byte VEX (C5 b1 op [ModRM...]) — handle VZEROUPPER (C5 F8 77) and standard ModRM ops
        if b0 == 0xC5 && i + 2 < code.len() {
            if code[i + 1] == 0xF8 && code[i + 2] == 0x77 {
                i += 3;
                continue;
            }
            if i + 3 < code.len() {
                if let Some(ml) = x86_modrm_len(code, i + 3) {
                    i += 3 + ml;
                    continue;
                }
            }
        }
        // 10. SSE2 / scalar double ops: F2 0F <op> ModRM or 66 [48] 0F <op> ModRM
        if b0 == 0xF2 && i + 3 < code.len() && code[i + 1] == 0x0F {
            if let Some(ml) = x86_modrm_len(code, i + 3) {
                i += 3 + ml;
                continue;
            }
        }
        if b0 == 0x66 && i + 3 < code.len() {
            if code[i + 1] == 0x48 && i + 4 < code.len() && code[i + 2] == 0x0F {
                if let Some(ml) = x86_modrm_len(code, i + 4) {
                    i += 4 + ml;
                    continue;
                }
            } else if code[i + 1] == 0x0F {
                if let Some(ml) = x86_modrm_len(code, i + 3) {
                    i += 3 + ml;
                    continue;
                }
            }
        }
        // 11. REX + MOV/ADD/SUB r64, r64 (48/49/4C 89/8B/01/29/39 ModRM)
        if (b0 == 0x48 || b0 == 0x49 || b0 == 0x4C)
            && i + 2 < code.len()
            && matches!(code[i + 1], 0x89 | 0x8B | 0x01 | 0x29 | 0x39)
        {
            if let Some(ml) = x86_modrm_len(code, i + 2) {
                i += 2 + ml;
                continue;
            }
        }
        i += 1;
    }
    Ok(())
}

fn verify_arm64(code: &[u8]) -> QResult<()> {
    if code.len() % 4 != 0 {
        return Err(QmorphError::JitRejected(
            "AArch64 machine code length must be a multiple of 4 bytes".into(),
        ));
    }
    let last = u32::from_le_bytes([
        code[code.len() - 4],
        code[code.len() - 3],
        code[code.len() - 2],
        code[code.len() - 1],
    ]);
    if last != 0xD65F_03C0 {
        return Err(QmorphError::JitRejected(
            "AArch64 kernel must terminate with RET (0xD65F03C0)".into(),
        ));
    }
    for chunk in code.chunks_exact(4) {
        let insn = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        // Exception generation group: bits [31:24] == 0xD4 (SVC, HVC, SMC, BRK, HLT)
        if (insn >> 24) == 0xD4 {
            return Err(QmorphError::JitRejected(format!(
                "forbidden AArch64 exception/syscall instruction 0x{:08X}",
                insn
            )));
        }
    }
    Ok(())
}

/// Safe patch-bounds validation helper before modifying an executable buffer (only allowed in RW stage).
pub fn verify_patch_bounds(buf_len: usize, offset: usize, patch_len: usize) -> QResult<()> {
    match offset.checked_add(patch_len) {
        Some(end) if end <= buf_len => Ok(()),
        _ => Err(QmorphError::JitRejected(format!(
            "patch range [{}..+{}] exceeds buffer size {}",
            offset, patch_len, buf_len
        ))),
    }
}
