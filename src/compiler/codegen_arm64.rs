//! Native AArch64 (ARM64) AAPCS64 machine-code emitter for validated SSA IR.
//!
//! ABI Compliance:
//! - Incoming `f64` parameters 0..3 arrive in `D0..D3`; return `f64` is in `D0`.
//! - Uses caller-saved registers `D0..D3`, `X9..X11` and 16-byte aligned SP stack frame.
//! - Can be cross-generated and verified on x86_64 hosts, and natively executed on ARM64 hosts.

use crate::compiler::ir::{SsaFunction, SsaOp};
use crate::compiler::verifier::{verify_machine_code, verify_ssa, TargetArch};
use crate::error::{QResult, QmorphError};

pub fn emit_arm64(func: &SsaFunction) -> QResult<Vec<u8>> {
    verify_ssa(func)?;

    let param_base_slot = func.insts.len();
    let total_slots = func.insts.len() + 4;
    let frame_size = ((total_slots * 8) + 15) & !15;
    if frame_size > 4080 {
        return Err(QmorphError::JitRejected(
            "AArch64 immediate stack frame exceeds 4080 bytes".into(),
        ));
    }

    let mut insns: Vec<u32> = Vec::with_capacity(func.insts.len() * 8 + 16);

    // SUB SP, SP, #frame_size : 0xD10003FF | (imm12 << 10)
    insns.push(0xD100_03FF | ((frame_size as u32) << 10));

    let slot_off = |id: usize| -> u32 { (id * 8) as u32 };

    // Save D0..D3 into param slots: STR Dt, [SP, #imm] -> 0xFD0003E0 | ((imm/8) << 10) | rt
    for p in 0..func.num_params.min(4) {
        insns.push(arm64_str_d_sp(p as u32, slot_off(param_base_slot + p as usize)));
    }

    for (i, op) in func.insts.iter().enumerate() {
        let dst = slot_off(i);
        match *op {
            SsaOp::Param(p) => {
                insns.push(arm64_ldr_d_sp(0, slot_off(param_base_slot + p as usize)));
                insns.push(arm64_str_d_sp(0, dst));
            }
            SsaOp::Const(v) => {
                emit_mov_u64_to_d(&mut insns, 0, v.to_bits());
                insns.push(arm64_str_d_sp(0, dst));
            }
            SsaOp::Add(a, b) => {
                insns.push(arm64_ldr_d_sp(0, slot_off(a.0)));
                insns.push(arm64_ldr_d_sp(1, slot_off(b.0)));
                // FADD D0, D0, D1 : 0x1E612800
                insns.push(0x1E61_2800);
                insns.push(arm64_str_d_sp(0, dst));
            }
            SsaOp::Sub(a, b) => {
                insns.push(arm64_ldr_d_sp(0, slot_off(a.0)));
                insns.push(arm64_ldr_d_sp(1, slot_off(b.0)));
                // FSUB D0, D0, D1 : 0x1E613800
                insns.push(0x1E61_3800);
                insns.push(arm64_str_d_sp(0, dst));
            }
            SsaOp::Mul(a, b) => {
                insns.push(arm64_ldr_d_sp(0, slot_off(a.0)));
                insns.push(arm64_ldr_d_sp(1, slot_off(b.0)));
                // FMUL D0, D0, D1 : 0x1E610800
                insns.push(0x1E61_0800);
                insns.push(arm64_str_d_sp(0, dst));
            }
            SsaOp::Div(a, b) => {
                insns.push(arm64_ldr_d_sp(0, slot_off(a.0)));
                insns.push(arm64_ldr_d_sp(1, slot_off(b.0)));
                // FDIV D0, D0, D1 : 0x1E611800
                insns.push(0x1E61_1800);
                insns.push(arm64_str_d_sp(0, dst));
            }
            SsaOp::Fma(a, b, c) => {
                insns.push(arm64_ldr_d_sp(0, slot_off(a.0)));
                insns.push(arm64_ldr_d_sp(1, slot_off(b.0)));
                insns.push(arm64_ldr_d_sp(2, slot_off(c.0)));
                // FMADD D0, D0, D1, D2 : 0x1F410800 | (Ra=2 << 10)
                insns.push(0x1F41_0800 | (2 << 10));
                insns.push(arm64_str_d_sp(0, dst));
            }
            SsaOp::Min(a, b) => {
                insns.push(arm64_ldr_d_sp(0, slot_off(a.0)));
                insns.push(arm64_ldr_d_sp(1, slot_off(b.0)));
                // FMIN D0, D0, D1 : 0x1E615800
                insns.push(0x1E61_5800);
                insns.push(arm64_str_d_sp(0, dst));
            }
            SsaOp::Max(a, b) => {
                insns.push(arm64_ldr_d_sp(0, slot_off(a.0)));
                insns.push(arm64_ldr_d_sp(1, slot_off(b.0)));
                // FMAX D0, D0, D1 : 0x1E614800
                insns.push(0x1E61_4800);
                insns.push(arm64_str_d_sp(0, dst));
            }
            SsaOp::Abs(a) => {
                insns.push(arm64_ldr_d_sp(0, slot_off(a.0)));
                // FABS D0, D0 : 0x1E60C000
                insns.push(0x1E60_C000);
                insns.push(arm64_str_d_sp(0, dst));
            }
            SsaOp::Sqrt(a) => {
                insns.push(arm64_ldr_d_sp(0, slot_off(a.0)));
                // FSQRT D0, D0 : 0x1E61C000
                insns.push(0x1E61_C000);
                insns.push(arm64_str_d_sp(0, dst));
            }
            SsaOp::Neg(a) => {
                insns.push(arm64_ldr_d_sp(0, slot_off(a.0)));
                // FNEG D0, D0 : 0x1E614000
                insns.push(0x1E61_4000);
                insns.push(arm64_str_d_sp(0, dst));
            }
            SsaOp::IterAffine {
                count,
                init,
                scale,
                bias,
            } => {
                insns.push(arm64_ldr_d_sp(0, slot_off(init.0)));
                emit_mov_u64_to_d(&mut insns, 1, scale.to_bits());
                emit_mov_u64_to_d(&mut insns, 2, bias.to_bits());
                // Load count into W9 (MOVZ W9, #lo; MOVK W9, #hi, LSL #16)
                insns.push(0x5280_0009 | ((count & 0xFFFF) << 5));
                if count > 0xFFFF {
                    insns.push(0x72A0_0009 | (((count >> 16) & 0xFFFF) << 5));
                }
                // Loop body (3 instructions: FMUL, FADD, SUBS, CBNZ -3)
                insns.push(0x1E61_0800); // FMUL D0, D0, D1
                insns.push(0x1E62_2800); // FADD D0, D0, D2
                insns.push(0x7100_0529); // SUBS W9, W9, #1
                // B.NE -3 instructions: 0x54000001 | (((-3i32 as u32) & 0x7FFFF) << 5)
                let rel19 = ((-3i32) as u32) & 0x7FFFF;
                insns.push(0x5400_0001 | (rel19 << 5));
                insns.push(arm64_str_d_sp(0, dst));
            }
        }
    }

    // Load return into D0
    insns.push(arm64_ldr_d_sp(0, slot_off(func.return_val.0)));
    // ADD SP, SP, #frame_size : 0x910003FF | (imm12 << 10)
    insns.push(0x9100_03FF | ((frame_size as u32) << 10));
    // RET : 0xD65F03C0
    insns.push(0xD65F_03C0);

    let mut code = Vec::with_capacity(insns.len() * 4);
    for w in insns {
        code.extend_from_slice(&w.to_le_bytes());
    }
    verify_machine_code(TargetArch::AArch64, &code)?;
    Ok(code)
}

#[inline]
fn arm64_str_d_sp(rt: u32, byte_off: u32) -> u32 {
    0xFD00_03E0 | ((byte_off / 8) << 10) | (rt & 31)
}

#[inline]
fn arm64_ldr_d_sp(rt: u32, byte_off: u32) -> u32 {
    0xFD40_03E0 | ((byte_off / 8) << 10) | (rt & 31)
}

#[inline]
fn emit_mov_u64_to_d(insns: &mut Vec<u32>, dreg: u32, bits: u64) {
    // Load 64-bit constant into X9 using MOVZ + 3x MOVK, then FMOV Dd, X9
    let p0 = (bits & 0xFFFF) as u32;
    let p1 = ((bits >> 16) & 0xFFFF) as u32;
    let p2 = ((bits >> 32) & 0xFFFF) as u32;
    let p3 = ((bits >> 48) & 0xFFFF) as u32;
    insns.push(0xD280_0009 | (p0 << 5)); // MOVZ X9, #p0
    if p1 != 0 {
        insns.push(0xF2A0_0009 | (p1 << 5)); // MOVK X9, #p1, LSL #16
    }
    if p2 != 0 {
        insns.push(0xF2C0_0009 | (p2 << 5)); // MOVK X9, #p2, LSL #32
    }
    if p3 != 0 {
        insns.push(0xF2E0_0009 | (p3 << 5)); // MOVK X9, #p3, LSL #48
    }
    // FMOV Dd, X9 : 0x9E670120 | (dreg & 31)
    insns.push(0x9E67_0120 | (dreg & 31));
}
