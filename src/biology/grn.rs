//! Gene Regulatory Network (GRN): 8-gene bounded recurrent activation/suppression dynamics
//! derived from cellular DNA and modulated by local environmental fields.

use crate::error::{QResult, QmorphError};
use crate::quantum::QuantumReg128;
use crate::rng::DeterministicRng;
use serde::{Deserialize, Serialize};

pub const NUM_GENES: usize = 8;

/// Gene indices with defined biological roles:
/// 0: metabolic uptake drive
/// 1: enzyme secretion drive
/// 2: chemotaxis / thrust drive
/// 3: neighbor adhesion expression
/// 4: division readiness
/// 5: shear stress resistance
/// 6: horizontal plasmid transfer competence
/// 7: dormancy / energy conservation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneRegulatoryNetwork {
    pub weights: [[f32; NUM_GENES]; NUM_GENES],
    pub bias: [f32; NUM_GENES],
    pub expression: [f32; NUM_GENES],
}

impl GeneRegulatoryNetwork {
    /// Deterministically initialize GRN interaction weights from a 128-bit DNA register.
    pub fn from_dna(dna: QuantumReg128) -> Self {
        let mut weights = [[0.0f32; NUM_GENES]; NUM_GENES];
        let mut bias = [0.0f32; NUM_GENES];
        let mut expression = [0.5f32; NUM_GENES];

        for i in 0..NUM_GENES {
            for j in 0..NUM_GENES {
                let idx = (i * NUM_GENES + j) % 64;
                let base = dna.get_base(idx) as u8;
                // Map 2-bit DNA base {0,1,2,3} to regulatory interaction in [-0.6, +0.6]
                weights[i][j] = match base {
                    0 => -0.5,
                    1 => -0.15,
                    2 => 0.2,
                    _ => 0.55,
                };
            }
            // Self-stabilizing diagonal
            weights[i][i] = (weights[i][i] * 0.5).clamp(-0.4, 0.4);
            let b_bits = dna.get_base(i * 4) as u8;
            bias[i] = (b_bits as f32 - 1.5) * 0.25;
            expression[i] = sigmoid(bias[i]);
        }

        Self {
            weights,
            bias,
            expression,
        }
    }

    /// Update gene expression state using bounded sigmoid dynamics driven by local environment.
    pub fn update(
        &mut self,
        env_nutrient: f32,
        env_shear: f32,
        env_heat: f32,
        atp_norm: f32,
        dt: f32,
    ) {
        let rate = (dt * 2.0).clamp(0.01, 0.5);
        let env_input = [
            env_nutrient * 1.2 - atp_norm * 0.6, // 0: uptake stimulated by nutrient & low ATP
            env_nutrient * 0.4 + atp_norm * 0.4, // 1: enzyme secretion when energy available
            (1.0 - env_nutrient).max(0.0) * 0.8, // 2: thrust/foraging when nutrient low
            env_shear * 1.1 + atp_norm * 0.3,    // 3: adhesion rises under fluid shear
            (atp_norm - 0.6) * 1.5,              // 4: division readiness when ATP high
            env_shear * 0.9 + env_heat * 0.4,    // 5: stress resistance
            atp_norm * 0.5,                      // 6: plasmid transfer
            (0.4 - atp_norm).max(0.0) * 1.6,     // 7: dormancy under starvation
        ];

        let mut matvec = [0.0f32; NUM_GENES];
        #[cfg(target_arch = "x86_64")]
        if crate::science::simd::host_has_avx2_fma() {
            unsafe {
                crate::science::simd::grn_matvec8_avx2(&self.weights, &self.expression, &mut matvec);
            }
        } else {
            for i in 0..NUM_GENES {
                let mut acc = 0.0f32;
                for j in 0..NUM_GENES {
                    acc += self.weights[i][j] * self.expression[j];
                }
                matvec[i] = acc;
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        for i in 0..NUM_GENES {
            let mut acc = 0.0f32;
            for j in 0..NUM_GENES {
                acc += self.weights[i][j] * self.expression[j];
            }
            matvec[i] = acc;
        }

        let mut next = [0.0f32; NUM_GENES];
        for i in 0..NUM_GENES {
            let drive = self.bias[i] + env_input[i] + matvec[i];
            let target = sigmoid(drive);
            next[i] = (self.expression[i] + rate * (target - self.expression[i])).clamp(0.0, 1.0);
        }
        self.expression = next;
    }

    /// Apply a bounded regulatory patch (e.g. from C-ABI `qmorph_patch_dna` or Needle 3 `patch_dna`).
    pub fn patch_gene(&mut self, gene_idx: usize, delta: f32) -> QResult<()> {
        if gene_idx >= NUM_GENES || !delta.is_finite() {
            return Err(QmorphError::InvalidArgument(format!(
                "invalid gene patch index {} or delta {}",
                gene_idx, delta
            )));
        }
        let d = delta.clamp(-0.5, 0.5);
        self.bias[gene_idx] = (self.bias[gene_idx] + d).clamp(-2.5, 2.5);
        self.expression[gene_idx] = (self.expression[gene_idx] + 0.5 * d).clamp(0.0, 1.0);
        Ok(())
    }

    pub fn mutate(&mut self, rate: f64, rng: &mut DeterministicRng) {
        let p = rate.clamp(0.0, 0.5);
        for i in 0..NUM_GENES {
            if rng.next_bool(p) {
                let d = (rng.next_f32() - 0.5) * 0.3;
                self.bias[i] = (self.bias[i] + d).clamp(-2.5, 2.5);
            }
            for j in 0..NUM_GENES {
                if rng.next_bool(p * 0.5) {
                    let d = (rng.next_f32() - 0.5) * 0.25;
                    self.weights[i][j] = (self.weights[i][j] + d).clamp(-1.5, 1.5);
                }
            }
        }
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-12.0, 12.0)).exp())
}
