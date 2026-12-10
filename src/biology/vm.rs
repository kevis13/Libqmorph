//! Register-based Biological Virtual Machine (Bio-VM) with strict f64 ATP & mass accounting
//! and rich genome-encoded behavioral/metabolic/reproductive phenotypes.
//!
//! Required biological instructions:
//! - SENSE_GRADIENT
//! - METABOLIZE
//! - SECRETE_ENZYME
//! - BIND_NEIGHBOR
//! - THRUST
//! - DIVIDE
//!
//! STRICT CONSERVATION RULE:
//! Every instruction has explicit ATP cost and/or mass stoichiometry recorded in `EnergyLedger`.
//! No instruction may create ATP or secrete chemical mass without deducting the exact source resource.

use crate::biology::grn::{GeneRegulatoryNetwork, NUM_GENES};
use crate::quantum::QuantumReg128;
use crate::science::{FieldKind, PbdSystem, ScalarFieldGrid};
use serde::{Deserialize, Serialize};

pub const NUM_REGS: usize = 8;
pub const MAX_VM_STEPS_PER_TICK: usize = 24;
pub const MAX_PROGRAM_LEN: usize = 24;

// Explicit ATP accounting constants
pub const COST_BASAL_TICK: f32 = 0.008;
pub const COST_SENSE: f32 = 0.004;
pub const COST_SECRETE_BASE: f32 = 0.005;
pub const COST_SECRETE_PER_UNIT: f32 = 0.35;
pub const COST_BIND: f32 = 0.018;
pub const COST_THRUST_BASE: f32 = 0.004;
pub const COST_THRUST_PER_UNIT: f32 = 0.03;
pub const COST_DIVIDE_OVERHEAD: f32 = 0.25;
pub const COST_PREDATION_ATTACK: f32 = 0.015;
pub const PREDATION_TRANSFER_EFFICIENCY: f64 = 0.60;
pub const ATP_DIVIDE_THRESHOLD: f32 = 1.60;
pub const METABOLIC_ATP_PER_NUTRIENT: f32 = 2.0;
pub const METABOLIC_HEAT_PER_NUTRIENT: f32 = 0.15;
pub const REPRODUCTIVE_ISOLATION_BITS: u32 = 36;

/// Heritable phenotypic traits deterministically decoded from the 64-base (128-bit) DNA genome.
/// Enforces real physiological tradeoffs (e.g., high uptake/armor increases basal maintenance).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GenomeTraits {
    /// Behavioral archetype: 0=Forager, 1=Biofilm, 2=Enzymatic Symbiont, 3=Predator/Scavenger
    pub archetype: u8,
    /// Maximum nutrient extraction rate per tick [0.05..0.11]
    pub uptake_capacity: f32,
    /// Metabolic conversion efficiency multiplier [0.85..1.15] (strictly accounted in EnergyLedger)
    pub metabolic_efficiency: f32,
    /// Basal maintenance multiplier [0.75..1.35] (tradeoff for high uptake/shear armor)
    pub basal_multiplier: f32,
    /// Thermal niche optimum [0.15..1.15]
    pub optimal_heat: f32,
    /// Intrinsic shear tolerance [0.40..2.40]
    pub shear_tolerance: f32,
    /// Heritable maturation delay in ticks before cell can divide [8..36]
    pub maturity_age: u32,
    /// Heritable ATP division threshold [1.25..2.05] (r- vs K-selection life history)
    pub divide_threshold: f32,
    /// Fraction of post-overhead ATP allocated to daughter cell [0.40..0.55]
    pub daughter_investment: f32,
}

impl Default for GenomeTraits {
    fn default() -> Self {
        Self::from_dna(QuantumReg128::new(0))
    }
}

impl GenomeTraits {
    /// Decode 128-bit DNA register into physically bounded heritable traits.
    #[inline]
    pub fn from_dna(dna: QuantumReg128) -> Self {
        let b4 = dna.get_base(4) as u8;
        let b5 = dna.get_base(5) as u8;
        let b6 = dna.get_base(6) as u8;
        let b7 = dna.get_base(7) as u8;
        let b8 = dna.get_base(8) as u8;
        let b9 = dna.get_base(9) as u8;
        let b10 = dna.get_base(10) as u8;
        let b11 = dna.get_base(11) as u8;
        let b12 = dna.get_base(12) as u8;
        let b13 = dna.get_base(13) as u8;
        let b14 = dna.get_base(14) as u8;
        let b15 = dna.get_base(15) as u8;

        let archetype = (b4 ^ b5) & 0b11;
        let uptake_gene = ((b6 << 2) | b7) as f32 / 15.0; // [0..1]
        let eff_gene = ((b8 << 2) | b9) as f32 / 15.0;
        let heat_gene = ((b10 << 2) | b11) as f32 / 15.0;
        let shear_gene = ((b12 << 2) | b13) as f32 / 15.0;
        let repro_gene = ((b14 << 2) | b15) as f32 / 15.0;

        let uptake_capacity = 0.055 + 0.055 * uptake_gene;
        let metabolic_efficiency = 0.85 + 0.30 * eff_gene;
        // Real physiological tradeoff: higher uptake capacity and higher shear armor cost more basal ATP
        let basal_multiplier = (0.75 + 0.35 * uptake_gene + 0.25 * shear_gene).clamp(0.75, 1.35);
        let optimal_heat = 0.15 + 1.00 * heat_gene;
        let shear_tolerance = 0.45 + 1.95 * shear_gene;
        let maturity_age = 8 + ((repro_gene * 28.0) as u32);
        let divide_threshold = 1.25 + 0.80 * repro_gene;
        let daughter_investment = 0.40 + 0.15 * eff_gene;

        Self {
            archetype,
            uptake_capacity,
            metabolic_efficiency,
            basal_multiplier,
            optimal_heat,
            shear_tolerance,
            maturity_age,
            divide_threshold,
            daughter_investment,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum BioOp {
    LoadConst { dst: u8, val: f32 },
    LoadGene { dst: u8, gene: u8 },
    Add { dst: u8, a: u8, b: u8 },
    Mul { dst: u8, a: u8, b: u8 },
    CmpGtJump { a: u8, b: u8, target: u8 },
    /// Sample 3D PDE gradient of `field` into registers (rx, ry, rz).
    SenseGradient { field: u8, rx: u8, ry: u8, rz: u8 },
    /// Conservatively extract nutrient from PDE grid and convert to ATP + metabolic heat.
    Metabolize { rate_reg: u8 },
    /// Deduct ATP and deposit enzyme into local PDE grid voxel.
    SecreteEnzyme { amount_reg: u8 },
    /// Query spatial hash and form/strengthen PBD spring adhesion bond with nearest neighbor.
    BindNeighbor { max_dist_reg: u8, stiff_reg: u8 },
    /// Apply directed impulse to cell's PBD particle from registers (fx, fy, fz).
    Thrust { fx_reg: u8, fy_reg: u8, fz_reg: u8 },
    /// Request conservative cell division if energy & readiness conditions are met.
    Divide,
    Halt,
}

/// Exact f64 energy and mass conservation audit ledger across the population.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EnergyLedger {
    pub initial_atp: f64,
    pub atp_from_metabolism: f64,
    #[serde(default)]
    pub atp_from_predation: f64,
    pub atp_spent_basal: f64,
    pub atp_spent_sense: f64,
    pub atp_spent_secrete: f64,
    pub atp_spent_bind: f64,
    pub atp_spent_thrust: f64,
    pub atp_spent_divide: f64,
    #[serde(default)]
    pub atp_spent_predation: f64,
    #[serde(default)]
    pub atp_lost_predation_heat: f64,
    pub atp_lost_apoptosis: f64,
    pub total_nutrient_consumed: f64,
    pub total_enzyme_secreted: f64,
    pub total_heat_released: f64,
}

impl EnergyLedger {
    /// Expected total live ATP in population from exact conservation:
    /// initial + generated - all_spent - predation_heat - lost_to_apoptosis.
    /// Note: `atp_from_predation` is an internal transfer from prey to predator and is
    /// already conserved in the live pool; only attack cost and heat dissipation leave the pool.
    pub fn expected_live_atp(&self) -> f64 {
        self.initial_atp + self.atp_from_metabolism
            - (self.atp_spent_basal
                + self.atp_spent_sense
                + self.atp_spent_secrete
                + self.atp_spent_bind
                + self.atp_spent_thrust
                + self.atp_spent_divide
                + self.atp_spent_predation
                + self.atp_lost_predation_heat
                + self.atp_lost_apoptosis)
    }
}

/// Decode cellular DNA into a fixed-capacity stack-inline bytecode program (zero heap allocation).
/// Archetype bits produce genuinely distinct control-flow and behavioral strategies.
pub fn decode_dna_program_inline(dna: QuantumReg128) -> ([BioOp; MAX_PROGRAM_LEN], u8) {
    let traits = GenomeTraits::from_dna(dna);
    let thrust_scale = 0.25 + 0.15 * (dna.get_base(0) as u8 as f32);
    let bind_radius = 0.75 + 0.20 * (dna.get_base(1) as u8 as f32);
    let secrete_scale = 0.03 + 0.02 * (dna.get_base(2) as u8 as f32);
    let sense_field = match traits.archetype {
        0 => 0u8,                                // Forager: strictly tracks Nutrient gradient
        1 => (dna.get_base(3) as u8) % 2,        // Biofilm: Nutrient or Enzyme
        2 => 1u8,                                // Symbiont: tracks Enzyme / mutualist zones
        _ => if (dna.get_base(3) as u8) & 1 == 0 { 0 } else { 3 }, // Predator/Scavenger: Nutrient or ChemicalV
    };

    let mut prog = [BioOp::Halt; MAX_PROGRAM_LEN];
    match traits.archetype {
        0 => {
            // Archetype 0: Chemotactic Forager — prioritizes sensing & strong nutrient-seeking thrust,
            // skips costly binding when dormancy G7 is high.
            let ops = [
                BioOp::LoadGene { dst: 0, gene: 0 },
                BioOp::Metabolize { rate_reg: 0 },
                BioOp::SenseGradient { field: sense_field, rx: 1, ry: 2, rz: 3 },
                BioOp::LoadGene { dst: 4, gene: 2 },
                BioOp::LoadConst { dst: 5, val: thrust_scale * 1.4 },
                BioOp::Mul { dst: 4, a: 4, b: 5 },
                BioOp::Mul { dst: 1, a: 1, b: 4 },
                BioOp::Mul { dst: 2, a: 2, b: 4 },
                BioOp::Mul { dst: 3, a: 3, b: 4 },
                BioOp::Thrust { fx_reg: 1, fy_reg: 2, fz_reg: 3 },
                BioOp::LoadGene { dst: 6, gene: 7 },
                BioOp::LoadConst { dst: 7, val: 0.65 },
                BioOp::CmpGtJump { a: 6, b: 7, target: 16 },
                BioOp::LoadConst { dst: 6, val: bind_radius * 0.8 },
                BioOp::LoadGene { dst: 7, gene: 3 },
                BioOp::BindNeighbor { max_dist_reg: 6, stiff_reg: 7 },
                BioOp::Divide,
                BioOp::Halt,
            ];
            prog[..ops.len()].copy_from_slice(&ops);
            (prog, ops.len() as u8)
        }
        1 => {
            // Archetype 1: Biofilm Builder — prioritizes neighbor adhesion & cooperative enzyme mat,
            // minimal energy wasted on motility.
            let ops = [
                BioOp::LoadGene { dst: 0, gene: 0 },
                BioOp::Metabolize { rate_reg: 0 },
                BioOp::LoadConst { dst: 6, val: bind_radius * 1.15 },
                BioOp::LoadGene { dst: 7, gene: 3 },
                BioOp::BindNeighbor { max_dist_reg: 6, stiff_reg: 7 },
                BioOp::LoadGene { dst: 5, gene: 1 },
                BioOp::LoadConst { dst: 6, val: secrete_scale * 1.1 },
                BioOp::Mul { dst: 5, a: 5, b: 6 },
                BioOp::SecreteEnzyme { amount_reg: 5 },
                BioOp::SenseGradient { field: sense_field, rx: 1, ry: 2, rz: 3 },
                BioOp::LoadConst { dst: 4, val: thrust_scale * 0.45 },
                BioOp::Mul { dst: 1, a: 1, b: 4 },
                BioOp::Mul { dst: 2, a: 2, b: 4 },
                BioOp::Mul { dst: 3, a: 3, b: 4 },
                BioOp::Thrust { fx_reg: 1, fy_reg: 2, fz_reg: 3 },
                BioOp::Divide,
                BioOp::Halt,
            ];
            prog[..ops.len()].copy_from_slice(&ops);
            (prog, ops.len() as u8)
        }
        2 => {
            // Archetype 2: Enzymatic Symbiont — secretes digestive enzyme to boost local nutrient uptake
            // and binds with cooperating neighbors.
            let ops = [
                BioOp::LoadGene { dst: 5, gene: 1 },
                BioOp::LoadConst { dst: 6, val: secrete_scale * 1.45 },
                BioOp::Mul { dst: 5, a: 5, b: 6 },
                BioOp::SecreteEnzyme { amount_reg: 5 },
                BioOp::LoadGene { dst: 0, gene: 0 },
                BioOp::Metabolize { rate_reg: 0 },
                BioOp::SenseGradient { field: sense_field, rx: 1, ry: 2, rz: 3 },
                BioOp::LoadGene { dst: 4, gene: 2 },
                BioOp::LoadConst { dst: 5, val: thrust_scale * 0.85 },
                BioOp::Mul { dst: 4, a: 4, b: 5 },
                BioOp::Mul { dst: 1, a: 1, b: 4 },
                BioOp::Mul { dst: 2, a: 2, b: 4 },
                BioOp::Mul { dst: 3, a: 3, b: 4 },
                BioOp::Thrust { fx_reg: 1, fy_reg: 2, fz_reg: 3 },
                BioOp::LoadConst { dst: 6, val: bind_radius },
                BioOp::LoadGene { dst: 7, gene: 3 },
                BioOp::BindNeighbor { max_dist_reg: 6, stiff_reg: 7 },
                BioOp::Divide,
                BioOp::Halt,
            ];
            prog[..ops.len()].copy_from_slice(&ops);
            (prog, ops.len() as u8)
        }
        _ => {
            // Archetype 3: Opportunistic Predator / Scavenger — agile motile hunter with conditional secretion
            let ops = [
                BioOp::LoadGene { dst: 0, gene: 0 },
                BioOp::Metabolize { rate_reg: 0 },
                BioOp::SenseGradient { field: sense_field, rx: 1, ry: 2, rz: 3 },
                BioOp::LoadGene { dst: 4, gene: 2 },
                BioOp::LoadConst { dst: 5, val: thrust_scale * 1.25 },
                BioOp::Mul { dst: 4, a: 4, b: 5 },
                BioOp::Mul { dst: 1, a: 1, b: 4 },
                BioOp::Mul { dst: 2, a: 2, b: 4 },
                BioOp::Mul { dst: 3, a: 3, b: 4 },
                BioOp::Thrust { fx_reg: 1, fy_reg: 2, fz_reg: 3 },
                BioOp::LoadConst { dst: 6, val: bind_radius * 0.9 },
                BioOp::LoadGene { dst: 7, gene: 3 },
                BioOp::BindNeighbor { max_dist_reg: 6, stiff_reg: 7 },
                BioOp::Divide,
                BioOp::Halt,
            ];
            prog[..ops.len()].copy_from_slice(&ops);
            (prog, ops.len() as u8)
        }
    }
}

/// Standard biologically viable bytecode program template decoded/modulated by a cell's DNA.
pub fn decode_dna_program(dna: QuantumReg128) -> Vec<BioOp> {
    let (prog, len) = decode_dna_program_inline(dna);
    prog[..len as usize].to_vec()
}

pub struct VmExecOutcome {
    pub wants_divide: bool,
    pub did_bind: bool,
    pub instructions_executed: u32,
}

/// Execute a cell's Bio-VM program for one tick with strict ATP & mass accounting (`f32` public API).
#[allow(clippy::too_many_arguments)]
pub fn execute_cell_vm(
    cell_idx: usize,
    program: &[BioOp],
    regs: &mut [f32; NUM_REGS],
    grn: &GeneRegulatoryNetwork,
    atp: &mut f32,
    adhesion_strength: &mut f32,
    fields: &mut ScalarFieldGrid,
    pbd: &mut PbdSystem,
    ledger: &mut EnergyLedger,
) -> VmExecOutcome {
    let mut atp_f64 = *atp as f64;
    let outcome = execute_cell_vm_f64(
        cell_idx,
        program,
        regs,
        grn,
        &mut atp_f64,
        adhesion_strength,
        0.08,
        1.0,
        ATP_DIVIDE_THRESHOLD,
        None,
        fields,
        pbd,
        ledger,
    );
    *atp = atp_f64 as f32;
    outcome
}

/// Exact `f64` Bio-VM execution kernel eliminating `f32` energy accumulation drift over long horizons.
/// Optionally accepts a precomputed nearest neighbor `(idx, dist)` from a parallel spatial query pass.
#[allow(clippy::too_many_arguments)]
pub fn execute_cell_vm_f64(
    cell_idx: usize,
    program: &[BioOp],
    regs: &mut [f32; NUM_REGS],
    grn: &GeneRegulatoryNetwork,
    atp: &mut f64,
    adhesion_strength: &mut f32,
    uptake_capacity: f32,
    metabolic_efficiency: f32,
    divide_threshold: f32,
    precomputed_neighbor: Option<(usize, f32)>,
    fields: &mut ScalarFieldGrid,
    pbd: &mut PbdSystem,
    ledger: &mut EnergyLedger,
) -> VmExecOutcome {
    let mut pc = 0usize;
    let mut steps = 0usize;
    let mut wants_divide = false;
    let mut did_bind = false;

    let px = pbd.x[cell_idx];
    let py = pbd.y[cell_idx];
    let pz = pbd.z[cell_idx];

    while pc < program.len() && steps < MAX_VM_STEPS_PER_TICK {
        let op = program[pc];
        pc += 1;
        steps += 1;

        match op {
            BioOp::LoadConst { dst, val } => {
                regs[(dst as usize) % NUM_REGS] = val;
            }
            BioOp::LoadGene { dst, gene } => {
                regs[(dst as usize) % NUM_REGS] = grn.expression[(gene as usize) % NUM_GENES];
            }
            BioOp::Add { dst, a, b } => {
                let va = regs[(a as usize) % NUM_REGS];
                let vb = regs[(b as usize) % NUM_REGS];
                regs[(dst as usize) % NUM_REGS] = (va + vb).clamp(-100.0, 100.0);
            }
            BioOp::Mul { dst, a, b } => {
                let va = regs[(a as usize) % NUM_REGS];
                let vb = regs[(b as usize) % NUM_REGS];
                regs[(dst as usize) % NUM_REGS] = (va * vb).clamp(-100.0, 100.0);
            }
            BioOp::CmpGtJump { a, b, target } => {
                if regs[(a as usize) % NUM_REGS] > regs[(b as usize) % NUM_REGS]
                    && (target as usize) < program.len()
                {
                    pc = target as usize;
                }
            }
            BioOp::SenseGradient { field, rx, ry, rz } => {
                let cost = COST_SENSE as f64;
                if *atp >= cost {
                    *atp -= cost;
                    ledger.atp_spent_sense += cost;
                    let kind = match field % 4 {
                        0 => FieldKind::Nutrient,
                        1 => FieldKind::Enzyme,
                        2 => FieldKind::Heat,
                        _ => FieldKind::ChemicalV,
                    };
                    let g = fields.sample_gradient(kind, px, py, pz);
                    regs[(rx as usize) % NUM_REGS] = g[0];
                    regs[(ry as usize) % NUM_REGS] = g[1];
                    regs[(rz as usize) % NUM_REGS] = g[2];
                }
            }
            BioOp::Metabolize { rate_reg } => {
                let rate = regs[(rate_reg as usize) % NUM_REGS].clamp(0.0, 1.0);
                // Dormancy G7 reduces active uptake slightly; local enzyme catalyzes faster nutrient extraction
                let local_enz = fields.sample_trilinear(FieldKind::Enzyme, px, py, pz).clamp(0.0, 1.0);
                let enzyme_catalysis = 1.0 + 0.35 * local_enz;
                let requested = uptake_capacity * rate * enzyme_catalysis;
                if requested > 0.0 {
                    let extracted = fields.extract_conservative(FieldKind::Nutrient, px, py, pz, requested);
                    if extracted > 0.0 {
                        let gained_atp = (extracted as f64)
                            * (METABOLIC_ATP_PER_NUTRIENT as f64)
                            * (metabolic_efficiency as f64);
                        let heat_out = extracted * METABOLIC_HEAT_PER_NUTRIENT;
                        *atp += gained_atp;
                        fields.add_voxel_conservative(FieldKind::Heat, px, py, pz, heat_out);
                        ledger.total_nutrient_consumed += extracted as f64;
                        ledger.atp_from_metabolism += gained_atp;
                        ledger.total_heat_released += heat_out as f64;
                    }
                }
            }
            BioOp::SecreteEnzyme { amount_reg } => {
                let amount = regs[(amount_reg as usize) % NUM_REGS].clamp(0.0, 0.2);
                let cost = (COST_SECRETE_BASE + amount * COST_SECRETE_PER_UNIT) as f64;
                if amount > 1e-5 && *atp >= cost {
                    *atp -= cost;
                    ledger.atp_spent_secrete += cost;
                    fields.add_voxel_conservative(FieldKind::Enzyme, px, py, pz, amount);
                    ledger.total_enzyme_secreted += amount as f64;
                }
            }
            BioOp::BindNeighbor {
                max_dist_reg,
                stiff_reg,
            } => {
                let max_d = regs[(max_dist_reg as usize) % NUM_REGS].clamp(0.2, 2.5);
                let stiff = regs[(stiff_reg as usize) % NUM_REGS].clamp(0.05, 0.9);
                let cost = COST_BIND as f64;
                if *atp >= cost && stiff > 0.15 {
                    let nearest = match precomputed_neighbor {
                        Some((nb, d)) if d <= max_d && nb != cell_idx && nb < pbd.count => Some((nb, d)),
                        Some(_) => None,
                        None => pbd.spatial_hash.query_nearest_neighbor(
                            px, py, pz, max_d, cell_idx, &pbd.x, &pbd.y, &pbd.z,
                        ),
                    };
                    if let Some((nb, dist)) = nearest {
                        *atp -= cost;
                        ledger.atp_spent_bind += cost;
                        let rest = dist.max(pbd.radius[cell_idx] + pbd.radius[nb]);
                        pbd.add_or_strengthen_bond(cell_idx, nb, rest, stiff);
                        *adhesion_strength = (*adhesion_strength + 0.15 * stiff).min(1.0);
                        did_bind = true;
                    }
                }
            }
            BioOp::Thrust {
                fx_reg,
                fy_reg,
                fz_reg,
            } => {
                let fx = regs[(fx_reg as usize) % NUM_REGS].clamp(-2.0, 2.0);
                let fy = regs[(fy_reg as usize) % NUM_REGS].clamp(-2.0, 2.0);
                let fz = regs[(fz_reg as usize) % NUM_REGS].clamp(-2.0, 2.0);
                let mag = (fx * fx + fy * fy + fz * fz).sqrt();
                let cost = (COST_THRUST_BASE + COST_THRUST_PER_UNIT * mag) as f64;
                if mag > 1e-4 && *atp >= cost {
                    *atp -= cost;
                    ledger.atp_spent_thrust += cost;
                    let w = pbd.inv_mass[cell_idx];
                    pbd.vx[cell_idx] += fx * w * 0.25;
                    pbd.vy[cell_idx] += fy * w * 0.25;
                    pbd.vz[cell_idx] += fz * w * 0.25;
                }
            }
            BioOp::Divide => {
                if *atp >= divide_threshold as f64 && grn.expression[4] >= 0.35 {
                    wants_divide = true;
                }
            }
            BioOp::Halt => break,
        }
    }

    VmExecOutcome {
        wants_divide,
        did_bind,
        instructions_executed: steps as u32,
    }
}
