//! Evolutionary cellular population manager with exact f64 ATP conservation,
//! heritable genome phenotypes, reproductive isolation, speciation clustering,
//! and Rayon-parallel deterministic sensing/GRN/neighbor passes.

use crate::biology::grn::GeneRegulatoryNetwork;
use crate::biology::vm::{
    decode_dna_program_inline, execute_cell_vm_f64, BioOp, EnergyLedger, GenomeTraits,
    COST_BASAL_TICK, COST_DIVIDE_OVERHEAD, COST_PREDATION_ATTACK, MAX_PROGRAM_LEN, NUM_REGS,
    PREDATION_TRANSFER_EFFICIENCY, REPRODUCTIVE_ISOLATION_BITS,
};
use crate::error::QResult;
use crate::quantum::QuantumReg128;
use crate::rng::DeterministicRng;
use crate::science::{FieldKind, FluidGrid3D, PbdSystem, ScalarFieldGrid};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

fn default_health() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Cell {
    pub dna: QuantumReg128,
    pub program: [BioOp; MAX_PROGRAM_LEN],
    pub prog_len: u8,
    pub regs: [f32; NUM_REGS],
    pub grn: GeneRegulatoryNetwork,
    pub atp: f32,
    #[serde(default)]
    pub atp_exact: f64,
    pub adhesion_strength: f32,
    pub age: u32,
    #[serde(default = "default_health")]
    pub health: f32,
    #[serde(default)]
    pub lineage_id: u32,
    #[serde(default)]
    pub generation: u32,
    #[serde(default)]
    pub traits: GenomeTraits,
}

impl Cell {
    pub fn new(dna: QuantumReg128, initial_atp: f32) -> Self {
        let grn = GeneRegulatoryNetwork::from_dna(dna);
        let (program, prog_len) = decode_dna_program_inline(dna);
        let traits = GenomeTraits::from_dna(dna);
        Self {
            dna,
            program,
            prog_len,
            regs: [0.0; NUM_REGS],
            grn,
            atp: initial_atp,
            atp_exact: initial_atp as f64,
            adhesion_strength: 0.1,
            age: 0,
            health: 1.0,
            lineage_id: 0,
            generation: 0,
            traits,
        }
    }

    /// Synchronize exact f64 ATP if an external caller directly mutated `self.atp`.
    #[inline]
    pub fn sync_atp_exact(&mut self) {
        if (self.atp_exact as f32).to_bits() != self.atp.to_bits() {
            self.atp_exact = self.atp as f64;
        }
    }

    #[inline]
    pub fn effective_atp_f64(&self) -> f64 {
        if (self.atp_exact as f32).to_bits() != self.atp.to_bits() {
            self.atp as f64
        } else {
            self.atp_exact
        }
    }
}

/// Quantitative population-genetics and speciation report.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SpeciationReport {
    pub population: usize,
    pub sample_size: usize,
    pub species_count: usize,
    pub effective_species_shannon: f64,
    pub mean_pairwise_distance: f64,
    pub mean_intra_species_distance: f64,
    pub mean_inter_species_distance: f64,
    /// Wright's fixation index F_ST = 1 - H_within / H_total in [0, 1].
    pub fst_fixation_index: f64,
    /// Fraction of cross-species pairs exceeding reproductive isolation threshold.
    pub reproductive_isolation_ratio: f64,
    pub max_generation: u32,
    pub distinct_lineages: usize,
    pub archetype_counts: [usize; 4],
    pub trait_std_heat: f64,
    pub trait_std_shear: f64,
    pub trait_std_divide_thresh: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BioPopulation {
    pub cells: Vec<Cell>,
    pub max_population: usize,
    pub ledger: EnergyLedger,
    pub total_divisions: u32,
    pub total_deaths: u32,
    pub total_plasmid_transfers: u32,
    #[serde(default)]
    pub total_predation_events: u32,
    #[serde(default)]
    pub total_blocked_recombinations: u32,
    #[serde(skip)]
    divide_scratch: Vec<usize>,
    #[serde(skip)]
    neighbor_scratch: Vec<Option<(usize, f32)>>,
    #[serde(skip)]
    env_scratch: Vec<(f32, f32, f32)>,
}

const PARALLEL_CELL_THRESHOLD: usize = 512;

impl BioPopulation {
    pub fn new(
        initial_count: usize,
        max_population: usize,
        pbd: &mut PbdSystem,
        rng: &mut DeterministicRng,
    ) -> QResult<Self> {
        let cap = max_population.max(initial_count).max(1);
        let mut cells = Vec::with_capacity(cap);
        let mut ledger = EnergyLedger::default();
        let dom = pbd.domain_size;

        // Seed from 4 distinct ancestral ecotype founders with realistic standing variation
        // (~8-14 bit standing polymorphism around each founder) so kin recombination works
        // and natural selection / speciation can diverge cleanly rather than starting as pure white noise.
        let mut founders = [0u128; 4];
        for (f_idx, slot) in founders.iter_mut().enumerate() {
            let lo = rng.next_u64() as u128;
            let hi = (rng.next_u64() as u128) << 64;
            let mut reg = QuantumReg128::new(lo | hi);
            // Guarantee all 4 behavioral archetypes are represented in the founding population
            reg.set_base(4, crate::quantum::DnaBase::from_bits(f_idx as u8));
            reg.set_base(5, crate::quantum::DnaBase::A);
            *slot = reg.0;
        }

        for idx in 0..initial_count {
            let f_idx = idx % 4;
            let mut dna = QuantumReg128::new(founders[f_idx]);
            // Standing genetic variation: 6..12 point bit flips around founder genotype
            let flips = 6 + rng.gen_range_usize(7);
            for _ in 0..flips {
                let b = rng.gen_range_usize(128);
                dna.apply_x(b);
            }

            let init_atp = 0.85f32;
            ledger.initial_atp += init_atp as f64;

            let pos = [
                dom[0] * (0.15 + 0.70 * rng.next_f32()),
                dom[1] * (0.15 + 0.70 * rng.next_f32()),
                dom[2] * (0.15 + 0.70 * rng.next_f32()),
            ];
            pbd.add_particle(pos, [0.0, 0.0, 0.0], 1.0, 0.25)?;
            let mut cell = Cell::new(dna, init_atp);
            cell.lineage_id = (f_idx + 1) as u32;
            cells.push(cell);
        }

        Ok(Self {
            cells,
            max_population: cap,
            ledger,
            total_divisions: 0,
            total_deaths: 0,
            total_plasmid_transfers: 0,
            total_predation_events: 0,
            total_blocked_recombinations: 0,
            divide_scratch: Vec::with_capacity(cap),
            neighbor_scratch: Vec::with_capacity(cap),
            env_scratch: Vec::with_capacity(cap),
        })
    }

    pub fn len(&self) -> usize {
        self.cells.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    /// Execute Bio-VM & GRN into a caller-supplied reusable vector (zero hot-loop allocations).
    /// For `N >= 512`, splits read-only environmental sensing, GRN 8x8 AVX2 update, and spatial
    /// nearest-neighbor lookup across Rayon threads while keeping exact bit-for-bit deterministic
    /// serial commit for conservative field extraction and f64 ATP ledger accounting.
    pub fn step_vm_and_grn_into(
        &mut self,
        dt: f32,
        fields: &mut ScalarFieldGrid,
        fluid: &FluidGrid3D,
        pbd: &mut PbdSystem,
        divide_out: &mut Vec<usize>,
    ) -> QResult<()> {
        pbd.rebuild_spatial_hash()?;
        divide_out.clear();
        let n = self.cells.len();
        if n == 0 {
            return Ok(());
        }

        if self.neighbor_scratch.len() < n {
            self.neighbor_scratch.resize(n, None);
        }
        if self.env_scratch.len() < n {
            self.env_scratch.resize(n, (0.0, 0.0, 0.0));
        }

        // Phase A: Environmental sensing, basal/health check, GRN update, and spatial nearest-neighbor query
        if n >= PARALLEL_CELL_THRESHOLD {
            let px = pbd.x.as_slice();
            let py = pbd.y.as_slice();
            let pz = pbd.z.as_slice();
            let sh = &pbd.spatial_hash;

            self.cells
                .par_iter_mut()
                .zip(self.neighbor_scratch[..n].par_iter_mut())
                .zip(self.env_scratch[..n].par_iter_mut())
                .enumerate()
                .for_each(|(i, ((cell, nb_out), env_out))| {
                    cell.sync_atp_exact();
                    let x = px[i];
                    let y = py[i];
                    let z = pz[i];
                    let env_nut = fields.sample_trilinear(FieldKind::Nutrient, x, y, z);
                    let env_heat = fields.sample_trilinear(FieldKind::Heat, x, y, z);
                    let env_shear = fluid.sample_shear(x, y, z);
                    *env_out = (env_nut, env_heat, env_shear);

                    let atp_norm = (cell.atp_exact as f32 / cell.traits.divide_threshold.max(0.5)).clamp(0.0, 1.5);
                    cell.grn.update(env_nut, env_shear, env_heat, atp_norm, dt);

                    // Precompute nearest neighbor only if cell has enough ATP & adhesion expression to bind
                    if cell.atp_exact >= 0.018 && cell.grn.expression[3] > 0.15 {
                        let max_d = (0.75 + 0.20 * (cell.dna.get_base(1) as u8 as f32)) * 1.15;
                        *nb_out = sh.query_nearest_neighbor(x, y, z, max_d, i, px, py, pz);
                    } else {
                        *nb_out = None;
                    }
                });
        } else {
            for i in 0..n {
                self.cells[i].sync_atp_exact();
                let x = pbd.x[i];
                let y = pbd.y[i];
                let z = pbd.z[i];
                let env_nut = fields.sample_trilinear(FieldKind::Nutrient, x, y, z);
                let env_heat = fields.sample_trilinear(FieldKind::Heat, x, y, z);
                let env_shear = fluid.sample_shear(x, y, z);
                self.env_scratch[i] = (env_nut, env_heat, env_shear);

                let atp_norm =
                    (self.cells[i].atp_exact as f32 / self.cells[i].traits.divide_threshold.max(0.5))
                        .clamp(0.0, 1.5);
                self.cells[i]
                    .grn
                    .update(env_nut, env_shear, env_heat, atp_norm, dt);

                if self.cells[i].atp_exact >= 0.018 && self.cells[i].grn.expression[3] > 0.15 {
                    let max_d = (0.75 + 0.20 * (self.cells[i].dna.get_base(1) as u8 as f32)) * 1.15;
                    self.neighbor_scratch[i] = pbd
                        .spatial_hash
                        .query_nearest_neighbor(x, y, z, max_d, i, &pbd.x, &pbd.y, &pbd.z);
                } else {
                    self.neighbor_scratch[i] = None;
                }
            }
        }

        // Phase B: Strictly deterministic conservative VM execution & f64 ATP accounting
        for i in 0..n {
            let (env_nut, env_heat, env_shear) = self.env_scratch[i];
            let pre_nb = self.neighbor_scratch[i];
            let cell = &mut self.cells[i];

            // Environmental niche stress (thermal optimum & shear tolerance)
            let heat_dev = (env_heat - cell.traits.optimal_heat).abs();
            let eff_shear_tol = cell.traits.shear_tolerance * (0.75 + 0.50 * cell.grn.expression[5]);

            // Dormancy gene G7 reduces basal maintenance cost up to 45% during scarcity
            let dormancy_discount = 1.0 - 0.45 * cell.grn.expression[7];
            let basal_req = (COST_BASAL_TICK * cell.traits.basal_multiplier * dormancy_discount) as f64;
            if cell.atp_exact >= basal_req {
                cell.atp_exact -= basal_req;
                self.ledger.atp_spent_basal += basal_req;
                // Healthy well-fed cells recover gradually when inside their thermal/mechanical niche
                if cell.atp_exact > 0.35 && heat_dev <= 0.45 && env_shear <= eff_shear_tol {
                    cell.health = (cell.health + 0.025).min(1.0);
                }
            } else {
                // Energy deficit: pay all remaining ATP and suffer starvation health damage (no eternal zombies!)
                let paid = cell.atp_exact.max(0.0);
                cell.atp_exact = 0.0;
                self.ledger.atp_spent_basal += paid;
                cell.health = (cell.health - 0.20).max(0.0);
            }

            if heat_dev > 0.45 {
                let heat_dmg = (heat_dev - 0.45) * 0.09 * (1.0 - 0.35 * cell.grn.expression[5]);
                cell.health = (cell.health - heat_dmg).max(0.0);
            }
            if env_shear > eff_shear_tol {
                let shear_dmg = (env_shear - eff_shear_tol) * 0.12;
                cell.health = (cell.health - shear_dmg).max(0.0);
            }

            // Thermal performance curve modulates enzymatic metabolic efficiency (strictly ledger-accounted)
            let thermal_perf = (1.0 - 0.45 * (heat_dev - 0.25).max(0.0)).clamp(0.45, 1.0);
            let eff_metabolic = cell.traits.metabolic_efficiency * thermal_perf;

            let plen = (cell.prog_len as usize).min(MAX_PROGRAM_LEN);
            let outcome = execute_cell_vm_f64(
                i,
                &cell.program[..plen],
                &mut cell.regs,
                &cell.grn,
                &mut cell.atp_exact,
                &mut cell.adhesion_strength,
                cell.traits.uptake_capacity,
                eff_metabolic,
                cell.traits.divide_threshold,
                pre_nb,
                fields,
                pbd,
                &mut self.ledger,
            );
            cell.atp = cell.atp_exact as f32;
            cell.age += 1;

            if !outcome.did_bind {
                cell.adhesion_strength = (cell.adhesion_strength * 0.995).max(0.0);
            }

            // Natural reproduction gate: energy + maturity + health + local resources (never artificially fixed!)
            if outcome.wants_divide
                && cell.age >= cell.traits.maturity_age
                && cell.health >= 0.60
                && (env_nut > 0.02 || cell.atp_exact >= (cell.traits.divide_threshold as f64) * 1.15)
            {
                divide_out.push(i);
            }
        }

        Ok(())
    }

    /// Execute Bio-VM instructions for all living cells, returning indices requesting division.
    pub fn step_vm_and_grn(
        &mut self,
        dt: f32,
        fields: &mut ScalarFieldGrid,
        fluid: &FluidGrid3D,
        pbd: &mut PbdSystem,
    ) -> QResult<Vec<usize>> {
        let mut out = std::mem::take(&mut self.divide_scratch);
        self.step_vm_and_grn_into(dt, fields, fluid, pbd, &mut out)?;
        let result = out.clone();
        self.divide_scratch = out;
        Ok(result)
    }

    /// Evolution phase: reproductively isolated plasmid transfer, conservative predation/scavenging,
    /// natural heritable division, calibrated mutation, and O(N + B) batch apoptosis compaction.
    #[allow(clippy::too_many_arguments)]
    pub fn step_evolution(
        &mut self,
        divide_candidates: &[usize],
        base_mut_rate: f64,
        quantum_flip_mask: u128,
        fluid: &FluidGrid3D,
        fields: &ScalarFieldGrid,
        pbd: &mut PbdSystem,
        rng: &mut DeterministicRng,
    ) -> QResult<()> {
        // 1. Horizontal plasmid transfer across active PBD adhesion bonds with reproductive isolation barrier
        for bi in 0..pbd.bonds.len() {
            let bond = pbd.bonds[bi];
            let a = bond.a as usize;
            let b = bond.b as usize;
            if a >= self.cells.len() || b >= self.cells.len() {
                continue;
            }
            let comp = 0.5 * (self.cells[a].grn.expression[6] + self.cells[b].grn.expression[6]);
            if rng.next_bool((0.02 * comp as f64).clamp(0.0, 0.1)) {
                let hdist = self.cells[a].dna.hamming_distance(self.cells[b].dna);
                if hdist > REPRODUCTIVE_ISOLATION_BITS {
                    // Genetically isolated lineages cannot exchange plasmids
                    self.total_blocked_recombinations += 1;
                    continue;
                }
                let shift = (rng.gen_range_usize(8) * 16) as u32;
                let mask = 0xFFFFu128 << shift;
                let plasmid = self.cells[a].dna.0 & mask;
                self.cells[b].dna.0 = (self.cells[b].dna.0 & !mask) | plasmid;
                self.cells[b].traits = GenomeTraits::from_dna(self.cells[b].dna);
                let (prog, plen) = decode_dna_program_inline(self.cells[b].dna);
                self.cells[b].program = prog;
                self.cells[b].prog_len = plen;
                // Partially blend recipient GRN weights toward new DNA so transferred gene is expressed
                let donor_grn = GeneRegulatoryNetwork::from_dna(self.cells[b].dna);
                for g in 0..8 {
                    self.cells[b].grn.bias[g] = 0.8 * self.cells[b].grn.bias[g] + 0.2 * donor_grn.bias[g];
                }
                self.total_plasmid_transfers += 1;
            }
        }

        // 2. Conservative Predation / Scavenging by Archetype 3 organisms on weakened non-kin neighbors
        let n_before_div = self.cells.len();
        for bi in 0..pbd.bonds.len() {
            let bond = pbd.bonds[bi];
            let a = bond.a as usize;
            let b = bond.b as usize;
            if a >= n_before_div || b >= n_before_div {
                continue;
            }
            let (pred, prey) = if self.cells[a].traits.archetype == 3
                && self.cells[b].traits.archetype != 3
            {
                (a, b)
            } else if self.cells[b].traits.archetype == 3
                && self.cells[a].traits.archetype != 3
            {
                (b, a)
            } else {
                continue;
            };
            if self.cells[pred].atp_exact >= COST_PREDATION_ATTACK as f64
                && self.cells[pred].atp_exact < 1.1
                && self.cells[pred].health > 0.5
                && self.cells[prey].atp_exact > 0.05
                && (self.cells[prey].health < 0.65 || self.cells[prey].atp_exact < 0.35)
                && self.cells[pred].dna.hamming_distance(self.cells[prey].dna) > 20
            {
                let atk_cost = COST_PREDATION_ATTACK as f64;
                let prey_atp = self.cells[prey].atp_exact;
                let gained = prey_atp * PREDATION_TRANSFER_EFFICIENCY;
                let dissipated = prey_atp - gained;

                self.cells[pred].atp_exact = self.cells[pred].atp_exact - atk_cost + gained;
                self.cells[pred].atp = self.cells[pred].atp_exact as f32;
                self.cells[prey].atp_exact = 0.0;
                self.cells[prey].atp = 0.0;
                self.cells[prey].health = 0.0;

                self.ledger.atp_spent_predation += atk_cost;
                self.ledger.atp_from_predation += gained;
                self.ledger.atp_lost_predation_heat += dissipated;
                self.total_predation_events += 1;
            }
        }

        // 3. Conservative cell division with heritable traits & calibrated below-error-threshold mutation
        for &parent_idx in divide_candidates {
            if self.cells.len() >= self.max_population || parent_idx >= self.cells.len() {
                break;
            }
            self.cells[parent_idx].sync_atp_exact();
            let thresh = self.cells[parent_idx].traits.divide_threshold as f64;
            if self.cells[parent_idx].atp_exact < thresh || self.cells[parent_idx].health < 0.60 {
                continue;
            }
            let overhead = COST_DIVIDE_OVERHEAD as f64;
            let remaining = self.cells[parent_idx].atp_exact - overhead;
            if remaining <= 0.0 {
                continue;
            }
            self.ledger.atp_spent_divide += overhead;

            let d_frac = self.cells[parent_idx].traits.daughter_investment as f64;
            let daughter_atp = remaining * d_frac;
            let parent_atp = remaining - daughter_atp; // EXACT sum: parent_atp + daughter_atp == remaining!
            self.cells[parent_idx].atp_exact = parent_atp;
            self.cells[parent_idx].atp = parent_atp as f32;

            let mut daughter = self.cells[parent_idx].clone();
            daughter.atp_exact = daughter_atp;
            daughter.atp = daughter_atp as f32;
            daughter.age = 0;
            daughter.health = 1.0;
            daughter.generation = daughter.generation.saturating_add(1);

            let px = pbd.x[parent_idx];
            let py = pbd.y[parent_idx];
            let pz = pbd.z[parent_idx];
            let shear = fluid.sample_shear(px, py, pz) as f64;
            let heat = fields.sample_trilinear(FieldKind::Heat, px, py, pz) as f64;

            // Calibrate per-base mutation rate below Eigen's error threshold (~0.1-1.2 bases/genome/division)
            // so parent-offspring heredity persists and Darwinian selection / speciation can emerge!
            let per_base_rate = (base_mut_rate * 0.12).clamp(0.0, 0.04);
            let mut_count = daughter
                .dna
                .apply_environmental_mutation(per_base_rate, shear, heat, rng);
            if base_mut_rate > 0.0 && rng.next_bool((base_mut_rate * 1.5).clamp(0.0, 0.20)) {
                let qbit = rng.gen_range_usize(128);
                if ((quantum_flip_mask >> qbit) & 1) == 1 {
                    daughter.dna.apply_x(qbit);
                }
            }
            if mut_count > 0 || base_mut_rate > 0.0 {
                daughter.grn.mutate(base_mut_rate * 0.5, rng);
                daughter.traits = GenomeTraits::from_dna(daughter.dna);
                let (prog, plen) = decode_dna_program_inline(daughter.dna);
                daughter.program = prog;
                daughter.prog_len = plen;
            }

            let offset = [
                (rng.next_f32() - 0.5) * 0.4,
                (rng.next_f32() - 0.5) * 0.4,
                (rng.next_f32() - 0.5) * 0.4,
            ];
            let pos = [px + offset[0], py + offset[1], pz + offset[2]];
            let vel = [pbd.vx[parent_idx], pbd.vy[parent_idx], pbd.vz[parent_idx]];
            pbd.add_particle(pos, vel, 1.0, pbd.radius[parent_idx])?;
            self.cells.push(daughter);
            self.total_divisions += 1;
        }

        // 4. Environmental selection (starvation, health failure, or lethal shear lysis)
        // Batch O(N + B) removal avoids O(D * B) bond-scan stalls during mass mortality!
        let n_cur = self.cells.len();
        let mut dead_indices: Vec<usize> = Vec::new();
        for i in 0..n_cur {
            let shear = fluid.sample_shear(pbd.x[i], pbd.y[i], pbd.z[i]);
            let lethal_shear = (self.cells[i].traits.shear_tolerance * 1.8)
                + 2.0 * self.cells[i].grn.expression[5];
            let dead = self.cells[i].atp_exact <= 1e-6
                || self.cells[i].health <= 0.0
                || shear > lethal_shear;
            if dead {
                dead_indices.push(i);
            }
        }

        if !dead_indices.is_empty() {
            let mut is_dead = vec![false; n_cur];
            for &idx in &dead_indices {
                is_dead[idx] = true;
                self.ledger.atp_lost_apoptosis += self.cells[idx].atp_exact.max(0.0);
                self.total_deaths += 1;
            }
            // Compact `cells` in exact surviving order and compact `pbd` + bonds in ONE O(N + B) pass
            let mut write = 0usize;
            for read in 0..n_cur {
                if !is_dead[read] {
                    if write != read {
                        self.cells.swap(write, read);
                    }
                    write += 1;
                }
            }
            self.cells.truncate(write);
            pbd.compact_dead_particles(&is_dead);
        }

        Ok(())
    }

    pub fn patch_cohort(
        &mut self,
        target_group: u32,
        gene_idx: usize,
        delta: f32,
        pbd: &PbdSystem,
        fluid: &FluidGrid3D,
    ) -> QResult<usize> {
        let mut patched = 0usize;
        let dom = pbd.domain_size;
        for (i, cell) in self.cells.iter_mut().enumerate() {
            let matches = match target_group {
                0 => true,
                1 => cell.atp < 0.5,
                2 => fluid.sample_shear(pbd.x[i], pbd.y[i], pbd.z[i]) > 0.5,
                3 => {
                    pbd.x[i] < 0.2 * dom[0]
                        || pbd.x[i] > 0.8 * dom[0]
                        || pbd.y[i] < 0.2 * dom[1]
                        || pbd.y[i] > 0.8 * dom[1]
                }
                _ => false,
            };
            if matches {
                cell.grn.patch_gene(gene_idx, delta)?;
                patched += 1;
            }
        }
        Ok(patched)
    }

    pub fn total_atp(&self) -> f64 {
        self.cells.iter().map(|c| c.effective_atp_f64()).sum()
    }

    pub fn mean_atp(&self) -> f32 {
        if self.cells.is_empty() {
            0.0
        } else {
            (self.total_atp() / self.cells.len() as f64) as f32
        }
    }

    pub fn mean_adhesion(&self) -> f32 {
        if self.cells.is_empty() {
            0.0
        } else {
            let s: f64 = self.cells.iter().map(|c| c.adhesion_strength as f64).sum();
            (s / self.cells.len() as f64) as f32
        }
    }

    /// Stratified population-wide genetic diversity (mean normalized pairwise Hamming distance in [0, 1]).
    pub fn genetic_diversity(&self) -> f32 {
        let total = self.cells.len();
        if total < 2 {
            return 0.0;
        }
        let sample_n = total.min(64);
        let stride = (total / sample_n).max(1);
        let mut sample_dna = [QuantumReg128::new(0); 64];
        let mut count = 0usize;
        let mut idx = 0usize;
        while idx < total && count < sample_n {
            sample_dna[count] = self.cells[idx].dna;
            count += 1;
            idx += stride;
        }
        if count < 2 {
            return 0.0;
        }
        let mut sum = 0u64;
        let mut pairs = 0u64;
        for i in 0..count {
            for j in (i + 1)..count {
                sum += sample_dna[i].hamming_distance(sample_dna[j]) as u64;
                pairs += 1;
            }
        }
        (sum as f64 / (pairs as f64 * 128.0)) as f32
    }

    /// Scientifically grounded speciation & evolutionary divergence analysis:
    /// clusters organisms by genetic distance against the reproductive isolation barrier,
    /// computes Wright's F_ST, Shannon effective species count, reproductive isolation ratio,
    /// generational persistence, and phenotypic trait variance across the population.
    pub fn analyze_speciation(&self, isolation_bits: u32) -> SpeciationReport {
        let total = self.cells.len();
        if total == 0 {
            return SpeciationReport::default();
        }
        let mut archetype_counts = [0usize; 4];
        let mut max_gen = 0u32;
        let mut lineages = std::collections::HashSet::new();
        let mut sum_h = 0.0f64;
        let mut sum_s = 0.0f64;
        let mut sum_d = 0.0f64;
        for c in &self.cells {
            archetype_counts[(c.traits.archetype as usize) & 3] += 1;
            if c.generation > max_gen {
                max_gen = c.generation;
            }
            lineages.insert(c.lineage_id);
            sum_h += c.traits.optimal_heat as f64;
            sum_s += c.traits.shear_tolerance as f64;
            sum_d += c.traits.divide_threshold as f64;
        }
        let inv_n = 1.0 / (total as f64);
        let mh = sum_h * inv_n;
        let ms = sum_s * inv_n;
        let md = sum_d * inv_n;
        let mut vh = 0.0f64;
        let mut vs = 0.0f64;
        let mut vd = 0.0f64;
        for c in &self.cells {
            vh += (c.traits.optimal_heat as f64 - mh).powi(2);
            vs += (c.traits.shear_tolerance as f64 - ms).powi(2);
            vd += (c.traits.divide_threshold as f64 - md).powi(2);
        }

        // Stratified sample up to 192 organisms across the full population
        let sample_n = total.min(192);
        let stride = (total / sample_n).max(1);
        let mut sample: Vec<QuantumReg128> = Vec::with_capacity(sample_n);
        let mut idx = 0usize;
        while idx < total && sample.len() < sample_n {
            sample.push(self.cells[idx].dna);
            idx += stride;
        }
        let m = sample.len();
        if m < 2 {
            return SpeciationReport {
                population: total,
                sample_size: m,
                species_count: 1,
                effective_species_shannon: 1.0,
                max_generation: max_gen,
                distinct_lineages: lineages.len(),
                archetype_counts,
                ..Default::default()
            };
        }

        // Greedy medoid / reproductive-compatibility clustering:
        // assign each organism to nearest cluster medoid if within `isolation_bits`, else start new species.
        let mut medoids: Vec<QuantumReg128> = Vec::new();
        let mut assignments: Vec<usize> = vec![0; m];
        let mut cluster_sizes: Vec<usize> = Vec::new();
        for (i, &dna) in sample.iter().enumerate() {
            let mut best: Option<(usize, u32)> = None;
            for (cid, &med) in medoids.iter().enumerate() {
                let d = dna.hamming_distance(med);
                if d <= isolation_bits && best.map_or(true, |(_, bd)| d < bd) {
                    best = Some((cid, d));
                }
            }
            if let Some((cid, _)) = best {
                assignments[i] = cid;
                cluster_sizes[cid] += 1;
            } else {
                let cid = medoids.len();
                medoids.push(dna);
                cluster_sizes.push(1);
                assignments[i] = cid;
            }
        }

        // Filter out singletons when counting established species (>= max(2, 2% of sample))
        let min_species_members = (m / 50).max(2);
        let established_species = cluster_sizes
            .iter()
            .filter(|&&sz| sz >= min_species_members)
            .count()
            .max(1);

        let mut shannon_h = 0.0f64;
        for &sz in &cluster_sizes {
            if sz > 0 {
                let p = (sz as f64) / (m as f64);
                shannon_h -= p * p.ln();
            }
        }
        let eff_species = shannon_h.exp();

        // Pairwise within-species vs between-species genetic distances and reproductive isolation ratio
        let mut tot_dist = 0u64;
        let mut tot_pairs = 0u64;
        let mut intra_dist = 0u64;
        let mut intra_pairs = 0u64;
        let mut inter_dist = 0u64;
        let mut inter_pairs = 0u64;
        let mut inter_isolated = 0u64;

        for i in 0..m {
            for j in (i + 1)..m {
                let d = sample[i].hamming_distance(sample[j]) as u64;
                tot_dist += d;
                tot_pairs += 1;
                if assignments[i] == assignments[j] {
                    intra_dist += d;
                    intra_pairs += 1;
                } else {
                    inter_dist += d;
                    inter_pairs += 1;
                    if d > isolation_bits as u64 {
                        inter_isolated += 1;
                    }
                }
            }
        }

        let mean_tot = (tot_dist as f64) / (tot_pairs.max(1) as f64 * 128.0);
        let mean_intra = if intra_pairs > 0 {
            (intra_dist as f64) / (intra_pairs as f64 * 128.0)
        } else {
            0.0
        };
        let mean_inter = if inter_pairs > 0 {
            (inter_dist as f64) / (inter_pairs as f64 * 128.0)
        } else {
            0.0
        };
        // Wright's F_ST = 1 - H_within / H_total
        let fst = if mean_tot > 1e-9 && inter_pairs > 0 {
            (1.0 - mean_intra / mean_tot).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let iso_ratio = if inter_pairs > 0 {
            (inter_isolated as f64) / (inter_pairs as f64)
        } else {
            0.0
        };

        SpeciationReport {
            population: total,
            sample_size: m,
            species_count: established_species,
            effective_species_shannon: eff_species,
            mean_pairwise_distance: mean_tot,
            mean_intra_species_distance: mean_intra,
            mean_inter_species_distance: mean_inter,
            fst_fixation_index: fst,
            reproductive_isolation_ratio: iso_ratio,
            max_generation: max_gen,
            distinct_lineages: lineages.len(),
            archetype_counts,
            trait_std_heat: (vh * inv_n).sqrt(),
            trait_std_shear: (vs * inv_n).sqrt(),
            trait_std_divide_thresh: (vd * inv_n).sqrt(),
        }
    }
}
