//! Unified Deterministic `libqmorph` Simulation Engine.
//!
//! 11-Step Execution Pipeline per tick:
//! 1. Quantum register & stabilizer evaluation
//! 2. DNA collapse & environmental mutation mask
//! 3. Biological VM execution
//! 4. Gene Regulatory Network updates
//! 5. 3D PDE updates (Navier-Stokes + Gray-Scott + Heat/Nutrient/Enzyme)
//! 6. PBD particle & adhesion spring mechanics
//! 7. Population evolution (division, plasmid transfer, selection)
//! 8. Optional JIT compilation / validated kernel invocation
//! 9. Compact telemetry aggregation
//! 10. Optional interval/event-triggered Needle 3 inference (decoupled from deterministic core)
//! 11. On-demand morphogenetic 3D geometry extraction

use crate::biology::{BioPopulation, Cell, EnergyLedger};
use crate::compiler::JitEngine;
use crate::error::{QResult, QmorphError};
use crate::geometry::{
    export_glb, export_obj, extract_dual_contouring, validate_mesh, Mesh, MeshValidationReport,
    MorphogeneticTree, SdfPrimitive,
};
use crate::memory::MemoryTracker;
use crate::operator::{BinaryDispatcher, NeedleRuntime, OperatorAction};
use crate::platform::HardwareCapabilities;
use crate::quantum::{QuantumReg128, StabilizerTableau};
use crate::rng::DeterministicRng;
use crate::science::{FieldKind, FluidBoundary, FluidGrid3D, PbdSystem, ScalarFieldGrid, SpringBond};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineConfig {
    pub seed: u64,
    pub grid_nx: usize,
    pub grid_ny: usize,
    pub grid_nz: usize,
    pub initial_population: usize,
    pub max_population: usize,
    pub num_qubits: usize,
    pub num_threads: usize,
    /// 0 = disabled (pure deterministic simulation), N = run Needle 3 / fallback every N ticks.
    pub operator_interval: u32,
    pub memory_budget_bytes: usize,
    pub dt: f32,
    pub base_mutation_rate: f64,
    pub goal: String,
    pub needle_lib_path: Option<PathBuf>,
    pub needle_cact_path: Option<PathBuf>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            seed: 0x51A7_900D_CAFE_BABEu64,
            grid_nx: 12,
            grid_ny: 12,
            grid_nz: 12,
            initial_population: 64,
            max_population: 256,
            num_qubits: 64,
            num_threads: 0,
            operator_interval: 0,
            memory_budget_bytes: 256 * 1024 * 1024,
            dt: 0.05,
            base_mutation_rate: 0.015,
            goal: "MAX_ADHESION".to_string(),
            needle_lib_path: None,
            needle_cact_path: None,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    pub tick: u64,
    pub population: u32,
    pub total_divisions: u32,
    pub total_deaths: u32,
    pub mean_atp: f32,
    pub total_atp: f32,
    pub mean_shear: f32,
    pub max_velocity: f32,
    pub cfl_number: f32,
    pub max_divergence: f32,
    pub mean_adhesion: f32,
    pub mean_nutrient: f32,
    pub mean_heat: f32,
    pub entanglement_entropy: f32,
    pub genetic_diversity: f32,
    pub current_memory_bytes: u64,
    pub peak_memory_bytes: u64,
    pub operator_calls: u64,
    pub operator_rejections: u64,
    pub active_bonds: u32,
    pub jit_cache_entries: u32,
}

/// Complete serializable snapshot for deterministic checkpointing and simulation replay.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineSnapshot {
    pub config: EngineConfig,
    pub tick: u64,
    pub rng_state: [u64; 4],
    pub quantum_reg: QuantumReg128,
    pub stabilizer: StabilizerTableau,
    pub nutrient: Vec<f32>,
    pub enzyme: Vec<f32>,
    pub heat: Vec<f32>,
    pub gs_u: Vec<f32>,
    pub gs_v: Vec<f32>,
    pub ux: Vec<f32>,
    pub uy: Vec<f32>,
    pub uz: Vec<f32>,
    pub fluid_shear: Vec<f32>,
    #[serde(default)]
    pub fluid_pressure: Vec<f32>,
    pub pbd_count: usize,
    pub pbd_x: Vec<f32>,
    pub pbd_y: Vec<f32>,
    pub pbd_z: Vec<f32>,
    pub pbd_vx: Vec<f32>,
    pub pbd_vy: Vec<f32>,
    pub pbd_vz: Vec<f32>,
    pub pbd_bonds: Vec<SpringBond>,
    pub cells: Vec<Cell>,
    pub ledger: EnergyLedger,
    pub total_divisions: u32,
    pub total_deaths: u32,
    pub total_plasmid_transfers: u32,
    pub telemetry: TelemetrySnapshot,
}

pub struct QmorphEngine {
    pub config: EngineConfig,
    pub capabilities: HardwareCapabilities,
    pub memory: Arc<MemoryTracker>,
    pub rng: DeterministicRng,
    pub tick: u64,
    pub quantum_reg: QuantumReg128,
    pub stabilizer: StabilizerTableau,
    pub fields: ScalarFieldGrid,
    pub fluid: FluidGrid3D,
    pub pbd: PbdSystem,
    pub population: BioPopulation,
    pub jit: JitEngine,
    pub operator: BinaryDispatcher,
    pub telemetry: TelemetrySnapshot,
    pub last_exported_mesh: Option<(Mesh, MeshValidationReport)>,
    divide_scratch: Vec<usize>,
}

const DEFAULT_METABOLIC_KERNEL_DSL: &str = r#"
fn grn_boost(atp, shear, nutrient, intensity) {
    let drive = nutrient * 0.6 + shear * 0.25;
    let scale = 1.0 + intensity * 0.5;
    return min(max(drive * scale - atp * 0.1, 0.0), 1.0);
}
"#;

const DEFAULT_ADVECT_KERNEL_DSL: &str = r#"
fn advect_fast(cfl, shear, intensity, d) {
    let damp = 1.0 - min(cfl * 0.25 * (0.5 + intensity), 0.45);
    return max(damp, 0.5);
}
"#;

impl QmorphEngine {
    pub fn new(config: EngineConfig) -> QResult<Self> {
        if config.dt <= 0.0 || !config.dt.is_finite() {
            return Err(QmorphError::InvalidArgument("dt must be positive finite".into()));
        }
        let capabilities = HardwareCapabilities::detect();
        let budget = if config.memory_budget_bytes == 0 {
            256 * 1024 * 1024
        } else {
            config.memory_budget_bytes
        };
        let memory = MemoryTracker::new(budget);
        let mut rng = DeterministicRng::from_seed(config.seed);

        let dx = 1.0f32;
        let domain = [
            config.grid_nx as f32 * dx,
            config.grid_ny as f32 * dx,
            config.grid_nz as f32 * dx,
        ];

        let fields = ScalarFieldGrid::new(
            config.grid_nx,
            config.grid_ny,
            config.grid_nz,
            dx,
            Some(Arc::clone(&memory)),
        )?;
        let mut fluid = FluidGrid3D::new(
            config.grid_nx,
            config.grid_ny,
            config.grid_nz,
            dx,
            0.05,
            FluidBoundary::DrivenLid { lid_ux: 0.6 },
            Some(Arc::clone(&memory)),
        )?;
        fluid.apply_boundary_conditions();

        let mut pbd = PbdSystem::new(
            config.max_population.max(config.initial_population),
            domain,
            1.0,
            Some(Arc::clone(&memory)),
        )?;
        let population = BioPopulation::new(
            config.initial_population,
            config.max_population,
            &mut pbd,
            &mut rng,
        )?;

        let num_qubits = config.num_qubits.clamp(4, 256);
        let mut stabilizer = StabilizerTableau::new(num_qubits)?;
        // Prepare initial cross-cut Bell pairs (q, q + half) so bipartite entanglement
        // across partition A = 0..half starts at `half` ebits and evolves dynamically.
        let half = num_qubits / 2;
        for q in 0..half {
            stabilizer.h(q)?;
            stabilizer.cnot(q, q + half)?;
        }
        let lo = rng.next_u64() as u128;
        let hi = (rng.next_u64() as u128) << 64;
        let quantum_reg = QuantumReg128::new(lo | hi);

        let mut jit = JitEngine::new();
        // Pre-compile two validated built-in simulation kernels via W^X JIT
        jit.compile_kernel(DEFAULT_METABOLIC_KERNEL_DSL)?;
        jit.compile_kernel(DEFAULT_ADVECT_KERNEL_DSL)?;

        let runtime = match (&config.needle_lib_path, &config.needle_cact_path) {
            (Some(lib), Some(cact)) if lib.exists() && cact.exists() => {
                NeedleRuntime::load(lib, cact, None, config.num_threads as i32)
                    .unwrap_or_else(|_| NeedleRuntime::unloaded())
            }
            _ => NeedleRuntime::unloaded(),
        };
        let operator = BinaryDispatcher::new(runtime);

        let mut engine = Self {
            config,
            capabilities,
            memory,
            rng,
            tick: 0,
            quantum_reg,
            stabilizer,
            fields,
            fluid,
            pbd,
            population,
            jit,
            operator,
            telemetry: TelemetrySnapshot::default(),
            last_exported_mesh: None,
            divide_scratch: Vec::with_capacity(256),
        };
        engine.refresh_telemetry()?;
        Ok(engine)
    }

    pub fn reset(&mut self, new_seed: u64) -> QResult<()> {
        let mut cfg = self.config.clone();
        cfg.seed = new_seed;
        *self = Self::new(cfg)?;
        Ok(())
    }

    /// Execute `ticks` deterministic simulation steps.
    pub fn step(&mut self, ticks: u32) -> QResult<TelemetrySnapshot> {
        for _ in 0..ticks {
            self.step_single_tick()?;
        }
        Ok(self.telemetry)
    }

    fn step_single_tick(&mut self) -> QResult<()> {
        let dt = self.config.dt;
        let backend = self.capabilities.simd_backend;

        // 1. Quantum evaluation: phase evolution + Z-basis projective collapse on cross-cut pair
        let nq = self.stabilizer.num_qubits();
        let half = (nq / 2).max(1);
        let q0 = (self.tick as usize) % half;
        let q_partner = q0 + half;
        self.stabilizer.s(q0)?;

        // 2. DNA collapse & mutation mask via projective stabilizer measurement on active pair.
        // Measuring a Bell pair in Z always leaves (q0, q_partner) in a computational Z-basis
        // state (|00>, |11>, |01>, or |10>), so H(q0) followed by CNOT(q0, q_partner) ALWAYS
        // restores a maximally entangled 1-ebit Bell pair across every cycle forever.
        let (b0, _) = self.stabilizer.measure_z(q0, &mut self.rng)?;
        if b0 == 1 {
            self.quantum_reg.apply_x(q0 % 128);
        }
        self.stabilizer.h(q0)?;
        if q_partner < nq {
            self.stabilizer.cnot(q0, q_partner)?;
        }
        let quantum_flip_mask = self.quantum_reg.0;

        // 3 & 4. Biological VM execution & Gene Regulatory Network updates (reusing divide_scratch: 0 allocs!)
        self.population.step_vm_and_grn_into(
            dt,
            &mut self.fields,
            &self.fluid,
            &mut self.pbd,
            &mut self.divide_scratch,
        )?;

        // 5. Multi-physics 3D PDE updates (Navier-Stokes + Gray-Scott + Heat/Nutrient/Enzyme)
        let fluid_diag = self.fluid.step(dt, 10)?;
        self.fields.step_all_fields(dt, backend)?;

        // 6. Position-Based Dynamics mechanics (drag, collisions, adhesion springs, boundaries)
        self.pbd.step(dt, 3, Some(&self.fluid), backend)?;

        // 7. Population evolution (division, horizontal plasmid transfer, environmental selection)
        self.population.step_evolution(
            &self.divide_scratch,
            self.config.base_mutation_rate,
            quantum_flip_mask,
            &self.fluid,
            &self.fields,
            &mut self.pbd,
            &mut self.rng,
        )?;

        // 8. Execute validated JIT kernel when CFL approaches stability threshold
        if fluid_diag.cfl_number > 0.6 {
            if let Some(k) = self.jit.get_named("advect_fast") {
                let damp = k.call(fluid_diag.cfl_number as f64, fluid_diag.mean_shear as f64, 0.5, 0.0) as f32;
                for v in self.fluid.ux.front_mut().iter_mut() {
                    *v *= damp;
                }
                for v in self.fluid.uy.front_mut().iter_mut() {
                    *v *= damp;
                }
                for v in self.fluid.uz.front_mut().iter_mut() {
                    *v *= damp;
                }
            }
        }

        self.tick += 1;

        // 9. Compact telemetry aggregation
        self.refresh_telemetry()?;

        // 10. Optional interval/event-triggered Needle 3 advisory inference
        // (Strictly separated from deterministic core when operator_interval == 0)
        if self.config.operator_interval > 0
            && (self.tick % (self.config.operator_interval as u64) == 0
                || self.telemetry.mean_atp < 0.18
                || self.telemetry.cfl_number > 0.9)
        {
            self.operator.reset_window_budget();
            let actions = self.operator.decide(
                self.telemetry.tick,
                self.telemetry.mean_atp,
                self.telemetry.mean_shear,
                self.telemetry.population,
                self.telemetry.cfl_number,
                self.telemetry.mean_adhesion,
                &self.config.goal,
            );
            for act in actions {
                self.apply_operator_action(act)?;
            }
            self.refresh_telemetry()?;
        }

        Ok(())
    }

    pub fn apply_operator_action(&mut self, action: OperatorAction) -> QResult<()> {
        match action {
            OperatorAction::Abstain => Ok(()),
            OperatorAction::SetField { field, x, y, z, val } => {
                self.set_field(field, x, y, z, val)
            }
            OperatorAction::PatchDna {
                target_group,
                gene_idx,
                delta,
            } => {
                let _ = self
                    .population
                    .patch_cohort(target_group, gene_idx, delta, &self.pbd, &self.fluid)?;
                Ok(())
            }
            OperatorAction::Step { ticks: _, mut_rate } => {
                self.config.base_mutation_rate = (mut_rate as f64).clamp(0.0, 0.25);
                Ok(())
            }
            OperatorAction::ExecBin {
                kernel_id,
                intensity,
            } => {
                match kernel_id.as_str() {
                    "advect_fast" => {
                        if let Some(k) = self.jit.get_named("advect_fast") {
                            let damp = k.call(
                                self.telemetry.cfl_number as f64,
                                self.telemetry.mean_shear as f64,
                                intensity as f64,
                                0.0,
                            ) as f32;
                            for v in self.fluid.ux.front_mut().iter_mut() { *v *= damp; }
                            for v in self.fluid.uy.front_mut().iter_mut() { *v *= damp; }
                            for v in self.fluid.uz.front_mut().iter_mut() { *v *= damp; }
                        }
                    }
                    "grn_boost" => {
                        if let Some(k) = self.jit.get_named("grn_boost") {
                            let boost = k.call(
                                self.telemetry.mean_atp as f64,
                                self.telemetry.mean_shear as f64,
                                self.telemetry.mean_nutrient as f64,
                                intensity as f64,
                            ) as f32;
                            let _ = self.population.patch_cohort(0, 0, (boost * 0.25).clamp(-0.5, 0.5), &self.pbd, &self.fluid);
                        }
                    }
                    "diffuse_adapt" => {
                        self.fields.deposit_normalized(FieldKind::Nutrient, 0.5, 0.5, 0.5, 0.2 * intensity)?;
                    }
                    "quantum_sync" => {
                        let nq = self.stabilizer.num_qubits();
                        for q in (0..nq - 1).step_by(2) {
                            self.stabilizer.h(q)?;
                            self.stabilizer.cnot(q, q + 1)?;
                        }
                    }
                    _ => return Err(QmorphError::OperatorRejected("unknown kernel_id".into())),
                }
                Ok(())
            }
            OperatorAction::EmitMesh { resolution, format: _ } => {
                let (mesh, report) = self.build_morphogenetic_mesh(resolution as usize)?;
                self.last_exported_mesh = Some((mesh, report));
                Ok(())
            }
        }
    }

    pub fn set_field(&mut self, field_id: u32, nx: f32, ny: f32, nz: f32, val: f32) -> QResult<()> {
        let kind = match field_id {
            0 => FieldKind::Nutrient,
            1 => FieldKind::Enzyme,
            2 => FieldKind::Heat,
            3 => FieldKind::ChemicalV,
            _ => {
                return Err(QmorphError::InvalidArgument(format!(
                    "invalid field_id {}",
                    field_id
                )))
            }
        };
        self.fields.deposit_normalized(kind, nx, ny, nz, val)
    }

    pub fn patch_dna(&mut self, target_group: u32, gene_idx: usize, delta: f32) -> QResult<usize> {
        self.population
            .patch_cohort(target_group, gene_idx, delta, &self.pbd, &self.fluid)
    }

    /// Step 11: Build load-bearing morphogenetic 3D mesh from living cell colony + stress-adapted L-system.
    pub fn build_morphogenetic_mesh(&self, resolution: usize) -> QResult<(Mesh, MeshValidationReport)> {
        // Compute colony centroid
        let mut cx = self.pbd.domain_size[0] * 0.5;
        let mut cy = self.pbd.domain_size[1] * 0.3;
        let mut cz = self.pbd.domain_size[2] * 0.5;
        if self.pbd.count > 0 {
            let mut sx = 0.0f32;
            let mut sy = 0.0f32;
            let mut sz = 0.0f32;
            for i in 0..self.pbd.count {
                sx += self.pbd.x[i];
                sy += self.pbd.y[i];
                sz += self.pbd.z[i];
            }
            let inv = 1.0 / (self.pbd.count as f32);
            cx = sx * inv;
            cy = sy * inv;
            cz = sz * inv;
        }

        let mut tree = MorphogeneticTree::generate_lsystem([cx, cy, cz], 3, 1.4, 0.35, 0.52);
        let shear_load = self.telemetry.mean_shear.max(0.2);
        tree.propagate_mechanical_stress([shear_load * 0.8, -0.5, 0.2]);
        tree.apply_load_bearing_growth(0.25);

        let mut scene = tree.to_sdf_scene(0.3);
        // Add up to 16 sampled cells from the colony smoothly blended into the scaffold
        let sample_n = self.pbd.count.min(16);
        for i in 0..sample_n {
            scene.push(SdfPrimitive::Sphere {
                center: [self.pbd.x[i], self.pbd.y[i], self.pbd.z[i]],
                radius: (self.pbd.radius[i] * 1.4).max(0.25),
            });
        }

        let mesh = extract_dual_contouring(&scene, resolution.clamp(12, 64))?;
        let report = validate_mesh(&mesh);
        if !report.is_valid {
            return Err(QmorphError::MeshInvalid(format!(
                "extracted mesh failed validation: {:?}",
                report
            )));
        }
        Ok((mesh, report))
    }

    pub fn export_mesh_bytes(&self, resolution: usize, format: u32) -> QResult<(Vec<u8>, MeshValidationReport)> {
        let (mesh, report) = self.build_morphogenetic_mesh(resolution)?;
        let bytes = match format {
            0 => export_glb(&mesh)?,
            1 => export_obj(&mesh)?,
            other => {
                return Err(QmorphError::InvalidArgument(format!(
                    "unknown mesh format {}",
                    other
                )))
            }
        };
        Ok((bytes, report))
    }

    fn refresh_telemetry(&mut self) -> QResult<()> {
        // Measure bipartite entanglement across the half-register cut 0..half using a stack array (0 allocs)
        let nq = self.stabilizer.num_qubits();
        let half = (nq / 2).min(32);
        let mut part = [0usize; 32];
        for (i, slot) in part.iter_mut().take(half).enumerate() {
            *slot = i;
        }
        let ent = self.stabilizer.bipartite_entanglement_entropy(&part[..half])? as f32;

        self.telemetry = TelemetrySnapshot {
            tick: self.tick,
            population: self.population.len() as u32,
            total_divisions: self.population.total_divisions,
            total_deaths: self.population.total_deaths,
            mean_atp: self.population.mean_atp(),
            total_atp: self.population.total_atp() as f32,
            mean_shear: self.fluid.diagnostics.mean_shear,
            max_velocity: self.fluid.diagnostics.max_velocity,
            cfl_number: self.fluid.diagnostics.cfl_number,
            max_divergence: self.fluid.diagnostics.max_divergence,
            mean_adhesion: self.population.mean_adhesion(),
            mean_nutrient: self.fields.mean_value(FieldKind::Nutrient),
            mean_heat: self.fields.mean_value(FieldKind::Heat),
            entanglement_entropy: ent,
            genetic_diversity: self.population.genetic_diversity(),
            current_memory_bytes: self.memory.current_bytes() as u64,
            peak_memory_bytes: self.memory.peak_bytes() as u64,
            operator_calls: self.operator.metrics.total_proposals + self.operator.metrics.fallback_decisions,
            operator_rejections: self.operator.metrics.rejected_calls,
            active_bonds: self.pbd.bonds.len() as u32,
            jit_cache_entries: self.jit.cache_len() as u32,
        };
        Ok(())
    }

    /// Capture complete deterministic simulation state for persistence / replay.
    pub fn snapshot(&self) -> EngineSnapshot {
        let n = self.pbd.count;
        EngineSnapshot {
            config: self.config.clone(),
            tick: self.tick,
            rng_state: self.rng.state(),
            quantum_reg: self.quantum_reg,
            stabilizer: self.stabilizer.clone(),
            nutrient: self.fields.nutrient.front().to_vec(),
            enzyme: self.fields.enzyme.front().to_vec(),
            heat: self.fields.heat.front().to_vec(),
            gs_u: self.fields.gs_u.front().to_vec(),
            gs_v: self.fields.gs_v.front().to_vec(),
            ux: self.fluid.ux.front().to_vec(),
            uy: self.fluid.uy.front().to_vec(),
            uz: self.fluid.uz.front().to_vec(),
            fluid_shear: self.fluid.shear.as_slice().to_vec(),
            fluid_pressure: self.fluid.pressure.as_slice().to_vec(),
            pbd_count: n,
            pbd_x: self.pbd.x[..n].to_vec(),
            pbd_y: self.pbd.y[..n].to_vec(),
            pbd_z: self.pbd.z[..n].to_vec(),
            pbd_vx: self.pbd.vx[..n].to_vec(),
            pbd_vy: self.pbd.vy[..n].to_vec(),
            pbd_vz: self.pbd.vz[..n].to_vec(),
            pbd_bonds: self.pbd.bonds.clone(),
            cells: self.population.cells.clone(),
            ledger: self.population.ledger.clone(),
            total_divisions: self.population.total_divisions,
            total_deaths: self.population.total_deaths,
            total_plasmid_transfers: self.population.total_plasmid_transfers,
            telemetry: self.telemetry,
        }
    }

    /// Restore engine state from a saved snapshot for exact deterministic replay.
    pub fn from_snapshot(snap: EngineSnapshot) -> QResult<Self> {
        let mut eng = Self::new(snap.config)?;
        if snap.nutrient.len() != eng.fields.len() || snap.pbd_count != snap.cells.len() {
            return Err(QmorphError::InvalidArgument(
                "corrupt or mismatched snapshot dimensions".into(),
            ));
        }
        eng.tick = snap.tick;
        eng.rng = DeterministicRng::from_state(snap.rng_state);
        eng.quantum_reg = snap.quantum_reg;
        eng.stabilizer = snap.stabilizer;
        eng.fields.nutrient.front_mut().copy_from_slice(&snap.nutrient);
        eng.fields.enzyme.front_mut().copy_from_slice(&snap.enzyme);
        eng.fields.heat.front_mut().copy_from_slice(&snap.heat);
        eng.fields.gs_u.front_mut().copy_from_slice(&snap.gs_u);
        eng.fields.gs_v.front_mut().copy_from_slice(&snap.gs_v);
        eng.fluid.ux.front_mut().copy_from_slice(&snap.ux);
        eng.fluid.uy.front_mut().copy_from_slice(&snap.uy);
        eng.fluid.uz.front_mut().copy_from_slice(&snap.uz);
        if snap.fluid_shear.len() == eng.fluid.shear.len() {
            eng.fluid.shear.as_mut_slice().copy_from_slice(&snap.fluid_shear);
        }
        if snap.fluid_pressure.len() == eng.fluid.pressure.len() {
            eng.fluid.pressure.as_mut_slice().copy_from_slice(&snap.fluid_pressure);
        }

        let n = snap.pbd_count;
        eng.pbd.count = n;
        eng.pbd.x[..n].copy_from_slice(&snap.pbd_x);
        eng.pbd.y[..n].copy_from_slice(&snap.pbd_y);
        eng.pbd.z[..n].copy_from_slice(&snap.pbd_z);
        eng.pbd.prev_x[..n].copy_from_slice(&snap.pbd_x);
        eng.pbd.prev_y[..n].copy_from_slice(&snap.pbd_y);
        eng.pbd.prev_z[..n].copy_from_slice(&snap.pbd_z);
        eng.pbd.vx[..n].copy_from_slice(&snap.pbd_vx);
        eng.pbd.vy[..n].copy_from_slice(&snap.pbd_vy);
        eng.pbd.vz[..n].copy_from_slice(&snap.pbd_vz);
        eng.pbd.bonds = snap.pbd_bonds;
        eng.pbd.rebuild_bond_index();

        eng.population.cells = snap.cells;
        for c in &mut eng.population.cells {
            c.sync_atp_exact();
        }
        eng.population.ledger = snap.ledger;
        eng.population.total_divisions = snap.total_divisions;
        eng.population.total_deaths = snap.total_deaths;
        eng.population.total_plasmid_transfers = snap.total_plasmid_transfers;
        eng.telemetry = snap.telemetry;
        Ok(eng)
    }

    pub fn save_state_json(&self) -> QResult<Vec<u8>> {
        serde_json::to_vec(&self.snapshot()).map_err(|e| QmorphError::Io(e.to_string()))
    }

    pub fn load_state_json(bytes: &[u8]) -> QResult<Self> {
        let snap: EngineSnapshot = serde_json::from_slice(bytes)
            .map_err(|e| QmorphError::InvalidArgument(format!("invalid state snapshot: {}", e)))?;
        Self::from_snapshot(snap)
    }
}
