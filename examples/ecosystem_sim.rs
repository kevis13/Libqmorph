//! 3D Artificial Life — Evolving Ecosystem Simulation powered by `libqmorph`.
//!
//! Exercises all major `libqmorph` subsystems together in one headless native experiment:
//! - Biology VM + 8-gene Gene Regulatory Networks (GRN) + ATP conservation ledger
//! - Darwinian reproduction, division, death, mutation, and horizontal plasmid transfer
//! - 3D Navier-Stokes fluid currents + 3 resource/chemical fields (Nutrient, Enzyme, Heat) + Gray-Scott signaling
//! - 64-qubit Quantum Stabilizer Core (cross-cut Bell entanglement + mutation masks)
//! - Native x86_64 JIT-compiled environmental adaptation kernel (W^X verified)
//! - Live Vulkan GPU Compute parity verification & timing (Gray-Scott 3D + 10,000-particle PBD)
//! - Parallel Manifold Dual Contouring watertight 3D `.glb` geometry extraction (initial vs evolved)
//!
//! Usage:
//!   ecosystem_sim.exe [--organisms 10000] [--ticks 5000] [--grid 24] [--seed 2026] [--report-every 250]

use qmorph::biology::{NUM_GENES, REPRODUCTIVE_ISOLATION_BITS};
use qmorph::compiler::Interpreter;
use qmorph::engine::{EngineConfig, QmorphEngine};
use qmorph::gpu::{GpuContext, GpuParticleState};
use qmorph::platform::SimdBackend;
use qmorph::science::{FieldKind, FluidBoundary, ScalarFieldGrid};
use std::io::Write;
use std::time::Instant;

fn parse_arg<T: std::str::FromStr>(args: &[String], flag: &str, default: T) -> T {
    args.windows(2)
        .find(|w| w[0] == flag)
        .and_then(|w| w[1].parse::<T>().ok())
        .unwrap_or(default)
}

fn mean_grn_profile(eng: &QmorphEngine) -> [f32; NUM_GENES] {
    let mut avg = [0.0f32; NUM_GENES];
    let n = eng.population.cells.len();
    if n == 0 {
        return avg;
    }
    for c in &eng.population.cells {
        for g in 0..NUM_GENES {
            avg[g] += c.grn.expression[g];
        }
    }
    let inv = 1.0 / (n as f32);
    for a in &mut avg {
        *a *= inv;
    }
    avg
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let organisms: usize = parse_arg(&args, "--organisms", 10_000);
    let max_organisms: usize = parse_arg(&args, "--max-organisms", (organisms * 12 / 10).max(organisms + 500));
    let ticks: u32 = parse_arg(&args, "--ticks", 5_000);
    let grid: usize = parse_arg(&args, "--grid", 24);
    let seed: u64 = parse_arg(&args, "--seed", 2026);
    let report_every: u32 = parse_arg(&args, "--report-every", (ticks / 20).clamp(1, 250));

    println!("================================================================================");
    println!("  LIBQMORPH — 3D ARTIFICIAL LIFE EVOLVING ECOSYSTEM SIMULATION");
    println!("================================================================================");
    println!(
        "  Config : organisms={} (cap={}) | ticks={} | grid={}x{}x{} ({} voxels) | seed={}",
        organisms,
        max_organisms,
        ticks,
        grid,
        grid,
        grid,
        grid * grid * grid,
        seed
    );

    let mut eng = QmorphEngine::new(EngineConfig {
        seed,
        grid_nx: grid,
        grid_ny: grid,
        grid_nz: grid,
        initial_population: organisms,
        max_population: max_organisms,
        num_qubits: 64,
        operator_interval: 0,
        memory_budget_bytes: 512 * 1024 * 1024,
        dt: 0.05,
        base_mutation_rate: 0.02,
        goal: "ECOSYSTEM_EVOLVE".into(),
        ..Default::default()
    })
    .expect("failed to initialize QmorphEngine");

    let gpu = GpuContext::global();
    println!(
        "  Host   : {}/{} | cores={} | SIMD={:?} | VulkanGPU={}",
        eng.capabilities.os,
        eng.capabilities.arch,
        eng.capabilities.logical_cores,
        eng.capabilities.simd_backend,
        gpu.map(|g| g.info.name.as_str()).unwrap_or("CPU fallback")
    );

    // 1. Compile native x86_64 JIT environmental hazard kernel & verify exact parity with Interpreter
    let hazard_dsl = r#"
        fn eco_hazard(shear, heat, nutrient, phase_gain) {
            let stress = shear * 0.45 + heat * 0.35;
            let buffer = nutrient * 0.30 + 0.10;
            let raw = (stress * phase_gain) / (buffer + 0.25);
            return min(max(raw, 0.01), 0.18);
        }
    "#;
    let jit_hazard = eng
        .jit
        .compile_kernel(hazard_dsl)
        .expect("JIT hazard kernel compilation failed");
    let jit_check = jit_hazard.call(0.8, 0.4, 0.6, 1.2);
    let interp_check = Interpreter::eval(&jit_hazard.ssa, [0.8, 0.4, 0.6, 1.2]);
    assert!((jit_check - interp_check).abs() < 1e-12);
    println!(
        "  JIT    : compiled `eco_hazard` ({} B native code, W^X={}, JIT==Interp err={:.1e})",
        jit_hazard.code_len(),
        jit_hazard.verify_wx_protection(),
        (jit_check - interp_check).abs()
    );

    // 2. Live Vulkan GPU vs CPU parity & acceleration check on ecosystem workloads
    if let Some(ctx) = gpu {
        let mut cpu_gs = ScalarFieldGrid::new(grid, grid, grid, 1.0, None).unwrap();
        let u0 = cpu_gs.gs_u.front().to_vec();
        let v0 = cpu_gs.gs_v.front().to_vec();
        let t_cpu = Instant::now();
        for _ in 0..10 {
            cpu_gs
                .step_gray_scott(0.16, 0.08, 0.035, 0.065, 0.5, SimdBackend::Avx2Fma)
                .unwrap();
        }
        let cpu_gs_ms = t_cpu.elapsed().as_secs_f64() * 1e3;
        let (gu, gv, gt_gs) = ctx
            .gray_scott_3d(&u0, &v0, grid, grid, grid, 1.0, 0.16, 0.08, 0.035, 0.065, 0.5, 10)
            .unwrap();
        let gs_err = cpu_gs
            .gs_u
            .front()
            .iter()
            .zip(gu.iter())
            .chain(cpu_gs.gs_v.front().iter().zip(gv.iter()))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        let n_p = eng.pbd.count;
        let parts: Vec<GpuParticleState> = (0..n_p)
            .map(|i| GpuParticleState {
                pos_r: [eng.pbd.x[i], eng.pbd.y[i], eng.pbd.z[i], eng.pbd.radius[i]],
                vel_im: [eng.pbd.vx[i], eng.pbd.vy[i], eng.pbd.vz[i], eng.pbd.inv_mass[i]],
                force: [0.05, -0.02, 0.03, 0.0],
            })
            .collect();
        let (g_parts, gt_pbd) = ctx
            .pbd_integrate(&parts, 0.05, 0.96, eng.pbd.domain_size, 5)
            .unwrap();
        let mut cpu_p = parts.clone();
        for _ in 0..5 {
            for p in &mut cpu_p {
                let r = p.pos_r[3];
                let im = p.vel_im[3];
                for k in 0..3 {
                    p.vel_im[k] = (p.vel_im[k] + p.force[k] * 0.05 * im) * 0.96;
                    let np = p.pos_r[k] + p.vel_im[k] * 0.05;
                    let cl = np.clamp(r, (eng.pbd.domain_size[k] - r).max(r));
                    if cl != np {
                        p.vel_im[k] = -p.vel_im[k] * 0.25;
                    }
                    p.pos_r[k] = cl;
                }
            }
        }
        let pbd_err = cpu_p
            .iter()
            .zip(g_parts.iter())
            .map(|(a, b)| {
                (a.pos_r[0] - b.pos_r[0])
                    .abs()
                    .max((a.pos_r[1] - b.pos_r[1]).abs())
                    .max((a.pos_r[2] - b.pos_r[2]).abs())
            })
            .fold(0.0f32, f32::max);

        println!(
            "  GPU    : Gray-Scott {}^3 x10 parity max_err={:.2e} (CPU={:.2}ms vs GPU compute={:.2}ms)",
            grid,
            gs_err,
            cpu_gs_ms,
            gt_gs.compute_us / 1e3
        );
        println!(
            "  GPU    : PBD {} organisms x5 parity max_err={:.2e} (GPU compute={:.2}ms, e2e={:.2}ms)",
            n_p,
            pbd_err,
            gt_pbd.compute_us / 1e3,
            gt_pbd.total_us / 1e3
        );
    }

    // Seed initial spatial nutrient & thermal ecological niches and export initial t=0 colony mesh
    for &(rx, ry, rz, val) in &[
        (0.22, 0.28, 0.35, 2.4),
        (0.32, 0.25, 0.68, 2.2),
        (0.75, 0.72, 0.50, 2.4),
        (0.68, 0.75, 0.25, 2.2),
        (0.50, 0.50, 0.50, 2.0),
    ] {
        eng.fields
            .deposit_normalized(FieldKind::Nutrient, rx, ry, rz, val)
            .unwrap();
    }
    let (glb_init, rep_init) = eng.export_mesh_bytes(20, 0).unwrap();
    std::fs::write("ecosystem_t0.glb", &glb_init).expect("failed writing ecosystem_t0.glb");
    let grn_init = mean_grn_profile(&eng);
    let spec_init = eng.population.analyze_speciation(REPRODUCTIVE_ISOLATION_BITS);

    println!(
        "  Mesh 0 : ecosystem_t0.glb ({} bytes, {} tris, watertight={})",
        glb_init.len(),
        rep_init.triangle_count,
        rep_init.is_watertight
    );
    println!(
        "  Eco 0  : species={} | F_ST={:.3} | iso={:.2} | archetypes={:?}",
        spec_init.species_count,
        spec_init.fst_fixation_index,
        spec_init.reproductive_isolation_ratio,
        spec_init.archetype_counts
    );
    println!("----------------------------------------------------------------------------------------------------------------");
    println!(
        "{:>6} | {:<12} | {:>6} | {:>6} | {:>6} | {:>5} | {:>5} | {:>5} | {:>5} | {:>4} | {:>5} | {:>5} | {:>4}",
        "TICK", "REGIME", "POP", "DIVS", "DEATHS", "ATP", "NUTR", "SHEAR", "DIVRS", "SP", "F_ST", "ISO", "GEN"
    );
    println!("----------------------------------------------------------------------------------------------------------------");

    let mut trace_file = std::io::BufWriter::new(
        std::fs::File::create("ecosystem_trace.jsonl").expect("failed creating trace file"),
    );

    let nut_scale = (organisms as f32 / 1000.0).clamp(1.0, 14.0);
    let mut prev_divs = 0u32;
    let mut prev_report_tick = 0u32;
    let t_start = Instant::now();
    for t in 1..=ticks {
        let frac = (t as f32) / (ticks as f32);
        let (regime, lid_u, nut_rate, heat_hazard, phase_gain) = if frac < 0.20 {
            ("BLOOM", 0.55f32, 0.22f32, 0.10f32, 0.5f64)
        } else if frac < 0.45 {
            ("SHEAR_STORM", 2.80f32, 0.14f32, 1.35f32, 1.2f64)
        } else if frac < 0.70 {
            ("DROUGHT", 0.90f32, 0.03f32, 0.65f32, 0.9f64)
        } else {
            ("SPECIATION", 1.10f32, 0.18f32, 0.85f32, 1.3f64)
        };

        // Dynamic fluid boundary & spatially partitioned ecological niches (cool-calm vs warm-shear)
        eng.fluid.boundary = FluidBoundary::DrivenLid { lid_ux: lid_u };
        if t % 4 == 0 {
            let phase = (t as f32) * 0.05;
            // Niche A (cool, calm bottom-left)
            let ax = 0.24 + 0.08 * phase.cos();
            let ay = 0.25 + 0.08 * phase.sin();
            let az = 0.50 + 0.22 * (phase * 0.6).sin();
            eng.fields
                .deposit_normalized(FieldKind::Nutrient, ax, ay, az, nut_rate * nut_scale)
                .unwrap();
            // Niche B (warm, high-shear upper-right)
            let bx = 0.76 - 0.08 * phase.cos();
            let by = 0.78 - 0.08 * phase.sin();
            let bz = 0.50 - 0.22 * (phase * 0.6).sin();
            eng.fields
                .deposit_normalized(FieldKind::Nutrient, bx, by, bz, nut_rate * nut_scale)
                .unwrap();
            if heat_hazard > 0.0 {
                eng.fields
                    .deposit_normalized(FieldKind::Heat, bx, by, 0.5, heat_hazard * 1.4)
                    .unwrap();
            }
        }

        // Native JIT kernel modulates evolutionary mutation rate from live environmental stress
        let mut_rate = jit_hazard.call(
            eng.telemetry.mean_shear as f64,
            eng.telemetry.mean_heat as f64,
            eng.telemetry.mean_nutrient as f64,
            phase_gain,
        );
        eng.config.base_mutation_rate = mut_rate;

        let tel = eng.step(1).expect("simulation tick failed");

        if t == 1 || t % report_every == 0 || t == ticks {
            let grn = mean_grn_profile(&eng);
            let spec = eng.population.analyze_speciation(REPRODUCTIVE_ISOLATION_BITS);
            let dt_ticks = (t - prev_report_tick).max(1);
            let window_div_rate = (tel.total_divisions.saturating_sub(prev_divs)) as f64
                / (dt_ticks as f64 * tel.population.max(1) as f64);
            prev_divs = tel.total_divisions;
            prev_report_tick = t;
            let live_now = eng.population.total_atp();
            let err_now = (live_now - eng.population.ledger.expected_live_atp()).abs();

            println!(
                "{:>6} | {:<12} | {:>6} | {:>6} | {:>6} | {:>5.3} | {:>5.3} | {:>5.3} | {:>5.3} | {:>4} | {:>5.3} | {:>5.2} | {:>4}",
                tel.tick,
                regime,
                tel.population,
                tel.total_divisions,
                tel.total_deaths,
                tel.mean_atp,
                tel.mean_nutrient,
                tel.mean_shear,
                tel.genetic_diversity,
                spec.species_count,
                spec.fst_fixation_index,
                spec.reproductive_isolation_ratio,
                spec.max_generation
            );
            let _ = writeln!(
                trace_file,
                "{{\"tick\":{},\"regime\":\"{}\",\"pop\":{},\"divisions\":{},\"deaths\":{},\"div_rate\":{:.6},\"predations\":{},\"plasmids\":{},\"mean_atp\":{:.4},\"atp_err\":{:.3e},\"mean_nutrient\":{:.4},\"mean_shear\":{:.4},\"diversity\":{:.4},\"species\":{},\"shannon_sp\":{:.2},\"fst\":{:.4},\"iso_ratio\":{:.4},\"max_gen\":{},\"archetypes\":{:?},\"entanglement\":{:.2},\"grn\":[{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3}]}}",
                tel.tick,
                regime,
                tel.population,
                tel.total_divisions,
                tel.total_deaths,
                window_div_rate,
                eng.population.total_predation_events,
                eng.population.total_plasmid_transfers,
                tel.mean_atp,
                err_now,
                tel.mean_nutrient,
                tel.mean_shear,
                tel.genetic_diversity,
                spec.species_count,
                spec.effective_species_shannon,
                spec.fst_fixation_index,
                spec.reproductive_isolation_ratio,
                spec.max_generation,
                spec.archetype_counts,
                tel.entanglement_entropy,
                grn[0], grn[1], grn[2], grn[3], grn[4], grn[5], grn[6], grn[7]
            );
        }
    }
    let _ = trace_file.flush();
    let elapsed_s = t_start.elapsed().as_secs_f64();

    // Final ATP ledger verification, speciation analysis & evolved 3D mesh export
    let live_atp = eng.population.total_atp();
    let ledger_atp = eng.population.ledger.expected_live_atp();
    let grn_final = mean_grn_profile(&eng);
    let spec_final = eng.population.analyze_speciation(REPRODUCTIVE_ISOLATION_BITS);
    let (glb_end, rep_end) = eng.export_mesh_bytes(24, 0).unwrap();
    std::fs::write("ecosystem_evolved.glb", &glb_end).expect("failed writing ecosystem_evolved.glb");

    println!("================================================================================");
    println!("  ECOSYSTEM EXPERIMENT COMPLETE");
    println!(
        "  Runtime     : {:.2} s ({:.1} ticks/s, {:.2} ms/tick)",
        elapsed_s,
        (ticks as f64) / elapsed_s.max(1e-6),
        (elapsed_s * 1e3) / (ticks as f64)
    );
    println!(
        "  Demographics: final_pop={} | divisions={} | deaths={} | predations={} | plasmid_transfers={}",
        eng.telemetry.population,
        eng.telemetry.total_divisions,
        eng.telemetry.total_deaths,
        eng.population.total_predation_events,
        eng.population.total_plasmid_transfers
    );
    println!(
        "  Speciation  : species={} (Shannon_eff={:.2}) | F_ST={:.3} | iso_ratio={:.3} | intra={:.3} vs inter={:.3} | max_gen={}",
        spec_final.species_count,
        spec_final.effective_species_shannon,
        spec_final.fst_fixation_index,
        spec_final.reproductive_isolation_ratio,
        spec_final.mean_intra_species_distance,
        spec_final.mean_inter_species_distance,
        spec_final.max_generation
    );
    println!(
        "  Behavior    : archetypes [Forager,Biofilm,Symbiont,Predator]={:?} | heat_sd={:.3} | shear_sd={:.3} | div_thresh_sd={:.3}",
        spec_final.archetype_counts,
        spec_final.trait_std_heat,
        spec_final.trait_std_shear,
        spec_final.trait_std_divide_thresh
    );
    println!(
        "  Physics/Q   : max_div={:.5} | entanglement={:.2} ebits | ATP_conservation_err={:.2e}",
        eng.telemetry.max_divergence,
        eng.telemetry.entanglement_entropy,
        (live_atp - ledger_atp).abs()
    );
    println!(
        "  GRN Shift   : uptake(G0) {:.3}->{:.3} | adhesion(G3) {:.3}->{:.3} | stress(G5) {:.3}->{:.3} | dormancy(G7) {:.3}->{:.3}",
        grn_init[0], grn_final[0], grn_init[3], grn_final[3], grn_init[5], grn_final[5], grn_init[7], grn_final[7]
    );
    println!(
        "  Outputs     : ecosystem_t0.glb | ecosystem_evolved.glb ({} tris, watertight={}) | ecosystem_trace.jsonl",
        rep_end.triangle_count,
        rep_end.is_watertight
    );
    println!("================================================================================");
}
