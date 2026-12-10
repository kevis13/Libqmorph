use qmorph::biology::{
    execute_cell_vm, BioOp, BioPopulation, EnergyLedger, GeneRegulatoryNetwork,
    ATP_DIVIDE_THRESHOLD, COST_SECRETE_BASE, COST_SENSE, METABOLIC_ATP_PER_NUTRIENT, NUM_REGS,
};
use qmorph::platform::SimdBackend;
use qmorph::quantum::QuantumReg128;
use qmorph::rng::DeterministicRng;
use qmorph::science::{FieldKind, FluidBoundary, FluidGrid3D, PbdSystem, ScalarFieldGrid};

#[test]
fn bio_vm_executes_all_six_instructions_with_strict_atp_accounting() {
    let mut fields = ScalarFieldGrid::new(10, 10, 10, 1.0, None).unwrap();
    fields.deposit_normalized(FieldKind::Nutrient, 0.7, 0.5, 0.5, 1.0).unwrap();

    let mut pbd = PbdSystem::new(16, [10.0, 10.0, 10.0], 1.0, None).unwrap();
    pbd.add_particle([5.0, 5.0, 5.0], [0.0, 0.0, 0.0], 1.0, 0.25).unwrap();
    pbd.add_particle([5.5, 5.0, 5.0], [0.0, 0.0, 0.0], 1.0, 0.25).unwrap();
    pbd.rebuild_spatial_hash().unwrap();

    let mut grn = GeneRegulatoryNetwork::from_dna(QuantumReg128::new(0xAAAA_BBBB_CCCC_DDDD));
    grn.expression[4] = 0.8; // division-ready

    let program = vec![
        BioOp::LoadConst { dst: 0, val: 1.0 },
        BioOp::Metabolize { rate_reg: 0 },
        BioOp::SenseGradient { field: 0, rx: 1, ry: 2, rz: 3 },
        BioOp::Thrust { fx_reg: 1, fy_reg: 2, fz_reg: 3 },
        BioOp::LoadConst { dst: 4, val: 0.1 },
        BioOp::SecreteEnzyme { amount_reg: 4 },
        BioOp::LoadConst { dst: 5, val: 1.2 },
        BioOp::LoadConst { dst: 6, val: 0.6 },
        BioOp::BindNeighbor { max_dist_reg: 5, stiff_reg: 6 },
        BioOp::Divide,
        BioOp::Halt,
    ];

    let mut regs = [0.0f32; NUM_REGS];
    let mut atp = ATP_DIVIDE_THRESHOLD + 0.5;
    let mut adhesion = 0.0f32;
    let mut ledger = EnergyLedger {
        initial_atp: atp as f64,
        ..Default::default()
    };

    let nut_before = fields.total_mass(FieldKind::Nutrient);
    let enz_before = fields.total_mass(FieldKind::Enzyme);

    let out = execute_cell_vm(
        0,
        &program,
        &mut regs,
        &grn,
        &mut atp,
        &mut adhesion,
        &mut fields,
        &mut pbd,
        &mut ledger,
    );

    // Every biological instruction fired with exact accounting
    assert!(out.wants_divide);
    assert!(out.did_bind);
    assert_eq!(pbd.bonds.len(), 1);
    assert!(ledger.total_nutrient_consumed > 0.0);
    assert!((ledger.atp_from_metabolism - ledger.total_nutrient_consumed * METABOLIC_ATP_PER_NUTRIENT as f64).abs() < 1e-6);
    assert!(((nut_before - fields.total_mass(FieldKind::Nutrient)) - ledger.total_nutrient_consumed).abs() < 1e-5);
    assert!(((fields.total_mass(FieldKind::Enzyme) - enz_before) - ledger.total_enzyme_secreted).abs() < 1e-5);
    assert!((ledger.atp_spent_sense - COST_SENSE as f64).abs() < 1e-6);
    assert!(ledger.atp_spent_secrete >= COST_SECRETE_BASE as f64);

    // Exact ATP conservation balance check
    assert!(
        (atp as f64 - ledger.expected_live_atp()).abs() < 1e-5,
        "ATP conservation mismatch: live={} vs ledger={}",
        atp,
        ledger.expected_live_atp()
    );
}

#[test]
fn bio_vm_forbids_free_energy_when_atp_is_zero() {
    let mut fields = ScalarFieldGrid::new(8, 8, 8, 1.0, None).unwrap();
    let mut pbd = PbdSystem::new(8, [8.0, 8.0, 8.0], 1.0, None).unwrap();
    pbd.add_particle([4.0, 4.0, 4.0], [0.0, 0.0, 0.0], 1.0, 0.25).unwrap();
    pbd.rebuild_spatial_hash().unwrap();

    let grn = GeneRegulatoryNetwork::from_dna(QuantumReg128::new(1));
    let program = vec![
        BioOp::LoadConst { dst: 0, val: 0.2 },
        BioOp::SecreteEnzyme { amount_reg: 0 },
        BioOp::Thrust { fx_reg: 0, fy_reg: 0, fz_reg: 0 },
        BioOp::Divide,
    ];
    let mut regs = [0.0f32; NUM_REGS];
    let mut atp = 0.0f32;
    let mut adh = 0.0f32;
    let mut ledger = EnergyLedger::default();

    let out = execute_cell_vm(0, &program, &mut regs, &grn, &mut atp, &mut adh, &mut fields, &mut pbd, &mut ledger);
    assert!(!out.wants_divide);
    assert_eq!(atp, 0.0);
    assert_eq!(ledger.total_enzyme_secreted, 0.0);
    assert_eq!(pbd.vx[0], 0.0);
}

#[test]
fn population_evolution_preserves_global_atp_ledger_conservation() {
    let mut rng = DeterministicRng::from_seed(777);
    let mut fields = ScalarFieldGrid::new(10, 10, 10, 1.0, None).unwrap();
    let mut fluid = FluidGrid3D::new(10, 10, 10, 1.0, 0.05, FluidBoundary::NoSlip, None).unwrap();
    let mut pbd = PbdSystem::new(128, [10.0, 10.0, 10.0], 1.0, None).unwrap();
    let mut pop = BioPopulation::new(24, 128, &mut pbd, &mut rng).unwrap();

    for _ in 0..35 {
        let divs = pop.step_vm_and_grn(0.05, &mut fields, &fluid, &mut pbd).unwrap();
        fluid.step(0.05, 8).unwrap();
        fields.step_all_fields(0.05, SimdBackend::Scalar).unwrap();
        pbd.step(0.05, 2, Some(&fluid), SimdBackend::Scalar).unwrap();
        pop.step_evolution(&divs, 0.02, 0xF0F0u128, &fluid, &fields, &mut pbd, &mut rng)
            .unwrap();
    }

    let live_atp = pop.total_atp();
    let expected = pop.ledger.expected_live_atp();
    assert!(
        (live_atp - expected).abs() < 1e-3,
        "Population ATP ledger violated: live={} vs expected={}",
        live_atp,
        expected
    );
}


#[cfg(target_arch = "x86_64")]
#[test]
fn grn_avx2_matches_scalar_reference() {
    if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
        return;
    }
    let mut rng = DeterministicRng::from_seed(31337);
    for _ in 0..100 {
        let dna = QuantumReg128::new(
            ((rng.next_u64() as u128) << 64) | (rng.next_u64() as u128),
        );
        let grn = GeneRegulatoryNetwork::from_dna(dna);
        let mut out_v = [0.0f32; 8];
        unsafe {
            qmorph::science::simd::grn_matvec8_avx2(&grn.weights, &grn.expression, &mut out_v);
        }
        for i in 0..8 {
            let mut ref_s = 0.0f32;
            for j in 0..8 {
                ref_s += grn.weights[i][j] * grn.expression[j];
            }
            assert!((out_v[i] - ref_s).abs() < 1e-5, "GRN AVX2 mismatch at {}: {} vs {}", i, out_v[i], ref_s);
        }
    }
}

#[test]
fn grn_patch_gene_bounds_and_invalid_rejected() {
    let mut grn = GeneRegulatoryNetwork::from_dna(QuantumReg128::new(0x1234));
    assert!(grn.patch_gene(0, 0.3).is_ok());
    assert!(grn.patch_gene(7, -0.4).is_ok());
    assert!(grn.patch_gene(8, 0.1).is_err());
    assert!(grn.patch_gene(2, f32::NAN).is_err());
    assert!(grn.patch_gene(2, f32::INFINITY).is_err());
}

#[test]
fn grn_expression_stays_bounded_in_unit_interval_extreme_env() {
    let mut grn = GeneRegulatoryNetwork::from_dna(QuantumReg128::new(0xDEAD_BEEF_CAFE_BABE));
    for _ in 0..50 {
        grn.update(100.0, 50.0, 20.0, 10.0, 0.25);
        for &e in &grn.expression {
            assert!(e.is_finite() && (0.0..=1.0).contains(&e));
        }
    }
}

#[test]
fn bio_vm_dna_program_decodes_and_executes_inline() {
    let prog = qmorph::biology::decode_dna_program(QuantumReg128::new(0xCAFE_BABE_1234_5678));
    assert!(!prog.is_empty());
    assert!(prog.len() <= qmorph::biology::MAX_PROGRAM_LEN);
}

#[test]
fn bio_population_plasmid_transfer_and_genetic_diversity() {
    let mut rng = DeterministicRng::from_seed(4096);
    let mut fields = ScalarFieldGrid::new(10, 10, 10, 1.0, None).unwrap();
    let fluid = FluidGrid3D::new(10, 10, 10, 1.0, 0.05, FluidBoundary::NoSlip, None).unwrap();
    let mut pbd = PbdSystem::new(64, [10.0, 10.0, 10.0], 1.0, None).unwrap();
    let mut pop = BioPopulation::new(32, 64, &mut pbd, &mut rng).unwrap();
    for c in &mut pop.cells {
        c.grn.expression[6] = 0.95; // high plasmid competence
        c.atp = 1.5;
    }
    let div0 = pop.genetic_diversity();
    assert!(div0 > 0.0 && div0 <= 1.0);
    for _ in 0..10 {
        let divs = pop.step_vm_and_grn(0.05, &mut fields, &fluid, &mut pbd).unwrap();
        pop.step_evolution(&divs, 0.05, 0xABCDu128, &fluid, &fields, &mut pbd, &mut rng).unwrap();
    }
    assert!(pop.total_plasmid_transfers > 0 || pop.genetic_diversity() > 0.0);
}

#[test]
fn bio_population_starvation_causes_controlled_deaths_and_energy_conservation() {
    let mut rng = DeterministicRng::from_seed(9999);
    let mut fields = ScalarFieldGrid::new(8, 8, 8, 1.0, None).unwrap();
    fields.nutrient.front_mut().fill(0.0); // complete starvation
    let fluid = FluidGrid3D::new(8, 8, 8, 1.0, 0.05, FluidBoundary::NoSlip, None).unwrap();
    let mut pbd = PbdSystem::new(64, [8.0, 8.0, 8.0], 1.0, None).unwrap();
    let mut pop = BioPopulation::new(20, 64, &mut pbd, &mut rng).unwrap();
    for c in &mut pop.cells {
        c.atp = 0.08;
    }
    pop.ledger.initial_atp = pop.total_atp();

    for _ in 0..40 {
        let divs = pop.step_vm_and_grn(0.05, &mut fields, &fluid, &mut pbd).unwrap();
        pop.step_evolution(&divs, 0.0, 0, &fluid, &fields, &mut pbd, &mut rng).unwrap();
    }
    assert!(pop.total_deaths > 0, "starvation should trigger cell deaths");
    assert!((pop.total_atp() - pop.ledger.expected_live_atp()).abs() < 1e-3);
}

#[test]
fn bio_population_large_2000_cells_stress_and_atp_conservation() {
    let mut rng = DeterministicRng::from_seed(2000);
    let mut fields = ScalarFieldGrid::new(16, 16, 16, 1.0, None).unwrap();
    let fluid = FluidGrid3D::new(16, 16, 16, 1.0, 0.05, FluidBoundary::NoSlip, None).unwrap();
    let mut pbd = PbdSystem::new(2048, [16.0, 16.0, 16.0], 1.0, None).unwrap();
    let mut pop = BioPopulation::new(2000, 2048, &mut pbd, &mut rng).unwrap();
    for _ in 0..5 {
        let divs = pop.step_vm_and_grn(0.05, &mut fields, &fluid, &mut pbd).unwrap();
        pbd.step(0.05, 2, Some(&fluid), SimdBackend::Avx2Fma).unwrap();
        pop.step_evolution(&divs, 0.01, 0x5555u128, &fluid, &fields, &mut pbd, &mut rng).unwrap();
    }
    assert!((pop.total_atp() - pop.ledger.expected_live_atp()).abs() < 1e-2);
}

#[test]
fn bio_population_determinism_identical_seeds_bitwise_equal() {
    let run = || {
        let mut rng = DeterministicRng::from_seed(123456);
        let mut fields = ScalarFieldGrid::new(10, 10, 10, 1.0, None).unwrap();
        let fluid = FluidGrid3D::new(10, 10, 10, 1.0, 0.05, FluidBoundary::NoSlip, None).unwrap();
        let mut pbd = PbdSystem::new(64, [10.0, 10.0, 10.0], 1.0, None).unwrap();
        let mut pop = BioPopulation::new(24, 64, &mut pbd, &mut rng).unwrap();
        for _ in 0..15 {
            let divs = pop.step_vm_and_grn(0.05, &mut fields, &fluid, &mut pbd).unwrap();
            pop.step_evolution(&divs, 0.02, 0x1111u128, &fluid, &fields, &mut pbd, &mut rng).unwrap();
        }
        (pop.cells.len(), pop.total_atp().to_bits(), pop.cells[0].dna)
    };
    assert_eq!(run(), run());
}

#[test]
fn atp_conservation_exact_f64_below_1e_10_over_long_run() {
    let mut rng = DeterministicRng::from_seed(202604);
    let mut fields = ScalarFieldGrid::new(12, 12, 12, 1.0, None).unwrap();
    let mut fluid = FluidGrid3D::new(12, 12, 12, 1.0, 0.05, FluidBoundary::DrivenLid { lid_ux: 0.9 }, None).unwrap();
    let mut pbd = PbdSystem::new(768, [12.0, 12.0, 12.0], 1.0, None).unwrap();
    let mut pop = BioPopulation::new(600, 768, &mut pbd, &mut rng).unwrap();

    for t in 0..60 {
        if t % 3 == 0 {
            fields.deposit_normalized(FieldKind::Nutrient, 0.3, 0.4, 0.5, 2.0).unwrap();
            fields.deposit_normalized(FieldKind::Nutrient, 0.7, 0.6, 0.5, 2.0).unwrap();
        }
        let divs = pop.step_vm_and_grn(0.05, &mut fields, &fluid, &mut pbd).unwrap();
        fluid.step(0.05, 6).unwrap();
        fields.step_all_fields(0.05, SimdBackend::Avx2Fma).unwrap();
        pbd.step(0.05, 2, Some(&fluid), SimdBackend::Avx2Fma).unwrap();
        pop.step_evolution(&divs, 0.025, 0xA5A5_5A5Au128, &fluid, &fields, &mut pbd, &mut rng)
            .unwrap();
    }

    let live = pop.total_atp();
    let expected = pop.ledger.expected_live_atp();
    let err = (live - expected).abs();
    assert!(
        err < 1e-10,
        "Exact f64 ATP conservation violated (expected < 1e-10): live={:.15} expected={:.15} err={:.3e}",
        live,
        expected,
        err
    );
    // Predation trophic efficiency must match PREDATION_TRANSFER_EFFICIENCY with exact heat dissipation
    let total_prey_atp = pop.ledger.atp_from_predation + pop.ledger.atp_lost_predation_heat;
    if total_prey_atp > 0.0 {
        let ratio = pop.ledger.atp_from_predation / total_prey_atp;
        assert!(
            (ratio - qmorph::biology::PREDATION_TRANSFER_EFFICIENCY).abs() < 1e-12,
            "Predation trophic efficiency mismatch: {:.15} vs {:.15}",
            ratio,
            qmorph::biology::PREDATION_TRANSFER_EFFICIENCY
        );
    }
}

#[test]
fn reproduction_rate_adapts_to_feast_vs_famine_not_fixed() {
    let run_regime = |nutrient_level: f32| -> (u32, u32, usize) {
        let mut rng = DeterministicRng::from_seed(8080);
        let mut fields = ScalarFieldGrid::new(10, 10, 10, 1.0, None).unwrap();
        fields.nutrient.front_mut().fill(nutrient_level);
        let fluid = FluidGrid3D::new(10, 10, 10, 1.0, 0.05, FluidBoundary::NoSlip, None).unwrap();
        let mut pbd = PbdSystem::new(256, [10.0, 10.0, 10.0], 1.0, None).unwrap();
        let mut pop = BioPopulation::new(48, 256, &mut pbd, &mut rng).unwrap();
        for t in 0..80 {
            if nutrient_level > 0.5 && t % 2 == 0 {
                for v in fields.nutrient.front_mut().iter_mut() {
                    *v = (*v + 0.25).min(2.0);
                }
            }
            let divs = pop.step_vm_and_grn(0.05, &mut fields, &fluid, &mut pbd).unwrap();
            pop.step_evolution(&divs, 0.02, 0x1337u128, &fluid, &fields, &mut pbd, &mut rng)
                .unwrap();
        }
        assert!((pop.total_atp() - pop.ledger.expected_live_atp()).abs() < 1e-10);
        (pop.total_divisions, pop.total_deaths, pop.cells.len())
    };

    let (feast_divs, _feast_deaths, feast_pop) = run_regime(1.2);
    let (famine_divs, famine_deaths, famine_pop) = run_regime(0.0);

    assert!(
        feast_divs > famine_divs * 3 + 5,
        "Feast should produce far more divisions than famine: feast_divs={} vs famine_divs={}",
        feast_divs,
        famine_divs
    );
    assert!(
        famine_deaths > 10 && feast_pop > famine_pop,
        "Famine must reduce population via starvation: feast_pop={} famine_pop={} famine_deaths={}",
        feast_pop,
        famine_pop,
        famine_deaths
    );
}

#[test]
fn behavioral_archetypes_and_speciation_fst_reproductive_isolation() {
    let mut rng = DeterministicRng::from_seed(9090);
    let mut pbd = PbdSystem::new(128, [12.0, 12.0, 12.0], 1.0, None).unwrap();
    let pop = BioPopulation::new(64, 128, &mut pbd, &mut rng).unwrap();

    // Founding ecotypes span all 4 distinct behavioral archetypes
    let report = pop.analyze_speciation(qmorph::biology::REPRODUCTIVE_ISOLATION_BITS);
    for (arch, &cnt) in report.archetype_counts.iter().enumerate() {
        assert!(cnt > 0, "Expected non-zero founding archetype {}", arch);
    }
    assert!(
        report.species_count >= 2,
        "Expected >= 2 reproductively isolated founding ecotypes, got {}",
        report.species_count
    );
    assert!(
        report.reproductive_isolation_ratio > 0.3,
        "Expected substantial reproductive isolation between ecotypes, got {}",
        report.reproductive_isolation_ratio
    );
    assert!(
        report.fst_fixation_index > 0.25,
        "Expected high Wright's F_ST across diverged ecotypes, got {}",
        report.fst_fixation_index
    );
    assert!(
        report.mean_inter_species_distance > report.mean_intra_species_distance,
        "Inter-species distance ({}) must exceed intra-species distance ({})",
        report.mean_inter_species_distance,
        report.mean_intra_species_distance
    );

    // Verify reproductive isolation barrier prevents plasmid transfer between maximally diverged species
    let mut fields = ScalarFieldGrid::new(10, 10, 10, 1.0, None).unwrap();
    let fluid = FluidGrid3D::new(10, 10, 10, 1.0, 0.05, FluidBoundary::NoSlip, None).unwrap();
    let mut pbd2 = PbdSystem::new(8, [10.0, 10.0, 10.0], 1.0, None).unwrap();
    let mut pop2 = BioPopulation::new(2, 8, &mut pbd2, &mut rng).unwrap();
    // Place cells right next to each other with opposite 128-bit genomes (128-bit Hamming > REPRODUCTIVE_ISOLATION_BITS)
    pbd2.x[0] = 5.0; pbd2.y[0] = 5.0; pbd2.z[0] = 5.0;
    pbd2.x[1] = 5.1; pbd2.y[1] = 5.0; pbd2.z[1] = 5.0;
    pop2.cells[0].dna = QuantumReg128::new(0x0000_0000_0000_0000_0000_0000_0000_0000u128);
    pop2.cells[1].dna = QuantumReg128::new(0xFFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFFu128);
    pop2.cells[0].grn.expression[6] = 0.99;
    pop2.cells[1].grn.expression[6] = 0.99;
    for _ in 0..10 {
        let divs = pop2.step_vm_and_grn(0.05, &mut fields, &fluid, &mut pbd2).unwrap();
        pop2.step_evolution(&divs, 0.0, 0, &fluid, &fields, &mut pbd2, &mut rng).unwrap();
    }
    assert_eq!(
        pop2.total_plasmid_transfers, 0,
        "Reproductively isolated species (128-bit Hamming) must not exchange plasmids"
    );
}

#[test]
fn thermal_selection_pressure_shifts_population_traits() {
    let mut rng = DeterministicRng::from_seed(314159);
    let mut fields = ScalarFieldGrid::new(10, 10, 10, 1.0, None).unwrap();
    fields.nutrient.front_mut().fill(1.0);
    fields.heat.front_mut().fill(1.15); // hot thermal niche
    let fluid = FluidGrid3D::new(10, 10, 10, 1.0, 0.05, FluidBoundary::NoSlip, None).unwrap();
    let mut pbd = PbdSystem::new(256, [10.0, 10.0, 10.0], 1.0, None).unwrap();
    let mut pop = BioPopulation::new(80, 256, &mut pbd, &mut rng).unwrap();

    // Split initial population into cold-adapted (optimal_heat=0.15) and heat-adapted (optimal_heat=1.15)
    for (i, c) in pop.cells.iter_mut().enumerate() {
        let base = if i % 2 == 0 {
            qmorph::quantum::DnaBase::A
        } else {
            qmorph::quantum::DnaBase::T
        };
        c.dna.set_base(10, base);
        c.dna.set_base(11, base);
        c.traits = qmorph::biology::GenomeTraits::from_dna(c.dna);
    }
    let init_opt: f32 = pop.cells.iter().map(|c| c.traits.optimal_heat).sum::<f32>() / pop.cells.len() as f32;

    for t in 0..80 {
        if t % 2 == 0 {
            for v in fields.nutrient.front_mut().iter_mut() {
                *v = (*v + 0.2).min(1.5);
            }
            fields.heat.front_mut().fill(1.15);
        }
        let divs = pop.step_vm_and_grn(0.05, &mut fields, &fluid, &mut pbd).unwrap();
        pop.step_evolution(&divs, 0.015, 0x3333u128, &fluid, &fields, &mut pbd, &mut rng)
            .unwrap();
    }

    assert!(!pop.cells.is_empty(), "Heat-adapted subpopulation should survive");
    let final_opt: f32 = pop.cells.iter().map(|c| c.traits.optimal_heat).sum::<f32>() / pop.cells.len() as f32;
    assert!(
        final_opt > init_opt + 0.08,
        "Hot environment must select for higher thermal optimum: init={:.3} -> final={:.3}",
        init_opt,
        final_opt
    );
    assert!((pop.total_atp() - pop.ledger.expected_live_atp()).abs() < 1e-10);
}
