use qmorph::quantum::{
    feynman_amplitude_exact, feynman_amplitude_sampled, DnaBase, QuantumGate, QuantumReg128,
    QuantumReg64, StabilizerTableau, StateVector,
};
use qmorph::rng::DeterministicRng;

#[test]
fn dna_register_64_and_128_roundtrip_and_mutation() {
    let seq64 = "ACGTACGTACGTACGTACGTACGTACGTACGT";
    let r64 = QuantumReg64::encode_dna(seq64).unwrap();
    assert_eq!(r64.decode_dna(32), seq64);
    assert_eq!(r64.dna_complement().decode_dna(4), "TGCA");

    let seq128 = "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT";
    let mut r128a = QuantumReg128::encode_dna(seq128).unwrap();
    let mut r128b = r128a;
    assert_eq!(r128a.decode_dna(64), seq128);
    assert_eq!(r128a.get_base(0), DnaBase::A);
    assert_eq!(r128a.get_base(3), DnaBase::T);

    // Deterministic seeded mutation
    let mut rng_a = DeterministicRng::from_seed(42);
    let mut rng_b = DeterministicRng::from_seed(42);
    let m_a = r128a.apply_environmental_mutation(0.05, 0.8, 0.5, &mut rng_a);
    let m_b = r128b.apply_environmental_mutation(0.05, 0.8, 0.5, &mut rng_b);
    assert_eq!(m_a, m_b);
    assert_eq!(r128a, r128b);
    assert!(m_a > 0);
}

#[test]
fn stabilizer_matches_statevector_on_random_clifford_circuits() {
    let mut rng = DeterministicRng::from_seed(20261127);

    for trial in 0..40 {
        let n = 2 + (trial % 5); // 2..6 qubits
        let mut tab = StabilizerTableau::new(n).unwrap();
        let mut sv = StateVector::new(n).unwrap();

        for _ in 0..25 {
            let g = rng.gen_range_usize(8);
            let q0 = rng.gen_range_usize(n);
            let mut q1 = rng.gen_range_usize(n);
            if q1 == q0 {
                q1 = (q0 + 1) % n;
            }
            match g {
                0 => { tab.h(q0).unwrap(); sv.h(q0).unwrap(); }
                1 => { tab.s(q0).unwrap(); sv.s(q0).unwrap(); }
                2 => { tab.sdg(q0).unwrap(); sv.sdg(q0).unwrap(); }
                3 => { tab.x(q0).unwrap(); sv.x(q0).unwrap(); }
                4 => { tab.y(q0).unwrap(); sv.y(q0).unwrap(); }
                5 => { tab.z(q0).unwrap(); sv.z(q0).unwrap(); }
                6 => { tab.cnot(q0, q1).unwrap(); sv.cnot(q0, q1).unwrap(); }
                _ => { tab.cz(q0, q1).unwrap(); sv.cz(q0, q1).unwrap(); }
            }
        }

        // Compare exact <Z_q> expectation values and single-qubit entanglement entropy
        for q in 0..n {
            let ez_tab = tab.expect_z(q).unwrap();
            let ez_sv = sv.expect_z(q).unwrap();
            assert!(
                (ez_tab - ez_sv).abs() < 1e-10,
                "trial {} qubit {}: tab <Z>={} != sv <Z>={}",
                trial,
                q,
                ez_tab,
                ez_sv
            );
            let ent_tab = tab.bipartite_entanglement_entropy(&[q]).unwrap();
            let ent_sv = sv.single_qubit_entropy(q).unwrap();
            assert!(
                (ent_tab - ent_sv).abs() < 1e-8,
                "trial {} qubit {}: tab S={} != sv S={}",
                trial,
                q,
                ent_tab,
                ent_sv
            );
        }
    }
}

#[test]
fn stabilizer_128_qubit_bell_chain_entanglement_and_measurement() {
    let mut tab = StabilizerTableau::new(128).unwrap();
    for i in (0..128).step_by(2) {
        tab.h(i).unwrap();
        tab.cnot(i, i + 1).unwrap();
    }
    // Even qubits {0, 2, 4, ..., 126} share 64 Bell pairs with odd qubits -> S_A == 64.0 ebits
    let evens: Vec<usize> = (0..128).step_by(2).collect();
    let entropy = tab.bipartite_entanglement_entropy(&evens).unwrap();
    assert!((entropy - 64.0).abs() < 1e-9);

    // Measuring qubit 0 collapses qubit 1 deterministically to the same outcome
    let mut rng = DeterministicRng::from_seed(77);
    let (m0, rand0) = tab.measure_z(0, &mut rng).unwrap();
    let (m1, rand1) = tab.measure_z(1, &mut rng).unwrap();
    assert!(rand0);
    assert!(!rand1);
    assert_eq!(m0, m1);
}

#[test]
fn feynman_path_integral_matches_statevector_on_non_clifford_circuit() {
    let gates = vec![
        QuantumGate::H(0),
        QuantumGate::T(0),
        QuantumGate::Cnot(0, 1),
        QuantumGate::Ry(1, 0.73),
        QuantumGate::Rz(0, 1.15),
        QuantumGate::H(2),
        QuantumGate::Cz(1, 2),
        QuantumGate::Rx(2, 0.42),
    ];

    let mut sv = StateVector::new(3).unwrap();
    for &g in &gates {
        match g {
            QuantumGate::H(q) => sv.h(q).unwrap(),
            QuantumGate::T(q) => sv.t(q).unwrap(),
            QuantumGate::Cnot(a, b) => sv.cnot(a, b).unwrap(),
            QuantumGate::Cz(a, b) => sv.cz(a, b).unwrap(),
            QuantumGate::Rx(q, t) => sv.rx(q, t).unwrap(),
            QuantumGate::Ry(q, t) => sv.ry(q, t).unwrap(),
            QuantumGate::Rz(q, t) => sv.rz(q, t).unwrap(),
            _ => {}
        }
    }
    assert!((sv.norm_sq() - 1.0).abs() < 1e-12);

    // Exact Feynman path integral matches every basis amplitude to 1e-12
    for basis in 0..8usize {
        let exact = feynman_amplitude_exact(&gates, 0, basis as u128, 1024).unwrap();
        let ref_amp = sv.amplitude(basis);
        assert!(
            (exact.re - ref_amp.re).abs() < 1e-12 && (exact.im - ref_amp.im).abs() < 1e-12,
            "basis {}: feynman {:?} != sv {:?}",
            basis,
            exact,
            ref_amp
        );
    }

    // Importance-sampled Feynman estimator agrees within 4 standard errors
    let mut rng = DeterministicRng::from_seed(999);
    let (est, stderr) = feynman_amplitude_sampled(&gates, 0, 5, 4000, &mut rng).unwrap();
    let ref5 = sv.amplitude(5);
    let err = ((est.re - ref5.re).powi(2) + (est.im - ref5.im).powi(2)).sqrt();
    assert!(
        err <= 4.0 * stderr + 0.02,
        "sampled error {} exceeded tolerance (stderr={})",
        err,
        stderr
    );
}


#[test]
fn ghz_states_n3_to_n10_entanglement_and_parity_correlations() {
    let mut rng = DeterministicRng::from_seed(314159);
    for n in 3..=10 {
        let mut tab = StabilizerTableau::new(n).unwrap();
        tab.h(0).unwrap();
        for q in 0..(n - 1) {
            tab.cnot(q, q + 1).unwrap();
        }
        // Every non-trivial bipartition of a GHZ state has exactly 1.0 ebit of entanglement
        for cut in 1..n {
            let sub: Vec<usize> = (0..cut).collect();
            let s = tab.bipartite_entanglement_entropy(&sub).unwrap();
            assert!((s - 1.0).abs() < 1e-9, "GHZ({}) cut {} entropy={} != 1.0", n, cut, s);
        }
        // Measuring qubit 0 collapses all remaining qubits to the exact same bit deterministically
        let (m0, r0) = tab.measure_z(0, &mut rng).unwrap();
        assert!(r0, "first GHZ measurement must be random");
        for q in 1..n {
            let (mq, rq) = tab.measure_z(q, &mut rng).unwrap();
            assert!(!rq, "subsequent GHZ measurement must be deterministic");
            assert_eq!(mq, m0, "GHZ({}) qubit {} disagreed with qubit 0", n, q);
        }
    }
}

#[test]
fn bell_states_all_four_phi_psi_exact_correlations() {
    let mut rng = DeterministicRng::from_seed(112358);
    // 0: Phi+, 1: Phi-, 2: Psi+, 3: Psi-
    for bell_idx in 0..4 {
        let mut tab = StabilizerTableau::new(2).unwrap();
        let mut sv = StateVector::new(2).unwrap();
        if bell_idx == 1 || bell_idx == 3 {
            tab.x(0).unwrap();
            sv.x(0).unwrap();
        }
        if bell_idx == 2 || bell_idx == 3 {
            tab.x(1).unwrap();
            sv.x(1).unwrap();
        }
        tab.h(0).unwrap();
        sv.h(0).unwrap();
        tab.cnot(0, 1).unwrap();
        sv.cnot(0, 1).unwrap();

        assert!((tab.bipartite_entanglement_entropy(&[0]).unwrap() - 1.0).abs() < 1e-9);
        assert!((sv.single_qubit_entropy(0).unwrap() - 1.0).abs() < 1e-9);

        let (m0, _) = tab.measure_z(0, &mut rng).unwrap();
        let (m1, r1) = tab.measure_z(1, &mut rng).unwrap();
        assert!(!r1);
        if bell_idx < 2 {
            assert_eq!(m0, m1, "Phi Bell state must be correlated");
        } else {
            assert_ne!(m0, m1, "Psi Bell state must be anti-correlated");
        }
    }
}

#[test]
fn partial_measurement_preserves_remaining_entanglement() {
    let mut tab = StabilizerTableau::new(6).unwrap();
    // 3 independent Bell pairs: (0,3), (1,4), (2,5)
    for q in 0..3 {
        tab.h(q).unwrap();
        tab.cnot(q, q + 3).unwrap();
    }
    assert!((tab.bipartite_entanglement_entropy(&[0, 1, 2]).unwrap() - 3.0).abs() < 1e-9);

    let mut rng = DeterministicRng::from_seed(4242);
    let _ = tab.measure_z(0, &mut rng).unwrap();
    // Pair (0,3) collapsed, pairs (1,4) and (2,5) remain maximally entangled (2.0 ebits)
    let rem = tab.bipartite_entanglement_entropy(&[0, 1, 2]).unwrap();
    assert!((rem - 2.0).abs() < 1e-9, "remaining entanglement={} != 2.0", rem);
}

#[test]
fn repeated_measurement_idempotence_deterministic_collapse() {
    let mut tab = StabilizerTableau::new(4).unwrap();
    tab.h(0).unwrap();
    tab.cnot(0, 1).unwrap();
    tab.h(2).unwrap();
    let mut rng = DeterministicRng::from_seed(8080);

    let (first, was_rand) = tab.measure_z(0, &mut rng).unwrap();
    assert!(was_rand);
    for _ in 0..10 {
        let (again, r) = tab.measure_z(0, &mut rng).unwrap();
        assert!(!r);
        assert_eq!(again, first);
    }
}

#[test]
fn measurement_order_independence_on_commuting_z_basis() {
    // Prepare |Phi+> and measure (0 then 1) vs (1 then 0) across 400 shots:
    // both orders must yield identical joint distribution P(00)≈0.5, P(11)≈0.5, P(01)=P(10)=0.
    let mut rng_a = DeterministicRng::from_seed(101);
    let mut rng_b = DeterministicRng::from_seed(202);
    let mut counts_a = [0usize; 4];
    let mut counts_b = [0usize; 4];

    for _ in 0..400 {
        let mut t1 = StabilizerTableau::new(2).unwrap();
        t1.h(0).unwrap();
        t1.cnot(0, 1).unwrap();
        let (a0, _) = t1.measure_z(0, &mut rng_a).unwrap();
        let (a1, _) = t1.measure_z(1, &mut rng_a).unwrap();
        counts_a[(a0 as usize) | ((a1 as usize) << 1)] += 1;

        let mut t2 = StabilizerTableau::new(2).unwrap();
        t2.h(0).unwrap();
        t2.cnot(0, 1).unwrap();
        let (b1, _) = t2.measure_z(1, &mut rng_b).unwrap();
        let (b0, _) = t2.measure_z(0, &mut rng_b).unwrap();
        counts_b[(b0 as usize) | ((b1 as usize) << 1)] += 1;
    }

    assert_eq!(counts_a[1], 0);
    assert_eq!(counts_a[2], 0);
    assert_eq!(counts_b[1], 0);
    assert_eq!(counts_b[2], 0);
    assert!((counts_a[0] as f64 / 400.0 - 0.5).abs() < 0.08);
    assert!((counts_b[0] as f64 / 400.0 - 0.5).abs() < 0.08);
}

#[test]
fn born_rule_chi_squared_validation_2000_shots() {
    let mut sv = StateVector::new(2).unwrap();
    sv.ry(0, 0.85).unwrap();
    sv.rx(1, 1.15).unwrap();
    sv.cnot(0, 1).unwrap();
    sv.rz(1, 0.4).unwrap();

    let probs: Vec<f64> = (0..4).map(|b| sv.probability(b)).collect();
    let total_p: f64 = probs.iter().sum();
    assert!((total_p - 1.0).abs() < 1e-12);

    let shots = 2000usize;
    let mut obs = [0usize; 4];
    let mut rng = DeterministicRng::from_seed(98765);
    for _ in 0..shots {
        let u = rng.next_f64();
        let mut cdf = 0.0;
        let mut outcome = 3;
        for b in 0..4 {
            cdf += probs[b];
            if u < cdf {
                outcome = b;
                break;
            }
        }
        obs[outcome] += 1;
    }

    // Pearson chi-squared test (df = 3, critical value at alpha=0.005 is 12.838)
    let mut chi2 = 0.0f64;
    for b in 0..4 {
        let exp = probs[b] * (shots as f64);
        chi2 += (obs[b] as f64 - exp).powi(2) / exp;
    }
    assert!(chi2 < 12.838, "Born rule chi2={} exceeded critical threshold", chi2);
}

#[test]
fn stabilizer_100_random_clifford_circuits_exact_equivalence() {
    let mut rng = DeterministicRng::from_seed(0xC11F_F0AD);
    for trial in 0..100 {
        let n = 2 + (trial % 5);
        let mut tab = StabilizerTableau::new(n).unwrap();
        let mut sv = StateVector::new(n).unwrap();

        for _ in 0..35 {
            let q0 = rng.gen_range_usize(n);
            let mut q1 = rng.gen_range_usize(n);
            if q1 == q0 {
                q1 = (q0 + 1) % n;
            }
            match rng.gen_range_usize(8) {
                0 => { tab.h(q0).unwrap(); sv.h(q0).unwrap(); }
                1 => { tab.s(q0).unwrap(); sv.s(q0).unwrap(); }
                2 => { tab.sdg(q0).unwrap(); sv.sdg(q0).unwrap(); }
                3 => { tab.x(q0).unwrap(); sv.x(q0).unwrap(); }
                4 => { tab.y(q0).unwrap(); sv.y(q0).unwrap(); }
                5 => { tab.z(q0).unwrap(); sv.z(q0).unwrap(); }
                6 => { tab.cnot(q0, q1).unwrap(); sv.cnot(q0, q1).unwrap(); }
                _ => { tab.cz(q0, q1).unwrap(); sv.cz(q0, q1).unwrap(); }
            }
        }
        for q in 0..n {
            assert!((tab.expect_z(q).unwrap() - sv.expect_z(q).unwrap()).abs() < 1e-10);
            assert!(
                (tab.bipartite_entanglement_entropy(&[q]).unwrap() - sv.single_qubit_entropy(q).unwrap()).abs()
                    < 1e-8
            );
        }
    }
}

#[test]
fn stabilizer_teleportation_protocol_exact_state_transfer() {
    // Teleport |0>, |1>, |+>, |-> from qubit 0 to qubit 2 via Bell pair (1,2)
    let mut rng = DeterministicRng::from_seed(5150);
    for state_id in 0..4 {
        let mut tab = StabilizerTableau::new(3).unwrap();
        // Prepare state on qubit 0
        match state_id {
            0 => {}
            1 => { tab.x(0).unwrap(); }
            2 => { tab.h(0).unwrap(); }
            _ => { tab.x(0).unwrap(); tab.h(0).unwrap(); }
        }
        // Entangle (1, 2)
        tab.h(1).unwrap();
        tab.cnot(1, 2).unwrap();
        // Bell measurement on (0, 1)
        tab.cnot(0, 1).unwrap();
        tab.h(0).unwrap();
        let (m0, _) = tab.measure_z(0, &mut rng).unwrap();
        let (m1, _) = tab.measure_z(1, &mut rng).unwrap();
        // Classical Pauli corrections on qubit 2
        if m1 == 1 { tab.x(2).unwrap(); }
        if m0 == 1 { tab.z(2).unwrap(); }

        // Verify qubit 2 holds the exact teleported state
        match state_id {
            0 => assert!((tab.expect_z(2).unwrap() - 1.0).abs() < 1e-9),
            1 => assert!((tab.expect_z(2).unwrap() + 1.0).abs() < 1e-9),
            2 => {
                tab.h(2).unwrap();
                assert!((tab.expect_z(2).unwrap() - 1.0).abs() < 1e-9);
            }
            _ => {
                tab.h(2).unwrap();
                assert!((tab.expect_z(2).unwrap() + 1.0).abs() < 1e-9);
            }
        }
    }
}

#[test]
fn stabilizer_unitary_inverses_return_to_zero_state() {
    let mut tab = StabilizerTableau::new(4).unwrap();
    tab.h(0).unwrap(); tab.h(0).unwrap();
    tab.x(1).unwrap(); tab.x(1).unwrap();
    tab.y(2).unwrap(); tab.y(2).unwrap();
    tab.z(3).unwrap(); tab.z(3).unwrap();
    tab.s(0).unwrap(); tab.sdg(0).unwrap();
    for _ in 0..4 { tab.s(1).unwrap(); }
    tab.cnot(0, 1).unwrap(); tab.cnot(0, 1).unwrap();
    tab.cz(2, 3).unwrap(); tab.cz(2, 3).unwrap();

    for q in 0..4 {
        assert!((tab.expect_z(q).unwrap() - 1.0).abs() < 1e-12);
    }
}

#[test]
fn statevector_unitarity_and_norm_preservation_deep_circuit() {
    let mut sv = StateVector::new(8).unwrap();
    let mut rng = DeterministicRng::from_seed(404);
    for _ in 0..60 {
        let q = rng.gen_range_usize(8);
        let q2 = (q + 1) % 8;
        let angle = rng.next_f64() * std::f64::consts::TAU;
        match rng.gen_range_usize(6) {
            0 => sv.h(q).unwrap(),
            1 => sv.t(q).unwrap(),
            2 => sv.rx(q, angle).unwrap(),
            3 => sv.ry(q, angle).unwrap(),
            4 => sv.rz(q, angle).unwrap(),
            _ => sv.cnot(q, q2).unwrap(),
        }
    }
    assert!((sv.norm_sq() - 1.0).abs() < 1e-11);
}

#[test]
fn statevector_qft_3qubit_inverse_roundtrip() {
    let mut sv = StateVector::new(3).unwrap();
    // Prepare |101> (basis index 5)
    sv.x(0).unwrap();
    sv.x(2).unwrap();

    // Forward 3-qubit QFT (without swap; inverse mirrors exact order)
    let apply_cp = |s: &mut StateVector, ctrl: usize, targ: usize, theta: f64| {
        s.rz(ctrl, theta * 0.5).unwrap();
        s.rz(targ, theta * 0.5).unwrap();
        s.cnot(ctrl, targ).unwrap();
        s.rz(targ, -theta * 0.5).unwrap();
        s.cnot(ctrl, targ).unwrap();
    };
    let pi = std::f64::consts::PI;
    sv.h(0).unwrap();
    apply_cp(&mut sv, 1, 0, pi / 2.0);
    apply_cp(&mut sv, 2, 0, pi / 4.0);
    sv.h(1).unwrap();
    apply_cp(&mut sv, 2, 1, pi / 2.0);
    sv.h(2).unwrap();

    // All 8 basis states have uniform probability 1/8 after QFT of a computational basis state
    for b in 0..8 {
        assert!((sv.probability(b) - 0.125).abs() < 1e-11);
    }

    // Exact inverse QFT recovers |101> with probability 1.0
    sv.h(2).unwrap();
    apply_cp(&mut sv, 2, 1, -pi / 2.0);
    sv.h(1).unwrap();
    apply_cp(&mut sv, 2, 0, -pi / 4.0);
    apply_cp(&mut sv, 1, 0, -pi / 2.0);
    sv.h(0).unwrap();

    assert!((sv.probability(5) - 1.0).abs() < 1e-11);
}

#[test]
fn feynman_exact_matches_statevector_on_6qubit_non_clifford_circuit() {
    let gates = vec![
        QuantumGate::H(0),
        QuantumGate::H(1),
        QuantumGate::H(2),
        QuantumGate::T(0),
        QuantumGate::Cnot(0, 3),
        QuantumGate::Rz(3, 0.9),
        QuantumGate::Cnot(1, 4),
        QuantumGate::T(4),
        QuantumGate::Cnot(2, 5),
        QuantumGate::Ry(5, 0.55),
        QuantumGate::Cz(3, 5),
    ];
    let mut sv = StateVector::new(6).unwrap();
    for &g in &gates {
        match g {
            QuantumGate::H(q) => sv.h(q).unwrap(),
            QuantumGate::T(q) => sv.t(q).unwrap(),
            QuantumGate::Cnot(a, b) => sv.cnot(a, b).unwrap(),
            QuantumGate::Cz(a, b) => sv.cz(a, b).unwrap(),
            QuantumGate::Ry(q, t) => sv.ry(q, t).unwrap(),
            QuantumGate::Rz(q, t) => sv.rz(q, t).unwrap(),
            _ => {}
        }
    }
    for &basis in &[0u128, 9, 27, 45, 63] {
        let exact = feynman_amplitude_exact(&gates, 0, basis, 4096).unwrap();
        let ref_amp = sv.amplitude(basis as usize);
        assert!((exact.re - ref_amp.re).abs() < 1e-11);
        assert!((exact.im - ref_amp.im).abs() < 1e-11);
    }
}

#[test]
fn dna_collapse_and_hamming_distance_bounds() {
    let mut reg = QuantumReg128::encode_dna(
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    )
    .unwrap();
    let orig = reg;
    let mut rng = DeterministicRng::from_seed(123);
    // Zero mutation rate must leave DNA completely unchanged
    let muts = reg.apply_environmental_mutation(0.0, 0.0, 0.0, &mut rng);
    assert_eq!(muts, 0);
    assert_eq!(reg, orig);

    // Invalid DNA character rejected
    assert!(QuantumReg64::encode_dna("ACGX").is_err());
    assert!(QuantumReg128::encode_dna("ACGTZ").is_err());
}

#[test]
fn quantum_error_handling_out_of_range_qubits_and_self_cnot() {
    let mut tab = StabilizerTableau::new(4).unwrap();
    assert!(tab.h(4).is_err());
    assert!(tab.cnot(1, 1).is_err());
    assert!(tab.cz(0, 5).is_err());
    assert!(StabilizerTableau::new(0).is_err());
    assert!(StabilizerTableau::new(2049).is_err());

    let mut sv = StateVector::new(3).unwrap();
    assert!(sv.h(3).is_err());
    assert!(sv.cnot(2, 2).is_err());
    assert!(StateVector::new(0).is_err());
    assert!(StateVector::new(25).is_err());
    assert!(sv.rx(0, f64::NAN).is_err());
    assert!(sv.ry(0, f64::INFINITY).is_err());
    assert!(sv.rz(0, f64::NEG_INFINITY).is_err());
}

#[test]
fn stabilizer_symplectic_invariants_and_pauli_expectations() {
    let mut rng = DeterministicRng::from_seed(0x5A1B_2C3D);
    let mut tab = StabilizerTableau::new(16).unwrap();
    let mut sv = StateVector::new(6).unwrap();
    let mut tab6 = StabilizerTableau::new(6).unwrap();

    for _ in 0..80 {
        let q0 = rng.gen_range_usize(16);
        let q1 = (q0 + 1 + rng.gen_range_usize(15)) % 16;
        match rng.gen_range_usize(8) {
            0 => tab.h(q0).unwrap(),
            1 => tab.s(q0).unwrap(),
            2 => tab.sdg(q0).unwrap(),
            3 => tab.x(q0).unwrap(),
            4 => tab.y(q0).unwrap(),
            5 => tab.z(q0).unwrap(),
            6 => tab.cnot(q0, q1).unwrap(),
            _ => tab.cz(q0, q1).unwrap(),
        }
    }
    tab.verify_symplectic_invariants().unwrap();
    let _ = tab.measure_z(3, &mut rng).unwrap();
    let _ = tab.measure_z(11, &mut rng).unwrap();
    tab.verify_symplectic_invariants().unwrap();

    // Cross-validate <X>, <Y>, <Z> and multi-qubit bipartite entropy between StabilizerTableau and StateVector
    for _ in 0..30 {
        let q0 = rng.gen_range_usize(6);
        let q1 = (q0 + 1 + rng.gen_range_usize(5)) % 6;
        match rng.gen_range_usize(8) {
            0 => { tab6.h(q0).unwrap(); sv.h(q0).unwrap(); }
            1 => { tab6.s(q0).unwrap(); sv.s(q0).unwrap(); }
            2 => { tab6.sdg(q0).unwrap(); sv.sdg(q0).unwrap(); }
            3 => { tab6.x(q0).unwrap(); sv.x(q0).unwrap(); }
            4 => { tab6.y(q0).unwrap(); sv.y(q0).unwrap(); }
            5 => { tab6.z(q0).unwrap(); sv.z(q0).unwrap(); }
            6 => { tab6.cnot(q0, q1).unwrap(); sv.cnot(q0, q1).unwrap(); }
            _ => { tab6.cz(q0, q1).unwrap(); sv.cz(q0, q1).unwrap(); }
        }
    }
    tab6.verify_symplectic_invariants().unwrap();

    // Multi-qubit bipartition entropy: exact agreement between F_2 symplectic rank and dense RDM eigendecomposition!
    for cut in [&[0usize, 1][..], &[0, 2, 4][..], &[1, 3, 5][..]] {
        let s_tab = tab6.bipartite_entanglement_entropy(cut).unwrap();
        let s_sv = sv.bipartite_entanglement_entropy(cut).unwrap();
        assert!(
            (s_tab - s_sv).abs() < 1e-7,
            "multi-qubit entropy mismatch on cut {:?}: tab={} vs sv={}",
            cut,
            s_tab,
            s_sv
        );
    }

    // Verify <X>, <Y>, <Z> on single-qubit eigenstates |+>, |->, |+i>, |-i>
    let mut t1 = StabilizerTableau::new(2).unwrap();
    t1.h(0).unwrap(); // |+>
    t1.h(1).unwrap();
    t1.s(1).unwrap(); // |+i>
    assert!((t1.expect_x(0).unwrap() - 1.0).abs() < 1e-12);
    assert!(t1.expect_y(0).unwrap().abs() < 1e-12);
    assert!(t1.expect_z(0).unwrap().abs() < 1e-12);
    assert!((t1.expect_y(1).unwrap() - 1.0).abs() < 1e-12);
    assert!(t1.expect_x(1).unwrap().abs() < 1e-12);
    assert!(t1.expect_z(1).unwrap().abs() < 1e-12);
}

#[test]
fn statevector_unitarity_controlled_gates_and_feynman_bounds() {
    use qmorph::quantum::{is_unitary_2x2, Complex64};

    let h_mat = [
        [Complex64::new(std::f64::consts::FRAC_1_SQRT_2, 0.0), Complex64::new(std::f64::consts::FRAC_1_SQRT_2, 0.0)],
        [Complex64::new(std::f64::consts::FRAC_1_SQRT_2, 0.0), Complex64::new(-std::f64::consts::FRAC_1_SQRT_2, 0.0)],
    ];
    let bad_mat = [[Complex64::ONE, Complex64::ONE], [Complex64::ZERO, Complex64::ONE]];
    assert!(is_unitary_2x2(h_mat, 1e-12));
    assert!(!is_unitary_2x2(bad_mat, 1e-6));

    let mut sv = StateVector::new(10).unwrap(); // exercises AVX2 bit>=2 paths!
    assert!(sv.apply_unitary_checked(0, bad_mat, 1e-9).is_err());
    sv.apply_unitary_checked(4, h_mat, 1e-12).unwrap();
    sv.cphase(4, 7, 0.75).unwrap();
    sv.c_u(4, 2, h_mat).unwrap();
    sv.fredkin(4, 1, 8).unwrap();
    assert!(sv.normalization_error() < 1e-12);

    // Feynman gate bounds validation (q >= 128, NaN angle, self-CNOT must return Err)
    assert!(feynman_amplitude_exact(&[QuantumGate::H(128)], 0, 0, 16).is_err());
    assert!(feynman_amplitude_exact(&[QuantumGate::Rx(0, f64::NAN)], 0, 0, 16).is_err());
    assert!(feynman_amplitude_exact(&[QuantumGate::Cnot(2, 2)], 0, 0, 16).is_err());
}
