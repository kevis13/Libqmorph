use proptest::prelude::*;
use qmorph::abi::*;
use qmorph::engine::{EngineConfig, QmorphEngine};
use qmorph::error::{QM_ERR_NULL_PTR, QM_OK};
use qmorph::geometry::validate_glb_bytes;
use std::ffi::CStr;

#[test]
fn unified_engine_deterministic_replay_and_state_persistence() {
    let cfg = EngineConfig {
        seed: 0x1234_5678_9ABC_DEF0,
        grid_nx: 8,
        grid_ny: 8,
        grid_nz: 8,
        initial_population: 24,
        max_population: 64,
        num_qubits: 32,
        operator_interval: 0, // pure deterministic mode
        ..Default::default()
    };

    let mut eng_a = QmorphEngine::new(cfg.clone()).unwrap();
    let mut eng_b = QmorphEngine::new(cfg).unwrap();

    let t_a1 = eng_a.step(10).unwrap();
    let t_b1 = eng_b.step(10).unwrap();
    assert_eq!(t_a1.tick, 10);
    assert_eq!(t_a1.population, t_b1.population);
    assert_eq!(t_a1.mean_atp.to_bits(), t_b1.mean_atp.to_bits());
    assert_eq!(t_a1.mean_shear.to_bits(), t_b1.mean_shear.to_bits());
    assert_eq!(t_a1.entanglement_entropy.to_bits(), t_b1.entanglement_entropy.to_bits());

    // Save state at tick 10, restore into eng_c, step both by 10 more ticks -> exact replay!
    let saved = eng_a.save_state_json().unwrap();
    let mut eng_c = QmorphEngine::load_state_json(&saved).unwrap();

    let t_a2 = eng_a.step(10).unwrap();
    let t_c2 = eng_c.step(10).unwrap();
    assert_eq!(t_a2.tick, 20);
    assert_eq!(t_a2.population, t_c2.population);
    assert!((t_a2.mean_atp - t_c2.mean_atp).abs() < 1e-6);
    assert!((t_a2.mean_shear - t_c2.mean_shear).abs() < 1e-6);
    assert!(t_a2.current_memory_bytes > 0);
    assert!(t_a2.peak_memory_bytes >= t_a2.current_memory_bytes);
}

#[test]
fn c_abi_lifecycle_and_null_safety() {
    unsafe {
        let ver = CStr::from_ptr(qmorph_get_version()).to_str().unwrap();
        assert!(ver.contains("libqmorph"));

        // Null safety checks
        assert_eq!(qmorph_get_capabilities(std::ptr::null_mut()), QM_ERR_NULL_PTR);
        assert_eq!(qmorph_init(std::ptr::null(), std::ptr::null_mut()), QM_ERR_NULL_PTR);
        assert_eq!(qmorph_step(std::ptr::null_mut(), 1), QM_ERR_NULL_PTR);
        assert_eq!(qmorph_get_telemetry(std::ptr::null(), std::ptr::null_mut()), QM_ERR_NULL_PTR);

        let mut caps = QmorphCapabilitiesC::default();
        assert_eq!(qmorph_get_capabilities(&mut caps), QM_OK);
        assert!(caps.logical_cores >= 1);
        assert_eq!(caps.cache_line_bytes, 64);

        let mut cfg = std::mem::zeroed::<QmorphConfigC>();
        qmorph_default_config(&mut cfg);
        cfg.grid_nx = 8;
        cfg.grid_ny = 8;
        cfg.grid_nz = 8;
        cfg.initial_population = 16;
        cfg.max_population = 64;

        let mut handle: *mut QmorphHandle = std::ptr::null_mut();
        assert_eq!(qmorph_init(&cfg, &mut handle), QM_OK);
        assert!(!handle.is_null());

        assert_eq!(qmorph_set_field(handle, 0, 0.5, 0.5, 0.5, 0.8), QM_OK);
        let patch = QmorphDnaPatchC {
            target_group: 0,
            gene_index: 3,
            delta: 0.2,
        };
        assert_eq!(qmorph_patch_dna(handle, &patch), QM_OK);
        assert_eq!(qmorph_step(handle, 5), QM_OK);

        let mut tel = QmorphTelemetryC::default();
        assert_eq!(qmorph_get_telemetry(handle, &mut tel), QM_OK);
        assert_eq!(tel.tick, 5);
        assert!(tel.population > 0);

        let mut mesh_buf = QmorphMeshBufferC {
            data: std::ptr::null_mut(),
            len: 0,
            vertex_count: 0,
            triangle_count: 0,
            is_watertight: 0,
        };
        assert_eq!(qmorph_export_mesh(handle, 14, 0, &mut mesh_buf), QM_OK);
        assert!(!mesh_buf.data.is_null() && mesh_buf.len > 20);
        let glb_slice = std::slice::from_raw_parts(mesh_buf.data, mesh_buf.len);
        validate_glb_bytes(glb_slice).unwrap();
        qmorph_free_mesh(&mut mesh_buf);

        assert_eq!(qmorph_reset(handle, 42), QM_OK);
        qmorph_destroy(handle);
    }
}

proptest! {
    #[test]
    fn fuzz_state_snapshot_decoder_never_panics(bytes in prop::collection::vec(any::<u8>(), 0..512)) {
        let _ = QmorphEngine::load_state_json(&bytes);
    }
}
