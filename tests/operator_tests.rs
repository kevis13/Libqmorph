use qmorph::operator::{BinaryDispatcher, NeedleRuntime, OperatorAction};

#[test]
fn dispatcher_accepts_valid_schema_calls_and_abstentions() {
    let mut disp = BinaryDispatcher::new(NeedleRuntime::unloaded());

    // Direct single tool call
    let act1 = disp
        .validate_raw_output(r#"{"name":"step","arguments":{"ticks":2500,"mut":0.02}}"#)
        .unwrap();
    assert_eq!(
        act1,
        vec![OperatorAction::Step {
            ticks: 2500,
            mut_rate: 0.02
        }]
    );

    // Cactus 4.x envelope with multiple valid calls
    let env = r#"{
        "type": "call",
        "confidence": 0.91,
        "function_calls": [
            {"name":"set_field","arguments":{"field":1,"x":0.2,"y":0.5,"z":0.1,"val":0.8}},
            {"name":"patch_dna","arguments":{"target_group":"high_shear","gene_idx":3,"delta":0.25}}
        ]
    }"#;
    let act2 = disp.validate_raw_output(env).unwrap();
    assert_eq!(act2.len(), 2);

    // Safe abstention on empty function_calls
    let abst = disp
        .validate_raw_output(r#"{"type":"call","confidence":0.95,"function_calls":[]}"#)
        .unwrap();
    assert_eq!(abst, vec![OperatorAction::Abstain]);

    // Low-confidence gating triggers abstention
    let low_conf = disp
        .validate_raw_output(
            r#"{"type":"call","confidence":0.12,"function_calls":[{"name":"step","arguments":{"ticks":10,"mut":0.01}}]}"#,
        )
        .unwrap();
    assert_eq!(low_conf, vec![OperatorAction::Abstain]);
}

#[test]
fn dispatcher_rejects_malformed_unsafe_and_out_of_bounds_calls() {
    let mut disp = BinaryDispatcher::new(NeedleRuntime::unloaded());

    let bad_inputs = [
        // Malformed JSON
        "{not valid json",
        // Unknown tool
        r#"{"name":"shell_exec","arguments":{"cmd":"rm -rf /"}}"#,
        // Disallowed exec_bin raw shellcode / unknown kernel
        r#"{"name":"exec_bin","arguments":{"kernel_id":"0x90900f05","intensity":0.5}}"#,
        // Out-of-bounds gene_idx
        r#"{"name":"patch_dna","arguments":{"target_group":"all","gene_idx":99,"delta":0.1}}"#,
        // Out-of-bounds delta
        r#"{"name":"patch_dna","arguments":{"target_group":"all","gene_idx":1,"delta":5.0}}"#,
        // Out-of-bounds normalized coordinates
        r#"{"name":"set_field","arguments":{"field":0,"x":1.5,"y":0.5,"z":0.5,"val":0.5}}"#,
        // Out-of-bounds ticks
        r#"{"name":"step","arguments":{"ticks":999999,"mut":0.01}}"#,
        // Out-of-bounds mutation rate
        r#"{"name":"step","arguments":{"ticks":100,"mut":0.95}}"#,
        // Unknown mesh format
        r#"{"name":"emit_mesh","arguments":{"resolution":24,"format":"exe"}}"#,
    ];

    for bad in bad_inputs {
        assert!(
            disp.validate_raw_output(bad).is_err(),
            "dispatcher should have rejected: {}",
            bad
        );
    }
    assert_eq!(disp.metrics.rejected_calls as usize, bad_inputs.len());
}

#[test]
fn dispatcher_enforces_execution_budget_and_deterministic_fallback() {
    let mut disp = BinaryDispatcher::new(NeedleRuntime::unloaded());
    disp.max_actions_per_window = 2;

    assert!(disp.validate_raw_output(r#"{"name":"step","arguments":{"ticks":10,"mut":0.01}}"#).is_ok());
    assert!(disp.validate_raw_output(r#"{"name":"step","arguments":{"ticks":10,"mut":0.01}}"#).is_ok());
    assert!(disp.validate_raw_output(r#"{"name":"step","arguments":{"ticks":10,"mut":0.01}}"#).is_err());
    assert_eq!(disp.metrics.budget_exhausted, 1);

    // Deterministic fallback regimes
    assert_eq!(
        BinaryDispatcher::deterministic_fallback(0.10, 0.2, 64, 0.1, 0.5, "MAX_ADHESION"),
        vec![OperatorAction::SetField { field: 0, x: 0.5, y: 0.5, z: 0.5, val: 0.8 }]
    );
    assert_eq!(
        BinaryDispatcher::deterministic_fallback(0.75, 0.90, 64, 0.2, 0.2, "MAX_ADHESION"),
        vec![OperatorAction::PatchDna { target_group: 2, gene_idx: 3, delta: 0.25 }]
    );
    assert_eq!(
        BinaryDispatcher::deterministic_fallback(0.75, 0.20, 64, 0.1, 0.6, "MAX_ADHESION"),
        vec![OperatorAction::Abstain]
    );
    // NaN telemetry -> safe abstention
    assert_eq!(
        BinaryDispatcher::deterministic_fallback(f32::NAN, 0.20, 64, 0.1, 0.6, "MAX_ADHESION"),
        vec![OperatorAction::Abstain]
    );
}

#[test]
fn needle3_native_c_api_loads_and_executes_when_artifacts_present() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let lib_path = root.join("models/needle3/libcactus.dll");
    let cact_path = root.join("models/needle3/needle3.cact");
    if !(lib_path.exists() && cact_path.exists()) {
        return;
    }

    let mut rt = NeedleRuntime::load(&lib_path, &cact_path, None, 4).expect("NeedleRuntime::load failed");
    assert!(rt.is_loaded());
    assert!(rt.weights_len() > 10_000_000);

    let prompt = rt
        .format_telemetry_prompt(5000, 0.14, 0.89, 112, 0.12, 0.20, "MAX_ADHESION")
        .to_string();
    let raw = rt.infer_raw(&prompt).expect("infer_raw failed");
    assert!(raw.contains("\"type\""), "unexpected raw Needle 3 JSON: {}", raw);
    assert!(rt.metrics.total_inferences == 1);

    // Must validate cleanly through BinaryDispatcher without panicking
    let mut disp = BinaryDispatcher::new(rt);
    let parsed = disp.validate_raw_output(&raw);
    assert!(parsed.is_ok(), "dispatcher rejected valid Cactus envelope: {:?} -> {}", parsed, raw);
}

#[test]
fn dispatcher_strict_schema_rejects_unknown_keys_and_wrong_types() {
    let mut disp = BinaryDispatcher::new(NeedleRuntime::unloaded());

    // Unknown extra argument key injection must be rejected
    let extra_key = r#"{"name":"step","arguments":{"ticks":100,"mut":0.02,"evil":1}}"#;
    assert!(disp.validate_raw_output(extra_key).is_err());
    assert_eq!(disp.metrics.unknown_key_rejections, 1);

    // Non-integer float for integer field must be rejected
    let float_ticks = r#"{"name":"step","arguments":{"ticks":10.5,"mut":0.02}}"#;
    assert!(disp.validate_raw_output(float_ticks).is_err());

    // String for numeric field must be rejected
    let str_intensity = r#"{"name":"exec_bin","arguments":{"kernel_id":"advect_fast","intensity":"0.5"}}"#;
    assert!(disp.validate_raw_output(str_intensity).is_err());

    // Missing required field must be rejected
    let missing_val = r#"{"name":"set_field","arguments":{"field":0,"x":0.5,"y":0.5,"z":0.5}}"#;
    assert!(disp.validate_raw_output(missing_val).is_err());
}

#[test]
fn dispatcher_execution_feedback_loop_self_corrects_and_bounds_retries() {
    let mut disp = BinaryDispatcher::new(NeedleRuntime::unloaded());
    disp.max_correction_retries = 2;

    // Case 1: Attempt 0 returns out-of-range arg; Attempt 1 self-corrects after receiving error feedback
    let mut saw_error_feedback = false;
    let res = disp.decide_with_feedback(
        100,
        0.12, // low ATP -> set_field field 0 expected
        0.20,
        64,
        0.10,
        0.60,
        "SURVIVE",
        |prompt, attempt| {
            if attempt == 0 {
                Ok(r#"{"name":"set_field","arguments":{"field":0,"x":1.9,"y":0.5,"z":0.5,"val":0.8}}"#.into())
            } else {
                saw_error_feedback = prompt.contains("ERR:") && prompt.contains("out of allowed range");
                Ok(r#"{"name":"set_field","arguments":{"field":0,"x":0.5,"y":0.5,"z":0.5,"val":0.8}}"#.into())
            }
        },
        |_actions| Ok(()),
    );
    assert!(saw_error_feedback, "Correction prompt must pass exact validation error feedback");
    assert!(res.corrected);
    assert!(!res.used_fallback);
    assert_eq!(res.attempts, 2);
    assert_eq!(
        res.actions,
        vec![OperatorAction::SetField { field: 0, x: 0.5, y: 0.5, z: 0.5, val: 0.8 }]
    );
    assert_eq!(disp.metrics.correction_successes, 1);

    // Case 2: Repeatedly broken proposer hits hard retry bound (no infinite loop) and falls back safely
    let mut calls = 0u32;
    let res2 = disp.decide_with_feedback(
        200,
        0.10,
        0.20,
        64,
        0.10,
        0.60,
        "SURVIVE",
        |_prompt, _attempt| {
            calls += 1;
            Ok("{broken json".into())
        },
        |_actions| Ok(()),
    );
    assert_eq!(calls, 3); // 1 initial + 2 retries
    assert!(res2.used_fallback);
    assert_eq!(res2.attempts, 3);
    assert_eq!(
        res2.actions,
        vec![OperatorAction::SetField { field: 0, x: 0.5, y: 0.5, z: 0.5, val: 0.8 }]
    );

    // Case 3: Execution error triggers feedback retry and succeeds on attempt 1
    let mut exec_calls = 0u32;
    let res3 = disp.decide_with_feedback(
        300,
        0.60,
        0.90,
        64,
        0.20,
        0.20,
        "MAX_ADHESION",
        |_prompt, attempt| {
            if attempt == 0 {
                Ok(r#"{"name":"patch_dna","arguments":{"target_group":"high_shear","gene_idx":3,"delta":0.3}}"#.into())
            } else {
                Ok(r#"{"name":"patch_dna","arguments":{"target_group":"high_shear","gene_idx":3,"delta":0.2}}"#.into())
            }
        },
        |_actions| {
            exec_calls += 1;
            if exec_calls == 1 {
                Err(qmorph::error::QmorphError::InvalidArgument("transient cohort empty".into()))
            } else {
                Ok(())
            }
        },
    );
    assert!(res3.corrected && !res3.used_fallback && res3.attempts == 2);
}

#[test]
fn dispatcher_calibrated_confidence_separates_regimes() {
    let high = BinaryDispatcher::calibrated_confidence(
        Some(0.92),
        &OperatorAction::SetField { field: 0, x: 0.5, y: 0.5, z: 0.5, val: 0.8 },
        0.12, 0.2, 64, 0.1, 0.5, "SURVIVE",
    );
    let misaligned = BinaryDispatcher::calibrated_confidence(
        Some(0.50),
        &OperatorAction::EmitMesh { resolution: 24, format: 0 },
        0.12, 0.2, 64, 0.1, 0.5, "SURVIVE",
    );
    let invalid_abstain = BinaryDispatcher::calibrated_confidence(
        None,
        &OperatorAction::Abstain,
        f32::NAN, 0.2, 64, 0.1, 0.5, "SURVIVE",
    );
    assert!(high > 0.90, "expected high confidence for aligned call, got {}", high);
    assert!(misaligned < 0.45, "expected low confidence for misaligned call, got {}", misaligned);
    assert!(invalid_abstain > 0.95, "expected high confidence for invalid-telemetry abstention, got {}", invalid_abstain);
}
