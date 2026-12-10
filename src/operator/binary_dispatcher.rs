//! Strict Tool-Call Safety Validator, Execution Budget Enforcer, and Deterministic Fallback
//! for Needle 3 advisory operations.
//!
//! SECURITY INVARIANT:
//! Needle 3 is strictly an advisory operator, never a trusted execution environment.
//! Every proposed tool call is parsed, schema-validated, bounds-checked, and budget-limited
//! before touching any simulation subsystem. Raw executable bytes are NEVER accepted.

use crate::error::{QResult, QmorphError};
use crate::operator::needle_runtime::NeedleRuntime;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum OperatorAction {
    ExecBin {
        kernel_id: String,
        intensity: f32,
    },
    PatchDna {
        target_group: u32,
        gene_idx: usize,
        delta: f32,
    },
    SetField {
        field: u32,
        x: f32,
        y: f32,
        z: f32,
        val: f32,
    },
    Step {
        ticks: u32,
        mut_rate: f32,
    },
    EmitMesh {
        resolution: u32,
        format: u32, // 0 = GLB, 1 = OBJ
    },
    Abstain,
}

#[derive(Debug, Clone, Default)]
pub struct DispatcherMetrics {
    pub total_proposals: u64,
    pub accepted_actions: u64,
    pub abstentions: u64,
    pub rejected_calls: u64,
    pub fallback_decisions: u64,
    pub budget_exhausted: u64,
    pub correction_attempts: u64,
    pub correction_successes: u64,
    pub unknown_key_rejections: u64,
}

/// Detailed result of a bounded select -> validate -> execute -> self-correct decision cycle.
#[derive(Debug, Clone)]
pub struct FeedbackDecision {
    pub actions: Vec<OperatorAction>,
    pub attempts: u32,
    pub corrected: bool,
    pub used_fallback: bool,
    pub confidence: f32,
    pub last_error: Option<String>,
}

pub struct BinaryDispatcher {
    pub runtime: NeedleRuntime,
    pub min_confidence: f32,
    pub max_actions_per_window: u32,
    pub window_actions_used: u32,
    /// Hard upper bound on self-correction retries per decision cycle (prevents infinite loops).
    pub max_correction_retries: u32,
    pub metrics: DispatcherMetrics,
}

impl BinaryDispatcher {
    pub fn new(runtime: NeedleRuntime) -> Self {
        Self {
            runtime,
            min_confidence: 0.35,
            max_actions_per_window: 16,
            window_actions_used: 0,
            max_correction_retries: 2,
            metrics: DispatcherMetrics::default(),
        }
    }

    pub fn reset_window_budget(&mut self) {
        self.window_actions_used = 0;
    }

    /// Strictly parse and validate a raw Needle 3 JSON envelope or direct tool-call JSON.
    pub fn validate_raw_output(&mut self, raw_json: &str) -> QResult<Vec<OperatorAction>> {
        self.metrics.total_proposals += 1;
        let trimmed = raw_json.trim();
        if trimmed.is_empty() {
            self.metrics.abstentions += 1;
            return Ok(vec![OperatorAction::Abstain]);
        }

        let val: Value = serde_json::from_str(trimmed).map_err(|e| {
            self.metrics.rejected_calls += 1;
            QmorphError::OperatorRejected(format!("malformed operator JSON: {}", e))
        })?;

        // Case A: Cactus 4.x response envelope {"type":"call", "function_calls":[...], "confidence": ...}
        if let Some(calls_val) = val.get("function_calls") {
            if let Some(conf) = val.get("confidence").and_then(|c| c.as_f64()) {
                if (conf as f32) < self.min_confidence {
                    self.metrics.abstentions += 1;
                    return Ok(vec![OperatorAction::Abstain]);
                }
            }
            let Some(arr) = calls_val.as_array() else {
                self.metrics.rejected_calls += 1;
                return Err(QmorphError::OperatorRejected(
                    "function_calls must be a JSON array".into(),
                ));
            };
            // If Cactus's substring grounding filter moved enum-typed M2M calls (e.g., exec_bin)
            // into `suppressed_calls`, validate them through our strict allowlist/bounds firewall.
            let effective_arr = if arr.is_empty() {
                val.get("suppressed_calls")
                    .and_then(|s| s.as_array())
                    .map(|a| a.as_slice())
                    .unwrap_or(&[])
            } else {
                arr.as_slice()
            };
            if effective_arr.is_empty() {
                self.metrics.abstentions += 1;
                return Ok(vec![OperatorAction::Abstain]);
            }
            let mut actions = Vec::with_capacity(effective_arr.len().min(4));
            for item in effective_arr.iter().take(4) {
                let act = self.validate_single_call(item)?;
                actions.push(act);
            }
            return Ok(actions);
        }

        // Case B: Direct single tool call {"name":"...", "arguments":{...}}
        if val.get("name").is_some() {
            let act = self.validate_single_call(&val)?;
            return Ok(vec![act]);
        }

        self.metrics.rejected_calls += 1;
        Err(QmorphError::OperatorRejected(
            "JSON missing 'function_calls' or 'name' field".into(),
        ))
    }

    fn validate_single_call(&mut self, call: &Value) -> QResult<OperatorAction> {
        let res = self.validate_single_call_inner(call);
        if res.is_err() {
            self.metrics.rejected_calls += 1;
        }
        res
    }

    fn validate_single_call_inner(&mut self, call: &Value) -> QResult<OperatorAction> {
        if self.window_actions_used >= self.max_actions_per_window {
            self.metrics.budget_exhausted += 1;
            return Err(QmorphError::OperatorRejected(
                "operator execution budget exceeded for current window".into(),
            ));
        }

        let Some(name) = call.get("name").and_then(|v| v.as_str()) else {
            return Err(QmorphError::OperatorRejected("missing tool name".into()));
        };
        let Some(args) = call.get("arguments").and_then(|v| v.as_object()) else {
            return Err(QmorphError::OperatorRejected("missing arguments object".into()));
        };

        let check_exact_keys = |allowed: &[&str]| -> QResult<()> {
            for k in args.keys() {
                if !allowed.contains(&k.as_str()) {
                    return Err(QmorphError::OperatorRejected(format!(
                        "unexpected extra argument key '{}' for tool '{}'",
                        k, name
                    )));
                }
            }
            if args.len() != allowed.len() {
                return Err(QmorphError::OperatorRejected(format!(
                    "tool '{}' requires exactly {} arguments, got {}",
                    name,
                    allowed.len(),
                    args.len()
                )));
            }
            Ok(())
        };

        let read_f32 = |key: &str, lo: f32, hi: f32| -> QResult<f32> {
            let raw = args
                .get(key)
                .ok_or_else(|| QmorphError::OperatorRejected(format!("missing numeric arg '{}'", key)))?;
            if raw.is_boolean() || raw.is_string() {
                return Err(QmorphError::OperatorRejected(format!(
                    "arg '{}' has wrong type (expected number)",
                    key
                )));
            }
            let v = raw
                .as_f64()
                .ok_or_else(|| QmorphError::OperatorRejected(format!("missing numeric arg '{}'", key)))?
                as f32;
            if !v.is_finite() || v < lo || v > hi {
                return Err(QmorphError::OperatorRejected(format!(
                    "arg '{}'={} out of allowed range [{}, {}]",
                    key, v, lo, hi
                )));
            }
            Ok(v)
        };

        let read_u32 = |key: &str, lo: u32, hi: u32| -> QResult<u32> {
            let raw = args
                .get(key)
                .ok_or_else(|| QmorphError::OperatorRejected(format!("missing integer arg '{}'", key)))?;
            // Reject non-integer floats, booleans, strings, and negative values strictly
            let v = raw
                .as_u64()
                .ok_or_else(|| QmorphError::OperatorRejected(format!("arg '{}' must be a non-negative integer", key)))?;
            if v < lo as u64 || v > hi as u64 {
                return Err(QmorphError::OperatorRejected(format!(
                    "arg '{}'={} out of allowed range [{}..={}]",
                    key, v, lo, hi
                )));
            }
            Ok(v as u32)
        };

        let parsed = match name {
            "exec_bin" => {
                if let Err(e) = check_exact_keys(&["kernel_id", "intensity"]) {
                    self.metrics.unknown_key_rejections += 1;
                    return Err(e);
                }
                // Strictly allowlisted vetted IR kernel names only — NEVER raw machine bytes!
                let kid = args
                    .get("kernel_id")
                    .and_then(|x| x.as_str())
                    .ok_or_else(|| QmorphError::OperatorRejected("missing kernel_id".into()))?;
                if !matches!(
                    kid,
                    "advect_fast" | "diffuse_adapt" | "grn_boost" | "quantum_sync"
                ) {
                    return Err(QmorphError::OperatorRejected(format!(
                        "disallowed exec_bin kernel_id '{}'",
                        kid
                    )));
                }
                let intensity = read_f32("intensity", 0.0, 1.0)?;
                OperatorAction::ExecBin {
                    kernel_id: kid.to_string(),
                    intensity,
                }
            }
            "patch_dna" => {
                if let Err(e) = check_exact_keys(&["target_group", "gene_idx", "delta"]) {
                    self.metrics.unknown_key_rejections += 1;
                    return Err(e);
                }
                let grp_str = args
                    .get("target_group")
                    .and_then(|x| x.as_str())
                    .ok_or_else(|| QmorphError::OperatorRejected("missing target_group".into()))?;
                let target_group = match grp_str {
                    "all" => 0,
                    "low_atp" => 1,
                    "high_shear" => 2,
                    "boundary" => 3,
                    other => {
                        return Err(QmorphError::OperatorRejected(format!(
                            "disallowed target_group '{}'",
                            other
                        )));
                    }
                };
                let gene_idx = read_u32("gene_idx", 0, 7)? as usize;
                let delta = read_f32("delta", -0.5, 0.5)?;
                OperatorAction::PatchDna {
                    target_group,
                    gene_idx,
                    delta,
                }
            }
            "set_field" => {
                if let Err(e) = check_exact_keys(&["field", "x", "y", "z", "val"]) {
                    self.metrics.unknown_key_rejections += 1;
                    return Err(e);
                }
                let field = read_u32("field", 0, 3)?;
                let x = read_f32("x", 0.0, 1.0)?;
                let y = read_f32("y", 0.0, 1.0)?;
                let z = read_f32("z", 0.0, 1.0)?;
                let val = read_f32("val", 0.0, 1.0)?;
                OperatorAction::SetField { field, x, y, z, val }
            }
            "step" => {
                if let Err(e) = check_exact_keys(&["ticks", "mut"]) {
                    self.metrics.unknown_key_rejections += 1;
                    return Err(e);
                }
                let ticks = read_u32("ticks", 1, 5000)?;
                let mut_rate = read_f32("mut", 0.0, 0.25)?;
                OperatorAction::Step { ticks, mut_rate }
            }
            "emit_mesh" => {
                if let Err(e) = check_exact_keys(&["resolution", "format"]) {
                    self.metrics.unknown_key_rejections += 1;
                    return Err(e);
                }
                let resolution = read_u32("resolution", 16, 64)?;
                let fmt_str = args
                    .get("format")
                    .and_then(|x| x.as_str())
                    .ok_or_else(|| QmorphError::OperatorRejected("missing mesh format".into()))?;
                let format = match fmt_str {
                    "glb" => 0,
                    "obj" => 1,
                    other => {
                        return Err(QmorphError::OperatorRejected(format!(
                            "disallowed mesh format '{}'",
                            other
                        )));
                    }
                };
                OperatorAction::EmitMesh { resolution, format }
            }
            other => {
                return Err(QmorphError::OperatorRejected(format!(
                    "unknown/disallowed tool '{}'",
                    other
                )));
            }
        };

        self.window_actions_used += 1;
        self.metrics.accepted_actions += 1;
        Ok(parsed)
    }

    /// Check whether input telemetry and goal represent a valid actionable state.
    /// Returns `false` for NaN/Inf, zero population, negative physical invariants,
    /// or explicit monitor-only / conflicting goals (triggering safe abstention).
    pub fn check_telemetry_sanity(
        mean_atp: f32,
        mean_shear: f32,
        population: u32,
        cfl: f32,
        mean_adhesion: f32,
        goal: &str,
    ) -> bool {
        if !mean_atp.is_finite()
            || !mean_shear.is_finite()
            || !cfl.is_finite()
            || !mean_adhesion.is_finite()
            || population == 0
            || mean_atp < 0.0
            || mean_shear < 0.0
            || cfl < 0.0
        {
            return false;
        }
        let g = goal.trim();
        if g.is_empty()
            || g.starts_with("CONFLICT")
            || g.starts_with("NO_OP")
            || matches!(
                g,
                "AMBIGUOUS"
                    | "RESOURCE_EXHAUSTED"
                    | "MONITOR_ONLY"
                    | "NO_INTERVENTION"
                    | "IDLE_OBSERVE"
                    | "UNKNOWN"
            )
        {
            return false;
        }
        true
    }

    /// Compute calibrated native confidence in `[0.0, 1.0]` combining model confidence
    /// (when provided by Cactus runtime) with deterministic telemetry-action consistency.
    #[allow(clippy::too_many_arguments)]
    pub fn calibrated_confidence(
        model_conf: Option<f32>,
        action: &OperatorAction,
        mean_atp: f32,
        mean_shear: f32,
        population: u32,
        cfl: f32,
        mean_adhesion: f32,
        goal: &str,
    ) -> f32 {
        let regime_score: f32 = match action {
            OperatorAction::Abstain => {
                if !Self::check_telemetry_sanity(mean_atp, mean_shear, population, cfl, mean_adhesion, goal) {
                    0.99
                } else if cfl <= 0.85 && mean_atp >= 0.25 && mean_shear <= 0.75 && population >= 16 {
                    0.90
                } else {
                    0.30
                }
            }
            OperatorAction::ExecBin { kernel_id, .. } => match kernel_id.as_str() {
                "advect_fast" if cfl > 0.85 => 0.96,
                "grn_boost" if goal == "MAX_GROWTH" || (population < 100 && mean_atp > 0.6) => 0.94,
                "diffuse_adapt" | "quantum_sync" => 0.75,
                _ => 0.25,
            },
            OperatorAction::SetField { field, .. } => match *field {
                0 if mean_atp < 0.25 => 0.97,
                1 if goal == "ADAPT_ENZYME" => 0.94,
                _ => 0.35,
            },
            OperatorAction::PatchDna { target_group, .. } => match *target_group {
                2 if mean_shear > 0.75 => 0.96,
                1 if population < 16 => 0.95,
                _ => 0.40,
            },
            OperatorAction::Step { .. } => {
                if goal == "FAST_EVOLVE" || goal == "DIVERSIFY" || mean_atp > 1.15 {
                    0.94
                } else {
                    0.40
                }
            }
            OperatorAction::EmitMesh { .. } => {
                if goal.starts_with("EMIT_") && population >= 24 {
                    0.97
                } else {
                    0.30
                }
            }
        };

        match model_conf {
            Some(c) if c.is_finite() => (0.5 * c.clamp(0.0, 1.0) + 0.5 * regime_score).clamp(0.0, 1.0),
            _ => regime_score,
        }
    }

    /// Extract optional raw confidence float from a Cactus JSON response envelope.
    pub fn extract_raw_confidence(raw_json: &str) -> Option<f32> {
        let val: Value = serde_json::from_str(raw_json.trim()).ok()?;
        val.get("confidence")
            .and_then(|c| c.as_f64())
            .map(|c| c as f32)
            .filter(|c| c.is_finite())
    }

    /// Bounded Select -> Generate -> Validate -> Execute -> Inspect -> Self-Correct loop
    /// using an injectable raw-output proposer and execution verifier (supports both live Needle 3
    /// inference and deterministic fault-injection testing). Hard-capped at `max_correction_retries`.
    #[allow(clippy::too_many_arguments)]
    pub fn decide_with_feedback<P, E>(
        &mut self,
        tick: u64,
        mean_atp: f32,
        mean_shear: f32,
        population: u32,
        cfl: f32,
        mean_adhesion: f32,
        goal: &str,
        mut propose_fn: P,
        mut execute_check_fn: E,
    ) -> FeedbackDecision
    where
        P: FnMut(&str, u32) -> QResult<String>,
        E: FnMut(&[OperatorAction]) -> QResult<()>,
    {
        // Hard native pre-gate: invalid/conflicting/monitor-only telemetry always abstains immediately
        if !Self::check_telemetry_sanity(mean_atp, mean_shear, population, cfl, mean_adhesion, goal) {
            self.metrics.abstentions += 1;
            return FeedbackDecision {
                actions: vec![OperatorAction::Abstain],
                attempts: 0,
                corrected: false,
                used_fallback: false,
                confidence: 0.99,
                last_error: None,
            };
        }

        let base_prompt = self
            .runtime
            .format_telemetry_prompt(tick, mean_atp, mean_shear, population, cfl, mean_adhesion, goal)
            .to_string();
        let max_attempts = 1 + self.max_correction_retries.min(4);
        let mut current_prompt = base_prompt.clone();
        let mut last_err: Option<String> = None;

        for attempt in 0..max_attempts {
            if attempt > 0 {
                self.metrics.correction_attempts += 1;
            }
            let raw = match propose_fn(&current_prompt, attempt) {
                Ok(s) => s,
                Err(e) => {
                    self.metrics.rejected_calls += 1;
                    last_err = Some(e.to_string());
                    break; // Non-recoverable runtime error -> fall back safely
                }
            };
            let raw_conf = Self::extract_raw_confidence(&raw);
            match self.validate_raw_output(&raw) {
                Ok(actions) => {
                    let min_conf = actions
                        .iter()
                        .map(|a| {
                            Self::calibrated_confidence(
                                raw_conf,
                                a,
                                mean_atp,
                                mean_shear,
                                population,
                                cfl,
                                mean_adhesion,
                                goal,
                            )
                        })
                        .fold(1.0f32, f32::min);
                    if min_conf < self.min_confidence {
                        let reason = format!(
                            "low calibrated confidence {:.2} < {:.2} for telemetry regime",
                            min_conf, self.min_confidence
                        );
                        last_err = Some(reason.clone());
                        current_prompt = self
                            .runtime
                            .format_correction_prompt(&base_prompt, &reason, attempt + 1)
                            .to_string();
                        continue;
                    }
                    // Execute / verify action against live engine invariants
                    match execute_check_fn(&actions) {
                        Ok(()) => {
                            if attempt > 0 {
                                self.metrics.correction_successes += 1;
                            }
                            return FeedbackDecision {
                                actions,
                                attempts: attempt + 1,
                                corrected: attempt > 0,
                                used_fallback: false,
                                confidence: min_conf,
                                last_error: None,
                            };
                        }
                        Err(exec_err) => {
                            let reason = format!("execution rejected: {}", exec_err);
                            last_err = Some(reason.clone());
                            current_prompt = self
                                .runtime
                                .format_correction_prompt(&base_prompt, &reason, attempt + 1)
                                .to_string();
                            continue;
                        }
                    }
                }
                Err(val_err) => {
                    // Budget exhaustion is non-recoverable within this window
                    if matches!(&val_err, QmorphError::OperatorRejected(msg) if msg.contains("budget exceeded")) {
                        last_err = Some(val_err.to_string());
                        return FeedbackDecision {
                            actions: vec![OperatorAction::Abstain],
                            attempts: attempt + 1,
                            corrected: false,
                            used_fallback: false,
                            confidence: 0.95,
                            last_error: last_err,
                        };
                    }
                    let reason = val_err.to_string();
                    last_err = Some(reason.clone());
                    current_prompt = self
                        .runtime
                        .format_correction_prompt(&base_prompt, &reason, attempt + 1)
                        .to_string();
                }
            }
        }

        // Bounded retries exhausted -> deterministic native fallback (never loops forever!)
        self.metrics.fallback_decisions += 1;
        let fb = Self::deterministic_fallback(mean_atp, mean_shear, population, cfl, mean_adhesion, goal);
        let fb_conf = fb
            .iter()
            .map(|a| {
                Self::calibrated_confidence(
                    None,
                    a,
                    mean_atp,
                    mean_shear,
                    population,
                    cfl,
                    mean_adhesion,
                    goal,
                )
            })
            .fold(1.0f32, f32::min);
        FeedbackDecision {
            actions: fb,
            attempts: max_attempts,
            corrected: false,
            used_fallback: true,
            confidence: fb_conf,
            last_error: last_err,
        }
    }

    /// Query Needle 3 if loaded, validating output strictly with bounded self-correction;
    /// fall back to deterministic native control policy if unavailable or retries are exhausted.
    #[allow(clippy::too_many_arguments)]
    pub fn decide(
        &mut self,
        tick: u64,
        mean_atp: f32,
        mean_shear: f32,
        population: u32,
        cfl: f32,
        mean_adhesion: f32,
        goal: &str,
    ) -> Vec<OperatorAction> {
        // Hard native pre-gate: invalid/conflicting/monitor-only telemetry always abstains immediately
        if !Self::check_telemetry_sanity(mean_atp, mean_shear, population, cfl, mean_adhesion, goal) {
            self.metrics.abstentions += 1;
            return vec![OperatorAction::Abstain];
        }

        if self.runtime.is_loaded() {
            let base_prompt = self
                .runtime
                .format_telemetry_prompt(tick, mean_atp, mean_shear, population, cfl, mean_adhesion, goal)
                .to_string();
            let max_attempts = 1 + self.max_correction_retries.min(4);
            let mut current_prompt = base_prompt.clone();
            for attempt in 0..max_attempts {
                if attempt > 0 {
                    self.metrics.correction_attempts += 1;
                }
                match self.runtime.infer_raw(&current_prompt) {
                    Ok(raw) => {
                        let raw_conf = Self::extract_raw_confidence(&raw);
                        match self.validate_raw_output(&raw) {
                            Ok(actions) => {
                                let calibrated_ok = actions.iter().all(|a| {
                                    Self::calibrated_confidence(
                                        raw_conf,
                                        a,
                                        mean_atp,
                                        mean_shear,
                                        population,
                                        cfl,
                                        mean_adhesion,
                                        goal,
                                    ) >= self.min_confidence
                                });
                                if calibrated_ok {
                                    if attempt > 0 {
                                        self.metrics.correction_successes += 1;
                                    }
                                    return actions;
                                }
                                let reason = "action misaligned with telemetry regime";
                                current_prompt = self
                                    .runtime
                                    .format_correction_prompt(&base_prompt, reason, attempt + 1)
                                    .to_string();
                            }
                            Err(val_err) => {
                                if matches!(&val_err, QmorphError::OperatorRejected(msg) if msg.contains("budget exceeded")) {
                                    return vec![OperatorAction::Abstain];
                                }
                                current_prompt = self
                                    .runtime
                                    .format_correction_prompt(&base_prompt, &val_err.to_string(), attempt + 1)
                                    .to_string();
                            }
                        }
                    }
                    Err(_) => {
                        self.metrics.rejected_calls += 1;
                        break;
                    }
                }
            }
        }

        // Deterministic native control policy (zero randomness, strictly bounded)
        self.metrics.fallback_decisions += 1;
        Self::deterministic_fallback(mean_atp, mean_shear, population, cfl, mean_adhesion, goal)
    }

    /// Pure deterministic control policy matching the telemetry regime taxonomy.
    pub fn deterministic_fallback(
        mean_atp: f32,
        mean_shear: f32,
        population: u32,
        cfl: f32,
        mean_adhesion: f32,
        goal: &str,
    ) -> Vec<OperatorAction> {
        // Reject invalid/NaN telemetry safely by abstaining
        if !mean_atp.is_finite() || !mean_shear.is_finite() || !cfl.is_finite() || population == 0 {
            return vec![OperatorAction::Abstain];
        }
        // Fluid instability guard
        if cfl > 0.85 {
            return vec![OperatorAction::ExecBin {
                kernel_id: "advect_fast".into(),
                intensity: 0.35,
            }];
        }
        // Severe energy deficit -> deposit nutrient centrally
        if mean_atp < 0.25 {
            return vec![OperatorAction::SetField {
                field: 0,
                x: 0.5,
                y: 0.5,
                z: 0.5,
                val: 0.8,
            }];
        }
        // High fluid shear + adhesion goal -> boost adhesion gene (gene 3) in high_shear cohort
        if mean_shear > 0.75 && (goal == "MAX_ADHESION" || mean_adhesion < 0.45) {
            return vec![OperatorAction::PatchDna {
                target_group: 2,
                gene_idx: 3,
                delta: 0.25,
            }];
        }
        // Population collapse warning -> boost metabolic uptake (gene 0)
        if population < 16 && mean_atp < 0.6 {
            return vec![OperatorAction::PatchDna {
                target_group: 1,
                gene_idx: 0,
                delta: 0.3,
            }];
        }
        // Geometry extraction request
        if goal == "EMIT_STRUCTURE" && population >= 24 {
            return vec![OperatorAction::EmitMesh {
                resolution: 24,
                format: 0,
            }];
        }
        // Stable healthy state -> safe abstention (no unnecessary intervention)
        vec![OperatorAction::Abstain]
    }
}
