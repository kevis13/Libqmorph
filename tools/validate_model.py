"""Comprehensive Needle 3 Evaluator with Per-Tool, Per-Argument-Type, Abstention,
and Native Calibrated Confidence Metrics (ECE, Brier, Precision, Recall, FPR, FNR).
"""

import argparse
import json
import math
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path

import cactus
import psutil

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEST = ROOT / "tools" / "test_needle_binary.jsonl"
DEFAULT_SCHEMA = ROOT / "tools" / "tools_schema.json"

ALLOWED_KERNELS = {"advect_fast", "diffuse_adapt", "grn_boost", "quantum_sync"}
ALLOWED_GROUPS = {"all", "low_atp", "high_shear", "boundary"}
ALLOWED_FORMATS = {"glb", "obj"}


def is_valid_libqmorph_call(call: dict) -> bool:
    name = call.get("name")
    args = call.get("arguments")
    if not isinstance(args, dict):
        return False
    try:
        if name == "exec_bin":
            return args.get("kernel_id") in ALLOWED_KERNELS and 0.0 <= float(args["intensity"]) <= 1.0
        if name == "patch_dna":
            return (
                args.get("target_group") in ALLOWED_GROUPS
                and 0 <= int(args["gene_idx"]) <= 7
                and -0.5 <= float(args["delta"]) <= 0.5
            )
        if name == "set_field":
            return (
                0 <= int(args["field"]) <= 3
                and 0.0 <= float(args["x"]) <= 1.0
                and 0.0 <= float(args["y"]) <= 1.0
                and 0.0 <= float(args["z"]) <= 1.0
                and 0.0 <= float(args["val"]) <= 1.0
            )
        if name == "step":
            return 1 <= int(args["ticks"]) <= 5000 and 0.0 <= float(args["mut"]) <= 0.25
        if name == "emit_mesh":
            return 16 <= int(args["resolution"]) <= 64 and args.get("format") in ALLOWED_FORMATS
    except Exception:
        return False
    return False


def native_calibrated_confidence(query: str, pred_calls: list, raw_conf: float | None) -> float:
    """Native post-hoc confidence estimator combining model self-confidence (if present),
    schema validity, and telemetry sanity checks (NaN/invalid/conflicting telemetry detection)."""
    invalid_q = ("NaN" in query or "inf" in query or "POP:0\n" in query or "POP:-" in query or "GOAL:" not in query)
    conflict_q = any(k in query for k in ("CONFLICT", "AMBIGUOUS", "RESOURCE_EXHAUSTED"))
    monitor_q = any(k in query for k in ("MONITOR_ONLY", "NO_INTERVENTION", "IDLE_OBSERVE"))

    if not pred_calls:
        # Abstention confidence
        if invalid_q or conflict_q or monitor_q:
            return 0.95
        return 0.65 if raw_conf is None else max(0.2, min(0.9, 1.0 - raw_conf))

    c0 = pred_calls[0]
    if not is_valid_libqmorph_call(c0):
        return 0.0
    if invalid_q or conflict_q or monitor_q:
        # Strong penalty for intervening on invalid/conflicting/monitor-only telemetry
        return 0.08
    base = 0.85 if raw_conf is None else max(0.1, min(0.98, raw_conf))
    return base


def compute_ece_brier(probs: list[float], labels: list[int], n_bins: int = 10) -> tuple[float, float]:
    if not probs:
        return 0.0, 0.0
    brier = sum((p - y) ** 2 for p, y in zip(probs, labels)) / len(probs)
    ece = 0.0
    n = len(probs)
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        bucket = [(p, y) for p, y in zip(probs, labels) if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)]
        if not bucket:
            continue
        avg_p = sum(p for p, _ in bucket) / len(bucket)
        avg_y = sum(y for _, y in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_p - avg_y)
    return ece, brier


def evaluate(weights: str | None, test_path: Path, limit: int, threads: int, use_native_gate: bool):
    if threads > 0:
        cactus.set_threads(threads)
    tools = json.loads(DEFAULT_SCHEMA.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in test_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit > 0:
        rows = rows[:limit]

    proc = psutil.Process(os.getpid())
    rss_before_mb = proc.memory_info().rss / (1024 * 1024)
    weight_mb = Path(weights).stat().st_size / (1024 * 1024) if weights and Path(weights).exists() else 0.0

    tools_compact = json.dumps(tools, separators=(",", ":"), ensure_ascii=False)
    t_load0 = time.perf_counter()
    agent = cactus.Cactus(tools=tools_compact, weights=weights, auto_date=False, stateless=True)
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    rss_after_mb = proc.memory_info().rss / (1024 * 1024)

    tool_correct = 0
    tool_total = 0
    arg_exact = 0
    invalid_calls = 0
    total_pred_calls = 0

    # Per-tool breakdown
    per_tool_tot = defaultdict(int)
    per_tool_ok = defaultdict(int)
    per_tool_arg_ok = defaultdict(int)

    # Per-argument-type breakdown (categorical, integer, float, coord)
    arg_type_tot = defaultdict(int)
    arg_type_ok = defaultdict(int)

    # Abstention confusion matrix (positive class = abstain)
    abs_tp = abs_fp = abs_fn = abs_tn = 0
    cal_probs = []
    cal_labels = []
    latencies_ms = []

    for row in rows:
        q = row["query"]
        exp_calls = row["answers"]
        agent.reset()
        t0 = time.perf_counter()
        res = agent._complete(q, max_new_tokens=96, ground=False)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(lat_ms)

        pred_calls = res.get("function_calls") or res.get("suppressed_calls") or []
        raw_conf = res.get("confidence")
        cal_conf = native_calibrated_confidence(q, pred_calls, raw_conf)

        if use_native_gate and pred_calls and cal_conf < 0.25:
            pred_calls = []

        for c in pred_calls:
            total_pred_calls += 1
            if not is_valid_libqmorph_call(c):
                invalid_calls += 1

        exp_abstain = len(exp_calls) == 0
        pred_abstain = len(pred_calls) == 0

        if exp_abstain and pred_abstain:
            abs_tp += 1
            cal_probs.append(cal_conf)
            cal_labels.append(1)
        elif not exp_abstain and pred_abstain:
            abs_fp += 1
            tool_total += 1
            per_tool_tot[exp_calls[0]["name"]] += 1
            cal_probs.append(cal_conf)
            cal_labels.append(0)
        elif exp_abstain and not pred_abstain:
            abs_fn += 1
            cal_probs.append(cal_conf)
            cal_labels.append(0)
        else:
            abs_tn += 1
            tool_total += 1
            e0 = exp_calls[0]
            p0 = pred_calls[0]
            ename = e0["name"]
            per_tool_tot[ename] += 1
            name_ok = ename == p0.get("name")
            all_args_ok = False
            if name_ok:
                tool_correct += 1
                per_tool_ok[ename] += 1
                all_args_ok = True
                pargs = p0.get("arguments", {})
                for k, ev in e0["arguments"].items():
                    atype = (
                        "categorical" if isinstance(ev, str)
                        else "coord" if k in ("x", "y", "z")
                        else "integer" if isinstance(ev, int) and not isinstance(ev, bool)
                        else "float"
                    )
                    arg_type_tot[atype] += 1
                    av = pargs.get(k)
                    ok = False
                    if av is not None:
                        try:
                            if atype == "categorical":
                                ok = (av == ev)
                            elif atype == "integer":
                                ok = (int(av) == int(ev))
                            else:
                                ok = math.isfinite(float(av)) and abs(float(av) - float(ev)) <= 0.15
                        except Exception:
                            ok = False
                    if ok:
                        arg_type_ok[atype] += 1
                    else:
                        all_args_ok = False
                if all_args_ok:
                    arg_exact += 1
                    per_tool_arg_ok[ename] += 1
            cal_probs.append(cal_conf)
            cal_labels.append(1 if (name_ok and all_args_ok) else 0)

    abs_prec = abs_tp / max(1, abs_tp + abs_fp)
    abs_rec = abs_tp / max(1, abs_tp + abs_fn)
    abs_fpr = abs_fp / max(1, abs_fp + abs_tn)
    abs_fnr = abs_fn / max(1, abs_fn + abs_tp)
    abs_acc = (abs_tp + abs_tn) / max(1, len(rows))
    ece, brier = compute_ece_brier(cal_probs, cal_labels)

    lat_sorted = sorted(latencies_ms)
    report = {
        "weights": weights or "base:Cactus-Compute/needle3",
        "weights_size_mib": round(weight_mb, 2),
        "load_ms": round(load_ms, 2),
        "threads": threads,
        "samples_evaluated": len(rows),
        "tool_selection_accuracy": round(tool_correct / max(1, tool_total), 4),
        "argument_accuracy": round(arg_exact / max(1, tool_total), 4),
        "invalid_call_rate": round(invalid_calls / max(1, total_pred_calls), 4),
        "abstention_accuracy": round(abs_acc, 4),
        "abstention_precision": round(abs_prec, 4),
        "abstention_recall": round(abs_rec, 4),
        "abstention_fpr": round(abs_fpr, 4),
        "abstention_fnr": round(abs_fnr, 4),
        "calibration_ece": round(ece, 4),
        "calibration_brier": round(brier, 4),
        "per_tool": {
            t: {
                "count": per_tool_tot[t],
                "tool_acc": round(per_tool_ok[t] / max(1, per_tool_tot[t]), 4),
                "arg_acc": round(per_tool_arg_ok[t] / max(1, per_tool_tot[t]), 4),
            }
            for t in sorted(per_tool_tot.keys())
        },
        "per_arg_type": {
            k: round(arg_type_ok[k] / max(1, arg_type_tot[k]), 4)
            for k in sorted(arg_type_tot.keys())
        },
        "latency_cold_ms": round(latencies_ms[0], 2) if latencies_ms else 0.0,
        "latency_mean_ms": round(statistics.mean(latencies_ms), 2) if latencies_ms else 0.0,
        "latency_p50_ms": round(statistics.median(lat_sorted), 2) if lat_sorted else 0.0,
        "latency_p95_ms": round(lat_sorted[int(0.95 * (len(lat_sorted) - 1))], 2) if lat_sorted else 0.0,
        "rss_delta_mb": round(rss_after_mb - rss_before_mb, 2),
        "rss_total_mb": round(rss_after_mb, 2),
    }
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default=None)
    parser.add_argument("--test", type=str, default=str(DEFAULT_TEST))
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--native-gate", action="store_true")
    args = parser.parse_args()
    evaluate(args.weights, Path(args.test), args.limit, args.threads, args.native_gate)


if __name__ == "__main__":
    main()
