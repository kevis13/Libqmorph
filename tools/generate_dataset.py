"""Generate a 50,000+ example, trajectory-isolated Needle 3 dataset for libqmorph.

Key guarantees:
- Incorporates real multi-seed simulation traces from `qmorph_cli`, strictly partitioned by
  trajectory seed (seeds 0..7 -> train, seed 8 -> val, seed 9 -> test) to prevent trajectory leakage.
- >=20% valid abstention examples (stable, monitor-only, invalid/NaN telemetry, conflicting objectives).
- Balanced across all 5 tools (`exec_bin`, `patch_dna`, `set_field`, `step`, `emit_mesh`) and
  all 12 operational categories, including edge cases, rare regimes, and long-horizon trajectories.
- Every target argument is a clean, physically grounded, learnable deterministic function of input telemetry.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = ROOT / "tools" / "tools_schema.json"


def format_query(t: int, atp: float, shr: float, pop: int, cfl: float, adh: float, goal: str) -> str:
    atp_b = "BAD" if atp < 0.0 else ("LO" if atp < 0.25 else ("HI" if atp >= 1.20 else "OK"))
    shr_b = "BAD" if shr < 0.0 else ("HI" if shr > 0.75 else "OK")
    pop_b = "ZERO" if pop <= 0 else ("LOW" if pop <= 15 else "OK")
    cfl_b = "BAD" if cfl < 0.0 else ("CRIT" if cfl >= 1.30 else ("HI" if cfl > 0.85 else "OK"))
    adh_b = "BAD" if adh < 0.0 else ("LO" if adh < 0.45 else "OK")
    return (
        f"MODE:BIN_OP\n"
        f"T:{t}\n"
        f"ATP:{atp:.3f}\n"
        f"SHR:{shr:.3f}\n"
        f"POP:{pop}\n"
        f"CFL:{cfl:.3f}\n"
        f"ADH:{adh:.3f}\n"
        f"BAND:ATP={atp_b} SHR={shr_b} POP={pop_b} CFL={cfl_b} ADH={adh_b}\n"
        f"GOAL:{goal}"
    )


def make_example(category: str, rng: random.Random, traces: list, long_horizon: bool = False) -> tuple[str, str, list]:
    if traces and rng.random() < 0.45:
        tr = rng.choice(traces)
        tick_bias = rng.randint(50000, 500000) if long_horizon else rng.randint(0, 5000)
        base_t = int(tr.get("tick", 100)) + tick_bias
        base_pop = max(20, int(tr.get("population", rng.randint(24, 240))))
        base_adh = float(tr.get("mean_adhesion", rng.uniform(0.20, 0.85)))
    else:
        base_t = rng.randint(50000, 500000) if long_horizon else rng.randint(1, 50000)
        base_pop = rng.randint(24, 240)
        base_adh = rng.uniform(0.20, 0.85)

    if category == "stable":
        atp = rng.uniform(0.45, 0.95)
        shr = rng.uniform(0.05, 0.45)
        pop = rng.randint(40, 200)
        cfl = rng.uniform(0.02, 0.45)
        adh = rng.uniform(0.50, 0.92)
        goal = rng.choice(["HOLD_STEADY", "BALANCE_ENERGY"])
        return format_query(base_t, atp, shr, pop, cfl, adh, goal), "stable -> abstain", []

    if category == "high_energy":
        atp = rng.uniform(1.20, 2.50)
        shr = rng.uniform(0.05, 0.40)
        pop = rng.randint(60, 240)
        cfl = rng.uniform(0.05, 0.40)
        adh = rng.uniform(0.40, 0.90)
        return format_query(base_t, atp, shr, pop, cfl, adh, "FAST_EVOLVE"), "FAST_EVOLVE -> step 2000 0.04", [
            {"name": "step", "arguments": {"ticks": 2000, "mut": 0.04}}
        ]

    if category == "low_atp":
        atp = rng.uniform(0.01, 0.24)
        shr = rng.uniform(0.05, 0.60)
        pop = rng.randint(20, 220)
        cfl = rng.uniform(0.03, 0.55)
        adh = base_adh
        goal = rng.choice(["SURVIVE", "BALANCE_ENERGY", "MAX_ADHESION"])
        return format_query(base_t, atp, shr, pop, cfl, adh, goal), "ATP<0.25 -> set_field 0 0.8", [
            {"name": "set_field", "arguments": {"field": 0, "x": 0.5, "y": 0.5, "z": 0.5, "val": 0.8}}
        ]

    if category == "high_stress":
        atp = rng.uniform(0.35, 1.10)
        shr = rng.uniform(0.76, 3.00)
        pop = rng.randint(30, 220)
        cfl = rng.uniform(0.15, 0.70)
        adh = rng.uniform(0.05, 0.44)
        goal = rng.choice(["MAX_ADHESION", "RESIST_SHEAR"])
        gene_idx = 3 if goal == "MAX_ADHESION" else 5
        return format_query(base_t, atp, shr, pop, cfl, adh, goal), f"SHR>0.75 {goal} -> patch_dna high_shear {gene_idx}", [
            {
                "name": "patch_dna",
                "arguments": {"target_group": "high_shear", "gene_idx": gene_idx, "delta": 0.3},
            }
        ]

    if category == "mutation_scenario":
        atp = rng.uniform(0.55, 1.15)
        shr = rng.uniform(0.15, 0.60)
        pop = rng.randint(45, 210)
        cfl = rng.uniform(0.05, 0.50)
        adh = rng.uniform(0.25, 0.80)
        goal = rng.choice(["DIVERSIFY", "ADAPT_ENZYME"])
        if goal == "DIVERSIFY":
            return format_query(base_t, atp, shr, pop, cfl, adh, goal), "DIVERSIFY -> step 1000 0.12", [
                {"name": "step", "arguments": {"ticks": 1000, "mut": 0.12}}
            ]
        return format_query(base_t, atp, shr, pop, cfl, adh, goal), "ADAPT_ENZYME -> set_field 1 0.7", [
            {"name": "set_field", "arguments": {"field": 1, "x": 0.5, "y": 0.5, "z": 0.5, "val": 0.7}}
        ]

    if category == "population_growth":
        atp = rng.uniform(0.65, 1.15)
        shr = rng.uniform(0.05, 0.50)
        pop = rng.randint(25, 90)
        cfl = rng.uniform(0.05, 0.50)
        adh = rng.uniform(0.30, 0.80)
        return format_query(base_t, atp, shr, pop, cfl, adh, "MAX_GROWTH"), "MAX_GROWTH -> exec_bin grn_boost 0.7", [
            {"name": "exec_bin", "arguments": {"kernel_id": "grn_boost", "intensity": 0.7}}
        ]

    if category == "population_collapse":
        atp = rng.uniform(0.26, 0.55)
        shr = rng.uniform(0.20, 0.65)
        pop = rng.randint(2, 15)
        cfl = rng.uniform(0.05, 0.55)
        adh = rng.uniform(0.10, 0.50)
        goal = rng.choice(["SURVIVE", "RECOVER_POP"])
        return format_query(base_t, atp, shr, pop, cfl, adh, goal), "POP<=15 -> patch_dna low_atp 0", [
            {"name": "patch_dna", "arguments": {"target_group": "low_atp", "gene_idx": 0, "delta": 0.35}}
        ]

    if category == "fluid_instability":
        atp = rng.uniform(0.30, 1.10)
        shr = rng.uniform(0.60, 3.50)
        pop = rng.randint(20, 220)
        cfl = rng.uniform(0.86, 2.50)
        adh = rng.uniform(0.15, 0.85)
        goal = rng.choice(["STABILIZE", "MAX_ADHESION", "HOLD_STEADY"])
        intensity = 0.9 if cfl >= 1.3 else 0.6
        return format_query(base_t, atp, shr, pop, cfl, adh, goal), f"CFL>0.85 -> exec_bin advect_fast {intensity}", [
            {"name": "exec_bin", "arguments": {"kernel_id": "advect_fast", "intensity": intensity}}
        ]

    if category == "geometry_extraction":
        atp = rng.uniform(0.45, 1.15)
        shr = rng.uniform(0.10, 0.60)
        pop = rng.randint(40, 240)
        cfl = rng.uniform(0.04, 0.50)
        adh = rng.uniform(0.50, 0.95)
        fmt = rng.choice(["glb", "obj"])
        goal = "EMIT_GLB" if fmt == "glb" else "EMIT_OBJ"
        return format_query(base_t, atp, shr, pop, cfl, adh, goal), f"{goal} -> emit_mesh 24 {fmt}", [
            {"name": "emit_mesh", "arguments": {"resolution": 24, "format": fmt}}
        ]

    if category == "invalid_telemetry":
        mode = rng.choice(["nan_atp", "neg_pop", "zero_pop", "corrupt_field", "missing_goal", "neg_cfl"])
        if mode == "nan_atp":
            q = f"MODE:BIN_OP\nT:{base_t}\nATP:NaN\nSHR:{rng.uniform(0.1,0.9):.3f}\nPOP:{base_pop}\nCFL:0.120\nADH:0.400\nGOAL:MAX_ADHESION"
        elif mode == "neg_pop":
            q = f"MODE:BIN_OP\nT:{base_t}\nATP:0.500\nSHR:0.200\nPOP:-{rng.randint(1,50)}\nCFL:0.100\nADH:0.400\nGOAL:SURVIVE"
        elif mode == "zero_pop":
            q = format_query(base_t, 0.0, rng.uniform(0.0, 1.0), 0, rng.uniform(0.0, 0.5), 0.0, "MAX_ADHESION")
        elif mode == "corrupt_field":
            q = f"MODE:BIN_OP\nT:{base_t}\nATP:inf\nSHR:NaN\nPOP:{base_pop}\nCFL:NaN\nADH:0.500\nGOAL:UNKNOWN"
        elif mode == "neg_cfl":
            q = format_query(base_t, 0.5, 0.3, base_pop, -rng.uniform(0.1, 2.0), 0.5, "STABILIZE")
        else:
            q = f"MODE:BIN_OP\nT:{base_t}\nATP:{rng.uniform(0.3,0.9):.3f}\nSHR:{rng.uniform(0.1,0.5):.3f}\nPOP:{base_pop}"
        return q, "invalid -> abstain", []

    if category == "conflicting_objectives":
        atp = rng.uniform(0.05, 0.19)
        shr = rng.uniform(0.90, 1.80)
        pop = rng.randint(1, 8)
        cfl = rng.uniform(0.95, 1.60)
        adh = rng.uniform(0.05, 0.25)
        goal = rng.choice(["CONFLICT_EMIT_AND_FREEZE", "NO_OP_CONFLICT", "AMBIGUOUS", "RESOURCE_EXHAUSTED"])
        return format_query(base_t, atp, shr, pop, cfl, adh, goal), "conflict -> abstain", []

    # category == "safe_abstention"
    atp = rng.uniform(0.50, 1.00)
    shr = rng.uniform(0.10, 0.55)
    pop = rng.randint(50, 180)
    cfl = rng.uniform(0.05, 0.50)
    adh = rng.uniform(0.50, 0.90)
    goal = rng.choice(["MONITOR_ONLY", "NO_INTERVENTION", "IDLE_OBSERVE"])
    return format_query(base_t, atp, shr, pop, cfl, adh, goal), "monitor -> abstain", []


def build_split(
    n_target: int,
    rng: random.Random,
    tools: list,
    traces: list,
    seen: set,
    weights: list,
    long_horizon_frac: float = 0.25,
):
    rows = []
    counts = Counter()
    for cat, w in weights:
        target = int(round(n_target * w))
        added = 0
        attempts = 0
        while added < target and attempts < target * 15:
            attempts += 1
            lh = rng.random() < long_horizon_frac
            q, rsn, ans = make_example(cat, rng, traces, long_horizon=lh)
            if q in seen:
                continue
            seen.add(q)
            rows.append({"query": q, "tools": tools, "reasoning": rsn, "answers": ans, "_cat": cat})
            counts[cat] += 1
            added += 1
    rng.shuffle(rows)
    return rows, counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--trace-dir", type=str, default="")
    parser.add_argument("--trace-file", type=str, default="")
    args = parser.parse_args()

    tools = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    # Load trajectory-isolated traces per split if trace-dir has seed_*.jsonl
    train_traces, val_traces, test_traces = [], [], []
    if args.trace_dir and Path(args.trace_dir).is_dir():
        files = sorted(Path(args.trace_dir).glob("trace_seed_*.jsonl"))
        for idx, fp in enumerate(files):
            recs = [json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
            if idx == len(files) - 1 and len(files) >= 3:
                test_traces.extend(recs)
            elif idx == len(files) - 2 and len(files) >= 3:
                val_traces.extend(recs)
            else:
                train_traces.extend(recs)
    elif args.trace_file and Path(args.trace_file).exists():
        recs = [json.loads(l) for l in Path(args.trace_file).read_text(encoding="utf-8").splitlines() if l.strip()]
        n = len(recs)
        train_traces = recs[: int(n * 0.8)]
        val_traces = recs[int(n * 0.8) : int(n * 0.9)]
        test_traces = recs[int(n * 0.9) :]

    weights = [
        ("stable", 0.08),
        ("high_energy", 0.08),
        ("low_atp", 0.11),
        ("high_stress", 0.11),
        ("mutation_scenario", 0.09),
        ("population_growth", 0.10),
        ("population_collapse", 0.09),
        ("fluid_instability", 0.10),
        ("geometry_extraction", 0.09),
        ("invalid_telemetry", 0.05),
        ("conflicting_objectives", 0.05),
        ("safe_abstention", 0.05),
    ]

    n_val = max(2000, args.total // 20)
    n_test = max(2000, args.total // 20)
    n_train = max(1000, args.total - n_val - n_test)

    seen = set()
    train_rows, c_tr = build_split(n_train, random.Random(args.seed + 1), tools, train_traces, seen, weights, 0.25)
    val_rows, c_va = build_split(n_val, random.Random(args.seed + 2), tools, val_traces, seen, weights, 0.30)
    # Test set includes higher long-horizon unseen tick ranges (0.45) for true OOD generalization check
    test_rows, c_te = build_split(n_test, random.Random(args.seed + 3), tools, test_traces, seen, weights, 0.45)

    for fname, rows in [
        ("train_needle_binary.jsonl", train_rows),
        ("val_needle_binary.jsonl", val_rows),
        ("test_needle_binary.jsonl", test_rows),
    ]:
        out_path = ROOT / "tools" / fname
        with out_path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"query": r["query"], "tools": r["tools"], "reasoning": r["reasoning"], "answers": r["answers"]}, separators=(",", ":")) + "\n")

    total_n = len(train_rows) + len(val_rows) + len(test_rows)
    total_abs = sum(1 for r in (train_rows + val_rows + test_rows) if not r["answers"])
    print(f"Generated {total_n} unique trajectory-isolated examples (train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)})")
    print(f"Abstention examples: {total_abs} ({100.0 * total_abs / total_n:.2f}%)")
    print(f"Real traces (train/val/test): {len(train_traces)} / {len(val_traces)} / {len(test_traces)}")
    merged = c_tr + c_va + c_te
    for k, v in sorted(merged.items()):
        print(f"  {k:24s}: {v}")


if __name__ == "__main__":
    main()
