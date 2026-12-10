"""Benchmark Needle 3 (.cact) inference latency, throughput, model size, and memory usage."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import cactus
import psutil

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = ROOT / "tools" / "tools_schema.json"

PROMPTS = [
    "MODE:BIN_OP\nT:5000\nATP:0.140\nSHR:0.890\nPOP:112\nCFL:0.150\nADH:0.220\nGOAL:MAX_ADHESION",
    "MODE:BIN_OP\nT:8200\nATP:0.750\nSHR:0.220\nPOP:120\nCFL:0.110\nADH:0.710\nGOAL:HOLD_STEADY",
    "MODE:BIN_OP\nT:12000\nATP:0.650\nSHR:1.450\nPOP:96\nCFL:1.150\nADH:0.400\nGOAL:STABILIZE",
    "MODE:BIN_OP\nT:15000\nATP:0.900\nSHR:0.200\nPOP:140\nCFL:0.120\nADH:0.820\nGOAL:EMIT_GLB",
]


def bench(weights: str | None, iters: int):
    tools = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    proc = psutil.Process(os.getpid())
    rss_start = proc.memory_info().rss / (1024 * 1024)
    agent = cactus.Cactus(tools=tools, weights=weights)
    # Warmup
    agent.reset()
    agent.complete(PROMPTS[0], max_new_tokens=96)

    times_ms = []
    for i in range(iters):
        agent.reset()
        t0 = time.perf_counter()
        agent.complete(PROMPTS[i % len(PROMPTS)], max_new_tokens=96)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    rss_end = proc.memory_info().rss / (1024 * 1024)
    size_mb = Path(weights).stat().st_size / (1024 * 1024) if weights and Path(weights).exists() else 0.0
    times_sorted = sorted(times_ms)
    out = {
        "weights": weights or "base:needle3.cact",
        "file_size_mb": round(size_mb, 2),
        "iterations": iters,
        "mean_ms": round(statistics.mean(times_ms), 2),
        "p50_ms": round(statistics.median(times_ms), 2),
        "p95_ms": round(times_sorted[int(0.95 * (len(times_sorted) - 1))], 2),
        "throughput_calls_per_sec": round(1000.0 / statistics.mean(times_ms), 2),
        "rss_delta_mb": round(rss_end - rss_start, 2),
        "rss_total_mb": round(rss_end, 2),
    }
    print(json.dumps(out, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default=None)
    parser.add_argument("--iters", type=int, default=30)
    args = parser.parse_args()
    bench(args.weights, args.iters)


if __name__ == "__main__":
    main()
