# `libqmorph`

Headless, native, bare-metal Rust computational library and simulation engine uniting five core computational subsystems with an optional embedded **Needle 3** (Cactus Compute) binary operator and a stable C99 ABI (`include/qmorph.h`).

No frontend, no GUI, no HTTP/web server.

---

## Subsystems

- **Quantum Register Core (`src/quantum/`)**: 64/128-bit DNA base-pair registers, Aaronson-Gottesman CHP stabilizer tableau (up to 2,048 qubits; 64/128-qubit tested), exact state-vector oracle (`n <= 16`), and Feynman path-integral amplitude calculator (exact + importance-sampled).
- **Native JIT Compiler (`src/compiler/`)**: Compact DSL parser, typed SSA IR, constant folding, dead-code elimination, quantum gate fusion, strict IR/opcode verifier, x86_64 (Windows x64 & SysV) + AArch64 native machine-code emitters, strict W^X (`RW -> RX`) executable memory, content-addressed cache, and reference SSA interpreter.
- **Multi-Physics Numerical Engine (`src/science/`)**: 64-byte cache-aligned SoA buffers, runtime-dispatched AVX2+FMA SIMD + Rayon kernels with scalar fallback, 3D incompressible Navier-Stokes (exact discrete-adjoint projection), Gray-Scott reaction-diffusion + 3D heat/nutrient/enzyme diffusion, flat-array spatial hashing, and Position-Based Dynamics (PBD).
- **Evolutionary Bio-VM (`src/biology/`)**: Register-based biological virtual machine (`SENSE_GRADIENT`, `METABOLIZE`, `SECRETE_ENZYME`, `BIND_NEIGHBOR`, `THRUST`, `DIVIDE`), 8-gene GRN, strict ATP & mass conservation ledger, mutation, horizontal plasmid transfer, and selection.
- **Morphogenetic Geometry Engine (`src/geometry/`)**: Composable SDFs with smooth-minimum blending, parametric L-systems with mechanical stress propagation & load-bearing thickening, Manifold Dual Contouring (QEF), Binary GLB (glTF 2.0) & OBJ serialization, and topological mesh validator.
- **Needle 3 Local Binary Operator (`src/operator/`, `tools/`)**: Native C API dynamic loader (`cactus.h` v4.1.x ABI), strict JSON schema/bounds validator (`BinaryDispatcher`), execution budgets, deterministic native fallback, >=10,000-example dataset pipeline, and local LoRA fine-tuning + layer-sliced `.cact` export scripts.

---

## Prerequisites

- **Rust toolchain** (1.80+ recommended, MSVC toolchain on Windows or GCC/Clang on Linux/macOS)
- **Python 3.12** & [`uv`](https://github.com/astral-sh/uv) (for Needle 3 runtime download, direct inference, evaluation, and LoRA fine-tuning)
- *(Optional)* **MSVC Build Tools / C99 compiler** if compiling the C99 ABI integration example

---

## 1. Build & Test the Native Engine

```powershell
# Build debug & release artifacts (produces qmorph.dll/.so, qmorph.lib/.a, qmorph_cli)
cargo build
cargo build --release

# Run all automated test suites (unit, integration, scientific, proptest fuzzers)
cargo test --release

# Run Criterion release benchmarks
cargo bench
```

On Windows, you can also run the all-in-one build, test, and C-ABI verification script:

```powershell
.\scripts\build_all.ps1
```

---

## 2. Set Up the Needle 3 Model & Cactus Runtime

Model weights (`.cact`, `.safetensors`) and shared runtime binaries (`libcactus.dll` / `libcactus.so`) are excluded from git. Download the base Needle 3 model and Cactus runtime into `models/needle3/`:

```powershell
# Create a Python 3.12 virtual environment and install cactus-compute[train]
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe "cactus-compute[train]" huggingface_hub

# Optional: disable telemetry
$env:CACTUS_TELEMETRY = "0"

# Fetch the native Cactus runtime library (libcactus.dll / libcactus.so) and Needle 3 weights
.\.venv\Scripts\cactus.exe fetch --out models\needle3
.\.venv\Scripts\cactus.exe download needle3 --out models\needle3
.\.venv\Scripts\cactus.exe download needle3.safetensors --out models\needle3
```

> **Tip:** If you downloaded a pre-trained `qmorph_needle3_*.cact` checkpoint (e.g. `qmorph_needle3_8L.cact`) from Releases, place it directly in `models/needle3/`. Otherwise, run the fine-tuning step in [Section 6](#6-train-fine-tune--export-cact-models) to produce `6L`, `8L`, `12L`, and `20L` quantized `.cact` archives.

### Model Layer Variants (`W4A8` Quantized `.cact`)

| Variant | Approx. Size | Trade-off |
| :--- | :---: | :--- |
| `qmorph_needle3_6L*.cact` | ~17 MiB | Fastest CPU latency, lowest memory |
| `qmorph_needle3_8L*.cact` | ~26 MiB | **Recommended** balance of speed and accuracy |
| `qmorph_needle3_12L*.cact` | ~38 MiB | Higher capacity |
| `qmorph_needle3_20L*.cact` | ~61 MiB | Full 20-layer depth |
| `needle3.cact` | ~34 MiB | Base untuned Needle 3 weights |

---

## 3. Running the Model

### Option A: Embedded in `qmorph_cli` (Simulation + Operator)

```powershell
# 1. Probe detected CPU SIMD / hardware capabilities
.\target\release\qmorph_cli.exe info

# 2. Deterministic headless simulation + 3D GLB export (native fallback controller)
.\target\release\qmorph_cli.exe run `
  --ticks 200 `
  --seed 20261127 `
  --grid 12 `
  --pop 64 `
  --export-glb organism.glb

# 3. Simulation with the embedded Needle 3 model invoked every 50 ticks
.\target\release\qmorph_cli.exe run `
  --ticks 200 `
  --seed 20261127 `
  --operator-interval 50 `
  --needle-lib models\needle3\libcactus.dll `
  --needle-cact models\needle3\qmorph_needle3_8L.cact `
  --export-glb out.glb `
  --trace-jsonl sim_trace.jsonl
```

**CLI Flags:**
- `--ticks <N>` — Number of simulation ticks to advance (default: `50`).
- `--seed <U64>` — Deterministic RNG seed.
- `--grid <N>` — Cubic 3D simulation grid dimensions `N x N x N` (default: `12`).
- `--pop <N>` — Initial cell population (default: `64`).
- `--operator-interval <N>` — Invoke Needle 3 every `N` ticks (`0` disables the operator; omitting `--needle-lib`/`--needle-cact` falls back to the deterministic native controller).
- `--needle-lib <PATH>` — Path to `libcactus.dll` (or `libcactus.so` on Linux).
- `--needle-cact <PATH>` — Path to the `.cact` model weights.
- `--export-glb <PATH>` — Export the final 3D morphogenetic mesh in Binary glTF 2.0 (`.glb`).
- `--trace-jsonl <PATH>` — Export per-tick simulation telemetry as JSONL.

---

### Option B: Direct Python Inference (Standalone)

Run inference directly against any `.cact` file using the Cactus Python SDK and `tools/tools_schema.json`:

```python
import json
from pathlib import Path
import cactus

cactus.set_threads(4)

tools_compact = json.dumps(
    json.loads(Path("tools/tools_schema.json").read_text(encoding="utf-8")),
    separators=(",", ":"),
    ensure_ascii=False,
)

agent = cactus.Cactus(
    tools=tools_compact,
    weights="models/needle3/qmorph_needle3_8L.cact",
    auto_date=False,
    stateless=True,
)

prompt = (
    "MODE:BIN_OP\n"
    "T:5000\n"
    "ATP:0.140\n"
    "SHR:0.890\n"
    "POP:112\n"
    "CFL:0.150\n"
    "ADH:0.220\n"
    "GOAL:MAX_ADHESION"
)

agent.reset()
result = agent.complete(prompt, max_new_tokens=48)
print(json.dumps(result, indent=2))
```

---

### Option C: Embed in C / C++ via the C99 ABI (`include/qmorph.h`)

```c
#include "qmorph.h"
#include <stdio.h>

int main(void) {
    QmorphConfig cfg;
    qmorph_default_config(&cfg);
    cfg.seed = 20261127;
    cfg.operator_interval = 50;
    cfg.needle_lib_path  = "models/needle3/libcactus.dll";
    cfg.needle_cact_path = "models/needle3/qmorph_needle3_8L.cact";

    QmorphHandle* eng = NULL;
    if (qmorph_init(&cfg, &eng) != QM_OK) {
        fprintf(stderr, "Failed to initialize qmorph engine\n");
        return 1;
    }

    qmorph_step(eng, 200);

    QmorphTelemetry tel;
    qmorph_get_telemetry(eng, &tel);
    printf("Tick %llu | Pop %u | Operator calls: %llu (rejected: %llu)\n",
           tel.tick, tel.population, tel.operator_calls, tel.operator_rejections);

    qmorph_destroy(eng);
    return 0;
}
```

Compile and run the included C99 example (MSVC x64 Developer Command Prompt):

```powershell
cl /nologo /W4 /I include examples\c_integration.c target\release\qmorph.dll.lib /Fe:target\release\c_integration.exe
.\target\release\c_integration.exe
```

---

## 4. Prompt Format & Tool Schema

The Needle 3 operator accepts compact telemetry snapshots prefixed with `MODE:BIN_OP` and ending with `GOAL:<OBJECTIVE>` (for example `MAX_ADHESION`, `HOLD_STEADY`, `STABILIZE`, `EMIT_GLB`, or `MONITOR_ONLY`).

Outputs are validated against `tools/tools_schema.json`:

| Tool | Arguments & Bounds | Purpose |
| :--- | :--- | :--- |
| `exec_bin` | `kernel_id`: `advect_fast` \| `diffuse_adapt` \| `grn_boost` \| `quantum_sync`; `intensity`: `[0.0, 1.0]` | Execute a JIT-compiled kernel |
| `patch_dna` | `target_group`: `all` \| `low_atp` \| `high_shear` \| `boundary`; `gene_idx`: `0..7`; `delta`: `[-0.5, 0.5]` | Patch a cohort's regulatory gene |
| `set_field` | `field`: `0..3` (nutrient/enzyme/heat/chemical); `x, y, z, val`: `[0.0, 1.0]` | Deposit a 3D field impulse |
| `step` | `ticks`: `1..5000`; `mut`: `[0.0, 0.25]` | Advance simulation with mutation rate |
| `emit_mesh` | `resolution`: `16..64`; `format`: `glb` \| `obj` | Export a 3D morphogenetic mesh |

Invalid telemetry (`NaN`, `inf`, `POP:0`, negative fields) or monitor-only/conflicting goals trigger safe abstention (no tool call).

---

## 5. Evaluation & Benchmarking

```powershell
# Latency, throughput (calls/sec), and RSS memory benchmark
.\.venv\Scripts\python.exe tools\benchmark.py `
  --weights models\needle3\qmorph_needle3_8L.cact `
  --iters 30

# Tool accuracy, argument exactness, abstention metrics, ECE & Brier score
.\.venv\Scripts\python.exe tools\validate_model.py `
  --weights models\needle3\qmorph_needle3_8L.cact `
  --limit 200 `
  --threads 4 `
  --native-gate

# Full held-out validation + test suite (multi-step control, OOD safety, error recovery)
.\.venv\Scripts\python.exe tools\eval_needle3_suite.py `
  --weights models\needle3\qmorph_needle3_8L.cact `
  --val-limit 120 `
  --test-limit 200 `
  --threads 4 `
  --max-new-tokens 48
```

---

## 6. Train, Fine-Tune & Export `.cact` Models

### Full Automated Pipeline
Generates real simulation telemetry traces, builds a 10,500-example dataset, LoRA fine-tunes on `needle3.safetensors`, exports `6L`/`8L`/`12L`/`20L` `.cact` models, and runs validation:

```powershell
.\scripts\train_needle3.ps1
```

### Direct-Rung QAT LoRA Fine-Tuning (Target Depth)
Generate the train/val/test splits first (if not already present), then fine-tune a specific layer depth (e.g. `6` or `8` layers) directly with quantization-aware LoRA, held-out validation early stopping, and direct `W4A8` `.cact` export:

```powershell
# 1. Generate telemetry traces and train/val/test JSONL splits
.\target\release\qmorph_cli.exe run --ticks 200 --seed 20261127 --trace-jsonl models\needle3\sim_traces.jsonl
.\.venv\Scripts\python.exe tools\generate_dataset.py --total 10500 --trace-file models\needle3\sim_traces.jsonl

# 2. Run direct-rung QAT LoRA fine-tuning and export .cact
.\.venv\Scripts\python.exe tools\train_needle3_rung.py `
  --train tools\train_needle_binary.jsonl `
  --val tools\val_needle_binary.jsonl `
  --checkpoint models\needle3\checkpoints\needle3.safetensors `
  --layers 8 `
  --epochs 4 `
  --batch-size 4 `
  --grad-accum 2 `
  --lr 2.2e-3 `
  --lora-rank 16 `
  --lora-alpha 32 `
  --short-think `
  --out-lora models\needle3\qmorph_lora_8L.safetensors `
  --out-cact models\needle3\qmorph_needle3_8L.cact
```

---
## Benchmarks

Measured on Windows `x86_64` (8 logical cores, `AVX2+FMA`, CPU-only inference).

### Simulation Engine (`qmorph_cli --release`)

| Workload (200 ticks, 12x12x12 grid, up to 256 cells) | Total Time | Time / Tick | Peak Engine Memory | Operator Calls / Rejections |
| :--- | :---: | :---: | :---: | :---: |
| Core engine only (no operator) | 260.4 ms | 1.30 ms/tick (~768 ticks/s) | 192.8 KB | 0 / 0 |
| Core engine + `qmorph_needle3_8L_v7.cact` (every 50 ticks) | 3,504.4 ms | 17.52 ms/tick | 192.8 KB | 4 / 0 |

### Needle 3 Local Operator (`tools/benchmark.py`, 30 iterations)

| Model (`W4A8` `.cact`) | File Size | Mean Latency | p50 Latency | p95 Latency | Throughput | RAM Delta (Total RSS) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `qmorph_needle3_8L_v7.cact` *(recommended)* | 26.12 MiB | 334.8 ms | 293.8 ms | 471.2 ms | 2.99 calls/s | +16.7 MiB (42.6 MiB) |
| `qmorph_needle3_6L_v7.cact` *(ultra-light)* | 16.62 MiB | 190.9 ms | 186.4 ms | 198.5 ms | 5.24 calls/s | +11.5 MiB (37.2 MiB) |

### Accuracy on Unseen Test Split (`tools/validate_model.py`, N = 100, 4 threads)

For the recommended **`qmorph_needle3_8L_v7.cact`** model:
- **Invalid call rate:** `0.0%` (strict schema & bounds validated)
- **Overall tool selection accuracy:** `76.0%` (`100%` on `patch_dna`, `step`, and `emit_mesh`)
- **Exact argument accuracy:** `70.7%` (`100%` on categorical, coordinate, and integer arguments; `91.7%` on floats)
- **Safe abstention accuracy:** `82.0%`
## License

Apache-2.0
