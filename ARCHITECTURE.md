# `libqmorph` Architecture Specification

`libqmorph` is a headless, native, bare-metal Rust computational library and simulation engine with a stable C99 ABI (`include/qmorph.h`). It contains no GUI, no frontend, and no HTTP/web server.

## 1. Five Core Computational Subsystems

1. **Quantum Register Core (`src/quantum/`)**
   - **Bit-Packed Registers (`u64` / `u128`)**: Classical computational-basis register ops and 2-bit DNA base-pair encoding (`A=00, C=01, G=10, T=11`; 32 bp in `u64`, 64 bp in `u128`), coupled to environmental shear/radiation mutation triggers.
   - **Aaronson-Gottesman CHP Stabilizer Tableau**: Bit-packed $2n \times (2n+1)$ binary symplectic tableau supporting 64-qubit and 128-qubit Clifford simulation (`H`, `S`, `Sdg`, `X`, `Y`, `Z`, `CNOT`, `CZ`, `SWAP`), exact deterministic/stochastic Z-basis measurement, and bipartite entanglement entropy via $\mathbb{F}_2$ symplectic rank.
   - **Exact State-Vector Oracle (`n <= 16`)**: Dense complex amplitude vector (`Complex64`) supporting universal gates (Clifford + `T`, `Rx`, `Ry`, `Rz`, `Toffoli`) used for amplitude/phase queries and ground-truth verification of the stabilizer tableau and Feynman path-integral simulator.
   - **Feynman Path-Integral Approximator**: Sum-over-histories transition amplitude $\langle y | U_m \cdots U_1 | x \rangle$ with exact traversal for bounded branching and deterministic sampled estimation for deeper circuits.
   - **Scientific Constraint**: Storing 128 bits in a `u128` does **not** represent an arbitrary 128-qubit quantum state (which requires $2^{128}$ complex amplitudes). Stabilizer simulation efficiently covers the Clifford/stabilizer subspace per the Gottesman-Knill theorem; non-Clifford universality requires exponential resources in the general case.

2. **Native JIT Compiler (`src/compiler/`)**
   - Compact DSL lexer/parser (`dsl.rs`) -> typed SSA IR (`ir.rs`) -> optimization passes (`opt.rs`: constant folding, dead-code elimination, quantum gate fusion) -> strict IR & machine-code verifier (`verifier.rs`) -> native codegen (`codegen_x86_64.rs` for Windows x64 & System V AMD64; `codegen_arm64.rs` for AArch64 AAPCS64).
   - **W^X Executable Memory (`exec_mem.rs`)**: Allocates `RW` pages (`VirtualAlloc` / `mmap`), verifies emitted bytes against strict opcode allowlist and bounds, transitions to `RX` (`VirtualProtect` / `mprotect` + icache flush). Never allocates `RWX`.
   - **Security Boundary**: Arbitrary model-generated machine code is never accepted or executed. Every compiled kernel originates from validated DSL/SSA IR and passes through `Verifier`.
   - **Reference Interpreter (`interpreter.rs`)**: Executes SSA IR directly for correctness validation and JIT-vs-interpreter benchmarking.

3. **Multi-Physics Numerical Engine (`src/science/`)**
   - Cache-line (64-byte) aligned Structure-of-Arrays (SoA) buffers (`AlignedBuffer<T>`, `DoubleBuffer<T>`) with zero per-tick heap allocations.
   - Runtime-dispatched **AVX2+FMA** SIMD kernels (`simd.rs`) + Rayon parallelism, with portable scalar fallback (and AArch64 NEON path).
   - **3D Incompressible Navier-Stokes (`fluid.rs`)**: Semi-Lagrangian advection, implicit Red-Black SOR viscous diffusion, divergence-free pressure projection, shear-rate tensor extraction, and CFL monitoring.
   - **3D Reaction-Diffusion & Scalar Fields (`fields.rs`)**: Gray-Scott $(u, v)$ + Heat, Nutrient, and Enzyme diffusion with Neumann/Dirichlet/Periodic boundary conditions and Fourier stability checks.
   - **Spatial Hash & PBD (`spatial_hash.rs`, `pbd.rs`)**: Flat-array counting-sort spatial hash + Position-Based Dynamics sphere collisions, fluid drag coupling, adhesion spring constraints, and domain boundary constraints.

4. **Evolutionary Biological VM (`src/biology/`)**
   - Register-based Bio-VM executing bytecode encoded in cellular DNA (`SENSE_GRADIENT`, `METABOLIZE`, `SECRETE_ENZYME`, `BIND_NEIGHBOR`, `THRUST`, `DIVIDE`, plus arithmetic/control flow).
   - **Gene Regulatory Network (`grn.rs`)**: 8-gene bounded recurrent update modulated by local environmental fields.
   - **Strict Conservation**: Every biological instruction obeys explicit ATP and nutrient mass accounting verified via `EnergyLedger`. No free energy creation is possible.
   - **Evolution (`population.rs`)**: Quantum- and shear-triggered DNA mutations, horizontal plasmid transfer between bound neighbors, starvation/shear selection, and carrying-capacity management.

5. **Morphogenetic 3D Geometry Engine (`src/geometry/`)**
   - Composable Signed Distance Fields with smooth-minimum ($smin_k$) blending (`sdf.rs`).
   - Parametric L-system growth with mechanical stress propagation and load-bearing thickening (`lsystem.rs`).
   - QEF-based **Dual Contouring** (`dual_contouring.rs`) producing watertight manifold meshes.
   - Binary **GLB (glTF 2.0)** and Wavefront **OBJ** serializers (`export.rs`) plus topological/structural validator (`validate.rs`).

## 2. Needle 3 Local Embedded Binary Operator (`src/operator/`)

- Integrates Cactus Compute's **Needle 3** via the official `cactus.h` C ABI (`cactus_load`, `cactus_init`, `cactus_complete`, `cactus_set_threads`, `cactus_reset`), dynamically loaded with zero-allocation buffer reuse.
- Runs only at configurable tick intervals or event triggers—never on every simulation tick.
- Strictly advisory: every proposed tool call (`exec_bin`, `patch_dna`, `set_field`, `step`, `emit_mesh`) is validated by `BinaryDispatcher` for schema compliance, finite numeric bounds, and execution budgets. Malformed or unsafe calls are rejected and counted; a deterministic native rule-based dispatcher serves as fallback.

## 3. Deterministic 11-Step Execution Pipeline (`src/engine.rs`)

1. Quantum register & stabilizer evaluation
2. DNA collapse & environmental mutation
3. Biological VM execution
4. Gene Regulatory Network updates
5. 3D PDE field updates (Navier-Stokes + Gray-Scott + Heat/Nutrient/Enzyme)
6. PBD particle & adhesion spring mechanics
7. Population evolution (division, apoptosis, horizontal plasmid transfer)
8. Optional JIT compilation / cache invalidation
9. Compact telemetry aggregation
10. Optional interval/event-triggered Needle 3 advisory inference (strictly separated from deterministic core)
11. Optional on-demand Morphogenetic geometry extraction
