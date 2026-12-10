#ifndef QMORPH_H
#define QMORPH_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Status / Error Codes ---- */
#define QM_OK                       0
#define QM_ERR_NULL_PTR            -1
#define QM_ERR_INVALID_ARG         -2
#define QM_ERR_OUT_OF_MEMORY       -3
#define QM_ERR_JIT_REJECTED        -4
#define QM_ERR_NUMERIC_INSTABILITY -5
#define QM_ERR_OPERATOR_REJECTED   -6
#define QM_ERR_MESH_INVALID        -7
#define QM_ERR_IO                  -8
#define QM_ERR_NOT_AVAILABLE       -9
#define QM_ERR_INTERNAL_PANIC      -99

/* ---- Field Identifiers for qmorph_set_field ---- */
#define QM_FIELD_NUTRIENT 0
#define QM_FIELD_ENZYME   1
#define QM_FIELD_HEAT     2
#define QM_FIELD_CHEMICAL 3

/* ---- Mesh Export Formats ---- */
#define QM_MESH_FORMAT_GLB 0
#define QM_MESH_FORMAT_OBJ 1

/* ---- SIMD Backend Identifiers ---- */
#define QM_SIMD_SCALAR   0
#define QM_SIMD_AVX2_FMA 1
#define QM_SIMD_AVX512   2
#define QM_SIMD_NEON     3

/* ---- Capability Bitmask Flags ---- */
#define QM_CAP_SSE42          (1ULL << 0)
#define QM_CAP_AVX            (1ULL << 1)
#define QM_CAP_AVX2           (1ULL << 2)
#define QM_CAP_FMA            (1ULL << 3)
#define QM_CAP_AVX512F        (1ULL << 4)
#define QM_CAP_NEON           (1ULL << 5)
#define QM_CAP_VULKAN_RUNTIME (1ULL << 6)
#define QM_CAP_CUDA_DRIVER    (1ULL << 7)
#define QM_CAP_GPU_ENABLED    (1ULL << 8)

/* Opaque engine handle.
 * Thread-safety: Distinct QmorphHandle instances are fully independent and may
 * be stepped concurrently on different threads. Concurrent calls on the SAME
 * QmorphHandle require external synchronization by the caller.
 */
typedef struct QmorphHandle QmorphHandle;

typedef struct QmorphConfig {
    uint64_t seed;
    uint32_t grid_nx;
    uint32_t grid_ny;
    uint32_t grid_nz;
    uint32_t initial_population;
    uint32_t max_population;
    uint32_t num_qubits;
    uint32_t num_threads;        /* 0 = auto-detect */
    uint32_t operator_interval;  /* 0 = disabled, N = invoke Needle 3 / fallback every N ticks */
    uint64_t memory_budget_bytes;/* 0 = default 256 MiB */
    float    dt;                 /* simulation timestep */
    float    base_mutation_rate; /* base probability per cell per tick */
    const char* needle_lib_path; /* optional NULL-terminated path to Cactus shared library */
    const char* needle_cact_path;/* optional NULL-terminated path to .cact weights */
} QmorphConfig;

typedef struct QmorphTelemetry {
    uint64_t tick;
    uint32_t population;
    uint32_t total_divisions;
    uint32_t total_deaths;
    float    mean_atp;
    float    total_atp;
    float    mean_shear;
    float    max_velocity;
    float    cfl_number;
    float    max_divergence;
    float    mean_adhesion;
    float    mean_nutrient;
    float    mean_heat;
    float    entanglement_entropy;
    float    genetic_diversity;
    uint64_t current_memory_bytes;
    uint64_t peak_memory_bytes;
    uint64_t operator_calls;
    uint64_t operator_rejections;
    uint32_t active_bonds;
    uint32_t jit_cache_entries;
} QmorphTelemetry;

typedef struct QmorphCapabilities {
    uint32_t simd_backend;
    uint32_t logical_cores;
    uint32_t cache_line_bytes;
    uint32_t reserved;
    uint64_t feature_flags;
} QmorphCapabilities;

typedef struct QmorphDnaPatch {
    uint32_t target_group; /* 0=all, 1=low_atp, 2=high_shear, 3=boundary */
    uint32_t gene_index;   /* 0..7 */
    float    delta;        /* clamped to [-0.5, 0.5] */
} QmorphDnaPatch;

/* Owned by the library upon return from qmorph_export_mesh.
 * Caller MUST release via qmorph_free_mesh(&buf).
 */
typedef struct QmorphMeshBuffer {
    uint8_t* data;
    size_t   len;
    uint32_t vertex_count;
    uint32_t triangle_count;
    uint32_t is_watertight;
} QmorphMeshBuffer;

/* Populate a QmorphConfig with safe default values. */
void qmorph_default_config(QmorphConfig* out_config);

/* Create a new engine instance. Caller owns the handle and must call qmorph_destroy(). */
int32_t qmorph_init(const QmorphConfig* config, QmorphHandle** out_handle);

/* Destroy an engine instance and release all memory. Safe to pass NULL. */
void qmorph_destroy(QmorphHandle* handle);

/* Advance the simulation deterministically by `ticks` steps. */
int32_t qmorph_step(QmorphHandle* handle, uint32_t ticks);

/* Reset the simulation to initial state using `new_seed`. */
int32_t qmorph_reset(QmorphHandle* handle, uint64_t new_seed);

/* Deposit/set a localized Gaussian/voxel impulse in field `field_id` at normalized coords [0, 1]^3. */
int32_t qmorph_set_field(
    QmorphHandle* handle,
    uint32_t field_id,
    float nx,
    float ny,
    float nz,
    float value
);

/* Copy the latest compact telemetry snapshot into `out_telemetry`. */
int32_t qmorph_get_telemetry(const QmorphHandle* handle, QmorphTelemetry* out_telemetry);

/* Apply a validated regulatory DNA patch to the target cellular cohort. */
int32_t qmorph_patch_dna(QmorphHandle* handle, const QmorphDnaPatch* patch);

/* Extract a morphogenetic 3D mesh (GLB or OBJ) and return an owned byte buffer.
 * Caller MUST free via qmorph_free_mesh().
 */
int32_t qmorph_export_mesh(
    QmorphHandle* handle,
    uint32_t resolution,
    uint32_t format,
    QmorphMeshBuffer* out_mesh
);

/* Release a mesh buffer returned by qmorph_export_mesh(). */
void qmorph_free_mesh(QmorphMeshBuffer* mesh);

/* Return a static null-terminated library version string (do not free). */
const char* qmorph_get_version(void);

/* Query runtime-detected hardware capabilities. */
int32_t qmorph_get_capabilities(QmorphCapabilities* out_caps);

#ifdef __cplusplus
}
#endif

#endif /* QMORPH_H */
