#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "qmorph.h"

int main(void) {
    printf("Version: %s\n", qmorph_get_version());

    QmorphCapabilities caps;
    if (qmorph_get_capabilities(&caps) != QM_OK) {
        fprintf(stderr, "qmorph_get_capabilities failed\n");
        return 1;
    }
    printf("Capabilities: simd=%u cores=%u cache_line=%u flags=0x%llx\n",
           caps.simd_backend, caps.logical_cores, caps.cache_line_bytes,
           (unsigned long long)caps.feature_flags);

    QmorphConfig cfg;
    qmorph_default_config(&cfg);
    cfg.seed = 123456789ULL;
    cfg.grid_nx = 10;
    cfg.grid_ny = 10;
    cfg.grid_nz = 10;
    cfg.initial_population = 32;
    cfg.max_population = 128;

    QmorphHandle* eng = NULL;
    int32_t rc = qmorph_init(&cfg, &eng);
    if (rc != QM_OK || eng == NULL) {
        fprintf(stderr, "qmorph_init failed: %d\n", rc);
        return 2;
    }

    if (qmorph_set_field(eng, QM_FIELD_NUTRIENT, 0.5f, 0.5f, 0.5f, 0.9f) != QM_OK) {
        fprintf(stderr, "qmorph_set_field failed\n");
        qmorph_destroy(eng);
        return 3;
    }

    QmorphDnaPatch patch = { 0, 3, 0.2f };
    if (qmorph_patch_dna(eng, &patch) != QM_OK) {
        fprintf(stderr, "qmorph_patch_dna failed\n");
        qmorph_destroy(eng);
        return 4;
    }

    if (qmorph_step(eng, 15) != QM_OK) {
        fprintf(stderr, "qmorph_step failed\n");
        qmorph_destroy(eng);
        return 5;
    }

    QmorphTelemetry tel;
    if (qmorph_get_telemetry(eng, &tel) != QM_OK) {
        fprintf(stderr, "qmorph_get_telemetry failed\n");
        qmorph_destroy(eng);
        return 6;
    }
    printf("Telemetry: tick=%llu pop=%u mean_atp=%.3f mean_shear=%.3f cfl=%.3f mem=%llu bytes\n",
           (unsigned long long)tel.tick, tel.population, tel.mean_atp, tel.mean_shear,
           tel.cfl_number, (unsigned long long)tel.current_memory_bytes);

    QmorphMeshBuffer mesh;
    rc = qmorph_export_mesh(eng, 16, QM_MESH_FORMAT_GLB, &mesh);
    if (rc != QM_OK || mesh.data == NULL || mesh.len < 20) {
        fprintf(stderr, "qmorph_export_mesh failed: %d\n", rc);
        qmorph_destroy(eng);
        return 7;
    }
    printf("Exported GLB: %zu bytes, verts=%u, tris=%u, watertight=%u\n",
           mesh.len, mesh.vertex_count, mesh.triangle_count, mesh.is_watertight);
    qmorph_free_mesh(&mesh);

    if (qmorph_reset(eng, 987654321ULL) != QM_OK) {
        fprintf(stderr, "qmorph_reset failed\n");
        qmorph_destroy(eng);
        return 8;
    }

    qmorph_destroy(eng);
    printf("C-ABI integration test PASSED.\n");
    return 0;
}
