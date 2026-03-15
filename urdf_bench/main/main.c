#include "model.h"
#include "baseline.h"
#include "esp_timer.h"
#include "esp_log.h"
#include <stddef.h>
#include <math.h>

#define WARMUP_ITERS 1000
#define BENCH_ITERS  10000
#define N_JOINT_CONFIGS 3

void app_main(void) {
    /* Multiple joint configurations to test diverse code paths */
    float joint_configs[N_JOINT_CONFIGS][6] = {
        { 0.0f, -1.57f, 1.57f, 0.0f, 1.57f, 0.0f },   /* original */
        { 0.5f, -0.78f, 0.78f, 0.5f, -0.78f, 0.5f },   /* mid-range */
        { 1.0f, -2.5f,  2.0f,  -1.0f, 0.0f,  3.0f },   /* near limits */
    };

    float transform_timber[16];
    float transform_baseline[16];

    TimberCtx* ctx = NULL;
#ifdef TIMBER_REQUIRES_CONTEXT
    timber_init(&ctx);
#endif

    /* Warmup Timber — cycle joint configs */
    for (int i = 0; i < WARMUP_ITERS; i++) {
        timber_infer_single(joint_configs[i % N_JOINT_CONFIGS], transform_timber, ctx);
    }

    int64_t start = esp_timer_get_time();
    for (int i = 0; i < BENCH_ITERS; i++) {
        timber_infer_single(joint_configs[i % N_JOINT_CONFIGS], transform_timber, ctx);
    }
    int64_t elapsed_timber = esp_timer_get_time() - start;
    volatile float sink1 = transform_timber[3];
    (void)sink1;

    /* Warmup Baseline — cycle joint configs */
    for (int i = 0; i < WARMUP_ITERS; i++) {
        baseline_fk(joint_configs[i % N_JOINT_CONFIGS], transform_baseline);
    }

    start = esp_timer_get_time();
    for (int i = 0; i < BENCH_ITERS; i++) {
        baseline_fk(joint_configs[i % N_JOINT_CONFIGS], transform_baseline);
    }
    int64_t elapsed_baseline = esp_timer_get_time() - start;
    volatile float sink2 = transform_baseline[3];
    (void)sink2;

    float avg_us_timber = (float)elapsed_timber / BENCH_ITERS;
    float avg_us_baseline = (float)elapsed_baseline / BENCH_ITERS;

    /* Verify FK positions match for all joint configs */
    int all_match = 1;
    for (int c = 0; c < N_JOINT_CONFIGS; c++) {
        timber_infer_single(joint_configs[c], transform_timber, ctx);
        baseline_fk(joint_configs[c], transform_baseline);
        for (int j = 0; j < 16; j++) {
            if (fabsf(transform_timber[j] - transform_baseline[j]) > 1e-4f) {
                all_match = 0;
                break;
            }
        }
    }

    /* Print final FK for the canonical config */
    timber_infer_single(joint_configs[0], transform_timber, ctx);
    baseline_fk(joint_configs[0], transform_baseline);

    ESP_LOGI("BENCH", "=== URDF FK Benchmark ===");
    ESP_LOGI("BENCH", "Robot: 6-DOF UR5e arm");
    ESP_LOGI("BENCH", "Iterations: %d (warmup: %d), %d joint configs",
             BENCH_ITERS, WARMUP_ITERS, N_JOINT_CONFIGS);
    ESP_LOGI("BENCH", "Timber Avg latency: %.2f us", avg_us_timber);
    ESP_LOGI("BENCH", "Baseline Avg latency: %.2f us", avg_us_baseline);
    ESP_LOGI("BENCH", "Speedup: %.2fx", avg_us_baseline / avg_us_timber);
    ESP_LOGI("BENCH", "Timber pos: [%.4f, %.4f, %.4f]",
             transform_timber[3], transform_timber[7], transform_timber[11]);
    ESP_LOGI("BENCH", "Baseline pos: [%.4f, %.4f, %.4f]",
             transform_baseline[3], transform_baseline[7], transform_baseline[11]);
    ESP_LOGI("BENCH", "All %d configs match: %s", N_JOINT_CONFIGS, all_match ? "YES" : "NO");
    ESP_LOGI("BENCH", "BENCH_COMPLETE");

#ifdef TIMBER_REQUIRES_CONTEXT
    timber_free(ctx);
#endif
}
