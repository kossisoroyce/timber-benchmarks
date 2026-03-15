#include <stdio.h>
#include "model.h"
#include "esp_timer.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_system.h"

#define WARMUP_ITERS  1000
#define BENCH_ITERS   10000

void app_main(void) {
    size_t heap_before = esp_get_free_heap_size();

    TimberCtx* ctx = NULL;
#ifdef TIMBER_REQUIRES_CONTEXT
    timber_init(&ctx);
#endif

    size_t heap_after_init = esp_get_free_heap_size();
    size_t ram_usage = heap_before > heap_after_init ? (heap_before - heap_after_init) : 0;

    /*
     * Fixed zero-vector input for scaling study.
     * The goal is to isolate latency vs. tree depth; diverse inputs would
     * confound the measurement because different tree structures route
     * different inputs to different depths.
     */
    float inputs[TIMBER_N_FEATURES] = {0.0f};
    float outputs[TIMBER_N_OUTPUTS] = {0.0f};

    for (int i = 0; i < WARMUP_ITERS; i++) {
        timber_infer_single(inputs, outputs, ctx);
    }

    int64_t start = esp_timer_get_time();
    for (int i = 0; i < BENCH_ITERS; i++) {
        timber_infer_single(inputs, outputs, ctx);
    }
    int64_t elapsed = esp_timer_get_time() - start;

    volatile float sink = outputs[0];
    (void)sink;

    float avg_latency_us = (float)elapsed / BENCH_ITERS;

    ESP_LOGI("BENCH", "=== Timber Scaling Benchmark ===");
    ESP_LOGI("BENCH", "Iterations: %d (warmup: %d)", BENCH_ITERS, WARMUP_ITERS);
    ESP_LOGI("BENCH", "Avg latency: %.2f us", avg_latency_us);
    ESP_LOGI("BENCH", "RAM usage: %u bytes", ram_usage);
    ESP_LOGI("BENCH", "BENCH_COMPLETE");

#ifdef TIMBER_REQUIRES_CONTEXT
    timber_free(ctx);
#endif
}
