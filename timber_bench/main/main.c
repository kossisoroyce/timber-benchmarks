#include <stdio.h>
#include <math.h>
#include "model.h"
#include "esp_timer.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_system.h"

#define WARMUP_ITERS  1000
#define BENCH_ITERS   10000
#define N_INPUT_VECS  4

void app_main(void) {
    size_t heap_before = esp_get_free_heap_size();

    TimberCtx* ctx = NULL;
#ifdef TIMBER_REQUIRES_CONTEXT
    timber_init(&ctx);
#endif

    size_t heap_after_init = esp_get_free_heap_size();
    size_t ram_usage = heap_before > heap_after_init ? (heap_before - heap_after_init) : 0;

    /* Diverse input vectors: zeros, ones, alternating, spread */
    float input_vecs[N_INPUT_VECS][TIMBER_N_FEATURES];
    for (int j = 0; j < TIMBER_N_FEATURES; j++) {
        input_vecs[0][j] = 0.0f;
        input_vecs[1][j] = 1.0f;
        input_vecs[2][j] = (j % 2 == 0) ? 0.5f : -0.5f;
        input_vecs[3][j] = (float)(j * 3.7f - 15.0f);
    }

    float outputs[TIMBER_N_OUTPUTS] = {0.0f};

    /* Warmup — cycle through all input vectors */
    for (int i = 0; i < WARMUP_ITERS; i++) {
        timber_infer_single(input_vecs[i & 3], outputs, ctx);
    }

    /* Timed run — cycle through all input vectors (& 3 avoids expensive modulo) */
    int64_t start = esp_timer_get_time();
    for (int i = 0; i < BENCH_ITERS; i++) {
        timber_infer_single(input_vecs[i & 3], outputs, ctx);
    }
    int64_t elapsed = esp_timer_get_time() - start;

    volatile float sink = outputs[0];
    (void)sink;

    float avg_latency_us = (float)elapsed / BENCH_ITERS;

    /* Record predictions for each input vector */
    float predictions[N_INPUT_VECS];
    for (int v = 0; v < N_INPUT_VECS; v++) {
        timber_infer_single(input_vecs[v], outputs, ctx);
        predictions[v] = outputs[0];
    }

    ESP_LOGI("BENCH", "=== Timber Benchmark ===");
    ESP_LOGI("BENCH", "Model: breast_cancer_xgb (50 trees, depth 4, 30 features)");
    ESP_LOGI("BENCH", "Iterations: %d (warmup: %d), %d input vectors", BENCH_ITERS, WARMUP_ITERS, N_INPUT_VECS);
    ESP_LOGI("BENCH", "Avg latency: %.2f us", avg_latency_us);
    ESP_LOGI("BENCH", "RAM usage: %u bytes", ram_usage);
    for (int v = 0; v < N_INPUT_VECS; v++) {
        ESP_LOGI("BENCH", "Prediction[input_%d]: %.4f", v, predictions[v]);
    }
    ESP_LOGI("BENCH", "BENCH_COMPLETE");

#ifdef TIMBER_REQUIRES_CONTEXT
    timber_free(ctx);
#endif
}
