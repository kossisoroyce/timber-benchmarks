#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "esp_timer.h"
#include "esp_heap_caps.h"
#include "esp_system.h"
#include "esp_log.h"
#include "model.h"
#include <cmath>

#define WARMUP_ITERS 1000
#define BENCH_ITERS 10000
#define N_INPUT_VECS 4

extern "C" void app_main(void) {
    tflite::InitializeTarget();

    size_t heap_before = esp_get_free_heap_size();

    const tflite::Model* model = tflite::GetModel(g_model_data);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE("BENCH", "Model schema mismatch!");
        return;
    }

    tflite::MicroMutableOpResolver<2> resolver;
    resolver.AddFullyConnected();
    resolver.AddLogistic();

    const int tensor_arena_size = 64 * 1024;
    uint8_t* tensor_arena = (uint8_t*)heap_caps_malloc(tensor_arena_size, MALLOC_CAP_8BIT);

    tflite::MicroInterpreter interpreter(model, resolver, tensor_arena, tensor_arena_size);
    interpreter.AllocateTensors();

    size_t heap_after_init = esp_get_free_heap_size();
    size_t ram_usage = heap_before > heap_after_init ? (heap_before - heap_after_init) : 0;

    TfLiteTensor* input_tensor = interpreter.input(0);
    TfLiteTensor* output_tensor = interpreter.output(0);

    /* Diverse input vectors */
    float input_vecs[N_INPUT_VECS][30];
    for (int j = 0; j < 30; j++) {
        input_vecs[0][j] = 0.0f;
        input_vecs[1][j] = 1.0f;
        input_vecs[2][j] = (j % 2 == 0) ? 0.5f : -0.5f;
        input_vecs[3][j] = (float)(j * 3.7f - 15.0f);
    }

    /* Warmup — cycle inputs */
    for (int i = 0; i < WARMUP_ITERS; i++) {
        for (int j = 0; j < 30; j++)
            input_tensor->data.f[j] = input_vecs[i & 3][j];
        interpreter.Invoke();
    }

    /* Timed run — cycle inputs */
    int64_t start = esp_timer_get_time();
    for (int i = 0; i < BENCH_ITERS; i++) {
        for (int j = 0; j < 30; j++)
            input_tensor->data.f[j] = input_vecs[i & 3][j];
        interpreter.Invoke();
    }
    int64_t elapsed = esp_timer_get_time() - start;

    volatile float sink = output_tensor->data.f[0];
    (void)sink;

    float avg_latency_us = (float)elapsed / BENCH_ITERS;

    /* Final predictions for each input */
    float predictions[N_INPUT_VECS];
    for (int v = 0; v < N_INPUT_VECS; v++) {
        for (int j = 0; j < 30; j++)
            input_tensor->data.f[j] = input_vecs[v][j];
        interpreter.Invoke();
        predictions[v] = output_tensor->data.f[0];
    }

    ESP_LOGI("BENCH", "=== TFLite Micro Benchmark ===");
    ESP_LOGI("BENCH", "Iterations: %d (warmup: %d), %d input vectors", BENCH_ITERS, WARMUP_ITERS, N_INPUT_VECS);
    ESP_LOGI("BENCH", "Avg latency: %.2f us", avg_latency_us);
    ESP_LOGI("BENCH", "RAM usage: %u bytes", ram_usage);
    for (int v = 0; v < N_INPUT_VECS; v++) {
        ESP_LOGI("BENCH", "Prediction[input_%d]: %.4f", v, predictions[v]);
    }
    ESP_LOGI("BENCH", "BENCH_COMPLETE");
}
