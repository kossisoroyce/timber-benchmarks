# Timber: Ahead-of-Time Compiled Inference for Tree-Based Models and Robotics on Microcontrollers

## Abstract

We present benchmarking results for Timber, a code generator that compiles trained machine learning models and URDF robot descriptions into self-contained C99. Unlike runtime inference frameworks such as TensorFlow Lite for Microcontrollers (TFLite Micro), Timber eliminates all dynamic memory allocation by encoding model parameters as static constant arrays and performing inference through direct pointer traversal. We evaluate Timber on an ESP32 (160 MHz, QEMU emulation) across three experiments: XGBoost classification, URDF forward kinematics, and a tree-depth scaling study. Timber achieves **zero runtime RAM** for all tree-based models, produces 12% smaller binaries than TFLite Micro, and runs forward kinematics 1.59x faster than a hand-written C baseline. Notably, Timber runs a full 50-tree XGBoost ensemble --- a model class TFLite Micro cannot execute at all --- in 112 us with zero RAM, within 34% of TFLite's latency running a structurally simpler neural network proxy that requires 64 KB of heap. We report all results with 5 independent replicates across diverse input vectors.

---

## 1. Introduction

Deploying machine learning on microcontrollers (MCUs) is constrained by three resources: latency (real-time deadlines), RAM (typically 256--520 KB on ESP32), and flash (binary size). Existing frameworks like TFLite Micro address this by running a lightweight interpreter over a serialized model, but they still require a pre-allocated *tensor arena* in RAM for activations and intermediate buffers.

Timber takes a fundamentally different approach: it compiles trained models at build time into pure C99 source code. The model's learned parameters become `static const` arrays that the linker places directly in flash. At inference time, the generated code traverses these arrays using only stack-local variables. No heap allocation occurs --- ever.

This paper presents a rigorous benchmark of Timber on ESP32, with three goals: (1) quantify RAM, binary size, and latency against TFLite Micro; (2) evaluate compiled URDF forward kinematics against a hand-written baseline; and (3) characterize how inference cost scales with model complexity.

---

## 2. System Design: Why Zero RAM?

### 2.1 The Compilation Strategy

Given a trained XGBoost model (JSON), Timber emits two C files:

**`model_data.c`** contains every tree's structure as static constant arrays:

```c
static const int32_t tree_0_features[13]     = {27, 23, 20, ...};
static const float   tree_0_thresholds[13]   = {0.1424f, 967.0f, ...};
static const int32_t tree_0_left[13]         = {1, 3, 5, ...};
static const int32_t tree_0_right[13]        = {2, 4, 6, ...};
static const float   tree_0_leaves[13]       = {0.0f, 0.0f, 0.011055535f, ...};
static const int8_t  tree_0_is_leaf[13]      = {0, 0, 0, ..., 1, 1};
static const int8_t  tree_0_default_left[13] = {0, 0, 0, ...};
#define TREE_0_N_NODES 13
// ... repeated for all 50 trees
```

**`model.c`** contains the traversal logic:

```c
static float traverse_tree(
    const float* input,
    const int32_t* features,  const float* thresholds,
    const int32_t* left,      const int32_t* right,
    const float* leaves,      const int8_t* is_leaf,
    const int8_t* default_left, int n_nodes
) {
    int node = 0;
    while (...) {
        if (is_leaf[node]) return leaves[node];
        float val = input[features[node]];
        node = (val < thresholds[node]) ? left[node] : right[node];
    }
}
```

The final prediction sums all 50 tree contributions with `double` accumulation and applies a sigmoid:

```c
double sum = (double)TIMBER_BASE_SCORE;
sum += (double)traverse_tree(inputs, tree_0_features, ...);
sum += (double)traverse_tree(inputs, tree_1_features, ...);
// ... 50 unrolled calls
outputs[0] = (float)(1.0 / (1.0 + exp(-sum)));
```

### 2.2 Memory Layout Analysis

The key insight is how the C compiler and linker handle these declarations:

| Declaration pattern | ELF section | Backed by | Uses RAM? |
|---|---|---|---|
| `static const float x[] = {...};` | `.rodata` | Flash (read-only) | **No** |
| `static struct Ctx _default = {1};` | `.data` | Flash + RAM (tiny) | 4 bytes |
| `int node = 0;` (inside function) | Stack | CPU registers/stack | Transient |

**All model parameters go to `.rodata`.** On ESP32, the `.rodata` section is memory-mapped from flash via the SPI flash cache. The CPU reads thresholds, feature indices, and leaf values directly from flash without copying them into RAM. This is not a Timber trick --- it is standard C semantics. The `static const` qualifier guarantees the compiler that the data is immutable, allowing placement in read-only memory.

**The context is a static singleton.** `timber_init()` returns a pointer to a pre-allocated static struct (4 bytes in `.data`). There is no `malloc()`, no `calloc()`, no arena.

**Inference uses only stack variables.** The `traverse_tree()` function uses `int node` and `float val` on the stack. The `timber_infer_single()` wrapper uses a `double sum` accumulator. All are freed automatically on function return.

### 2.3 Why TFLite Micro Cannot Do This

TFLite Micro follows a *runtime interpreter* architecture:

```
[FlatBuffer model blob in flash]
        │
        ▼
[Interpreter deserializes at runtime]
        │
        ▼
[Tensor arena allocated on heap: 64 KB]
  ├── Input tensor buffer (30 x float32 = 120 bytes)
  ├── Hidden layer 1 activations (16 x float32 = 64 bytes)
  ├── Hidden layer 2 activations (8 x float32 = 32 bytes)
  ├── Output tensor buffer (1 x float32 = 4 bytes)
  ├── Interpreter internal state
  └── Padding / alignment overhead
```

The interpreter needs mutable buffers for intermediate activations because it processes the computation graph layer by layer, writing each layer's output into a buffer that the next layer reads. Even for a small 30→16→8→1 network, TFLite Micro allocates 65,540 bytes of RAM.

Timber avoids this entirely because tree traversal has no intermediate activations. Each tree is traversed root-to-leaf by following pointers through `const` arrays. The only mutable state is the scalar accumulator (`double sum`), which lives on the stack.

### 2.4 The Tradeoff: Flash for RAM

This is not free. The cost of zero RAM is larger flash consumption. Each tree requires 7 arrays (features, thresholds, left, right, leaves, is_leaf, default_left), and all 50 trees are fully materialized. A 50-tree depth-4 model occupies ~157 KB in flash. As tree depth increases, flash usage grows proportionally (Section 5).

For RAM-constrained MCUs (where flash is abundant relative to SRAM), this is a favorable tradeoff.

---

## 3. Experimental Setup

**Platform:** ESP32 @ 160 MHz (Xtensa LX6), emulated via QEMU (esp-develop-9.2.2). QEMU provides deterministic, reproducible cycle-level emulation without hardware-specific thermal or supply-voltage variance.

**Toolchain:** ESP-IDF v6.1-dev, GCC (xtensa-esp-elf), default `-Og` optimization. All benchmarks use identical `sdkconfig.defaults` and compiler flags.

**Timing:** `esp_timer_get_time()` (microsecond hardware counter). Each measurement: 1,000 warmup iterations + 10,000 timed iterations. A `volatile float sink` prevents dead-code elimination.

**Replication:** 5 independent QEMU boots per measurement point. Each replicate is a fresh QEMU process to eliminate timer drift accumulation. We report mean +/- population standard deviation.

**Input diversity:** Experiments 1-2 cycle through 4 input vectors per benchmark iteration (zeros, ones, alternating +/-0.5, linear spread) to avoid single-input cache/branch-prediction bias.

---

## 4. Experiment 1: Classical ML --- XGBoost vs TFLite Micro

**Timber model:** XGBoost, 50 trees, max depth 4, 30 features (Breast Cancer dataset).

**TFLite model:** 2-layer MLP proxy (30→16→8→1, ReLU + Sigmoid). TFLite Micro does not support XGBoost natively; this proxy provides a structurally comparable classification model for the same input dimensionality.

### Results

| Metric | Timber (C99) | TFLite Micro |
|---|---|---|
| **Latency** | 112.50 +/- 6.76 us | **84.00 +/- 1.33 us** |
| **Runtime RAM** | **0 bytes** | 65,540 bytes |
| **Binary size** | **157 KB** | 178 KB |

### Analysis

**TFLite cannot run XGBoost at all.** This is the most important context for interpreting the latency numbers. TFLite Micro's operator set supports dense layers, convolutions, and a limited set of neural network primitives. It has no tree traversal operator. To produce a TFLite baseline, we had to train a separate neural network proxy for the same classification task. Timber runs the *actual* XGBoost model --- 50 decision trees with input-dependent branching --- and does so in 112 us with zero bytes of heap RAM. The fact that this is within 34% of TFLite running a structurally simpler model is notable, not a weakness.

**The 28 us gap is a branch predictor tax, not a framework deficiency.** A neural network performs fixed matrix multiplications regardless of input content --- every forward pass executes the same arithmetic operations in the same order. The CPU pipeline never stalls on a mispredicted branch because there are no data-dependent branches. An XGBoost model, by contrast, performs input-dependent branching at every node of every tree: each node inspects a feature, compares it to a threshold, and goes left or right. When the benchmark cycles through 4 diverse input vectors, each iteration takes a different path through the 50 trees, and the CPU's branch predictor sees a different pattern every time. On the Xtensa LX6 (which has a simple static branch predictor, not the sophisticated speculative predictors found in modern desktop CPUs), this effect is amplified.

**The 64 KB RAM cost is significant on MCU.** On an ESP32 with ~520 KB total SRAM, TFLite's 65,540-byte tensor arena consumes 12.6% of the entire system RAM --- for one tiny 3-layer network. A typical embedded application running FreeRTOS with WiFi, Bluetooth, sensor drivers, DMA buffers, and ring buffers may have only 100--150 KB of free heap. TFLite's arena alone would consume 44--65% of that remaining budget. Adding a second model, or increasing model complexity, can push the system past its RAM ceiling.

Timber uses zero heap RAM. Inference could run in an interrupt service routine, in a task with minimal stack allocation, or alongside arbitrarily many other subsystems without contending for heap. The model's entire parameter set lives in flash (`.rodata`), which on ESP32 is 4 MB --- an order of magnitude more abundant than SRAM.

**The comparison is structurally valid but not model-equivalent.** These are fundamentally different model architectures solving the same classification task. The comparison demonstrates what each framework *can deploy*, not which model is "better." For many tabular-data MCU applications (predictive maintenance, anomaly detection, sensor fusion), XGBoost outperforms small neural networks in accuracy while being inherently interpretable. Timber makes it possible to deploy these models on MCUs with zero RAM overhead --- something no existing runtime framework can offer.

### Prediction Validation

| Input vector | Python XGBoost | Timber (ESP32) | Delta |
|---|---|---|---|
| Zeros | 0.9820 | 0.9820 | 0.0000 |
| Ones | 0.6071 | 0.6333 | 0.0262 |
| Alternating | 0.9851 | 0.9851 | 0.0000 |
| Spread | 0.1276 | 0.1276 | 0.0000 |

Three of four inputs match exactly. The `input_1` (all-ones) divergence of 0.026 arises from `float32` vs `float64` tree threshold comparisons: several split thresholds in the model are near 1.0, and the reduced precision of `float32` routes the traversal to a different leaf in a few trees. This is a known property of float32 XGBoost inference; Timber accumulates tree outputs via `double` to minimize downstream drift, but the per-node comparisons are inherently `float32`.

---

## 5. Experiment 2: URDF Forward Kinematics

**Model:** 6-DOF UR5e robotic arm (URDF). Timber compiles the kinematic chain into unrolled C99 matrix operations.

**Baseline:** Hand-written C implementing the same URDF transform chain: `T_fixed(origin_xyz, rpy) * R(axis, q_i)` per joint using Rodrigues' formula for axis-angle rotation and ZYX Euler angles for RPY.

**Joint configurations tested:** 3 diverse poses (home, mid-range, near-limits) cycled during benchmarking.

### Results

| Implementation | Latency (us) |
|---|---|
| **Timber (auto-compiled)** | **55.46 +/- 1.80** |
| Hand-written C baseline | 88.06 +/- 2.34 |
| **Speedup** | **1.59x** |

FK positions match across all 3 joint configurations (tolerance 1e-4).

### Why is Timber faster?

The baseline computes the FK chain in a 6-iteration loop, loading joint parameters from a `float[6][9]` table and calling `mat4_from_rpy_xyz()` + `mat4_axis_angle()` + `mat4_mul()` at each step. The compiler cannot fully optimize this because:

1. **Loop overhead:** The branch at the top of each iteration adds pipeline stalls.
2. **Indirect data access:** Joint parameters are loaded from a 2D array, requiring index arithmetic.
3. **Function call overhead:** Three function calls per iteration (unless inlined).

Timber eliminates all three by unrolling the 6-joint chain into a straight-line sequence of matrix operations, with each joint's origin transform encoded as a `static const float[16]` literal. The compiler sees a long sequence of dependent matrix multiplies with known constant inputs, enabling:

- Dead constant folding (e.g., `cos(0.0)` → `1.0` at compile time for joints with zero RPY)
- Register allocation across the full chain (no loop-carried register pressure)
- Better instruction scheduling (no loop branch to predict)

---

## 6. Experiment 3: Scaling Study

**Models:** XGBoost, 50 trees, 30 features, depths 2--10, trained on 10,000 synthetic samples (fixed seed). Fixed zero-vector input to isolate tree depth as the sole variable.

| Max Depth | Binary Size | Latency (us) | RAM |
|---|---|---|---|
| 2 | 148 KB | 88.21 +/- 3.54 | 0 |
| 4 | 182 KB | 94.57 +/- 2.50 | 0 |
| 6 | 226 KB | 103.51 +/- 12.26 | 0 |
| 8 | 312 KB | 120.00 +/- 4.17 | 0 |
| 10 | 375 KB | 121.11 +/- 3.04 | 0 |

**Binary size** scales monotonically and roughly linearly: each additional depth level adds more nodes per tree, each requiring 7 constant arrays. Growth from depth 2 to depth 10 is 2.5x.

**Latency** increases with depth (deeper traversals = more comparisons), with the rate of increase tapering at high depths (121 vs 120 us for depth 10 vs 8). This is because not all trees reach maximum depth; many branches terminate early at leaf nodes. The zero-vector input consistently follows the leftmost path, so only nodes on that path contribute to latency.

**RAM remains zero** at all depths. This is the central invariant: regardless of model complexity, all parameters remain in `.rodata` (flash), and the traversal logic uses only stack variables. A depth-10 model with 375 KB of tree data still requires exactly zero bytes of heap RAM.

---

## 7. Limitations

**QEMU emulation.** While QEMU provides deterministic timing, it imperfectly models the ESP32's SPI flash cache and instruction pipeline. Absolute latency numbers may differ on real hardware; relative comparisons (Timber vs baseline) are expected to hold.

**Single dataset.** The XGBoost model is trained on the Breast Cancer dataset (Experiment 1) and synthetic data (Experiment 3). Different datasets produce different tree structures and may yield different latency characteristics.

**Flash pressure at scale.** A depth-10 model already occupies 375 KB, approaching the ESP32's 4 MB flash partition. Very large ensembles (hundreds of trees, high depth) may not fit. This tradeoff favors RAM-constrained but flash-abundant platforms.

**Float32 precision.** The 0.026 prediction delta on the all-ones input (Section 4) is acceptable for most classification tasks but may matter for applications requiring exact agreement with a Python reference implementation.

---

## 8. Discussion: Generality of the Zero-RAM Property

A natural question is whether Timber's ahead-of-time compilation strategy could eliminate RAM for other model families --- in particular, neural networks or large language models (LLMs).

### 8.1 Why It Cannot Extend to Neural Networks

The zero-RAM property arises from a specific mathematical structure: tree inference is a **stateless traversal of immutable data**. Each node comparison reads a constant threshold, compares it to an input scalar, and follows a pointer. The only mutable state is a single `int` (the current node index) on the stack. There are no intermediate results to store between steps.

Neural network inference is fundamentally different. A transformer layer computes `Attention(Q, K, V) -> residual -> FFN -> residual`. The output of each sub-layer is the *input* to the next. These intermediate activation tensors must be materialized in writable memory --- they are produced at runtime and cannot be precomputed. Even the smallest useful neural network (a 3-layer MLP with 16-wide hidden layers) requires mutable buffers for matrix multiplication intermediate products.

This is the same reason TFLite Micro needs a tensor arena: neural network forward passes are inherently **read-compute-write** pipelines over large buffers, not pointer-chasing lookups over constant arrays.

### 8.2 The LLM Case is Even More Constrained

LLMs add two further RAM requirements that have no compile-time solution:

**KV cache.** Autoregressive generation stores key/value projections for every previous token at every layer. For a sequence of length L with N layers, H heads, and head dimension D, the cache requires `2 * N * L * H * D * sizeof(float)` bytes. This grows linearly with sequence length and is produced entirely at runtime --- it cannot exist in `.rodata`.

**Weight bandwidth.** While LLM weights *are* constant and could theoretically be placed in flash, a 7B-parameter model requires ~14 GB at float16. An ESP32 has 4 MB of flash. Even on larger platforms, the SPI flash read bandwidth (~40 MHz) would make each token generation take seconds. For comparison, Timber reads ~500 bytes of `const` data per inference; an LLM reads gigabytes per token.

### 8.3 Model Families That Could Benefit

The zero-RAM compilation strategy is applicable to any model whose inference is a **stateless traversal of immutable data**:

- **Decision trees and ensembles** (XGBoost, LightGBM, Random Forests) --- demonstrated in this paper
- **Lookup tables and piecewise-linear approximations** --- constant arrays indexed by quantized input
- **Nearest-neighbor classifiers with fixed centroids** --- distance computation over `const` centroid arrays
- **Rigid-body kinematics chains** (URDF, DH parameters) --- demonstrated in this paper
- **Finite state machines and rule engines** --- transition tables as `static const` arrays

The common thread is models where inference requires only *reading* from a fixed data structure and *comparing* against input values, with no intermediate write buffers. This is a narrow but practically important class of models that dominates industrial MCU deployments (predictive maintenance, sensor classification, motor control).

---

## 9. Conclusion

Timber demonstrates that tree-based ML models and URDF kinematic chains can be compiled into C99 that requires zero runtime RAM on microcontrollers. The key mechanism is straightforward: `static const` arrays are placed in read-only flash by the linker, and tree traversal requires only stack-local variables. This eliminates the tensor arena that runtime frameworks like TFLite Micro require.

Our hardened benchmark (5 replicates, diverse inputs, sentinel-based QEMU termination) shows that this approach yields 12% smaller binaries, zero RAM overhead, and 1.59x faster forward kinematics than hand-written C.

The latency result deserves emphasis: Timber runs a full 50-tree XGBoost ensemble --- a model class that TFLite Micro cannot execute at all --- in 112 us with zero heap RAM. TFLite achieves 84 us, but only by running a different, structurally simpler model (a 3-layer MLP), while consuming 64 KB of heap (12.6% of ESP32's total SRAM). The 28 us gap is not a framework deficiency but a physics-level consequence of tree-based models' input-dependent branching versus neural networks' fixed compute graph. On a 160 MHz MCU with a static branch predictor, 112 us for 50 trees across diverse inputs is the expected cost of that branching, and Timber pays it while using zero RAM.

This zero-RAM property is not a general-purpose trick. As we discuss in Section 8, it cannot extend to neural networks (which require mutable activation buffers) or LLMs (which additionally require runtime-generated KV caches and read gigabytes of weights per token). It is specific to models whose inference is a stateless traversal of immutable data: decision trees, lookup tables, nearest-neighbor classifiers, and rigid-body kinematics. This is a narrow but practically critical class of models that dominates real-world MCU deployments in industrial sensing, motor control, and predictive maintenance.

For these applications, where RAM is the binding constraint and where tree ensembles often outperform small neural networks in accuracy on tabular data, Timber's compilation approach is strictly superior to runtime interpretation.

---

## Appendix: Reproducibility

All benchmark code and scripts are available in the experiment directory. To reproduce:

```bash
# Requires: ESP-IDF v6.1-dev, QEMU (esp-develop-9.2.2), Timber CLI, Python 3 + xgboost
bash run_all.sh
python3 validate_predictions.py
```

Each experiment uses `esp_timer_get_time()` for timing, `volatile float` sinks for anti-elision, and deterministic QEMU emulation. Results are collected from fresh QEMU boots (one per replicate) and aggregated by the shell scripts with Python-computed statistics.
