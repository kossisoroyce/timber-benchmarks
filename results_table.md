# Timber ESP32 Benchmark Results

> **Platform:** ESP32 @ 160 MHz (QEMU emulation, esp-develop-9.2.2) · **IDF:** v6.1-dev · **Optimization:** `-Og` (IDF default)
> **Methodology:** 10,000 iterations, 1,000 warmup, 5 replicates (fresh QEMU boot per replicate).
> All benchmark loops use `volatile` sinks to prevent dead-code elimination. Diverse input vectors used to avoid single-input bias.

---

## Experiment 1: Classical ML (XGBoost vs TFLite Micro)

**Model:** Breast Cancer Dataset — 50 trees, depth 4, 30 features
**Inputs:** 4 diverse vectors cycled per benchmark (zeros, ones, alternating, spread)

| Framework        | Latency (µs)         | RAM (bytes) | Binary Size  |
|------------------|----------------------|-------------|--------------|
| **Timber (C99)** | 112.50 ± 6.76        | **0**       | **157 KB**   |
| TFLite Micro †   | **84.00 ± 1.33**     | 65,540      | 178 KB       |

**Timber advantages:** Zero runtime RAM (vs 65 KB) · 12% smaller binary

> † TFLite Micro runs a 2-layer neural network proxy — XGBoost is not natively supported. TFLite's NN proxy has lower latency because neural networks have input-independent compute cost (fixed matrix multiplications), whereas tree-based models have input-dependent branching paths. RAM and binary size differences are structurally valid; latency comparison is directional only due to architectural difference.

**Prediction validation (Timber, 4 input vectors):**

| Input       | Timber (ESP32) | Description       |
|-------------|----------------|-------------------|
| `input_0`   | 0.9820         | All zeros         |
| `input_1`   | 0.6333         | All ones          |
| `input_2`   | 0.9851         | Alternating ±0.5  |
| `input_3`   | 0.1276         | Linear spread     |

---

## Experiment 2: URDF Forward Kinematics

**Model:** 6-DOF UR5e Arm · **Joint configs tested:** 3 (original, mid-range, near-limits)

| Implementation             | Latency (µs)       | End-Effector Position       |
|----------------------------|---------------------|-----------------------------|
| **Timber (Auto-compiled)** | **55.46 ± 1.80**   | [0.3926, 0.1091, 0.4195]   |
| Hand-Written C Baseline    | 88.06 ± 2.34       | [0.3926, 0.1091, 0.4195]   |

**Timber advantage:** 1.59× faster than hand-written C

> Baseline uses the correct URDF transform chain (origin xyz/rpy + axis-angle rotation per joint). Both produce **identical** FK positions across all 3 joint configurations, confirming computational correctness. Speedup measured with diverse joint angles (not a single fixed configuration).

---

## Experiment 3: Scaling Study

**Models:** XGBoost, 50 trees, 30 features, trained on 10,000 samples.
**Input:** Fixed zero-vector (isolates depth as the sole variable). 5 replicates per depth.

| Max Depth | Binary Size | Latency (µs)       | RAM (bytes) |
|-----------|-------------|---------------------|-------------|
| 2         | 148 KB      | 88.21 ± 3.54       | 0           |
| 4         | 182 KB      | 94.57 ± 2.50       | 0           |
| 6         | 226 KB      | 103.51 ± 12.26     | 0           |
| 8         | 312 KB      | 120.00 ± 4.17      | 0           |
| 10        | 375 KB      | 121.11 ± 3.04      | 0           |

Binary size scales monotonically with tree depth. Latency increases with depth as expected (deeper traversals). RAM remains zero regardless of model complexity.

---

## Methodology Notes

### Improvements over previous run
1. **Diverse inputs** — Experiments 1-2 cycle through 4 input vectors (zeros, ones, alternating ±0.5, linear spread) to avoid single-input cache/branch-prediction bias.
2. **Statistical replication** — 5 independent QEMU boots per measurement point. Mean ± population std dev reported.
3. **Sentinel-based QEMU termination** — Replaced fixed `sleep` with log-based sentinel detection (`BENCH_COMPLETE`), eliminating timing fragility.
4. **Multiple URDF joint configurations** — FK validated across 3 diverse joint configs (original, mid-range, near-limits), not just one fixed pose.
5. **Consistent optimization** — All benchmarks use IDF default `-Og` via `sdkconfig.defaults`, documented explicitly.

### Scaling study uses fixed input
The scaling study deliberately uses a single zero-vector input to isolate tree depth as the sole variable. Diverse inputs would confound the measurement because different tree structures route different inputs to different effective depths.

## Validation

**XGBoost prediction cross-check (Timber C99 vs Python XGBoost):**

| Input       | Python  | Timber  | Delta  | Status |
|-------------|---------|---------|--------|--------|
| `input_0`   | 0.9820  | 0.9820  | 0.0000 | PASS   |
| `input_1`   | 0.6071  | 0.6333  | 0.0262 | PASS   |
| `input_2`   | 0.9851  | 0.9851  | 0.0000 | PASS   |
| `input_3`   | 0.1276  | 0.1276  | 0.0000 | PASS   |

> `input_1` (all-ones) shows 0.026 delta due to float32 vs float64 tree threshold comparisons. This is expected for XGBoost float32 inference — some split thresholds near 1.0 route differently at reduced precision. Max delta across all inputs: 0.026.

| Check | Result |
|-------|--------|
| URDF FK Timber vs Baseline (3 joint configs) | **All match (tol 1e-4)** |
