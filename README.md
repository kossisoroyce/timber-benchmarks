# Timber Microcontroller Benchmarks

Rigorous benchmarks for [Timber](https://github.com/kossisoroyce/timber), an ahead-of-time compiler that converts trained ML models (XGBoost, LightGBM, scikit-learn) and URDF robot descriptions into self-contained C99 with **zero runtime RAM**.

Evaluated against TensorFlow Lite for Microcontrollers on ESP32 @ 160 MHz (QEMU deterministic emulation).

## Key Results

| Metric | Timber (C99) | TFLite Micro |
|---|---|---|
| **Latency** | 112.50 ± 6.76 µs | 84.00 ± 1.33 µs |
| **Runtime RAM** | **0 bytes** | 65,540 bytes |
| **Binary size** | **157 KB** | 178 KB |

- **Zero runtime RAM** for all tree ensembles (vs 65.5 KB for TFLite)
- Runs a full 50-tree XGBoost ensemble in 112 µs — a model class TFLite cannot execute
- Forward kinematics **1.59× faster** than hand-written C baseline
- **12% smaller binaries** than TFLite Micro

## Experiments

### Experiment 1: XGBoost vs TFLite Micro
50-tree XGBoost classifier (depth 4, 30 features, Breast Cancer dataset) compiled to C99 via Timber, compared against a TFLite Micro neural network proxy (30→16→8→1 MLP). TFLite Micro has no tree traversal operator and cannot run XGBoost natively.

### Experiment 2: URDF Forward Kinematics
6-DOF UR5e robotic arm URDF compiled into unrolled C99 matrix operations. Benchmarked against a hand-written C baseline implementing the same transform chain. Timber achieves 55.46 µs vs 88.06 µs (1.59× speedup) through compile-time constant folding and loop unrolling.

### Experiment 3: Scaling Study
XGBoost models at tree depths 2, 4, 6, 8, and 10 (50 trees, 30 features each). Binary size grows 2.5× from depth 2 to 10 (148 KB → 375 KB). Runtime RAM remains **exactly zero** at all depths.

## Methodology

- **5 independent QEMU replicates** per measurement (fresh boot each)
- **10,000 timed iterations** with 1,000 warmup
- **4 diverse input vectors** per iteration (zeros, ones, alternating ±0.5, linear spread)
- **`volatile float` sink** to prevent dead-code elimination
- **ESP-IDF v6.1-dev**, GCC (xtensa-esp-elf), default `-Og` optimization

## Repository Structure

```
├── timber_bench/        # Experiment 1a: Timber XGBoost benchmark (ESP-IDF project)
├── tflite_bench/        # Experiment 1b: TFLite Micro baseline (ESP-IDF project)
├── urdf_bench/          # Experiment 2: URDF forward kinematics (ESP-IDF project)
├── scaling_bench/       # Experiment 3: Tree depth scaling study
├── run_all.sh           # Master benchmark orchestrator
├── train_tf_model.py    # TFLite NN proxy model trainer
├── validate_predictions.py  # Cross-validation: Timber ESP32 vs Python XGBoost
├── results.json         # Structured benchmark results
├── results_table.md     # Results summary tables
└── paper.md             # Technical paper
```

## Prerequisites

- [ESP-IDF v6.1-dev](https://github.com/espressif/esp-idf) with QEMU support (esp-develop-9.2.2)
- [TensorFlow Lite Micro for ESP](https://github.com/espressif/esp-tflite-micro)
- [Timber](https://github.com/kossisoroyce/timber) compiler
- Python 3 with `xgboost` and `scikit-learn`

## Reproducing

```bash
# Ensure ESP-IDF, QEMU, and Timber are on PATH
bash run_all.sh
python3 validate_predictions.py
```

## Paper

The full technical paper is available in [`paper.md`](paper.md).

## Author

**Kossiso Royce** — [Electric Sheep Africa](https://electricsheep.africa)

## License

MIT
