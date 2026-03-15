#!/usr/bin/env bash
set -euo pipefail

BASEDIR="$(cd "$(dirname "$0")" && pwd)"
QEMU_BIN="/Users/kossiso/.espressif/tools/qemu-xtensa/esp_develop_9.2.2_20250817/qemu/bin/qemu-system-xtensa"
SENTINEL="BENCH_COMPLETE"
QEMU_TIMEOUT=60
N_REPLICATES=5

export IDF_PATH="$BASEDIR/esp/esp-idf"
cd "$IDF_PATH" && source export.sh > /dev/null 2>&1
cd "$BASEDIR"

if ! command -v idf.py &>/dev/null; then
    echo "ERROR: idf.py not found after sourcing export.sh"
    exit 1
fi

build_project() {
    local proj_dir="$1"
    local bin_name="$2"
    cd "$proj_dir"
    rm -rf build
    idf.py build > build_out.log 2>&1
    if [ ! -f "build/${bin_name}.bin" ]; then
        echo "ERROR: Build failed in $proj_dir"
        tail -20 build_out.log
        cd "$BASEDIR"
        return 1
    fi
    esptool.py --chip=esp32 merge_bin \
        --output=build/qemu_flash.bin --pad-to-size=2MB \
        --flash_mode dio --flash_freq 40m --flash_size 2MB \
        0x1000 build/bootloader/bootloader.bin \
        0x8000 build/partition_table/partition-table.bin \
        0x10000 "build/${bin_name}.bin" > /dev/null 2>&1
    dd if=/dev/zero of=build/qemu_efuse.bin bs=1 count=124 > /dev/null 2>&1
    cd "$BASEDIR"
}

# Run QEMU once, wait for sentinel, return log file path
run_qemu_once() {
    local proj_dir="$1"
    local log_file="$2"

    "$QEMU_BIN" -M esp32 -m 4M \
        -drive file="${proj_dir}/build/qemu_flash.bin",if=mtd,format=raw \
        -drive file="${proj_dir}/build/qemu_efuse.bin",if=none,format=raw,id=efuse \
        -global driver=nvram.esp32.efuse,property=drive,value=efuse \
        -global driver=timer.esp32.timg,property=wdt_disable,value=true \
        -nic user,model=open_eth -nographic > "$log_file" 2>&1 &
    local QEMU_PID=$!

    local elapsed=0
    while [ $elapsed -lt $QEMU_TIMEOUT ]; do
        sleep 1
        elapsed=$((elapsed + 1))
        if grep -q "$SENTINEL" "$log_file" 2>/dev/null; then
            break
        fi
    done
    kill $QEMU_PID 2>/dev/null || true
    wait $QEMU_PID 2>/dev/null || true

    if ! grep -q "$SENTINEL" "$log_file" 2>/dev/null; then
        echo "ERROR: QEMU did not complete in ${QEMU_TIMEOUT}s"
        return 1
    fi
}

# Collect N_REPLICATES runs, each a fresh QEMU boot
collect_replicates() {
    local proj_dir="$1"
    local label="$2"

    for rep in $(seq 1 $N_REPLICATES); do
        local logfile="${proj_dir}/qemu_out_rep${rep}.log"
        run_qemu_once "$proj_dir" "$logfile"
        local lat=$(grep "Avg latency" "$logfile" | sed -n 's/.*Avg latency: \([0-9.]*\) us.*/\1/p')
        echo "  Replicate ${rep}: ${lat} us"
    done

    # Compute mean/std from replicates
    python3 -c "
import sys, re, math
lats = []
for r in range(1, ${N_REPLICATES}+1):
    with open('${proj_dir}/qemu_out_rep' + str(r) + '.log') as f:
        for line in f:
            m = re.search(r'Avg latency: ([0-9.]+) us', line)
            if m:
                lats.append(float(m.group(1)))
                break
mean = sum(lats) / len(lats)
std = math.sqrt(sum((x - mean)**2 for x in lats) / len(lats))
label = '${label}'
print(f'  {label} => mean: {mean:.2f} us, std: {std:.2f} us (n={len(lats)})')
"
}

echo "=============================================="
echo "  TIMBER BENCHMARK SUITE — Publication Run    "
echo "  ${N_REPLICATES} replicates per experiment   "
echo "  (fresh QEMU boot per replicate)             "
echo "=============================================="
echo ""

# ---- Experiment 1a: Timber XGBoost ----
echo ">>> Building Experiment 1a: Timber XGBoost"
build_project "$BASEDIR/timber_bench" "timber_bench"
TIMBER_BIN=$(stat -f%z "$BASEDIR/timber_bench/build/timber_bench.bin")
echo "  Binary size: $TIMBER_BIN bytes"
echo "  Running $N_REPLICATES replicates..."
collect_replicates "$BASEDIR/timber_bench" "Timber XGB"
echo "  Predictions (from last replicate):"
grep "Prediction" "$BASEDIR/timber_bench/qemu_out_rep${N_REPLICATES}.log"
echo ""

# ---- Experiment 1b: TFLite Micro ----
echo ">>> Building Experiment 1b: TFLite Micro"
build_project "$BASEDIR/tflite_bench" "tflite_bench"
TFLITE_BIN=$(stat -f%z "$BASEDIR/tflite_bench/build/tflite_bench.bin")
echo "  Binary size: $TFLITE_BIN bytes"
echo "  Running $N_REPLICATES replicates..."
collect_replicates "$BASEDIR/tflite_bench" "TFLite Micro"
echo "  Predictions (from last replicate):"
grep "Prediction" "$BASEDIR/tflite_bench/qemu_out_rep${N_REPLICATES}.log"
RAM_TFLITE=$(grep "RAM usage" "$BASEDIR/tflite_bench/qemu_out_rep1.log" | sed -n 's/.*RAM usage: \([0-9]*\) bytes.*/\1/p')
echo "  RAM usage: ${RAM_TFLITE} bytes"
echo ""

# ---- Experiment 2: URDF FK ----
echo ">>> Building Experiment 2: URDF Forward Kinematics"
build_project "$BASEDIR/urdf_bench" "urdf_bench"
echo "  Running $N_REPLICATES replicates..."
for rep in $(seq 1 $N_REPLICATES); do
    logfile="$BASEDIR/urdf_bench/qemu_out_rep${rep}.log"
    run_qemu_once "$BASEDIR/urdf_bench" "$logfile"
    t_lat=$(grep "Timber Avg" "$logfile" | sed -n 's/.*Timber Avg latency: \([0-9.]*\) us.*/\1/p')
    b_lat=$(grep "Baseline Avg" "$logfile" | sed -n 's/.*Baseline Avg latency: \([0-9.]*\) us.*/\1/p')
    echo "  Replicate ${rep}: Timber=${t_lat} us, Baseline=${b_lat} us"
done
python3 -c "
import re, math
t_lats, b_lats = [], []
for r in range(1, ${N_REPLICATES}+1):
    with open('${BASEDIR}/urdf_bench/qemu_out_rep' + str(r) + '.log') as f:
        for line in f:
            m = re.search(r'Timber Avg latency: ([0-9.]+) us', line)
            if m: t_lats.append(float(m.group(1)))
            m = re.search(r'Baseline Avg latency: ([0-9.]+) us', line)
            if m: b_lats.append(float(m.group(1)))
t_mean = sum(t_lats)/len(t_lats)
t_std = math.sqrt(sum((x-t_mean)**2 for x in t_lats)/len(t_lats))
b_mean = sum(b_lats)/len(b_lats)
b_std = math.sqrt(sum((x-b_mean)**2 for x in b_lats)/len(b_lats))
print(f'  Timber   => mean: {t_mean:.2f} us, std: {t_std:.2f} us')
print(f'  Baseline => mean: {b_mean:.2f} us, std: {b_std:.2f} us')
print(f'  Speedup  => {b_mean/t_mean:.2f}x')
"
echo "  FK validation (from last replicate):"
grep -E "(pos:|configs match)" "$BASEDIR/urdf_bench/qemu_out_rep${N_REPLICATES}.log"
echo ""

# ---- Experiment 3: Scaling Study ----
echo ">>> Experiment 3: Scaling Study"
cd "$BASEDIR/scaling_bench"
bash run.sh
cd "$BASEDIR"

echo ""
echo "=============================================="
echo "  ALL BENCHMARKS COMPLETE                     "
echo "=============================================="
