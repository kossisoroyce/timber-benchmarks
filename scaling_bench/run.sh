#!/usr/bin/env bash
set -euo pipefail

cd project
source ../../esp/esp-idf/export.sh > /dev/null 2>&1

QEMU_BIN="/Users/kossiso/.espressif/tools/qemu-xtensa/esp_develop_9.2.2_20250817/qemu/bin/qemu-system-xtensa"
SENTINEL="BENCH_COMPLETE"
QEMU_TIMEOUT=60
N_REPS=5

echo "=================================================="
echo "          TIMBER SCALING BENCHMARK                "
echo "  ${N_REPS} replicates per depth (fresh QEMU)    "
echo "=================================================="

for depth in 2 4 6 8 10; do
    echo "Evaluating Model Depth $depth..."

    # 1. Compile model
    timber compile --model ../models/xgb_depth_${depth}.json --out main/ > /dev/null 2>&1

    # 2. Fix CMakeLists.txt explicitly for ESP-IDF
    cat << 'EOF' > main/CMakeLists.txt
idf_component_register(SRCS "main.c" "model.c" "model_data.c"
                       INCLUDE_DIRS ".")
target_compile_options(${COMPONENT_LIB} PRIVATE "-Wno-unused-const-variable")
EOF

    # 3. Build project
    rm -rf build
    idf.py build > build_out.log 2>&1

    if [ ! -f "build/timber_bench.bin" ]; then
        echo "Build failed for depth $depth!"
        continue
    fi

    BIN_SIZE=$(stat -f%z build/timber_bench.bin)

    # 4. Generate QEMU flash
    esptool.py --chip=esp32 merge_bin --output=build/qemu_flash.bin --pad-to-size=2MB --flash_mode dio --flash_freq 40m --flash_size 2MB 0x1000 build/bootloader/bootloader.bin 0x8000 build/partition_table/partition-table.bin 0x10000 build/timber_bench.bin > /dev/null 2>&1
    dd if=/dev/zero of=build/qemu_efuse.bin bs=1 count=124 > /dev/null 2>&1

    # 5. Run N_REPS replicates, each a fresh QEMU boot
    LATS=""
    for rep in $(seq 1 $N_REPS); do
        "$QEMU_BIN" -M esp32 -m 4M -drive file=build/qemu_flash.bin,if=mtd,format=raw -drive file=build/qemu_efuse.bin,if=none,format=raw,id=efuse -global driver=nvram.esp32.efuse,property=drive,value=efuse -global driver=timer.esp32.timg,property=wdt_disable,value=true -nic user,model=open_eth -nographic > qemu_out_depth_${depth}_rep${rep}.log 2>&1 &
        QEMU_PID=$!
        elapsed=0
        while [ $elapsed -lt $QEMU_TIMEOUT ]; do
            sleep 1
            elapsed=$((elapsed + 1))
            if grep -q "$SENTINEL" qemu_out_depth_${depth}_rep${rep}.log 2>/dev/null; then
                break
            fi
        done
        kill $QEMU_PID 2>/dev/null || true
        wait $QEMU_PID 2>/dev/null || true

        LAT=$(grep "Avg latency" qemu_out_depth_${depth}_rep${rep}.log | sed -n 's/.*Avg latency: \([0-9.]*\) us.*/\1/p')
        LATS="${LATS}${LAT},"
    done

    # 6. Compute mean/std
    RAM=$(grep "RAM usage" qemu_out_depth_${depth}_rep1.log | sed -n 's/.*RAM usage: \([0-9]*\) bytes.*/\1/p')

    python3 -c "
import math
lats = [float(x) for x in '${LATS}'.strip(',').split(',') if x]
mean = sum(lats) / len(lats)
std = math.sqrt(sum((x - mean)**2 for x in lats) / len(lats))
print(f'Depth $depth -> RAM: ${RAM:-0} bytes | Latency: {mean:.2f} us (std: {std:.2f}) | BinSize: $BIN_SIZE bytes')
"
    echo "--------------------------------------------------"

done
echo "Benchmarking complete."
