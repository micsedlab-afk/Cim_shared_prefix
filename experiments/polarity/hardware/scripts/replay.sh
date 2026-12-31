#!/bin/bash
set -euo pipefail
mkdir -p build
test -s build/trace.bin || { echo "Use the supplement including hardware/build/trace.bin or run bash run.sh trace after model evaluation.";exit 1; }
sha256sum --check <(awk 'NR==1 {print $4 "  build/trace.bin"}' results/trace.txt)
verilator --cc --exe --build -j 2 --top-module tracepath --Mdir build/vtrace rtl/*.sv "$PWD/tb/trace.cpp" > build/trace.log 2>&1 || { tail -12 build/trace.log; exit 1; }
build/vtrace/Vtracepath |tee build/replay.txt
diff -u <(tail -n +2 results/trace.txt) build/replay.txt
