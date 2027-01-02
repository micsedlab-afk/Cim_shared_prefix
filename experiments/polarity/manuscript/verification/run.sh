#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=manuscript/verification
export PYTHONPATH="$PWD/joint/scripts:$PWD/balance/scripts:$PWD/scripts:$PWD/rail/scripts:$PWD/transfer/scripts${PYTHONPATH:+:$PYTHONPATH}"
export DATA="${DATA:-$PWD/data}" SMALL="${SMALL:-$PWD/balance/build/smodel}"
export CPUS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
mkdir -p build
verilator --cc --exe --build -j 2 --top-module boundary --Mdir build/vboundary \
  "$d/boundary.sv" hardware/rtl/new.sv rail/hw/rtl/score.sv "$PWD/$d/boundary.cpp" > build/vboundary.log 2>&1 || { tail -20 build/vboundary.log;exit 1; }
if (( $# == 0 ));then set -- q s;fi
for m in "$@"; do
  [[ $m == q || $m == s ]]
  python "$d/capture.py" "$m" >build/"$m"_capture.log
  build/vboundary/Vboundary build/"$m"_boundary.bin "$m" | tee build/"$m"_boundary.csv
  if test -f "$d/replay.csv";then grep "^$m," "$d/replay.csv" | cmp - build/"$m"_boundary.csv;fi
done
