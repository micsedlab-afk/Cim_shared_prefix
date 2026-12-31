#!/bin/bash
set -euo pipefail
mkdir -p build results
verilator --cc --exe --build -j 2 --top-module both --Mdir build/vscore rtl/score.sv "$PWD/tb/score.cpp" >build/verilator.log 2>&1 || { tail -18 build/verilator.log;exit 1; }
build/vscore/Vboth "$@" | tee results/replay.txt
