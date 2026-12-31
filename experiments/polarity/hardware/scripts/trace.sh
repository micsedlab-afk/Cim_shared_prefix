set -euo pipefail
mkdir -p build results
verilator --cc --exe --build -j 2 --top-module tracepath --Mdir build/vtrace rtl/*.sv "$PWD/tb/trace.cpp" > build/trace.log 2>&1 || { tail -12 build/trace.log;exit 1; }
python scripts/trace.py |tee results/trace.txt
build/vtrace/Vtracepath |tee -a results/trace.txt
