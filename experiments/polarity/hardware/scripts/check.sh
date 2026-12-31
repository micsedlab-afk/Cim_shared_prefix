set -euo pipefail
mkdir -p build results
verilator --cc --exe --build -j 2 --top-module check --Mdir build/vcheck rtl/*.sv "$PWD/tb/check.cpp" > build/cc.log 2>&1 || { tail -12 build/cc.log;exit 1; }
build/vcheck/Vcheck |tee results/check.txt
