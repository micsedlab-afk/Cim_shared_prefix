#!/bin/bash
set -euo pipefail
export CPUS=${CPUS:-4} OMP_NUM_THREADS=${CPUS:-4} OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
mkdir -p build results
case "${1:-audit}" in
 fetch)
 bash scripts/fetch.sh
 for b in 1228 1661;do curl -fsSL --retry 3 "https://www.gutenberg.org/cache/epub/$b/pg$b.txt" -o build/$b.txt;done
 sha256sum -c books.sha256;;
 model)
 sha256sum -c books.sha256
 for f in path wide;do g++ -O3 -march=native -std=c++17 -fopenmp -fPIC -shared scripts/$f.cc -o build/$f.so;done
 python scripts/fit.py
 python scripts/score.py
 CPUS=1 OMP_NUM_THREADS=1 python scripts/extra.py
 CPUS=1 OMP_NUM_THREADS=1 python scripts/stress.py
 REFIT_ROTATION=1 CPUS=1 OMP_NUM_THREADS=1 python scripts/rotation.py
 CPUS=1 OMP_NUM_THREADS=1 python scripts/ablation.py
 CPUS=1 OMP_NUM_THREADS=1 python scripts/extended.py
 CPUS=1 OMP_NUM_THREADS=1 python scripts/extended.py --factorial
 bash run.sh audit;;
 hardware)
 cd hardware
 bash scripts/check.sh
 python scripts/pdk.py
 bash scripts/map.sh direct signeddot offsetdot polarity
 cp build/map.log build/base.log
 bash scripts/map.sh corrected
 bash scripts/map.sh paired
 THREADS=1 bash scripts/route.sh direct signeddot offsetdot polarity corrected paired
 bash scripts/slow.sh signeddot direct
 python scripts/logic.py direct signeddot offsetdot polarity corrected paired
 (cd slow && python ../scripts/logic.py signeddot direct)
 python scripts/collect.py;;
 replay)
 cd hardware
 bash scripts/replay.sh;;
 trace)
 cd hardware
 bash scripts/trace.sh;;
 audit)
 python scripts/proof.py
 python scripts/analyze.py
 python scripts/controls.py
 python scripts/compare.py
 python scripts/verify.py;;
 *) echo 'choose fetch, model, hardware, trace, replay or audit';exit 2;;
esac
