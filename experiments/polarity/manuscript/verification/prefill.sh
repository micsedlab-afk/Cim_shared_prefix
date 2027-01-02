#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/joint/scripts:$PWD/balance/scripts:$PWD/scripts:$PWD/rail/scripts:$PWD/transfer/scripts${PYTHONPATH:+:$PYTHONPATH}"
export DATA="${DATA:-$PWD/data}" SMALL="${SMALL:-$PWD/balance/build/smodel}"
export CPUS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
mkdir -p {balance,transfer,rail,joint}/{build,results} build
(cd "$DATA";sha256sum --quiet -c "$OLDPWD/inputs.sha256")
(cd "$SMALL";sha256sum --quiet -c "$OLDPWD/balance/small.sha256")
sha256sum --quiet -c books.sha256 joint/observed.sha256
for f in path wide;do g++ -O3 -march=native -std=c++17 -fopenmp -fPIC -shared scripts/$f.cc -o build/$f.so;done
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared balance/scripts/envelope.cc -o balance/build/cert.so
CPUS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 python joint/scripts/data_joint.py q
python joint/scripts/data_joint.py s
for m in s q; do cmp joint/results/${m}_inputs.csv manuscript/verification/${m}_inputs.csv;done
