#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p transfer/{build,results} build
export PYTHONPATH="$PWD/scripts:$PWD/rail/scripts:$PWD/transfer/scripts${PYTHONPATH:+:$PYTHONPATH}"
export CPUS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
case "${1:-audit}" in
 audit)
  python transfer/scripts/certificate.py
  python transfer/scripts/statistics_report.py
  python transfer/scripts/interaction.py;;
 raw)
  python transfer/scripts/certificate.py --raw
  python transfer/scripts/order_checks.py
  python transfer/scripts/statistics_report.py
  python transfer/scripts/interaction.py;;
 fetch)
  bash run.sh fetch
  for b in 84 98 1260 345 76 205 1232 3207;do
   curl -fsSL --retry 3 "https://www.gutenberg.org/cache/epub/$b/pg$b.txt" -o transfer/build/$b.txt
  done
  sha256sum --quiet -c transfer/books.sha256;;
 model)
  export DATA="${DATA:-$PWD/data}"
  (cd "$DATA" && sha256sum --quiet -c "$OLDPWD/inputs.sha256")
  sha256sum --quiet -c books.sha256
  sha256sum --quiet -c transfer/books.sha256
  for f in path wide;do g++ -O3 -march=native -std=c++17 -fopenmp -fPIC -shared scripts/$f.cc -o build/$f.so;done
  CPUS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python rail/scripts/prepare.py
  CPUS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 python transfer/scripts/rebuild.py
  CPUS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 python transfer/scripts/corpus.py
  for p in dev test;do
   python transfer/scripts/intervene.py "$p" 0 1
   python transfer/scripts/intervene.py "$p" join
  done
  python transfer/scripts/attention.py
  python transfer/scripts/prune.py
  python transfer/scripts/legacy.py
  bash transfer/run.sh raw;;
 *) echo 'choose audit, raw, fetch or model';exit 2;;
esac
