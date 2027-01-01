#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p {balance,transfer,rail}/{build,results} build
export PYTHONPATH="$PWD/balance/scripts:$PWD/scripts:$PWD/rail/scripts:$PWD/transfer/scripts${PYTHONPATH:+:$PYTHONPATH}"
export CPUS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export SMALL="${SMALL:-$PWD/balance/build/smodel}" DATA="${DATA:-$PWD/data}"
case "${1:-audit}" in
 audit) python balance/scripts/audit.py;;
 raw) python balance/scripts/audit.py --raw;;
 fetch)
  bash transfer/run.sh fetch
  mkdir -p "$SMALL"
  for f in config.json tokenizer.json model.safetensors;do
   if ! test -s "$SMALL/$f";then
    curl -fsSL --retry 3 "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/$f" -o "$SMALL/$f.tmp"
    mv "$SMALL/$f.tmp" "$SMALL/$f"
   fi
  done
  (cd "$SMALL" && sha256sum --quiet -c "$OLDPWD/balance/small.sha256")
  for b in 74 514 36 1399 11 120 4300 2600 1400 174 158 768 219 28054 2707 25344;do
   curl -fsSL --retry 3 "https://www.gutenberg.org/cache/epub/$b/pg$b.txt" -o transfer/build/$b.txt
  done
  sha256sum --quiet -c balance/books.sha256 balance/probe.sha256;;
 model)
  (cd "$DATA" && sha256sum --quiet -c "$OLDPWD/inputs.sha256")
  (cd "$SMALL" && sha256sum --quiet -c "$OLDPWD/balance/small.sha256")
  sha256sum --quiet -c books.sha256 transfer/books.sha256 balance/books.sha256 balance/probe.sha256
  for f in path wide;do g++ -O3 -march=native -std=c++17 -fopenmp -fPIC -shared scripts/$f.cc -o build/$f.so;done
  g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared balance/scripts/envelope.cc -o balance/build/cert.so
  CPUS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python rail/scripts/prepare.py
  CPUS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 python transfer/scripts/corpus.py
  python balance/scripts/small.py
  python balance/scripts/check_small.py
  for t in q s;do python balance/scripts/design_mask.py "$t";done
  python balance/scripts/ranges.py
  python balance/scripts/check_envelope.py
  CPUS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 python balance/scripts/probe_inputs.py q
  python balance/scripts/probe_inputs.py s
  for t in q s;do
   for f in local_test decoder envelope mass sensitivity;do python balance/scripts/$f.py "$t";done
   python balance/scripts/probe.py "$t" fit
   python balance/scripts/probe.py "$t" test
  done
  bash balance/run.sh raw;;
 *) echo "choose audit, raw, fetch or model";exit 2;;
esac
