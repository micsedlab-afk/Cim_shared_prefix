#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p {balance,transfer,rail,joint}/{build,results} build
export PYTHONPATH="$PWD/joint/scripts:$PWD/balance/scripts:$PWD/scripts:$PWD/rail/scripts:$PWD/transfer/scripts${PYTHONPATH:+:$PYTHONPATH}"
export CPUS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export SMALL="${SMALL:-$PWD/balance/build/smodel}" DATA="${DATA:-$PWD/data}"
case "${1:-audit}" in
 audit) python joint/scripts/analyze.py;python joint/scripts/attribute.py;python joint/scripts/paired.py;python joint/scripts/three_panels.py;python joint/scripts/exposure.py;python joint/scripts/check_exposure.py;;
 verify) python joint/scripts/analyze.py;python joint/scripts/attribute.py;python joint/scripts/paired.py;python joint/scripts/three_panels.py;python joint/scripts/exposure.py;python joint/scripts/check_exposure.py;python joint/scripts/double_check.py;;
 fetch)
  bash run.sh fetch
  mkdir -p "$SMALL"
  for f in config.json tokenizer.json model.safetensors;do
   if ! test -s "$SMALL/$f";then
    curl -fsSL --retry 3 "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/$f" -o "$SMALL/$f.tmp"
    mv "$SMALL/$f.tmp" "$SMALL/$f"
   fi
  done
  (cd "$SMALL" && sha256sum --quiet -c "$OLDPWD/balance/small.sha256")
  for b in 161 766 1727 1268 829 730 2852 135;do
   curl -fsSL --retry 3 "https://www.gutenberg.org/cache/epub/$b/pg$b.txt" -o joint/build/$b.txt
  done
  sha256sum --quiet -c joint/observed.sha256;;
 model)
  (cd "$DATA" && sha256sum --quiet -c "$OLDPWD/inputs.sha256")
  (cd "$SMALL" && sha256sum --quiet -c "$OLDPWD/balance/small.sha256")
  sha256sum --quiet -c books.sha256 joint/observed.sha256
  for f in path wide;do g++ -O3 -march=native -std=c++17 -fopenmp -fPIC -shared scripts/$f.cc -o build/$f.so;done
  g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared balance/scripts/envelope.cc -o balance/build/cert.so
  python joint/scripts/build_bounds.py
  CPUS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python rail/scripts/prepare.py
  python - <<'PY'
from data_joint import *
sm.load()
for n,s in sm.items(True):
 x,k,v=sm.forward(s[:P])
 t.save((s,k,v),sm.B/(n+'.pt'))
PY
  CPUS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 python joint/scripts/data_joint.py q
  python joint/scripts/data_joint.py s
  python joint/scripts/validate_signals.py sparse
  for t in s q;do
   python joint/scripts/fit_joint.py "$t"
   python joint/scripts/test_all.py "$t"
   python joint/scripts/factorial.py "$t"
   python joint/scripts/transitions.py "$t"
   python joint/scripts/validate_signals.py "$t"
  done
  bash joint/run.sh verify;;
 *) echo "choose audit, verify, fetch or model";exit 2;;
esac
