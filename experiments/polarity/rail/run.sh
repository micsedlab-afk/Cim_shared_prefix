#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}" CPUS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
mkdir -p build rail/{build,results}
case "${1:-audit}" in
 audit)
  python rail/scripts/screen.py
  python rail/scripts/report.py
  python rail/scripts/checks.py
  python rail/scripts/confirm.py;;
 model)
  sha256sum --quiet -c books.sha256
  export DATA="${DATA:-$PWD/data}"
  (cd "$DATA" && sha256sum --quiet -c "$OLDPWD/inputs.sha256")
  for f in path wide;do g++ -O3 -march=native -std=c++17 -fopenmp -fPIC -shared scripts/$f.cc -o build/$f.so;done
  CPUS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python rail/scripts/prepare.py
  CPUS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 python rail/scripts/holdout.py
  CPUS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python rail/scripts/fit_endpoint.py
  python rail/scripts/decode.py
  python rail/scripts/decode.py --even
  python rail/scripts/local.py
  python rail/scripts/project.py
  python rail/scripts/screen.py
  python rail/scripts/validate_screen.py
  python rail/scripts/repeat.py
  python rail/scripts/timing.py
  python rail/scripts/timing.py --uniform
  python rail/scripts/screen_decode.py
  bash rail/run.sh audit;;
 hardware)
  (cd hardware && python scripts/pdk.py)
  mkdir -p rail/hw/pdk
  cp -r hardware/pdk/. rail/hw/pdk/
  (cd rail/hw && bash run_hw.sh);;
 rtl)
  (cd rail/hw && bash replay.sh ../build/1661_01.bin ../build/1228_01.bin);;
 *) echo 'choose audit, model, hardware or rtl';exit 2;;
esac
