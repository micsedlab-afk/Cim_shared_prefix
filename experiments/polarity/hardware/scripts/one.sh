#!/bin/bash
set -euo pipefail
export TOP=$1
mkdir -p build/$TOP results/$TOP
"${OPENROAD:-openroad}" -no_init -exit -threads "${THREADS:-2}" -metrics build/$TOP/metrics.json scripts/flow.tcl >build/$TOP/log 2>&1 || { tail -18 build/$TOP/log;exit 1; }
tail -14 build/$TOP/log
