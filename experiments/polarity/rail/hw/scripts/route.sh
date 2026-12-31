set -eu
for TOP in "$@"; do
 export TOP
 bash scripts/one.sh "$TOP"
 for CORNER in TT SS FF;do
  for PERIOD in 1000 1600; do export CORNER PERIOD
  "${OPENROAD:-openroad}" -no_init -threads 1 -exit scripts/sta.tcl >results/$TOP/${CORNER}_${PERIOD}.log 2>&1 || { tail -12 results/$TOP/${CORNER}_${PERIOD}.log;exit 1; }
  grep 'worst slack' results/$TOP/${CORNER}_${PERIOD}.log
  done
 done
done
