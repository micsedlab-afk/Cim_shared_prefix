set -eu
for TOP in "$@"; do
 export TOP
 bash scripts/one.sh "$TOP"
 for CORNER in TT SS FF;do
  export CORNER PERIOD=1000
  "${OPENROAD:-openroad}" -no_init -threads 1 -exit scripts/sta.tcl >results/$TOP/${CORNER}_1000.log 2>&1 || { tail -12 results/$TOP/${CORNER}_1000.log;exit 1; }
  grep 'worst slack' results/$TOP/${CORNER}_1000.log
 done
done
