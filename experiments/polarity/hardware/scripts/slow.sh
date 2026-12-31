set -eu
mkdir -p slow
cp -r netlists scripts slow/
ln -sfn ../pdk slow/pdk
cd slow
sed -i 's|read_liberty pdk/\$n.lib|read_liberty pdk/SS_${n}.lib|;s/-period 1000/-period 1350/;s/-hold_margin 15/-hold_margin 35/' scripts/flow.tcl
sed -i 's/export CORNER PERIOD=1000/for PERIOD in 1000 1600; do export CORNER PERIOD/;s/_1000/_${PERIOD}/g;/grep .worst slack./a\  done' scripts/route.sh
THREADS=1 bash scripts/route.sh "$@"
