set -eu
mkdir -p build netlists results
libs="-liberty pdk/AO.lib -liberty pdk/OA.lib -liberty pdk/SIMPLE.lib -liberty pdk/INVBUF.lib"
cmd=""
for top in "$@"; do
 cmd+="design -reset; read_verilog -sv rtl/*.sv; synth -flatten -top $top -noabc; check -assert; dfflibmap -liberty pdk/SEQ.lib; abc $libs; clean; stat $libs -liberty pdk/SEQ.lib; write_json build/$top.json; "
done
"${YOSYS:-yowasp-yosys}" -Q -p "$cmd" >build/map.log 2>&1 || { tail -20 build/map.log;exit 1; }
python3 scripts/export.py build "$@"
grep 'Chip area' build/map.log
