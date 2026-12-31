set -eu
bash scripts/map.sh linearcode railcode
THREADS=1 bash scripts/route.sh linearcode railcode
python scripts/logic.py linearcode railcode
python scripts/collect.py
