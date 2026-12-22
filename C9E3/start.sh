#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export C9E3_OUT="${C9E3_OUT:-$PWD/output}"
[[ "$C9E3_OUT" == /* ]] || { echo 'C9E3_OUT must be absolute'; exit 2; }
sha256sum --quiet -c SHA256SUMS
case "${1:-}" in
 test) python3 audit.py | cmp audit.json -; python3 check_grid.py; python3 test.py; python3 test_launch.py; python3 test_budget.py; python3 guard_test.py; python3 simulate_final.py; python3 verify_delivery.py ;;
 local) python3 check_grid.py --cuda; python3 local_gpu.py ;;
 run|probe) exec python3 -u launch.py "$1" ;;
 status) exec python3 status.py ;;
 report) exec python3 report.py "$C9E3_OUT/train" ;;
 pack) python3 report.py "$C9E3_OUT/train"; python3 handoff.py ;;
 *) echo 'bash start.sh test|local|probe|run|status|report|pack'; exit 2 ;;
esac
