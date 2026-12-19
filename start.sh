#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
P="${PYTHON:-python3}"
BASE="${C2_OUT:-$PWD/results}"
case "${1:-}" in
  check) "$P" run.py verify; "$P" prepare.py; exec "$P" check.py ;;
  smoke) exec "$P" run.py smoke --out "$BASE/T101" ;;
  local) exec "$P" run.py local --out "$BASE/local_cpu" ;;
  launch)
    "$P" run.py verify
    "$P" - "$BASE/T101" <<'PY'
from pathlib import Path
from run import verify
import json,sys
p=Path(sys.argv[1])
if not (p/'COMPLETE').exists():raise SystemExit('Run bash start.sh smoke on the 8 GPUs first')
s=json.loads((p/'run.json').read_text())
if not (s['smoke'] and s['lanes']==8 and s['device']=='cuda' and s['signature']==verify()):
    raise SystemExit('This smoke record does not match the eight-GPU package')
PY
    exec "$P" run.py launch --out "$BASE/T102" ;;
  finish|status|report) exec "$P" run.py "$1" --out "$BASE/T102" ;;
  *) echo 'bash start.sh check|local|smoke|launch|status|report|finish'; exit 2 ;;
esac
