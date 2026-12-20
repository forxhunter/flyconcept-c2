#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
P="${PYTHON:-python3}"
BASE="${C3_OUT:-$PWD/results}"
S="$BASE/T301"
T="$BASE/T302"
preflight(){
    echo "CHECK original shards + C3 schedules"
    "$P" ../prepare.py
    "$P" check.py
    "$P" test_doctor.py
    echo "PASS PREFLIGHT"
}
accept(){
    "$P" doctor.py "$S" --kind smoke --deep --complete
    "$P" - "$S" <<'PY'
from run import Path,sys,verify,digest,write
s=Path(sys.argv[1])
write(s/'accepted.json',dict(signature=verify(),complete=digest(s/'COMPLETE')))
PY
}
final(){
    "$P" doctor.py "$T" --deep --complete
    cat "$T/decision.json"
    tar -C "$T" -czf "$BASE/C3-report.tar.gz" report.md seeds.csv summary.csv paired.csv decision.json run.json frozen.json COMPLETE
    echo "PASS archive $BASE/C3-report.tar.gz"
}
sha256sum --quiet -c MANIFEST.sha256
case "${1:-status}" in
    preflight) preflight ;;
    local) preflight; "$P" run.py local --out "$BASE/local_cpu"
       "$P" doctor.py "$BASE/local_cpu" --kind local --complete --deep ;;
    status|deep)
       flags=()
       if [[ "${1:-status}" == deep ]]; then flags+=(--deep); fi
       if [[ -f "$T/run.json" || ! -f "$S/run.json" ]]; then
           echo "T302 $T"; exec "$P" doctor.py "$T" "${flags[@]}"
       fi
       echo "T301 only, T302 NOT_STARTED $S"
       "$P" doctor.py "$S" --kind smoke "${flags[@]}"
       if [[ -f "$S/COMPLETE" ]]; then exit 2; fi ;;
    accept) accept ;;
    final) final ;;
    run|finish)
       mkdir -p "$BASE"
       exec 9>>"$BASE/.c3.lock"
       flock -n 9 || { echo "Existing job; inspect status"; exit 3; }
       if [[ -e "$T/COMPLETE" ]]; then final; exit; fi
       if [[ "$1" == finish ]]; then
           "$P" run.py finish --out "$T"
       else
           if [[ ! -f "$T/run.json" ]]; then
               preflight
               echo "T301 H100 smoke"
               "$P" run.py smoke --out "$S"
           fi
           accept
           echo "T302 full training"
           "$P" run.py launch --out "$T"
       fi
       final ;;
    *) echo "bash start.sh preflight|local|run|status|deep|accept|final|finish"; exit 2 ;;
esac
