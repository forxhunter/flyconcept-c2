#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
P="${PYTHON:-python3}"
BASE="${C2_OUT:-$PWD/results}"
S="$BASE/T101"
T="$BASE/T102"
sha256sum --quiet -c QUALITY.sha256
preflight() {
  echo 'PRECHECK inputs and schedules'
  bash start.sh check
  "$P" test_doctor.py
  "$P" canary.py
  echo 'PASS PREFLIGHT'
}
accept() {
  "$P" doctor.py "$S" --kind smoke --deep --complete
}
final_checks() {
  "$P" doctor.py "$T" --deep --complete
  "$P" adequacy.py "$T"
}
case "${1:-status}" in
  preflight) preflight ;;
  accept) accept ;;
  status|deep)
    flags=()
    if [[ "${1:-status}" == deep ]]; then flags+=(--deep); fi
    if [[ -e "$T/run.json" || ! -e "$S/run.json" ]]; then
      echo "T102 $T"
      exec "$P" doctor.py "$T" "${flags[@]}"
    fi
    echo "T101 only, T102 NOT_STARTED $S"
    "$P" doctor.py "$S" --kind smoke "${flags[@]}"
    if [[ -f "$S/COMPLETE" ]]; then exit 2; fi ;;
  final) final_checks ;;
  run)
    if [[ -e "$T/COMPLETE" ]]; then final_checks; exit; fi
    mkdir -p "$BASE"
    exec 9>>"$BASE/.health.lock"
    flock -n 9 || { echo 'Existing verified job, use bash health.sh status'; exit 3; }
    if [[ ! -e "$T/run.json" ]]; then
      preflight
      echo 'T101 eight-GPU smoke'
      bash start.sh smoke
    fi
    accept
    echo 'T102 formal'
    bash start.sh launch
    final_checks ;;
  *) echo 'bash health.sh preflight|run|status|deep|accept|final'; exit 2 ;;
esac
