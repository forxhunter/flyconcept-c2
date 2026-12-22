#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export GH_HOST=github.com GH_PROMPT_DISABLED=1 GH_PAGER=cat
repo=forxhunter/flyconcept-c2
expected=b0e2559d255c9aed3c6b081285e01ed00a6ed27f8d5257821ea12f42d8660b23
printf '%s  %s\n' "$expected" C9E3-H200x8-48h.zip | sha256sum -c -
if [[ ! -d C9E3 ]]; then python3 -m zipfile -e C9E3-H200x8-48h.zip .; fi
python3 - <<'PY'
from zipfile import ZipFile
from pathlib import Path
with ZipFile("C9E3-H200x8-48h.zip") as z:
    for f in z.namelist():
        if Path(f).read_bytes()!=z.read(f):raise SystemExit("Changed input: "+f)
PY
export PYTHONDONTWRITEBYTECODE=1
export C9E3_OUT="$PWD/C9E3/output"
check_remote(){
  local ok
  ok=$(gh api "repos/$repo" --jq '.private and .has_issues and .permissions.push and (.archived | not)')
  [[ "$ok" == true ]] || { echo "Need private repo, enabled Issues and write access. No new job submitted." >&2; return 1; }
}
notify_owner(){
  gh issue create --repo "$repo" --title "C9E3 $1 ($job)" --body "@forxhunter C9E3 Slurm job $job. $2"
}
deliver(){
  check_remote
  cd "$C9E3_OUT"
  local file=C9E3-results.tar.gz
  sha256sum -c "$file.sha256"
  local commit
  commit=$(git -C "$C9E3_OUT/../.." rev-parse HEAD)
  local tag="c9e3-results-$job-$(sha256sum "$file" | cut -c1-12)"
  if ! gh release view "$tag" -R "$repo" >/dev/null 2>&1; then
    gh release create "$tag" -R "$repo" --target "$commit" --prerelease --title "C9E3 job $job" --notes "Private result archive from C9E3. SHA256 $(sha256sum "$file" | cut -d' ' -f1)" "$file" "$file.sha256"
  fi
  local verify
  verify=$(mktemp -d)
  gh release download "$tag" -R "$repo" -p "$file" -D "$verify"
  cmp "$file" "$verify/$file"
  unlink "$verify/$file"
  rmdir "$verify"
  notify_owner completed "Verified results: https://github.com/$repo/releases/tag/$tag"
  printf '%s\n' "$tag" > "$C9E3_OUT/delivered"
}
if [[ ${1:-} == --watch ]]; then
  job=unknown
  cd C9E3
  if env -u GH_TOKEN -u GITHUB_TOKEN sbatch --wait --parsable h200.slurm > ../job.id; then
    job=$(cut -d';' -f1 ../job.id)
    [[ $job =~ ^[0-9]+$ ]] || exit 1
    if ! (bash ../submit.sh --return "$job"); then
      notify_owner "upload failed" "Results remain on the cluster. Retry return only." || true
      exit 2
    fi
  else
    job=$(cut -d';' -f1 ../job.id)
    [[ $job =~ ^[0-9]+$ ]] || job=unknown
    notify_owner "stopped or failed" "Check scheduler logs and resume from the same directory." || true
    exit 3
  fi
  exit 0
fi
if [[ ${1:-} == --return ]]; then
  job=${2:-}
  [[ $job =~ ^[0-9]+$ ]]
  deliver
  exit 0
fi
exec 9>.lock
flock -n 9 || { echo 'Watcher already active'; exit 1; }
[[ ! -f "$C9E3_OUT/delivered" ]] || { echo 'Already delivered'; exit 0; }
[[ ! -f "$C9E3_OUT/C9E3-results.tar.gz" ]] || { echo 'Use bash submit.sh --return JOBID'; exit 1; }
for x in gh git sbatch squeue nohup; do command -v "$x" >/dev/null; done
check_remote
if [[ -s job.id ]]; then
  prior=$(cut -d';' -f1 job.id)
  [[ $prior =~ ^[0-9]+$ ]]
  active=$(squeue -h -j "$prior" -o '%i' 2>/dev/null) || { echo 'Check prior job, then rename job.id if finished.'; exit 1; }
  [[ -z $active ]] || { echo "Prior job still active: $prior"; exit 1; }
  mv job.id "job-$prior.id"
fi
nohup bash submit.sh --watch </dev/null >>delivery.log 2>&1 &
watcher=$!
echo "Watcher PID $watcher. See delivery.log and job.id; keep the login-node watcher running."
