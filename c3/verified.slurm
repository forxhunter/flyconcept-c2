#!/bin/bash
#SBATCH --job-name=fly-c3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h100:8
#SBATCH --time=63:00:00
#SBATCH --output=c3-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
if [[ -f c3/start.sh ]]; then cd c3; fi
exec bash start.sh run
