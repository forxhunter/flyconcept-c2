#!/usr/bin/env bash
#SBATCH --job-name=fly-c2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h100:8
#SBATCH --time=63:00:00
#SBATCH --output=c2-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash start.sh check
bash start.sh smoke
exec bash start.sh launch
