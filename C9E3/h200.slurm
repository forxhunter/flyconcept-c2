#!/usr/bin/env bash
#SBATCH --job-name=fly-c9e3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:h200:8
#SBATCH --time=64:00:00
#SBATCH --output=c9e3-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
exec bash start.sh run
