#!/bin/bash
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --job-name=ppo-drift
#SBATCH --output=slurm-%x-%j.out

# Slurm Guard requires an allocation for Python. This script only reads JSON on CPU.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
export CUDA_VISIBLE_DEVICES=""
.venv-cuda-cu128/bin/python scripts/diagnose_ppo_drift.py \
    --output "runs/ppo-drift-${SLURM_JOB_ID}.json"
