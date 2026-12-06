#!/bin/bash
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=ppo-outliers
#SBATCH --output=slurm-%x-%j.out

source jobs/b200/common.sh
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
assert_gpu
"$PY" -u scripts/audit_search_ppo_traces.py --check-outliers \
  --source runs/benchmarks/search-ppo-fast-2450 \
  --output "runs/benchmarks/search-ppo-outliers-${SLURM_JOB_ID}"
