#!/bin/bash
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=ppo-first
#SBATCH --output=slurm-%x-%j.out

source jobs/b200/common.sh
if (( $# > 1 )) || [[ $# == 1 && $1 != --check-only ]]; then
  echo "Usage: sbatch jobs/b200/first-search-ppo.sbatch [--check-only]" >&2
  exit 2
fi
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
job_banner
assert_gpu
"$PY" -u scripts/check_search_ppo_promotions.py \
  --output "runs/benchmarks/search-ppo-promotion-${SLURM_JOB_ID}/check.json"

if [[ ${1:-} == --check-only ]]; then
  echo "Promotion check passed."
  exit 0
fi
echo "Promotion check passed. Starting PPO-1 rollout 1 from P."
exec bash jobs/b200/train-search-ppo.sbatch 1
