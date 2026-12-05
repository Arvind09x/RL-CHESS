#!/bin/bash
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=ppo-replay
#SBATCH --output=slurm-%x-%j.out

source jobs/b200/common.sh
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
assert_gpu
"$PY" -u scripts/benchmark_search_ppo_replay.py --device cuda:0 --repeats 3 \
  --output "runs/benchmarks/search-ppo-m3b-b200-${SLURM_JOB_ID}"
