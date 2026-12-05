#!/bin/bash
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=ppo-collection
#SBATCH --output=slurm-%x-%j.out

source jobs/b200/common.sh
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum -c jobs/b200/search-ppo-step72.sha256
assert_gpu
trap report_cgroup_peak EXIT
"$PY" -u scripts/benchmark_search_ppo_collection.py --device cuda:0 \
  --output "runs/benchmarks/search-ppo-collection-${SLURM_JOB_ID}"
