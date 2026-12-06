#!/bin/bash
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=ppo-accept
#SBATCH --output=slurm-%x-%j.out

source jobs/b200/common.sh
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum -c jobs/b200/search-ppo-step72.sha256
assert_gpu
trap report_cgroup_peak EXIT
"$PY" -u scripts/benchmark_search_ppo_fast.py --output "runs/benchmarks/search-ppo-fast-${SLURM_JOB_ID}"
