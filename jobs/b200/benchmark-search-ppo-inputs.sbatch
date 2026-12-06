#!/bin/bash
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=ppo-inputs
#SBATCH --output=slurm-%x-%j.out

source jobs/b200/common.sh
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
job_banner
assert_gpu
trap report_cgroup_peak EXIT
"$PY" -u scripts/benchmark_search_ppo_inputs.py \
  --output "runs/benchmarks/search-ppo-inputs-${SLURM_JOB_ID}"
