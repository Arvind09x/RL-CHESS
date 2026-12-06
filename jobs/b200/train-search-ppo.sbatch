#!/bin/bash
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=ppo-1
#SBATCH --output=slurm-%x-%j.out

source jobs/b200/common.sh
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
assert_gpu
trap report_cgroup_peak EXIT
"$PY" -u scripts/train_search_ppo.py --fast --device cuda:0 \
  --checkpoint artifacts/p-1m/step-090000.pt \
  --checkpoint-sha256 cf7442ee28969d7d93f5ab37a4829400f2c73efb319b6b08a1717d7adfe26dd2 \
  --directory runs/train/ppo-1 --seed 2303 --beta 0.35 --games-per-rollout 24 --rollouts "${1:-1}" \
  --replay-mode "${2:-reference}"
