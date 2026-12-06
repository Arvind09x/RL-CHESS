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

set -euo pipefail
if (( $# > 1 )) || [[ $# == 1 && $1 != --check-only ]]; then
  echo "Usage: sbatch jobs/b200/first-search-ppo.sbatch [--check-only]" >&2
  exit 2
fi
bash jobs/b200/check-search-ppo.sbatch

if [[ ${1:-} == --check-only ]]; then
  echo "Promotion check passed."
  exit 0
fi
echo "Promotion check passed. Starting PPO-1 rollout 1 from P."
exec bash jobs/b200/train-search-ppo.sbatch 1
