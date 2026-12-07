#!/bin/bash
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=ppo-match-batch
#SBATCH --output=slurm-%x-%j.out

source "$SLURM_SUBMIT_DIR/jobs/b200-selfplay/ppo-match.sh" benchmark
