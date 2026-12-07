#!/bin/bash
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=match-ppo-rollout20
#SBATCH --output=slurm-%x-%j.out

source jobs/b200/common.sh
export PYTHONPATH="$PWD/src:$PWD" PYTHONUNBUFFERED=1
job_banner
exec 9>>runs/.heavy-job.lock
flock -n 9 || { echo "another heavy job holds runs/.heavy-job.lock" >&2; exit 1; }
assert_gpu

match_id=ppo-P-vs-rollout-0020-beta0.2
if [[ ! -f "runs/matches/$match_id/plan.json" ]]; then
    "$PY" scripts/run_match.py plan --kind ppo --beta 0.20 --device cuda:0 --workers 5
fi
"$PY" scripts/run_match.py run --match-id "$match_id"
"$PY" scripts/run_match.py report --match-id "$match_id"
