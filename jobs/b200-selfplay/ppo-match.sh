# Shared by the two guarded, script-path-only sbatch entry points.
source jobs/b200/common.sh
export PYTHONPATH="$PWD/src:$PWD" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
job_banner
exec 9>>runs/.heavy-job.lock
flock -n 9 || { echo "another heavy job holds runs/.heavy-job.lock" >&2; exit 1; }
assert_gpu

mode=${1:?supply benchmark or full}
match_id=ppo-P-vs-rollout-0020-beta0.2-batched
case "$mode" in
    benchmark|full) ;;
    *) echo "expected benchmark or full" >&2; exit 2 ;;
esac
if [[ ! -f "runs/matches/$match_id/plan.json" ]]; then
    "$PY" scripts/run_match.py plan --kind ppo --beta .20 --device cuda:0 --workers 5 --batched
fi
if [[ $mode == benchmark ]]; then
    "$PY" scripts/benchmark_ppo_match.py --label "bench-$SLURM_JOB_ID"
else
    "$PY" scripts/run_match.py run --match-id "$match_id"
    "$PY" scripts/run_match.py report --match-id "$match_id"
fi
