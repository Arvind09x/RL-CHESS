#!/bin/bash
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=ppo-fresh
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
action=${1:-train}
if [[ $# -gt 1 ]]; then
    echo "Usage: bash jobs/b200/ppo-fresh.sbatch {preview-pilot|prune-pilot}, or sbatch jobs/b200/ppo-fresh.sbatch" >&2
    exit 2
fi
case "$action" in
    preview-pilot|prune-pilot) ;;
    train) : "${SLURM_JOB_ID:?submit training with sbatch from the repository root}" ;;
    *) echo "Unknown action: $action" >&2; exit 2 ;;
esac

export SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-"$PWD"}
cd "$SLURM_SUBMIT_DIR"
source jobs/b200/common.sh
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source_model=artifacts/p-1m/step-090000.pt
source_digest=cf7442ee28969d7d93f5ab37a4829400f2c73efb319b6b08a1717d7adfe26dd2
run_dir=runs/train/ppo-1-beta020-tau30

clean_completed() {
    "$PY" - "$1" "$2" "$3" "$source_digest" <<'PY'
import fcntl
import re
import sys
from pathlib import Path

from chess_rl.selfplay import _read
from chess_rl.selfplay_campaign import _sha256

root, number, action, initial_sha = sys.argv[1:]
root = Path(root)
rollout = root / f"rollout-{int(number):04d}"
training = rollout / "training"
with (root / "run.lock").open("rb") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    boundary = _read(rollout / "trained.json")
    name = boundary["checkpoint"]
    match = re.fullmatch(r"update-([0-9]{6})\.pt", name)
    if match is None or _sha256(training / name) != boundary["sha256"]:
        raise SystemExit(f"Final checkpoint verification failed in {rollout}")
    final_step = int(match.group(1))
    keep = {final_step}
    if action in ("preview-pilot", "prune-pilot"):
        if final_step != 338 or boundary["collection_sha256"] != initial_sha:
            raise SystemExit("This directory does not match the completed rollout used by job 2472")
        keep.update((42, 84, 126, 168, 169, 211, 253, 295, 337))
    files = []
    for path in training.glob("update-*.pt"):
        found = re.fullmatch(r"update-([0-9]{6})\.pt", path.name)
        if found and path.is_file() and not path.is_symlink():
            step = int(found.group(1))
            if 0 < step < final_step and step not in keep:
                files.append(path)
    size = sum(path.stat().st_size for path in files)
    print(f"Verified {training / name}. Eligible intermediate files: {len(files)} ({size / 1e9:.2f} GB).", flush=True)
    if action != "preview-pilot":
        for path in files:
            path.unlink()
        print(f"Removed {len(files)} intermediate checkpoints.", flush=True)
PY
}

if [[ "$action" != train ]]; then
    printf '%s  %s\n' "$source_digest" "$source_model" | sha256sum -c -
    clean_completed runs/train/ppo-1 1 "$action"
    exit 0
fi

assert_gpu
trap report_cgroup_peak EXIT
for ((rollout=1; rollout<=20; rollout++)); do
    "$PY" -u scripts/train_search_ppo.py --fast --device cuda:0 \
        --checkpoint "$source_model" --checkpoint-sha256 "$source_digest" \
        --directory "$run_dir" --seed 2303 --beta 0.20 --sample-plies 30 --games-per-rollout 24 \
        --rollouts "$rollout" --replay-mode prepared
    clean_completed "$run_dir" "$rollout" prune-completed
done
