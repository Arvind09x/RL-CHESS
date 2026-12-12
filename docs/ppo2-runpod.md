# PPO-2 on one GPU

Use current collection and prepared replay until the candidate passes on the target GPU.
All new commands use separate directories. No changes are needed to PPO-1, Slurm,
the legacy trainer, supervised training or evaluation. The original CLI still defaults
to reference replay. Its prepared-root mode is experimental and excluded here.

## Environment

Use a clean checkout of this branch with Git metadata on Linux x86-64. Put the
verified P artifact under artifacts/p-1m. Use a local filesystem supporting hard
links, atomic rename, fsync and flock. Keep it persistent across interruptions.

```bash
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD"
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P=artifacts/p-1m/step-090000.pt
SHA=cf7442ee28969d7d93f5ab37a4829400f2c73efb319b6b08a1717d7adfe26dd2
printf '%s  %s\n' "$SHA" "$P" | sha256sum -c -
# Run setup only once, with uv installed.
bash runtime/cuda-cu128/setup.sh
PY=.venv-cuda-cu128/bin/python
"$PY" -B scripts/gpu_preflight.py --device cuda:0
```

The target is one RTX PRO 6000 Blackwell with 96 GB VRAM, 16 vCPUs and at least
128 GB host RAM. These are planning figures. GPU minima and peak VRAM remain
unmeasured. At 4,992 real moves per rollout, 2 × ceil(4,992 / 128) = 78 checkpoints.
At roughly 58 MiB each locally, ten such rollouts require about 44 GiB for Adam
checkpoints alone. Add journals, setup, benchmarks, fork copies, temporary files
and headroom for longer games. Measure the first rollout before continuing.
Do not prune intermediate checkpoints. Keep rollout endpoints for evaluation.

## Validation on each new runtime

Use `PY=.venv/bin/python` and `--device cpu` locally. The launcher defaults to a
bounded two-endgame fixture, with six real moves in the local P run. Production
and full benchmarks use 48 complete standard-start games per rollout.

```bash
for pair in current-prepared current-vectorized scaled-prepared scaled-vectorized; do
  "$PY" -B scripts/run_ppo2.py --purpose fixture --directory runs/checks/"$pair" \
    --collector "${pair%-*}" --trainer "${pair#*-}" --device cuda:0
done
"$PY" -B scripts/check_ppo2_scale.py runs/checks/scale48 --device cuda:0
for n in 1 2 4 8 16; do
  "$PY" -B scripts/verify_ppo2.py runs/checks/scale48/scaled --device cuda:0 \
    --microbatch "$n" --workers 2
done
```

Start with one move. Increase only while VRAM and parity permit. The scale fixture
has 48 short complete games with overlapping inference. Repeat the paired check
on representative real journals from P before adopting a candidate. For other
rollouts supply the exact collection checkpoint with --checkpoint. The verifier
uses fresh Adam for comparisons from P. It checks every frozen decision, serial
and prepared conditionals at changed weights, clipping counts, losses, every
gradient, updated weights, moments and counters across two passes. Acceptance
requires maximum frozen error at most 1e-6 and tensor atol 1e-6, rtol 1e-5.
Do not drop outliers, disable determinism or change the shape of old traces.

## Launch and recovery

Each command below requests one complete rollout. Pick one after validation.
The count is cumulative. Reissue exactly the same command to resume, increasing
--rollouts to 2, 5 or 10 to advance. One rollout must finish training before the
next starts. A new directory must be empty. The default trainer starts fresh
Adam from P and carries Adam through all subsequent rollouts.

```bash
"$PY" -u scripts/run_ppo2.py --purpose production --collector current --trainer prepared --directory runs/train/ppo2-current-prepared --rollouts 1
"$PY" -u scripts/run_ppo2.py --purpose production --collector current --trainer vectorized --directory runs/train/ppo2-current-vectorized --rollouts 1
"$PY" -u scripts/run_ppo2.py --purpose production --collector scaled --trainer prepared --directory runs/train/ppo2-scaled-prepared --rollouts 1
"$PY" -u scripts/run_ppo2.py --purpose production --collector scaled --trainer vectorized --directory runs/train/ppo2-scaled-vectorized --rollouts 1
```

Scaled collection defaults to 12 processes × 4 slots, 48 active games, 16 rows,
one thread per numerical library and one inference owner. For a smaller host try
`--collection-workers 4 --slots 3 --active-games 12`. Only experiment with
`--rows 32` or `--rows 48` after measuring fill and passing parity at 16.
Collect fresh journals at each shape and replay at that same shape.
Vector replay defaults to `--prepare-workers 2 --prefetch 4 --microbatch 1
--cache compressed --cache-mib 2048`. Set workers and cache MiB to zero for
synchronous, uncached preparation. The limit excludes in-flight moves, source
journals, workers and device memory. Dense features alone can exceed 21 GB for
4,992 moves. Prepared uses the existing in-memory cache. Both support --recompute
for activation checkpointing. The PPO batch remains 128 real moves.

A failure leaves diagnostics in failure.json. Resume an interrupted write with
the same command. Vector OOM stops and discards partial gradients. Never reuse
an in-memory optimizer after a failed step. The prepared trainer keeps its
existing pre-step activation recomputation retry. On a failed parity check,
discard the suspect rollout only in the new lineage. For example, if rollout
3 is suspect, fork through 2. Leave the source untouched, including rollout 3.

```bash
"$PY" -u scripts/run_ppo2.py --purpose production --collector current --trainer prepared \
  --directory runs/train/ppo2-fallback --fork-from runs/train/ppo2-scaled-vectorized --through 2 --rollouts 3
# Subsequent invocations omit the fork arguments.
"$PY" -u scripts/run_ppo2.py --purpose production --collector current --trainer prepared \
  --directory runs/train/ppo2-fallback --rollouts 5
"$PY" scripts/diagnose_ppo_drift.py --directory runs/train/ppo2-fallback --rollouts 5
```

A fork copies earlier journals, logs and completed rollout checkpoints into the
new directory. It requires the same runtime, network shape and source. For a
runtime change, corrupt boundary or no good predecessor, start a fresh directory
from P. The next rollout uses its original index for game seeds. Keep the old
checkout for its runs. The independent original entry point is also available
in a separate new directory with no PPO-2 modules required.

```bash
"$PY" -u scripts/train_search_ppo.py --fast --device cuda:0 --checkpoint "$P" \
  --checkpoint-sha256 "$SHA" --directory runs/train/ppo2-legacy --seed 2303 \
  --beta 0.20 --sample-plies 30 --games-per-rollout 48 --batch-size 128 \
  --learning-rate 1e-5 --replay-mode prepared --rollouts 1
```

Evaluate chosen rollout endpoints against P with the same held-out openings,
reversed colors, fixed search and paired uncertainty. No evaluation of a trained
PPO-2 model is implied by the engineering fixtures.
