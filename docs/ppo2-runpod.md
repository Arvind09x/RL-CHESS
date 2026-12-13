# PPO-2 on one GPU

For the 264-row candidate, use the [single-session RunPod guide](ppo2-264.md).
It covers fresh 16-request dispatch with 264-row inference, matching replay,
short acceptance, three clean sample timings and separate full validation.
The 16-row runs below use different journals and their original source pins.

PPO-1, Slurm, supervised training and evaluation remain independent. The original
CLI still defaults to reference replay. Its prepared-root mode is experimental and
excluded here.

For an existing sealed input, use the [focused replay benchmark](ppo2-focus.md).
It includes the RunPod commands, cost model and separate acceptance check.

## Start with the sampled benchmark

Keep **current collection + prepared replay**. The [CPU report](ppo2-light-cpu.md)
covers short endgames only. Linux, CUDA, full games, cost and production acceptance
are pending. Use the local `codex/ppo2-runpod` checkout with Git metadata and
the separately staged P checkpoint. Work from its repository root.

### Local smoke test

The default command prints a plan without opening P, configuring CUDA, creating
files or collecting games. Choose fresh sibling directories outside training
runs and existing journals. The following collects two endgames once and times
two passes on six real moves. No optimizer checkpoints are written.

```bash
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=.venv/bin/python
LIGHT=scripts/benchmark_ppo2_light.py
D=runs/benchmarks/light-cpu
"$PY" -B "$LIGHT" plan --input "$D-input" --output "$D-results"
"$PY" -B "$LIGHT" collect --input "$D-input"
"$PY" -B "$LIGHT" replay --input "$D-input" --output "$D-results" --repeats 2
"$PY" -B "$LIGHT" report --input "$D-input" --output "$D-results"
cat "$D-results/summary.md"
```

Use `--fixture-moves 2` on replay for a shorter check in a new output.
For an interrupted collection, repeat collect with `--resume`. To audit an
already completed collection, repeat collect with `--reuse`. Replay itself
is explicit reuse. Repeat its identical command to resume. Report requires
completed trials and runs no updates. Keep the original device and runtime.
A change in actual source, settings, P, queue, row shape, seeds, outcomes or
journal bytes must stop reuse. Old unsealed directories lack a source binding.
Keep them read-only. Never put benchmark output in a production lineage.

## Later GPU session · environment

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

Setup pins Python 3.12.12, Torch 2.8.0+cu128 (CUDA 12.8), NumPy 2.5.3 and
chess 1.11.2. Use the repository lock and the existing driver.

The target is one RTX PRO 6000 Blackwell with 96 GB VRAM, 16 vCPUs and at least
128 GB host RAM. These are planning figures. GPU minima and peak VRAM remain
unmeasured. At 4,992 real moves per rollout, 2 × ceil(4,992 / 128) = 78 checkpoints.
At roughly 58 MiB each locally, ten such rollouts require about 44 GiB for Adam
checkpoints alone. Add journals, setup, benchmarks, fork copies, temporary files
and headroom for longer games. Measure the first rollout before continuing.
Do not prune intermediate checkpoints. Keep rollout endpoints for evaluation.

## Later GPU session · validation and collection

After preflight run the [Linux regression gate](#linux-regression-gate) below.
Check all four paths before the single collection. The scale check is separate.
It runs the same 48 short endgames twice and records trace agreement, mean rows,
moves/s and the time between the 32nd and last game completion timestamps in
`scale.json`. The schedules use five workers with 24 active games and twelve
workers with four slots each. Both use 16 inference rows.

```bash
for pair in current-prepared current-vectorized scaled-prepared scaled-vectorized; do
  "$PY" -B scripts/run_ppo2.py --purpose fixture --directory runs/checks/"$pair" \
    --collector "${pair%-*}" --trainer "${pair#*-}" --device cuda:0
done
"$PY" -B scripts/check_ppo2_scale.py runs/checks/scale48 --rows 16 --device cuda:0
LIGHT=scripts/benchmark_ppo2_light.py
I=runs/benchmarks/light-gpu-input
O=runs/benchmarks/light-gpu-results
"$PY" -B "$LIGHT" plan --real --device cuda:0 --input "$I" --output "$O" --repeats 3
```

Only after deciding to spend the time on **48 complete standard starts**, run
the next command once. Collection freezes P, uses rollout-zero seeds and
stops at a sealed manifest. Do not call the combined rollout launcher here.

```bash
"$PY" -B "$LIGHT" collect --real --device cuda:0 --input "$I"
```

Use only the applicable recovery command. A resumed collection reports the last
invocation separately and omits projections that require uninterrupted timing.

```bash
# Only after interruption
"$PY" -B "$LIGHT" collect --real --device cuda:0 --input "$I" --resume
# Only to verify an existing completed input
"$PY" -B "$LIGHT" collect --real --device cuda:0 --input "$I" --reuse
```

### Replay only

```bash
"$PY" -B "$LIGHT" replay --real --device cuda:0 --input "$I" --output "$O" --repeats 3
"$PY" -B "$LIGHT" report --real --device cuda:0 --input "$I" --output "$O"
cat "$O/summary.md"
if [[ -n "${HOURLY_RATE:-}" ]]; then
  "$PY" -B "$LIGHT" report --real --device cuda:0 --input "$I" --output "$O" --hourly-rate "$HOURLY_RATE"
fi
```

The screen computes per-color GAE on **all** completed games before taking the
first shuffled 128 moves. It saves both index orders, game/ply IDs and target
hash in `screen.json`. Each trial starts with P, seed 2303 and empty Adam.
The second pass permutes the same moves with updated weights, moments and cache.
Partial fixture groups use the actual move count. Each pass makes one Adam step.

With three repeats, a successful fresh run costs **42 disposable sampled updates**.
Two build a serial reference. Seven two-pass verification warmups check prepared,
compressed at 1/2/4/8/16 and dense at the fastest passing compressed size.
Seven clean two-pass screens select one challenger. Three alternating pairs
then time only prepared and that challenger. Updated conditionals are replayed
at the exact candidate weights if they differ from serial. These forward checks
add no Adam steps. An interruption can require rebuilding the in-memory reference.
The CUDA operator guard runs before accelerated verification.

Results include checksummed trial JSON, `results.json` and `summary.md`.
The JSON files use the repository's content and SHA-256 envelope. Compare ranges
as well as medians. A failed baseline or finalist invalidates the comparison.
Review every failure. Keep failed trials and use a fresh output to retry.
The screen uses two preparation workers, prefetch four and a 2 GiB vector cache.
For sensitivity tests set `--workers`, `--prefetch` and `--cache-mib` on replay.
Use a fresh output with the same sealed input. Pool startup and shutdown are
timed. Preparation CPU work may overlap training. Instrumented forward and
backward timings include different bookkeeping by trainer. Use the clean
paired times for rankings. Peak owner RSS is a process lifetime high-water
mark. Sampling can miss short peaks. The projection scales the two-pass
sample by rollout moves / 128, adds measured collection once, then multiplies
by ten for the experiment. Checkpoint writes, host setup, verification,
evaluation and recovery are excluded. Measure these before budgeting. A
sample fitting in cache cannot establish full-rollout warm throughput.

### Optional independent collector comparison

The other collector has only fixture timings by default. Choosing scaled as
the only real collector requires `--collector scaled` throughout. To compare
both on real data after a current collection, the following **costs another
48 games**. Skip it unless separately authorized.

```bash
J=runs/benchmarks/light-gpu-scaled
"$PY" -B "$LIGHT" collect --real --device cuda:0 --collector scaled --input "$J"
"$PY" -B "$LIGHT" compare --real --device cuda:0 --input "$I" --other "$J"
```

### Separate acceptance before production

Do this only for a passing candidate on the target host. The example checks
compressed microbatch 1. Substitute the selected size and add `--dense` only
for dense. This expensive verifier covers **all** recorded moves and both
passes, including any partial final minibatch. It never recollects games.

```bash
"$PY" -B scripts/verify_ppo2.py "$I" --device cuda:0 --microbatch 1 --workers 2 --batch-size 128
```

Confirm frozen ratio error at most 1e-6, ordered conditional and root visit
agreement, losses, clipping counts, gradients, parameters, Adam moments and
step counters at atol 1e-6 and rtol 1e-5. Require deterministic FP32, FP64
search, separate outcome forward and the exact recorded shape. Preserve all
outliers. Repeat interruption and recovery checks before adopting a faster
setting. If timings overlap or any required validation is incomplete, retain
current/prepared. A separate collection or production launch always needs its
own decision. The benchmark never promotes a checkpoint.

The original full fixture sweep remains available separately. Start at one
move and increase only while VRAM and parity permit. The verifier uses fresh
Adam from P. For other rollouts supply their exact collection checkpoint with
`--checkpoint`. Keep old checkouts for existing runs bound to their revision.

```bash
for n in 1 2 4 8 16; do
  "$PY" -B scripts/verify_ppo2.py runs/checks/scale48/scaled --device cuda:0 \
    --microbatch "$n" --workers 2
done
```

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

## Optional original full benchmark

The benchmark runs separate fresh directories for each mode, excludes the
first trial of each and warms both network shapes before each measured launch.
It checks the complete numerical trace digest, source and runtime before
reporting medians. A failed comparison stops the benchmark. Use an empty
benchmark root and reserve space for every trial. Default fixtures are short
endgames. A full trial is one standard-start rollout from P, with the same
48 games, learning settings, shape and two passes for each implementation.
Full benchmarks are substantial paid work. Run them only after the fixture
gates, on an otherwise idle machine.

```bash
"$PY" -B scripts/benchmark_ppo2.py runs/benchmarks/ppo2-short --device cuda:0 --dense --repeats 3
# When ready, supply the actual hourly rental price.
"$PY" -B scripts/benchmark_ppo2.py runs/benchmarks/ppo2-full --device cuda:0 \
  --full --repeats 3 --microbatch 1 --hourly-rate "$HOURLY_RATE"
```

The full command runs 16 separate rollouts including warmups. Budget for all
16 even though only 12 count towards medians. No checkpoints or traces are
deleted. The report in results.json includes per-trial timings and estimates
for ten rollouts at the measured pace. Game lengths may change during training.
The four-hour target requires 1,440 seconds or less per rollout on average.
Choose the faster combination only if the full timing improvement exceeds
trial variation and recovery, numerical and hardware gates all pass.

Elapsed seconds include setup inside the run, journal checks, both passes,
checkpoint writes and durable boundaries. Per-pass minibatch timings exclude
checkpoint publication. Cold preparation is first-pass exposed wait including
worker startup for vector replay, or preparation wall time for prepared replay.
Worker CPU work can overlap training. Owner and largest child peak RSS are
separate high-water marks. On Linux the benchmark also samples summed process
tree RSS every 200 ms, which can double-count shared pages and miss short spikes.
VRAM means peak allocated PyTorch bytes. Allocator reserves, CUDA context and
other processes require additional headroom. Disk is logical file size at the
end of training. CPU timings do not establish GPU throughput or cost.

## Linux regression gate

On the target host, before any production rollout, run the existing tests with the
pinned environment. Use Linux Bash 5, GNU coreutils, util-linux flock and a
mounted /proc. Confirm one visible GPU and ample scratch disk. The five original
macOS failures were all in test_selfplay_rounds.py. Rerun the complete file and
then the suite, including the real CUDA pipeline. A GPU skip leaves that gate open.

```bash
"$PY" -m pytest -q tests/test_selfplay_rounds.py
"$PY" -m pytest -q
```

## Earlier local evidence and decision

Keep **current/prepared** as the default. A fixed 48-endgame collection produced
144 real moves. Current and scaled journals matched exactly. At 16 rows, mean
fill was 11.86 and 15.80 respectively. The two schedules took 22.29 and 18.14 s
inside collection in a single comparison. On these same journals, all 33,430
decisions passed frozen verification with maximum error 8.88e-16. Replay used
one move at a time. All 215 gradient tensors matched exactly for 128 and 16 moves
in each pass, and Adam state and parameters passed the strict tensor comparison.
See [the comparison](ppo2-parity.json).

The [CPU measurements](ppo2-cpu-results.json) are from an 8-logical-CPU,
16 GiB Mac with other tests running. Each trial used two complete three-ply
endgames from P. A six-move rollout exercises the pipeline but cannot saturate
either collector. Times below are independent medians in seconds after warmup.
Ranges overlap. No hardware or production speedup has been established.

| Collector and trainer | Collection | Two-pass training | End to end | Trial range |
|---|---:|---:|---:|---:|
| Current, prepared | 11.89 | 11.96 | 23.93 | 20.04–29.57 |
| Current, vectorized | 9.60 | 12.62 | 22.52 | 22.10–25.62 |
| Scaled, prepared | 13.40 | 11.40 | 24.92 | 22.13–28.10 |
| Scaled, vectorized | 10.05 | 11.49 | 21.66 | 17.68–27.81 |

Compressed vector plans peaked at 510,575 bytes versus 4,362,926 dense.
Current/vectorized median owner peak RSS was 1.35 GB compressed and 1.34 GB
dense, too close to draw a host-memory conclusion on this small fixture.
Keep compression on. The raw report includes both passes, checkpoint time,
cold preparation, collection rate, fill, disk and child RSS. Aggregate process
tree RSS, CUDA compatibility, peak VRAM, sustained throughput and rental cost
are pending. Reproduce locally with the environment exports above and CPU venv.

```bash
PY=.venv/bin/python
"$PY" -B scripts/ppo2_baseline.py runs/checks/ppo2-baseline
"$PY" -B scripts/ppo2_probe.py  # optional older R1-mix pilot artifacts
"$PY" -B scripts/check_ppo2_scale.py runs/checks/ppo2-scale-cpu
"$PY" -B scripts/verify_ppo2.py runs/checks/ppo2-scale-cpu/scaled --workers 2 --microbatch 1
"$PY" -B scripts/benchmark_ppo2.py runs/benchmarks/ppo2-cpu --dense --repeats 3
```

### Optional shape study

The scaled 16-row CPU fixture filled 98.7% of rows. A fresh 32-row run with
the same 48 endgames matched across worker schedules, and all 33,430
decisions replayed within 8.88e-16 at that shape. Mean fill was 23.43 of
32 and the largest forward used 28 real rows. This did not justify 48 rows
on this fixture. Keep 16 as default. The 32-row control uses the original
concurrency with a changed shape in a new directory. It is a diagnostic only.

```bash
"$PY" -B scripts/check_ppo2_scale.py runs/checks/ppo2-rows32 --rows 32 --device cpu
```

Repeat on CUDA if 16-row utilization warrants it, then run the paired trainer
check on the new scaled directory before considering a production shape change.
