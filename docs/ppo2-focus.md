# PPO-2 focused GPU handoff

**GPU execution pending.** Use the existing pod filesystem and the original
sealed light benchmark. These commands never collect games or publish weights.
Keep the production default at current/prepared.

## RunPod profiling and benchmark

Start in the original Git checkout with its P checkpoint, pinned cu128 environment
and 48-game input. If using the original source, stage `ppo2-focus.patch` at
`/workspace/ppo2-focus.patch`. The block also works with the edits already applied.
Use Bash. Override `I`, `O`, `PY` or `PATCH` before pasting for different paths.
Set `HOURLY_RATE` to the actual quoted price per GPU hour. The fallback of 1.00
shows costs per unit hourly rate. Reserve several GiB of disk for Kineto traces.

```bash
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD" CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=${PY:-.venv-cuda-cu128/bin/python}
I=${I:-runs/benchmarks/light-gpu-input}
O=${O:-runs/benchmarks/ppo2-focus-v1}
PATCH=${PATCH:-/workspace/ppo2-focus.patch}
test -f "$I/manifest.json" && test -f "$I/collection-spec.json" || exit 1
if [[ ! -f docs/ppo2-focus-source.sha256 ]]; then
  git apply --check "$PATCH"
  git apply "$PATCH"
fi
"$PY" -B scripts/gpu_preflight.py --device cuda:0
timeout --signal=INT --kill-after=45s 55m "$PY" -B -u scripts/benchmark_ppo2_light.py focus \
  --real --device cuda:0 --input "$I" --output "$O" --repeats 2 \
  --workers 2 --prefetch 4 --cache-mib 2048 --hourly-rate "${HOURLY_RATE:-1.00}"
cat "$O/summary.md"
```

The timeout bounds the benchmark process. **It does not stop pod billing.**
Allow time for preflight and shutdown. A timeout leaves completed trials reusable.
Repeat the same block to resume only when more GPU time is available. Preserve
failures and use a fresh sibling output directory to retry them. The Git HEAD
and actual source digest are recorded separately. The source pin covers the
original 4c4d441 / bc35795 benchmark content (533b79e9…) and this specific
replay implementation. The usual exact-source path remains available. A mismatched
source, environment, checkpoint, manifest, queue, seed, row shape or journal
must stop reuse. Do not edit the seal or regenerate the pin on the pod.

### What to read

* `summary.md` compares compressed-4 unchanged, reduced synchronization,
  differentiable tables, and both. The fastest passing challenger faces the
  unchanged control twice in alternating order. Prefer the clean paired medians
  and ranges. `results.json` contains trial details and projections. The
  per-variant screen lists allocated and reserved VRAM and sampled utilization.
* Each verification compares the same shuffled 128 moves on both updates
  against serial replay. The second update keeps the first update's weights
  and Adam moments. Ordered conditionals are checked at the candidate's exact
  weights if needed. No tolerance changes. The successful schedule has 2 serial,
  8 verification and 16 clean updates, plus 2 separate four-move profiler updates.
  At 79.80 s per pair, the eight clean pairs alone would take about 10.6 minutes.
  Rechecking updated conditionals, preparation, diagnostics and profiling cost extra.
* `diagnostics.json` records 16/32/48/64-row network-only measurements. Each
  uses resident journal features, the unmodified network and fixed gradients
  for both output heads. CUDA events span forward, backward and both together.
  Two warmups precede ten measurements per shape. Peak allocated VRAM includes
  the model and gradients. No replay runs at a changed shape.
* After clean timing, `torch.profiler` records an ordinary forward and backward
  with Adam for the control and passing combined variant. Inspect `*.trace.json`
  in Perfetto at `ppo2.forward` and `ppo2.backward`. Compare operator self times,
  launch and synchronization API counts and durations, and the longest gaps
  between merged kernel, copy and memset intervals. These gaps estimate inactivity
  in the captured process only. Host API time overlaps device work. Profiler
  overhead can enlarge gaps. Missing CUDA kernel events fail the profile.
  CPU diagnostics skip full-model tracing.

## Separate full numerical acceptance

Run separately, outside the initial budget. This checks the combined candidate
by default. Set `MODE=sync` or `MODE=tables` for the corresponding individual
candidate. Use the same sealed input and patched checkout.

```bash
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD" CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"${PY:-.venv-cuda-cu128/bin/python}" -B -u scripts/verify_ppo2.py "${I:-runs/benchmarks/light-gpu-input}" \
  --real --device cuda:0 --focus "${MODE:-both}" --microbatch 4 --workers 2 --batch-size 128 \
  | tee "$(mktemp ./ppo2-full-acceptance.XXXXXX)"
```

Require a successful exit. This audits every recorded move before training,
checks serial and prepared likelihoods at candidate weights during and after
updates, and compares losses, counts, gradients, parameters and Adam state
on every minibatch over two passes, including partial batches. Frozen ratio
error must be at most 1e-6. Tensor tolerances remain atol 1e-6 and rtol 1e-5.
No checkpoint is written. A failed check rules out adoption.

## Performance and cost

The supplied GPU results were 119.77 s prepared, 80.04 s dense-4 and 79.80 s
compressed-4 in screening. Median utilization was 22% and peak allocation
28.6 GiB on a 96 GB card. The 30–40 s target needs about 2.0–2.66× the
compressed-4 throughput. The 22.8 s stretch goal needs 3.5×.

The following estimates assume the supplied 9.5 h projection used dense-4
and the earlier planning count of 4,992 moves per 48 games. That implies
about 298 s of collection per rollout. The actual move count and rental
rate were unavailable locally. At a rate of R per hour, the illustrative
480-game projections are

| Seconds per two updates | Hours with collection | Rental cost |
|---:|---:|---:|
| 80.04 | 9.50 | 9.50 × R |
| 40 | 5.16 | 5.16 × R |
| 30 | 4.08 | 4.08 × R |
| 22.8 | 3.30 | 3.30 × R |

Use the generated projections over these scenarios. For M recorded moves,
C measured collection seconds and T clean median seconds, ten rollouts take
`(C + M / 128 × T) / 360` hours. Resumed collections without continuous
timing omit projections. Game lengths, cache eviction and pool startup affect
extrapolation. Setup, checkpoint writes, evaluation, verification and recovery
are excluded.

## Local CPU evidence

The [CPU results](ppo2-focus-cpu.json) use P and the existing sealed six-move
endgame fixture. All 13 input files retained their original checksums. There
were 174 passing targeted tests, including a small-model profiler test and
failure checks for illegal nonfinite logits, WDL, ratios and gradients.

| Compressed-4 | Single screen s | Paired median s | Paired range s |
|---|---:|---:|---:|
| Original | 4.875 | 4.886 | 4.870–4.901 |
| Reduced synchronization | 4.882 | — | — |
| Shared tables | 4.036 | — | — |
| Both | 3.997 | 4.004 | 3.996–4.013 |

All four settings passed both steps against serial replay. The maximum
absolute gradient difference was 4.92e-7. Separate combined acceptance
checked 1,392 frozen decisions with maximum error 8.88e-16 and 215 gradient
tensors per update. Losses, ratios, parameters and Adam state passed. The
four network shapes completed on CPU. These short games do not establish
GPU speed, memory consumption or full-rollout parity.
