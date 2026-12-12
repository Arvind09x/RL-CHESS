# PPO-2 local engineering log

Branch `codex/ppo2-runpod` starts at clean e49a32b930860fab759fc47dbe5d0bce071fe533.
The task specification is ~/Downloads/PPO-2-Agent-Handoff.md. Work only in Desktop/RL-Chess.
No publication, GPU rental, pruning or full experiment. Preserve old commands and data.
For resumption, read this file and git log, then continue the first unfinished item. Use
`export PYTHONPATH=src:. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`
and .venv/bin/python -B. Keep each verified milestone in a separate commit.

1. Baseline frozen. P hash verified. No CUDA here. No companion Python probe found.
2. Vectorize chronological replay. Verify against independent serial replay.
3. Ordered bounded CPU preparation and training microbatches. Compare full updates.
4. Independent scaled collection. Verify matching traces and interruption.
5. Isolated launcher, strict recovery and boundary fork. Verify all combinations.
6. Benchmark, preflight, runbook, full regression and local decision. GPU gates pending.

Preserve deterministic FP32, FP64 search, recorded padding shape, separate WDL, full
gradients, ratio error <= 1e-6, tensor atol 1e-6 and rtol 1e-5. Current/prepared stays default.

## Baseline verification

Ran scripts/ppo2_baseline.py twice with new directories in /private/tmp. Only the
two wall timings differed from docs/ppo2-baseline.json. The same three real moves,
696 decisions, both passes and preserved first checkpoint reproduced from P.
The baseline suite started before any code changes, log /private/tmp/ppo2-baseline.log.

## 2. Vector arithmetic

Three serial comparison tests passed (tests/test_ppo2_vector.py). Checked terminal
revisits, a forced draw, mate, promotion, both signs, updated weights and recomputation.
An initial zero gradient where the serial actor had no value dependency was fixed by
removing that dependency for terminal-only trees. CUDA uses ordered addition across
edges instead of floating point cumsum. Hardware verification remains required.

## 3. Training and preparation

Historical read-only scripts/ppo2_probe.py passed all 4,958 decisions and perturbed
leaf checks, maximum frozen error 8.88e-16. Search-only five-trial medians were
363.37 ms serial and 6.98 ms vectorized. This excludes neural execution and Adam.

tests/test_ppo2_update.py passed 4 cases including sizes 1/2/4/8/16 on 16 short
moves, bounded eviction, ordered spawn workers, two passes with a tail, failed ratio
and OOM before Adam. Vector OOM aborts to the durable checkpoint, no automatic retry.
scripts/verify_ppo2.py /private/tmp/ppo2-baseline-P --batch-size 2 with microbatch 1
(dense) and 2 (two workers, compressed) passed 215 gradient tensors, weights,
moments, step counters, losses and clipping counts at all four updates from P.
Single-move gradients matched exactly. Cache bytes were 2,180,023 dense and 253,849
compressed. Only the optional update callback enters existing training code.

## 4. Scaled collection

tests/test_ppo2_collection.py passed both cases. Reused collect_fast and its
single inference owner unchanged. The interrupted two-worker fixture resumed
without rewriting its committed move, leaked no workers and matched complete
current traces including plies 29 and 30. Production jobs derive solely from
seed, rollout and game ID. A larger 48-endgame CPU check with P is running
in /private/tmp/ppo2-scale48, logs ppo2-scale.log and ppo2-full128.log.

## 5. Launcher and recovery

scripts/check_ppo2_scale.py /private/tmp/ppo2-scale48 matched every trace from
P in 48 short endgames (144 moves). Single trials averaged 11.86 vs 15.80 rows
filled. No inference about full games or GPU speed. The P current/prepared
launcher fixture completed locally. All 5 tests/test_ppo2_run.py cases passed.
Each combination recovered a collection interruption and an interrupted log write
after Adam, preserving the first move and checkpoint. The prepared cases blocked
both accelerated imports. A verified fork ignored the broken successor, preserved
the source and matched the independent continuation including model, moments,
counters, order and RNG. Runtime and checkpoint corruption were rejected.
Use docs/ppo2-runpod.md for the CLI. Next finish preflight, benchmarks, and regression.

## 6. Benchmark, deterministic operations and regression

The larger CPU verification completed. See ppo2-parity.json for all 33,430
decisions and both 128+16 passes. All 215 gradient tensors matched exactly.
The CPU preflight passed and 41 focused tests passed, including all four
same-mode cross-rollout continuations and an injected failure after mutating Adam.
The original suite reported 1,945 passed, one CUDA skip and five legacy Linux
self-play failures on macOS. Temporary tools under /private/tmp/ppo2-macos-tools
resolved three. Two hit Bash 3.2 empty-array handling. No Bash download or system
changes. Per owner direction, defer Linux tests to Runpod. See ppo2-runpod.md.

Ran 20 short trials (five variants, one excluded warmup and three measured).
ppo2-cpu-results.json has all measurements. Timings overlap and other tests
shared this host. Keep current/prepared. CUDA, Linux, paid cost and full-game
benchmarks remain open. No GPU rental, publication or production training.

## 7. Separate inference shape check and handback

At 32 fresh rows, both schedules matched all 48 endgames and all 33,430
decisions passed frozen replay (8.88e-16 maximum). Mean fill 23.43, maximum
28. Stop the local shape sweep here. Results and commands are in ppo2-runpod.md.
The branch is local. The next work is the owner's Runpod phase, beginning with
the pinned Linux test suite and device preflight before production or projections.

## Lightweight benchmark · 12 December 2026

Starting at clean a41cf3d on codex/ppo2-runpod. The local P SHA-256 matches
the pinned value in ppo2-runpod.md. Saved the pre-work SHA-256 list for all
480 files under /private/tmp/ppo2-scale48 to /private/tmp/ppo2-light-before.sha
(list digest c59c0e6859c778c6dba3a03a2d4fd2a2c51df486f7fc55ae2834439636e9af48).
Use the exports at the top of this log. No real collection, paid work,
production training or publication. Next implement collection and sealed input
validation, then sampled updates, verification and reporting, then regression
and the operator guide.

### Light 1 · collection only

Ran scripts/benchmark_ppo2_light.py collect --input /private/tmp/ppo2-light-first
and repeated with --reuse. Six moves, 5.316 seconds. Duplicate collection,
missing input and changed source refused. A fresh scripts/check_ppo2_scale.py
/private/tmp/ppo2-light-scale matched 48 games and 144 moves at 16 rows.
Current vs scaled measured 8.96 vs 10.41 moves/s, mean fill 11.81 vs 15.88,
last 16 completion span 0.225 vs 0.162 s. One fixture trial only. No
standard starts. Seals bind actual source content, so use new fixtures after
code changes. Next implement deterministic sampling and two-pass timing.

### Light 2 · deterministic sampled updates

Added complete-game targets, fixed two-pass index lists, disposable P + Adam
and update_owner timings with cold/warm cache counters. Ran .venv/bin/python
-m pytest -q -p no:cacheprovider tests/test_ppo2_light.py tests/test_ppo2_update.py
(6 passed in 52.29 s). This includes partial groups, two passes, fresh state,
sizes 1–16, eviction and OOM. Next gate the screen with serial evidence, time
the finalists separately, persist each result and generate the report.

### Light 3 · numerical screen, profiling and reporting

Ran the CLI plan, two-endgame collect, replay --fixture-moves 2 --repeats 2
and report on /private/tmp/ppo2-light-smoke-{input,result}. All seven settings
passed both steps against the serial oracle. Frozen error 8.88e-16. Prepared
2.322 s vs compressed-8 2.697 s median. Tiny groups cannot rank real sizes.
The second shuffle happened to repeat its two-element order, so rotate it when
a nontrivial fixture permutation is identical. Added component and memory tables.
The first broad test run exposed missing mock pass timings. Corrected the mock,
then ran tests/test_ppo2_light.py (9 passed in 24.51 s), including interrupted
collection, interrupted screen and report-only reuse. A dry CUDA plan with
--real --repeats 3 declares 42 disposable updates, zero executed by plan.
Next run final six-move P smoke, rerun focused regression, check input hashes
and record evidence and operator commands. Linux and CUDA remain pending.

### Light 4 · local handback

Milestones are 8fe210b (collection), 9e66d24 (sampling) and bc35795 (screen).
For the final documentation commit use git log -1 -- docs/ppo2-light-cpu.md.
All seven earlier commits remain in history. The original full benchmark,
run_ppo2.py, B200 job files and default current/prepared path remain available.
The original search-PPO command and the completed-rollout fork are in
[the guide](ppo2-runpod.md#launch-and-recovery). Earlier runs are revision-bound.
Keep their matching checkout.

Reproduction from the repository root with the exports at the top of this log
and fresh directories (the paths here contain the actual local evidence):

```bash
PY=.venv/bin/python
L=scripts/benchmark_ppo2_light.py
D=/private/tmp/ppo2-light-final
"$PY" -B "$L" plan
"$PY" -B "$L" collect --input "$D-input"
"$PY" -B "$L" replay --input "$D-input" --output "$D-result" --repeats 2
"$PY" -B "$L" report --input "$D-input" --output "$D-result"
"$PY" -B "$L" replay --input "$D-input" --output "$D-result" --repeats 2
"$PY" -B "$L" collect --input "$D-input" --reuse
"$PY" -B "$L" collect --input "$D-scaled" --collector scaled
"$PY" -B "$L" compare --input "$D-input" --other "$D-scaled"
```

All 11 checksummed trial records matched the [raw report](ppo2-light-cpu.json).
The second replay and report ran zero updates. Both fixture schedules matched.
On six moves, prepared 5.606 s and compressed-8 5.386 s median ranges overlap.
[Measured CPU evidence](ppo2-light-cpu.md) includes component timings, cache
sizes and limits. Keep current/prepared. The old and fresh 48-endgame inputs
passed read-only audit and cross-comparison. Sampling 128 of 144 real moves
included 48 games each time. Full target digest in all four pools was
f49085c244d7d98cf149f4160dc5d1e84a5ab9ed6283353842a1d59fcc7814e1.
Checked the cost formula with synthetic numbers only. No GPU estimate.

Verified P and the 480 original files with shasum -a 256 and shasum -a 256 -c
/private/tmp/ppo2-light-before.sha. All 13 new input files matched
/private/tmp/ppo2-light-final-original.sha after replay and reporting. The
list digest was 907c20b97c28ffcca872563d1eca08bdfd2b00dc39ae965895ab52b00f968cfc.
All 49 B200 sbatch scripts and the runbook's 16 shell blocks passed bash -n.

Final regression **97 passed in 582.59 s** on macOS CPU, no skips or failures.

```bash
.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_ppo2_*.py \
  tests/test_prepared_ppo.py tests/test_search_ppo*.py tests/test_ppo_drift.py tests/test_batching_job.py
```

No local benchmark steps remain. Next, only after owner authorization for a
GPU host, follow [the Runpod guide](ppo2-runpod.md#later-gpu-session--environment)
for pinned CUDA setup, preflight, Linux regression (including five historical
macOS self-play failures and the CUDA skip), four fixtures and the 16-row scale
check. The real collection, acceptance, costs and production remain unmeasured.
No infrastructure rental, publication, uploads or production training.
