# Fast search-PPO acceptance and launch

The B200 acceptance compares a six-CPU implementation with job 2447's four-CPU reference. Attribute the measured change to **the implementation and two additional CPUs together**. Job 2447 completed 24 standard-start games and 3,429 moves in 35m 13s at 1.623 moves/s (40.9 games/hour). At those game lengths the collection target of 75–100 games/hour corresponds to 2.98–3.97 moves/s.

## Measured local result, December 6

The step-72 CPU correctness run passed with five observed worker processes hosting 5/5/5/5/4 slots and one inference owner. It used the two saved rule-ending FENs across 24 seeds. All 24 complete game traces matched the saved reference under its original metadata. The 72 real moves each had 128 traversals. The first shuffled 16 moves replayed at shape `[16, 64, 128]`.

| CPU correctness measurement | Result |
| --- | ---: |
| Exact root visit vectors in the first minibatch | 16 / 16 |
| Internal decisions checked | 3,679 |
| Maximum absolute ratio error | 8.88 × 10⁻¹⁶ |
| PPO loss, retained and recomputed | −0.0019287984269112722 |
| Outcome loss, retained and recomputed | 0.008823872311040759 |
| Maximum absolute gradient difference, 215 parameter tensors | 0 |
| Mean real rows per 16-row forward | 11.68 |

The real Adam step saved and reloaded successfully. Its frozen export completed the following three-ply handoff game. All 19 fast-path tests passed, including interruption after a journaled move, resumption after the first optimizer step, Adam continuation across two rollouts, board-rule parity and CPU-allocation parsing. The focused search, checkpoint, evaluator and runner regression checks also passed.

The local fixture recorded 138.85 s for collection, 28.01 s for replay, 46.74 s for backward and 81.61 s for the whole minibatch. Other CPU tests ran concurrently. The machine-readable report includes every game digest, worker PID, batch fill and per-move check. [Local CPU acceptance JSON](../../runs/benchmarks/search-ppo-fast-5workers-cpu/acceptance.json)

B200 job 2450 completed the same 24 games and 3,429 moves at 6.361 moves/s. Collection took about 8m 59s, a 3.92× throughput improvement over job 2447. The subsequent timing job measured 13.287 s for the first 16-move update and 0.230 s to publish its checkpoint. At these game lengths the estimated 24-game cycle is 6,360 s (1h 46m), including both PPO passes.

## Submit one B200 acceptance job

Use the cluster checkout containing the pinned CUDA environment, the step-72 checkpoint listed in `jobs/b200/search-ppo-step72.sha256`, and job 2447's `runs/benchmarks/search-ppo-inputs-2447/{comparison.json,collection.json,on/}`.

```sh
cd ~/projects/RL-Chess &&
  git pull --ff-only origin main &&
  sha256sum -c jobs/b200/search-ppo-step72.sha256 &&
  sbatch jobs/b200/accept-search-ppo.sbatch
```

The job requests one task and six CPUs on one node in `gpu-small` under the `student` account. It checks the B200 MIG profile, the CPU request and the allocated CPU count from Slurm. The report records the per-node allocation, CPU affinity and worker PIDs with their slot counts. Five CPU processes host 5/5/5/5/4 game slots. The sixth process owns inference. Each game uses the pinned FP32 model, its original seed, β = 0.35, a new tree per real move, and 128 serial traversals. Shared input and output rows are private to each slot until the owner replies. The maximum wait is 20 ms and partial inference batches use standard-start padding to 16. The buffered reference command remains in `jobs/b200/benchmark-search-ppo-inputs.sbatch`.

After the job exits, replace `JOBID` with the number printed by `sbatch`.

```sh
sacct -j JOBID --format=JobID,State,Elapsed,AllocCPUS,ExitCode
cat runs/benchmarks/search-ppo-fast-JOBID/acceptance.json
```

`throughput_comparison` gives the combined speedup and percentage change relative to 1.623 moves/s. `collection` includes elapsed seconds, moves/s, games/hour, the fill histogram and mean real positions per forward. The collection interval covers worker startup through shutdown. Model load and warm-up have an additional inclusive timer. The v1 journal digest includes the queue topology and runtime. For each game the job reports its native journal digest and the digest of its new ordered move records under the reference metadata. It checks all game IDs, seeds, outcomes and trace content, including recorded log probabilities. A mismatch identifies the game, first differing zero-based ply, differing fields and first differing traversal where applicable.

`frozen_replay` records every move's traversal count, reconstructed root vector agreement, forward shape, decision count and largest ratio error. The first 16 shuffled moves must pass all 4,717 likelihood checks at absolute tolerance `1e-6`. `update` measures that same minibatch through an actual Adam step. Replay and backward use CUDA events. The whole-minibatch timer includes diagnostics, gradient checks and Adam. Checkpoint publication and peak allocated GPU bytes are reported separately. The job reloads model and optimizer, checks weight tensors and Adam progress, then completes a short rule-ending game using the updated checkpoint. This disposable handoff uses the engineering weights.

## Diagnose a trace digest mismatch

To inspect job 2450's recorded games against job 2447, run `sbatch jobs/b200/audit-search-ppo.sbatch`. The script defaults to collection 2450 so the cluster wrapper needs only the script path. The job reads the original journals, verifies their hashes, and compares the played moves, outcomes, root values, visit counts, ordered decisions, expansion flags and terminal reasons exactly. For structurally identical moves it counts every conditional probability difference and records the largest absolute ratio deviation. When those other fields match across all games, it also runs the production trainer's frozen first-minibatch check on the fast collector's own traces, at the original `1e-6` ratio tolerance.

The audit writes `runs/benchmarks/search-ppo-audit-JOBID/audit.json` and prints its summary to `slurm-ppo-audit-JOBID.out`. It performs no collection or optimizer step. The original acceptance report retains its exact-digest result.

Job 2455 found identical game and search structure across 998,298 decisions. The two collectors' stored probabilities exceeded the ratio tolerance at 171 decisions. Frozen replay of the fast collector's first minibatch had maximum ratio error `7.62e-7` across 4,717 decisions.

Run `sbatch jobs/b200/replay-search-ppo-outliers.sbatch` to test those 171 decisions directly. At the frozen step-72 weights, this job replays every decision on each affected ply using the trainer's padded batch-16 path. It compares each reconstructed conditional probability with both collectors' saved values and prints the counts and maxima. If every decision on those plies matches the fast collector at `1e-6`, it runs the existing first-minibatch check, disposable Adam update, reload and short handoff fixture, and projects the two-pass budget using job 2450's recorded collection time. Results go to `runs/benchmarks/search-ppo-outliers-JOBID/audit.json` and `slurm-ppo-outliers-JOBID.out`. The report keeps the cross-collector comparison and the fast trainer replay results separate.

## Measure training time on the saved games

Job 2457 replayed all 72 affected plies at the frozen weights. Across 23,790 decisions on those plies, all 171 previously flagged decisions exceeded the fast collector's `1e-6` ratio tolerance. The largest deviation was `4.395e-6`. The reference collector matched replay within `1.78e-15`. Job 2457 exited before its optimizer step.

From the cluster checkout, submit `sbatch jobs/b200/time-search-ppo.sbatch` to time one disposable production Adam step on job 2450's saved first minibatch. Job 2455 already checked this minibatch at the training tolerance. The timing job reads the saved journals and writes its checkpoint under `runs/benchmarks/search-ppo-time-JOBID/training/`. It prints the timings and budget to `slurm-ppo-time-JOBID.out` and saves them in `runs/benchmarks/search-ppo-time-JOBID/timing.json`. The separate acceptance report records collector parity.

## Set the training volume

For the reference lengths, each PPO pass takes 215 optimizer steps, including its smaller final minibatch. The projection charges 430 steps, using the measured batch-16 update and checkpoint-publication times. It includes collection, reopening the games and preparing the pooled training batch. It prices the two partial minibatches as full batches. One timed minibatch supplies the estimate, so game lengths and replay depths in later P rollouts will affect realized cost. The 17.15 s historical measurement used eight leaves per forward.

Use `budget.estimated_cycle_seconds` for one 24-game collection and both training passes. For a budget of H GPU-hours, train `24 × floor(3600 × H / estimated_cycle_seconds)` games in complete rollouts. The measured minibatch projects 312 games in 24 GPU-hours. The first production rollout supplies the actual cycle time from P.

## Launch PPO-1

To run just the saved-position check, submit `sbatch jobs/b200/check-search-ppo.sbatch` from the updated cluster checkout. This job exits after writing the check report. Its log is `slurm-ppo-check-JOBID.out`.

From the staged cluster repository, submit the saved-position check and the first production rollout together.

```sh
git pull --ff-only origin main && sbatch jobs/b200/first-search-ppo.sbatch
```

The check reads job 2457's `audit.json` and the saved reference journals from job 2447. It rebuilds the worst promotion with both settings of the promotion projection's parameter flag and records both log probabilities. It repeats the original searches on all 72 affected plies using the current inference owner, checks the sampled paths against the reference and checks the new probabilities with the frozen trainer at `1e-6`. Both jobs save the report in `runs/benchmarks/search-ppo-promotion-JOBID/check.json`. The combined job starts training only if the check passes.

Training uses `runs/train/ppo-1`, checks P at `artifacts/p-1m/step-090000.pt`, and initializes fresh Adam state for rollout 1. It collects 24 games and trains two passes. `slurm-ppo-first-JOBID.out` reports progress. On completion `runs/train/ppo-1/rollout-0001/trained.json` records the checkpoint and the measured collection, training and total seconds. On resubmission the trainer resumes from its journals, labels timing for a partial rollout, and skips a completed rollout. Later rollouts freeze the latest PPO-1 weights and continue Adam. R1-mix is the frozen match opponent.

## Reproduce local correctness

From the Mac checkout, with the saved December 5 CPU fixture and the pinned step-72 checkpoint present, run the following into a fresh benchmark directory.

```sh
PYTHONPATH=src:. .venv/bin/python -m pytest -q tests/test_search_ppo_fast.py
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python \
  scripts/benchmark_search_ppo_fast.py --cpu-fixture \
  --output runs/benchmarks/search-ppo-fast-cpu-repeat
```

## Compare training replay on completed rollout 1

From the B200 checkout with the benchmark changes applied, submit one job.

```sh
cd ~/projects/RL-Chess && sbatch jobs/b200/benchmark-rollout-replay.sbatch
```

The result is `runs/benchmarks/rollout-0001-replay-JOBID/comparison.json`. The job verifies the frozen P checkpoint, the completed rollout boundary, all 24 game journals, pooled GAE targets, and the saved minibatch orders. It opens the final checkpoint and checks the restored Adam state at step 338. The job reads existing checkpoints and performs disposable updates in memory. Its only result file is the JSON report, written incrementally in a fresh directory.

The comparison covers three replay modes.

| Mode | Training work |
| --- | --- |
| `reference` | Current production trainer, including the single-position outcome forward. |
| `prepared` | Encode each expanded position once. Keep losslessly compressed FP32 inputs, sorted legal IDs, selected edges, historical counts and terminal values in host memory. Rebuild legal masks and gather legal priors using the known IDs at the recorded batch shape. |
| `prepared-root` | Run prepared replay and use its differentiable root logits for outcome supervision. This replaces the separate single-position forward and backward with the root row of the padded search batch. |

Every replay evaluates the current network and computes PUCT probabilities and value sums in traversal order. Each backup remains connected to its leaf's current value. Production caches are indexed by move in the pooled batch, populated on first use and released on the last pass. A resumed process can rebuild its remaining entries from the journals.

### Read the comparison

- **Profile.** Three saved moves span low, median and high decision counts in the sample. The synchronized diagnostic separates board reconstruction, features and masks including transfer, network forward, recovery of legal IDs on the host, conditional PUCT, backups and residual work. The timed updates run separately with the trainer's normal timing instrumentation.
- **Correctness.** Every timed move, plus a selected promotion if available, gets frozen and updated ratio checks against reference replay. Frozen checks enforce the absolute `1e-6` bound. Updated checks use reference ratios at the same weights. A complete minibatch from each pass compares mean actor and outcome losses, all parameter gradients, updated parameters, Adam moments and step counters at the repository tolerances. All timed batches also compare losses. The report records failures for each candidate independently.
- **Measured work.** For each pass the job takes four full 16-move updates and the original two-move final update. Each variant starts at the actual preceding checkpoint, or P with fresh Adam for update 1. The job rotates variant order. The ten updates cover 132 move occurrences per variant. Per-update wall time includes diagnostics, backward and Adam. Checkpoint loading, correctness comparisons and checkpoint publication sit outside this interval. The measured sample total charges preparation once per distinct sampled move. The cache section also measures preparation for all 2,690 moves in first-pass shuffle order, cache object and buffer size, process peak RSS and the corresponding dense FP32 feature size.
- **Projected rollout.** The report applies the paired full-minibatch time difference to 168 full updates in each pass, uses the measured final partial update from each pass, and subtracts the measured full-cache preparation cost once. Collection, checkpoint writes and the other historical overheads keep their rollout-1 costs. The baseline comes from the completed boundary on a fresh run, or the recorded 76m 58s cycle if the boundary covers a resumed invocation. The fastest eligible projection determines `recommended_mode`. If both candidates fail correctness or project a slowdown, it returns `reference`.

### Continue PPO-1

For rollout 2 use the mode named in the B200 result. For example, a winning `prepared-root` result uses the following command.

```sh
cd ~/projects/RL-Chess && sbatch jobs/b200/train-search-ppo.sbatch 2 prepared-root
```

Using `2` alone selects reference replay. The driver reopens `runs/train/ppo-1`, verifies `rollout-0001/trained.json` and its checkpoint digest, and collects rollout 2 at the weights from `rollout-0001/training/update-000338.pt`. The trainer restores that checkpoint's Adam moments and step counters. The first rollout-2 update is local file `rollout-0002/training/update-000001.pt` with cumulative Adam step 339.

The local counterpart uses `--cpu-fixture` and the existing 72-move step-72 journals. Its two timed 16-move batches use the first minibatch of each fixture permutation. The fixture provides one saved update, so the second batch starts at that update. The CPU report covers fixture correctness and timing. Rollout-1 estimates require the B200 job.

On the Mac, the two 16-move fixture updates took **15.19 s** with reference replay, **14.78 s** with prepared replay and **12.26 s** with prepared replay plus root WDL reuse. Both candidates include 0.158 s of preparation for the 25 distinct sampled moves. The combined change saved 2.93 s (19.3%) on this workload. Preparing all 72 fixture moves took 0.452 s. The host cache occupied at most 4.07 MiB, compared with 43.81 MiB for dense FP32 features alone.

Frozen and updated replay each matched all 5,964 reference ratios. The maximum frozen deviation from one was 8.88e-16 and the maximum updated deviation was 0.0874. Both loss comparisons passed. Prepared replay alone matched the reference gradients and Adam update exactly. Across both checked minibatches, root WDL reuse had maximum absolute differences of 1.31e-8 across 215 gradient tensors and 1.20e-7 across updated parameter tensors. All 645 Adam-state tensors passed the repository tolerances. [Local CPU comparison](../../runs/benchmarks/rollout-0001-replay-cpu-verified/comparison.json)
