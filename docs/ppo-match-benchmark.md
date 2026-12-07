# P vs PPO rollout 20 on B200

Run these commands from a separate checkout containing the batched match code. Keep that checkout at the same path for resume. It needs the project's cu128 environment, a writable `runs/matches` directory, and the following inputs at their original relative paths.

- `runs/matches/openings.json` from the frozen validation registry
- `artifacts/p-1m/step-090000.pt`
- `runs/train/ppo-1-beta020-tau30/rollout-0020/trained.json` and the file it names under `training/`

For example, to stage the inputs into a **fresh checkout** from an existing cluster checkout, set `source_checkout` to its absolute path. These commands only read the source checkout. Run `bash runtime/cuda-cu128/setup.sh` if the benchmark checkout needs its own environment.

```sh
mkdir -p runs/matches runs/train artifacts
cp "$source_checkout/runs/matches/openings.json" runs/matches/openings.json
ln -s "$source_checkout/artifacts/p-1m" artifacts/p-1m
ln -s "$source_checkout/runs/train/ppo-1-beta020-tau30" runs/train/ppo-1-beta020-tau30
```

## Benchmark

```sh
sbatch jobs/b200-selfplay/benchmark-ppo-match.sbatch
```

The job freezes a separate 64-pair batched plan. It reads the rollout boundary, hashes the named update and P, and checks the stored checkpoint IDs on load. Each benchmark plan takes the first 12 opening pairs in that plan's frozen order and preserves the original PPO match's seed namespace. Both players use β = 0.20, 128 sequential traversals, no root noise, and a maximum-visit move with smallest-ID tie-break.

Before timing, short games from the first four frozen pairs exercise both colors and both checkpoints. The batched coordinator is interrupted after the first commit and resumes in the same store. The preflight checks all 128 ordered root choices, the full visit vector, and the played move at every decision, confirms the original row survived, and checks that partial batches contained multiple real positions for each checkpoint.

One six-CPU allocation runs the original five-worker baseline followed by the batched runner on the same visible B200 slice. The batched runner starts five CPU processes with 24 game slots in total. Each slot blocks on its own leaf before continuing search. One process owns both models. Requests are grouped by checkpoint SHA and use a fixed forward shape of 16. The owner flushes partial batches when all active slots are waiting or the oldest request reaches 20 ms.

The job prints the JSON comparison and saves it under the Slurm job ID. Substitute the ID printed by `sbatch`.

```sh
cat "runs/matches/ppo-benchmark-bench-${job_id}.json"
```

Each runner has a separate plan, SQLite store, `run.log`, and `benchmark.json`. Played plies exclude opening prefixes. Each clock starts before launching a fresh match process and stops after it exits, including source and input checks, worker/model startup, store publication, final partial batches, and shutdown. Setup, preflight and subsequent cross-run comparisons are outside both clocks.

The report gives played plies/s, total plies, elapsed seconds, games/hour, actual forward-fill histograms and means by SHA, and speedup relative to this baseline. Slice memory is the highest NVML reading at approximately 100 ms intervals for the CUDA-visible device UUID. PyTorch allocator high-water marks are also recorded separately for each model-owning process. If the cluster denies NVML access, the report retains the allocator measurements and records the slice query error.

After timing, the benchmark compares every played move and root visit vector across the two complete schedules. At a difference it saves `first-divergence.json` in the batched match directory with the first differing game, ply, seed, checkpoint and both decisions. It replays that position with singleton inference, a padded reference evaluator, and the isolated optimized owner. The recommendation selects batching only if parity holds and measured played plies/s improves. Resubmitting the benchmark creates new measurement directories using the new job ID.

## Full 64-pair match

For a batched run or resume, submit the following from the same checkout.

```sh
sbatch jobs/b200-selfplay/match-ppo-rollout20-batched.sbatch
```

This runs both legs of all 64 frozen pairs and writes the paired score and interval to `runs/matches/ppo-P-vs-rollout-0020-beta0.2-batched/report.json`. The job resumes missing games using its sealed plan. The original baseline job is `jobs/b200-selfplay/match-ppo-rollout20.sbatch`; an already-started baseline resumes on its original checkout and plan.

## Local regression check

```sh
PYTHONPATH=src:. .venv/bin/python -m pytest -q tests/test_match_campaign.py -k batched_ppo_preflight_and_resume
```

This uses two distinct fixture checkpoints and a 12-pair, 24-game CPU schedule with short rule-draw endings so it can exercise the complete timing and resume paths locally.
