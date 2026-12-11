# Training stochastic MCTS with PPO

**Train PPO-1 from the supervised P checkpoint and play it against the frozen round-one winner, R1-mix.** Both models start from the same P weights. The primary match asks which trained checkpoint plays stronger chess with the same stochastic search and 128 traversals per move.

| Role in the main experiment | Checkpoint | SHA-256 |
| --- | --- | --- |
| P, initial weights for PPO-1 | `artifacts/p-1m/step-090000.pt` | `cf7442ee28969d7d93f5ab37a4829400f2c73efb319b6b08a1717d7adfe26dd2` |
| R1-mix, frozen match opponent | `runs/train/r1-mix/update-002303.pt` | `32045b10679e0b98a5a1dbbc08d05024b695c2efc0df16d565a3df13ffc3fbf2` |

The CPU milestones and B200 benchmarks below used the R1-mix pilot lineage. Their saved traces and checkpoints serve as engineering fixtures. The fresh launch starts from P's weights with a fresh PPO optimizer in `runs/train/ppo-1-beta020-tau30`. From the B200 repository root, submit it with `sbatch jobs/b200/ppo-fresh.sbatch`.

## Inspect drift in the 20 completed rollouts

Pull the latest main branch in the checkout holding the run. Inside an existing compute allocation, run the following command. It reads only JSON and needs only the Python standard library.

```bash
.venv-cuda-cu128/bin/python scripts/diagnose_ppo_drift.py
```

For a separate Slurm job, submit `sbatch jobs/b200/diagnose-ppo-drift.sbatch`. The B200 `gpu-small` partition reserves a GPU slice even though the analysis uses only CPU. Read `slurm-ppo-drift-JOBID.out` for the tables and `runs/ppo-drift-JOBID.json` for each rollout's quarters. The job never starts training or loads weights.

For offline analysis, copy `rollouts.json` and each rollout's `trained.json`, `training/training.json`, `training/targets.json` and `training/update-*.json`, preserving paths. Run `python3 scripts/diagnose_ppo_drift.py --directory PATH --rollouts 20 --output drift.json`. The output path must be new. The analyzer checks record hashes, recorded checkpoint lineage, cumulative optimizer steps and complete move coverage in both passes.

Read the first pass from Q1 to Q4, then compare Q4 with the second pass. Each quarter spans roughly a fourth of the updates in that pass. A rising fraction of changed terms already in pass one points to drift before the moves are reused. A rise concentrated in pass two would make a one-pass comparison useful. Check how often the trend holds across rollouts, since longer games carry more weight in the pooled statistics.

- Ratios compare the current and collection probabilities of recorded **search decisions**. The first minibatch is evaluated before any update in that rollout. Its maximum absolute deviation must be at most `1e-6`.
- Mean absolute deviation, outside fraction and changed fraction each weight decisions equally. Outside counts both tails beyond the configured clip band. Changed counts only the upper tail for positive advantages and the lower tail for negative advantages. Both fractions use all decisions as the denominator.
- PPO and win/draw/loss (WDL) losses weight real moves equally. The fixed advantage distribution counts each move once. A lower WDL loss on reused moves shows better training fit. These logs alone cannot establish policy KL, gradient variance or playing strength.

## Combined optimization work before PPO-1

Job 2447 established the buffered FP32 batch-16 collector as the reference at 1.623 real moves/s. The trainer already replays queued games at their recorded batch shape. The following changes form one implementation for the main experiment.

| Area | Planned work |
| --- | --- |
| Board handling | Let search hand off an owned leaf without copying and replaying its move history again at the queue. Generate the terminal result and legal moves once per leaf and reuse them for encoding and expansion. Keep public input validation. Add incremental eight-position features and repetition tracking if they can reproduce the reference encoder and draw rules without a tree rewrite. |
| Collection | Request six Slurm CPUs for collection and training. Five CPU search processes host 5/5/5/5/4 active games and feed one GPU inference owner. Keep each game's 128 traversals serial. Reuse inference output buffers once consumers own their results, consolidate device checks, and cache expanded relative-attention tensors for the lifetime of each frozen model. |
| PPO replay and training | Connect the GPU collector and trainer through the normal training entry point. Retain replay activations when they fit GPU memory and aggregate diagnostics to reduce per-move synchronization. Keep replay inputs alive through backward and recompute differentiable priors and values at the current weights, including gradients through chronological backups. |

Check feature bytes, legal moves, and terminal outcomes against the reference on fixed histories, including repetitions. On saved moves, check the 128 traversal counts, root visit vectors, same-weight ratios within `1e-6`, and agreement of losses and gradients with reference replay. Run one combined B200 benchmark on job 2447's 24 games and seeds. Compare the six-CPU result against the four-CPU reference at 1.623 moves/s and attribute the difference to the implementation and two additional CPUs together. Measure complete-game collection and a representative trainer minibatch through replay, backward and the optimizer step. Verify that the saved checkpoint reloads for the next rollout. Use the estimated time for collection and both training passes to set the PPO-1 budget.

The six-CPU acceptance command, local results and PPO-1 launch instructions are in the [fast pipeline benchmark report](search-ppo-fast-benchmark.md).

## How to select each path

| Task | Existing path | Planned PPO path |
| --- | --- | --- |
| Train | The current supervised, mixed, and round-training commands keep their existing configurations and defaults. | Add a dedicated `scripts/train_search_ppo.py` entry point with its own run directory. |
| Play or evaluate | Existing match and UCI configurations select the current search and their pinned checkpoints. | Select stochastic PUCT explicitly in the player configuration, alongside a separately specified checkpoint and search seed. |
| Reproduce a run | Existing games, replay datasets, model checkpoints, and match records retain their readers. | Save versioned search traces and PPO resume state under the new run. Export model weights that the common inference loader can read. |

Search mode and checkpoint are independent settings. This lets the original and trained weights play under identical stochastic search. It also lets someone load the new weights with the original search. A configuration that omits the new search setting keeps its current behavior. Selecting a candidate for a match is separate from updating any bot configuration.

## Learning rule

**PPO fine-tuning uses 100% fresh self-play and 0% Stockfish examples or labels.** Collect PPO-1's first rollout with frozen P. For each subsequent rollout, freeze the latest PPO-1 weights and use that snapshot to play both White and Black. Both colors supply training examples for one shared network. The 75% self-play / 25% Stockfish recipe belongs to the existing mixed trainer. The PPO command must run with the Stockfish executable, label files and historical replay datasets absent.

- Start each move with a fresh tree. Pre-expand the root, then run exactly 128 serial traversals in training and fixed-budget evaluation. At every visited node sample a legal edge from `softmax(PUCT score / β)`. Preserve the engine's `sqrt(max(1, parent_visits))` convention, backed-up value perspective, and first-play value. For fresh PPO-1 self-play, use β = 0.20 at the root and every deeper node throughout the game, with zero root noise.
- After search, use τ = 1 to sample in proportion to root visits while fewer than 30 plies have been played, counting any opening moves. Black’s 15th move is the last sample. From White’s 16th move onward, use τ = 0 and play the most-visited move, breaking ties by lowest move ID. The fast run manifest and each game’s collection settings record β and the played-move schedule and are checked on resume.
- Collect complete games with weights fixed. For every White and Black move, keep the board history, played move, full ordered search trace, expansion events, visit counts, old conditional log probabilities and pre-search root value. Apply the existing terminal rules. Only completed games contribute to either loss. If collection stops midgame, save the game and finish it with its original frozen snapshot. Apply the zero terminal bootstrap only when the game actually ends.

### What gets an advantage

Compute **one GAE advantage per real move**, for both colors. Before shuffling, work backward through White's turns and Black's turns separately within each game. Each transition runs from that player's turn through the opponent's reply, if any, to the same player's next turn or the end of the game.

Use the frozen pre-search value `V = P(win) − P(loss)` from the side to move. Intermediate rewards are zero. The last transition for each color gets its own final result (win +1, draw 0, loss −1), even if the game ends on the opponent's move. With γ = 1 and λ = 0.95, compute `δ = reward + V_next − V` and `A = δ + 0.95 × A_next`. At termination set `V_next = A_next = 0`. Keep these advantages fixed for both training passes.

### PPO minibatches

- Clip PPO **per sampled internal decision**. For each recorded edge, compute `r = exp(current_log_prob − old_log_prob)` and maximize `min(r × A, clip(r, 1 − ε, 1 + ε) × A)`. Every sampled edge across that real move's 128 traversals receives the same move advantage, including edges at simulated opponent nodes. For a minibatch of `B` real moves, sum the clipped terms over every sampled edge and minimize the negative sum divided by `128 × B`. The denominator stays the same for a given number of moves regardless of traversal depth. Average the root win/draw/loss cross-entropy over those same `B` moves. Use the actual move count for a smaller final minibatch. The played move contributes no additional ratio conditional on the trace.
- Pool the real moves from both colors and every game in the current rollout batch. Shuffle this pool for each of two passes and split it into minibatches. Keep each move's advantage, outcome target, old log probabilities and entire search trace together. Each move appears once per pass. Recompute priors, leaf values and chronological backups at current weights, then take one optimizer step per minibatch. Freeze the updated network to collect the next batch.

### Policy and value targets

Minimize `L = L_PPO_search + c_v × L_WDL_outcome`. Here `c_v` weights two signals from the same self-play games. The policy head's only training signal comes from the clipped PPO search objective through the move priors. The value head receives that same PPO gradient wherever a backed-up leaf value affects a later search choice. The shared transformer receives gradients from both losses.

Use one direct critic loss. At each real move in a completed game, recompute the root's WDL prediction at current weights and train it against the observed result from the player's perspective using cross-entropy. If White wins, White's positions get the win class and Black's positions get the loss class. A draw gives both colors the draw class. Reuse `soft_wdl_cross_entropy` with one-hot targets in the project's win, draw, loss order. Hypothetical leaves and unfinished games have no outcome label. GAE weights the PPO objective and the actual result supplies the critic target. [WDL loss](../../src/chess_rl/training/losses.py)

## Integration points

1. **Search.** Reuse board history, legal masks, move IDs, score conventions, sign flips and root counting. Keep the current deterministic selector as the default. The stochastic selector supports seeded sampling for play and forced-choice replay for training. Use `model.eval()` with dropout disabled for collection, replay, and the current root WDL prediction. Disable gradient recording during collection. During replay, keep gradients through current priors, leaf values, and chronological backups. Enable gradients for the current root WDL loss as well. Treat the recorded log probabilities, pre-search values, advantages, and outcome targets as constants. Keep autograd and trace storage out of ordinary inference. The current evaluator converts tensors to NumPy and the current backup uses Python floats. Use the underlying network tensors for PPO replay so an earlier leaf value can affect a later decision. [PUCT](../../src/chess_rl/search/puct.py) · [Evaluator](../../src/chess_rl/search/real_evaluator.py) · [Runner](../../src/chess_rl/search/runner.py)
2. **Checkpoints and recovery.** Record the starting checkpoint hash and resolved search/training settings. Publish PPO progress with the trace batch identity, collection checkpoint, optimizer, RNGs, pass and minibatch cursor. Save each pass’s shuffled move order, or save its shuffle seed and the immutable batch order that reproduces it. Restore that permutation before applying the minibatch cursor. On resume, keep the original behavior probabilities and advantages for the pending batch. Make progress and model state recover together so an interruption cannot apply a minibatch twice. Use explicit schema dispatch for any new checkpoint format. [Checkpoint loader](../../src/chess_rl/training/checkpoints.py)
3. **Play and evaluation.** Implement the stochastic match player through the existing seeded player interface. Route an explicitly selected stochastic UCI configuration through the same selection logic, preserving the engine's clock, stop and legal-move fallback behavior. Record actual completed traversals in timed play. [Match players](../../src/chess_rl/evaluation/players.py) · [UCI engine](../../src/chess_rl/uci.py)

## Build order

1. Record and replay one move through the search API using the actual R1-mix weights. Check the node counts, PPO ratios and gradients into both heads.
2. Connect one completed game to the trainer. Before model evaluation or an optimizer step, replay must require exactly 128 recorded traversals and 128 total root visits per move, including when a truncated trace has internally consistent counts. Keep the per-move PPO divisor fixed at 128. Compute advantages separately for White and Black, apply the PPO and root WDL outcome losses, save the updated checkpoint, and load it through the normal inference entry point.
3. Set the main run budget from the collection and replay benchmark. Train PPO-1 from P on fresh batches and evaluate it against frozen R1-mix under the same search settings.

## Reproduce the one-game CPU check

Run from the Mac checkout. A new run directory starts one game from the standard initial position. Reusing the directory resumes at the last saved move or optimizer step and verifies the frozen trace batch and settings.

```sh
.venv/bin/python scripts/train_search_ppo.py \
  --checkpoint runs/train/r1-mix/update-002303.pt \
  --checkpoint-sha256 32045b10679e0b98a5a1dbbc08d05024b695c2efc0df16d565a3df13ffc3fbf2 \
  --directory runs/train/search-ppo-m2 --seed 2303 --beta 0.35 \
  --batch-size 16 --leaf-batch-size 8 --learning-rate 1e-5
```

The first minibatch replays each network input individually and checks every ratio against 1 with absolute tolerance `1e-6` before updating. Later minibatches evaluate up to eight recorded positions together. Every replay processes choices and backups in trace order. The run saves the per-color advantages in `targets.json`, both losses and move indices beside each checkpoint, and the inference reload check in `verification.json`.

In the verified run, Black played `31...Qc2#`. The 62 real moves contained 7,936 traversals and 18,596 sampled decisions. The first update's 4,939 ratios differed from 1 by at most `8.88e-16`. Each pass used minibatches of 16, 16, 16 and 14 moves. The final `update-000008.pt` had SHA-256 `537f88d15e3437e61638977c28571a137ac2556b4d9c6ae6325db88ec18d0968`. Every reloaded model tensor matched the trained model exactly.

## Acceptance before the strength run

- Run a completed-game PPO smoke update using just a starting checkpoint and fresh self-play. Check that turns for each color get their own terminal reward, including when the opponent ends the game, and that draws get a draw target for both. Check that shuffling keeps each move's trace and fixed advantage together across both passes. Log the PPO and outcome losses separately and verify that the two sources of value-head gradients can be observed independently.
- Replay a fixed trace at collection weights. Require identical counts, matching log probabilities, and unit PPO ratios within numerical tolerance. On a tiny tree with one real move followed by a known terminal reward, enumerate the expected return and check its gradient against the initial PPO actor gradient for both heads, accounting for the fixed search-budget scale. Deliberately detaching the value backup must make that test fail. Check λ = 1 on a completed game as an arithmetic test for GAE.
- Exercise existing training, replay, checkpoint, match and UCI entry points. Compare the original search's move and visit vector on fixed positions before and after integration. Load old and new model exports, run both search modes with each, and compare an interrupted PPO update with uninterrupted execution on a fixed fixture.
- Use a short run of this same implementation to set β, ε, learning rate, batch size and training budget before the main run. Record replay cost, peak memory, conditional policy drift, fraction of ratios clipped and root visit distributions. Small changes to individual decisions can accumulate over a whole search.
- Play PPO-1 against frozen R1-mix with identical stochastic search settings and 128 traversals per move. Predeclare held-out openings and search seeds, play each opening with colors reversed, and report wins, draws, losses, score and uncertainty by opening pair. Record training data and compute for each recipe when interpreting the head-to-head result.

## Reproduce the bounded milestone 3A CPU pilot

From the main checkout, run the following command into a new ignored run directory. Reusing the directory checks the frozen manifests and resumes at durable move or optimizer-step boundaries.

```sh
.venv/bin/python -u scripts/train_search_ppo.py --pilot \
  --checkpoint runs/train/r1-mix/update-002303.pt \
  --checkpoint-sha256 32045b10679e0b98a5a1dbbc08d05024b695c2efc0df16d565a3df13ffc3fbf2 \
  --directory runs/train/search-ppo-m3a --seed 2303 --beta 0.35 \
  --batch-size 16 --leaf-batch-size 8 --learning-rate 1e-5 --workers 4 --threads 1
```

Each worker hashes and loads its game's frozen checkpoint before collecting from the standard position. Within a batch, the stable pool index follows game ID and then ply. Each game gets its own per-color GAE calculation. The first minibatch retains the single-position same-weight likelihood check. The pooled trainer shares the one-game optimizer-step and recovery code.

The batch manifests bind game IDs, seeds, completed trace hashes and collection weights. In `pooled-update/`, the target table maps pool indices to trace files by game ID and zero-based ply. Each checkpoint stores the Adam state, exact pass permutation and cursor. Each step log gives the move indices actually applied. At the stopping point, `boundary.json` identifies the completed second batch and its collector checkpoint with the saved Adam moments. The second batch's update cursor is zero.

`verification.json` includes timing, losses and ratio diagnostics. Losses are averaged over real moves, including the smaller tail in each pass. Ratio diagnostics count sampled internal decisions. A high ratio changes the clipped objective for a positive advantage, and a low ratio changes it for a negative advantage. Collection wall time includes worker startup, result transfer and shutdown. Replay measures forced trace replay, while backward includes activation recomputation. Other training wall time includes root outcome forwards, gradient checks, Adam and checkpoint publication. Phase wall times include downtime if a run is interrupted. RSS uses process lifetime high-water marks from `getrusage`, reported separately for the coordinator/trainer and the largest worker.


### Milestone 3A measurements

Pilot source `3c76d3b` ran on the reviewed baseline `c30914f`. The eight standard-position games are listed in stable game-ID order. Lengths count individual White or Black moves.

| Game index | Batch 1 plies and outcome | Batch 2 plies and outcome |
| --- | --- | --- |
| 01 | 226, draw by insufficient material | 291, draw by insufficient material |
| 02 | 124, Black checkmated White | 104, Black checkmated White |
| 03 | 75, White checkmated Black | 163, White checkmated Black |
| 04 | 149, White checkmated Black | 58, Black checkmated White |

| Collection measurement | Batch 1 | Batch 2 |
| --- | ---: | ---: |
| Real moves | 574 | 616 |
| Wall seconds | 1,826.65 | 1,660.36 |
| Games/hour | 7.88 | 8.67 |
| Real moves/second | 0.314 | 0.371 |
| Mean share of visits to the most-visited root move | 25.22% | 25.15% |
| Median share | 21.09% | 20.31% |
| Largest collection worker peak RSS | 393.8 MiB | 329.6 MiB |

Four collection workers each used one Torch intra-op and one inter-op thread. The single training process used the same thread settings. All 1,190 moves had 128 traversals and 128 root visits. The recorded first edge of every traversal reproduced the full root visit vector. Both training permutations covered all 574 game/ply pairs exactly once. The 72 Adam steps included 70 minibatches of 16 and two of 14. Every one of the 215 parameter states in Adam reached step 72.

| Training diagnostic | Pass 1 | Pass 2 | Both |
| --- | ---: | ---: | ---: |
| PPO loss per real move | −0.002116 | 0.027065 | 0.012475 |
| Outcome cross-entropy per real move | 1.022405 | 0.672903 | 0.847654 |
| Mean absolute ratio deviation from 1 | 0.08583 | 0.17914 | 0.13249 |
| Internal ratios outside [0.8, 1.2] | 11.94% | 28.01% | 19.97% |
| Decisions where clipping changed the objective | 6.05% | 14.43% | 10.24% |

The first minibatch's 4,958 same-weight decisions had maximum ratio error `8.88e-16`. Across 348,518 internal decision evaluations, ratios ranged from 0.11638 to 27.37793. Exactly 69,613 were outside the band and clipping changed 35,685 terms.

Forced replay took 1,560.74 seconds and backward took 2,899.64 seconds. Elapsed training time was 5,565.78 seconds, including about 17 minutes of Mac sleep recorded during step 26. Training peak process RSS was 2.07 GiB. The coordinator's lifetime peak was 403.9 MiB after batch 1 and included training by the end of batch 2. RSS figures are per-process high-water marks.

All four batch-2 collectors verified the SHA-256 of `pooled-update/update-000072.pt`, `4b56c6a258ba523f1b877a59222ccb7d2139c5c2d9baaf57be8e91f73d8976e7`. Its inference reload matched every trained tensor. Batch 2 identity `9ebfcd7ee630a1b2e3002b58a5ee043157045300c714afd36ccd017170cc8b7a` has update cursor zero. The run directory holds the per-game manifests, exact pass orders, phase measurements, and recovery checkpoint.

The recovery fixture initially exposed a serialization difference in restored Adam metadata. Restoring the original sharing of Adam's dictionary keys made uninterrupted and resumed checkpoints byte-identical. On the two-game fixture the model, Adam state, move order and following batch identity matched. All 340 focused search-PPO, checkpoint, evaluator, PUCT and search-runner tests passed. The original one-game command reopened the milestone 2 checkpoint with its published SHA-256. Reopening the completed pilot with the recovery fix returned the same boundary and checkpoint hash.

For the first B200 pilot, keep the search budget fixed and batch inference requests across independent games. Record realized inference batch sizes and real moves/second alongside games/hour, since lengths ranged from 58 to 291 plies. Time a replay and backward sample separately on that hardware before choosing a training budget. Backward consumed 65% of the combined CPU replay and backward time. Repeat the same-weight ratio check on the GPU execution path.

## Milestone 3B saved-trace benchmark

This experiment uses 3A's first pooled update. The benchmark verifies the SHA-256 of the original R1-mix weights and a pinned digest of the 16 pool indices, target rows and trace contents in update order. The workload contains 4,958 decisions across four games. Every move has 128 traversals and 128 root visits.

From the repository root, run the CPU smoke check into a fresh directory.

```sh
.venv/bin/python -u scripts/benchmark_search_ppo_replay.py --device cpu \
  --output runs/benchmarks/search-ppo-m3b-cpu-check
```

The CPU run first replays every move one leaf at a time, compares each complete root visit vector with its recording, and requires the maximum absolute ratio error to be at most `1e-6`. This phase writes `cpu-parity.json`. Both the CPU and GPU comparisons then call the production minibatch update with up to eight leaves per forward. Each invocation starts at the pinned weights with a fresh, empty Adam optimizer, learning rate `1e-5`, PPO clip `0.2` and outcome weight `1`. The model runs in eval mode with FP32 weights and the production float64 PUCT calculations.

Each variant warms up on the entire minibatch. During these disposable updates the benchmark captures every accumulated parameter gradient immediately before Adam steps. It checks both loss components and every gradient element with `atol=1e-6`, `rtol=1e-5` against the recomputation variant. Gradient capture, host copies and comparisons finish before measurement. Each timed pair checks both losses again and alternates which variant goes first across repeats.

On the local CPU, all 16 visit vectors matched and the maximum single-position ratio error was `8.88e-16`. At eight leaves per forward, both variants produced PPO loss `-0.23774164009127835` and outcome loss `1.3603485342173371`. The maximum absolute difference across all 215 parameter gradient tensors was zero.

Forced-replay time covers the production replay call, including ordered search decisions and root-count validation. Backward time covers the 16 backward calls, including any activation recomputation. The whole-update clock also covers the root outcome forwards, diagnostics, gradient checks, one Adam step and gradient clearing. CUDA synchronizes at the start and end of each interval. Peak allocated bytes include live model, activation, gradient and optimizer tensors, with the CUDA peak counter reset immediately before each update. Model loading, optimizer construction and JSON I/O occur outside measurement.

### Stage and run on the B200

Use this checkout's source and Slurm job with the project's pinned `.venv-cuda-cu128` environment. Stage these inputs under the same paths relative to the repository root.

- `runs/train/r1-mix/update-002303.pt` with SHA-256 `32045b10679e0b98a5a1dbbc08d05024b695c2efc0df16d565a3df13ffc3fbf2`
- `runs/train/search-ppo-m3a/pooled-update/update-000001.json` and `targets.json` from the same directory
- `runs/train/search-ppo-m3a/batch-01/`. For a minimal transfer, only the 16 move files listed in the CPU run's `inputs.json` are required from this directory.

Submit from the staged repository root.

```sh
sbatch jobs/b200/benchmark-search-ppo-replay.sbatch
```

The job runs three measured pairs. Under `runs/benchmarks/search-ppo-m3b-b200-<job-id>/`, `inputs.json` records the workload and runtime, `warmup-parity.json` records the numerical checks, and `pair-*.json` records each measurement and both losses. `comparison.json` reports per-variant medians and retained minus recomputed differences. Negative seconds mean retention saved time. Positive bytes mean retention used more GPU memory.

## Fresh PPO collection on the B200

Stage the frozen 3A checkpoint at `runs/train/search-ppo-m3a/pooled-update/update-000072.pt` relative to the cluster checkout. Its SHA-256 is `4b56c6a258ba523f1b877a59222ccb7d2139c5c2d9baaf57be8e91f73d8976e7`. From the repository root on the login node, pull the source, verify those bytes, and submit the comparison.

```sh
git pull --ff-only origin main && sha256sum -c jobs/b200/search-ppo-step72.sha256 && sbatch jobs/b200/benchmark-search-ppo-collection.sbatch
```

The job uses the policy-assigned device in `gpu-small`, the `student` account, four allocated CPUs, and the pinned `.venv-cuda-cu128`. Each mode uses one model-owning thread, 24 independent game threads and one Torch intra-op and inter-op thread. The benchmark freezes the same 24 game IDs, per-game seeds and standard starting FEN in `inputs.json` before play. Each game uses β = 0.35, runs its own 128 serial traversals per move and plays to chess adjudication. Batching off uses a fixed network batch of one. Batching on pads up to 16 real requests to 16 rows. Both use the same queue and flush policy.

Read the single result using the job ID printed by Slurm.

```sh
job_id=12345  # replace with the submitted job ID
cat "runs/benchmarks/search-ppo-collection-${job_id}/comparison.json"
```

- `modes.off` and `modes.on` report moves per second from dispatch through the last completed game journal, with elapsed time, total moves, individual plies and outcomes. `speedup_on_over_off` divides the two rates. Two owner-thread warm-up forwards per mode, replay, recovery and profiling are outside that interval. Every submission requires a fresh output directory.
- `collector.forward_fill` maps the number of real nonterminal inputs to the number of forwards with that fill. `actual_requests_per_forward` excludes padded rows. `phases` counts committed moves and wall seconds during ramp-up, with at least 16 active games, and during the tail. Collection peak allocated bytes and the hardware record identify the measured device and MIG slice.
- `replay` verifies the full 4,352-entry root vector against first edges in every stored move. It samples one seeded ply per game in sorted ID order and checks every conditional likelihood ratio using the trainer's single-position parity shape. A ratio error above `1e-6` fails verification. For a failed batch-16 sample, the report also replays its ordered trace with fixed 16-row forwards and records both errors and observed shapes. The primary failure stays visible. Both modes retain their traces. Numerical failures produce the comparison and a nonzero job exit.
- `recovery` compares each of two distinct concurrent fixture games with its own isolated trace at that mode's fixed batch shape. The probe interrupts after the first journaled move, reopens a new evaluator, and checks the preserved move bytes and completed trace identities.
- `profile` runs a separate first ply for each of the 24 games in each mode. It reports queue wait, fill, the leading functions by self and cumulative thread CPU time for one game thread, and elapsed and thread CPU seconds for input preparation, network forward and output processing across up to 32 evaluator forwards after eight initial forwards. `network_cuda_ms` is summed CUDA-stream elapsed time around the network calls in those sampled forwards. Compare it with `owner_sample_wall_seconds`, input preparation (including encoding), and the game-thread hotspots. Queue wait can overlap across games. The primary run collects timestamps per committed move and queue counters without profiling hooks.

For a local end-to-end smoke, use the same step-72 checkpoint with two short rule-ending FENs, 24 game IDs, and the production batch shapes.

```sh
PYTHONPATH=src:. .venv/bin/python scripts/benchmark_search_ppo_collection.py \
  --device cpu --fixture --output runs/benchmarks/search-ppo-collection-cpu-smoke
```

The pinned Mac CPU fixture produced 72 real moves per mode. All 144 stored root vectors matched, and both recovery probes reproduced their isolated game traces. Single-position replay checked 5,207 conditional decisions in each mode. The maximum absolute ratio error was `8.88e-16` for batch one and `1.66e-6` for batch 16. Ten of the 24 batch-16 samples exceeded the `1e-6` gate. Replaying those same 2,477 decisions with fixed 16-row forwards reduced the maximum to `8.88e-16`. The CPU smoke therefore exits with a recorded replay failure. The B200 job performs its own checks on its fresh standard-position games.

## Frozen first minibatch from collection job 2441

From the B200 repository root, submit the verification after pulling the trainer change.

```sh
sbatch jobs/b200/verify-search-ppo-minibatch.sbatch
```

The job reopens the 24 completed games under `runs/benchmarks/search-ppo-collection-2441/on/`, verifies the step-72 checkpoint bytes, and reconstructs each game's trace digest. The expected pooled digest comes from the ordered game IDs and trace hashes in the collection comparison. The trainer computes per-game advantages over all 3,429 moves and selects the first 16 pool indices using its default shuffle seed of 2303 and pass index zero.

Games with recorded queue metadata use their collection batch size for search replay at every update, including padding the last partial group. Games without execution metadata use a single position for the initial behavior check and the configured leaf batch size afterward.

The verification runs both losses and backward at the frozen weights, clears the gradients and exits before Adam steps. Read the result using the new job ID.

```sh
cat "runs/benchmarks/search-ppo-verify-2441-${job_id}/verification.json"
```

A passing report requires all 16 reconstructed root vectors, 128 traversals per move, every recorded decision, finite losses, and a maximum absolute ratio error at most `1e-6`. The report records zero-based plies and the observed shape of the search forwards. Outcome supervision has its own single-position forward. A likelihood mismatch leaves the per-move errors and worst move in the report and causes a nonzero exit.

## Batch-16 input preparation and collection throughput

**Job 2447 passed. Use the buffered batch-16 collector and plan around 1.62 real moves/s on the measured B200 MIG workload.** The reported comparison used one full run per implementation, with the same step-72 checkpoint, 24 game seeds and 3,429 played moves.

| Full-game collection | Job 2441 | Job 2447, buffered |
| --- | ---: | ---: |
| Elapsed time | 38m 04s | 35m 13s |
| Real moves/s | 1.501 | 1.623 |
| Completed games/hour | 37.8 | 40.9 |

All 24 game trace digests matched across runs. Frozen replay matched all 16 root visit vectors in the first shuffled minibatch. The maximum absolute ratio error across its 4,717 decisions was `8.88e-16`.

Input preparation improved most on partial batches. With one real position in 16 rows, median preparation fell from 3.28 to 0.32 ms. With eight, it fell from 4.37 to 2.82 ms. At a full 16 it went from 6.30 to 6.40 ms. The full-game collection rate improved by 8.1%.

If the combined benchmark still shows low batch fill and collection limits the training budget, an optional concurrency comparison can use the same 48 predeclared standard-start games and seeds for both runs. Use the buffered 16-row evaluator, step-72 weights, four allocated CPUs and the same queue deadline in each. Set the active-game limit to 24 in one run and 32 in the other. The existing bounded scheduler refills each slot until the game list is exhausted. Compare real moves/s through the last completed game, actual requests per forward, time with fewer than 16 active games at the end, per-game trace digests and frozen replay. Job 2441 averaged 7.02 real positions per forward. The 24-active run on all 48 games supplies the direct comparator for 32 active.

### Reproduce the job 2447 benchmark

From the B200 checkout, run the input benchmark after the job 2445 frozen-minibatch check.

```sh
git pull --ff-only origin main && sbatch jobs/b200/benchmark-search-ppo-inputs.sbatch
```

Each batch-16 self-play evaluator owns reusable host and model-device feature and mask buffers. It encodes the standard-start padding board once, writes the real positions into the leading rows, and restores the padding suffix on every fill. The trainer retains its differentiable replay inputs through backward.

The job checks the step-72 weights and job 2441 comparison, then compares all feature and mask bytes on the B200 at fills of 1, 8 and 16. The positions come from 16 retained prefixes of job 2441's first game. Per-fill medians cover encoding, batch assembly and device transfer, using 15 alternating measurements per implementation. They exclude model inference.

The full-game run uses the original 24 standard starts, seeds, queue settings and 128 traversals. The comparison reports its move count, elapsed time, and moves/s against job 2441's 1.501143 moves/s. A separate one-ply cohort repeats the original owner-thread profile, which measured 0.80235 seconds of input preparation over 32 forwards after skipping eight. These timings stay outside the full-game throughput interval. The trainer replays the new collection's first shuffled minibatch at the frozen weights and applies the original `1e-6` gate before any optimizer step.

Read the result with the new Slurm job ID.

```sh
cat "runs/benchmarks/search-ppo-inputs-${job_id}/comparison.json"
```
