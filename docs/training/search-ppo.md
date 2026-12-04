# Training stochastic MCTS with PPO

**Design agreed. Implementation pending.** Train one candidate from R1-mix, checkpoint `r1-mix-update-002303`. Its path is `runs/train/r1-mix/update-002303.pt` and its SHA-256 is `32045b10679e0b98a5a1dbbc08d05024b695c2efc0df16d565a3df13ffc3fbf2`. The question for this run is whether PPO improves playing strength with 128 traversals per move. The frozen starting checkpoint is the comparison and requires no second training run.

## How to select each path

| Task | Existing path | Planned PPO path |
| --- | --- | --- |
| Train | The current supervised, mixed, and round-training commands keep their existing configurations and defaults. | Add a dedicated `scripts/train_search_ppo.py` entry point with its own run directory. |
| Play or evaluate | Existing match and UCI configurations select the current search and their pinned checkpoints. | Select stochastic PUCT explicitly in the player configuration, alongside a separately specified checkpoint and search seed. |
| Reproduce a run | Existing games, replay datasets, model checkpoints, and match records retain their readers. | Save versioned search traces and PPO resume state under the new run. Export model weights that the common inference loader can read. |

Search mode and checkpoint are independent settings. This lets the original and trained weights play under identical stochastic search. It also lets someone load the new weights with the original search. A configuration that omits the new search setting keeps its current behavior. Selecting a candidate for a match is separate from updating any bot configuration.

## Learning rule

**PPO fine-tuning uses 100% fresh self-play and 0% Stockfish examples or labels.** Start from R1-mix. For each rollout batch, freeze the current network and use that same snapshot to play both White and Black. Both colors supply training examples for one shared network. The 75% self-play / 25% Stockfish recipe belongs to the existing mixed trainer. The PPO command must run with the Stockfish executable, label files and historical replay datasets absent.

- Start each move with a fresh tree. Pre-expand the root, then run exactly 128 serial traversals in training and fixed-budget evaluation. At every visited node sample a legal edge from `softmax(PUCT score / β)`. Preserve the engine's `sqrt(max(1, parent_visits))` convention, backed-up value perspective, and first-play value. Sample the played move in proportion to root visits and disable root noise.
- Collect complete games with weights fixed. For every White and Black move, keep the board history, played move, full ordered search trace, expansion events, visit counts, old conditional log probabilities and pre-search root value. Apply the existing terminal rules. Only completed games contribute to either loss. If collection stops midgame, save the game and finish it with its original frozen snapshot. Apply the zero terminal bootstrap only when the game actually ends.

### What gets an advantage

Compute **one GAE advantage per real move**, for both colors. Before shuffling, work backward through White's turns and Black's turns separately within each game. Each transition runs from that player's turn through the opponent's reply, if any, to the same player's next turn or the end of the game.

Use the frozen pre-search value `V = P(win) − P(loss)` from the side to move. Intermediate rewards are zero. The last transition for each color gets its own final result (win +1, draw 0, loss −1), even if the game ends on the opponent's move. With γ = 1 and λ = 0.95, compute `δ = reward + V_next − V` and `A = δ + 0.95 × A_next`. At termination set `V_next = A_next = 0`. Keep these advantages fixed for both training passes.

### PPO minibatches

- Clip PPO **per sampled internal decision**. For each recorded edge, compute `r = exp(current_log_prob − old_log_prob)` and maximize `min(r × A, clip(r, 1 − ε, 1 + ε) × A)`. Every sampled edge across that real move's 128 traversals receives the same move advantage, including edges at simulated opponent nodes. For a minibatch of `B` real moves, sum the clipped terms over every sampled edge and minimize the negative sum divided by `128 × B`. The denominator stays the same for a given number of moves regardless of traversal depth. Average the root win/draw/loss cross-entropy over those same `B` moves. Use the actual move count for a smaller final minibatch. The final count-sampled move contributes no additional ratio conditional on the trace.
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
2. Connect one completed game to the trainer. Compute advantages for both colors, update the shared network, save a new checkpoint, and load it through the normal inference entry point.
3. Measure collection and replay separately on a small batch of the same trainer. Set the main run budget from those timings, train on fresh batches and evaluate against frozen R1-mix under the same search settings.

## Acceptance before the strength run

- Run a completed-game PPO smoke update using just a starting checkpoint and fresh self-play. Check that turns for each color get their own terminal reward, including when the opponent ends the game, and that draws get a draw target for both. Check that shuffling keeps each move's trace and fixed advantage together across both passes. Log the PPO and outcome losses separately and verify that the two sources of value-head gradients can be observed independently.
- Replay a fixed trace at collection weights. Require identical counts, matching log probabilities, and unit PPO ratios within numerical tolerance. On a tiny tree with one real move followed by a known terminal reward, enumerate the expected return and check its gradient against the initial PPO actor gradient for both heads, accounting for the fixed search-budget scale. Deliberately detaching the value backup must make that test fail. Check λ = 1 on a completed game as an arithmetic test for GAE.
- Exercise existing training, replay, checkpoint, match and UCI entry points. Compare the original search's move and visit vector on fixed positions before and after integration. Load old and new model exports, run both search modes with each, and compare an interrupted PPO update with uninterrupted execution on a fixed fixture.
- Use a short run of this same implementation to set β, ε, learning rate, batch size and training budget before the main run. Record replay cost, peak memory, conditional policy drift, fraction of ratios clipped and root visit distributions. Small changes to individual decisions can accumulate over a whole search.
- Compare the trained checkpoint with its frozen starting checkpoint using the same stochastic search, 128 traversals, and predeclared paired openings with colors reversed. Report wins, draws, losses, score and uncertainty by opening pair. This match measures the gain over the starting engine under that search policy.
