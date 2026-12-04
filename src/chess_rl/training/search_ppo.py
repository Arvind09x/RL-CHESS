"""One completed game of frozen-policy self-play for search PPO."""
from dataclasses import asdict, dataclass, replace
from math import isfinite
from pathlib import Path

import numpy as np
import torch

from chess_rl.adapter import apply_move, encode_position, make_state, terminal_result
from chess_rl.evaluation.matches import digest, turn_seed
from chess_rl.search.ppo import MoveTrace, TRAVERSALS, record_move, replay_move
from chess_rl.search.puct import SearchConfig
from chess_rl.selfplay import _read, _write
from .checkpoints import PPOOrder, load_inference, restore_training, save_checkpoint
from .losses import soft_wdl_cross_entropy
from .trainer import LossWeights, finite_tensors


@dataclass(frozen=True)
class CompletedGame:
    traces: tuple[MoveTrace, ...]
    winner: bool | None
    ending: str
    identity: str
    checkpoint_sha256: str


def collect_game(directory, evaluator, checkpoint_sha256, *, seed, beta, start=None):
    """Resume at a durable move boundary. Return only after chess adjudication."""
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    state = make_state() if start is None else start.copy()
    initial_fen = state.board.root().fen(en_passant="fen", promoted=True)
    settings = dict(schema="search-ppo-game-v1", checkpoint_sha256=checkpoint_sha256,
                    checkpoint_id=evaluator.checkpoint.checkpoint_id, seed=seed, beta=beta,
                    traversal_budget=TRAVERSALS, initial_fen=initial_fen, history_complete=state.history_complete,
                    opening=[m.uci() for m in state.board.move_stack])
    settings_file = directory / "collection.json"
    if settings_file.exists():
        if _read(settings_file) != settings:
            raise ValueError("collection checkpoint, opening or search settings changed")
    else:
        _write(settings_file, settings)
    traces, move_hashes = [], []
    while (ending := terminal_result(state)) is None:
        ply = len(traces)
        path = directory / f"move-{ply:04d}.json"
        move_seed = turn_seed(seed, ply, "search-ppo")
        if path.exists():
            record = _read(path)
            trace = MoveTrace.from_dict(record)
        else:
            trace = record_move(state, evaluator, seed=move_seed, beta=beta)
            record = asdict(trace)
            _write(path, record)
        trace.validate_budget()
        if (trace.moves_uci != tuple(m.uci() for m in state.board.move_stack)
                or trace.initial_fen != initial_fen or trace.history_complete != state.history_complete
                or trace.seed != move_seed or trace.beta != beta or trace.config != SearchConfig()):
            raise ValueError(f"move {ply} disagrees with frozen game history or search settings")
        apply_move(state, trace.played_move_id)
        traces.append(trace)
        move_hashes.append(digest(record))
    if not traces:
        raise ValueError("self-play requires a nonterminal starting position")
    summary = dict(winner=ending.winner, ending=ending.ending_reason,
                   final_fen=state.board.fen(), moves=[m.uci() for m in state.board.move_stack],
                   trace_batch_sha256=digest([settings, move_hashes]))
    boundary = directory / "completed.json"
    if boundary.exists():
        if _read(boundary) != summary:
            raise ValueError("completed game disagrees with its move records")
    else:
        _write(boundary, summary)
    return CompletedGame(tuple(traces), ending.winner, ending.ending_reason, summary["trace_batch_sha256"],
                         checkpoint_sha256)


@dataclass(frozen=True)
class MoveSample:
    trace: MoveTrace
    white: bool
    advantage: float
    outcome_class: int


def game_samples(game: CompletedGame, *, gae_lambda=0.95):
    """Compute fixed advantages in each player's own sequence of real turns."""
    if not 0 <= gae_lambda <= 1 or not game.traces:
        raise ValueError("GAE requires a completed nonempty game and lambda in [0,1]")
    first = game.traces[0]
    state = make_state(first.initial_fen, first.moves_uci, history_complete=first.history_complete)
    turns = []
    for trace in game.traces:
        trace.validate_budget()
        if (trace.initial_fen != first.initial_fen or trace.history_complete != first.history_complete
                or trace.moves_uci != tuple(m.uci() for m in state.board.move_stack)
                or not isfinite(trace.root_value) or abs(trace.root_value) > 1):
            raise ValueError("invalid real-move history or root value in PPO game")
        turns.append(state.board.turn)
        apply_move(state, trace.played_move_id)
    ending = terminal_result(state)
    if ending is None or (ending.winner, ending.ending_reason) != (game.winner, game.ending):
        raise ValueError("PPO targets require the game's observed terminal result")

    samples, following = [], {}
    for trace, white in reversed(list(zip(game.traces, turns, strict=True))):
        result = 0 if game.winner is None else (1 if game.winner == white else -1)
        reward = 0 if white in following else result
        next_value, next_advantage = following.get(white, (0., 0.))
        advantage = reward + next_value - trace.root_value + gae_lambda * next_advantage
        samples.append(MoveSample(trace, white, advantage, 1 - result))  # W/D/L classes 0/1/2.
        following[white] = (trace.root_value, advantage)
    return tuple(reversed(samples))


def shuffled_order(game, seed, pass_index, batch_size):
    rng = np.random.default_rng([seed, pass_index])
    order = tuple(rng.permutation(len(game.traces)).tolist())
    return PPOOrder(game.identity, pass_index, order, 0, batch_size)


@torch.inference_mode(False)
@torch.enable_grad()
def update_minibatch(model, optimizer, samples, *, clip_epsilon, value_weight, leaf_batch_size=1,
                     check_behavior=False):
    """Accumulate one move at a time at fixed weights, then take one optimizer step."""
    if not samples or not isfinite(value_weight) or value_weight <= 0:
        raise ValueError("a nonempty minibatch and a positive finite outcome weight are required")
    for sample in samples:
        sample.trace.validate_budget()
    model.eval()
    optimizer.zero_grad(set_to_none=True)
    actor_sum = outcome_sum = 0.
    count = len(samples)
    metrics = dict(decisions=0, max_abs_ratio_deviation=0.)
    try:
        for i, sample in enumerate(samples):
            trace = sample.trace
            # At the collection weights, use the same single-position forward as the
            # frozen evaluator and check every likelihood before the first update.
            replay = replay_move(trace, model, leaf_batch_size=1 if check_behavior else leaf_batch_size)
            ratio_error = (replay.ratios.detach() - 1).abs().max().item()
            if check_behavior and not ratio_error <= 1e-6:
                raise ValueError("initial PPO replay disagrees with collection likelihoods")
            metrics["decisions"] += replay.ratios.numel()
            metrics["max_abs_ratio_deviation"] = max(metrics["max_abs_ratio_deviation"], ratio_error)
            actor = replay.ppo_loss(sample.advantage, clip_epsilon=clip_epsilon)
            state = make_state(trace.initial_fen, trace.moves_uci, history_complete=trace.history_complete)
            features = torch.from_numpy(encode_position(state).features[None]).to(next(model.parameters()))
            _, logits = model(features)
            target = torch.zeros_like(logits)
            target[0, sample.outcome_class] = 1
            outcome = soft_wdl_cross_entropy(logits, target)
            if check_behavior and i == 0:
                head = tuple(model.wdl_head.parameters())
                for name, loss in (("ppo", actor), ("outcome", outcome)):
                    grads = torch.autograd.grad(loss, head, retain_graph=True, allow_unused=True)
                    metrics[f"{name}_value_head_grad_norm"] = sum(
                        grad.detach().norm().item() ** 2 for grad in grads if grad is not None) ** 0.5
            loss = (actor + value_weight * outcome) / count
            if not torch.isfinite(loss):
                raise ValueError("nonfinite PPO minibatch loss")
            loss.backward()
            actor_sum += actor.item()
            outcome_sum += outcome.item()
        grads = [p.grad for p in model.parameters()]
        if any(g is None for g in grads) or not finite_tensors(grads):
            raise ValueError("every model parameter requires a finite PPO minibatch gradient")
        optimizer.step()
    finally:
        optimizer.zero_grad(set_to_none=True)
    return dict(ppo_loss=actor_sum / count, outcome_loss=outcome_sum / count, moves=count, **metrics)


@dataclass(frozen=True)
class TrainSettings:
    shuffle_seed: int = 2303
    batch_size: int = 16
    leaf_batch_size: int = 8
    learning_rate: float = 1e-5
    clip_epsilon: float = 0.2
    value_weight: float = 1.
    gae_lambda: float = 0.95

    def __post_init__(self):
        if (type(self.shuffle_seed) is not int or self.shuffle_seed < 0
                or any(type(n) is not int or n < 1 for n in (self.batch_size, self.leaf_batch_size))
                or not 0 <= self.clip_epsilon < 1 or not 0 <= self.gae_lambda <= 1
                or not all(isfinite(x) and x > 0 for x in (self.learning_rate, self.value_weight))):
            raise ValueError("invalid PPO training settings")


def train_game(directory, game, initial_checkpoint, source_sha256, settings, *, stop_after_updates=None):
    """Train two shuffled passes. Each checkpoint commits the weights and cursor together."""
    if game.checkpoint_sha256 != source_sha256:
        raise ValueError("PPO game was collected with a different checkpoint")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    samples = game_samples(game, gae_lambda=settings.gae_lambda)
    targets = [dict(ply=i, white=s.white, root_value=s.trace.root_value, advantage=s.advantage,
                    outcome_class=s.outcome_class) for i, s in enumerate(samples)]
    run = dict(schema="search-ppo-update-v1", source_sha256=source_sha256, settings=asdict(settings),
               trace_batch_sha256=game.identity, targets_sha256=digest(targets), traversal_budget=TRAVERSALS,
               passes=2, gamma=1., optimizer="Adam", winner=game.winner, ending=game.ending)
    for name, value in (("training.json", run), ("targets.json", targets)):
        path = directory / name
        if path.exists():
            if _read(path) != value:
                raise ValueError(f"PPO run disagrees with saved {name}")
        else:
            _write(path, value)

    weights = LossWeights(1., settings.value_weight)
    model = initial_checkpoint.model
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate, foreach=False, fused=False)
    latest = None
    for pass_index in range(2):
        order = shuffled_order(game, settings.shuffle_seed, pass_index, settings.batch_size)
        while order.cursor < len(samples):
            indices = order.order[order.cursor:order.cursor + order.batch_size]
            following = replace(order, cursor=order.cursor + len(indices))
            step = following.progress.step
            path = directory / f"update-{step:06d}.pt"
            if path.exists():
                metadata = load_inference(path).provenance
                if {k: v for k, v in metadata.items() if k != "last_update"} != run:
                    raise ValueError("PPO checkpoint belongs to another run")
                restored = restore_training(path, expected_config=initial_checkpoint.config,
                                            expected_provenance=metadata, expected_weights=weights,
                                            expected_ppo_batch=game.identity)
                if restored.ppo_order != following:
                    raise ValueError("saved PPO permutation or minibatch cursor disagrees with run")
                model, optimizer, following = restored.model, restored.optimizer, restored.ppo_order
                metrics = metadata["last_update"]
            else:
                metrics = update_minibatch(model, optimizer, [samples[i] for i in indices],
                    clip_epsilon=settings.clip_epsilon, value_weight=settings.value_weight,
                    leaf_batch_size=settings.leaf_batch_size, check_behavior=step == 1)
                save_checkpoint(path, model=model, optimizer=optimizer, weights=weights,
                    checkpoint_id=f"search-ppo-{game.identity[:12]}-update-{step:06d}",
                    progress=following.progress, ppo_order=following, provenance=run | {"last_update": metrics})
            log = directory / f"update-{step:06d}.json"
            report = dict(step=step, pass_index=pass_index, move_indices=list(indices), **metrics)
            if log.exists():
                if _read(log) != report:
                    raise ValueError("update log disagrees with committed PPO checkpoint")
            else:
                _write(log, report)
            order, latest = following, path
            if step == stop_after_updates:
                return model, latest
    return model, latest
