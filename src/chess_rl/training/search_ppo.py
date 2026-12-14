"""Frozen-policy game collection and shuffled search-PPO updates."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from chess_rl.adapter import apply_move, encode_position, make_state, terminal_result
from chess_rl.evaluation.matches import digest, turn_seed
from chess_rl.search.ppo import MoveTrace, TRAVERSALS, record_move, replay_move
from chess_rl.search.prepared_ppo import prepare_move, replay_prepared
from chess_rl.search.puct import SearchConfig
from chess_rl.selfplay import _read, _write
from chess_rl.selfplay_execution import Execution
from .checkpoints import PPOOrder, load_inference, restore_training, save_checkpoint
from .losses import soft_wdl_cross_entropy
from .trainer import LossWeights, SearchOnlyWeights, finite_tensors


RATIO_ATOL = 1e-6


class _ReplayOutOfMemory(RuntimeError):
    """Retryable before Adam has touched parameters or moments."""


@dataclass(frozen=True)
class CompletedGame:
    traces: tuple[MoveTrace, ...]
    winner: bool | None
    ending: str
    identity: str
    checkpoint_sha256: str
    collection_batch_size: int | None = None


def move_temperature_settings(sample_plies):
    # The original manifests and game digests omit this field and sample every ply.
    if sample_plies is None:
        return {}
    if type(sample_plies) is not int or sample_plies < 0:
        raise ValueError("sample_plies must be a nonnegative integer")
    return {"move_temperature": dict(cutoff_ply=sample_plies, before=1, from_cutoff=0)}


def collect_game(directory, evaluator, checkpoint_sha256, *, seed, beta, start=None,
                 execution=None, on_move=None, sample_plies=None):
    """Resume at a durable move boundary. Return only after chess adjudication."""
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    state = make_state() if start is None else start.copy()
    initial_fen = state.board.root().fen(en_passant="fen", promoted=True)
    settings = dict(schema="search-ppo-game-v1", checkpoint_sha256=checkpoint_sha256,
                    checkpoint_id=evaluator.checkpoint.checkpoint_id, seed=seed, beta=beta,
                    traversal_budget=TRAVERSALS, initial_fen=initial_fen, history_complete=state.history_complete,
                    opening=[m.uci() for m in state.board.move_stack])
    settings.update(move_temperature_settings(sample_plies))
    if execution is not None:
        settings["execution"] = execution
    settings_file = directory / "collection.json"
    if settings_file.exists():
        if _read(settings_file) != settings:
            raise ValueError("collection checkpoint, opening or search settings changed")
    else:
        _write(settings_file, settings)
    return _game_records(directory, settings, state, evaluator=evaluator, on_move=on_move)


def load_completed_game(directory, checkpoint_sha256, checkpoint_id):
    """Open a frozen journal read-only, verifying each move and the completed boundary."""
    directory = Path(directory)
    settings = _read(directory / "collection.json")
    if (settings["schema"] != "search-ppo-game-v1" or settings["traversal_budget"] != TRAVERSALS
            or settings["checkpoint_sha256"] != checkpoint_sha256 or settings["checkpoint_id"] != checkpoint_id):
        raise ValueError(f"unexpected collection or checkpoint identity in {directory}")
    state = make_state(settings["initial_fen"], settings["opening"], history_complete=settings["history_complete"])
    return _game_records(directory, settings, state, evaluator=None, on_move=None)


def _game_records(directory, settings, state, *, evaluator, on_move):
    batch_size = None
    if "execution" in settings:
        execution = settings["execution"]
        dispatch = Execution.from_dict(execution["queue"]).batch_size
        runtime = execution["runtime"]
        batch_size = runtime.get("network_rows", dispatch)
        if (type(batch_size) is not int or batch_size < dispatch or runtime["batch_size"] != batch_size
                or ("network_rows" in runtime) != ("dispatch_rows" in runtime)
                or runtime.get("dispatch_rows", dispatch) != dispatch):
            raise ValueError("recorded runtime and queue batch sizes disagree")
    initial_fen, seed, beta = settings["initial_fen"], settings["seed"], settings["beta"]
    schedule = settings.get("move_temperature")
    traces, move_hashes = [], []
    while (ending := terminal_result(state)) is None:
        ply = len(traces)
        path = directory / f"move-{ply:04d}.json"
        move_seed = turn_seed(seed, ply, "search-ppo")
        fresh = not path.exists()
        if evaluator is None or not fresh:
            record = _read(path)
            trace = MoveTrace.from_dict(record)
        else:
            temperature = 1
            if schedule is not None:
                before_cutoff = state.board.ply() < schedule["cutoff_ply"]
                temperature = schedule["before"] if before_cutoff else schedule["from_cutoff"]
            trace = record_move(state, evaluator, seed=move_seed, beta=beta, move_temperature=temperature)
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
        if fresh and on_move is not None:
            on_move(ply)
    if not traces:
        raise ValueError("self-play requires a nonterminal starting position")
    summary = dict(winner=ending.winner, ending=ending.ending_reason,
                   final_fen=state.board.fen(), moves=[m.uci() for m in state.board.move_stack],
                   trace_batch_sha256=digest([settings, move_hashes]))
    boundary = directory / "completed.json"
    if evaluator is None or boundary.exists():
        if _read(boundary) != summary:
            raise ValueError("completed game disagrees with its move records")
    else:
        _write(boundary, summary)
    return CompletedGame(tuple(traces), ending.winner, ending.ending_reason, summary["trace_batch_sha256"],
                         settings["checkpoint_sha256"], batch_size)


@dataclass(frozen=True)
class MoveSample:
    trace: MoveTrace
    white: bool
    advantage: float
    outcome_class: int
    collection_batch_size: int | None = None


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
        # W/D/L classes 0/1/2.
        samples.append(MoveSample(trace, white, advantage, 1 - result, game.collection_batch_size))
        following[white] = (trace.root_value, advantage)
    return tuple(reversed(samples))


def shuffled_order(identity, move_count, seed, pass_index, batch_size):
    rng = np.random.default_rng([seed, pass_index])
    order = tuple(rng.permutation(move_count).tolist())
    return PPOOrder(identity, pass_index, order, 0, batch_size)


@contextmanager
def _observe_replay(model, row):
    """Count only the search forwards, excluding outcome supervision and backward recomputation."""
    if row is None:
        yield
        return
    row["status"] = "in_progress"
    shapes = Counter()

    def observe_shape(_, args):
        shapes[tuple(args[0].shape)] += 1

    with model.register_forward_pre_hook(observe_shape):
        try:
            yield
        finally:
            row["replay_shapes"] = [dict(shape=list(s), forwards=n) for s, n in sorted(shapes.items())]


def ppo_weights(value_weight):
    if type(value_weight) not in (float, int) or not isfinite(value_weight) or value_weight < 0:
        raise ValueError("expected a nonnegative finite outcome weight")
    return SearchOnlyWeights() if value_weight == 0 else LossWeights(1., value_weight)


def check_gradients(model, samples, value_weight):
    # Every nonterminal backup except the very last one feeds a later root
    # decision. Permit absent WDL gradients only when no such backup exists.
    missing = {n for n, p in model.named_parameters() if p.grad is None}
    if missing:
        head = {n for n, _ in model.named_parameters() if n.startswith("wdl_head.")}
        if value_weight or missing != head or any(
                t.terminal_reason is None for s in samples for t in s.trace.traversals[:-1]):
            raise ValueError("missing PPO parameter gradient")
    if not finite_tensors(p.grad for p in model.parameters() if p.grad is not None):
        raise ValueError("nonfinite PPO parameter gradient")


@torch.inference_mode(False)
@torch.enable_grad()
def update_minibatch(model, optimizer, samples, *, clip_epsilon, value_weight, leaf_batch_size=1,
                     check_behavior=False, timing=None, activation_checkpointing=True, verify_moves=None,
                     prepared=None, reuse_root=False, observe=None):
    """Accumulate at fixed weights. Verification records each move and stops before Adam."""
    if verify_moves is not None and (not check_behavior or len(verify_moves) != len(samples)):
        raise ValueError("verification requires the initial behavior check and one row per sample")
    ppo_weights(value_weight)
    if not samples:
        raise ValueError("a nonempty minibatch is required")
    if prepared is None:
        if reuse_root:
            raise ValueError("root reuse requires prepared replay")
        for sample in samples:
            sample.trace.validate_budget()
    elif len(prepared) != len(samples) or any(p.trace is not s.trace for p, s in zip(prepared, samples)):
        raise ValueError("prepared moves do not match minibatch order")
    model.eval()
    optimizer.zero_grad(set_to_none=True)
    diagnostics = []
    count = len(samples)
    metrics = dict(decisions=0, max_abs_ratio_deviation=0.)
    if timing is not None:
        device = next(model.parameters()).device

        events = []

        def timestamp():
            if device.type == "cuda":
                event = torch.cuda.Event(enable_timing=True)
                event.record()
                return event
            return perf_counter()

        def finish_interval(name, started):
            end = timestamp()
            if device.type == "cuda":
                events.append((name, started, end))
            else:
                timing[name] += end - started

        timing.update(replay_seconds=0., backward_seconds=0.)
        metrics.update(sum_abs_ratio_deviation=0., ratios_outside=0, terms_changed=0,
                       min_ratio=1e300, max_ratio=0.)
    stepping = False
    try:
        for i, sample in enumerate(samples):
            trace = sample.trace
            size = sample.collection_batch_size
            if size is None:
                size = 1 if check_behavior else leaf_batch_size
            row = None if verify_moves is None else verify_moves[i]
            if timing is not None:
                started = timestamp()
            with _observe_replay(model, row):
                options = dict(leaf_batch_size=size, pad_leaf_batches=sample.collection_batch_size is not None,
                               activation_checkpointing=activation_checkpointing)
                replay = (replay_move(trace, model, **options) if prepared is None
                          else replay_prepared(prepared[i], model, **options))
            if timing is not None:
                finish_interval("replay_seconds", started)
            if observe is not None:
                observe(sample, replay)
            ratios = replay.ratios.detach()
            deviation = (ratios - 1).abs()
            if row is not None:
                row.update(expected_decisions=sum(len(t.choices) for t in trace.traversals),
                           traversals=len(trace.traversals), root_visits_match=replay.root_visits == trace.root_visits,
                           decisions=ratios.numel())
            metrics["decisions"] += ratios.numel()
            actor = replay.ppo_loss(sample.advantage, clip_epsilon=clip_epsilon)
            if value_weight:
                if reuse_root:
                    logits = replay.root_logits
                else:
                    state = make_state(trace.initial_fen, trace.moves_uci, history_complete=trace.history_complete)
                    features = torch.from_numpy(encode_position(state).features[None]).to(next(model.parameters()))
                    _, logits = model(features)
                target = torch.zeros_like(logits)
                target[0, sample.outcome_class] = 1
                outcome = soft_wdl_cross_entropy(logits, target)
            else:
                outcome = actor.new_zeros(())
            if check_behavior and i == 0:
                head = tuple(model.wdl_head.parameters())
                for name, loss in (("ppo", actor), ("outcome", outcome)):
                    if not loss.requires_grad:
                        continue
                    grads = torch.autograd.grad(loss, head, retain_graph=True, allow_unused=True)
                    metrics[f"{name}_value_head_grad_norm"] = sum(
                        grad.detach().norm().item() ** 2 for grad in grads if grad is not None) ** 0.5
            loss = (actor + value_weight * outcome if value_weight else actor) / count
            values = [actor.detach(), outcome.detach(), deviation.max(), torch.isfinite(loss)]
            if timing is not None:
                low, high = ratios < 1 - clip_epsilon, ratios > 1 + clip_epsilon
                changed = (low & (sample.advantage < 0)) | (high & (sample.advantage > 0))
                values.extend([deviation.sum(), (low | high).sum(), changed.sum(), ratios.min(), ratios.max()])
            diagnostics.append(torch.stack(values))
            if timing is not None:
                started = timestamp()
            loss.backward()
            if timing is not None:
                finish_interval("backward_seconds", started)
        actor_sum = outcome_sum = 0.
        for i, (actor, outcome, error, finite, *extra) in enumerate(torch.stack(diagnostics).tolist()):
            actor_sum += actor
            outcome_sum += outcome
            if not finite or not isfinite(error):
                raise ValueError("nonfinite PPO minibatch loss or ratio")
            metrics["max_abs_ratio_deviation"] = max(metrics["max_abs_ratio_deviation"], error)
            if verify_moves is not None:
                verify_moves[i].update(max_abs_ratio_error=error, ratio_passed=error <= RATIO_ATOL,
                                       finite_losses=True, status="checked")
            elif check_behavior and error > RATIO_ATOL:
                raise ValueError("initial PPO replay disagrees with collection likelihoods")
            if extra:
                total, outside, changed, low, high = extra
                metrics["sum_abs_ratio_deviation"] += total
                metrics["ratios_outside"] += int(outside)
                metrics["terms_changed"] += int(changed)
                metrics["min_ratio"] = min(metrics["min_ratio"], low)
                metrics["max_ratio"] = max(metrics["max_ratio"], high)
        check_gradients(model, samples, value_weight)
        if timing is not None and events:
            # The finite-gradient check above has completed all queued backwards.
            for name, start, end in events:
                timing[name] += start.elapsed_time(end) / 1000
        if verify_moves is None:
            stepping = True
            optimizer.step()
    except torch.cuda.OutOfMemoryError as exc:
        if stepping or activation_checkpointing:
            raise
        raise _ReplayOutOfMemory from exc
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
                or not isfinite(self.learning_rate) or self.learning_rate <= 0):
            raise ValueError("invalid PPO training settings")
        ppo_weights(self.value_weight)


def train_game(directory, game, initial_checkpoint, source_sha256, settings, *, stop_after_updates=None):
    """Train two shuffled passes. Each checkpoint commits the weights and cursor together."""
    return _train(directory, [(None, game)], game.identity, initial_checkpoint, source_sha256,
                  settings, stop_after_updates)


def batch_identity(games):
    return digest([[game_id, game.identity] for game_id, game in sorted(games.items())])


def train_batch(directory, games, initial_checkpoint, source_sha256, settings, *, stop_after_updates=None,
                verify_first=None, previous_update=None, retain=False, replay_mode="reference", update=None,
                execution_identity=None):
    """Pool in game ID and ply order. With a verification dict, check only the frozen first batch."""
    if not games or not all(isinstance(key, str) and key for key in games):
        raise ValueError("a batch requires named games")
    return _train(directory, sorted(games.items()), batch_identity(games), initial_checkpoint,
                  source_sha256, settings, stop_after_updates, verify_first, previous_update, retain, replay_mode, update,
                  execution_identity)


def _train(directory, games, identity, initial_checkpoint, source_sha256, settings, stop_after_updates,
           verify_first=None, previous_update=None, retain=False, replay_mode="reference", update=None,
           execution_identity=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    pooled = games[0][0] is not None
    samples, targets = [], []
    for game_id, game in games:
        if game.checkpoint_sha256 != source_sha256:
            raise ValueError("PPO game was collected with a different checkpoint")
        sequence = game_samples(game, gae_lambda=settings.gae_lambda)
        samples.extend(sequence)
        for ply, sample in enumerate(sequence):
            target = dict(ply=ply, white=sample.white, root_value=sample.trace.root_value,
                          advantage=sample.advantage, outcome_class=sample.outcome_class)
            if pooled:
                target["game_id"] = game_id
            targets.append(target)
    run = dict(source_sha256=source_sha256, settings=asdict(settings), trace_batch_sha256=identity,
               targets_sha256=digest(targets), traversal_budget=TRAVERSALS, passes=2, gamma=1., optimizer="Adam")
    if pooled:
        run.update(schema="search-ppo-pooled-update-v1",
                   games=[dict(game_id=k, identity=g.identity, plies=len(g.traces), winner=g.winner,
                               ending=g.ending) for k, g in games])
    else:
        game = games[0][1]
        run.update(schema="search-ppo-update-v1", winner=game.winner, ending=game.ending)
    offset = 0
    if previous_update is not None:
        if previous_update.checkpoint_id != initial_checkpoint.checkpoint_id:
            raise ValueError("optimizer continuation differs from collection checkpoint")
        offset = previous_update.progress.step
        run["prior_optimizer_steps"] = offset
    if replay_mode not in ("reference", "prepared", "prepared-root") and not (replay_mode == "vectorized" and update):
        raise ValueError("unknown replay mode")
    if replay_mode != "reference":
        run["replay_mode"] = replay_mode
    if execution_identity is not None:
        run["ppo2_execution"] = execution_identity
        if any(g.collection_batch_size != settings.leaf_batch_size for _, g in games):
            raise ValueError("replay must use the recorded network shape")
    cache = {}
    if retain:
        run["retain_activations"] = True
    for name, value in (("training.json", run), ("targets.json", targets)):
        path = directory / name
        if path.exists():
            if _read(path) != value:
                raise ValueError(f"PPO run disagrees with saved {name}")
        else:
            _write(path, value)

    weights = ppo_weights(settings.value_weight)
    if previous_update is None:
        model = initial_checkpoint.model
        optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate, foreach=False, fused=False)
    else:
        model, optimizer = previous_update.model, previous_update.optimizer
    latest = None
    for pass_index in range(2):
        order = shuffled_order(identity, len(samples), settings.shuffle_seed, pass_index, settings.batch_size)
        while order.cursor < len(samples):
            indices = order.order[order.cursor:order.cursor + order.batch_size]
            following = replace(order, cursor=order.cursor + len(indices))
            step = following.progress.step
            path = directory / f"update-{step:06d}.pt"
            if verify_first is not None and path.exists():
                raise ValueError("frozen first-minibatch verification requires a fresh run")
            log = path.with_suffix(".json")
            if path.exists():
                if update is not None and log.exists():
                    from chess_rl.selfplay_campaign import _sha256
                    if _read(log)["checkpoint_sha256"] != _sha256(path):
                        raise ValueError("saved optimizer checkpoint hash mismatch")
                metadata = load_inference(path).provenance
                if {k: v for k, v in metadata.items() if k != "last_update"} != run:
                    raise ValueError("PPO checkpoint belongs to another run")
                restored = restore_training(path, expected_config=initial_checkpoint.config,
                                            expected_provenance=metadata, expected_weights=weights,
                                            expected_ppo_batch=identity)
                if restored.ppo_order != following:
                    raise ValueError("saved PPO permutation or minibatch cursor disagrees with run")
                model, optimizer, following = restored.model, restored.optimizer, restored.ppo_order
                metrics = metadata["last_update"]
            else:
                timing = {} if pooled else None
                rows = None
                if verify_first is not None:
                    rows = [dict(pool_index=i, **targets[i]) for i in indices]
                    verify_first["moves"] = rows
                started = perf_counter()
                minibatch = [samples[i] for i in indices]
                options = dict(clip_epsilon=settings.clip_epsilon, value_weight=settings.value_weight,
                               leaf_batch_size=settings.leaf_batch_size, check_behavior=step == 1,
                               timing=timing, verify_moves=rows)
                if replay_mode in ("prepared", "prepared-root"):
                    for i in indices:
                        if i not in cache:
                            cache[i] = prepare_move(samples[i].trace)
                    if update is not None:
                        timing["preparation_seconds"] = perf_counter() - started
                    options.update(prepared=[cache[i] for i in indices], reuse_root=replay_mode == "prepared-root")
                    if pass_index == 1:
                        for i in indices:
                            del cache[i]
                try:
                    metrics = (update or update_minibatch)(model, optimizer, minibatch, **options,
                                               activation_checkpointing=not retain)
                except _ReplayOutOfMemory:
                    # Leave the exception scope before retrying so its traceback releases the graph.
                    metrics = None
                if metrics is None:
                    torch.cuda.empty_cache()
                    metrics = (update or update_minibatch)(model, optimizer, minibatch, **options, activation_checkpointing=True)
                    if timing is not None:
                        timing["recomputed_after_oom"] = True
                if timing is not None:
                    if next(model.parameters()).is_cuda:
                        torch.cuda.synchronize()
                    timing["minibatch_seconds"] = perf_counter() - started
                if verify_first is not None:
                    verify_first.update(ppo_loss=metrics["ppo_loss"], outcome_loss=metrics["outcome_loss"])
                    return model, None
                if pooled:
                    _write(directory / f'timing-{step:06d}.json', timing, replace=True)
                started = perf_counter()
                save_checkpoint(path, model=model, optimizer=optimizer, weights=weights,
                    checkpoint_id=f"search-ppo-{identity[:12]}-update-{step:06d}",
                    progress=replace(following.progress, step=step + offset), ppo_order=following,
                    provenance=run | {"last_update": metrics})
                if pooled:
                    timing["checkpoint_seconds"] = perf_counter() - started
                    _write(directory / f'timing-{step:06d}.json', timing, replace=True)
            report = dict(step=step, pass_index=pass_index, move_indices=list(indices), **metrics)
            if update is not None:
                from chess_rl.selfplay_campaign import _sha256
                report["checkpoint_sha256"] = _sha256(path)
            if log.exists():
                if _read(log) != report:
                    raise ValueError("update log disagrees with committed PPO checkpoint")
            else:
                _write(log, report)
            order, latest = following, path
            if step == stop_after_updates:
                return model, latest
    return model, latest
