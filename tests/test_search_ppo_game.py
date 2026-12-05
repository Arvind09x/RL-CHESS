"""Completed-game targets, minibatch scaling, checkpoint recovery and normal inference."""
import copy
from dataclasses import asdict, replace
from math import log
from types import SimpleNamespace

import chess
import pytest

torch = pytest.importorskip("torch")

from chess_rl.adapter import apply_move, make_state, move_to_id, terminal_result
from chess_rl.contracts import MOVE_COUNT
from chess_rl.search.ppo import Choice, MoveTrace, RecordedTraversal, replay_move
from chess_rl.search.puct import SearchConfig
from chess_rl.search.real_evaluator import RealEvaluator
from chess_rl.selfplay import _read
from chess_rl.training.checkpoints import CheckpointError, ModelConfig, load_inference
from chess_rl.training.search_ppo import CompletedGame, TrainSettings, collect_game, game_samples, train_game
from .test_checkpoints import assert_tree_equal


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def arithmetic_game(moves):
    state = make_state()
    traces = []
    for i, move in enumerate(moves):
        action = move_to_id(state, chess.Move.from_uci(move))
        counts = [0] * MOVE_COUNT
        counts[action] = 128
        # Only the real-move history, fixed values and budget enter the GAE calculation.
        path = RecordedTraversal((Choice(action, 0.),), True, None)
        trace = MoveTrace(state.initial_fen, tuple(moves[:i]), True, SearchConfig(), .35, i,
                          (i + 1) / 10, (path,) * 128, tuple(counts), action)
        traces.append(trace)
        apply_move(state, action)
    end = terminal_result(state)
    return CompletedGame(tuple(traces), end.winner, end.ending_reason, "a" * 64, "b" * 64)


@pytest.mark.parametrize("moves", [
    "f2f3 e7e5 g2g4 d8h4",                        # Black mates.
    "e2e4 e7e5 f1c4 b8c6 d1h5 g8f6 h5f7",        # White mates.
    "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8",  # Actual threefold draw.
])
@pytest.mark.parametrize("lam", [0., 0.95, 1.])
def test_gae_for_each_color_through_opponents_final_move(moves, lam):
    game = arithmetic_game(moves.split())
    samples = game_samples(game, gae_lambda=lam)
    for i, sample in enumerate(samples):
        white = i % 2 == 0
        result = 0 if game.winner is None else (1 if game.winner == white else -1)
        later = [s.trace.root_value for s in samples[i+2::2]]
        # Closed form of the same-player lambda return, including its final reward.
        value_target = (1-lam) * sum(lam**j * v for j, v in enumerate(later)) + lam**len(later) * result
        assert sample.white == white and sample.outcome_class == 1 - result
        assert sample.advantage == pytest.approx(value_target - sample.trace.root_value)


def test_only_completed_games_and_full_searches_supply_targets(tmp_path):
    game = arithmetic_game("f2f3 e7e5 g2g4 d8h4".split())
    with pytest.raises(ValueError, match="terminal"):
        game_samples(replace(game, traces=game.traces[:-1]))
    with pytest.raises(ValueError, match="terminal"):
        game_samples(replace(game, winner=True))
    last = game.traces[-1]
    counts = [0] * MOVE_COUNT
    counts[last.played_move_id] = 1
    short = replace(last, traversals=last.traversals[:1], root_visits=tuple(counts))
    broken = replace(game, traces=(*game.traces[:-1], short))
    with pytest.raises(ValueError, match="expected 128"):
        train_game(tmp_path, broken, object(), game.checkpoint_sha256, TrainSettings())
    assert not list(tmp_path.glob("update-*"))


def test_real_game_resume_update_and_inference(tmp_path, monkeypatch):
    # Enough halfmoves for both players and a smaller final minibatch, followed
    # by an actual rule draw. Neither the trainer nor the evaluator is mocked.
    start = make_state("7k/8/8/8/8/8/R7/K7 w - - 96 80")
    config = ModelConfig()
    with torch.random.fork_rng():
        torch.manual_seed(42)
        initial = SimpleNamespace(model=config.build().eval(), config=config, checkpoint_id="seed-42")
    with monkeypatch.context() as patch:
        patch.setattr("chess_rl.search.real_evaluator.load_inference", lambda *a, **k: initial)
        evaluator = RealEvaluator("fixture")
    args = dict(directory=tmp_path / "game", evaluator=evaluator, checkpoint_sha256="a"*64,
                seed=31, beta=.35, start=start)
    from chess_rl.training import search_ppo as impl
    record = impl.record_move
    def interrupt_at_second(state, *args, **kwargs):
        if state.board.move_stack:
            raise InterruptedError("move boundary")
        return record(state, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(impl, "record_move", interrupt_at_second)
        with pytest.raises(InterruptedError):
            collect_game(**args)
    assert (tmp_path / "game/move-0000.json").exists()
    assert not (tmp_path / "game/completed.json").exists()
    game = collect_game(**args)
    assert len(game.traces) == 4 and game.winner is None
    assert all(MoveTrace.from_dict(asdict(t)) == t for t in game.traces)
    with pytest.raises(ValueError, match="checkpoint"):
        collect_game(**(args | {"checkpoint_sha256": "b"*64}))

    # At fixed weights, grouping leaf forwards preserves likelihoods and the
    # private-head gradients within CPU float32 batch-kernel rounding error.
    trace = game.traces[0]
    outputs, heads = [], list(initial.model.policy_head.parameters()) + list(initial.model.wdl_head.parameters())
    for batch, options in ((1, {}), (8, {}), (8, {"activation_checkpointing": False})):
        replay = replay_move(trace, initial.model, leaf_batch_size=batch, **options)
        backward_forwards = []
        with initial.model.register_forward_pre_hook(lambda *_: backward_forwards.append(True)):
            grads = torch.autograd.grad(replay.ppo_loss(.75, clip_epsilon=.2), heads)
        assert bool(backward_forwards) == options.get("activation_checkpointing", True)
        outputs.append((replay.log_probs.detach(), torch.cat([g.flatten() for g in grads])))
    torch.testing.assert_close(outputs[0][0], outputs[1][0], rtol=0, atol=2e-5)
    torch.testing.assert_close(outputs[0][1], outputs[1][1], rtol=2e-4, atol=2e-5)
    torch.testing.assert_close(outputs[1], outputs[2], rtol=1e-5, atol=1e-6)

    settings = TrainSettings(batch_size=3, leaf_batch_size=8)
    straight, interrupted = tmp_path / "straight", tmp_path / "interrupted"
    train_game(interrupted, game, copy.deepcopy(initial), "a"*64, settings, stop_after_updates=1)
    model, final = train_game(interrupted, game, copy.deepcopy(initial), "a"*64, settings)
    _, reference = train_game(straight, game, copy.deepcopy(initial), "a"*64, settings)
    saved, expected = [torch.load(p, weights_only=True) for p in (final, reference)]
    for field in ("model_state", "provenance"):
        assert_tree_equal(saved[field], expected[field])
    for field in ("optimizer", "progress", "ppo_order"):
        assert_tree_equal(saved["training"][field], expected["training"][field])
    assert saved["training"]["progress"] == dict(step=4, epoch=1, samples_seen=8)
    for base in (0, 2):
        batches = [_read(interrupted / f"update-{base+i:06d}.json") for i in (1, 2)]
        assert [b["moves"] for b in batches] == [3, 1]
        assert sorted(batches[0]["move_indices"] + batches[1]["move_indices"]) == list(range(4))
    first_update = _read(interrupted / "update-000001.json")
    samples = game_samples(game)
    ppo_sum = wdl_sum = 0.
    for idx in first_update["move_indices"]:
        sample = samples[idx]
        t = sample.trace
        decisions = sum(len(path.choices) for path in t.traversals)
        ppo_sum -= decisions * sample.advantage / 128
        state = make_state(t.initial_fen, t.moves_uci, history_complete=t.history_complete)
        wdl_sum -= log(evaluator([state])[0].wdl[sample.outcome_class])
    assert first_update["ppo_loss"] == pytest.approx(ppo_sum / 3, abs=1e-6)
    assert first_update["outcome_loss"] == pytest.approx(wdl_sum / 3, abs=1e-6)
    loaded = RealEvaluator(final)
    assert_tree_equal(model.state_dict(), loaded.checkpoint.model.state_dict())
    assert not torch.equal(next(model.parameters()), next(initial.model.parameters()))
    assert loaded([start])[0].priors.sum() == pytest.approx(1.)

    saved["training"]["ppo_order"]["cursor"] = 0
    broken = tmp_path / "wrong-progress.pt"
    torch.save(saved, broken)
    with pytest.raises(CheckpointError, match="cursor/progress"):
        load_inference(broken)


def test_pooled_resume_and_next_batch_identity(tmp_path, monkeypatch):
    import hashlib
    from chess_rl.evaluation.matches import turn_seed
    from chess_rl.training.search_ppo import batch_identity, train_batch
    from chess_rl.training.search_ppo_pilot import update_report

    # Short real games remain cheap while exercising both colors and a tail minibatch.
    start = make_state("7k/8/8/8/8/8/R7/K7 w - - 98 80")
    config = ModelConfig(d_policy=32, d_value=48)
    with torch.random.fork_rng():
        torch.manual_seed(133)
        initial = SimpleNamespace(model=config.build().eval(), config=config, checkpoint_id="seed-133")
    with monkeypatch.context() as patch:
        patch.setattr("chess_rl.search.real_evaluator.load_inference", lambda *a, **k: initial)
        evaluator = RealEvaluator("fixture")
    seed, source = 177, "c" * 64

    def collect(directory, index, evaluator, sha):
        games = {}
        for i in range(2):
            key = f"b{index:02d}-g{i+1:02d}"
            games[key] = collect_game(directory / key, evaluator, sha,
                                      seed=turn_seed(seed, index, key), beta=.35, start=start)
        return games

    games = collect(tmp_path, 1, evaluator, source)
    settings = TrainSettings(batch_size=3, shuffle_seed=seed)
    reference, resumed = tmp_path / "reference", tmp_path / "resumed"
    _, final = train_batch(reference, games, copy.deepcopy(initial), source, settings)
    # Simulate a different worker completion order on resume.
    _, partial = train_batch(resumed, games, copy.deepcopy(initial), source, settings, stop_after_updates=1)
    assert partial.name == "update-000001.pt"
    reversed_games = dict(reversed(list(games.items())))
    _, final_resumed = train_batch(resumed, reversed_games, copy.deepcopy(initial), source, settings)
    saved, other = [torch.load(p, weights_only=True) for p in (final, final_resumed)]
    assert_tree_equal(saved["model_state"], other["model_state"])
    for key in ("optimizer", "progress", "ppo_order"):
        assert_tree_equal(saved["training"][key], other["training"][key])
    for path in reference.glob("update-*.json"):
        assert _read(path) == _read(resumed / path.name)
    targets = _read(reference / "targets.json")
    assert targets == _read(resumed / "targets.json")
    assert [(t["game_id"], t["ply"], t["advantage"], t["outcome_class"]) for t in targets] == [
        (key, ply, sample.advantage, sample.outcome_class)
        for key, game in sorted(games.items()) for ply, sample in enumerate(game_samples(game))]
    report = update_report(resumed, reversed_games)
    assert report["pass_coverage_verified"] and report["steps"] == 4
    assert report["moves_seen"] == 8 and report["first_max_ratio_error"] < 1e-6
    identities = []
    for path in (final, final_resumed):
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        next_batch = collect(path.parent, 2, RealEvaluator(path), sha)
        identities.append((sha, batch_identity(next_batch)))
    assert identities[0] == identities[1]
