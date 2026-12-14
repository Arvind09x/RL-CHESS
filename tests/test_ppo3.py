"""Small loss and checkpoint checks, with no production rollouts."""
from dataclasses import asdict, replace
import os

import pytest
import torch

from chess_rl.adapter import make_state
from chess_rl.search.prepared_ppo import prepare_move
from chess_rl.search.real_evaluator import RealEvaluator
from chess_rl.search.vector_ppo import evaluate_tree, network, prepare_vector
from chess_rl.selfplay import _read
from chess_rl.selfplay_campaign import _sha256
from chess_rl.training.checkpoints import load_inference
from chess_rl.training.ppo2_run import Options, PPO3Options, Schedule, continuation
from chess_rl.training.ppo2_update import update_owner
from chess_rl.training.search_ppo import TrainSettings, collect_game, game_samples, train_batch, update_minibatch
from chess_rl.training.trainer import LossWeights
from scripts.benchmark_search_ppo_replay import ADAM, TOLERANCE, compare_gradients
from .test_checkpoints import assert_tree_equal, saved
from .test_search_ppo_collection import one_thread


def test_preset():
    old = Options(purpose="production", schedule=Schedule(network_rows=264), trainer="vectorized",
                  microbatch=4, reduce_sync=True, reuse_tables=True)
    new = PPO3Options()
    assert asdict(new) == asdict(old)
    assert old.settings.value_weight == TrainSettings().value_weight == 1
    assert new.settings == replace(old.settings, value_weight=0.)
    assert new.manifest != old.manifest
    with pytest.raises(ValueError):
        LossWeights(1., 0.)
    for bad in (-1, False, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            TrainSettings(value_weight=bad)


@pytest.fixture(scope="module")
def fixture_game(tmp_path_factory, saved):
    device = os.getenv("PPO3_DEVICE", "cpu")
    if device == "cuda:0":
        from chess_rl.runtime import configure
        from chess_rl.training.ppo2_gate import check_operations
        configure(device)
        check_operations(device)
    rows = 264 if device == "cuda:0" else 16
    path = saved["path"]
    evaluator = RealEvaluator(path, device=device, fixed_batch_size=rows)
    game = collect_game(tmp_path_factory.mktemp("moves"), evaluator, _sha256(path), seed=32, beta=.2,
                        start=make_state("7k/8/8/8/8/8/R7/K7 w - - 98 15"), sample_plies=30)
    assert len(game.traces) == 2
    return device, replace(game, collection_batch_size=rows)


def test_search_only_gradients(saved, fixture_game):
    device, game = fixture_game
    rows = game.collection_batch_size
    samples = game_samples(game)
    assert samples[0].advantage != 0
    assert all(t.terminal_reason for t in samples[-1].trace.traversals)

    def update(mode, batch, weight=0.):
        model = load_inference(saved["path"], device=device).model
        opt = torch.optim.Adam(model.parameters(), **ADAM)
        grad, calls, timing = {}, [], {}
        model.register_forward_pre_hook(lambda _, args: calls.append(len(args[0])))
        opt.register_step_pre_hook(lambda *_: grad.update(
            {n: p.grad.detach() for n, p in model.named_parameters() if p.grad is not None}))
        options = dict(leaf_batch_size=rows, clip_epsilon=.2, value_weight=weight, timing=timing,
                       activation_checkpointing=False, check_behavior=True)
        if mode == "vectorized":
            with update_owner(mode, 4, workers=0, prefetch=4, cache_bytes=0, dense=False,
                              reduce_sync=True, reuse_tables=True) as run:
                metrics = run(model, opt, batch, **options)
            assert timing["outcome_calls"] == (len(batch) if weight else 0)
            if not weight:
                assert metrics["value_head_gradient_norm"] > 0
        else:
            if mode == "prepared":
                options["prepared"] = [prepare_move(s.trace) for s in batch]
            metrics = update_minibatch(model, opt, batch, **options)
        assert calls.count(1) == (len(batch) if weight else 0)
        assert metrics["max_abs_ratio_deviation"] <= 1e-6
        assert (metrics["outcome_loss"] > 0) == bool(weight)
        return metrics, grad

    reference, expected = update("reference", samples)
    for prefix in ("backbone.", "policy_head.", "wdl_head."):
        assert any(g.abs().max() > 0 for n, g in expected.items() if n.startswith(prefix))
    for mode in ("prepared", "vectorized"):
        metrics, grad = update(mode, samples)
        torch.testing.assert_close(reference["ppo_loss"], metrics["ppo_loss"], **TOLERANCE)
        diff = compare_gradients(expected, grad)
        print(mode, diff, "ratio error", metrics["max_abs_ratio_deviation"])
    print("search-only WDL gradient norm", metrics["value_head_gradient_norm"])
    changed = [replace(s, outcome_class=0) for s in samples]
    assert_tree_equal(grad, update("vectorized", changed)[1])
    supervised = update("vectorized", samples, 1.)[1]
    assert any(not torch.equal(grad[n], g) for n, g in supervised.items() if n.startswith("wdl_head."))

    # Negative control only. Remove the leaf-to-Q path from the same forced tree.
    model = load_inference(saved["path"], device=device).model
    trace = samples[0].trace
    plan = prepare_vector(trace)
    priors, values = network(model, plan.decode(), plan.legal_ids, rows, False)
    control = evaluate_tree(trace, plan, priors, values.detach())
    control.ppo_loss(samples[0].advantage, clip_epsilon=.2).backward()
    assert all(p.grad is None for p in model.wdl_head.parameters())
    assert any(p.grad is not None for p in model.policy_head.parameters())


def test_two_pass_resume_with_terminal_only_batch(tmp_path, saved, fixture_game):
    device, game = fixture_game
    settings = TrainSettings(batch_size=1, leaf_batch_size=game.collection_batch_size, value_weight=0.)

    def replay(folder, stop=None):
        with update_owner("vectorized", 4, workers=0, prefetch=4, cache_bytes=1 << 20, dense=False,
                          reduce_sync=True, reuse_tables=True) as update:
            return train_batch(tmp_path / folder, {"g": game}, load_inference(saved["path"], device=device),
                               game.checkpoint_sha256, settings, stop_after_updates=stop, retain=True,
                               replay_mode="vectorized", update=update)[1]

    straight = replay("straight")
    replay("resume", 2)
    resumed = replay("resume")
    a, b = [torch.load(p, map_location="cpu", weights_only=True) for p in (straight, resumed)]
    assert_tree_equal(a["model_state"], b["model_state"])
    for key in ("optimizer", "ppo_order", "progress"):
        assert_tree_equal(a["training"][key], b["training"][key])
    frozen, restored = continuation(resumed, device)
    assert restored.weights.wdl == 0 and restored.progress.step == 4
    assert restored.ppo_order.pass_index == 1 and restored.ppo_order.cursor == 2
    assert b["training"]["wdl_steps"] == 2
    assert_tree_equal(frozen.model.state_dict(), restored.model.state_dict())
    logs = [_read(p) for p in sorted(resumed.parent.glob("update-*.json"))]
    assert [r["pass_index"] for r in logs] == [0, 0, 1, 1]
    assert sum(r["value_head_gradient_norm"] == 0 for r in logs) == 2
