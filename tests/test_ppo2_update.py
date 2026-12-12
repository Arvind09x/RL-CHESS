from dataclasses import replace

import pytest
import torch

from chess_rl.adapter import make_state
from chess_rl.search.ppo import record_move
from chess_rl.search.real_evaluator import RealEvaluator
from chess_rl.selfplay_campaign import _sha256
from chess_rl.training.search_ppo import collect_game, game_samples, MoveSample, update_minibatch
from chess_rl.training.ppo2_update import update_owner
from chess_rl.training.vector_ppo import Preparation, vector_update
from scripts.benchmark_search_ppo_replay import ADAM, TOLERANCE, compare_gradients, compare_losses
from scripts.verify_ppo2 import paired
from .test_checkpoints import saved
from .test_search_ppo_collection import one_thread


def test_parallel_two_pass_partial(saved, tmp_path):
    ev = RealEvaluator(saved["path"], fixed_batch_size=16)
    game = collect_game(tmp_path, ev, _sha256(saved["path"]), seed=32, beta=.20,
                        start=make_state("7k/8/8/8/8/8/R7/K7 w - - 97 15"), sample_plies=30)
    game = replace(game, collection_batch_size=16)
    result = paired(saved["path"], {"game": game}, "cpu", 2, batch_size=2, workers=2)
    assert [s["moves"] for s in result["steps"]] == [2, 1, 2, 1]
    assert result["max_frozen_error"] <= 1e-6


@pytest.fixture(scope="module")
def sixteen(saved):
    ev = RealEvaluator(saved["path"], fixed_batch_size=16)
    return [MoveSample(record_move(make_state("7k/8/8/8/8/8/R7/K7 w - - 99 15"), ev,
                                   seed=i, beta=.20), True, (-1.)**i, 1, 16) for i in range(16)]


def test_replay_sizes_and_eviction(saved, sixteen):
    options = dict(leaf_batch_size=16, clip_epsilon=.2, value_weight=1., check_behavior=True,
                   activation_checkpointing=False, timing={})

    def step(update):
        model = RealEvaluator(saved["path"]).checkpoint.model
        optimizer = torch.optim.Adam(model.parameters(), **ADAM)
        gradients = {}
        optimizer.register_step_pre_hook(lambda *_: gradients.update(
            {k: p.grad.detach() for k, p in model.named_parameters()}))
        metrics = update(model, optimizer, sixteen, **options)
        return metrics, gradients, model.state_dict(), optimizer.state_dict()

    ref = step(update_minibatch)
    for n in (1, 2, 4, 8, 16):
        with update_owner("vectorized", n, workers=0, prefetch=2, cache_bytes=1, dense=n > 2) as run:
            actual = step(run)
        assert actual[0]["global_gradient_norm"] > 0
        compare_losses(ref[0], actual[0])
        compare_gradients(ref[1], actual[1])
        torch.testing.assert_close(ref[2:], actual[2:], **TOLERANCE)

    with Preparation(workers=0, prefetch=2, cache_bytes=200_000, dense=True) as cpu:
        for _ in cpu.ordered(sixteen):
            assert cpu.used <= cpu.limit
        assert 0 < len(cpu.cache) < len(sixteen)
        list(cpu.ordered(sixteen[-1:]))
        assert cpu.hits == 1


@pytest.mark.parametrize("error", [ValueError, torch.cuda.OutOfMemoryError])
def test_fail_before_adam(saved, sixteen, error):
    model = RealEvaluator(saved["path"]).checkpoint.model
    opt = torch.optim.Adam(model.parameters(), **ADAM)
    before = [p.detach().clone() for p in model.parameters()]
    samples = sixteen[:2]

    def fail(sample, replay):
        if sample is samples[1]:
            if error is ValueError:
                replay.ratios.detach()[0] += 2e-6
            else:
                raise error("simulated OOM after first backward")

    with Preparation(workers=0, prefetch=2, cache_bytes=0, dense=False) as cpu:
        with pytest.raises(error):
            vector_update(model, opt, samples, preparation=cpu, microbatch=1, leaf_batch_size=16,
                          clip_epsilon=.2, value_weight=1., check_behavior=True,
                          activation_checkpointing=False, timing={}, observe=fail)
    assert not opt.state
    assert all(p.grad is None and torch.equal(x, p) for x, p in zip(before, model.parameters()))
