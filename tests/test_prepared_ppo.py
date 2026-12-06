"""Exact inputs and chronological gradients on a saved search with promotion edges."""
from dataclasses import replace

import pytest
import torch

from chess_rl.adapter import make_state
from chess_rl.search.ppo import record_move, replay_move
from chess_rl.search.prepared_ppo import prepare_move, replay_prepared
from chess_rl.search.real_evaluator import RealEvaluator
from .test_checkpoints import saved
from .test_search_ppo_collection import one_thread


@pytest.mark.parametrize("recompute", [False, True])
def test_prepared_promotion_and_current_weight_gradients(saved, recompute):
    evaluator = RealEvaluator(saved["path"], fixed_batch_size=16)
    model = evaluator.checkpoint.model
    trace = record_move(make_state("7k/P7/8/8/8/8/7p/K7 w - - 99 80"), evaluator, seed=11, beta=.35)
    plan = prepare_move(trace)
    opts = dict(leaf_batch_size=16, pad_leaf_batches=True, activation_checkpointing=recompute)
    for frozen in (True, False):
        if not frozen:
            with torch.no_grad():
                for p in model.wdl_head.parameters():
                    p.add_(.01)
        reference = replay_move(trace, model, **opts)
        actual = replay_prepared(plan, model, **opts)
        assert actual.root_visits == reference.root_visits == trace.root_visits
        torch.testing.assert_close(actual.ratios, reference.ratios, atol=1e-6, rtol=1e-5)
        if frozen:
            assert (actual.ratios.detach() - 1).abs().max() <= 1e-6
        else:
            assert (actual.ratios.detach() - 1).abs().max() > 1e-6
        for a, b in zip(*(torch.autograd.grad(r.ppo_loss(.7, clip_epsilon=.2), tuple(model.parameters()))
                          for r in (reference, actual)), strict=True):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    bad = replace(trace.traversals[0], expanded_leaf=False)
    with pytest.raises(ValueError, match="recorded leaf"):
        prepare_move(replace(trace, traversals=(bad, *trace.traversals[1:])))


def test_benchmark_prices_preparation_once_and_excludes_failed_variant():
    from scripts.benchmark_rollout_replay import MODES, summarize

    rows = []
    for epoch in range(2):
        for size in (16, 2):
            timings = {mode: dict(moves=size, update_seconds=size * cost, replay_seconds=1., backward_seconds=1.)
                       for mode, cost in zip(MODES, (3, 2, 1), strict=True)}
            rows.append(dict(pass_index=epoch, **timings))
    report = dict(cpu_fixture=False, timings=rows, updates_per_pass=169,
                  historical_rollout=dict(timing=dict(fresh_rollout=True, elapsed_seconds=20000.)),
                  eligible={"prepared": True, "prepared-root": False},
                  cache=dict(selected_preparation_seconds=3., full_preparation_seconds=100.))
    summarize(report)
    assert report["measured"]["prepared"]["cold_sample_seconds"] == 75
    assert report["projected"]["prepared"]["projected_seconds_saved"] == 2 * 2690 - 100
    assert report["recommended_mode"] == "prepared"
