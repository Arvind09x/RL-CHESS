import numpy as np
import pytest
import torch

from chess_rl.adapter import make_state
from chess_rl.search.ppo import record_move, replay_move
from chess_rl.search.real_evaluator import RealEvaluator
from chess_rl.search.vector_ppo import prepare_vector, replay_vector
from scripts.benchmark_search_ppo_replay import TOLERANCE
from .test_checkpoints import saved
from .test_search_ppo_collection import one_thread


@pytest.mark.parametrize("fen", [
    "7k/P7/8/8/8/8/7p/K7 w - - 99 80",
    "7k/5K2/8/8/8/8/8/R7 b - - 99 15",
    "7k/8/5KQ1/8/8/8/8/8 w - - 96 15",
])
def test_vector_replay(saved, fen):
    evaluator = RealEvaluator(saved["path"], fixed_batch_size=16)
    model = evaluator.checkpoint.model
    trace = record_move(make_state(fen), evaluator, seed=11, beta=.20)
    plan = prepare_vector(trace)
    if "P7" in fen:
        assert any(c.move_id >= 4096 for t in trace.traversals for c in t.choices)
    elif "5K2" in fen:
        assert len(plan.legal_ids[0]) == 1
        assert sum(t.terminal_reason == "FIFTY_MOVES" and not t.expanded_leaf for t in trace.traversals) == 127
    else:
        assert any(t.terminal_reason == "CHECKMATE" for t in trace.traversals)
        assert max(map(lambda t: len(t.choices), trace.traversals)) >= 2
    assert not np.any(plan.counts[0])
    for updated in (False, True):
        if updated:
            with torch.no_grad():
                for p in model.wdl_head.parameters():
                    p.add_(.01)
        reference = replay_move(trace, model, leaf_batch_size=16, pad_leaf_batches=True,
                                activation_checkpointing=False)
        actual = replay_vector(trace, plan, model, 16, recompute=updated)
        assert actual.root_visits == reference.root_visits
        for key in ("log_probs", "ratios"):
            torch.testing.assert_close(getattr(actual, key), getattr(reference, key), **TOLERANCE)
        if not updated:
            assert (actual.ratios.detach() - 1).abs().max() <= 1e-6
        for advantage in (-.7, .7):
            def gradients(replay):
                return torch.autograd.grad(replay.ppo_loss(advantage, clip_epsilon=.2),
                                           tuple(model.parameters()), retain_graph=True, allow_unused=True)
            for a, b in zip(gradients(reference), gradients(actual), strict=True):
                torch.testing.assert_close(a, b, **TOLERANCE)
