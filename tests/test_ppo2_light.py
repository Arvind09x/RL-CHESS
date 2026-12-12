from dataclasses import replace

import pytest
import torch

from chess_rl.adapter import make_state
from chess_rl.search.real_evaluator import RealEvaluator
from chess_rl.selfplay_campaign import _sha256
from chess_rl.training.search_ppo import collect_game, game_samples
from scripts import ppo2_light_trials as light
from scripts.benchmark_search_ppo_replay import compare_losses
from .test_checkpoints import saved
from .test_search_ppo_collection import one_thread


@pytest.fixture(scope="module")
def games(saved, tmp_path_factory):
    ev = RealEvaluator(saved["path"], fixed_batch_size=16)
    game = collect_game(tmp_path_factory.mktemp("light"), ev, _sha256(saved["path"]), seed=32,
                        beta=.20, start=make_state("7k/8/8/8/8/8/R7/K7 w - - 97 15"), sample_plies=30)
    return {"game": replace(game, collection_batch_size=16)}


def test_complete_targets_before_sampling(games):
    sample, batches = light.sample_games(games, False, 2)
    assert sample == light.sample_games(games, False, 2)[0]
    assert sorted(sample["indices"][0]) == sorted(sample["indices"][1])
    assert set(map(id, batches[0])) == set(map(id, batches[1]))
    pool = game_samples(games["game"])
    for row in sample["selected"]:
        assert row["advantage"] == pool[row["ply"]].advantage
    with pytest.raises(ValueError, match="128 moves"):
        light.sample_games(games, True)
    with pytest.raises(ValueError, match="16 recorded"):
        light.sample_games({"game": replace(games["game"], collection_batch_size=32)}, False, 1)


def test_disposable_partial_and_cache(games, saved, monkeypatch):
    _, batches = light.sample_games(games, False, 3)
    limits = dict(workers=0, prefetch=4, cache_bytes=1 << 24)
    fresh = light.fresh
    initial = []

    def capture(*args):
        model, adam = fresh(*args)
        assert not adam.state
        initial.append((torch.get_rng_state(), next(model.parameters()).detach().clone()))
        return model, adam

    monkeypatch.setattr(light, "fresh", capture)
    results = []
    for v in (light.BASE, light.Variant(2, "compressed"), light.Variant(2, "dense")):
        passes = light.trial(batches, v, "cpu", limits, checkpoint=saved["path"])["passes"]
        assert [p["metrics"]["moves"] for p in passes] == [3, 3]
        assert [p["timing"]["cache_hits"] for p in passes] == [0, 3]
        results.append(passes)
    for i in (1, 2):
        torch.testing.assert_close(initial[i], initial[0], rtol=0, atol=0)
        for a, b in zip(results[0], results[i], strict=True):
            compare_losses(a["metrics"], b["metrics"])
