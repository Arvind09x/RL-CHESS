import multiprocessing

import numpy as np
import pytest

from chess_rl.selfplay_campaign import _sha256
from chess_rl.training.ppo2_collection import Schedule, collection_plan, compare_games, game_jobs
from chess_rl.training.search_ppo_fast import collect_fast
from chess_rl.training.search_ppo_run import fast_plan, open_games
from .test_checkpoints import saved
from .test_search_ppo_collection import one_thread


def test_scaled_plan_and_schedule():
    assert collection_plan("p", "sha", "cpu") == fast_plan("p", "sha", "cpu")
    scaled = collection_plan("p", "sha", "cpu", Schedule())
    assert scaled["max_active_games"] == 48
    queue = scaled["execution"]
    assert (queue["workers"], queue["games_per_worker"], queue["batch_size"]) == (12, 4, 16)
    assert len({j["seed"] for r in range(10) for j in game_jobs(r)}) == 480
    with pytest.raises(ValueError):
        Schedule(workers=1)


def test_schedule_independence_and_restart(tmp_path, saved):
    path = saved["path"]
    sha = _sha256(path)
    jobs = game_jobs(0, fixture=True)
    jobs[0].update(opening=["a2b2"], initial_fen="7k/8/8/8/8/8/R7/K7 w - - 96 15", seed=4)

    def play(directory, schedule, **kwargs):
        plan = collection_plan(path, sha, "cpu", schedule)
        report = collect_fast(directory, plan, jobs, beta=.20, sample_plies=30, **kwargs)
        assert report["inference_owners"] == 1
        return open_games(directory, report, sha)

    current = play(tmp_path / "current", None)
    schedule = Schedule(2, 1, 2)
    root = tmp_path / "scaled"
    before = set(multiprocessing.active_children())
    with pytest.raises(RuntimeError, match="interrupted after"):
        play(root, schedule, stop_at=("game-001", 0))
    assert not set(multiprocessing.active_children()) - before
    first = root / "game-001/move-0000.json"
    checksum = _sha256(first)
    scaled = play(root, schedule)
    assert _sha256(first) == checksum
    compare_games(current, scaled)
    black, white = scaled["game-001"].traces[:2]
    assert black.played_move_id != np.argmax(black.root_visits)
    assert white.played_move_id == np.argmax(white.root_visits)
    for game in scaled.values():
        for trace in game.traces:
            trace.validate_budget()
