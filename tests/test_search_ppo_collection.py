"""Queued PPO trace routing, recovery, timing boundaries and failure reporting."""
from copy import deepcopy

import pytest

torch = pytest.importorskip("torch")

from chess_rl.search.ppo import MoveTrace
from chess_rl.selfplay import _read, _write
from chess_rl.selfplay_batching import collector_for
from chess_rl.selfplay_campaign import _sha256
from chess_rl.selfplay_execution import Execution
from chess_rl.training.search_ppo_collection import collect_queued_games
from scripts import benchmark_search_ppo_collection as bench
from .test_checkpoints import saved


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def queue_plan(saved, batch_size):
    execution = Execution(mode="batched", batch_size=batch_size, workers=1, games_per_worker=24)
    return dict(checkpoint=dict(path=str(saved["path"]), sha256=_sha256(saved["path"])), device="cpu",
                execution=execution.to_dict())


@pytest.mark.parametrize("batch_size", [1, 16])
def test_queued_recovery_against_each_games_isolated_trace(tmp_path, saved, batch_size):
    plan = queue_plan(saved, batch_size)
    report = bench.recovery_probe(tmp_path, plan)
    assert report["passed"] and len(report["matches_isolated_game"]) == 2
    other = queue_plan(saved, 16 if batch_size == 1 else 1)
    with collector_for(other) as (collector, checkpoint), pytest.raises(ValueError, match="settings changed"):
        collect_queued_games(tmp_path / "resumed", other, bench.game_list(2, True),
                             collector, checkpoint, beta=bench.BETA)


def test_fill_uses_network_requests_and_audit_reports_recorded_ratio_error(tmp_path, saved):
    plan = queue_plan(saved, 16)
    jobs = bench.game_list(2, True)
    with collector_for(plan, warmup_forwards=2) as (collector, checkpoint):
        start, games = collect_queued_games(tmp_path, plan, jobs, collector, checkpoint, beta=bench.BETA)
        metrics = collector.metrics
        # Every root and first nonterminal expansion submits exactly one real request.
        expected = 0
        for game in games:
            for ply in range(game["plies"]):
                record = _read(tmp_path / game["game_id"] / f"move-{ply:04d}.json")
                expected += 1 + sum(t["expanded_leaf"] and t["terminal_reason"] is None
                                    for t in record["traversals"])
        assert sum(n * k for k, n in metrics["forward_fill"].items()) == expected == metrics["requests"]
        assert sum(metrics["forward_fill"].values()) * 16 - expected == metrics["padded_slots"]
        assert set(metrics["forward_fill"]) <= {1, 2}
        rates = bench.collection_rates(start, games)
        initial = bench.audit(tmp_path, games, checkpoint.model)
        assert initial["root_vectors_checked"] == rates["total_real_moves"]
        assert initial["replay_forward_shapes"][0]["shape"] == [1, 64, 128]

        # Preserve the budget but move visits to another root edge.
        sample = initial["samples"][0]
        path = tmp_path / sample["game_id"] / f"move-{sample['ply']:04d}.json"
        record = _read(path)
        corrupt = deepcopy(record)
        edge = corrupt["traversals"][0]["choices"][0]["move_id"]
        corrupt["root_visits"][edge] -= 1
        corrupt["root_visits"][(edge + 1) % len(corrupt["root_visits"])] += 1
        with pytest.raises(ValueError, match="root visit vector"):
            MoveTrace.from_dict(corrupt).validate_budget()

        # Only this sample's stored behavior probability changes.
        record["traversals"][0]["choices"][0]["old_log_prob"] -= 0.1
        _write(path, record, replace=True)
        failed = bench.audit(tmp_path, games, checkpoint.model, collection_size=16)
        assert not failed["passed"] and failed["max_abs_ratio_error"] > .1
        assert failed["decisions_checked"] == initial["decisions_checked"]
        assert failed["failures"][0]["file"] == str(path.relative_to(tmp_path))
        assert failed["diagnostic_forward_shapes"][0]["shape"] == [16, 64, 128]
        assert not failed["samples"][0]["collection_shape_diagnostic"]["passed"]
        assert _read(path) == record


def test_throughput_integrates_wall_clock_and_counts_moves_by_active_games():
    # Sixteen threads overlap during [1, 3]; a final game ends at t=7.
    games = [dict(started=1., finished=3., move_times=[2.], plies=1) for _ in range(15)]
    games.append(dict(started=1., finished=7., move_times=[2., 5.], plies=2))
    report = bench.collection_rates(0., games)
    assert report["total_real_moves"] == 17
    assert report["moves_per_second"] == 17 / 7
    assert report["phases"]["at_least_16_active"] == dict(seconds=2., moves=16, moves_per_second=8.)
    assert report["phases"]["tail"] == dict(seconds=4., moves=1, moves_per_second=.25)
    assert report["phases"]["ramp_up"] == dict(seconds=1., moves=0, moves_per_second=0.)
    games[0]["move_times"] = []
    with pytest.raises(ValueError, match="fresh"):
        bench.collection_rates(0., games)


@pytest.mark.parametrize("batch_size", [1, 16])
def test_separate_profile_captures_game_and_owner(tmp_path, saved, batch_size):
    jobs = bench.game_list(2, True)
    report = bench.profile_window(tmp_path, queue_plan(saved, batch_size), jobs, bench.BETA)
    assert report["opening_moves"] == len(jobs)
    assert 0 < report["owner_forwards_profiled"] <= 32
    assert report["game_thread"]["by_self"]
    stages = report["owner_stages"].values()
    assert all(0 < s["thread_cpu_seconds"] <= s["wall_seconds"] + .001 for s in stages)
    assert sum(s["wall_seconds"] for s in stages) == pytest.approx(report["owner_sample_wall_seconds"])
    assert 0 < report["game_thread"]["thread_cpu_seconds"] <= report["wall_seconds"] + .001
    assert report["network_cuda_ms"] is None
    assert all(len(list((tmp_path / job["game_id"]).glob("move-*.json"))) == 1 for job in jobs)
