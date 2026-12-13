"""Fixed-row PPO-2 integration without a CUDA device or external checkpoint."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from chess_rl.adapter import Evaluation, encode_position, legal_mask, make_state
from chess_rl.search.ppo import record_move
from chess_rl.search.shared_inference import FrozenOwner
from chess_rl.selfplay import _read, _write
from chess_rl.selfplay_campaign import _sha256
from chess_rl.selfplay_execution import session_runtime
from chess_rl.training import search_ppo_fast as fast
from chess_rl.training.ppo2_collection import Schedule, collection_plan, game_jobs
from chess_rl.training.ppo2_run import Options
from chess_rl.training.ppo2_update import update_owner
from chess_rl.training.search_ppo import MoveSample, load_completed_game
from scripts.ppo2_light_trials import options
from scripts.ppo2_light_report import report_264
from .test_ppo2_focus import Tiny
from .test_search_ppo_collection import one_thread


def test_split_dimensions_and_guards():
    legacy = collection_plan("p", "sha", "cpu", Schedule(rows=32))
    assert session_runtime("cpu", legacy)["batch_size"] == 32
    schedule = Schedule(network_rows=264)
    opts = Options(schedule=schedule, trainer="vectorized", microbatch=4, reduce_sync=True, reuse_tables=True)
    assert opts.settings.leaf_batch_size == 264 and opts.settings.batch_size == 128
    plan = collection_plan("p", "sha", "cpu", schedule)
    assert plan["execution"] == collection_plan("p", "sha", "cpu", Schedule())["execution"]
    assert plan["dispatch_rows"] == 16 and plan["max_active_games"] == 48
    for change in (dict(rows=32, network_rows=16), dict(network_rows=263), dict(network_rows=264.)):
        with pytest.raises(ValueError):
            Schedule(**change)
    for change in (dict(dispatch_rows=32), dict(network_rows=8)):
        with pytest.raises(ValueError):
            session_runtime("cpu", plan | change)
    for change in (dict(recompute=True), dict(trainer="prepared", microbatch=1)):
        with pytest.raises(ValueError):
            replace(opts, **change)
    for field in ("reduce_sync", "reuse_tables"):
        assert replace(opts, **{field: False}).execution_identity != opts.execution_identity


def test_poisoned_padding_and_live_outputs():
    owner = FrozenOwner(SimpleNamespace(model=Tiny()), 264)
    state = make_state("7k/8/8/8/8/8/R7/K7 w - - 96 15")
    pair = encode_position(state).features, legal_mask(state)
    for n in (16, 5, 1):
        owner.inputs.host_features.fill(np.nan)
        owner.inputs.host_masks.fill(False)
        out = owner.forward([pair] * n)
        assert out.shape == (n, 4355)
        assert np.all(out[:, :4352][:, ~pair[1]] == 0)
        assert np.all(owner.inputs.host_features[n:] == owner.inputs.pad_features)
        assert np.all(owner.inputs.host_masks[n:] == owner.inputs.pad_mask)


def test_threshold_tail_and_journal_guard(tmp_path, monkeypatch):
    path = tmp_path / "mock"
    path.write_bytes(b"fixture")
    sha = _sha256(path)
    plan = collection_plan(path, sha, "cpu", Schedule(1, 17, 17, network_rows=264))
    plan["execution"]["max_wait_ms"] = 2000  # isolate threshold from deadline on slow CI
    jobs = game_jobs(0)[:17]
    for i, job in enumerate(jobs):
        job.update(initial_fen=f"7k/8/8/8/8/8/R7/K7 w - - {98 if i == 0 else 99} 15",
                   history_complete=False)
    model = Tiny()
    calls = []
    model.register_forward_pre_hook(lambda _, args: calls.append(len(args[0])))
    monkeypatch.setattr(fast, "load_inference", lambda *a, **k: SimpleNamespace(model=model, checkpoint_id="tiny"))
    result = fast.collect_fast(tmp_path, plan, jobs, beta=.20, sample_plies=30)
    assert result["dispatches"]["threshold"] == 1 and result["dispatches"]["all_waiting"] > 0
    assert result["forward_fill"][1] > 0 and result["tail_seconds"] > 0
    assert calls == [264] * (2 + result["network_calls"])
    assert result["requests"] + result["padding_rows"] == 264 * (len(calls) - 2)
    folder = tmp_path / "game-001"
    game = load_completed_game(folder, sha, "tiny")
    assert game.collection_batch_size == 264
    assert result["requests"] == 16 + sum(1 + sum(t.expanded_leaf and t.terminal_reason is None
                                                  for t in m.traversals) for m in game.traces)
    setting = folder / "collection.json"
    saved = _read(setting)
    saved["execution"]["runtime"]["network_rows"] = 16
    _write(setting, saved, replace=True)
    with pytest.raises(ValueError, match="disagree"):
        load_completed_game(folder, sha, "tiny")


def test_fully_expanded_and_partial_groups():
    def uniform(states):
        return [Evaluation(mask / mask.sum(), [1/3] * 3, 0.) for mask in map(legal_mask, states)]

    samples = [MoveSample(record_move(make_state(), uniform, seed=i, beta=.2), True, .1, 1, 264)
               for i in range(5)]
    model = Tiny()
    seen, calls = [], []
    model.register_forward_pre_hook(lambda _, args: calls.append(len(args[0])))
    adam = torch.optim.Adam(model.parameters(), lr=1e-5)
    with update_owner("vectorized", 4, workers=0, prefetch=4, dense=False, cache_bytes=0,
                      reduce_sync=True, reuse_tables=True) as update:
        with pytest.raises(ValueError, match="recorded network shape"):
            update(model, adam, samples, **options(0))
        assert not adam.state and not calls
        opts = options(0, 264)
        metrics = update(model, adam, samples, observe=lambda s, _: seen.append(s), **opts)
    assert metrics["max_abs_ratio_deviation"] <= 1e-6 and seen == samples
    assert calls == [264, 264, 1, 1, 1, 1, 264, 1]
    timing = opts["timing"]
    assert timing["microbatches"] == [dict(moves=4, fills=[264, 252]), dict(moves=1, fills=[129])]
    assert timing["search_calls"] == 3 and timing["padding_rows"] == 147 and timing["outcome_calls"] == 5


def test_target_schedule_stops_and_resumes(tmp_path, monkeypatch):
    from scripts import ppo2_light_screen as runner
    spec = dict(real=True, runtime=dict(device="cpu"), collector="scaled264", source="s", plan=dict(checkpoint={}))
    monkeypatch.setattr(runner, "sample_games", lambda *a, **k: (dict(rows=k["rows"]), [[None] * 128] * 2))
    monkeypatch.setattr(runner, "verify_files", lambda *a: None)
    calls = []

    def fake(_, v, device, limits, oracle, checked):
        calls.append((v.label, checked))
        return dict(ok=True, seconds=1., verification=["gate"])

    def run(name):
        return runner.screen(tmp_path, tmp_path / name, dict(revision="r"), {}, spec,
                             limits={}, repeats=3, moves=128)
    monkeypatch.setattr(runner, "execute", fake)
    config, records, _ = run("good")
    assert config["sample"]["rows"] == 264 and len(records) == 3
    assert [v for v, _ in calls] == ["compressed-4-sync-tables"] * 3
    assert [gate for _, gate in calls] == [None, ["gate"], ["gate"]]
    run("good")
    assert len(calls) == 3
    monkeypatch.setattr(runner, "execute", lambda *a: dict(ok=False, detail="ratio"))
    with pytest.raises(ValueError, match="ratio"):
        run("bad")
    assert len(list((tmp_path / "bad").glob("pair-*.json"))) == 1


def test_projection_and_interrupted_run(tmp_path):
    info = dict(network_calls=2, padding_rows=506, requests=22, dispatches={"deadline": 2},
                latency_ms=dict(mean=9., median=9., p95=9.), tail_seconds=1.)
    manifest = dict(inference=info, collection_seconds=650., moves=4435, games_per_hour=265.,
                    moves_per_second=6.82, elapsed_seconds=650., mean_rows=11., resumed=False)
    timing = dict(microbatches=[dict(moves=4, fills=[264, 252])], search_calls=2, padding_rows=12,
                  outcome_calls=4, cache_hits=0, cache_misses=4, cache_evictions=0, cache_peak_bytes=100,
                  preparation_worker_seconds=.1, preparation_wait_seconds=.01)
    checked = dict(profile=dict(replay_seconds=3., backward_seconds=5., adam_seconds=.1),
                   parameter_tensors=215, max_abs_gradient_difference=0., metrics=dict(max_abs_ratio_deviation=0.))
    records = {i: dict(ok=True, seconds=n, passes=[dict(timing=timing, seconds=n/2)] * 2,
                       verification=[checked] * 2, allocated=None, reserved=None, tree_rss=None,
                       process_peak_rss=100, gpu_utilization=None) for i, n in enumerate([26., 25., 24.])}
    report_264(tmp_path, manifest, {}, records, dict(passed=True))
    report = _read(tmp_path / "results.json")
    assert report["stats"]["assessment"] == "Target range"
    assert report["stats"]["max_calls"] == 2
    assert report["projections"]["ten_cost"] == pytest.approx((650 + 4435 / 128 * 25) / 360 * 2.82)
    assert not report["projections"]["within_four_hours"]
    report_264(tmp_path, manifest | dict(collection_seconds=None, resumed=True), {}, records, dict(passed=True))
    assert _read(tmp_path / "results.json")["projections"] == {}


def test_gate_requires_same_runtime_and_settings(tmp_path, monkeypatch):
    from dataclasses import asdict
    from chess_rl.evaluation.matches import digest
    from scripts import ppo2_264 as bench
    monkeypatch.setattr(bench, "specification", lambda device, *_: dict(device=device, source="fixed"))
    with pytest.raises(ValueError, match="missing"):
        bench.require_short(tmp_path, "cpu")
    path = tmp_path / "acceptance.json"
    gate = dict(passed=True, spec=digest(dict(device="cpu", source="fixed")),
                variant=asdict(bench.CANDIDATE), limits=bench.LIMITS)
    _write(path, gate)
    assert bench.require_short(tmp_path, "cpu") == gate
    with pytest.raises(ValueError, match="short acceptance"):
        bench.require_short(tmp_path, "cuda:0")
    _write(path, gate | dict(variant=dict(size=1)), replace=True)
    with pytest.raises(ValueError, match="short acceptance"):
        bench.require_short(tmp_path, "cpu")


def test_full_verifier_264_partial_minibatches(tmp_path, monkeypatch):
    from chess_rl.training.search_ppo import collect_game
    from scripts import verify_ppo2

    class Small(Tiny):
        def __init__(self):
            super().__init__()
            self.wdl_head = torch.nn.Linear(3, 3, bias=False)
            torch.nn.init.eye_(self.wdl_head.weight)

        def forward(self, x):
            policy, values = super().forward(x)
            return policy, self.wdl_head(values)

    def uniform(states):
        return [Evaluation(mask / mask.sum(), [1/3] * 3, 0.) for mask in map(legal_mask, states)]

    uniform.checkpoint = SimpleNamespace(checkpoint_id="small")
    game = collect_game(tmp_path, uniform, "sha", seed=32, beta=.2, sample_plies=30,
                        start=make_state("7k/8/8/8/8/8/R7/K7 w - - 97 15"))
    monkeypatch.setattr(verify_ppo2, "load_inference", lambda *a, **k: SimpleNamespace(model=Small().eval()))
    result = verify_ppo2.paired(None, {"game": replace(game, collection_batch_size=264)}, "cpu",
                               4, batch_size=2, reduce_sync=True, reuse_tables=True)
    assert result["rows"] == 264 and result["max_frozen_error"] <= 1e-6
    assert [s["moves"] for s in result["steps"]] == [2, 1, 2, 1]
    assert all(s["parameter_tensors"] == 2 for s in result["steps"])
