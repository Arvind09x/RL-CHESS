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
    assert sample["indices"][0] != sample["indices"][1]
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


def test_input_resume_and_read_only(tmp_path, saved, monkeypatch):
    from scripts import ppo2_light_inputs as inputs
    from chess_rl.selfplay import _read, _write
    monkeypatch.setattr(inputs, "P", saved["path"])
    monkeypatch.setattr(inputs, "P_SHA", _sha256(saved["path"]))
    spec = inputs.specification("cpu", False, "current")
    root = tmp_path / "source"
    with pytest.raises(RuntimeError, match="interrupted"):
        inputs.collect(root, spec, stop_at=("game-001", 0))
    move = root / "game-001/move-0000.json"
    before = _sha256(move)
    with pytest.raises(ValueError, match="manifest"):
        inputs.load(root, spec)
    with pytest.raises(ValueError, match="changed"):
        inputs.collect(root, spec | dict(source="stale"), resume=True)
    manifest = inputs.collect(root, spec, resume=True)
    assert manifest["resumed"] and manifest["collection_seconds"] is None and _sha256(move) == before
    monkeypatch.setattr(inputs, "collect_fast", lambda *_a, **_k: pytest.fail("collected again"))
    assert inputs.collect(root, spec, reuse=True) == manifest
    with pytest.raises(ValueError, match="--reuse"):
        inputs.collect(root, spec)
    with pytest.raises(ValueError, match="outside"):
        with inputs.workspace(root / "bad", "screen.json"):
            pytest.fail("nested output")
    settings = root / "game-001/collection.json"
    changed = _read(settings)
    changed["execution"]["queue"]["batch_size"] = 32
    _write(settings, changed, replace=True)
    with pytest.raises(ValueError, match="row shape"):
        inputs.audit(root, spec)
    with pytest.raises(ValueError, match="changed journal"):
        inputs.load(root, spec)
    with pytest.raises(ValueError, match="missing"):
        inputs.load(tmp_path / "absent", spec)


def test_schedule_failure_and_pairing():
    from scripts.ppo2_light_screen import schedule
    from scripts.ppo2_light_report import summarize
    rows = {}

    def run(stage, v):
        # Fastest elapsed time is a failure and must never win.
        row = dict(stage=stage, label=v.label, ok=v.size != 16, seconds=17 - v.size,
                   passes=[dict(seconds=1.)] * 2)
        rows[stage, v.label] = row
        return row

    best = schedule(2, run)
    assert best == "compressed-8"
    assert list(rows)[-4:] == [("pair-001", "prepared"), ("pair-001", best),
                               ("pair-002", best), ("pair-002", "prepared")]
    assert ("screen", "dense-8") in rows
    assert summarize(rows, best)[0]
    rows["pair-001", "prepared"]["ok"] = False
    assert summarize(rows, best)[0:2] == (False, {})
    assert schedule(2, lambda *args: {"ok": False}) is None


def test_oom_isolated_and_interruption_resumable(monkeypatch):
    from scripts import ppo2_light_screen as screen

    def fail(*args):
        raise torch.cuda.OutOfMemoryError("injected")

    monkeypatch.setattr(screen, "measure", fail)
    result = screen.execute([], light.BASE, "cpu", {}, [], [])
    assert not result["ok"] and "injected" in result["detail"]

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(screen, "measure", interrupt)
    with pytest.raises(KeyboardInterrupt):
        screen.execute([], light.BASE, "cpu", {}, [], [])


def test_serial_gate_and_bad_gradient(saved, games):
    from scripts.ppo2_light_verify import verify
    _, batches = light.sample_games(games, False, 2)
    limits = dict(workers=0, prefetch=4, cache_bytes=1 << 20)
    args = batches, "cpu", limits
    ref = verify(*args, checkpoint=saved["path"])
    steps = verify(*args, light.BASE, ref, checkpoint=saved["path"])
    assert [r["step"] for r in steps] == [1, 2]
    assert steps[0]["metrics"]["max_abs_ratio_deviation"] <= 1e-6
    next(iter(ref[0]["gradients"].values())).add_(1.)
    with pytest.raises(AssertionError):
        verify(*args, light.BASE, ref, checkpoint=saved["path"])


def test_plan_only_and_legacy_defaults(tmp_path, monkeypatch):
    import sys
    from scripts import benchmark_ppo2_light as cli
    from chess_rl.training.ppo2_run import Options
    from chess_rl.training.search_ppo_run import fast_plan
    opts = Options()
    assert opts.schedule is None and opts.trainer == "prepared" and opts.settings.batch_size == 128
    assert fast_plan("p", "sha", "cpu")["execution"]["batch_size"] == 16
    monkeypatch.setattr(sys, "argv", ["light", "--real", "--input", str(tmp_path / "absent")])
    monkeypatch.setattr(cli, "configure", lambda *_: pytest.fail("initialized device"))
    cli.main()
    assert not list(tmp_path.iterdir())


def test_replay_resume_never_collects(tmp_path, games, monkeypatch):
    from scripts import ppo2_light_inputs as inputs, ppo2_light_screen as runner
    from scripts.ppo2_light_report import summarize

    output = tmp_path / "trials"
    calls = []
    monkeypatch.setattr(inputs, "collect_fast", lambda *_a, **_k: pytest.fail("unexpected collection"))
    monkeypatch.setattr(runner, "verify_files", lambda *_: calls.append("audit"))
    spec = dict(real=False, runtime=dict(device="cpu"), source="src", collector="current",
                plan={"checkpoint": {"sha256": "test"}})
    settings = dict(limits={}, repeats=1, moves=2)

    def replay(**kw):
        return runner.screen(tmp_path, output, {"revision": "rev"}, games, spec, **(settings | kw))

    def execute(batches, variant, *args):
        calls.append(variant.label)
        if len(calls) == 2:
            raise KeyboardInterrupt()
        return dict(ok=True, seconds=1., verification=[], passes=[dict(seconds=.5)] * 2)

    monkeypatch.setattr(runner, "execute", execute)
    with pytest.raises(KeyboardInterrupt):
        replay()
    assert calls == ["prepared", "compressed-1", "audit"]
    first = output / "screen-prepared.json"
    before = _sha256(first)
    with pytest.raises(ValueError, match="settings changed"):
        replay(moves=1)
    _, records, best = replay()
    assert _sha256(first) == before and calls.count("prepared") == 2
    assert len(records) == 9 and summarize(records, best)[2] == "Timing ranges overlap"
    calls.clear()
    replay(report_only=True)
    assert calls == ["audit"]
    first.write_text("corrupt")
    with pytest.raises(ValueError, match="corrupt"):
        replay()


def test_real_sample_is_one_full_batch(games):
    pool = {f"game-{i:03d}": games["game"] for i in range(48)}
    sample, batches = light.sample_games(pool, True)
    assert sample["pool"] == 144 and list(map(len, batches)) == [128, 128]
    assert len(set(sample["indices"][0])) == 128
    assert set(sample["indices"][0]) == set(sample["indices"][1])
    assert len({row["game_id"] for row in sample["selected"]}) > 40
