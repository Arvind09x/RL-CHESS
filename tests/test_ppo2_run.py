from dataclasses import replace
import sys

import pytest
import torch

from chess_rl.selfplay import _read
from chess_rl.selfplay_campaign import _sha256
from chess_rl.training import ppo2_run as driver, search_ppo
from chess_rl.training.ppo2_run import Options, Schedule
from scripts.diagnose_ppo_drift import diagnose
from .test_checkpoints import saved, assert_tree_equal
from .test_search_ppo_collection import one_thread


def launch(root, saved, opts, count=1, **kw):
    return driver.run(root, saved["path"], opts, count, sha=_sha256(saved["path"]), **kw)


@pytest.mark.parametrize("schedule", [None, Schedule(2, 1, 2)])
@pytest.mark.parametrize("trainer", ["prepared", "vectorized"])
def test_recovery_matrix(tmp_path, saved, schedule, trainer, monkeypatch):
    opts = Options(device="cpu", schedule=schedule, trainer=trainer, workers=0)
    if trainer == "prepared":
        for mod in ("chess_rl.training.vector_ppo", "chess_rl.search.vector_ppo"):
            monkeypatch.setitem(sys.modules, mod, None)
    collect = driver.collect_fast
    with monkeypatch.context() as patch:
        patch.setattr(driver, "collect_fast", lambda *a, **k: collect(*a, **k, stop_at=("game-001", 0)))
        with pytest.raises(RuntimeError, match="interrupted"):
            launch(tmp_path, saved, opts)
    first = tmp_path / "rollout-0001"
    move = first / "game-001/move-0000.json"
    sha = _sha256(move)
    real = search_ppo._write

    def interrupt(path, value, **kwargs):
        if path.name == "update-000001.json":
            (path.parent / ".pending-interrupted").write_bytes(b"{")
            raise InterruptedError("interrupted write after Adam")
        return real(path, value, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(search_ppo, "_write", interrupt)
        with pytest.raises(InterruptedError):
            launch(tmp_path, saved, opts)
    checkpoint = first / "training/update-000001.pt"
    committed = _sha256(checkpoint)
    assert _read(tmp_path / "failure.json")["error"] == "InterruptedError"
    with pytest.raises(ValueError, match="configuration"):
        launch(tmp_path, saved, replace(opts, recompute=True))
    last = launch(tmp_path, saved, opts)
    assert _sha256(checkpoint) == committed and _sha256(move) == sha
    assert launch(tmp_path, saved, opts) == last
    assert diagnose(tmp_path, 1)["updates"] == 2
    for i in (1, 2):
        row = _read(first / f"training/update-{i:06d}.json")
        assert row["step"] == i and row["global_gradient_norm"] > 0
    payload = torch.load(last, weights_only=True)
    assert all(m["step"].item() == 2 for m in payload["training"]["optimizer"]["state"]["state"].values())
    second = launch(tmp_path, saved, opts, 2)
    assert diagnose(tmp_path, 2)["updates"] == 4
    assert _read(second.parent / "training.json")["source_sha256"] == _sha256(last)
    assert _read(second.parent / "training.json")["prior_optimizer_steps"] == 2
    state = torch.load(second, weights_only=True)["training"]
    assert state["progress"]["step"] == 4
    assert all(m["step"].item() == 4 for m in state["optimizer"]["state"]["state"].values())



def test_fork_after_suspect_rollout(tmp_path, saved, monkeypatch):
    src, dest = tmp_path / "candidate", tmp_path / "fallback"
    old = Options(device="cpu", workers=0, trainer="vectorized", schedule=Schedule(2, 1, 2))
    current = Options(device="cpu", workers=0)
    first = launch(src, saved, old)
    suspect = src / "rollout-0002"
    suspect.mkdir()
    (suspect / "trained.json").write_bytes(b"broken")
    before = {p: _sha256(p) for p in src.rglob("*") if p.is_file()}
    copied = launch(dest, saved, current, fork_from=src, through=1)
    assert _sha256(copied) == _sha256(first)
    assert _read(dest / "ppo2.json")["parent"]["through"] == 1
    end = launch(dest, saved, current, 2)
    assert diagnose(dest, 2)["updates"] == 4
    assert {p: _sha256(p) for p in src.rglob("*") if p.is_file()} == before

    # Independent current/current continuation from exactly the same checkpoint.
    control = tmp_path / "control"
    frozen, previous = driver.continuation(first, "cpu")
    sha = _sha256(first)
    report = driver.collect_fast(control, driver.collection_plan(first, sha, "cpu"),
                                 driver.game_jobs(1, fixture=True), beta=.2, sample_plies=30)
    with driver.update_owner("prepared", 1) as update:
        _, expected = driver.train_batch(control / "training", driver.open_games(control, report, sha),
                                         frozen, sha, current.settings, previous_update=previous,
                                         retain=True, replay_mode="prepared", update=update)
    assert_tree_equal(torch.load(end, weights_only=True), torch.load(expected, weights_only=True))
    with monkeypatch.context() as patch:
        patch.setattr(driver, "session_runtime", lambda *args: {"wrong": True})
        with pytest.raises(ValueError, match="runtime"):
            launch(tmp_path / "bad-runtime", saved, current, fork_from=src, through=1)
    with first.open("ab") as stream:
        stream.write(b"corruption")
    with pytest.raises(ValueError, match="corrupt"):
        launch(tmp_path / "bad-sha", saved, current, fork_from=src, through=1)


def test_uncertain_adam_failure_never_retries_in_memory(tmp_path, saved, monkeypatch):
    opts = Options(device="cpu", trainer="vectorized", workers=0, recompute=True)
    original = torch.optim.Adam.step
    calls = []

    def fail(opt, *a, **kw):
        original(opt, *a, **kw)
        calls.append(1)
        raise torch.cuda.OutOfMemoryError("after parameter mutation")

    with monkeypatch.context() as patch:
        patch.setattr(torch.optim.Adam, "step", fail)
        with pytest.raises(torch.cuda.OutOfMemoryError, match="after parameter mutation"):
            launch(tmp_path, saved, opts)
    assert calls == [1]
    assert not list(tmp_path.rglob("update-*.pt"))
    assert not list(tmp_path.rglob("trained.json"))
    assert _read(tmp_path / "failure.json")["error"] == "OutOfMemoryError"
    last = launch(tmp_path, saved, opts)
    assert torch.load(last, weights_only=True)["training"]["progress"]["step"] == 2
