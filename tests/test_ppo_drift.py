import json
import sys

import pytest

from chess_rl.selfplay import _read, _write
from chess_rl.evaluation.matches import digest
from scripts.diagnose_ppo_drift import diagnose, main


@pytest.fixture
def run(tmp_path):
    settings = dict(batch_size=2, clip_epsilon=0.2, learning_rate=1e-5)
    _write(tmp_path / "rollouts.json", dict(schema="search-ppo-rollouts-v1", initial_sha256="0",
                                            games_per_rollout=1,
                                            beta=0.2, settings=settings))
    offset = 0
    for number, n in enumerate([7, 9], 1):
        folder = tmp_path / f"rollout-{number:04d}"
        training = folder / "training"
        training.mkdir(parents=True)
        targets = [dict(game_id="g", ply=i, advantage=(-1)**i) for i in range(n)]
        _write(training / "targets.json", targets)
        _write(training / "training.json", dict(
            schema="search-ppo-pooled-update-v1", passes=2, source_sha256=str(number - 1),
            settings=settings, prior_optimizer_steps=offset, targets_sha256=digest(targets),
            games=[dict(game_id="g", plies=n)]))
        step = 0
        for p in range(2):
            order = list(range(n))
            if p:
                order.reverse()
            for i in range(0, n, 2):
                step += 1
                indices = order[i:i+2]
                short = len(indices) == 1
                _write(training / f"update-{step:06d}.json", dict(
                    step=step, pass_index=p, moves=len(indices), move_indices=indices,
                    decisions=5 * len(indices), ratios_outside=2 if short else 0,
                    terms_changed=int(short), max_abs_ratio_deviation=0.5 if short else 0,
                    min_ratio=0.5 if short else 1, max_ratio=1.5 if short else 1,
                    sum_abs_ratio_deviation=int(short), ppo_loss=-p, outcome_loss=1 + short))
        _write(folder / "trained.json", dict(collection_sha256=str(number - 1),
                                              checkpoint=f"update-{step:06d}.pt", sha256=str(number)))
        offset += step
    return tmp_path


def test_cli_weights_and_coverage(run, monkeypatch, capsys):
    output = run / "summary.json"
    monkeypatch.setattr(sys, "argv", ["drift", "--directory", str(run), "--rollouts", "2",
                                     "--output", str(output)])
    main()
    assert "2 rollouts, 2 games, 16 fresh plies, 18 optimizer steps" in capsys.readouterr().out
    report = json.loads(output.read_text())
    assert report["advantages"]["mean"] == pytest.approx(2/16)
    first, second = report["passes"]
    assert first["decisions"] == 80
    assert first["mean_abs_ratio_deviation"] == pytest.approx(2/80)
    assert first["outside_fraction"] == pytest.approx(4/80)
    assert first["changed_fraction"] == pytest.approx(2/80)
    assert first["outcome_loss"] == pytest.approx(18/16)
    assert second["ppo_loss"] == -1
    assert [part["updates"] for part in first["quarters"]] == [2, 2, 2, 3]
    assert report["rollouts"][0]["passes"][0]["quarters"][3]["outside_fraction"] == 0.4
    with pytest.raises(SystemExit):
        main()
    assert json.loads(output.read_text()) == report


def test_missing_data(run):
    with pytest.raises(FileNotFoundError, match="rollout-0003"):
        diagnose(run, 3)
    (run / "rollout-0001/training/update-000002.json").unlink()
    with pytest.raises(FileNotFoundError, match="update-000002"):
        diagnose(run, 2)


@pytest.mark.parametrize("file,key,value,match", [
    ("training/update-000001.json", "move_indices", [0, 0], "coverage"),
    ("training/update-000001.json", "max_abs_ratio_deviation", 0.01, "frozen"),
    ("training/update-000004.json", "terms_changed", 3, "inconsistent"),
    ("training/update-000003.json", "pass_index", 1, "inconsistent"),
    ("training/training.json", "prior_optimizer_steps", 0, "lineage"),
    ("trained.json", "collection_sha256", "wrong", "lineage"),
])
def test_inconsistent_records(run, file, key, value, match):
    path = run / "rollout-0002" / file
    _write(path, dict(_read(path), **{key: value}), replace=True)
    with pytest.raises(ValueError, match=match):
        diagnose(run, 2)


def test_checksum(run):
    path = run / "rollout-0001/training/targets.json"
    path.write_text(path.read_text().replace('"advantage":1', '"advantage":0'))
    with pytest.raises(ValueError, match="checksum"):
        diagnose(run, 2)
