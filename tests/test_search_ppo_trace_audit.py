from copy import deepcopy
import math

import pytest

from scripts.audit_search_ppo_traces import compare_move


def test_saved_trace_audit_checks_later_choices_and_keeps_structure_exact():
    old = dict(root_value=0., root_visits=[1], traversals=[
        dict(expanded_leaf=True, terminal_reason=None, choices=[
            dict(move_id=2997, old_log_prob=-.85), dict(move_id=1705, old_log_prob=-2.219236319487942)])])
    stats = dict(decisions_compared=0, changed_log_probs=0, max_ratio_error=0.,
                 ratios_outside_tolerance=0, moves_with_other_differences=0)
    new = deepcopy(old)
    new["traversals"][0]["choices"][1]["old_log_prob"] = -2.219236305643242
    compare_move(deepcopy(old), new, stats, 55)
    assert stats["decisions_compared"] == 2 and stats["changed_log_probs"] == 1
    assert stats["ratios_outside_tolerance"] == 0 and stats["moves_with_other_differences"] == 0
    assert stats["max_ratio_error"] == pytest.approx(math.expm1(1.38447e-8))
    assert stats["worst"]["choice"] == 1

    new = deepcopy(old)
    new["traversals"][0]["choices"][0]["old_log_prob"] -= 1e-4
    compare_move(deepcopy(old), new, stats, 56)
    assert stats["ratios_outside_tolerance"] == 1 and stats["worst"]["ply"] == 56
    assert stats["outlier_plies"] == [56]

    new = deepcopy(old)
    new["traversals"][0]["choices"][1]["move_id"] = 42
    compare_move(deepcopy(old), new, stats, 57)
    assert stats["moves_with_other_differences"] == 1
    assert stats["first_other_difference"] == dict(ply=57, fields=["traversals"])
    assert stats["decisions_compared"] == 4


def test_affected_move_replay_compares_both_denominators_and_every_choice(tmp_path, monkeypatch):
    from dataclasses import asdict
    from types import SimpleNamespace

    import torch
    from chess_rl.contracts import MOVE_COUNT
    from chess_rl.search.ppo import TRAVERSALS, Choice, MoveTrace, RecordedTraversal
    from chess_rl.search.puct import SearchConfig
    from chess_rl.selfplay import _write
    from scripts import audit_search_ppo_traces as audit

    def trace_with_error(i):
        traversals = tuple(RecordedTraversal((Choice(0, -1.000004 if j == i else -1.),), True, None)
                           for j in range(TRAVERSALS))
        return MoveTrace("unused", (), True, SearchConfig(), .35, 1, 0., traversals,
                         (TRAVERSALS,) + (0,) * (MOVE_COUNT - 1), 0)

    ref, fast = tmp_path / "ref", tmp_path / "fast"
    for folder, i in ((ref, 3), (fast, 7)):
        (folder / "game-001").mkdir(parents=True)
        _write(folder / "game-001/move-0002.json", asdict(trace_with_error(i)))
    calls = []

    def replay(trace, model, **kwargs):
        calls.append(kwargs)
        old = torch.tensor([t.choices[0].old_log_prob for t in trace.traversals], dtype=torch.float64)
        current = torch.full_like(old, -1.)
        current[23] -= .000004  # Neither collector flagged this decision, but its ply is replayed in full.
        return SimpleNamespace(log_probs=current, ratios=(current - old).exp())

    monkeypatch.setattr(audit, "replay_move", replay)
    rows = [dict(game_id="game-001", ratios_outside_tolerance=2, outlier_plies=[2])]
    result, details = audit.replay_affected_moves(ref, fast, rows, None)
    assert calls == [dict(leaf_batch_size=16, pad_leaf_batches=True, activation_checkpointing=False)]
    assert result["moves"] == 1 and result["decisions"] == TRAVERSALS
    assert result["outliers_checked"] == len(details) == 2
    assert result["fast_outside"] == result["reference_outside"] == 2
    assert result["outliers_fast_outside"] == result["outliers_reference_outside"] == 1
    assert details[0]["fast_error"] == details[1]["reference_error"] == 0
