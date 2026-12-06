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

    new = deepcopy(old)
    new["traversals"][0]["choices"][1]["move_id"] = 42
    compare_move(deepcopy(old), new, stats, 57)
    assert stats["moves_with_other_differences"] == 1
    assert stats["first_other_difference"] == dict(ply=57, fields=["traversals"])
    assert stats["decisions_compared"] == 4
