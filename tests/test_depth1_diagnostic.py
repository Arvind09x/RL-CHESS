import numpy as np
import pytest

torch = pytest.importorskip("torch")

from chess_rl.adapter import encode_position, id_to_move, make_state, move_to_id
from scripts.evaluate_depth1 import child_inputs, choose_depth1, evaluate_roots, infer_values
import chess
from chess_rl.search.real_evaluator import RealEvaluator
from .test_checkpoints import saved


def test_children_keep_history_and_restore_parent():
    state = make_state(moves_uci=("e2e4", "e7e5", "g1f3"))
    before = state.board.fen(), list(state.board.move_stack)
    ids, features, pending, exact = child_inputs(state)
    assert (state.board.fen(), state.board.move_stack) == before
    assert ids == sorted(ids) and len(ids) == state.board.legal_moves.count()
    for i, feature in zip(pending, features):
        copy = state.copy()
        copy.board.push(id_to_move(copy, ids[i]))
        np.testing.assert_array_equal(feature, encode_position(copy).features)
    assert not exact


def test_mate_and_draw_children_use_exact_parent_values():
    mate = make_state(moves_uci=("f2f3", "e7e5", "g2g4"))
    ids, _, _, exact = child_inputs(mate)
    mate_id = move_to_id(mate, chess.Move.from_uci("d8h4"))
    assert exact[ids.index(mate_id)] == 1.0
    draw = make_state("7k/8/8/8/8/8/8/KR6 w - - 99 80")
    ids, features, pending, exact = child_inputs(draw)
    assert not features and not pending and set(exact.values()) == {0.0}


def test_values_negate_child_side_and_smallest_id_breaks_ties():
    class Fixed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(()))
        def backbone(self, x):
            return x
        def wdl_head(self, x):
            return torch.tensor([[2., 0., -2.]]).expand(len(x), -1)
    values = infer_values(Fixed(), [np.zeros((64, 128), np.float32)] * 3, 2)
    assert len(values) == 3 and all(v < -0.8 for v in values)
    assert choose_depth1([3, 9, 12], [0.1, 0.9, 0.9]) == 9


def test_batched_ranking_matches_existing_search_evaluator(saved):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        evaluator = RealEvaluator(saved["path"])
        refs = [dict(game_id=str(i), sample_ply=len(moves), start_fen=fen, moves_uci=moves,
                     best_move_id=0, best_move_uci="unused", phase="test")
                for i, (fen, moves) in enumerate([
                    (chess.STARTING_FEN, ["f2f3", "e7e5", "g2g4"]),
                    (chess.STARTING_FEN, ["e2e4", "e7e5"]),
                    ("7k/8/8/8/8/8/8/KR6 w - - 99 80", [])])]
        results = evaluate_roots({"test": evaluator.checkpoint}, refs, 0, 23)
        for ref, row in zip(refs, results):
            state = make_state(ref["start_fen"], ref["moves_uci"], history_complete=True)
            ids = np.flatnonzero(legal_mask_for_test(state)).tolist()
            children = []
            for move_id in ids:
                child = state.copy()
                child.board.push(id_to_move(child, move_id))
                children.append(child)
            expected = [-evaluation.value for evaluation in evaluator(children)]
            predicted = row["models"]["test"]
            np.testing.assert_allclose([v for _, v in predicted["scores"]], expected, atol=3e-6, rtol=2e-5)
            assert predicted["depth1_id"] == choose_depth1(ids, expected)
            assert predicted["policy_id"] == int(evaluator([state])[0].priors.argmax())
    finally:
        torch.set_num_threads(old_threads)


def legal_mask_for_test(state):
    mask = np.zeros(4352, dtype=bool)
    for move in state.board.legal_moves:
        mask[move_to_id(state, move)] = True
    return mask
