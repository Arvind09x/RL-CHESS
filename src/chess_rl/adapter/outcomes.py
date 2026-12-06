"""actual-occurrence-v1: reached claims only, after library outcomes."""
import chess
import numpy as np

from .moves import id_to_move
from .results import TerminalResult
from .state import ChessState


def terminal_result(state: ChessState) -> TerminalResult | None:
    # Rule queries may temporarily pop/push in python-chess. Isolate them from
    # the owned board so even an interrupted inspection cannot change the state.
    board = state.board.copy(stack=True)
    outcome = board.outcome(claim_draw=False)
    if outcome is None:
        if board.is_repetition(3):
            outcome = chess.Outcome(chess.Termination.THREEFOLD_REPETITION, None)
        elif board.is_fifty_moves():
            outcome = chess.Outcome(chess.Termination.FIFTY_MOVES, None)
        else:
            return None
    return _terminal(state, outcome)


def _terminal(state, outcome):
    draw = outcome.winner is None
    wdl = np.array([0, 1, 0] if draw else [0, 0, 1], dtype=np.float32)
    return TerminalResult(outcome.winner, outcome.termination.name, wdl,
                          0.0 if draw else -1.0, state.history_complete)


def apply_move(state: ChessState, move_id: int) -> None:
    """Mutate only after termination and canonical legality checks succeed."""
    result = terminal_result(state)
    if result is not None:
        raise ValueError(f"Cannot apply a move after termination: {result.ending_reason}")
    move = id_to_move(state, move_id)
    state.board.push(move)

def _inspect_search_leaf(state):
    """Classify an admitted standard board using its one legal move list."""
    from .moves import _legal_move_id
    from chess_rl.contracts import MOVE_COUNT

    board = state.board
    moves = list(board.legal_moves)
    winner = None
    if not moves and board.is_check():
        reason, winner = chess.Termination.CHECKMATE, not board.turn
    elif board.is_insufficient_material():
        reason = chess.Termination.INSUFFICIENT_MATERIAL
    elif not moves:
        reason = chess.Termination.STALEMATE
    elif board.halfmove_clock >= 150:
        reason = chess.Termination.SEVENTYFIVE_MOVES
    elif board.is_repetition(5):
        reason = chess.Termination.FIVEFOLD_REPETITION
    elif board.is_repetition(3):
        reason = chess.Termination.THREEFOLD_REPETITION
    elif board.halfmove_clock >= 100:
        reason = chess.Termination.FIFTY_MOVES
    else:
        mask = np.zeros(MOVE_COUNT, dtype=np.bool_)
        for move in moves:
            mask[_legal_move_id(state, move)] = True
        return None, mask
    return _terminal(state, chess.Outcome(reason, winner)), None
