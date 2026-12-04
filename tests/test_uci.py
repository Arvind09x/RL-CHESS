"""UCI ownership, clock limits, protocol and parity with the match search."""
from dataclasses import replace
import io
import json
from pathlib import Path
import subprocess
import sys
import threading

import chess
import chess.engine
import numpy as np
import pytest

from chess_rl.adapter import make_state
from chess_rl.search.evaluator import evaluate
from chess_rl.search.puct import Node
from chess_rl.search.runner import search
import chess_rl.uci as uci_module
from chess_rl.uci import (
    ClockConfig, EngineConfig, UCIEngine, clock_budget, go_limits,
    load_evaluator, position_state,
)


def config(**changes):
    return replace(EngineConfig(Path("fixture.pt"), "0" * 64), **changes)


def engine(evaluator=evaluate, **kwargs):
    return UCIEngine(config(), evaluator, output=io.StringIO(), diagnostics=io.StringIO(), **kwargs)


@pytest.mark.parametrize("moves", [[], ["e2e4"]])
def test_128_simulations_match_existing_search(moves, monkeypatch):
    state = make_state(moves_uci=moves)
    expected = search(Node(state), 128, evaluator=evaluate)
    roots = []
    def capture_root(state):
        root = Node(state)
        roots.append(root)
        return root
    monkeypatch.setattr(uci_module, "Node", capture_root)
    bot = engine()
    bot._think(state, go_limits(["wtime", "900000", "btime", "900000", "winc", "10000", "binc", "10000"]), bot.now())
    record = json.loads(bot.diagnostics.getvalue())
    assert record["completed_simulations"] == 128
    assert record["bestmove"] == expected.move.uci()
    assert record["fallback"] is None and record["budget"]["reason"] == "full"
    actual_visits = np.zeros(4352, dtype=np.int64)
    for move_id, edge in roots[0].edges.items():
        actual_visits[move_id] = edge.visit_count
    np.testing.assert_array_equal(actual_visits, expected.root_visits)
    assert state.board.move_stack == [chess.Move.from_uci(m) for m in moves]


def test_positions_preserve_history_and_reject_illegal_moves_atomically():
    state = position_state("startpos moves e2e4 e7e5 g1f3".split())
    assert state.history_complete and len(state.board.move_stack) == 3
    fen = "4k3/P7/8/8/8/8/8/4K3 w - - 0 1"
    promotion = position_state(("fen " + fen + " moves a7a8n").split())
    assert not promotion.history_complete
    assert promotion.board.piece_at(chess.A8).piece_type == chess.KNIGHT
    bot = engine()
    bot.command("position startpos moves e2e4")
    before = bot.state.board.fen()
    with pytest.raises(ValueError):
        bot.command("position startpos moves e2e5")
    assert bot.state.board.fen() == before


def test_castling_and_en_passant_replayed():
    state = position_state("startpos moves e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 e1g1".split())
    assert state.board.king(chess.WHITE) == chess.G1
    state = position_state("startpos moves e2e4 a7a6 e4e5 d7d5 e5d6".split())
    assert state.board.piece_at(chess.D5) is None


def test_active_colour_clock_increment_and_movestogo():
    limits = dict(wtime=900000, btime=20000, winc=10000, binc=2000)
    white = clock_budget(limits, chess.WHITE, config(), 100)
    black = clock_budget(limits, chess.BLACK, config(), 100)
    assert white.simulations == 128 and white.reason == "full"
    assert 0 < black.simulations < 128 and black.reason == "short-clock"
    assert black.allowance_ms == pytest.approx(20000 / 30 + 1600)
    assert clock_budget({**limits, "movestogo": 2}, chess.BLACK, config(), 100).simulations > black.simulations
    assert clock_budget({**limits, "binc": 0}, chess.BLACK, config(), 100).simulations < black.simulations
    # Future increment must never let this move exceed the remaining clock.
    tiny = clock_budget(dict(wtime=1100, winc=10000), chess.WHITE, config(), 100)
    assert tiny.allowance_ms == 100 and tiny.simulations == 0
    assert clock_budget(dict(wtime=900, winc=10000), chess.WHITE, config(), 100).simulations == 0


def test_explicit_limits_do_not_change_default():
    assert clock_budget({}, chess.WHITE, config(), 100).simulations == 128
    assert clock_budget(dict(nodes=4), chess.WHITE, config(), 100).simulations == 4
    assert clock_budget(dict(nodes=1000), chess.WHITE, config(), 100).simulations == 128
    assert clock_budget(dict(movetime=500), chess.WHITE, config(), 100).simulations == 0
    assert clock_budget(dict(movetime=10000), chess.WHITE, config(), 100).simulations == 128


@pytest.mark.parametrize("tokens", ["nodes 0", "wtime -1", "depth 4", "ponder", "searchmoves e2e4", "wtime", "nodes 1 nodes 2", "infinite nodes 2"])
def test_invalid_and_unsupported_go(tokens):
    with pytest.raises(ValueError):
        go_limits(tokens.split())


def test_deadline_stops_between_simulations_without_changing_search():
    class FakeClock:
        value = 0.0
        def __call__(self):
            return self.value
    clock = FakeClock()
    calls = []
    def slow(states):
        calls.append(states)
        clock.value += .001 if len(calls) == 1 else .4
        return evaluate(states)
    bot = engine(slow, now=clock)
    bot.config = config(clock=ClockConfig(overhead_ms=0, initial_simulation_ms=1, safety_factor=1))
    bot.simulation_ms = 1
    bot._think(make_state(), dict(movetime=1000), 0)
    record = json.loads(bot.diagnostics.getvalue())
    assert record["completed_simulations"] == 2
    assert record["reason"] == "deadline" and record["elapsed_ms"] < 1000
    assert chess.Move.from_uci(record["bestmove"]) in chess.Board().legal_moves


def test_exhausted_clock_returns_legal_move_without_inference():
    def forbidden(_):
        pytest.fail("no time for inference")
    bot = engine(forbidden)
    bot._think(make_state(), dict(wtime=100, winc=10000), bot.now())
    record = json.loads(bot.diagnostics.getvalue())
    assert record["completed_simulations"] == 0 and record["fallback"] == "legal-emergency"
    assert chess.Move.from_uci(record["bestmove"]) in chess.Board().legal_moves


def test_isready_and_stop_remain_responsive_during_evaluation():
    entered, release = threading.Event(), threading.Event()
    def blocked(states):
        entered.set()
        assert release.wait(3)
        return evaluate(states)
    bot = engine(blocked)
    try:
        bot.command("go")
        assert entered.wait(3)
        bot.command("isready")
        assert "readyok" in bot.output.getvalue()
        bot.cancel.set()
        release.set()
        bot.command("stop")
        assert bot.output.getvalue().count("bestmove ") == 1
        assert json.loads(bot.diagnostics.getvalue())["completed_simulations"] == 0
    finally:
        release.set()
        bot.stop(publish=False)


def test_infinite_waits_for_stop_and_quit_suppresses_stale_output():
    bot = engine()
    bot.config = config(simulations=1)
    bot.command("go infinite")
    bot.command("stop")
    assert bot.output.getvalue().count("bestmove ") == 1
    bot.output = io.StringIO()
    bot.command("go infinite")
    bot.command("quit")
    assert "bestmove" not in bot.output.getvalue()


def test_terminal_and_claimable_draw_are_not_confused_with_resignation():
    bot = engine()
    mate = position_state("fen 7k/6Q1/5K2/8/8/8/8/8 b - - 0 1".split())
    bot._think(mate, {}, bot.now())
    assert "bestmove 0000" in bot.output.getvalue()
    bot.output, bot.diagnostics = io.StringIO(), io.StringIO()
    cycle = "g1f3 g8f6 f3g1 f6g8".split() * 2
    state = make_state(moves_uci=cycle)
    bot._think(state, {}, bot.now())
    record = json.loads(bot.diagnostics.getvalue())
    assert record["fallback"] == "adapter-terminal-with-legal-moves"
    assert chess.Move.from_uci(record["bestmove"]) in state.board.legal_moves


def test_errors_do_not_silently_replace_model_with_another_player():
    def broken(_):
        raise ValueError("bad model output")
    bot = engine(broken)
    bot.command("go")
    bot.stop()
    assert bot.fatal and "fatal search error" in bot.output.getvalue()
    with pytest.raises(RuntimeError, match="restart"):
        bot.command("go")


def test_config_resolves_relative_paths_and_validates_sha_before_model_load(tmp_path):
    path = tmp_path / "bot.json"
    path.write_text(json.dumps(dict(checkpoint_path="weights.pt", checkpoint_sha256="0" * 64)))
    settings = EngineConfig.from_file(path)
    assert settings.checkpoint_path == tmp_path / "weights.pt"
    (tmp_path / "weights.pt").write_bytes(b"not a checkpoint")
    pytest.importorskip("torch")
    with pytest.raises(ValueError, match="SHA-256"):
        load_evaluator(settings)
    with pytest.raises(ValueError):
        config(checkpoint_sha256="wrong")
    with pytest.raises(ValueError):
        config(simulations=True)


def test_python_chess_client_can_play_both_colours_and_reset():
    code = '''
from pathlib import Path
import sys
from chess_rl.uci import EngineConfig, UCIEngine
from chess_rl.search.evaluator import evaluate
UCIEngine(EngineConfig(Path("fixture"), "0" * 64), evaluate).run(sys.stdin)
'''
    with chess.engine.SimpleEngine.popen_uci([sys.executable, "-u", "-c", code], timeout=10) as client:
        board = chess.Board()
        for _ in range(4):
            result = client.play(board, chess.engine.Limit(nodes=2), game="first")
            assert result.move in board.legal_moves
            board.push(result.move)
        result = client.play(chess.Board(), chess.engine.Limit(white_clock=900, black_clock=900,
                             white_inc=10, black_inc=10, nodes=2), game="second")
        assert result.move in chess.Board().legal_moves
        client.ping()


def test_cli_bootstraps_this_checkout_from_any_working_directory(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/uci_engine.py"
    result = subprocess.run([sys.executable, str(script), "--help"], cwd=tmp_path,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0 and "--check-config" in result.stdout
