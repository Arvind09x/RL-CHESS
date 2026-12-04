"""Single-game UCI bridge to the repository evaluator and deterministic PUCT.

Clocks belong here, not in search. One worker owns the model/tree; the command
thread remains responsive to isready/stop. No books, pondering or training.
"""
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import threading
import time

import chess

from chess_rl.adapter import Evaluation, id_to_move, make_state, move_to_id
from chess_rl.search.puct import Node, SearchConfig, backup, expand, traverse
from chess_rl.search.runner import select_move


@dataclass(frozen=True)
class ClockConfig:
    overhead_ms: int = 1000
    short_time_ms: int = 60000
    moves_to_go: int = 30
    increment_fraction: float = 0.8
    initial_simulation_ms: float = 100.0
    safety_factor: float = 1.5

    def __post_init__(self):
        for name in ("overhead_ms", "short_time_ms", "moves_to_go"):
            if type(getattr(self, name)) is not int or getattr(self, name) < (1 if name == "moves_to_go" else 0):
                raise ValueError(f"invalid clock {name}")
        for name in ("increment_fraction", "initial_simulation_ms", "safety_factor"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"invalid clock {name}")
        if not 0 <= self.increment_fraction <= 1 or self.initial_simulation_ms <= 0 or self.safety_factor < 1:
            raise ValueError("invalid clock fractions/estimates")


@dataclass(frozen=True)
class EngineConfig:
    checkpoint_path: Path
    checkpoint_sha256: str
    simulations: int = 128
    device: str = "cpu"
    threads: int = 1
    name: str = "chuddler"
    clock: ClockConfig = field(default_factory=ClockConfig)

    def __post_init__(self):
        if not isinstance(self.checkpoint_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", self.checkpoint_sha256):
            raise ValueError("checkpoint_sha256 must be 64 lowercase hex digits")
        for name in ("simulations", "threads"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if not isinstance(self.name, str) or not self.name.strip() or any(c in self.name for c in "\r\n"):
            raise ValueError("invalid engine name")
        if self.device not in ("cpu", "cuda:0"):
            raise ValueError("device must be cpu or cuda:0")

    @classmethod
    def from_file(cls, path):
        path = Path(path).resolve()
        value = json.loads(path.read_text())
        value["clock"] = ClockConfig(**value.get("clock", {}))
        value["checkpoint_path"] = (path.parent / value["checkpoint_path"]).resolve()
        return cls(**value)


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_evaluator(config):
    """Same verified RealEvaluator -> load_inference path as match workers."""
    from chess_rl.runtime import configure
    from chess_rl.search.real_evaluator import RealEvaluator
    from chess_rl.training import checkpoints

    if sha256_file(config.checkpoint_path) != config.checkpoint_sha256:
        raise ValueError("checkpoint SHA-256 mismatch before loading")
    configure(config.device, threads=config.threads)
    evaluator = RealEvaluator(config.checkpoint_path, device=config.device)
    if sha256_file(config.checkpoint_path) != config.checkpoint_sha256:
        raise ValueError("checkpoint changed while loading")
    if evaluator.checkpoint.model.training:
        raise ValueError("inference loader did not set eval mode")
    identity = dict(checkpoint_path=str(config.checkpoint_path),
                    checkpoint_sha256=config.checkpoint_sha256,
                    checkpoint_id=evaluator.checkpoint.checkpoint_id,
                    loader_path=str(Path(checkpoints.__file__).resolve()),
                    loader_sha256=sha256_file(checkpoints.__file__),
                    eval_mode=True, device=config.device, threads=config.threads,
                    simulations=config.simulations, clock=asdict(config.clock))
    return evaluator, identity


def position_state(tokens):
    if not tokens:
        raise ValueError("position requires startpos or fen")
    if tokens[0] == "startpos":
        fen, rest = None, tokens[1:]
    elif tokens[0] == "fen" and len(tokens) >= 7:
        fen, rest = " ".join(tokens[1:7]), tokens[7:]
    else:
        raise ValueError("invalid position")
    if rest and rest[0] != "moves":
        raise ValueError("expected moves after position")
    return make_state(start_fen=fen, moves_uci=rest[1:] if rest else ())


def go_limits(tokens):
    result, index = {}, 0
    keys = {"wtime", "btime", "winc", "binc", "movestogo", "movetime", "nodes"}
    while index < len(tokens):
        key = tokens[index]
        if key == "infinite":
            result[key] = True
            index += 1
            continue
        if key not in keys or key in result or index + 1 >= len(tokens):
            raise ValueError(f"unsupported or malformed go parameter: {key}")
        value = int(tokens[index + 1])
        if value < (1 if key in {"nodes", "movestogo"} else 0):
            raise ValueError(f"invalid go {key}")
        result[key] = value
        index += 2
    if result.get("infinite") and len(result) != 1:
        raise ValueError("go infinite cannot be combined with clock/node limits")
    return result


@dataclass(frozen=True)
class Budget:
    simulations: int
    allowance_ms: float | None
    reason: str


def clock_budget(limits, turn, config, simulation_ms):
    """Use full configured budget except short clocks or explicit UCI limits.

    The increment is future time: it contributes to sustainable allocation,
    but the current move can never spend past the current remaining clock.
    """
    clock = config.clock
    cap = min(config.simulations, limits.get("nodes", config.simulations))
    reason = "nodes" if cap < config.simulations else "full"
    allowance = None
    remaining = limits.get("wtime" if turn == chess.WHITE else "btime")
    if remaining is not None:
        allowance = max(0.0, remaining - clock.overhead_ms)
        if remaining < clock.short_time_ms:
            increment = limits.get("winc" if turn == chess.WHITE else "binc", 0)
            allocation = remaining / limits.get("movestogo", clock.moves_to_go) + clock.increment_fraction * increment
            allowance = min(allowance, allocation)
            estimate = max(simulation_ms, clock.initial_simulation_ms) * clock.safety_factor
            cap = min(cap, max(0, int(allowance / estimate) - 1))  # root evaluation is extra
            reason = "short-clock"
    if "movetime" in limits:
        requested = max(0.0, limits["movetime"] - clock.overhead_ms)
        allowance = requested if allowance is None else min(allowance, requested)
        # lichess-bot uses a 10s movetime for each side's first move. Retain
        # the full target; the per-simulation deadline checks can stop early
        # without prematurely cutting a normal opening move to ~60 sims.
        reason = "movetime"
    if allowance == 0:
        cap, reason = 0, "clock-exhausted"
    return Budget(cap, allowance, reason)


class UCIEngine:
    def __init__(self, config, evaluator, *, output=None, diagnostics=None, now=time.monotonic):
        self.config, self.evaluator = config, evaluator
        self.output = sys.stdout if output is None else output
        self.diagnostics = sys.stderr if diagnostics is None else diagnostics
        self.now = now
        self.state = make_state()
        self.worker = None
        self.cancel, self.suppress = threading.Event(), threading.Event()
        self.lock = threading.Lock()
        self.fatal = False
        self.simulation_ms = config.clock.initial_simulation_ms

    def emit(self, line):
        with self.lock:
            print(line, file=self.output, flush=True)

    def log(self, event, **fields):
        with self.lock:
            print(json.dumps(dict(event=event, **fields), allow_nan=False), file=self.diagnostics, flush=True)

    def stop(self, *, publish=True):
        if self.worker is not None:
            if not publish:
                self.suppress.set()
            self.cancel.set()
            self.worker.join()  # never allow concurrent use of the owned evaluator
            self.worker = None

    def think(self, state, limits, started):
        try:
            self._think(state, limits, started)
        except Exception as error:
            self.fatal = True
            self.log("search-error", error=str(error))
            if not self.suppress.is_set():
                self.emit("info string fatal search error; restart engine")
                self.emit("bestmove 0000")

    def _think(self, state, limits, started):
        budget = clock_budget(limits, state.board.turn, self.config, self.simulation_ms)
        deadline = None if budget.allowance_ms is None else started + budget.allowance_ms / 1000
        legal = sorted(state.board.legal_moves, key=lambda move: move_to_id(state, move))
        best = legal[0] if legal else None
        root, completed, fallback = None, 0, None
        estimate = max(self.simulation_ms, self.config.clock.initial_simulation_ms)
        reason = budget.reason

        def room():
            return deadline is None or self.now() + estimate * self.config.clock.safety_factor / 1000 < deadline

        if legal and budget.simulations and not self.cancel.is_set() and room():
            root = Node(state)
            before = self.now()
            result = expand(root, self.evaluator)
            estimate = max(estimate, (self.now() - before) * 1000)
            if isinstance(result, Evaluation):
                best = id_to_move(state, max(root.edges, key=lambda i: (root.edges[i].prior, -i)))
                for _ in range(budget.simulations):
                    if self.cancel.is_set():
                        reason = "stop"
                        break
                    if not room():
                        reason = "deadline"
                        break
                    before = self.now()
                    resolved = traverse(root, SearchConfig(), self.evaluator)
                    if backup(resolved) != 1:
                        raise RuntimeError("simulation did not complete a backup")
                    completed += 1
                    estimate = max(estimate, (self.now() - before) * 1000)
                if completed:
                    best = id_to_move(state, select_move(root))
                else:
                    fallback = "root-policy"
            else:
                # The match adapter adjudicates reached threefold/50-move claims.
                # A UCI client may still ask for a legal move before the server
                # accepts a claim. Do not resign by returning a null legal move.
                fallback = "adapter-terminal-with-legal-moves"
        elif legal:
            reason = "stop" if self.cancel.is_set() else "deadline"
            fallback = "legal-emergency"

        self.simulation_ms = estimate
        if limits.get("infinite") and not self.cancel.is_set():
            self.cancel.wait()  # retain bounded search result until UCI stop
        elapsed = round((self.now() - started) * 1000)
        self.log("move", checkpoint_sha256=self.config.checkpoint_sha256,
                 fen=state.board.fen(), history_plies=len(state.board.move_stack),
                 history_complete=state.history_complete, limits=limits,
                 configured_simulations=self.config.simulations, budget=asdict(budget),
                 completed_simulations=completed, reason=reason, fallback=fallback,
                 elapsed_ms=elapsed, estimated_simulation_ms=estimate,
                 suppressed=self.suppress.is_set(), bestmove=best.uci() if best else "0000")
        if not self.suppress.is_set():
            self.emit(f"info nodes {completed} time {elapsed}")
            self.emit(f"bestmove {best.uci() if best else '0000'}")

    def command(self, line):
        words = line.split()
        if not words:
            return True
        command, args = words[0], words[1:]
        if command == "uci":
            self.emit(f"id name {self.config.name}")
            self.emit("id author RL-Chess")
            self.emit("uciok")
        elif command == "isready":
            self.emit("readyok")
        elif command == "stop":
            self.stop()
        elif command == "quit":
            self.stop(publish=False)
            return False
        elif command in {"ucinewgame", "position"}:
            # Validate before replacing a usable position or cancelling work.
            state = make_state() if command == "ucinewgame" else position_state(args)
            self.stop(publish=False)
            self.state = state
        elif command == "go":
            if self.fatal:
                raise RuntimeError("engine failed; restart required")
            limits = go_limits(args)
            self.stop(publish=False)
            self.cancel, self.suppress = threading.Event(), threading.Event()
            started = self.now()
            self.worker = threading.Thread(target=self.think, args=(self.state.copy(), limits, started))
            self.worker.start()
        elif command == "setoption":
            raise ValueError("engine settings are supplied by the startup configuration")
        elif command not in {"debug", "register"}:
            self.emit(f"info string unsupported command {command}")
        return True

    def run(self, source):
        try:
            for line in source:
                if self.fatal:
                    break
                try:
                    if not self.command(line):
                        break
                except (ValueError, RuntimeError) as error:
                    self.log("command-error", error=str(error))
                    self.emit("info string " + str(error).replace("\n", " "))
        finally:
            self.stop(publish=False)


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--check-config", action="store_true", help="load and verify the actual model, print identity, exit")
    args = parser.parse_args(argv)
    try:
        config = EngineConfig.from_file(args.config)
        evaluator, identity = load_evaluator(config)
        if args.check_config:
            print(json.dumps(identity, indent=2, allow_nan=False))
        else:
            engine = UCIEngine(config, evaluator)
            engine.log("startup", **identity)
            engine.run(sys.stdin)
            if engine.fatal:
                return 1
    except Exception as error:
        print(json.dumps(dict(event="startup-error", error=str(error))), file=sys.stderr, flush=True)
        return 1
    return 0
