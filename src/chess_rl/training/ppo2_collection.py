"""Independent Runpod scheduling for the existing single-owner fast collector."""
from dataclasses import dataclass

import chess

from chess_rl.evaluation.matches import turn_seed
from chess_rl.selfplay_execution import Execution
from .search_ppo_run import fast_plan


@dataclass(frozen=True)
class Schedule:
    workers: int = 12
    slots: int = 4
    active: int = 48
    rows: int = 16  # legacy shorthand for both dimensions
    network_rows: int | None = None

    @property
    def dispatch_rows(self):
        return self.rows

    @property
    def padded_rows(self):
        return self.rows if self.network_rows is None else self.network_rows

    def __post_init__(self):
        counts = (self.workers, self.slots, self.active, self.rows, self.padded_rows)
        if (any(type(n) is not int or n < 1 for n in counts) or self.rows not in (16, 32, 48)
                or self.padded_rows not in (16, 32, 48, 264) or self.rows > self.padded_rows):
            raise ValueError("invalid scaled collector capacity or row count")
        if self.active > self.workers * self.slots:
            raise ValueError("active games exceed worker slots")


def collection_plan(checkpoint, sha, device, schedule=None):
    plan = fast_plan(checkpoint, sha, device)
    if schedule is not None:
        queue = Execution(mode="batched", workers=schedule.workers, games_per_worker=schedule.slots,
                          batch_size=schedule.rows)
        plan.update(execution=queue.to_dict(), max_active_games=schedule.active)
        if schedule.network_rows is not None:
            plan.update(dispatch_rows=schedule.dispatch_rows, network_rows=schedule.padded_rows)
    return plan


def game_jobs(index, *, fixture=False):
    jobs = []
    for i in range(2 if fixture else 48):
        name = f"game-{i + 1:03d}"
        fen = chess.STARTING_FEN
        if fixture:
            # Short complete games straddling the temperature transition.
            fen = ("7k/8/8/8/8/8/R7/K7 w - - 97 15", "k7/r7/8/8/8/8/8/7K b - - 97 15")[i]
        jobs.append(dict(game_id=name, seed=turn_seed(2303, index, name),
                         initial_fen=fen, history_complete=not fixture))
    return jobs


def compare_games(a, b):
    """Trace equality includes every conditional, expansion, root count and played move."""
    if list(a) != list(b):
        raise ValueError("collection game order mismatch")
    for name, game in a.items():
        other = b[name]
        for key in ("winner", "ending", "checkpoint_sha256", "collection_batch_size", "traces"):
            if getattr(game, key) != getattr(other, key):
                raise ValueError(f"{name} collection mismatch in {key}")
