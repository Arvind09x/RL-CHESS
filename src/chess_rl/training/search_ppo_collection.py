"""Collect normal PPO games through one checkpoint-bound inference queue."""
from time import perf_counter

from chess_rl.adapter import make_state
from chess_rl.selfplay_batching import BoundEvaluator, bounded_games
from chess_rl.selfplay_execution import Execution, session_runtime
from .search_ppo import collect_game


def collect_queued_games(directory, plan, jobs, collector, checkpoint, *, beta, on_move=None):
    """Each game thread runs serial PUCT. Only the collector thread runs the model.

    on_move(game_id, ply) observes newly committed moves only, including the last
    move before adjudication. Reopening verifies and skips existing move files.
    """
    execution = Execution.from_dict(plan["execution"])
    key = plan["checkpoint"]["sha256"]
    settings = dict(queue=plan["execution"], runtime=session_runtime(plan["device"], plan))

    def play(job):
        game_id = job["game_id"]
        times = []

        def committed(ply):
            times.append(perf_counter())
            if on_move is not None:
                on_move(game_id, ply)

        with collector.game(game_id) as channel:
            started = perf_counter()
            channel.expect(key)
            evaluator = BoundEvaluator(channel, checkpoint, key)
            start = make_state(job["initial_fen"], history_complete=job["history_complete"])
            game = collect_game(directory / game_id, evaluator, key, seed=job["seed"], beta=beta,
                                start=start, execution=settings, on_move=committed)
            finished = perf_counter()
        return dict(game_id=game_id, seed=job["seed"], plies=len(game.traces),
                    ending=game.ending, winner=game.winner, trace_sha256=game.identity,
                    started=started, finished=finished, move_times=times)

    started = perf_counter()
    games = list(bounded_games(jobs, execution.games_per_worker, play))
    return started, sorted(games, key=lambda game: game["game_id"])
