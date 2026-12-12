"""Compare both schedules at 48 concurrent short endgames from P, never a production run."""
import argparse
import json
from pathlib import Path

from chess_rl.runtime import configure
from chess_rl.selfplay import _write
from chess_rl.training.ppo2_collection import Schedule, collection_plan, compare_games, game_jobs
from chess_rl.training.search_ppo_fast import collect_fast
from chess_rl.training.search_ppo_run import open_games
from scripts.ppo2_baseline import P, SHA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda:0"))
    parser.add_argument("--rows", type=int, default=16, choices=(16, 32, 48))
    args = parser.parse_args()
    configure(args.device)
    args.directory.mkdir(parents=True)
    openings = game_jobs(0, fixture=True)
    jobs = [job | dict(initial_fen=openings[i % 2]["initial_fen"], history_complete=False)
            for i, job in enumerate(game_jobs(0))]
    games = []
    timings = {}
    # At other shapes the control uses current concurrency, never the current production label.
    control = ("current", None) if args.rows == 16 else ("control", Schedule(5, 5, 24, args.rows))
    for label, schedule in (control, ("scaled", Schedule(rows=args.rows))):
        folder = args.directory / label
        plan = collection_plan(P, SHA, args.device, schedule)
        report = collect_fast(folder, plan, jobs, beta=.2, sample_plies=30)
        # Filesystem completion timestamps measure the drain from 16 unfinished games to zero.
        ends = sorted((folder / j["game_id"] / "completed.json").stat().st_mtime_ns for j in jobs)
        report["last_16_seconds"] = (ends[-1] - ends[-17]) / 1e9
        timings[label] = {k: report[k] for k in ("wall_seconds", "moves_per_second",
                                                 "actual_requests_per_forward", "last_16_seconds")}
        games.append(open_games(folder, report, SHA))
        print(label, json.dumps({k: v for k, v in report.items() if k != "games"}), flush=True)
    compare_games(*games)
    _write(args.directory / "scale.json", dict(rows=args.rows, device=args.device, matched_games=48,
                                                timings=timings, checkpoint_sha256=SHA))
    print("All 48 games matched.", flush=True)
    if args.rows != 16:
        from chess_rl.search.vector_ppo import prepare_vector, replay_vector
        from chess_rl.training.checkpoints import load_inference
        from chess_rl.training.ppo2_gate import check_operations
        from chess_rl.training.search_ppo import RATIO_ATOL

        check_operations(args.device)
        model = load_inference(P, device=args.device).model
        worst = 0.
        decisions = 0
        for game in games[1].values():
            if game.collection_batch_size != args.rows:
                raise ValueError("collection shape mismatch")
            for trace in game.traces:
                replay = replay_vector(trace, prepare_vector(trace), model, args.rows)
                error = (replay.ratios.detach() - 1).abs().max().item()
                if not error <= RATIO_ATOL:
                    raise ValueError(f"frozen ratio mismatch at {trace.seed}, error {error}")
                worst = max(worst, error)
                decisions += len(replay.ratios)
                del replay
        print(json.dumps(dict(rows=args.rows, decisions=decisions, max_frozen_error=worst)))


if __name__ == "__main__":
    main()
