"""Compare both schedules at 48 concurrent short endgames from P, never a production run."""
import argparse
import json
from pathlib import Path

from chess_rl.runtime import configure
from chess_rl.training.ppo2_collection import Schedule, collection_plan, compare_games, game_jobs
from chess_rl.training.search_ppo_fast import collect_fast
from chess_rl.training.search_ppo_run import open_games
from scripts.ppo2_baseline import P, SHA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda:0"))
    args = parser.parse_args()
    configure(args.device)
    args.directory.mkdir(parents=True)
    openings = game_jobs(0, fixture=True)
    jobs = [job | dict(initial_fen=openings[i % 2]["initial_fen"], history_complete=False)
            for i, job in enumerate(game_jobs(0))]
    games = []
    for label, schedule in (("current", None), ("scaled", Schedule())):
        folder = args.directory / label
        plan = collection_plan(P, SHA, args.device, schedule)
        report = collect_fast(folder, plan, jobs, beta=.2, sample_plies=30)
        games.append(open_games(folder, report, SHA))
        print(label, json.dumps({k: v for k, v in report.items() if k != "games"}), flush=True)
    compare_games(*games)
    print("All 48 games matched.")


if __name__ == "__main__":
    main()
