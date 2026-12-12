"""Reproduce a bounded PPO-2 baseline with the unmodified production APIs."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

from chess_rl.evaluation.matches import digest, turn_seed
from chess_rl.runtime import configure
from chess_rl.selfplay import _read
from chess_rl.selfplay_campaign import _sha256
from chess_rl.training.checkpoints import load_inference, runtime_config
from chess_rl.training.search_ppo import TrainSettings, train_batch
from chess_rl.training.search_ppo_fast import collect_fast
from chess_rl.training.search_ppo_run import fast_plan, open_games

P = Path("artifacts/p-1m/step-090000.pt")
SHA = "cf7442ee28969d7d93f5ab37a4829400f2c73efb319b6b08a1717d7adfe26dd2"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    root.mkdir(parents=True)
    configure("cpu")
    plan = fast_plan(P, SHA, "cpu")
    name = "game-001"
    job = dict(game_id=name, seed=turn_seed(2303, 0, name),
               initial_fen="7k/8/8/8/8/8/R7/K7 w - - 97 15", history_complete=False)
    settings = TrainSettings(batch_size=128, leaf_batch_size=16)
    start = perf_counter()
    report = collect_fast(root, plan, [job], beta=.20, sample_plies=30)
    games = open_games(root, report, SHA)
    collected = perf_counter()
    folder = root / "training"

    def train(stop=None):
        return train_batch(folder, games, load_inference(P), SHA, settings,
                           stop_after_updates=stop, replay_mode="prepared", retain=True)[1]

    first = train(1)
    committed = _sha256(first)
    last = train()
    finished = perf_counter()
    if _sha256(first) != committed or last.name != "update-000002.pt":
        raise ValueError("resume failed")
    traces = games[name].traces
    print(json.dumps(dict(runtime=runtime_config(), plan=plan, job=job, beta=.20, sample_plies=30,
                          settings=asdict(settings), moves=len(traces), winner=games[name].winner,
                          ending=games[name].ending, trace_digest=digest([asdict(t) for t in traces]),
                          updates=[_read(p) for p in sorted(folder.glob("update-*.json"))],
                          first_preserved=True, collection_seconds=collected-start,
                          training_including_resume_seconds=finished-collected), indent=2))


if __name__ == "__main__":
    main()
