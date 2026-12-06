"""Fresh frozen rollouts and durable two-pass updates for search PPO."""
from dataclasses import asdict
import random
from time import perf_counter

import chess
import numpy as np
import torch

from chess_rl.evaluation.matches import turn_seed
from chess_rl.selfplay import _read, _write
from chess_rl.selfplay_campaign import _sha256
from chess_rl.selfplay_execution import Execution
from .checkpoints import load_inference, restore_training
from .search_ppo import TrainSettings, load_completed_game, move_temperature_settings, train_batch
from .search_ppo_fast import collect_fast


def fast_plan(checkpoint, sha, device):
    return dict(checkpoint=dict(path=str(checkpoint), sha256=sha), device=device, max_active_games=24,
                execution=Execution(mode="batched", workers=5, games_per_worker=5, batch_size=16).to_dict())


def open_games(directory, report, sha):
    return {g["game_id"]: load_completed_game(directory / g["game_id"], sha, report["checkpoint_id"])
            for g in report["games"]}


def run_fast(args):
    root = args.directory
    path, sha = args.checkpoint, args.checkpoint_sha256
    if _sha256(path) != sha:
        raise ValueError("initial checkpoint SHA-256 mismatch")
    settings = TrainSettings(shuffle_seed=args.seed, batch_size=args.batch_size, learning_rate=args.learning_rate,
                             leaf_batch_size=16)
    run = dict(schema="search-ppo-rollouts-v1", settings=asdict(settings), beta=args.beta,
               games_per_rollout=args.games_per_rollout, device=args.device, initial_sha256=sha,
               retain_activations=not args.recompute, execution=fast_plan(path, sha, args.device)["execution"])
    sample_plies = args.sample_plies
    run.update(move_temperature_settings(sample_plies))
    manifest = root / "rollouts.json"
    if manifest.exists():
        if _read(manifest) != run:
            raise ValueError("rollout configuration changed")
    else:
        if any(p.name != "run.lock" for p in root.iterdir()):
            raise ValueError("a new PPO run requires an empty directory")
        _write(manifest, run)
    random.seed(args.seed)
    np.random.seed(args.seed % 2**32)
    torch.manual_seed(args.seed)
    for index in range(args.rollouts):
        folder = root / f"rollout-{index + 1:04d}"
        boundary = folder / "trained.json"
        if boundary.exists():
            done = _read(boundary)
            if done["collection_sha256"] != sha:
                raise ValueError("broken rollout checkpoint lineage")
            path = folder / "training" / done["checkpoint"]
            sha = done["sha256"]
            if _sha256(path) != sha:
                raise ValueError("updated checkpoint SHA-256 mismatch")
            continue
        jobs = []
        for i in range(args.games_per_rollout):
            name = f"game-{i + 1:03d}"
            jobs.append(dict(game_id=name, seed=turn_seed(args.seed, index, name),
                             initial_fen=chess.STARTING_FEN, history_complete=True))
        plan = fast_plan(path, sha, args.device)
        fresh = not folder.exists()
        started = perf_counter()
        print(f"Rollout {index + 1}: collecting {len(jobs)} games", flush=True)
        report = collect_fast(folder, plan, jobs, beta=args.beta, sample_plies=sample_plies)
        collected = perf_counter()
        print(f"Rollout {index + 1}: {report['total_real_moves']} moves, starting two PPO passes", flush=True)
        games = open_games(folder, report, sha)
        frozen = load_inference(path, device=args.device)
        previous = None
        if index:
            previous = restore_training(path, expected_config=frozen.config, expected_provenance=frozen.provenance,
                                        expected_ppo_batch=frozen.provenance["trace_batch_sha256"])
        _, path = train_batch(folder / "training", games, frozen, sha, settings,
                              previous_update=previous, retain=not args.recompute,
                              replay_mode=getattr(args, "replay_mode", "reference"))
        new_sha = _sha256(path)
        finished = perf_counter()
        timing = dict(fresh_rollout=fresh, games=len(games), real_moves=report["total_real_moves"],
                      collection_seconds=collected - started, training_seconds=finished - collected,
                      elapsed_seconds=finished - started)
        _write(boundary, dict(collection_sha256=sha, checkpoint=path.name, sha256=new_sha, timing=timing))
        scope = "full rollout" if fresh else "resumed invocation"
        print(f"Rollout {index + 1} complete ({scope}): {timing['elapsed_seconds'] / 60:.1f} minutes", flush=True)
        sha = new_sha
        del games, frozen, previous, _
    print(f"Final PPO checkpoint {path} sha256={sha}", flush=True)
