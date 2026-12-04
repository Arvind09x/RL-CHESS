"""Bounded CPU pilot: collect four games, update once, collect four more."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
import multiprocessing
import random
import resource
import sys
from time import time

import numpy as np
import torch

from chess_rl.adapter import make_state
from chess_rl.evaluation.matches import turn_seed
from chess_rl.runtime import configure
from chess_rl.search.ppo import TRAVERSALS
from chess_rl.search.real_evaluator import RealEvaluator
from chess_rl.selfplay import _read, _write
from .search_ppo import TrainSettings, batch_identity, collect_game, train_batch


def peak_rss_bytes():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def freeze(path, value):
    if path.exists():
        if _read(path) != value:
            raise ValueError(f"pilot disagrees with {path}")
    else:
        _write(path, value)


def phase_start(directory):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "start.json"
    if not path.exists():
        _write(path, time())
    return _read(path)


def measured(directory, value):
    path = directory / "measurement.json"
    if not path.exists():
        _write(path, value)
    return _read(path)


def checked_evaluator(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"wrong collection checkpoint SHA-256 for {path}")
        stream.seek(0)
        return RealEvaluator(stream)


def _collect(job):
    directory, checkpoint, sha, seed, beta = job
    evaluator = checked_evaluator(checkpoint, sha)
    game = collect_game(directory, evaluator, sha, seed=seed, beta=beta)
    return game, peak_rss_bytes()


def collect_batch(directory, index, checkpoint, sha, args):
    directory.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i in range(4):
        game_id = f"b{index:02d}-g{i+1:02d}"
        seed = turn_seed(args.seed, index, game_id)
        jobs.append((directory / game_id, checkpoint, sha, seed, args.beta))
    start = phase_start(directory)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context,
                             initializer=_configure_worker, initargs=(args.threads,)) as pool:
        results = list(pool.map(_collect, jobs))
    wall = time() - start
    games, summaries, shares = {}, [], []
    for (path, _, _, seed, _), (game, _) in zip(jobs, results, strict=True):
        settings = _read(path / "collection.json")
        if settings["checkpoint_sha256"] != sha or game.checkpoint_sha256 != sha:
            raise ValueError(f"wrong collection weights for {path}")
        games[path.name] = game
        summaries.append(dict(game_id=path.name, seed=seed, sha256=sha, trace_sha256=game.identity,
                              plies=len(game.traces), winner=game.winner, ending=game.ending))
        for trace in game.traces:
            trace.validate_budget()
            shares.append(max(trace.root_visits) / TRAVERSALS)
    manifest = dict(index=index, checkpoint_sha256=sha, identity=batch_identity(games), games=summaries,
                    plies=len(shares), mean_top_share=float(np.mean(shares)),
                    median_top_share=float(np.median(shares)))
    freeze(directory / "batch.json", manifest)
    measure = measured(directory, dict(wall_seconds=wall, games_per_hour=4 * 3600 / wall,
                       moves_per_second=len(shares) / wall,
                       max_worker_peak_rss_bytes=max(peak for _, peak in results),
                       coordinator_peak_rss_bytes=peak_rss_bytes()))
    print(f"Batch {index} collected: {len(shares)} moves in {measure['wall_seconds']:.1f}s", flush=True)
    return games, manifest, measure


def _configure_worker(threads):
    configure("cpu", threads=threads)


def update_report(directory, games):
    targets = _read(directory / "targets.json")
    keys = [(t["game_id"], t["ply"]) for t in targets]
    expected = Counter((k, ply) for k, g in games.items() for ply in range(len(g.traces)))
    orders = [[], []]
    logs = [_read(p) for p in sorted(directory.glob("update-*.json"))]
    for log in logs:
        orders[log["pass_index"]].extend(keys[i] for i in log["move_indices"])
    if any(Counter(order) != expected for order in orders):
        raise ValueError("pooled pass omitted or repeated a game/ply")
    timings = [_read(directory / f"timing-{log['step']:06d}.json") for log in logs]
    total = sum(log["moves"] for log in logs)
    decisions = sum(log["decisions"] for log in logs)
    return dict(steps=len(logs), pooled_moves=len(keys), moves_seen=total, decisions=decisions,
                pass_coverage_verified=True, first_max_ratio_error=logs[0]["max_abs_ratio_deviation"],
                min_ratio=min(x["min_ratio"] for x in logs), max_ratio=max(x["max_ratio"] for x in logs),
                **{key: sum(x[key] * x["moves"] for x in logs) / total for key in ("ppo_loss", "outcome_loss")},
                **{key: sum(x[key] for x in logs) for key in ("ratios_outside", "terms_changed")},
                mean_abs_ratio_deviation=sum(x["sum_abs_ratio_deviation"] for x in logs) / decisions,
                **{key: sum(x[key] for x in timings) for key in ("replay_seconds", "backward_seconds")})


def run_pilot(args):
    root = args.directory
    if not 1 <= args.workers <= 4:
        raise ValueError("pilot requires between one and four collection workers")
    if (root / "game").exists() or (root / "training.json").exists():
        raise ValueError("use a dedicated pilot run directory")
    settings = TrainSettings(shuffle_seed=args.seed, batch_size=args.batch_size,
                             leaf_batch_size=args.leaf_batch_size, learning_rate=args.learning_rate)
    random.seed(args.seed)
    np.random.seed(args.seed % 2**32)
    torch.manual_seed(args.seed)
    freeze(root / "pilot.json", dict(schema="search-ppo-pilot-3a-v1", source_sha256=args.checkpoint_sha256,
           seed=args.seed, beta=args.beta, settings=asdict(settings), workers=args.workers, threads=args.threads,
           interop_threads=1, games_per_batch=4, traversals=TRAVERSALS, temperature=1, root_noise=False))
    initial = checked_evaluator(args.checkpoint, args.checkpoint_sha256)
    games, first, first_time = collect_batch(root / "batch-01", 1, args.checkpoint, args.checkpoint_sha256, args)
    training = root / "pooled-update"
    start = phase_start(training)
    model, path = train_batch(training, games, initial.checkpoint, args.checkpoint_sha256, settings)
    training_time = measured(training, dict(wall_seconds=time() - start, peak_rss_bytes=peak_rss_bytes()))
    stats = update_report(training, games)
    del games
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    evaluator = checked_evaluator(path, sha)
    state = evaluator.checkpoint.model.state_dict()
    if not all(torch.equal(t, state[k]) for k, t in model.state_dict().items()):
        raise ValueError("inference reload differs from updated weights")
    evaluator([make_state()])
    _, second, second_time = collect_batch(root / "batch-02", 2, path, sha, args)
    boundary = dict(phase="batch-02-collected", next_update_cursor=0, trace_batch_sha256=second["identity"],
                    checkpoint=str(path.relative_to(root)), checkpoint_sha256=sha, adam_steps=stats["steps"])
    freeze(root / "boundary.json", boundary)
    result = dict(boundary=boundary, reloaded_state_equal=True, batch_1=first | first_time,
                  training=stats | training_time, batch_2=second | second_time)
    freeze(root / "verification.json", result)
    print(json.dumps(result, indent=2), flush=True)
