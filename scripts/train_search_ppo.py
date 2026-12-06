"""Collect one fresh game, train on its completed moves, and verify the exported CPU weights."""
import argparse
import copy
from dataclasses import asdict
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from chess_rl.adapter import make_state
from chess_rl.runtime import configure
from chess_rl.search.real_evaluator import RealEvaluator
from chess_rl.selfplay import _read, _write
from chess_rl.training.search_ppo import TrainSettings, collect_game, train_game


def run(args):
    with args.checkpoint.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if sha != args.checkpoint_sha256:
            raise ValueError("starting checkpoint SHA-256 mismatch")
        stream.seek(0)
        frozen = RealEvaluator(stream)
    settings = TrainSettings(shuffle_seed=args.seed, batch_size=args.batch_size,
                             leaf_batch_size=args.leaf_batch_size, learning_rate=args.learning_rate)
    game = collect_game(args.directory / "game", frozen, sha, seed=args.seed, beta=args.beta)
    current = copy.deepcopy(frozen.checkpoint)
    model, path = train_game(args.directory, game, current, sha, settings)
    loaded = RealEvaluator(path)
    reloaded_state = loaded.checkpoint.model.state_dict()
    for name, tensor in model.state_dict().items():
        if not torch.equal(tensor, reloaded_state[name]):
            raise ValueError(f"reloaded tensor differs: {name}")
    differences = {}
    for name in ("backbone", "policy_head", "wdl_head"):
        before = getattr(frozen.checkpoint.model, name)
        after = getattr(model, name)
        differences[name] = max((a.detach() - b.detach()).abs().max().item()
                                for a, b in zip(before.parameters(), after.parameters(), strict=True))
    if min(differences.values()) <= 0:
        raise ValueError("expected an update to the trunk and both private heads")
    position = make_state()
    before, = frozen([position])
    after, = loaded([position])
    with path.open("rb") as stream:
        output_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    result = dict(checkpoint=path.name, checkpoint_sha256=output_sha,
                  checkpoint_id=loaded.checkpoint.checkpoint_id, source_sha256=sha,
                  trace_batch_sha256=game.identity, plies=len(game.traces), winner=game.winner,
                  ending=game.ending, settings=asdict(settings), max_abs_weight_change=differences,
                  reloaded_state_equal=True, initial_wdl_before=before.wdl.tolist(),
                  initial_wdl_after=after.wdl.tolist(),
                  max_prior_change=float(np.abs(after.priors - before.priors).max()))
    summary = args.directory / "verification.json"
    if summary.exists():
        if _read(summary) != result:
            raise ValueError("reloaded weights disagree with saved verification")
    else:
        _write(summary, result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2303)
    parser.add_argument("--beta", type=float, default=0.35)
    parser.add_argument("--sample-plies", type=int,
                        help="in fast self-play, sample by visits for this many plies, then play the most-visited move")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--leaf-batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--threads", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fast", action="store_true", help="collect across processes and train two PPO passes per rollout")
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default=None)
    parser.add_argument("--games-per-rollout", type=int, default=24)
    parser.add_argument("--rollouts", type=int, default=1, help="total number of rollouts including completed ones")
    parser.add_argument("--replay-mode", choices=("reference", "prepared", "prepared-root"), default="reference")
    parser.add_argument("--recompute", action="store_true", help="checkpoint replay activations in fast mode")
    mode.add_argument("--pilot", action="store_true", help="run the bounded four-game, two-batch CPU pilot")
    parser.add_argument("--workers", type=int, default=4, help="parallel game workers in pilot mode")
    args = parser.parse_args()
    args.device = args.device or ("cuda:0" if args.fast else "cpu")
    if args.device != "cpu" and not args.fast:
        parser.error("GPU training requires --fast")
    if min(args.games_per_rollout, args.rollouts) < 1:
        parser.error("rollout counts must be positive")
    if args.sample_plies is not None and (not args.fast or args.sample_plies < 0):
        parser.error("--sample-plies requires --fast and a nonnegative ply count")
    configure(args.device, threads=args.threads)
    args.directory.mkdir(parents=True, exist_ok=True)
    with (args.directory / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.fast:
            from chess_rl.training.search_ppo_run import run_fast
            run_fast(args)
        elif args.pilot:
            from chess_rl.training.search_ppo_pilot import run_pilot
            run_pilot(args)
        else:
            run(args)


if __name__ == "__main__":
    main()
