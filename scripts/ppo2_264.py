"""Gated 16-dispatch, 264-row PPO-2 checks using the sealed light benchmark."""
import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from chess_rl.evaluation.matches import digest
from chess_rl.runtime import configure
from chess_rl.selfplay import _write
from chess_rl.selfplay_campaign import _sha256
from chess_rl.training.checkpoints import load_inference
from chess_rl.training.ppo2_collection import Schedule, compare_games
from chess_rl.training.ppo2_gate import check_operations
from chess_rl.training.ppo2_run import Options, P_SHA, continuation
from chess_rl.training.ppo2_update import update_owner
from chess_rl.training.search_ppo import batch_identity, game_samples, shuffled_order, train_batch
from scripts.ppo2_light_inputs import P, collect, load, read, specification, verify_files, workspace
from scripts.ppo2_light_report import report_264
from scripts.ppo2_light_screen import screen
from scripts.ppo2_light_trials import FOCUS
from scripts.ppo2_light_verify import snapshot, verify
from scripts.verify_ppo2 import paired

CANDIDATE = FOCUS[-1]
LIMITS = dict(workers=2, prefetch=4, cache_bytes=2048 << 20)


def recover(folder, games, device, expected):
    """Re-enter the actual trainer after the first durable Adam step."""
    opts = Options(device=device, schedule=Schedule(network_rows=264), trainer="vectorized",
                   microbatch=4, **CANDIDATE.flags())
    for step in (1, 2):
        with update_owner(opts.trainer, opts.microbatch, dense=False, **LIMITS, **CANDIDATE.flags()) as update:
            _, path = train_batch(folder, games, load_inference(P, device=device), P_SHA, opts.settings,
                                  stop_after_updates=step, retain=True, replay_mode=opts.trainer,
                                  execution_identity=opts.execution_identity, update=update)
        if step == 1:
            first, sha = path, _sha256(path)
        _, restored = continuation(path, device)
        if restored.progress.step != step or _sha256(first) != sha:
            raise ValueError("checkpoint or step changed during recovery")
        actual = snapshot(restored.model.state_dict()), snapshot(restored.optimizer.state_dict())
        torch.testing.assert_close(actual, expected[step - 1], atol=0., rtol=0.)


def short(root, device):
    spec = specification(device, False, "scaled264")
    root.mkdir(parents=True, exist_ok=False)
    inputs = [root / name for name in ("endgames", "repeat")]
    for folder in inputs:
        collect(folder, spec)
    manifest, games = load(inputs[0], spec)
    repeat, other = load(inputs[1], spec)
    compare_games(games, other)
    if manifest["files"] != repeat["files"] or max(map(int, manifest["inference"]["forward_fill"])) > 2:
        raise ValueError("endgame journals differ or collection was not heavily padded")
    steps = check_short_training(root / "recovery", games, device)
    for folder, seal in zip(inputs, (manifest, repeat), strict=True):
        verify_files(folder, seal)
    result = dict(passed=True, spec=digest(spec), variant=asdict(CANDIDATE), limits=LIMITS,
                  identical_journals=True, exact_recovery=True, collection=manifest["inference"], steps=steps)
    _write(root / "acceptance.json", result)
    print("Short acceptance passed", steps[0]["profile"]["microbatches"],
          "max frozen error", steps[0]["metrics"]["max_abs_ratio_deviation"])


def check_short_training(folder, games, device):
    samples = [s for g in games.values() for s in game_samples(g)]
    batches = [[samples[i] for i in shuffled_order(batch_identity(games), len(samples), 2303, epoch, 128).order]
               for epoch in range(2)]
    print("Checking both shuffled updates against serial replay", flush=True)
    oracle = verify(batches, device, LIMITS)
    states = []
    steps = verify(batches, device, LIMITS, CANDIDATE, oracle, capture=states)
    frozen = steps[0]["profile"]["microbatches"]
    if not any(g["moves"] == 4 and max(g["fills"]) >= 251 for g in frozen):
        raise ValueError("missing frozen four-move comparison at >=95% network occupancy")
    print("Checking interrupted training against uninterrupted weights and Adam", flush=True)
    recover(folder, games, device, states)
    return steps


def require_short(root, device):
    gate = read(root / "acceptance.json")
    spec = specification(device, False, "scaled264")
    if (gate["passed"] is not True or gate["spec"] != digest(spec) or gate["variant"] != asdict(CANDIDATE)
            or gate["limits"] != LIMITS):
        raise ValueError("short acceptance required on this source, configuration and runtime")
    return gate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("short", "collect", "sample", "full"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--output", type=Path, help="fresh sibling for a new sample attempt")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    root, device = args.root, args.device
    if args.stage != "collect" and (args.resume or args.reuse):
        parser.error("--resume and --reuse apply only to collection")
    if args.output and args.stage != "sample":
        parser.error("--output applies only to sample")
    configure(device)
    check_operations(device)
    if args.stage == "short":
        return short(root, device)
    gate = require_short(root, device)
    spec = specification(device, True, "scaled264")
    folder = root / "input"
    if args.stage == "collect":
        manifest = collect(folder, spec, resume=args.resume, reuse=args.reuse)
        print("Sealed", manifest["moves"], "moves, collection seconds", manifest["collection_seconds"])
        return
    manifest, games = load(folder, spec)
    if args.stage == "sample":
        output = args.output or root / "sample"
        config, records, _ = screen(folder, output, manifest, games, spec, limits=LIMITS, repeats=3, moves=128)
        report_264(output, manifest, config, records, gate)
    else:
        with workspace(root / "full", "acceptance.json"):
            path = root / "full/acceptance.json"
            if path.exists():
                raise ValueError("full acceptance result already exists")
            result = paired(P, games, device, 4, workers=2, **CANDIDATE.flags())
            verify_files(folder, manifest)
            _write(path, dict(passed=True, input_sha256=digest(manifest), **result))
            print("Full acceptance passed", len(result["steps"]), "updates,", path)


if __name__ == "__main__":
    main()
