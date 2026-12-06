"""Measure fresh, complete PPO games at step 72 with a batch of one and sixteen."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random

import chess
import torch

from chess_rl.evaluation.matches import turn_seed
from chess_rl.runtime import configure
from chess_rl.search.ppo import MoveTrace, TRAVERSALS, replay_move
from chess_rl.selfplay import _read
from chess_rl.selfplay_batching import collector_for
from chess_rl.selfplay_benchmark import hardware
from chess_rl.selfplay_campaign import _sha256, _source
from chess_rl.selfplay_execution import Execution, source_identity
from chess_rl.training.search_ppo_collection import collect_queued_games
from scripts.profile_search_ppo_collection import profile_window

ROOT = Path(__file__).resolve().parents[1]
PIN = ROOT / "jobs/b200/search-ppo-step72.sha256"
GAMES = 24
BATCH = 16
BETA = 0.35
SEED = 20261205
RATIO_ATOL = 1e-6
FIXTURE_FENS = ("7k/8/8/8/8/8/R7/K7 w - - 97 80", "k7/r7/8/8/8/8/8/7K b - - 97 80")


def game_list(count, fixture=False):
    jobs = []
    for i in range(count):
        name = f"game-{i + 1:03d}"
        fen = FIXTURE_FENS[i % 2] if fixture else chess.STARTING_FEN
        jobs.append(dict(game_id=name, seed=turn_seed(SEED, i, name), initial_fen=fen,
                         history_complete=not fixture))
    return jobs


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def collection_rates(start, games):
    # Timestamps refer to registration, durable real moves and adjudicated game
    # completion. Integrate wall time once across the queue, never per thread.
    events = []
    for game in games:
        if len(game["move_times"]) != game["plies"]:
            raise ValueError("throughput requires exclusively fresh moves")
        events.append((game["started"], "start"))
        events.extend((t, "move") for t in game["move_times"])
        events.append((game["finished"], "finish"))
    active, reached_capacity = 0, False
    phases = {p: dict(seconds=0., moves=0) for p in ("ramp_up", "at_least_16_active", "tail")}
    previous = start
    for now, event in sorted(events):
        phase = "at_least_16_active" if active >= BATCH else "tail" if reached_capacity else "ramp_up"
        phases[phase]["seconds"] += now - previous
        if event == "move":
            phases[phase]["moves"] += 1
        elif event == "start":
            active += 1
            reached_capacity |= active >= BATCH
        else:
            active -= 1
        previous = now
    for phase in phases.values():
        phase["moves_per_second"] = phase["moves"] / phase["seconds"] if phase["seconds"] else None
    elapsed = previous - start
    total = sum(g["plies"] for g in games)
    return dict(wall_seconds=elapsed, total_real_moves=total, moves_per_second=total / elapsed,
                phases=phases, games=[{k: v for k, v in g.items() if k not in
                                      ("started", "finished", "move_times")} for g in games])


def replay_sample(trace, model, batch_size, shapes):
    def observe(_, args):
        shapes[tuple(args[0].shape)] += 1

    with model.register_forward_pre_hook(observe):
        replay = replay_move(trace, model, leaf_batch_size=batch_size, activation_checkpointing=False,
                             pad_leaf_batches=batch_size > 1)
    errors = (replay.ratios.detach() - 1).abs()
    return errors.numel(), errors.max().item()


def shape_counts(shapes):
    return [dict(shape=list(shape), forwards=n) for shape, n in sorted(shapes.items())]


def audit(directory, games, model, collection_size=1):
    """Read durable records. Replay one seeded ply per game with the trainer's parity shape."""
    rng = random.Random(SEED)
    model.requires_grad_(False)
    shapes, diagnostic_shapes = Counter(), Counter()
    samples, failures = [], []
    checked = decisions = 0
    worst = None
    for game in games:
        chosen = rng.randrange(game["plies"])
        for ply in range(game["plies"]):
            path = directory / game["game_id"] / f"move-{ply:04d}.json"
            try:
                trace = MoveTrace.from_dict(_read(path))
                trace.validate_budget()
                checked += 1
                if ply != chosen:
                    continue
                count, error = replay_sample(trace, model, 1, shapes)
                finite = math.isfinite(error)
                decisions += count
                if finite:
                    worst = error if worst is None else max(error, worst)
                sample = dict(game_id=game["game_id"], ply=ply, decisions=count,
                              max_abs_ratio_error=error if finite else None)
                samples.append(sample)
                if not finite or error > RATIO_ATOL:
                    if collection_size > 1:
                        n, matched = replay_sample(trace, model, collection_size, diagnostic_shapes)
                        sample["collection_shape_diagnostic"] = dict(
                            decisions=n, max_abs_ratio_error=matched if math.isfinite(matched) else None,
                            passed=matched <= RATIO_ATOL)
                    raise ValueError(f"maximum absolute ratio error {error} exceeds {RATIO_ATOL}")
            except (OSError, ValueError, RuntimeError, KeyError, TypeError, IndexError) as exc:
                failures.append(dict(file=str(path.relative_to(directory)), error=str(exc)))
    return dict(passed=not failures, root_vectors_checked=checked, decisions_checked=decisions,
                max_abs_ratio_error=worst, ratio_atol=RATIO_ATOL, selection_seed=SEED, samples=samples,
                replay_forward_shapes=shape_counts(shapes), diagnostic_forward_shapes=shape_counts(diagnostic_shapes),
                failures=failures)


def recovery_probe(directory, plan):
    # Isolated runs establish each game's own expected trace at this fixed padded
    # shape. Concurrent runs use distinct starting boards and must route identically.
    jobs = game_list(2, fixture=True)
    concurrent_fill = Counter()

    def play(folder, selected, on_move=None):
        with collector_for(plan) as (collector, checkpoint):
            try:
                _, games = collect_queued_games(directory / folder, plan, selected, collector, checkpoint,
                                                beta=BETA, on_move=on_move)
            finally:
                if len(selected) > 1:
                    concurrent_fill.update(collector.metrics["forward_fill"])
        return {g["game_id"]: g for g in games}

    class MoveBoundary(Exception):
        pass

    target = jobs[0]["game_id"]

    def interrupt(game_id, ply):
        if game_id == target and ply == 0:
            raise MoveBoundary()

    reference = {}
    for job in jobs:
        reference.update(play("isolated", [job]))
    try:
        play("resumed", jobs, interrupt)
    except MoveBoundary:
        pass
    else:
        raise RuntimeError("fixture missed the interruption")
    path = directory / "resumed" / target / "move-0000.json"
    if (path.parent / "completed.json").exists():
        raise ValueError("fixture failed to interrupt an unfinished game")
    original = path.read_bytes()
    restored = play("resumed", jobs)
    preserved = original == path.read_bytes() and len(restored[target]["move_times"]) == restored[target]["plies"] - 1
    matched = {name: reference[name]["trace_sha256"] == game["trace_sha256"]
               for name, game in restored.items()}
    shared = plan["execution"]["batch_size"] == 1 or max(concurrent_fill, default=0) >= 2
    return dict(passed=preserved and shared and all(matched.values()), interrupted_game=target,
                concurrent_forward_fill=dict(concurrent_fill),
                committed_move_preserved=preserved, matches_isolated_game=matched)


def measure(directory, plan, jobs, *, audit_replay=True):
    directory.mkdir()
    with collector_for(plan, warmup_forwards=2) as (collector, checkpoint):
        cuda = plan["device"] == "cuda:0"
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start, games = collect_queued_games(directory, plan, jobs, collector, checkpoint, beta=BETA)
        # RealEvaluator delivers owned CPU results, so no pending CUDA work is
        # charged to replay. End the wall clock at the last adjudicated game.
        peak = torch.cuda.max_memory_allocated() if cuda else None
        if [g["game_id"] for g in games] != sorted(j["game_id"] for j in jobs):
            raise ValueError("collection did not finish every declared game exactly once")
        report = collection_rates(start, games)
        counts = collector.metrics
        fill = counts["forward_fill"]
        forwards = sum(fill.values())
        useful = sum(size * n for size, n in fill.items())
        report.update(collector=counts, network_forwards=forwards, nonpadding_requests=useful,
                      actual_requests_per_forward=useful / forwards,
                      collection_forward_shape=[plan["execution"]["batch_size"], 64, 128],
                      peak_allocated_gpu_bytes=peak)
        print(f"{directory.name}: {report['total_real_moves']} moves in {report['wall_seconds']:.2f}s",
              flush=True)
        if audit_replay:
            report["replay"] = audit(directory, games, checkpoint.model, plan["execution"]["batch_size"])
    return report


def run(directory, device, *, fixture=False):
    expected, relative = PIN.read_text().split()
    path = ROOT / relative
    if _sha256(path) != expected:
        raise ValueError(f"step-72 checkpoint SHA-256 mismatch at {path}")
    directory.mkdir(parents=True, exist_ok=False)
    jobs = game_list(GAMES, fixture)
    plans = {}
    for mode, size in (("off", 1), ("on", BATCH)):
        execution = Execution(mode="batched", batch_size=size, workers=1, games_per_worker=GAMES)
        plans[mode] = dict(checkpoint=dict(path=str(path), sha256=expected), device=device,
                           execution=execution.to_dict())
    if device == "cuda:0":
        torch.cuda.get_device_properties(0)
    inputs = dict(workload="short CPU fixture" if fixture else "standard start", games=jobs,
                  plans=plans, seed=SEED, beta=BETA, traversals=TRAVERSALS, threads=torch.get_num_threads(),
                  interop_threads=torch.get_num_interop_threads(), warmup_forwards_per_mode=2,
                  hardware=hardware(), source=_source(), source_sha256=source_identity()["sha256"],
                  torch_version=str(torch.__version__))
    write_json(directory / "inputs.json", inputs)
    modes = {name: measure(directory / name, plan, jobs) for name, plan in plans.items()}
    for name, plan in plans.items():
        try:
            profile = profile_window(directory / "profile" / name, plan, jobs, BETA)
            modes[name]["profile"] = dict(passed=True, **profile)
        except (OSError, ValueError, RuntimeError) as exc:
            modes[name]["profile"] = dict(passed=False, error=str(exc))
        try:
            probe = recovery_probe(directory / "recovery" / name, plan)
        except (OSError, ValueError, RuntimeError) as exc:
            probe = dict(passed=False, error=str(exc))
        modes[name]["recovery"] = probe
    result = dict(inputs=inputs, modes=modes,
                  speedup_on_over_off=modes["on"]["moves_per_second"] / modes["off"]["moves_per_second"],
                  passed=all(m[check]["passed"] for m in modes.values()
                             for check in ("replay", "recovery", "profile")))
    write_json(directory / "comparison.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixture", action="store_true", help="short rule-ending positions for CPU smoke")
    args = parser.parse_args()
    if args.fixture and args.device != "cpu":
        parser.error("--fixture is a CPU smoke test")
    configure(args.device, threads=1)
    result = run(args.output, args.device, fixture=args.fixture)
    print(f"on/off throughput: {result['speedup_on_over_off']:.3f}x; result: {args.output / 'comparison.json'}")
    if not result["passed"]:
        raise SystemExit("Verification failed. See per-mode discrepancies and retained traces.")


if __name__ == "__main__":
    main()
