"""Compare buffered batch-16 PPO collection with the complete games and profile from job 2441."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from chess_rl.adapter import make_state
from chess_rl.evaluation.matches import digest
from chess_rl.runtime import configure
from chess_rl.search.real_evaluator import FixedInputBuffers, network_inputs
from chess_rl.selfplay import _read
from chess_rl.selfplay_benchmark import hardware
from chess_rl.selfplay_campaign import _sha256, _source
from chess_rl.selfplay_execution import Execution
from chess_rl.training.checkpoints import load_inference
from chess_rl.training.search_ppo import RATIO_ATOL, TrainSettings, load_completed_game, train_batch
from scripts import benchmark_search_ppo_collection as collection
from scripts.profile_search_ppo_collection import profile_window
from scripts.verify_search_ppo_minibatch import BATCH_SHA256, summarize

BASELINE = collection.ROOT / "runs/benchmarks/search-ppo-collection-2441"


def compare_inputs(parameter, positions, repeats=15):
    """Time host encoding, assembly and transfer. Check every row on the target device."""
    size = collection.BATCH
    if len(positions) != size:
        raise ValueError("input comparison requires sixteen real positions")
    pad = make_state()
    buffers = FixedInputBuffers(parameter, size)
    stats = {}
    # Dirty the entire scratch space before the first partial-fill comparison.
    buffers.prepare(positions)
    for fill in (1, 8, 16):
        real = positions[:fill]
        padded = real + [pad] * (size - fill)

        def reference():
            return network_inputs(parameter, padded)

        def buffered():
            return buffers.prepare(real)

        old = reference()
        new = buffered()
        equal = [a.shape == b.shape and a.dtype == b.dtype and a.device == b.device
                 and torch.equal(a.view(torch.uint8), b.view(torch.uint8)) for a, b in zip(old, new, strict=True)]
        row = stats[fill] = dict(features_equal=equal[0], masks_equal=equal[1],
                                 feature_shape=list(new[0].shape), legal_mask_shape=list(new[1].shape))
        timings = {"reference": [], "buffered": []}
        variants = [("reference", reference), ("buffered", buffered)]
        for i in range(repeats):
            for name, prepare in variants if i % 2 == 0 else reversed(variants):
                if parameter.is_cuda:
                    torch.cuda.synchronize(parameter.device)
                start = perf_counter()
                prepare()
                if parameter.is_cuda:
                    torch.cuda.synchronize(parameter.device)
                timings[name].append(perf_counter() - start)
        row["median_ms"] = {k: 1000 * median(v) for k, v in timings.items()}
        row["repeats_per_variant"] = repeats
    return stats


def frozen_replay(directory, source_dir, games, checkpoint, sha, *, retain=False):
    loaded = {g["game_id"]: load_completed_game(source_dir / g["game_id"], sha, checkpoint.checkpoint_id)
              for g in games}
    report = dict(ratio_atol=RATIO_ATOL)
    try:
        train_batch(directory, loaded, checkpoint, sha, TrainSettings(), verify_first=report, retain=retain)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    report["passed"] = summarize(report)
    collection.write_json(directory.parent / "replay.json", report)
    return report


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    report = dict(passed=False, source=_source(), baseline_job=2441, hardware=hardware())
    try:
        if "B200" not in torch.cuda.get_device_name(0):
            raise ValueError("this comparison requires a B200")
        sha, relative = collection.PIN.read_text().split()
        path = collection.ROOT / relative
        if _sha256(path) != sha:
            raise ValueError("step-72 checkpoint mismatch")
        baseline = json.loads((BASELINE / "comparison.json").read_text())
        inputs, old = baseline["inputs"], baseline["modes"]["on"]
        jobs = collection.game_list(collection.GAMES)
        plan = dict(checkpoint=dict(path=str(path), sha256=sha), device="cuda:0",
                    execution=Execution(mode="batched", workers=1, games_per_worker=24, batch_size=16).to_dict())
        old_plan = inputs["plans"]["on"]
        identities = sorted([g["game_id"], g["trace_sha256"]] for g in old["games"])
        if (digest(identities) != BATCH_SHA256 or old_plan["checkpoint"]["sha256"] != sha
                or old_plan["execution"] != plan["execution"] or old_plan["device"] != plan["device"]
                or inputs["games"] != jobs or inputs["seed"] != collection.SEED
                or inputs["beta"] != collection.BETA or inputs["traversals"] != collection.TRAVERSALS
                or round(old["moves_per_second"], 3) != 1.501 or old["total_real_moves"] != 3429):
            raise ValueError("job 2441 baseline or workload mismatch")
        checkpoint = load_inference(path, device=plan["device"])
        game_id = jobs[0]["game_id"]
        moves = _read(BASELINE / "on" / game_id / "completed.json")["moves"]
        plies = [i * len(moves) // collection.BATCH for i in range(collection.BATCH)]
        positions = [make_state(moves_uci=moves[:ply]) for ply in plies]
        report.update(checkpoint_sha256=sha, execution=plan["execution"], input_game=game_id, input_plies=plies,
                      baseline_hardware=inputs["hardware"], input_comparison=compare_inputs(
                          next(checkpoint.model.parameters()), positions))
        if not all(row["features_equal"] and row["masks_equal"] for row in report["input_comparison"].values()):
            raise ValueError("batch-16 input tensors differ")

        del checkpoint  # The timed collector owns the sole live model, as in job 2441.
        fresh = collection.measure(output / "on", plan, jobs, audit_replay=False)
        collection.write_json(output / "collection.json", fresh)
        baseline_rate = old["moves_per_second"]
        rate = fresh["moves_per_second"]
        report["throughput"] = dict(games=len(fresh["games"]), played_moves=fresh["total_real_moves"],
                                    elapsed_seconds=fresh["wall_seconds"], moves_per_second=rate,
                                    baseline_moves_per_second=baseline_rate, speedup=rate / baseline_rate,
                                    change_percent=100 * (rate / baseline_rate - 1))
        report["same_game_lengths_and_results"] = all(
            all(a[k] == b[k] for k in ("game_id", "seed", "plies", "winner", "ending"))
            for a, b in zip(fresh["games"], old["games"], strict=True))
        report["matching_game_trace_digests"] = sum(
            a["trace_sha256"] == b["trace_sha256"] for a, b in zip(fresh["games"], old["games"], strict=True))
        profile = profile_window(output / "profile", plan, jobs, collection.BETA)
        collection.write_json(output / "profile.json", profile)
        prep = {}
        for name, sample in (("baseline", old["profile"]), ("buffered", profile)):
            count = sample["owner_forwards_profiled"]
            if count != 32 or sample["owner_forwards_skipped"] != 8:
                raise ValueError("unexpected profile window")
            stage = sample["owner_stages"]["prepare_network_input"]
            prep[name] = dict(forwards=count, **stage, wall_ms_per_forward=1000 * stage["wall_seconds"] / count)
        report["input_preparation"] = prep
        prep["wall_speedup"] = prep["baseline"]["wall_seconds"] / prep["buffered"]["wall_seconds"]
        checkpoint = load_inference(path, device=plan["device"])
        replay = frozen_replay(output / "training", output / "on", fresh["games"], checkpoint, sha)
        report["replay"] = {k: replay[k] for k in ("passed", "ratio_atol", "decisions", "max_abs_ratio_error",
                                                    "worst_move", "root_vectors_matched", "replay_forward_shapes")}
        report["passed"] = replay["passed"]
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        collection.write_json(output / "comparison.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    configure("cuda:0", threads=1)
    result = run(args.output)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
