"""Job 2447 workload, one production PPO update, and a checkpoint handoff."""
import argparse
import json
import math
import os
import re
from pathlib import Path
from time import perf_counter

import torch

from chess_rl.evaluation.matches import digest
from chess_rl.runtime import configure
from chess_rl.selfplay import _read
from chess_rl.selfplay_benchmark import hardware
from chess_rl.selfplay_campaign import _sha256
from chess_rl.selfplay_execution import source_identity
from chess_rl.training.checkpoints import load_inference, restore_training
from chess_rl.training.search_ppo import TrainSettings, game_samples, train_batch, update_minibatch
from chess_rl.training.search_ppo_fast import collect_fast
from chess_rl.training.search_ppo_run import fast_plan, open_games
from scripts.benchmark_search_ppo_collection import BETA, PIN, ROOT, game_list, write_json
from scripts.benchmark_search_ppo_replay import compare_gradients, compare_losses
from scripts.verify_search_ppo_minibatch import BATCH_SHA256, summarize


def compare_games(reference, fresh, expected, actual):
    results = []
    for a, b in zip(expected, actual, strict=True):
        name = a["game_id"]
        if name != b["game_id"] or a["seed"] != b["seed"]:
            raise ValueError("game ID or seed changed")
        # v1 hashes queue topology and runtime together with the move records.
        # Rebind only the metadata, retaining every byte of semantic trace content.
        settings = _read(reference / name / "collection.json")
        current_settings = _read(fresh / name / "collection.json")
        for key in settings.keys() | current_settings.keys():
            if key != "execution" and settings.get(key) != current_settings.get(key):
                raise ValueError(f"{name}: frozen game setting changed: {key}")
        if a["plies"] == b["plies"] and (a["winner"], a["ending"]) != (b["winner"], b["ending"]):
            raise ValueError(f"{name}: adjudication changed at ply {a['plies']}")
        hashes = [digest(_read(fresh / name / f"move-{ply:04d}.json")) for ply in range(b["plies"])]
        actual_digest = digest([settings, hashes])
        same = actual_digest == a["trace_sha256"]
        row = dict(game_id=name, expected=a["trace_sha256"], actual=actual_digest,
                   journal_sha256=b["trace_sha256"], matched=same)
        if not same:
            for ply in range(max(a["plies"], b["plies"])):
                file = f"move-{ply:04d}.json"
                if ply >= min(a["plies"], b["plies"]):
                    row.update(first_differing_ply=ply, reason="length")
                    break
                old, new = _read(reference / name / file), _read(fresh / name / file)
                if old != new:
                    row.update(first_differing_ply=ply, differing_fields=[k for k in old if old[k] != new[k]])
                    for i, (x, y) in enumerate(zip(old["traversals"], new["traversals"])):
                        if x != y:
                            row.update(first_differing_traversal=i, expected_traversal=x, actual_traversal=y)
                            break
                    break
        results.append(row)
    return results


def reference_gradients(games, checkpoint, indices):
    samples = [s for name in sorted(games) for s in game_samples(games[name])]
    variants = []
    for recompute in (True, False):
        model = load_inference(checkpoint).model
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
        gradients = {}

        def capture(*_):
            gradients.update((k, p.grad.detach()) for k, p in model.named_parameters())

        optimizer.register_step_pre_hook(capture)
        metrics = update_minibatch(model, optimizer, [samples[i] for i in indices], check_behavior=True,
                                   clip_epsilon=.2, value_weight=1., activation_checkpointing=recompute)
        variants.append((metrics, gradients))
    (reference, ref_grad), (actual, grad) = variants
    compare_losses(reference, actual)
    return dict(**compare_gradients(ref_grad, grad), reference_ppo_loss=reference["ppo_loss"],
                retained_ppo_loss=actual["ppo_loss"], reference_outcome_loss=reference["outcome_loss"],
                retained_outcome_loss=actual["outcome_loss"])


def slurm_allocation():
    # SLURM_JOB_CPUS_PER_NODE describes the allocation. CPUS_PER_TASK describes
    # the request, and process affinity may expose more logical CPUs than either.
    raw = os.environ.get("SLURM_JOB_CPUS_PER_NODE", "")
    match = re.fullmatch(r"(\d+)(?:\(x1\))?", raw)
    return dict(requested_cpus_per_task=os.environ.get("SLURM_CPUS_PER_TASK"),
                job_cpus_per_node=raw, allocated_cpus=int(match[1]) if match else None,
                process_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None)


def measure_training(output, game_dir, collection, path, sha, device, report, *, timing_only=False):
    """Time a production update. Acceptance also verifies frozen replay, reload and handoff."""
    cpu_fixture = device == "cpu"
    started = perf_counter()
    games = open_games(game_dir, collection, sha)
    if any(games[g["game_id"]].identity != g["trace_sha256"] for g in collection["games"]):
        raise ValueError("a saved game differs from its collection report")
    if sum(len(game.traces) for game in games.values()) != collection["total_real_moves"]:
        raise ValueError("saved move count differs from its collection report")
    checkpoint = load_inference(path, device=device)
    reopen_seconds = perf_counter() - started
    settings = TrainSettings()
    if not timing_only:
        verify = report["frozen_replay"] = {}
        train_batch(output / "verify", games, checkpoint, sha, settings, verify_first=verify, retain=True)
        verify["passed"] = summarize(verify)
        if not verify["passed"] or (not cpu_fixture and verify["decisions"] != 4717):
            raise ValueError("frozen first-minibatch parity failed")
    train = output / "training"
    if not cpu_fixture:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    trained, updated = train_batch(train, games, checkpoint, sha, settings, stop_after_updates=1, retain=True)
    elapsed = perf_counter() - started
    timing = _read(train / "timing-000001.json")
    step = _read(train / "update-000001.json")
    report["update"] = dict(**timing, moves=step["moves"], decisions=step["decisions"],
                            max_abs_ratio_deviation=step["max_abs_ratio_deviation"],
                            preparation_and_checkpoint_inclusive_seconds=elapsed,
                            peak_gpu_bytes=(None if cpu_fixture else torch.cuda.max_memory_allocated()))
    if not cpu_fixture:
        steps = 2 * math.ceil(collection["total_real_moves"] / settings.batch_size)
        # Include measured per-step publication cost and charge pool setup once.
        step_seconds = timing["minibatch_seconds"] + timing["checkpoint_seconds"]
        training_seconds = reopen_seconds + elapsed + (steps - 1) * step_seconds
        seconds = collection["including_model_load_seconds"] + training_seconds
        count = len(games)
        rollouts_per_day = math.floor(86400 / seconds)
        report["budget"] = dict(steps=steps, reopen_seconds=reopen_seconds, estimated_two_pass_seconds=training_seconds,
                                estimated_cycle_seconds=seconds, games_per_gpu_hour=count * 3600 / seconds,
                                whole_24_game_rollouts_per_day=rollouts_per_day,
                                recommended_games_per_24_gpu_hours=count * rollouts_per_day)
    if timing_only:
        return
    reloaded = load_inference(updated, device=device)
    loaded_state = reloaded.model.state_dict()
    if not all(torch.equal(p, loaded_state[k]) for k, p in trained.state_dict().items()):
        raise ValueError("checkpoint reload differs from trained model")
    restored = restore_training(updated, expected_config=reloaded.config, expected_provenance=reloaded.provenance,
                                expected_ppo_batch=reloaded.provenance["trace_batch_sha256"])
    if restored.progress.step != 1 or step["move_indices"] != [
            m["pool_index"] for m in verify["moves"]]:
        raise ValueError("unexpected restored optimizer or first minibatch")
    before = load_inference(path)
    if not any(not torch.equal(p.cpu(), q) for p, q in zip(trained.parameters(), before.model.parameters(), strict=True)):
        raise ValueError("optimizer did not update weights")
    if cpu_fixture:
        report["saved_trace_gradients"] = reference_gradients(
            games, path, [m["pool_index"] for m in verify["moves"]])
    del trained, restored, before, checkpoint, reloaded, loaded_state, games
    next_plan = fast_plan(updated, _sha256(updated), device)
    probe = collect_fast(output / "next-rollout", next_plan, game_list(1, fixture=True), beta=BETA)
    report["next_rollout"] = dict(checkpoint=next_plan["checkpoint"], games=probe["games"])


def time_saved(source, output, cpu_fixture=False):
    device = "cpu" if cpu_fixture else "cuda:0"
    configure(device, threads=1)
    original = json.loads((source / "acceptance.json").read_bytes())
    collection = original["collection"]
    sha, relative = PIN.read_text().split()
    path = ROOT / relative
    if _sha256(path) != sha or original["plan"]["checkpoint"]["sha256"] != sha:
        raise ValueError("saved collection and pinned checkpoint must agree")
    if len({g["game_id"] for g in collection["games"]}) != 24 or len(collection["games"]) != 24:
        raise ValueError("timing requires the saved 24-game workload")
    if not cpu_fixture:
        gpu = original["hardware"]["gpu"]
        props = torch.cuda.get_device_properties(0)
        if props.name != gpu["name"] or props.total_memory != gpu["total_memory"]:
            raise ValueError("timing requires the collection GPU profile")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(mode="timing_only", collection_source=str(source), checkpoint_sha256=sha,
                  device=device, source_sha256=source_identity()["sha256"], allocation=slurm_allocation(),
                  collection_seconds=collection["including_model_load_seconds"])
    try:
        measure_training(output, source / "games", collection, path, sha, device, report, timing_only=True)
        print(json.dumps(report, indent=2), flush=True)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_json(output / "timing.json", report)


def benchmark(output, cpu_fixture=False):
    device = "cpu" if cpu_fixture else "cuda:0"
    configure(device, threads=1)
    output.mkdir(parents=True, exist_ok=False)
    if not cpu_fixture:
        torch.cuda.get_device_properties(0)
    report = dict(passed=False, source_sha256=source_identity()["sha256"], hardware=hardware(),
                  slurm_allocation=slurm_allocation())
    try:
        sha, relative = PIN.read_text().split()
        path = ROOT / relative
        jobs = game_list(24, fixture=cpu_fixture)
        if cpu_fixture:
            base = ROOT / "runs/benchmarks/search-ppo-collection-cpu-dec05"
            old = json.loads((base / "comparison.json").read_text())["modes"]["on"]
        else:
            base = ROOT / "runs/benchmarks/search-ppo-inputs-2447"
            old = json.loads((base / "collection.json").read_text())
            prior = json.loads((base / "comparison.json").read_text())
            if (not prior["passed"] or prior["checkpoint_sha256"] != sha or old["total_real_moves"] != 3429
                    or round(old["moves_per_second"], 3) != 1.623):
                raise ValueError("job 2447 fixture identity mismatch")
            props = torch.cuda.get_device_properties(0)
            baseline_game = old["games"][0]["game_id"]
            metadata = _read(base / "on" / baseline_game / "collection.json")
            gpu = metadata["execution"]["runtime"]["cuda_runtime"]
            if ("B200" not in props.name or props.name != gpu["name"] or props.total_memory != gpu["total_memory"]
                    or report["slurm_allocation"]["allocated_cpus"] != 6
                    or report["slurm_allocation"]["requested_cpus_per_task"] != "6"):
                raise ValueError("acceptance requires job 2447's MIG profile and a six-CPU Slurm allocation")
        expected = sorted(old["games"], key=lambda g: g["game_id"])
        if [g["seed"] for g in expected] != [j["seed"] for j in jobs]:
            raise ValueError("baseline seeds changed")
        if not cpu_fixture and digest([[g["game_id"], g["trace_sha256"]] for g in expected]) != BATCH_SHA256:
            raise ValueError("baseline traces differ from the pinned workload")
        plan = fast_plan(path, sha, device)
        baseline_settings = _read(base / "on" / expected[0]["game_id"] / "collection.json")
        for key in ("batch_size", "max_wait_ms", "flush_policy", "padding"):
            if plan["execution"][key] != baseline_settings["execution"]["queue"][key]:
                raise ValueError(f"job 2447 queue mismatch for {key}")
        report.update(plan=plan, jobs=jobs, beta=BETA, baseline_seconds=old["wall_seconds"])
        if not cpu_fixture:
            torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        collection = collect_fast(output / "games", plan, jobs, beta=BETA)
        collection["including_model_load_seconds"] = perf_counter() - started
        report["collection"] = collection
        if [w["slots"] for w in collection["workers"]] != [5, 5, 5, 5, 4]:
            raise ValueError("expected five search processes with 5/5/5/5/4 slots")
        if not cpu_fixture:
            speedup = collection["moves_per_second"] / 1.623
            report["throughput_comparison"] = dict(
                effect="Implementation changes and two additional Slurm CPUs combined",
                baseline_job=2447, baseline_cpus=4, baseline_moves_per_second=1.623,
                allocated_cpus=report["slurm_allocation"]["allocated_cpus"],
                moves_per_second=collection["moves_per_second"], speedup=speedup,
                change_percent=100 * (speedup - 1))
        report["collection_peak_gpu_bytes"] = (None if cpu_fixture else torch.cuda.max_memory_allocated())
        parity = compare_games(base / "on", output / "games", expected, collection["games"])
        report["game_parity"] = parity
        report["matching_game_trace_digests"] = sum(row["matched"] for row in parity)
        if not all(row["matched"] for row in parity):
            raise ValueError("trace divergence from job 2447")
        measure_training(output, output / "games", collection, path, sha, device, report)
        report["passed"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_json(output / "acceptance.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-fixture", action="store_true", help="verify against the saved short CPU games")
    parser.add_argument("--time-saved", type=Path, metavar="COLLECTION", help="time one optimizer step on saved games")
    args = parser.parse_args()
    if args.time_saved is not None:
        time_saved(args.time_saved, args.output, args.cpu_fixture)
    else:
        benchmark(args.output, args.cpu_fixture)
