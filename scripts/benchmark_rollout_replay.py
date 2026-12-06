"""Read-only, paired search-PPO comparison on completed rollout 1."""
import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import fields
from itertools import batched
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import torch

from chess_rl.adapter import ChessState
from chess_rl.evaluation.matches import digest
from chess_rl.runtime import configure
from chess_rl.search import ppo, real_evaluator
from chess_rl.search.prepared_ppo import prepare_move, replay_prepared
from chess_rl.selfplay import _read
from chess_rl.selfplay_campaign import _sha256
from chess_rl.training.checkpoints import cuda_runtime_config, load_inference, restore_training
from chess_rl.training.search_ppo import (RATIO_ATOL, _ReplayOutOfMemory, TrainSettings, batch_identity, game_samples,
                                          load_completed_game, shuffled_order, update_minibatch)
from chess_rl.training.search_ppo_pilot import peak_rss_bytes
from scripts.benchmark_search_ppo_replay import TOLERANCE, compare_gradients, compare_losses

MODES = ("reference", "prepared", "prepared-root")
PRODUCTION = Path("runs/train/ppo-1/rollout-0001")
SOURCE = Path("artifacts/p-1m/step-090000.pt")
P_SHA = "cf7442ee28969d7d93f5ab37a4829400f2c73efb319b6b08a1717d7adfe26dd2"
FIXTURE = Path("runs/benchmarks/search-ppo-fast-5workers-cpu")


def sync(device):
    if device == "cuda:0":
        torch.cuda.synchronize()


def memory_bytes(plan):
    """Incremental owned objects, excluding the pre-existing source trace.

    getsizeof includes owned NumPy buffers. Summing per move slightly overcounts
    shared immutable Python scalars across plans.
    """
    seen = set()

    def size(obj):
        if id(obj) in seen:
            return 0
        seen.add(id(obj))
        children = obj if isinstance(obj, tuple) else ()
        return sys.getsizeof(obj) + sum(size(v) for v in children)

    return sys.getsizeof(plan) + sum(size(getattr(plan, f.name)) for f in fields(plan) if f.name != "trace")


def inputs(cpu, report):
    folder = FIXTURE if cpu else PRODUCTION
    training = folder / "training"
    manifest = _read(training / "training.json")
    settings = TrainSettings(**manifest["settings"])
    if cpu:
        expected, file = Path("jobs/b200/search-ppo-step72.sha256").read_text().split()
        source = Path(file)
    else:
        expected, source = P_SHA, SOURCE
        boundary = _read(folder / "trained.json")
        if (boundary["checkpoint"] != "update-000338.pt" or boundary["collection_sha256"] != expected
                or _sha256(training / boundary["checkpoint"]) != boundary["sha256"]):
            raise ValueError("unexpected rollout 1 checkpoint boundary")
        report["historical_rollout"] = boundary
        times = [_read(training / f"timing-{i:06d}.json") for i in range(1, 339)]
        report["historical_update_totals"] = {
            k: sum(row[k] for row in times) for k in
            ("minibatch_seconds", "replay_seconds", "backward_seconds", "checkpoint_seconds")
        }
    if _sha256(source) != expected or manifest["source_sha256"] != expected:
        raise ValueError("wrong collection checkpoint")
    frozen_id = load_inference(source).checkpoint_id
    journals = folder / "games" if cpu else folder
    games = {p.name: load_completed_game(p, expected, frozen_id) for p in sorted(journals.glob("game-*"))}
    identity = batch_identity(games)
    if (manifest["trace_batch_sha256"] != identity or settings.batch_size != 16 or manifest["passes"] != 2
            or not manifest.get("retain_activations") or any(g.collection_batch_size != 16 for g in games.values())):
        raise ValueError("saved training recipe or pooled game digests disagree")
    targets = _read(training / "targets.json")
    samples, rows = [], []
    for game_id, game in sorted(games.items()):
        for ply, s in enumerate(game_samples(game, gae_lambda=settings.gae_lambda)):
            rows.append(dict(game_id=game_id, ply=ply, white=s.white, root_value=s.trace.root_value,
                             advantage=s.advantage, outcome_class=s.outcome_class))
            samples.append(s)
    if rows != targets or digest(rows) != manifest["targets_sha256"]:
        raise ValueError("recomputed move-level advantages differ from saved targets")
    if not cpu and (len(games), len(samples)) != (24, 2690):
        raise ValueError("expected the completed 24-game, 2690-move rollout")
    report.update(source=str(source), source_sha256=expected, identity=identity, games=len(games),
                  moves=len(samples), settings=manifest["settings"])
    batches = []
    for epoch in range(2):
        order = shuffled_order(identity, len(samples), settings.shuffle_seed, epoch, settings.batch_size)
        chunks = list(batched(order.order, settings.batch_size))
        # Four equally spaced full updates and the true final partial, from each original permutation.
        positions = [0] if cpu else [0, len(chunks)//4, len(chunks)//2, 3*len(chunks)//4, len(chunks)-1]
        for pos in positions:
            step = epoch * len(chunks) + pos + 1
            indices = chunks[pos]
            if not cpu or step == 1:
                log = _read(training / f"update-{step:06d}.json")
                if log["move_indices"] != list(indices) or log["pass_index"] != epoch or log["step"] != step:
                    raise ValueError("sampled order differs from the committed minibatch")
            prior = (1 if cpu and epoch else step - 1)
            path = training / f"update-{prior:06d}.pt" if prior else source
            batches.append(dict(pass_index=epoch, step=step, start_step=prior, checkpoint=str(path),
                                indices=indices))
    selected = sorted({i for b in batches for i in b["indices"]})
    details = {i: dict(game_id=rows[i]["game_id"], ply=rows[i]["ply"], game_length=len(games[rows[i]["game_id"]].traces),
                       max_depth=max(len(t.choices) for t in samples[i].trace.traversals),
                       decisions=sum(len(t.choices) for t in samples[i].trace.traversals))
               for i in selected}
    if not cpu and any(len({r[key] for r in details.values()}) < 2 for key in ("game_id", "game_length", "max_depth")):
        raise ValueError("sample lacks game, length or search depth diversity")
    report.update(batches=batches, sample=details, updates_per_pass=len(chunks))
    return settings, samples, source, batches, selected


def start_state(batch, device, settings, identity):
    path = batch["checkpoint"]
    frozen = load_inference(path, device=device)
    if next(frozen.model.parameters()).dtype != torch.float32:
        raise ValueError("expected FP32 collection model")
    if batch["start_step"] == 0:
        return frozen.model, torch.optim.Adam(frozen.model.parameters(), lr=settings.learning_rate,
                                              foreach=False, fused=False)
    restored = restore_training(path, expected_config=frozen.config, expected_provenance=frozen.provenance,
                                expected_ppo_batch=identity)
    if restored.progress.step != batch["start_step"]:
        raise ValueError("incorrect saved Adam step")
    return restored.model, restored.optimizer


def profile_reference(model, samples, indices, device):
    """Exclusive wall intervals. Synchronization belongs ONLY to this diagnostic."""
    results = []
    for i in indices:
        parts = Counter()
        def instrument(stack, owner, name, category):
            original = getattr(owner, name)

            def measured(*args, **kwargs):
                sync(device)
                started = perf_counter()
                result = original(*args, **kwargs)
                sync(device)
                parts[category] += perf_counter() - started
                return result
            stack.enter_context(patch.object(owner, name, measured))

        with ExitStack() as stack:
            for owner, name, key in (
                    (ppo, "make_state", "board"), (ChessState, "copy", "board"), (ppo, "apply_move", "board"),
                    (ppo, "terminal_result", "board"), (real_evaluator, "network_inputs", "features_masks_transfer"),
                    (model, "forward", "neural_forward"), (ppo, "_legal_ids", "legal_ids_to_host"),
                    (ppo._ReplayNode, "log_prob", "conditional_puct"),
                    (ppo._ReplayNode, "backup", "backup")):
                instrument(stack, owner, name, key)
            sync(device)
            started = perf_counter()
            r = ppo.replay_move(samples[i].trace, model, leaf_batch_size=16, pad_leaf_batches=True,
                                activation_checkpointing=False)
            sync(device)
            wall = perf_counter() - started
            del r
        results.append(dict(pool_index=i, seconds=dict(parts), wall_seconds=wall,
                            other_seconds=wall - sum(parts.values())))
    return results


def ratio_gate(model, samples, cache, selected, frozen):
    worst_delta = worst_behavior = 0.
    decisions = 0
    failures = []
    for i in selected:
        trace = samples[i].trace
        opts = dict(leaf_batch_size=16, pad_leaf_batches=True, activation_checkpointing=False)
        ref = ppo.replay_move(trace, model, **opts)
        expected = ref.ratios.detach()
        if ref.root_visits != trace.root_visits:
            raise ValueError(f"reference root counts differ at pool index {i}")
        del ref
        shapes = Counter()
        def observe(module, args):
            shapes[tuple(args[0].shape)] += 1
        with model.register_forward_pre_hook(observe):
            actual = replay_prepared(cache[i], model, **opts)
        if actual.root_visits != trace.root_visits or set(shapes) != {(16, 64, 128)}:
            raise ValueError(f"prepared replay root counts or shape differ at pool index {i}")
        value = actual.ratios.detach()
        try:
            torch.testing.assert_close(value, expected, **TOLERANCE)
        except AssertionError as exc:
            failures.append(dict(pool_index=i, comparison_error=str(exc)))
        delta = (value - expected).abs().max().item()
        behavior = max((v - 1).abs().max().item() for v in (value, expected))
        if frozen and not behavior <= RATIO_ATOL:
            failures.append(dict(pool_index=i, frozen_ratio_error=behavior))
        worst_delta = max(delta, worst_delta)
        worst_behavior = max(behavior, worst_behavior)
        decisions += expected.numel()
        del actual
    return dict(passed=not failures, failures=failures, moves=len(selected), decisions=decisions,
                max_ratio_difference=worst_delta, max_deviation_from_collection=worst_behavior)


def update(mode, batch, settings, samples, cache, device, identity, capture=False):
    model, opt = start_state(batch, device, settings, identity)
    subset = [samples[i] for i in batch["indices"]]
    plans = None if mode == "reference" else [cache[i] for i in batch["indices"]]
    grads = {}
    if capture:
        def snapshot(*_):
            grads.update((k, p.grad.detach()) for k, p in model.named_parameters())
        opt.register_step_pre_hook(snapshot)
    timing = {}
    sync(device)
    if device == "cuda:0":
        torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    opts = dict(clip_epsilon=settings.clip_epsilon, value_weight=settings.value_weight,
                leaf_batch_size=settings.leaf_batch_size, prepared=plans, reuse_root=mode == "prepared-root",
                timing=timing, check_behavior=batch["start_step"] == 0)
    try:
        metrics = update_minibatch(model, opt, subset, activation_checkpointing=False, **opts)
    except _ReplayOutOfMemory:
        metrics = None
    if metrics is None:
        torch.cuda.empty_cache()
        metrics = update_minibatch(model, opt, subset, activation_checkpointing=True, **opts)
        timing["recomputed_after_oom"] = True
    sync(device)
    timing["update_seconds"] = perf_counter() - started
    if device == "cuda:0":
        timing["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated()
    data = None
    if capture:
        state = {name: p.detach().cpu() for name, p in model.named_parameters()}
        moments = {f"{name}.{key}": v.detach().cpu() for name, p in model.named_parameters()
                   for key, v in opt.state[p].items()}
        data = ({k: v.cpu() for k, v in grads.items()}, state, moments)
    return timing | metrics, data


def parity(reference, candidate):
    expected, tensors = reference
    actual, other = candidate
    compare_losses(expected, actual)
    result = compare_gradients(tensors[0], other[0])
    for label, left, right in zip(("updated_parameters", "adam_state"), tensors[1:], other[1:], strict=True):
        if left.keys() != right.keys():
            raise ValueError(f"{label} names differ")
        maximum = 0.
        for name, ref in left.items():
            torch.testing.assert_close(right[name], ref, **TOLERANCE, msg=lambda msg: f"{label} {name}: {msg}")
            maximum = max(maximum, (right[name] - ref).abs().max().item())
        result[label] = dict(tensors=len(left), max_abs_difference=maximum)
    return result | {k: actual[k] for k in ("ppo_loss", "outcome_loss")}


def summarize(report):
    rows = report["timings"]
    prep = report["cache"]
    results = {}
    for mode in MODES:
        cold = 0 if mode == "reference" else prep["selected_preparation_seconds"]
        seconds = sum(row[mode]["update_seconds"] for row in rows)
        results[mode] = dict(update_seconds=seconds, preparation_seconds=cold, cold_sample_seconds=seconds+cold,
                             replay_seconds=sum(row[mode]["replay_seconds"] for row in rows),
                             backward_seconds=sum(row[mode]["backward_seconds"] for row in rows))
        baseline = results["reference"]["cold_sample_seconds"]
        results[mode]["seconds_saved_including_preparation"] = baseline - (seconds + cold)
        results[mode]["percent_saved_including_preparation"] = 100 * (1 - (seconds + cold) / baseline)
        if "peak_gpu_allocated_bytes" in rows[0][mode]:
            results[mode]["peak_gpu_allocated_bytes"] = max(row[mode]["peak_gpu_allocated_bytes"] for row in rows)
    report["measured"] = results
    if report["cpu_fixture"]:
        return
    # Paired time differences by pass and actual batch size. Keep collection,
    # checkpoint writes and all other measured rollout overhead at historical cost.
    projections = {}
    for mode in MODES:
        saved = 0.
        for epoch in range(2):
            for partial in (False, True):
                group = [r for r in rows if r["pass_index"] == epoch and (r[mode]["moves"] < 16) == partial]
                count = 1 if partial else report["updates_per_pass"] - 1
                differences = [r["reference"]["update_seconds"] - r[mode]["update_seconds"] for r in group]
                saved += count * sum(differences) / len(group)
        if mode != "reference":
            saved -= prep["full_preparation_seconds"]
        baseline = report["historical_rollout"]["timing"]
        duration = baseline["elapsed_seconds"] if baseline["fresh_rollout"] else 76 * 60 + 58
        projections[mode] = dict(projected_seconds_saved=saved, projected_cycle_seconds=duration - saved,
                                 projected_cycle_percent_saved=100 * saved / duration)
    report["projected"] = projections
    eligible = [mode for mode in MODES if mode == "reference" or report["eligible"][mode]]
    report["recommended_mode"] = max(eligible, key=lambda m: projections[m]["projected_seconds_saved"])


def run(cpu, report, save):
    device = "cpu" if cpu else "cuda:0"
    configure(device, threads=1)
    report.update(cpu_fixture=cpu, device=device, torch_version=str(torch.__version__),
                  revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  slurm_job_id=os.getenv("SLURM_JOB_ID"), tolerance=TOLERANCE, frozen_ratio_atol=RATIO_ATOL)
    if not cpu:
        report["cuda_runtime"] = cuda_runtime_config()
        report["gpu"] = torch.cuda.get_device_name()
        if "B200" not in report["gpu"]:
            raise ValueError("expected B200 allocation")
    settings, samples, source, batches, selected = inputs(cpu, report)
    if not cpu:
        path = PRODUCTION / "training" / report["historical_rollout"]["checkpoint"]
        model, opt = start_state(dict(checkpoint=str(path), start_step=338), device, settings, report["identity"])
        steps = {int(state["step"].item()) for state in opt.state.values()}
        if steps != {338} or len(opt.state) != len(list(model.parameters())):
            raise ValueError("final Adam state is incomplete")
        report["continuation"] = dict(checkpoint=str(path), adam_parameter_states=len(opt.state),
                                      adam_step=338, next_step=339)
        del model, opt
    cache, prep_times = {}, [0.] * len(samples)
    print(f"Preparing {len(samples)} saved moves once", flush=True)
    before = peak_rss_bytes()
    first_pass = shuffled_order(report["identity"], len(samples), settings.shuffle_seed, 0, settings.batch_size)
    for i in first_pass.order:
        started = perf_counter()
        cache[i] = prepare_move(samples[i].trace)
        prep_times[i] = perf_counter() - started
    # Include a promotion decision in the correctness gate whenever the pool has one.
    gate_indices = list(selected)
    promotion = next((i for i, plan in cache.items()
                      if any(plan.legal_ids[n][edge] >= 4096 for path in plan.paths for n, edge, _, _ in path)), None)
    if promotion is not None and promotion not in gate_indices:
        gate_indices.append(promotion)
    report["promotion_gate_pool_index"] = promotion
    report["cache"] = dict(
        full_preparation_seconds=sum(prep_times),
        selected_preparation_seconds=sum(prep_times[i] for i in selected),
        unique_selected_moves=len(selected),
        full_cache_owned_bytes_upper_bound=sys.getsizeof(cache) + sum(sys.getsizeof(i) + memory_bytes(p) for i, p in cache.items()),
        dense_feature_bytes=sum(len(p.legal_ids) * 64 * 128 * 4 for p in cache.values()),
        rss_peak_before_bytes=before, rss_peak_after_bytes=peak_rss_bytes(),
    )
    save()
    diverse = sorted(selected, key=lambda i: report["sample"][i]["decisions"])
    profile_indices = [diverse[0], diverse[len(diverse)//2], diverse[-1]]
    model = load_inference(source, device=device).model
    report["profile_reference"] = profile_reference(model, samples, profile_indices, device)
    report["ratio_parity"] = {"frozen": ratio_gate(model, samples, cache, gate_indices, True)}
    del model
    later = next(b for b in batches if b["pass_index"] == 1)
    model = load_inference(later["checkpoint"], device=device).model
    report["ratio_parity"]["updated"] = ratio_gate(model, samples, cache, gate_indices, False)
    del model
    save()
    report["update_parity"] = []
    for batch in (batches[0], later):
        print(f'Checking losses, gradients and Adam from step {batch["start_step"]}', flush=True)
        row = dict(start_step=batch["start_step"])
        reference = update("reference", batch, settings, samples, cache, device, report["identity"], True)
        for mode in MODES[1:]:
            candidate = update(mode, batch, settings, samples, cache, device, report["identity"], True)
            try:
                row[mode] = parity(reference, candidate) | dict(passed=True)
            except AssertionError as exc:
                row[mode] = dict(passed=False, error=str(exc))
            del candidate
        del reference
        report["update_parity"].append(row)
        save()
    report["timings"] = []
    for n, batch in enumerate(batches):
        print(f'Measuring pass {batch["pass_index"]+1}, update {batch["step"]}', flush=True)
        row = dict(step=batch["step"], pass_index=batch["pass_index"])
        for mode in MODES[n % 3:] + MODES[:n % 3]:
            row[mode], _ = update(mode, batch, settings, samples, cache, device, report["identity"])
        row["loss_comparison"] = {}
        for mode in MODES[1:]:
            try:
                compare_losses(row["reference"], row[mode])
                row["loss_comparison"][mode] = dict(passed=True)
            except AssertionError as exc:
                row["loss_comparison"][mode] = dict(passed=False, error=str(exc))
        report["timings"].append(row)
        save()
    ratios_ok = all(r["passed"] for r in report["ratio_parity"].values())
    report["eligible"] = {
        mode: ratios_ok and all(r[mode]["passed"] for r in report["update_parity"])
        and all(r["loss_comparison"][mode]["passed"] for r in report["timings"])
        for mode in MODES[1:]
    }
    summarize(report)
    report["passed"] = report["eligible"]["prepared"]
    if not cpu:
        print("Recommended replay mode:", report["recommended_mode"], flush=True)
        print(json.dumps(report["projected"], indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--cpu-fixture", action="store_true")
    args = ap.parse_args()
    if args.output.resolve().is_relative_to(Path("runs/train").resolve()):
        ap.error("choose a separate benchmark output directory")
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "comparison.json"
    report = {"passed": False}

    def save():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(path)
    try:
        run(args.cpu_fixture, report, save)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save()
        print(f"passed={report['passed']} result={path}", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
