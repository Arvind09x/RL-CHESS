"""Isolated network shapes and one ordinary compressed replay group per trace."""
from collections import Counter
import gc
import json
from statistics import median

import numpy as np
import torch

from chess_rl.evaluation.matches import digest
from chess_rl.search.vector_ppo import prepare_vector
from chess_rl.selfplay import _write
from chess_rl.training.ppo2_gate import check_operations
from chess_rl.training.vector_ppo import Preparation, vector_update
from scripts.ppo2_light_inputs import read, verify_files, workspace
from scripts.ppo2_light_trials import FOCUS, fresh, options, sample_games, sync_time


def row_trial(model, features, device, repeats):
    """Device-resident input and cotangents. No search, Adam or changes to replay shape."""
    x = torch.from_numpy(features.copy()).to(device)
    cuda = device == "cuda:0"
    model.zero_grad(set_to_none=True)
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        seeds = tuple(torch.full_like(t, 1 / t.numel()) for t in model(x))
    times = []
    if cuda:
        start, middle, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    for i in range(repeats + 2):
        model.zero_grad(set_to_none=True)
        if cuda:
            # A host barrier at the split would inflate combined latency.
            start.record()
            outputs = model(x)
            middle.record()
            torch.autograd.backward(outputs, seeds)
            end.record()
            end.synchronize()
            sample = [start.elapsed_time(middle) / 1000, middle.elapsed_time(end) / 1000,
                      start.elapsed_time(end) / 1000]
        else:
            a = sync_time(device)
            outputs = model(x)
            b = sync_time(device)
            torch.autograd.backward(outputs, seeds)
            c = sync_time(device)
            sample = [b - a, c - b, c - a]
        del outputs
        if i >= 2:
            times.append(sample)
    seconds = dict(zip(("forward", "backward", "combined"), map(median, zip(*times))))
    return dict(rows=len(features), seconds=seconds, samples=times,
                rows_per_second={k: len(features) / v for k, v in seconds.items()},
                allocated=torch.cuda.max_memory_allocated() if cuda else None,
                reserved=torch.cuda.max_memory_reserved() if cuda else None)


def trace_stats(events):
    """Union device intervals across streams. Gaps exclude copies and memsets."""
    intervals, calls, micros, kernels = [], Counter(), Counter(), Counter()
    for e in events:
        if e.get("ph") != "X":
            continue
        name, category = e["name"], e.get("cat")
        if category in ("kernel", "gpu_memcpy", "gpu_memset"):
            intervals.append((e["ts"], e["ts"] + e["dur"]))
            calls[category] += 1
            if category == "kernel":
                kernels[name] += e["dur"]
        elif category in ("cuda_runtime", "cuda_driver"):
            if "LaunchKernel" in name:
                key = "launch"
            elif "Synchronize" in name:
                key = "synchronize"
            else:
                continue
            calls[key] += 1
            micros[key] += e["dur"]
        elif category != "gpu_user_annotation" and name in (
                "ppo2.forward", "ppo2.backward", "aten::_local_scalar_dense"):
            calls[name] += 1
            micros[name] += e["dur"]
    result = dict(calls=dict(calls), cpu_us=dict(micros), top_kernel_us=kernels.most_common(10))
    if intervals:
        intervals.sort()
        origin, end = intervals[0]
        gaps = []
        for a, b in intervals[1:]:
            if a > end:
                gaps.append((a - end, end - origin))
            end = max(end, b)
        result.update(span_us=end - origin, gap_us=sum(d for d, _ in gaps),
                      longest_gaps_us=[dict(duration=d, offset=t) for d, t in sorted(gaps, reverse=True)[:10]])
    return result


def profile_group(output, batch, device, variant):
    from torch.profiler import profile, ProfilerActivity
    activities = [ProfilerActivity.CPU]
    if device == "cuda:0":
        activities.append(ProfilerActivity.CUDA)
    model, adam = fresh(device)
    trace = output / (variant.label + ".trace.json")
    with Preparation(workers=0, prefetch=4, cache_bytes=2 << 30, dense=False) as cpu:
        list(cpu.ordered(batch))  # prime preparation, no optimizer warmup on these weights
        sync_time(device)
        with profile(activities=activities) as prof:
            vector_update(model, adam, batch, preparation=cpu, microbatch=4,
                          profile_ranges=True, **variant.flags(), **options(0))
            sync_time(device)
    prof.export_chrome_trace(str(trace))
    ops = prof.key_averages()
    result = {}
    for metric in ("self_cpu_time_total", "self_device_time_total"):
        top = sorted(ops, key=lambda op: getattr(op, metric), reverse=True)
        result[metric] = [dict(name=op.key, calls=op.count, us=getattr(op, metric))
                          for op in top[:12] if getattr(op, metric) > 0]
    del prof, ops
    gc.collect()
    stats = trace_stats(json.loads(trace.read_text())["traceEvents"])
    if device == "cuda:0" and not stats["calls"].get("kernel"):
        raise RuntimeError(f"No CUDA kernels in {trace}. Check CUPTI access on the pod.")
    return dict(trace=trace.name, **result, **stats)


def diagnostics(root, output, manifest, games, spec, config, records):
    """Run only after clean timings, outside the screen and its ranking."""
    device = config["device"]
    check_operations(device)
    _, batches = sample_games(games, spec["real"], len(config["sample"]["selected"]))
    batch = batches[0][:4]
    path = output / "diagnostics.json"
    with workspace(output, "screen.json"):
        if config != read(output / "screen.json"):
            raise ValueError("diagnostics screen changed")
        if path.exists():
            data = read(path)
            if data["config"] != digest(config):
                raise ValueError("diagnostics source or sample changed")
            return
        try:
            features = np.concatenate([prepare_vector(s.trace).decode() for s in batch])
            model, optimizer = fresh(device)
            rows = []
            for n in (16, 32, 48, 64):
                print(f"Network only, {n} rows", flush=True)
                rows.append(row_trial(model, features[np.arange(n) % len(features)], device,
                                      10 if device == "cuda:0" else 2))
            del model, optimizer
            profiles = {}
            # CPU bmm can generate millions of profiler events per group.
            targets = (FOCUS[0], FOCUS[-1]) if device == "cuda:0" else ()
            for variant in targets:
                if records.get("screen-" + variant.label, {}).get("ok"):
                    print(f"Profiling {variant.label} on {len(batch)} moves", flush=True)
                    gc.collect()
                    profiles[variant.label] = profile_group(output, batch, device, variant)
        finally:
            verify_files(root, manifest, replay_source=config["replay_source"])
        _write(path, dict(config=digest(config), rows=rows, profiles=profiles, moves=len(batch)))
