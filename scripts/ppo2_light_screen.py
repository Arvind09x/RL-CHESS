"""Resumable screen. One verified warmup and one clean timing per setting before paired repeats."""
from dataclasses import asdict
import gc
from pathlib import Path
import subprocess
from threading import Event, Thread
from time import perf_counter

import torch

from chess_rl.evaluation.matches import digest
from chess_rl.selfplay import _write
from chess_rl.training.search_ppo_pilot import peak_rss_bytes
from scripts.benchmark_ppo2 import sample_tree
from scripts.ppo2_light_inputs import read, verify_files, workspace
from scripts.ppo2_light_trials import BASE, FOCUS, SCREEN, Variant, sample_games, trial
from scripts.ppo2_light_verify import check_metrics, verify


def gpu_usage(stop, samples):
    while not stop.is_set():
        try:
            value = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu",
                                             "--format=csv,noheader,nounits"], text=True,
                                            timeout=3, stderr=subprocess.DEVNULL)
            samples.append(int(value.strip()))
        except (OSError, ValueError, subprocess.SubprocessError):
            return
        stop.wait(1.)


def measure(batches, variant, device, limits):
    stop, tree, usage = Event(), [None], []
    cuda = device == "cuda:0"
    threads = []
    if Path("/proc/self/statm").exists():
        threads.append(Thread(target=sample_tree, args=(stop, tree)))
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        threads.append(Thread(target=gpu_usage, args=(stop, usage)))
    for thread in threads:
        thread.start()
    try:
        result = trial(batches, variant, device, limits)
    finally:
        stop.set()
        for thread in threads:
            thread.join()
    return result | dict(tree_rss=tree[0], process_peak_rss=peak_rss_bytes(),
                         allocated=torch.cuda.max_memory_allocated() if cuda else None,
                         reserved=torch.cuda.max_memory_reserved() if cuda else None,
                         gpu_utilization=usage or None)


def execute(batches, variant, device, limits, oracle, warmup=None):
    """Exceptions escape the optimizer scope before cleanup. Interrupts leave this position uncommitted."""
    start = perf_counter()
    try:
        if warmup is None:
            if not oracle:
                print("Building two-pass serial sample reference", flush=True)
                oracle.extend(verify(batches, device, limits))
            warmup = verify(batches, device, limits, variant, oracle)
        gc.collect()
        if device == "cuda:0":
            torch.cuda.empty_cache()
        result = measure(batches, variant, device, limits)
        for step, actual in zip(warmup, result["passes"], strict=True):
            check_metrics(step["metrics"], actual["metrics"])
        return dict(ok=True, verification=warmup, **result, wall_seconds=perf_counter() - start)
    except Exception as exc:
        return dict(ok=False, verification=warmup, error=type(exc).__name__, detail=str(exc) or repr(exc.__cause__),
                    wall_seconds=perf_counter() - start)
    finally:
        gc.collect()
        if device == "cuda:0":
            torch.cuda.empty_cache()


def schedule(repeats, run, *, focus=False):
    """The same deterministic walk drives new, interrupted and report-only sessions."""
    variants = FOCUS if focus else SCREEN
    baseline = run("screen", variants[0])
    if not baseline["ok"]:
        return None
    choices = []
    for v in variants[1:]:
        row = run("screen", v)
        if row["ok"]:
            choices.append((row["seconds"], v))
    if not choices:
        return None
    best = min(choices, key=lambda pair: pair[0])[1]
    if not focus:
        dense = Variant(best.size, "dense")
        row = run("screen", dense)
        if row["ok"]:
            choices.append((row["seconds"], dense))
        best = min(choices, key=lambda pair: pair[0])[1]
    pair = (variants[0], best)
    for i in range(repeats):
        for v in pair if i % 2 == 0 else pair[::-1]:
            run(f"pair-{i + 1:03d}", v)
    return best.label


def screen(root, output, manifest, games, spec, *, limits, repeats, moves, report_only=False, replay_source=None):
    target = spec["collector"] == "scaled264"
    sample, batches = sample_games(games, spec["real"], moves, rows=264 if target else 16)
    device = spec["runtime"]["device"]
    config = dict(input_sha256=digest(manifest), sample=sample, limits=limits, repeats=repeats, device=device,
                  runtime=spec["runtime"], source=spec["source"], checkpoint=spec["plan"]["checkpoint"],
                  revision=manifest["revision"], collector=spec["collector"])
    focus = replay_source is not None
    if target:
        if focus or repeats != 3:
            raise ValueError("264 rows require the single candidate and three clean pairs")
        config.update(variant=asdict(FOCUS[-1]), network_rows=264, dispatch_rows=16)
    if focus:
        config.update(replay_source=replay_source, baseline=FOCUS[0].label,
                      replay_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    marker = output / "screen.json"
    if report_only:
        config = read(marker)
        if config.get("replay_source") != replay_source:
            raise ValueError("report mode or replay source changed")
        if config["input_sha256"] != digest(manifest) or config["sample"] != sample:
            raise ValueError("report does not match this input or sample")
    with workspace(output, marker.name):
        if marker.exists():
            if config != read(marker):
                raise ValueError("screen input, sample or settings changed, use a new output")
        else:
            _write(marker, config)
        records, oracle = {}, []

        def run(stage, variant):
            key = f"{stage}-{variant.label}"
            path = output / (key + ".json")
            fields = asdict(variant) if focus or target else dict(size=variant.size, cache=variant.cache)
            tag = dict(config=digest(config), stage=stage, variant=fields, label=variant.label)
            if path.exists() or report_only:
                row = read(path)
                if any(row[k] != v for k, v in tag.items()):
                    raise ValueError(f"trial identity mismatch in {path}")
            else:
                first = "pair-001-" if target else "screen-"
                checked = records.get(first + variant.label, {}).get("verification")
                warm = int(checked is None)
                print(f"{key}: {len(batches[0])} moves, 2 timed updates, {warm} warmup "
                      f"({2 * warm} verification passes), {2 * int(warm and not oracle)} serial updates", flush=True)
                row = tag | execute(batches, variant, device, limits, oracle, checked)
                _write(path, row)
                print(f"{key}: {row['seconds']:.3f} s" if row["ok"] else row, flush=True)
            records[key] = row
            return row

        try:
            if target:
                best = FOCUS[-1].label
                for i in range(1, 4):
                    row = run(f"pair-{i:03d}", FOCUS[-1])
                    if not row["ok"]:
                        raise ValueError(f"benchmark stopped at pair {i}: {row['detail']}")
            else:
                best = schedule(config["repeats"], run, focus=focus)
        finally:
            if focus:
                verify_files(root, manifest, replay_source=replay_source)
            else:
                verify_files(root, manifest)
        return config, records, best
