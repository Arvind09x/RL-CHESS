"""Run isolated, warmed PPO-2 timings. Never continue a production directory."""
import argparse
from dataclasses import asdict
import json
import os
from threading import Event, Thread
from pathlib import Path
import resource
from statistics import median
import subprocess
import sys
from time import perf_counter

import torch

from chess_rl.evaluation.matches import digest
from chess_rl.runtime import configure
from chess_rl.selfplay import _read
from chess_rl.training.checkpoints import load_inference
from chess_rl.training.ppo2_run import Options, Schedule, run
from chess_rl.training.search_ppo_pilot import peak_rss_bytes
from chess_rl.training.search_ppo_run import open_games
from scripts.ppo2_baseline import P, SHA


def sample_tree(stop, peak):
    """Sample Linux process tree RSS, including spawn workers. Shared pages may count twice."""
    while not stop.is_set():
        pending = [os.getpid()]
        seen = set()
        total = 0
        while pending:
            pid = pending.pop()
            if pid in seen:
                continue
            seen.add(pid)
            root = Path("/proc") / str(pid)
            try:
                total += int((root / "statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
                for path in (root / "task").glob("*/children"):
                    pending.extend(map(int, path.read_text().split()))
            except (OSError, IndexError):
                continue
        peak[0] = max(peak[0] or 0, total)
        stop.wait(.2)


def trial(root, opts):
    configure(opts.device)
    cuda = opts.device == "cuda:0"
    warm = load_inference(P, device=opts.device).model
    for n in (opts.settings.leaf_batch_size, 1):
        policy, logits = warm(torch.zeros(n, 64, 128, device=opts.device))
        (policy.mean() + logits.mean()).backward()
        warm.zero_grad(set_to_none=True)
    del warm, policy, logits
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    stop, tree = Event(), [None]
    monitor = Thread(target=sample_tree, args=(stop, tree), daemon=True)
    if sys.platform == "linux":
        monitor.start()
    start = perf_counter()
    run(root, P, opts, 1)
    if cuda:
        torch.cuda.synchronize()
    elapsed = perf_counter() - start
    stop.set()
    if monitor.is_alive():
        monitor.join()
    peak = peak_rss_bytes()
    child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    folder = root / "rollout-0001"
    report = _read(folder / "collection-report.json")
    boundary = _read(folder / "trained.json")
    timing = boundary["timing"]
    times = [_read(p) for p in sorted((folder / "training").glob("timing-*.json"))]
    if len(times) != boundary["optimizer_step"] or not timing["fresh_rollout"]:
        raise ValueError("expected a fresh complete rollout")
    games = open_games(folder, report, SHA)
    # Exclude process metadata while comparing every actual decision and numerical field.
    traces = digest([[name, game.winner, game.ending, [digest(asdict(t)) for t in game.traces]]
                     for name, game in games.items()])
    results = dict(seconds=elapsed, collection=timing["collection_seconds"], training=timing["training_seconds"],
                   pass1=sum(t["minibatch_seconds"] for t in times[:len(times)//2]),
                   pass2=sum(t["minibatch_seconds"] for t in times[len(times)//2:]),
                   checkpoint=sum(t["checkpoint_seconds"] for t in times),
                   cold_prepare_wait=times[len(times)//2-1].get("preparation_wait_seconds",
                       sum(t.get("preparation_seconds", 0.) for t in times[:len(times)//2])),
                   cache_bytes=times[-1].get("cache_peak_bytes"),
                   moves_per_second=timing["real_moves"] / timing["collection_seconds"],
                   fill=report["actual_requests_per_forward"] / opts.settings.leaf_batch_size,
                   disk_bytes=sum(f.stat().st_size for f in root.rglob("*") if f.is_file()),
                   owner_peak_rss=peak, largest_child_peak_rss=child, sampled_tree_rss=tree[0],
                   peak_vram=torch.cuda.max_memory_allocated() if cuda else None)
    value = dict(traces=traces, moves=timing["real_moves"], metrics=results, identity=_read(root / "ppo2.json"))
    (root / "metrics.json").write_text(json.dumps(value, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda:0"))
    p.add_argument("--full", action="store_true", help="48 standard-start games per trial")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--hourly-rate", type=float)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--microbatch", type=int, default=1)
    p.add_argument("--trial", help=argparse.SUPPRESS)
    p.add_argument("--dense", action="store_true", help="add a dense-cache comparison")
    args = p.parse_args()
    if args.trial:
        values = json.loads(args.trial)
        if values["schedule"]:
            values["schedule"] = Schedule(**values["schedule"])
        return trial(args.root, Options(**values))
    if args.repeats < 2:
        p.error("at least two measured trials required")
    args.root.mkdir(parents=True)
    variants = {}
    for label, schedule in (("current", None), ("scaled", Schedule())):
        for trainer in ("prepared", "vectorized"):
            opts = Options(device=args.device, purpose="benchmark" if args.full else "fixture",
                           trainer=trainer, schedule=schedule, workers=args.workers,
                           microbatch=args.microbatch if trainer == "vectorized" else 1)
            variants[label + "-" + trainer] = opts
    if args.dense:
        from dataclasses import replace
        variants["current-vectorized-dense"] = replace(variants["current-vectorized"], dense=True)
    data = {key: [] for key in variants}
    identity = None
    for repeat in range(args.repeats + 1):
        for key, opts in variants.items():
            directory = args.root / f"{key}-{repeat}"
            subprocess.run([sys.executable, "-B", __file__, str(directory), "--trial", json.dumps(asdict(opts))],
                           check=True)
            record = json.loads((directory / "metrics.json").read_text())
            manifest = record["identity"]
            tag = (record["traces"], manifest["revision"], manifest["source"], manifest["runtime"])
            if identity is None:
                identity = tag
            if identity != tag:
                raise ValueError("changed trace, source or runtime")
            if repeat:
                data[key].append(record["metrics"])
    summary = {}
    for key, rows in data.items():
        entry = {k: median(r[k] for r in rows) if v is not None else None for k, v in rows[0].items()}
        if args.full:
            entry["estimated_hours_10"] = entry["seconds"] * 10 / 3600
            if args.hourly_rate is not None:
                entry["estimated_cost_10"] = args.hourly_rate * entry["estimated_hours_10"]
        summary[key] = entry
    result = dict(full=args.full, moves=record["moves"], trace_digest=identity[0], source=identity[2],
                  runtime=identity[3], repeats=args.repeats, medians=summary, measurements=data)
    (args.root / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
