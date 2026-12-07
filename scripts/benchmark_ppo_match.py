"""Compare fresh, seed-identical PPO matches in a single B200 allocation."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import ctypes
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
import uuid

from chess_rl.evaluation import match_campaign as M
from chess_rl.evaluation.pilot import atomic_json

ROOT = Path(__file__).resolve().parents[1]
FULL = "ppo-P-vs-rollout-0020-beta0.2-batched"


def variant(matches, parent, label, mode, pairs, cap, *, trace_root_choices=False):
    openings = parent["openings"][:pairs]
    if len(openings) != pairs:
        raise ValueError("missing frozen validation openings")
    plan = dict(parent)
    del plan["sha256"]
    plan.update(match_id=f"{parent['seed_match_id']}-{label}-{mode}",
                parent_plan_sha256=parent["sha256"], created_utc=M._now(), openings=openings, ply_cap=cap,
                opening_ids=[o["opening_id"] for o in openings], planned_pairs=pairs, planned_games=2 * pairs,
                ppo_execution=M.ppo_execution(mode, plan["workers"]))
    if trace_root_choices:
        plan["trace_root_choices"] = True
    plan["schedule"] = list(M.jobs(plan))
    directory = matches / plan["match_id"]
    M.publish_once(directory / "plan.json", M.sealed(plan))
    return directory


def replay_divergence(root, plan, entry, game, attempt):
    """Separate batch-shape effects from the optimized leaf path on the first differing root."""
    from chess_rl.adapter import make_state
    from chess_rl.runtime import configure
    from chess_rl.search.real_evaluator import RealEvaluator
    from chess_rl.search.shared_inference import FrozenOwner
    from scripts.check_search_ppo_promotions import ProbeLeaf

    configure(plan["device"], threads=1)
    prefix = game["moves_uci"][:attempt["ply"]]
    state = make_state(game["initial_fen"], prefix, history_complete=game["history_complete"])
    settings = M.SearchSettings.from_dict(plan["settings"])
    size = plan["ppo_execution"]["batch_size"]
    if M.sha_file(root / entry["path"]) != entry["sha256"]:
        raise ValueError("checkpoint changed before divergence replay")

    def replay(evaluator):
        player = M.search_player(entry, root, settings, evaluator, trace_root_choices=True)
        decision = player.choose(state, seed=attempt["seed"])
        return dict(move=decision.details["move_uci"], root_choices=decision.details["root_choices"],
                    visits=[(i, n) for i, n, _ in decision.details["visited_edges"]])

    path = root / entry["path"]
    single = replay(RealEvaluator(path, device=plan["device"]))
    fixed = RealEvaluator(path, device=plan["device"], fixed_batch_size=size)
    padded = replay(fixed)
    owner = replay(ProbeLeaf(FrozenOwner(fixed.checkpoint, size)))
    return dict(fen=state.board.fen(), initial_fen=game["initial_fen"], prefix=prefix,
                serial=single, padded_reference=padded, isolated_owner=owner)


def decision_signature(attempt):
    details = attempt["details"]
    return dict(seed=attempt["seed"], player=attempt["player_id"], move=attempt["move_uci"],
                completed=details["completed_simulations"], root_choices=details.get("root_choices"),
                visits=[(i, n) for i, n, _ in details["visited_edges"]])


def compare(root, baseline, batched):
    """Sparse (move ID, count) is the full visit vector with implicit zeros."""
    plans = [M.load_plan(d, root) for d in (baseline, batched)]
    a, b = plans
    for key in ("openings", "players", "settings", "runtime", "seed_match_id", "parent_plan_sha256", "ply_cap"):
        if a[key] != b[key]:
            raise ValueError(f"comparison plan mismatch: {key}")
    stores = [M.read_results(d / "results.sqlite3", p) for d, p in zip((baseline, batched), plans)]
    coverage = set()
    decisions = 0
    for left, right in zip(a["schedule"], b["schedule"], strict=True):
        gid = left["game_id"]
        if {k: v for k, v in left.items() if k != "pair_id"} != {k: v for k, v in right.items() if k != "pair_id"}:
            raise ValueError(f"schedule mismatch at {gid}")
        x, y = [store[gid]["record"] for store in stores]
        if any(r["status"] not in ("completed", "truncated") for r in (x, y)):
            raise ValueError(f"{gid}: failed/interrupted game: {x['error']}, {y['error']}")
        for first, second in zip(x["attempts"], y["attempts"], strict=True):
            before, after = decision_signature(first), decision_signature(second)
            traced = a.get("trace_root_choices", False)
            valid_trace = not traced or (before["root_choices"] is not None and
                                         Counter(before["root_choices"]) == dict(before["visits"]))
            if before != after or before["completed"] != 128 or not valid_trace:
                entry = next(p for p in b["players"] if p["name"] == first["player_id"])
                difference = dict(game_id=gid, ply=first["ply"], checkpoint_sha256=entry["sha256"],
                                  baseline=before, batched=after)
                if traced and before["root_choices"] and after["root_choices"]:
                    difference["first_different_traversal"] = next(
                        (i for i, (x_id, y_id) in enumerate(zip(before["root_choices"], after["root_choices"]), 1)
                         if x_id != y_id), None)
                try:
                    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
                        difference["replay"] = pool.submit(replay_divergence, root, b, entry, x, first).result()
                except Exception as exc:
                    difference["replay_error"] = str(exc)
                atomic_json(batched / "first-divergence.json", difference)
                raise ValueError(f"first divergence: {gid} ply {first['ply']}; see {batched}/first-divergence.json")
            coverage.add((first["player_id"], first["color"]))
            decisions += 1
        if (x["moves_uci"], x["status"], x["outcome"]) != (y["moves_uci"], y["status"], y["outcome"]):
            raise ValueError(f"game outcome mismatch: {gid}")
    if len(coverage) != 4:
        raise ValueError(f"expected both checkpoints on both colors, saw {coverage}")
    return dict(decisions=decisions, player_colors=sorted(coverage), visits_per_decision=128,
                ordered_root_choices_checked=bool(a.get("trace_root_choices")))


def preflight(matches, root, parent, label):
    pairs = min(4, parent["planned_pairs"])
    cap = max(len(o["moves_uci"]) for o in parent["openings"][:pairs]) + 2
    baseline, batched = [variant(matches, parent, label + "-preflight", m, pairs, cap, trace_root_choices=True)
                         for m in ("baseline", "batched")]
    M.run(baseline, root)

    class StopAfterCommit(Exception):
        pass

    def interrupt(line):
        if json.loads(line)["event"] == "game":
            raise StopAfterCommit
    try:
        M.run(batched, root, log=interrupt)
    except StopAfterCommit:
        pass
    plan = M.load_plan(batched, root)
    database = batched / "results.sqlite3"
    first = M.read_results(database, plan)
    if len(first) != 1:
        raise ValueError("preflight interruption must preserve one committed game")
    resumed = M.run(batched, root)
    final = M.read_results(database, plan)
    if len(final) != 2 * pairs or any(final[k] != row for k, row in first.items()):
        raise ValueError("resume changed a committed game")
    fill = resumed["session_forward_fill"]
    parity = compare(root, baseline, batched)
    if not all(any(1 < k < 16 for k in counts) for counts in fill.values()):
        raise ValueError(f"preflight needs a multi-position partial batch on each SHA: {fill}")
    return dict(**parity, resumed_forward_fill=fill, preserved_games=len(first))


class SliceMemory:
    """NVML sample for the CUDA-visible device UUID (including MIG), without a CUDA context."""
    def __init__(self):
        cuda = ctypes.CDLL("libcuda.so.1")

        def check(code):
            if code:
                raise RuntimeError(f"CUDA/NVML device query failed ({code})")

        check(cuda.cuInit(0))
        count, device = ctypes.c_int(), ctypes.c_int()
        check(cuda.cuDeviceGetCount(ctypes.byref(count)))
        if count.value != 1:
            raise ValueError("benchmark requires exactly one visible CUDA device")
        check(cuda.cuDeviceGet(ctypes.byref(device), 0))
        raw = ctypes.create_string_buffer(16)
        check(cuda.cuDeviceGetUuid_v2(raw, device))
        identifier = str(uuid.UUID(bytes=raw.raw))
        self.uuid = identifier
        self.unavailable = None
        try:
            self.nvml = ctypes.CDLL("libnvidia-ml.so.1")
            check(self.nvml.nvmlInit_v2())
            self.handle = ctypes.c_void_p()
            for prefix in ("MIG-", "GPU-"):
                name = (prefix + identifier).encode()
                if self.nvml.nvmlDeviceGetHandleByUUID(name, ctypes.byref(self.handle)) == 0:
                    break
            else:
                raise RuntimeError(f"NVML cannot identify visible slice {identifier}")
            self.used()
        except (OSError, RuntimeError, AttributeError) as exc:
            self.unavailable = str(exc)

    def used(self):
        memory = (ctypes.c_ulonglong * 3)()  # nvmlMemory_t: total, free, used
        code = self.nvml.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(memory))
        if code or not 0 < memory[0] < 2**64 - 1 or memory[2] > memory[0]:
            raise RuntimeError(f"NVML slice memory unavailable ({code})")
        return memory[2]


def measure(directory, root, memory):
    if (directory / "results.sqlite3").exists():
        raise ValueError("end-to-end timing requires a fresh store")
    command = [sys.executable, str(ROOT / "scripts/run_match.py"), "--root", str(root),
               "--matches", str(directory.parent), "run", "--match-id", directory.name]
    idle = peak = memory.used() if memory else None
    print(f"Timing {directory.name}, progress in {directory}/run.log", flush=True)
    with (directory / "run.log").open("x") as stream:
        start = time.monotonic()
        with subprocess.Popen(command, stdout=stream) as process:
            try:
                while True:
                    if memory:
                        peak = max(peak, memory.used())
                    try:
                        process.wait(timeout=.1)
                        break
                    except subprocess.TimeoutExpired:
                        pass
            except BaseException:
                process.kill()
                raise
        wall = time.monotonic() - start
    if process.returncode:
        raise RuntimeError(f"match failed, see {directory}/run.log")
    plan = M.load_plan(directory, root)
    values = M.read_results(directory / "results.sqlite3", plan)
    if len(values) != 24 or any(v["record"]["status"] not in ("completed", "truncated") for v in values.values()):
        raise ValueError("benchmark needs all 24 games without failures")
    allocator_peaks = {}
    if plan["ppo_execution"]["mode"] == "batched":
        with (directory / "run.log").open() as stream:
            end = next(json.loads(line) for line in stream if '"event": "run-end"' in line)
        hist = end["session_forward_fill"]
        if "owner_peak_allocated_bytes" in end:
            allocator_peaks["owner"] = end["owner_peak_allocated_bytes"]
    else:
        totals = Counter()
        for v in values.values():
            timing = v["timing"]
            totals.update(timing["singleton_forwards"])
            if "peak_allocated_bytes" in timing:
                pid = str(timing["worker_pid"])
                allocator_peaks[pid] = max(allocator_peaks.get(pid, 0), timing["peak_allocated_bytes"])
        hist = {sha: {1: n} for sha, n in totals.items()}
    fill = {sha: dict(histogram=h, mean=sum(int(k) * n for k, n in h.items()) / sum(h.values()))
            for sha, h in hist.items()}
    plies = sum(v["timing"]["plies_played"] for v in values.values())
    result = dict(match_id=directory.name, plan_sha256=plan["sha256"], played_plies_per_second=plies / wall,
                  total_played_plies=plies, wall_seconds=wall, games_per_hour=3600 * len(values) / wall,
                  games=len(values), batch_fill_by_sha=fill, peak_sampled_slice_bytes=peak,
                  idle_slice_bytes=idle, sample_interval_seconds=.1 if memory else None,
                  peak_torch_allocated_bytes_by_process=allocator_peaks)
    atomic_json(directory / "benchmark.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", type=Path, default=ROOT / "runs/matches")
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.label):
        parser.error("use a filename-safe benchmark label")
    if os.getenv("SLURM_CPUS_PER_TASK") != "6" or os.getenv("SLURM_JOB_CPUS_PER_NODE") not in ("6", "6(x1)"):
        parser.error("expected a single six-CPU Slurm allocation")
    matches = args.matches.resolve()
    parent = M.load_plan(matches / FULL, ROOT)
    M.verify_inputs(parent, ROOT, matches)
    if (parent["device"] != "cuda:0" or "B200" not in parent["runtime"]["cuda"]["name"]
            or parent["planned_pairs"] != 64 or parent["workers"] != 5):
        parser.error("expected the full five-worker B200 PPO plan")
    memory = SliceMemory()
    summary = dict(parent_plan_sha256=parent["sha256"], slice_uuid=memory.uuid,
                   slice_memory_error=memory.unavailable,
                   job_id=os.environ["SLURM_JOB_ID"], host=platform.node(), cpus=6,
                   measurement_script_sha256=M.sha_file(__file__),
                   players={p["name"]: p["sha256"] for p in parent["players"]})
    output = matches / f"ppo-benchmark-{args.label}.json"
    try:
        # Release all preflight CUDA contexts, allocator caches and models before either clock starts.
        with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
            summary["preflight"] = pool.submit(preflight, matches, ROOT, parent, args.label).result()
        baseline, batched = [variant(matches, parent, args.label, m, 12, parent["ply_cap"])
                             for m in ("baseline", "batched")]
        sampler = memory if memory.unavailable is None else None
        summary["baseline"] = measure(baseline, ROOT, sampler)
        summary["batched"] = measure(batched, ROOT, sampler)
        summary["speedup"] = (summary["batched"]["played_plies_per_second"] /
                              summary["baseline"]["played_plies_per_second"])
        summary["match_parity"] = compare(ROOT, baseline, batched)
        summary["recommended"] = "batched" if summary["speedup"] > 1 else "baseline"
    except Exception as exc:
        summary.update(error=str(exc), recommended="baseline")
        raise
    finally:
        M.publish_once(output, summary)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
