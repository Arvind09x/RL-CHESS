"""Independent match games sharing one checkpoint-routed inference owner."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
from multiprocessing.connection import wait
import signal
from time import monotonic
import traceback

from chess_rl.runtime import configure
from chess_rl.search.shared_inference import FrozenOwner, LeafSlot, leaf_storage
from . import match_campaign as M
from .development_matches import load_reference
from .players import SearchSettings


def _worker(group, plan, root):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    configure("cpu", threads=1)
    settings = SearchSettings.from_dict(plan["settings"])

    def play(slot):
        pipe, storage, job = slot
        try:
            players = []
            for entry in plan["players"]:
                evaluator = LeafSlot(pipe, storage, entry["checkpoint_id"], entry["sha256"])
                player = M.search_player(entry, root, settings, evaluator,
                                         trace_root_choices=plan.get("trace_root_choices", False))
                if player.metadata() != entry["metadata"]:
                    raise ValueError("search worker player identity differs from plan")
                players.append(player)
            while job is not None:
                record, timing = M.play_job(job, plan, players)
                pipe.send(("game", (job["game_id"], record, timing)))
                job = pipe.recv()
        except (EOFError, BrokenPipeError):
            pass  # Owner exited. Only the owner writes match records.
        except Exception:
            pipe.send(("error", traceback.format_exc()))
        finally:
            pipe.close()

    with ThreadPoolExecutor(len(group)) as pool:
        list(pool.map(play, group))


def _serve(active, owners, execution, jobs, published):
    """One outstanding leaf per game. The oldest eligible SHA group goes first."""
    pending = {}
    histograms = {sha: Counter() for sha in owners}
    while active:
        delay = execution["timeout_seconds"]
        if pending:
            oldest = min(stamp for sha, stamp in pending.values())
            delay = max(0, oldest + execution["max_wait_ms"] / 1000 - monotonic())
        available = active.keys() - pending.keys()
        ready = wait(available, timeout=delay) if available else []
        if not ready and not pending:
            raise TimeoutError("no match search worker responded")
        for pipe in ready:
            tag, value = pipe.recv()
            if tag == "leaf":
                sha, stamp = value
                if sha not in owners:
                    raise ValueError("unknown checkpoint SHA in leaf request")
                pending[pipe] = (sha, stamp)
            elif tag == "game":
                game_id, record, timing = value
                slot, job = active[pipe]
                if game_id != job["game_id"]:
                    raise ValueError("worker returned the wrong game")
                published(job, record, timing)
                job = next(jobs, None)
                pipe.send(job)
                if job is None:
                    del active[pipe]
                    pipe.close()
                else:
                    active[pipe] = slot, job
            else:
                raise RuntimeError(value)

        groups = {}
        for pipe in sorted(pending, key=lambda p: pending[p][1]):
            groups.setdefault(pending[pipe][0], []).append(pipe)
        all_waiting = len(pending) == len(active)
        for sha, group in groups.items():
            size = execution["batch_size"]
            expired = monotonic() >= pending[group[0]][1] + execution["max_wait_ms"] / 1000
            if len(group) >= size or all_waiting or expired:
                batch = group[:size]
                slots = [active[p][0] for p in batch]
                output = owners[sha].forward([(s.features, s.mask) for s in slots])
                histograms[sha][len(batch)] += 1
                for i, pipe in enumerate(batch):
                    slots[i].output[:] = output[i]
                    del pending[pipe]
                    pipe.send("ready")
    return histograms


def run(plan, root, database, pending, log):
    execution = plan["ppo_execution"]
    device = plan["device"]
    if M.runtime_identity(device) != plan["runtime"]:
        configure(device, threads=1)
    runtime = M.runtime_identity(device)
    if runtime != plan["runtime"]:
        raise ValueError("inference owner runtime differs from frozen plan")
    owners = {}
    for entry in plan["players"]:
        sha = entry["sha256"]
        if sha not in owners:
            reference = load_reference(entry, root, device)
            owners[sha] = FrozenOwner(reference.checkpoint, execution["batch_size"])

    def publish(job, record, timing):
        M.publish(database, job, plan, record, timing, runtime)
        M.log_game(log, job["game_id"], record["status"])

    ctx = get_context("spawn")
    count = min(len(pending), execution["active_games"])
    groups = [[] for _ in range(min(count, plan["workers"]))]
    jobs = iter(pending)
    active, workers = {}, []
    try:
        for i in range(count):
            parent, child = ctx.Pipe()
            storage = leaf_storage(ctx)
            job = next(jobs)
            active[parent] = LeafSlot(parent, storage, None), job
            groups[i % len(groups)].append((child, storage, job))
        for group in groups:
            process = ctx.Process(target=_worker, args=(group, plan, root))
            process.start()
            workers.append(process)
            for child, _, _ in group:
                child.close()
        fill = _serve(active, owners, execution, jobs, publish)
        for process in workers:
            process.join(execution["timeout_seconds"])
            if process.exitcode != 0:
                raise RuntimeError(f"match search worker exit status {process.exitcode}")
        return {sha: dict(counts) for sha, counts in fill.items()}
    finally:
        for process in workers:
            if process.is_alive():
                process.terminate()
            process.join()
        for pipe in active:
            pipe.close()
        for group in groups:
            for child, _, _ in group:
                child.close()
