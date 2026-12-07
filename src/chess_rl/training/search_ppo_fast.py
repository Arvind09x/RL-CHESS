"""Process-local serial searches sharing one fixed-shape inference owner."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from multiprocessing import get_context
from multiprocessing.connection import wait
from time import monotonic
import traceback

from chess_rl.adapter import make_state
from chess_rl.runtime import configure
from chess_rl.search.shared_inference import FrozenOwner as _FrozenOwner, LeafSlot as _Slot, decode_leaf, leaf_storage
from chess_rl.selfplay import _read
from chess_rl.selfplay_execution import Execution, session_runtime
from chess_rl.training.checkpoints import load_inference
from chess_rl.training.search_ppo import collect_game


LEGACY_COLLECTOR = "process-shared-leaves-v1"
CURRENT_COLLECTOR = "process-shared-leaves-v2"


def journal_collector(settings_files):
    versions = {_read(file)["execution"]["collector"] for file in settings_files if file.exists()}
    if len(versions) > 1 or versions - {LEGACY_COLLECTOR, CURRENT_COLLECTOR}:
        raise ValueError(f"incompatible saved collector versions: {sorted(versions)}")
    return next(iter(versions), CURRENT_COLLECTOR)


def _worker(slots, directory, sha, checkpoint_id, settings, beta, sample_plies, stop_at):
    configure("cpu", threads=1)

    def play(entry):
        pipe, storage, jobs = entry
        evaluator = _Slot(pipe, storage, checkpoint_id)
        try:
            for job in jobs:
                name = job["game_id"]
                def committed(ply):
                    if stop_at == (name, ply):
                        raise InterruptedError(f"interrupted after {name} ply {ply}")
                game = collect_game(directory / name, evaluator, sha, seed=job["seed"], beta=beta,
                                    start=make_state(job["initial_fen"], job.get("opening", ()),
                                                     history_complete=job["history_complete"]),
                                    execution=settings, on_move=committed, sample_plies=sample_plies)
                pipe.send(("game", dict(game_id=name, seed=job["seed"], plies=len(game.traces),
                                        winner=game.winner, ending=game.ending, trace_sha256=game.identity)))
                del game
            pipe.send(("done", None))
        except Exception:
            pipe.send(("error", traceback.format_exc()))
        finally:
            pipe.close()

    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        list(pool.map(play, slots))


def collect_fast(directory, plan, jobs, *, beta, sample_plies=None, stop_at=None):
    """Spawn workers after model loading. Only the parent touches CUDA."""
    execution = Execution.from_dict(plan["execution"])
    sha, path = plan["checkpoint"]["sha256"], plan["checkpoint"]["path"]
    if not jobs or len({j["game_id"] for j in jobs}) != len(jobs):
        raise ValueError("expected distinct game IDs")
    with open(path, "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
            raise ValueError("frozen checkpoint SHA-256 mismatch")
        stream.seek(0)
        checkpoint = load_inference(stream, device=plan["device"])
    version = journal_collector(directory / job["game_id"] / "collection.json" for job in jobs)
    if version == LEGACY_COLLECTOR:
        checkpoint.model.requires_grad_(False)
    owner = _FrozenOwner(checkpoint, execution.batch_size)
    for _ in range(2):
        owner.forward([(owner.inputs.pad_features, owner.inputs.pad_mask)])
    settings = dict(collector=version, queue=plan["execution"],
                    runtime=session_runtime(plan["device"], plan))
    ctx = get_context("spawn")
    slots = min(len(jobs), plan["max_active_games"], execution.workers * execution.games_per_worker)
    workers, active, pending = [], {}, {}
    worker_slots = []
    fill, games = Counter(), []
    start = monotonic()
    try:
        for first in range(0, slots, execution.games_per_worker):
            group = []
            for i in range(first, min(slots, first + execution.games_per_worker)):
                parent, child = ctx.Pipe()
                storage = leaf_storage(ctx)
                active[parent] = _Slot(parent, storage, checkpoint.checkpoint_id)
                group.append((child, storage, jobs[i::slots]))
            process = ctx.Process(target=_worker, args=(group, directory, sha, checkpoint.checkpoint_id,
                                                        settings, beta, sample_plies, stop_at))
            process.start()
            workers.append(process)
            worker_slots.append(dict(pid=process.pid, slots=len(group)))
            for child, _, _ in group:
                child.close()
        while active:
            oldest = min(pending.values(), default=None)
            delay = (execution.timeout_seconds if oldest is None else
                     max(0, oldest + execution.max_wait_ms / 1000 - monotonic()))
            available = [conn for conn in active if conn not in pending]
            ready = wait(available, timeout=delay) if available else []
            if not ready and not pending:
                raise TimeoutError("search workers stopped responding")
            for conn in ready:
                tag, value = conn.recv()
                if tag == "leaf":
                    pending[conn] = value
                elif tag == "game":
                    games.append(value)
                elif tag == "done":
                    del active[conn]
                    conn.close()
                else:
                    raise RuntimeError(value)
            if pending and (len(pending) >= execution.batch_size or len(pending) == len(active)
                            or monotonic() >= min(pending.values()) + execution.max_wait_ms / 1000):
                batch = sorted(pending, key=pending.get)[:execution.batch_size]
                outputs = owner.forward([(active[c].features, active[c].mask) for c in batch])
                fill[len(batch)] += 1
                for i, conn in enumerate(batch):
                    active[conn].output[:] = outputs[i]
                    del pending[conn]
                    conn.send("ready")
        for process in workers:
            process.join(execution.timeout_seconds)
            if process.exitcode != 0:
                raise RuntimeError(f"search worker exit status {process.exitcode}")
    finally:
        for conn in active:
            conn.close()
        for process in workers:
            if process.is_alive():
                process.terminate()
            process.join()
    elapsed = monotonic() - start
    if sorted(g["game_id"] for g in games) != sorted(j["game_id"] for j in jobs):
        raise ValueError("collection must return each planned game exactly once")
    moves = sum(g["plies"] for g in games)
    return dict(checkpoint_id=checkpoint.checkpoint_id, games=sorted(games, key=lambda g: g["game_id"]),
                workers=worker_slots, inference_owners=1,
                wall_seconds=elapsed, total_real_moves=moves, games_per_hour=3600 * len(games) / elapsed,
                moves_per_second=moves / elapsed, forward_fill=dict(fill),
                actual_requests_per_forward=sum(n * k for k, n in fill.items()) / max(1, sum(fill.values())))
