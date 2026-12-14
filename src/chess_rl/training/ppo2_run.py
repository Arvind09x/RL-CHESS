"""Isolated PPO-2 and PPO-3 lineages, strict same-runtime continuation and completed-rollout fork."""
from dataclasses import asdict, dataclass, replace
import fcntl
from math import ceil
from pathlib import Path
import random
import shutil
import subprocess
from time import perf_counter

import numpy as np
import torch

from chess_rl.evaluation.matches import digest
from chess_rl.selfplay import _read, _write
from chess_rl.selfplay_campaign import _sha256
from chess_rl.selfplay_execution import session_runtime, source_identity
from .checkpoints import load_inference, restore_training
from .ppo2_collection import Schedule, collection_plan, game_jobs
from .ppo2_update import update_owner
from .search_ppo import (TrainSettings, batch_identity, move_temperature_settings, shuffled_order,
                         train_batch)
from .search_ppo_fast import collect_fast
from .search_ppo_run import open_games

P_SHA = "cf7442ee28969d7d93f5ab37a4829400f2c73efb319b6b08a1717d7adfe26dd2"


@dataclass(frozen=True)
class Options:
    launcher = "ppo2-v1"
    manifest = "ppo2.json"
    device: str = "cuda:0"
    purpose: str = "fixture"
    schedule: Schedule | None = None
    trainer: str = "prepared"
    microbatch: int = 1
    workers: int = 2
    prefetch: int = 4
    cache_mib: int = 2048
    dense: bool = False
    recompute: bool = False
    reduce_sync: bool = False
    reuse_tables: bool = False

    def __post_init__(self):
        if self.purpose not in ("production", "benchmark", "fixture") or self.trainer not in ("prepared", "vectorized"):
            raise ValueError("invalid purpose or trainer")
        if self.microbatch not in (1, 2, 4, 8, 16) or min(self.workers, self.cache_mib, self.prefetch - 1) < 0:
            raise ValueError("invalid replay limits")
        if self.trainer == "prepared" and (self.microbatch != 1 or self.dense):
            raise ValueError("microbatching and dense cache require vectorized replay")
        if (self.reduce_sync or self.reuse_tables) and (self.trainer != "vectorized" or self.recompute):
            raise ValueError("reduced sync and table reuse require retained vectorized replay")

    @property
    def execution_identity(self):
        if self.reduce_sync or self.reuse_tables or (self.schedule and self.schedule.network_rows is not None):
            return asdict(self)
        return None

    @property
    def settings(self):
        return TrainSettings(batch_size=128, leaf_batch_size=self.schedule.padded_rows if self.schedule else 16)


@dataclass(frozen=True)
class PPO3Options(Options):
    """PPO-2 production preset with only outcome supervision disabled."""
    launcher = "ppo3-search-only-v1"
    manifest = "ppo3.json"
    purpose: str = "production"
    schedule: Schedule = Schedule(network_rows=264)
    trainer: str = "vectorized"
    microbatch: int = 4
    reduce_sync: bool = True
    reuse_tables: bool = True

    @property
    def settings(self):
        return replace(super().settings, value_weight=0.)


def identity(opts, path, sha):
    plan = collection_plan(path, sha, opts.device, opts.schedule)
    run = dict(schema="search-ppo-rollouts-v1", launcher=opts.launcher, settings=asdict(opts.settings), beta=.20,
               games_per_rollout=2 if opts.purpose == "fixture" else 48, device=opts.device,
               initial_sha256=sha, retain_activations=not opts.recompute, execution=plan["execution"],
               **move_temperature_settings(30))
    if opts.execution_identity:
        run["ppo2_execution"] = opts.execution_identity
    root = Path(__file__).resolve().parents[3]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    return dict(schema=opts.launcher, revision=revision, source=source_identity()["sha256"],
                runtime=session_runtime(opts.device, plan), options=asdict(opts), run=run,
                collector="scaled" if opts.schedule else "current", active=plan["max_active_games"])


def continuation(path, device):
    frozen = load_inference(path, device=device)
    restored = restore_training(path, expected_config=frozen.config, expected_provenance=frozen.provenance,
                                expected_ppo_batch=frozen.provenance["trace_batch_sha256"])
    return frozen, restored


def boundary(folder, source_sha, previous_steps, opts, *, audit=False):
    done = _read(folder / "trained.json")
    training = folder / "training"
    config = _read(training / "training.json")
    count = sum(g["plies"] for g in config["games"])
    steps = 2 * ceil(count / 128)
    expected = f"update-{steps:06d}.pt"
    path = training / expected
    if (done["checkpoint"] != expected or _sha256(path) != done["sha256"]
            or source_sha != done["collection_sha256"] or config["source_sha256"] != source_sha
            or config["settings"] != asdict(opts.settings) or config["passes"] != 2
            or config.get("ppo2_execution") != opts.execution_identity
            or config.get("prior_optimizer_steps", 0) != previous_steps
            or done["optimizer_step"] != previous_steps + steps
            or done["trace_sha256"] != config["trace_batch_sha256"]):
        raise ValueError("corrupt rollout boundary or checkpoint lineage")
    if audit:
        if config["settings"]["batch_size"] != 128 or len(config["games"]) != (2 if opts.purpose == "fixture" else 48):
            raise ValueError("wrong experiment size")
        if _read(training / f"update-{steps:06d}.json")["checkpoint_sha256"] != done["sha256"]:
            raise ValueError("checkpoint does not match its update")
        games = open_games(folder, _read(folder / "collection-report.json"), source_sha)
        if (batch_identity(games) != done["trace_sha256"]
                or digest(_read(training / "targets.json")) != config["targets_sha256"]):
            raise ValueError("boundary journals or targets changed")
        _, restored = continuation(path, opts.device)
        order = shuffled_order(done["trace_sha256"], count, 2303, 1, 128)
        if (restored.ppo_order != replace(order, cursor=count) or restored.progress.step != previous_steps + steps
                or restored.provenance != config | {"last_update": restored.provenance["last_update"]}):
            raise ValueError("checkpoint does not match completed shuffle or optimizer cursor")
    return path, done["sha256"], done["optimizer_step"]


def fork(root, source, through, spec, opts):
    parent = _read(source / "ppo2.json")
    # Keep the same experiment, input shape and numerical runtime across the fork.
    for key in ("schema", "revision", "source", "runtime"):
        if parent[key] != spec[key]:
            raise ValueError(f"incompatible fork {key}")
    if (parent["options"]["purpose"] != opts.purpose or parent["run"]["initial_sha256"] != spec["run"]["initial_sha256"]
            or _read(source / "rollouts.json") != parent["run"]):
        raise ValueError("incompatible fork experiment")
    sha, steps = spec["run"]["initial_sha256"], 0
    for i in range(1, through + 1):
        folder = source / f"rollout-{i:04d}"
        path, sha, steps = boundary(folder, sha, steps, opts, audit=True)
        # Independent copies of journals, logs and final checkpoints only.
        # Never open any later (potentially suspect) rollout.
        def ignore(base, files):
            return [f for f in files if f.startswith(".") or (f.endswith(".pt") and f != path.name)]

        shutil.copytree(folder, root / folder.name, ignore=ignore)
        if _sha256(root / folder.name / "training" / path.name) != sha:
            raise ValueError("fork copy mismatch")
    return dict(directory=str(source), through=through, manifest_sha256=digest(parent),
                checkpoint_sha256=sha, optimizer_step=steps)


def run(root, checkpoint, opts, rollouts, *, fork_from=None, through=0, sha=P_SHA):
    root = Path(root).resolve()
    if not 1 <= rollouts <= 10 or not 0 <= through <= rollouts or bool(fork_from) != bool(through):
        raise ValueError("invalid cumulative rollout or fork boundary")
    if fork_from:
        if isinstance(opts, PPO3Options):
            raise ValueError("PPO-3 must start from P or resume its own directory")
        fork_from = Path(fork_from).resolve()
        if root == fork_from or root in fork_from.parents or fork_from in root.parents:
            raise ValueError("fork needs a separate directory")
    if _sha256(checkpoint) != sha or (opts.purpose != "fixture" and sha != P_SHA):
        raise ValueError("starting checkpoint SHA-256 mismatch")
    spec = identity(opts, checkpoint, sha)
    root.mkdir(exist_ok=True, parents=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = root / opts.manifest
        if manifest.exists():
            saved = _read(manifest)
            if fork_from or saved != spec | {"parent": saved["parent"]} or _read(root / "rollouts.json") != spec["run"]:
                raise ValueError(f"{opts.launcher} configuration, source or runtime changed")
        else:
            if any(p.name != "run.lock" for p in root.iterdir()):
                raise ValueError(f"new {opts.launcher} run needs an empty directory")
            parent = fork(root, fork_from, through, spec, opts) if fork_from else None
            _write(root / "rollouts.json", spec["run"])
            _write(manifest, spec | {"parent": parent})
        try:
            if opts.trainer == "vectorized" and opts.device == "cuda:0":
                from .ppo2_gate import check_operations
                check_operations(opts.device)
            return _advance(root, checkpoint, sha, opts, rollouts)
        except Exception as exc:
            _write(root / "failure.json", dict(error=type(exc).__name__, detail=str(exc),
                                               manifest=digest(_read(manifest))), replace=True)
            raise


def _advance(root, path, sha, opts, rollouts):
    random.seed(2303)
    np.random.seed(2303)
    torch.manual_seed(2303)
    steps = 0
    for index in range(rollouts):
        folder = root / f"rollout-{index+1:04d}"
        if (folder / "trained.json").exists():
            path, sha, steps = boundary(folder, sha, steps, opts)
            continue
        if any(p.name > folder.name for p in root.glob("rollout-*")):
            raise ValueError("missing earlier rollout boundary")
        fresh = not folder.exists()
        start = perf_counter()
        plan = collection_plan(path, sha, opts.device, opts.schedule)
        jobs = game_jobs(index, fixture=opts.purpose == "fixture")
        print(f"Collecting rollout {index+1} with {len(jobs)} games", flush=True)
        report = collect_fast(folder, plan, jobs, beta=.20, sample_plies=30)
        saved = folder / "collection-report.json"
        if saved.exists():
            if _read(saved)["games"] != report["games"]:
                raise ValueError("collection report mismatch")
        else:
            # JSON checksums must sort the same before and after decoding 1..16.
            _write(saved, report | {"forward_fill": {str(k): v for k, v in report["forward_fill"].items()}})
        collected = perf_counter()
        games = open_games(folder, report, sha)
        previous = None
        if index:
            frozen, previous = continuation(path, opts.device)
        else:
            frozen = load_inference(path, device=opts.device)
        print(f"Training on {report['total_real_moves']} moves", flush=True)
        training = folder / "training"
        files = sorted(training.glob("update-*.pt"))
        expected_updates = 2 * ceil(report["total_real_moves"] / 128)
        if (len(files) > expected_updates or any(p.name != f"update-{i:06d}.pt" for i, p in enumerate(files, 1))
                or any(not p.with_suffix(".pt").is_file() for p in training.glob("update-*.json"))):
            raise ValueError("noncontiguous optimizer checkpoints")
        with update_owner(opts.trainer, opts.microbatch, workers=opts.workers, prefetch=opts.prefetch,
                          cache_bytes=opts.cache_mib << 20, dense=opts.dense,
                          reduce_sync=opts.reduce_sync, reuse_tables=opts.reuse_tables) as update:
            model, path = train_batch(training, games, frozen, sha, opts.settings, previous_update=previous,
                                      retain=not opts.recompute, replay_mode=opts.trainer, update=update,
                                      execution_identity=opts.execution_identity)
        steps += 2 * ceil(report["total_real_moves"] / 128)
        new_sha = _sha256(path)
        finished = perf_counter()
        timing = dict(fresh_rollout=fresh, games=len(games), real_moves=report["total_real_moves"],
                      collection_seconds=collected-start, training_seconds=finished-collected,
                      elapsed_seconds=finished-start)
        _write(folder / "trained.json", dict(collection_sha256=sha, checkpoint=path.name, sha256=new_sha,
                                            optimizer_step=steps, trace_sha256=batch_identity(games), timing=timing))
        sha = new_sha
        del model, frozen, previous, games
    return path
