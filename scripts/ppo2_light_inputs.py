"""One collection, sealed after validating every game. Readers never repair journals."""
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
from pathlib import Path
import subprocess
from time import perf_counter

import chess
import numpy as np

from chess_rl.evaluation.matches import digest
from chess_rl.search.runner import TrainingExploration, _choose
from chess_rl.selfplay import _read, _write
from chess_rl.selfplay_campaign import _sha256
from chess_rl.selfplay_execution import session_runtime, source_identity
from chess_rl.training.checkpoints import load_inference
from chess_rl.training.ppo2_collection import Schedule, collection_plan, game_jobs
from chess_rl.training.ppo2_run import Options, P_SHA
from chess_rl.training.search_ppo import batch_identity, load_completed_game, move_temperature_settings
from chess_rl.training.search_ppo_fast import CURRENT_COLLECTOR, collect_fast
from scripts.ppo2_baseline import P


@contextmanager
def workspace(root, marker):
    """Never put benchmark output inside another experiment or journal."""
    root = root.resolve()
    for parent in root.parents:
        if any((parent / name).exists() for name in (
                "rollouts.json", "training.json", "collection.json", "ppo2.json",
                "collection-spec.json", "screen.json", "game-001", "trained.json")):
            raise ValueError(f"choose output outside existing run or journal {parent}")
    root.mkdir(parents=True, exist_ok=True)
    if not (root / marker).exists() and any(
            p.name != "light.lock" and not p.name.startswith(".pending-") for p in root.iterdir()):
        raise ValueError(f"new benchmark requires empty directory: {root}")
    with (root / "light.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def read(path):
    try:
        return _read(path)
    except (ValueError, OSError, TypeError, KeyError) as exc:
        raise ValueError(f"missing, incomplete or corrupt {path}: {exc}") from exc


def specification(device, real, collector):
    if _sha256(P) != P_SHA:
        raise ValueError(f"P checkpoint SHA-256 mismatch: {P}")
    schedule = Schedule() if collector == "scaled" else None
    jobs = game_jobs(0, fixture=not real)
    if collector == "scaled264":
        schedule = Schedule(network_rows=264)
        if not real:
            # Four and five plies to the fifty-move boundary, with deep and terminal searches.
            for job, clock in zip(jobs, (96, 95), strict=True):
                job["initial_fen"] = job["initial_fen"].replace("97 15", f"{clock} 15")
    plan = collection_plan(P, P_SHA, device, schedule)
    return dict(schema="ppo2-light-v1", collector=collector, real=real, plan=plan,
                source=source_identity()["sha256"], runtime=session_runtime(device, plan),
                jobs=jobs, settings=asdict(Options(schedule=schedule).settings),
                beta=.20, **move_temperature_settings(30), checkpoint_id=load_inference(P).checkpoint_id)


def check_spec(root, spec):
    old = read(root / "collection-spec.json")
    if old != spec:
        keys = [k for k in old.keys() | spec.keys() if old.get(k) != spec.get(k)]
        raise ValueError(f"incompatible collection in {root}: changed {sorted(keys)}")


def audit(root, spec):
    jobs = spec["jobs"]
    if sorted(p.name for p in root.glob("game-*")) != [j["game_id"] for j in jobs]:
        raise ValueError(f"missing or unexpected game IDs in {root}")
    games, records = {}, []
    for job in jobs:
        name = job["game_id"]
        folder = root / name
        expected = dict(schema="search-ppo-game-v1", checkpoint_sha256=P_SHA,
                        checkpoint_id=spec["checkpoint_id"], opening=[], traversal_budget=128,
                        seed=job["seed"], initial_fen=job["initial_fen"], history_complete=job["history_complete"],
                        beta=.2, **move_temperature_settings(30),
                        execution=dict(collector=CURRENT_COLLECTOR, runtime=spec["runtime"],
                                       queue=spec["plan"]["execution"]))
        settings = read(folder / "collection.json")
        if settings != expected:
            raise ValueError(f"{name}: seed, settings, runtime or row shape mismatch")
        try:
            game = load_completed_game(folder, P_SHA, spec["checkpoint_id"])
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            raise ValueError(f"{folder}: incomplete or corrupt game: {exc}") from exc
        plies = len(game.traces)
        rows = spec["settings"]["leaf_batch_size"]
        if game.collection_batch_size != rows or len(list(folder.glob("move-*.json"))) != plies:
            raise ValueError(f"{name}: expected {rows} rows and {plies} ordered moves")
        start = chess.Board(job["initial_fen"]).ply()
        for i, trace in enumerate(game.traces):
            rng = np.random.default_rng(trace.seed)
            # One categorical draw per recorded edge precedes the visit draw.
            rng.random(sum(len(t.choices) for t in trace.traversals))
            exploration = TrainingExploration(temperature=int(start + i < 30))
            if trace.played_move_id != _choose(np.asarray(trace.root_visits), exploration, rng):
                raise ValueError(f"{name} ply {i}: played move disagrees with visits or seed")
        games[name] = game
        records.append(dict(game_id=name, seed=job["seed"], plies=plies, winner=game.winner,
                            ending=game.ending, trace_sha256=game.identity))
    return games, records


def inventory(root):
    paths = sorted(root.glob("game-*/*.json"))
    return {str(p.relative_to(root)): _sha256(p) for p in paths}


# Content of the original light benchmark at 4c4d441 (also bc35795).
LIGHT_SOURCE = "533b79e901e54de90a93ee9958f52a2737591797737539add9c408fc73ff18b1"


def load_focus(root, device, real, collector):
    """Allow only an exact original -> reviewed replay source pair. No resealing."""
    spec = specification(device, real, collector)
    replay_source = spec["source"]
    original = read(root / "collection-spec.json")["source"]
    spec["source"] = original
    manifest, games = load(root, spec, replay_source=replay_source)
    return manifest, games, spec, replay_source


def verify_files(root, manifest, *, replay_source=None):
    if read(root / "manifest.json") != manifest or digest(read(root / "collection-spec.json")) != manifest["spec"]:
        raise ValueError("collection manifest or settings changed")
    expected_source = manifest["source"] if replay_source is None else replay_source
    if expected_source != manifest["source"]:
        pin = Path(__file__).resolve().parents[1] / "docs/ppo2-focus-source.sha256"
        if manifest["source"] != LIGHT_SOURCE or expected_source != pin.read_text().strip():
            raise ValueError("unsupported collection or replay source for focused benchmark")
    if _sha256(P) != P_SHA or source_identity()["sha256"] != expected_source:
        raise ValueError("checkpoint or source changed")
    actual = inventory(root)
    expected = manifest["files"]
    for name in sorted(actual.keys() | expected.keys()):
        if actual.get(name) != expected.get(name):
            raise ValueError(f"missing, unexpected or changed journal {root / name}")


def load(root, spec, *, replay_source=None):
    check_spec(root, spec)
    manifest = read(root / "manifest.json")
    if manifest["source"] != spec["source"] or manifest["collector"] != spec["collector"]:
        raise ValueError("manifest source or collector mismatch")
    verify_files(root, manifest, replay_source=replay_source)
    games, records = audit(root, spec)
    if (records != manifest["games"] or batch_identity(games) != manifest["batch"]
            or sum(g["plies"] for g in records) != manifest["moves"]):
        raise ValueError("game outcomes, counts or ordered trace digest changed")
    return manifest, games


def collect(root, spec, *, resume=False, reuse=False, stop_at=None):
    if reuse:
        return load(root, spec)[0]
    marker = "collection-spec.json"
    if resume:
        check_spec(root, spec)
    with workspace(root, marker):
        if (root / "manifest.json").exists():
            raise ValueError("sealed collection exists, use --reuse or replay")
        if (root / marker).exists():
            if not resume:
                raise ValueError("incomplete collection, use --resume")
            check_spec(root, spec)
        else:
            _write(root / marker, spec)
        started = perf_counter()
        report = collect_fast(root, spec["plan"], spec["jobs"], beta=.20, sample_plies=30, stop_at=stop_at)
        elapsed = perf_counter() - started
        games, records = audit(root, spec)
        if (records != report["games"] or report["checkpoint_id"] != spec["checkpoint_id"]
                or sum(g["plies"] for g in records) != report["total_real_moves"]):
            raise ValueError("collector report disagrees with completed games")
        check_spec(root, specification(spec["runtime"]["device"], spec["real"], spec["collector"]))
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        manifest = dict(spec=digest(spec), revision=revision, source=spec["source"], games=records,
                        batch=batch_identity(games), moves=report["total_real_moves"], files=inventory(root),
                        elapsed_seconds=elapsed, resumed=resume, collection_seconds=None if resume else elapsed,
                        mean_rows=report["actual_requests_per_forward"], moves_per_second=None if resume else
                        report["total_real_moves"] / elapsed, collector=spec["collector"])
        if spec["collector"] == "scaled264":
            if not resume:
                positions = sum(1 + sum(t.expanded_leaf and t.terminal_reason is None for t in trace.traversals)
                                for game in games.values() for trace in game.traces)
                if (report["requests"] != positions or report["network_rows"] != 264
                        or report["dispatch_rows"] != 16 or max(report["forward_fill"]) > 16):
                    raise ValueError("collection requests disagree with recorded expansions or shape")
            manifest["inference"] = {k: v for k, v in report.items() if k not in ("games", "workers")}
            manifest["inference"]["forward_fill"] = {str(k): v for k, v in report["forward_fill"].items()}
            manifest["games_per_hour"] = None if resume else 3600 * len(records) / elapsed
        _write(root / "manifest.json", manifest)
        return manifest
