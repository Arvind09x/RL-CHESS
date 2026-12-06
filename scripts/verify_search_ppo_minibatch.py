"""Verify the production trainer's first minibatch from collection job 2441."""
import argparse
from collections import Counter
import hashlib
import json
from math import inf, isfinite
import os
from pathlib import Path

import torch

from chess_rl.runtime import configure
from chess_rl.search.ppo import TRAVERSALS
from chess_rl.selfplay_campaign import _source
from chess_rl.training.checkpoints import load_inference
from chess_rl.training.search_ppo import (
    RATIO_ATOL, TrainSettings, batch_identity, load_completed_game, train_batch,
)

ROOT = Path(__file__).resolve().parents[1]
COLLECTION = ROOT / "runs/benchmarks/search-ppo-collection-2441/on"
# batch_identity over the sorted (game_id, trace_sha256) pairs in job 2441's modes.on.games.
BATCH_SHA256 = "c932d9650e0c3e8737f5b7823757590bfaedb7e8c4bc1057879cb122485fb1a7"


def summarize(report):
    moves = report.get("moves", [])
    checked = [m for m in moves if "max_abs_ratio_error" in m]
    worst = max(checked, key=lambda m: inf if m["max_abs_ratio_error"] is None else m["max_abs_ratio_error"],
                default=None)
    shapes = Counter()
    for move in moves:
        for entry in move.get("replay_shapes", []):
            shapes[tuple(entry["shape"])] += entry["forwards"]
    report.update(replay_forward_shapes=[dict(shape=list(s), forwards=n) for s, n in sorted(shapes.items())],
                  root_vectors_matched=sum(m["root_visits_match"] for m in checked),
                  decisions=sum(m["decisions"] for m in checked),
                  max_abs_ratio_error=worst["max_abs_ratio_error"] if worst else None,
                  worst_move={k: worst[k] for k in ("game_id", "ply", "pool_index")} if worst else None)
    failed = next((m for m in moves if m.get("status") == "in_progress"), None)
    if failed:
        report["interrupted_move"] = {k: failed[k] for k in ("game_id", "ply", "pool_index")}
    return ("error" not in report and len(moves) == 16
            and all(m.get("status") == "checked" and m["traversals"] == TRAVERSALS
                    and m["root_visits_match"] and m["decisions"] == m["expected_decisions"]
                    and m["ratio_passed"] and m["finite_losses"]
                    and [s["shape"] for s in m["replay_shapes"]] == [[16, 64, 128]] for m in moves)
            and all(isfinite(report[k]) for k in ("ppo_loss", "outcome_loss")))


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    settings = TrainSettings()
    report = dict(source=_source(), slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                  collection=str(COLLECTION), shuffle_seed=settings.shuffle_seed, pass_index=0,
                  ratio_atol=RATIO_ATOL, passed=False)
    try:
        configure("cuda:0", threads=1)
        report["device"] = torch.cuda.get_device_name(0)
        if "B200" not in report["device"]:
            raise ValueError(f"expected a B200, got {report['device']}")
        expected, relative = (ROOT / "jobs/b200/search-ppo-step72.sha256").read_text().split()
        with (ROOT / relative).open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
            report["checkpoint_sha256"] = sha
            if sha != expected:
                raise ValueError("collection checkpoint SHA-256 mismatch")
            stream.seek(0)
            checkpoint = load_inference(stream, device="cuda:0")
        games = {p.name: load_completed_game(p, sha, checkpoint.checkpoint_id)
                 for p in sorted(COLLECTION.glob("game-*"))}
        report.update(checkpoint_id=checkpoint.checkpoint_id, trace_batch_sha256=batch_identity(games),
                      games=len(games), pooled_moves=sum(len(g.traces) for g in games.values()))
        if (report["trace_batch_sha256"] != BATCH_SHA256 or report["games"] != 24
                or report["pooled_moves"] != 3429 or any(g.collection_batch_size != 16 for g in games.values())):
            raise ValueError("saved games disagree with the job 2441 batch-16 pool")
        train_batch(output, games, checkpoint, sha, settings, verify_first=report)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["passed"] = summarize(report)
        path = output / "verification.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(path)
        print(f"passed={report['passed']} verification={path}", flush=True)
    return report["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(0 if run(args.output) else 1)
