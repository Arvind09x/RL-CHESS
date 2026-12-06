"""Audit a saved fast collection against its reference, then test frozen trainer replay."""
import argparse
import json
import math
from pathlib import Path

import torch

from chess_rl.evaluation.matches import digest
from chess_rl.runtime import configure
from chess_rl.search.ppo import MoveTrace, replay_move
from chess_rl.selfplay import _read
from chess_rl.selfplay_campaign import _sha256
from chess_rl.training.checkpoints import load_inference
from chess_rl.training.search_ppo import RATIO_ATOL
from scripts.benchmark_search_ppo_collection import PIN, ROOT, write_json
from scripts.benchmark_search_ppo_fast import measure_training
from scripts.benchmark_search_ppo_inputs import frozen_replay
from scripts.verify_search_ppo_minibatch import BATCH_SHA256


def pop_log_probs(move):
    # The caller has verified the journal hash. Strip only this named numeric
    # field from the in-memory records so every other trace field compares exactly.
    return [[choice.pop("old_log_prob") for choice in traversal["choices"]]
            for traversal in move["traversals"]]


def compare_move(old, new, stats, ply):
    old_probs, new_probs = pop_log_probs(old), pop_log_probs(new)
    if old != new:
        stats["moves_with_other_differences"] += 1
        if "first_other_difference" not in stats:
            fields = sorted(k for k in old.keys() | new.keys() if k not in old or k not in new or old[k] != new[k])
            stats["first_other_difference"] = dict(ply=ply, fields=fields)
        return
    for i, (a, b) in enumerate(zip(old_probs, new_probs, strict=True)):
        for j, (expected, actual) in enumerate(zip(a, b, strict=True)):
            if not all(math.isfinite(p) and p <= 0 for p in (expected, actual)):
                raise ValueError(f"invalid log probability at ply {ply}, traversal {i}, choice {j}")
            stats["decisions_compared"] += 1
            if actual != expected:
                stats["changed_log_probs"] += 1
                error = abs(math.expm1(actual - expected))
                if error > RATIO_ATOL:
                    stats["ratios_outside_tolerance"] += 1
                    plies = stats.setdefault("outlier_plies", [])
                    if not plies or plies[-1] != ply:
                        plies.append(ply)
                if error > stats["max_ratio_error"]:
                    stats.update(max_ratio_error=error, worst=dict(ply=ply, traversal=i, choice=j,
                                 reference_log_prob=expected, fast_log_prob=actual))


def compare_game(reference, fast, expected, actual):
    name = expected["game_id"]
    old_dir, new_dir = reference / name, fast / name
    old_settings, new_settings = (_read(d / "collection.json") for d in (old_dir, new_dir))
    if ({k: v for k, v in old_settings.items() if k != "execution"}
            != {k: v for k, v in new_settings.items() if k != "execution"}):
        raise ValueError(f"game settings differ for {name}")
    stats = dict(game_id=name, decisions_compared=0, changed_log_probs=0, ratios_outside_tolerance=0,
                 max_ratio_error=0., moves_with_other_differences=0)
    old_hashes, new_hashes = [], []
    for ply in range(max(expected["plies"], actual["plies"])):
        file = f"move-{ply:04d}.json"
        old = _read(old_dir / file) if ply < expected["plies"] else None
        new = _read(new_dir / file) if ply < actual["plies"] else None
        if old is not None:
            old_hashes.append(digest(old))
        if new is not None:
            new_hashes.append(digest(new))
        if old is not None and new is not None:
            compare_move(old, new, stats, ply)
        else:
            stats["moves_with_other_differences"] += 1
            stats.setdefault("first_other_difference", dict(ply=ply, fields=["game_length"]))
    old_end, new_end = (_read(d / "completed.json") for d in (old_dir, new_dir))
    for settings, hashes, boundary, row in ((old_settings, old_hashes, old_end, expected),
                                            (new_settings, new_hashes, new_end, actual)):
        identity = digest([settings, hashes])
        if identity != row["trace_sha256"] or boundary.pop("trace_batch_sha256") != identity:
            raise ValueError(f"saved game digest mismatch for {name}")
    stats["exact_move_records"] = old_hashes == new_hashes
    stats["same_completed_game"] = old_end == new_end
    return stats


def replay_affected_moves(reference, fast, rows, model):
    """Run the trainer's ordered batch-16 replay once per affected move, with both old policies."""
    result = dict(moves=0, decisions=0, outliers_checked=0, fast_outside=0, reference_outside=0,
                  outliers_fast_outside=0, outliers_reference_outside=0,
                  max_fast_ratio_error=0., max_reference_ratio_error=0.)
    details = []
    for row in rows:
        for ply in row.get("outlier_plies", []):
            relative = Path(row["game_id"]) / f"move-{ply:04d}.json"
            trace = MoveTrace.from_dict(_read(fast / relative))
            ref_trace = MoveTrace.from_dict(_read(reference / relative))
            ref_trace.validate_budget()
            # Both journals have the identical forced path. Old probabilities only
            # enter replay_move when it constructs ratios after the final backup.
            replay = replay_move(trace, model, leaf_batch_size=16, pad_leaf_batches=True,
                                 activation_checkpointing=False)
            current = replay.log_probs.detach().cpu().tolist()
            fast_errors = (replay.ratios.detach() - 1).abs().cpu().tolist()
            del replay  # Release this move's retained activation graph before the next forward.
            locations = ((i, j, a, b) for i, (old, new) in enumerate(
                zip(ref_trace.traversals, trace.traversals, strict=True))
                for j, (a, b) in enumerate(zip(old.choices, new.choices, strict=True)))
            result["moves"] += 1
            for (i, j, a, b), logp, fast_error in zip(locations, current, fast_errors, strict=True):
                if a.move_id != b.move_id or not math.isfinite(logp) or not math.isfinite(fast_error):
                    raise ValueError(f"invalid paired replay at {relative}, traversal {i}, choice {j}")
                ref_error = abs(math.expm1(logp - a.old_log_prob))
                result["decisions"] += 1
                result["fast_outside"] += int(fast_error > RATIO_ATOL)
                result["reference_outside"] += int(ref_error > RATIO_ATOL)
                result["max_reference_ratio_error"] = max(result["max_reference_ratio_error"], ref_error)
                if fast_error > result["max_fast_ratio_error"]:
                    result.update(max_fast_ratio_error=fast_error, worst_fast=dict(
                        game_id=row["game_id"], ply=ply, traversal=i, choice=j, move_id=b.move_id,
                        reference_log_prob=a.old_log_prob, fast_log_prob=b.old_log_prob, replay_log_prob=logp))
                if abs(math.expm1(b.old_log_prob - a.old_log_prob)) > RATIO_ATOL:
                    result["outliers_checked"] += 1
                    result["outliers_fast_outside"] += int(fast_error > RATIO_ATOL)
                    result["outliers_reference_outside"] += int(ref_error > RATIO_ATOL)
                    details.append(dict(game_id=row["game_id"], ply=ply, traversal=i, choice=j,
                                        reference_log_prob=a.old_log_prob, fast_log_prob=b.old_log_prob,
                                        replay_log_prob=logp, reference_error=ref_error, fast_error=fast_error))
    if result["outliers_checked"] != sum(row["ratios_outside_tolerance"] for row in rows):
        raise ValueError("paired replay missed recorded outliers")
    return result, details


def audit(source, output, cpu_fixture=False, check_outliers=False):
    device = "cpu" if cpu_fixture else "cuda:0"
    configure(device, threads=1)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(diagnostic_passed=False, source=str(source), ratio_atol=RATIO_ATOL, games=[])
    try:
        original = json.loads((source / "acceptance.json").read_bytes())
        if cpu_fixture:
            ref = ROOT / "runs/benchmarks/search-ppo-collection-cpu-dec05"
            baseline = json.loads((ref / "comparison.json").read_bytes())["modes"]["on"]
        else:
            ref = ROOT / "runs/benchmarks/search-ppo-inputs-2447"
            baseline = json.loads((ref / "collection.json").read_bytes())
            gpu = original["hardware"]["gpu"]
            props = torch.cuda.get_device_properties(0)
            if props.name != gpu["name"] or props.total_memory != gpu["total_memory"]:
                raise ValueError("replay requires the collection GPU profile")
            report["gpu"] = props.name
        expected = sorted(baseline["games"], key=lambda g: g["game_id"])
        if not cpu_fixture and digest([[g["game_id"], g["trace_sha256"]] for g in expected]) != BATCH_SHA256:
            raise ValueError("reference differs from pinned job 2447 games")
        actual = sorted(original["collection"]["games"], key=lambda g: g["game_id"])
        sha, relative = PIN.read_text().split()
        path = ROOT / relative
        if _sha256(path) != sha or original["plan"]["checkpoint"]["sha256"] != sha:
            raise ValueError("step-72 checkpoint mismatch")
        if len(expected) != 24 or [g["game_id"] for g in expected] != [g["game_id"] for g in actual]:
            raise ValueError("expected the same 24 game IDs")
        for a, b in zip(expected, actual, strict=True):
            report["games"].append(compare_game(ref / "on", source / "games", a, b))
        rows = report["games"]
        summary = dict(exact_games=sum(r["exact_move_records"] and r["same_completed_game"] for r in rows),
                       max_ratio_error=max(r["max_ratio_error"] for r in rows),
                       changed_outcomes_or_move_lists=sum(not r["same_completed_game"] for r in rows))
        for key in ("decisions_compared", "changed_log_probs", "ratios_outside_tolerance", "moves_with_other_differences"):
            summary[key] = sum(r[key] for r in rows)
        report["summary"] = summary
        report["collector_comparison_passed"] = (
            summary["moves_with_other_differences"] == 0 and summary["changed_outcomes_or_move_lists"] == 0
            and summary["ratios_outside_tolerance"] == 0)
        print(json.dumps(summary, indent=2), flush=True)
        if summary["moves_with_other_differences"] or summary["changed_outcomes_or_move_lists"]:
            first = next(r for r in rows if r["moves_with_other_differences"] or not r["same_completed_game"])
            print(json.dumps(first, indent=2), flush=True)
            raise ValueError("non-log-probability differences; see per-game diagnostics")
        checkpoint = load_inference(path, device=device)
        if check_outliers:
            result, details = replay_affected_moves(ref / "on", source / "games", rows, checkpoint.model)
            del checkpoint
            report.update(affected_move_replay=result, outlier_details=details)
            print(json.dumps(result, indent=2), flush=True)
            if result["fast_outside"]:
                print("Fast behavior replay exceeded tolerance. Skipping disposable update.", flush=True)
                return False
            # This diagnostic measures trainability of the saved fast games. The
            # independent collector-comparison result above retains its original tolerance.
            measure_training(output, source / "games", original["collection"], path, sha, device, report)
            report["diagnostic_passed"] = True
            print(json.dumps(dict(diagnostic_passed=True, collector_comparison_passed=report["collector_comparison_passed"],
                                  replay_decisions=report["frozen_replay"]["decisions"],
                                  budget=report.get("budget")), indent=2), flush=True)
            return True
        verify = frozen_replay(output / "verify", source / "games", actual, checkpoint, sha, retain=True)
        report["frozen_replay"] = verify
        report["diagnostic_passed"] = (verify["passed"] and (cpu_fixture or verify["decisions"] == 4717)
                                       and summary["ratios_outside_tolerance"] == 0)
        print(json.dumps(dict(replay_decisions=verify["decisions"],
                              replay_max_ratio_error=verify["max_abs_ratio_error"],
                              diagnostic_passed=report["diagnostic_passed"]), indent=2))
        return report["diagnostic_passed"]
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_json(output / "audit.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-fixture", action="store_true")
    parser.add_argument("--check-outliers", action="store_true",
                        help="replay all affected plies; if fast behavior matches, measure the disposable update")
    args = parser.parse_args()
    raise SystemExit(0 if audit(args.source, args.output, args.cpu_fixture, args.check_outliers) else 1)
