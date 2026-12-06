"""Re-run the saved outlier plies with the production inference owner before training from P."""
import argparse
from collections import defaultdict
from dataclasses import asdict
import json
import math
from pathlib import Path

import torch

from chess_rl.adapter import make_state
from chess_rl.runtime import configure
from chess_rl.search.ppo import MoveTrace, record_move, replay_move
from chess_rl.search.puct import EncodedLeafEvaluator
from chess_rl.selfplay import _read
from chess_rl.selfplay_campaign import _sha256
from chess_rl.training.checkpoints import load_inference
from chess_rl.training.search_ppo import RATIO_ATOL
from chess_rl.training.search_ppo_fast import CURRENT_COLLECTOR, _FrozenOwner, decode_leaf, journal_collector
from scripts.audit_search_ppo_traces import compare_move
from scripts.benchmark_search_ppo_collection import PIN, ROOT, write_json


class ProbeLeaf(EncodedLeafEvaluator):
    """Use a different row on successive leaves of a fixed batch, with normal collector padding."""
    def __init__(self, owner):
        self.owner = owner
        self.padding = (owner.inputs.pad_features, owner.inputs.pad_mask)
        self.row = 0

    def evaluate_encoded(self, features, mask):
        row = self.row
        self.row = (row + 1) % len(self.owner.output)
        output = self.owner.forward([self.padding] * row + [(features, mask)])[row]
        return decode_leaf(output)


def record_saved_move(owner, trace):
    state = make_state(trace.initial_fen, trace.moves_uci, history_complete=trace.history_complete)
    return record_move(state, ProbeLeaf(owner), seed=trace.seed, beta=trace.beta, config=trace.config)


def check_move(expected, actual, trainer):
    stats = dict(decisions_compared=0, changed_log_probs=0, ratios_outside_tolerance=0,
                 moves_with_other_differences=0, max_ratio_error=0.)
    compare_move(asdict(expected), asdict(actual), stats, len(expected.moves_uci))
    replay = replay_move(actual, trainer, leaf_batch_size=16, pad_leaf_batches=True,
                         activation_checkpointing=False)
    errors = (replay.ratios.detach() - 1).abs()
    if not torch.isfinite(errors).all():
        raise ValueError("nonfinite frozen replay ratio")
    stats["max_replay_error"] = errors.max().item()
    stats["passed"] = (stats["moves_with_other_differences"] == 0 and stats["ratios_outside_tolerance"] == 0
                       and stats["max_replay_error"] <= RATIO_ATOL)
    return stats


def choice_at(trace, location, expected_move_id):
    choice = trace.traversals[location["traversal"]].choices[location["choice"]]
    if expected_move_id is not None and choice.move_id != expected_move_id:
        raise ValueError(f"unexpected move at {location}")
    return choice.old_log_prob


def check_saved(audit, reference, path, sha, device, report):
    cases = defaultdict(list)
    for row in audit["outlier_details"]:
        cases[row["game_id"], row["ply"]].append(row)
    worst = audit["affected_move_replay"]["worst_fast"]
    worst_key = (worst["game_id"], worst["ply"])
    owner = _FrozenOwner(load_inference(path, device=device), 16)
    trainer = load_inference(path, device=device).model
    checked = set()
    for name, ply in sorted(cases, key=lambda key: (key != worst_key, key)):
        folder = reference / name
        if _read(folder / "collection.json")["checkpoint_sha256"] != sha:
            raise ValueError(f"{name} was collected with a different checkpoint")
        trace = MoveTrace.from_dict(_read(folder / f"move-{ply:04d}.json"))
        for row in cases[name, ply]:
            # Job 2457 identifies detail rows by traversal and choice within this saved ply.
            if choice_at(trace, row, row.get("move_id")) != row["reference_log_prob"]:
                raise ValueError(f"{name} ply {ply} differs from the audited reference")
            checked.add((name, ply, row["traversal"], row["choice"]))
        is_worst = (name, ply) == worst_key
        if is_worst:
            # Change only this parameter flag, keeping weights, search, batch rows and cache fixed.
            projection = owner.model.policy_head.promo_bias_proj
            projection.requires_grad_(False)
            try:
                control = record_saved_move(owner, trace)
            finally:
                projection.requires_grad_(True)
        actual = record_saved_move(owner, trace)
        if is_worst:
            old = choice_at(control, worst, worst["move_id"])
            new = choice_at(actual, worst, worst["move_id"])
            report["promotion"] = dict(**worst, control_log_prob=old, corrected_log_prob=new,
                                       control_reproduces_old=abs(math.expm1(old - worst["fast_log_prob"])) <= RATIO_ATOL)
            print(json.dumps(report["promotion"]), flush=True)
        stats = check_move(trace, actual, trainer)
        report["plies"].append(dict(game_id=name, ply=ply, **stats))
        if not stats["passed"]:
            print(f"{name} ply {ply}: {json.dumps(stats)}", flush=True)
    prior = audit["affected_move_replay"]
    report["flagged_checked"] = len(checked)
    report["decisions_checked"] = sum(p["decisions_compared"] for p in report["plies"])
    report["passed"] = (bool(checked) and worst_key in cases and len(cases) == prior["moves"]
                        and len(checked) == len(audit["outlier_details"]) == prior["outliers_checked"]
                        and report["decisions_checked"] == prior["decisions"]
                        and all(p["passed"] for p in report["plies"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(passed=False, collector=CURRENT_COLLECTOR, ratio_atol=RATIO_ATOL, plies=[])
    try:
        configure("cuda:0", threads=1)
        base = ROOT / "runs/benchmarks"
        target = ROOT / "runs/train/ppo-1/rollout-0001"
        if journal_collector(target.glob("*/collection.json")) != CURRENT_COLLECTOR:
            raise ValueError(f"{target} already contains a rollout using the older collector")
        audit = json.loads((base / "search-ppo-outliers-2457/audit.json").read_bytes())
        sha, relative = PIN.read_text().split()
        report.update(checkpoint_sha256=sha, gpu=torch.cuda.get_device_name(0))
        if _sha256(ROOT / relative) != sha or report["gpu"] != audit["gpu"]:
            raise ValueError("expected the step-72 weights and job 2457 GPU profile")
        if audit["affected_move_replay"]["outliers_checked"] != 171:
            raise ValueError("expected job 2457's 171 flagged decisions")
        check_saved(audit, base / "search-ppo-inputs-2447/on", ROOT / relative, sha, "cuda:0", report)
        print(f"Promotion check passed={report['passed']}, flagged decisions={report['flagged_checked']}, "
              f"all decisions on affected plies={report['decisions_checked']}", flush=True)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_json(args.output, report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
