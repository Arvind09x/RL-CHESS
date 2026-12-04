"""Report-only depth-1 value ranking on the Stockfish validation split.

No training, matches, candidate selection or reserved-test evaluation. Full-history roots
and exact terminal values use the existing adapter. Run with the project's Python.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch

from chess_rl.adapter import encode_position, id_to_move, legal_mask, make_state, terminal_result
from chess_rl.data_manifest import DatasetManifest
from chess_rl.dataset_cache import current_source_identity
from chess_rl.evaluation.matches import digest
from chess_rl.pgn_replay import file_identity
from chess_rl.runtime import configure, data_paths
from chess_rl.supervised import REFERENCE_FIELDS, _key, _load_record, _provenance
from chess_rl.training.checkpoints import load_inference
from chess_rl.training.round_training import clustered_bootstrap


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def validation_records(path, *, nested=False):
    """Parse only validation records; never expose train/test targets to the diagnostic."""
    with Path(path).open("rb") as stream:
        for raw in stream:
            if b'"validation"' not in raw:
                continue
            row = json.loads(raw)
            ref = row["reference"] if nested else row
            if ref.get("split") == "validation":
                yield row


def prepare_validation(paths, output, expected_source):
    print("Verifying validation source and bundle hashes...", flush=True)
    source = current_source_identity(**paths, split="validation")
    local_source_id = digest(source)
    # The local 1m copy predates the GPU's loader-acceptance annotation. Recover
    # that metadata in memory only, and require the complete source digest to match.
    if digest(source) != expected_source and "loader_acceptance" not in source["summary"]:
        source["summary"]["loader_acceptance"] = dict(source["summary"]["by_split"])
    if digest(source) != expected_source:
        raise ValueError("validation source differs from R1-mix's recorded validation source")
    if source["bundle"] != source["summary"]["output_identities"]:
        raise ValueError("bundle bytes differ from the completed summary")
    snapshot = output / "validation-inputs.json"
    if snapshot.exists():
        saved = json.loads(snapshot.read_text())
        if saved["source_id"] != expected_source:
            raise ValueError("saved validation inputs belong to another source")
        if digest(saved["rows"]) != saved["rows_sha256"]:
            raise ValueError("saved validation input digest mismatch")
        return saved
    bundle = paths["bundle"]
    settings = json.loads((bundle / "settings.json").read_text())
    manifest = DatasetManifest.load(paths["manifest_path"])
    provenance = _provenance(manifest, source["authoritative"], settings, paths["teacher_evidence"])
    labels = list(validation_records(bundle / "labels.jsonl"))
    refs = {_key(r): r for r in validation_records(bundle / "selected.jsonl")}
    if len(labels) != 10000 or len(refs) != 10000 or len({_key(r) for r in labels}) != 10000:
        raise ValueError("expected exactly 10,000 unique validation positions")
    audited = {_key(r): r for r in validation_records(paths["prepared"] / "samples.jsonl") if _key(r) in refs}
    if audited != refs:
        raise ValueError("selected validation references differ from audited samples")
    wanted = {r["game_id"] for r in labels}
    games = {}
    with paths["games_path"].open("rb") as stream:
        for raw in stream:
            if b'"validation"' in raw:
                game = json.loads(raw)
                if game["game_id"] in wanted:
                    if game["game_id"] in games:
                        raise ValueError("duplicate validation game")
                    games[game["game_id"]] = game
    if set(games) != wanted:
        raise ValueError("missing validation game")
    attempts = {}
    label_map = {_key(r): r for r in labels}
    print("Checking successful attempts and replaying 10,000 validation roots...", flush=True)
    for attempt in validation_records(bundle / "attempts.jsonl", nested=True):
        key = _key(attempt["reference"])
        if key not in refs:
            raise ValueError("attempt outside validation selection")
        if attempt["status"] != "success":
            continue
        label = label_map[key]
        if key in attempts or attempt["attempt"] != label["successful_attempt"]:
            raise ValueError("duplicate or mismatched successful attempt")
        if {k: label[k] for k in REFERENCE_FIELDS - {"record_version"}} != {
                k: v for k, v in refs[key].items() if k != "record_version"}:
            raise ValueError("label/reference mismatch")
        _load_record(label, refs[key], games[key[0]], manifest, provenance, attempt, asdict(manifest.teacher))
        attempts[key] = True
    if set(attempts) != set(refs):
        raise ValueError("missing successful validation attempt")
    rows = []
    for label in labels:
        game = games[label["game_id"]]
        rows.append(dict(game_id=label["game_id"], sample_ply=label["sample_ply"],
                         start_fen=game["start_fen"], moves_uci=game["moves_uci"][:label["sample_ply"]],
                         best_move_id=label["best_move_id"], best_move_uci=label["best_move_uci"],
                         teacher_wdl=label["teacher_wdl"], phase=label["phase"]))
    saved = dict(source_id=expected_source, local_source_id=local_source_id, source=source,
                 metadata_reconciliation="loader_acceptance restored in memory from by_split; exact training source digest required",
                 rows_sha256=digest(rows), rows=rows)
    write_json(snapshot, saved)
    return saved


def child_inputs(state):
    """IDs sorted for deterministic tie breaks; child history includes the candidate move."""
    ids = np.flatnonzero(legal_mask(state)).tolist()
    features, pending, exact = [], [], {}
    for index, move_id in enumerate(ids):
        move = id_to_move(state, move_id)
        state.board.push(move)
        try:
            terminal = terminal_result(state)
            if terminal is None:
                pending.append(index)
                features.append(encode_position(state).features)
            else:
                exact[index] = -terminal.value
        finally:
            state.board.pop()
    return ids, features, pending, exact


def choose_depth1(ids, values):
    if not ids or len(ids) != len(values) or not np.isfinite(values).all():
        raise ValueError("one finite value per legal move required")
    return int(ids[int(np.argmax(values))])


def infer_values(model, features, batch_size):
    parameter = next(model.parameters())
    result = []
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            x = torch.as_tensor(np.stack(features[start:start + batch_size]),
                                dtype=parameter.dtype, device=parameter.device)
            # Child policy logits are unused: this is the same backbone and WDL head.
            w = model.wdl_head(model.backbone(x))
            p = w.softmax(1)
            result.extend((p[:, 2] - p[:, 0]).cpu().double().tolist())
    return result


def evaluate_roots(checkpoints, references, first_index, batch_size):
    """Share encoding across models; batch children across roots to amortize GPU launches."""
    states, root_features, masks, metadata, features, rows = [], [], [], [], [], []
    for offset, ref in enumerate(references):
        state = make_state(ref["start_fen"], ref["moves_uci"], history_complete=True)
        states.append(state)
        root_features.append(encode_position(state).features)
        masks.append(legal_mask(state))
        ids, children, pending, exact = child_inputs(state)
        metadata.append((ids, pending, exact, len(features), len(children)))
        features.extend(children)
        rows.append(dict(index=first_index+offset, game_id=ref["game_id"], sample_ply=ref["sample_ply"],
                         phase=ref["phase"], target_id=ref["best_move_id"], target_uci=ref["best_move_uci"],
                         legal_moves=len(ids), terminal_children=len(exact), models={}))
    with torch.inference_mode():
        for name, checkpoint in checkpoints.items():
            model = checkpoint.model
            parameter = next(model.parameters())
            x = torch.as_tensor(np.stack(root_features), device=parameter.device, dtype=parameter.dtype)
            p, _ = model(x)
            policy_ids = p.masked_fill(~torch.as_tensor(np.stack(masks), device=parameter.device), -torch.inf).argmax(1).cpu().tolist()
            child_values = infer_values(model, features, batch_size)
            for row, state, policy_id, (ids, pending, exact, start, count) in zip(rows, states, policy_ids, metadata):
                scores = np.zeros(len(ids), dtype=np.float64)
                scores[pending] = child_values[start:start+count]
                for i, value in exact.items():
                    scores[i] = value
                depth1_id = choose_depth1(ids, scores)
                row["models"][name] = dict(policy_id=policy_id, policy_uci=id_to_move(state, policy_id).uci(),
                    depth1_id=depth1_id, depth1_uci=id_to_move(state, depth1_id).uci(),
                    scores=[[i, float(v)] for i, v in zip(ids, scores)])
    return rows


def summarize(rows):
    groups = [r["game_id"] for r in rows]
    metrics, comparisons = {}, {}
    correct = {}
    for name in ("P", "R1-mix"):
        metrics[name] = {}
        for kind in ("policy", "depth1"):
            key = f"{name}/{kind}"
            values = np.array([r["models"][name][f"{kind}_id"] == r["target_id"] for r in rows], dtype=float)
            correct[key] = values
            metrics[name][kind] = dict(correct=int(values.sum()),
                accuracy=clustered_bootstrap(values, groups))
    for a, b in (("P/depth1", "P/policy"), ("R1-mix/depth1", "P/policy"),
                 ("R1-mix/depth1", "R1-mix/policy"), ("R1-mix/depth1", "P/depth1")):
        comparisons[f"{a} minus {b}"] = dict(
            paired_accuracy_difference=clustered_bootstrap(correct[a] - correct[b], groups),
            a_only_correct=int(((correct[a] == 1) & (correct[b] == 0)).sum()),
            b_only_correct=int(((correct[a] == 0) & (correct[b] == 1)).sum()))
    return dict(positions=len(rows), validation_games=len(set(groups)), models=metrics, comparisons=comparisons)


def write_markdown_report(output, report):
    def interval(value, *, difference=False):
        suffix = " pp" if difference else "%"
        return f"{100*value['mean']:.2f}{suffix} ({100*value['low']:.2f} to {100*value['high']:.2f})"
    lines = ["# Depth-1 value ranking on Stockfish validation", "",
             f"Evaluated {report['positions']:,} positions from {report['validation_games']:,} validation games.", "",
             "| Checkpoint | Policy head top-1 | Depth-1 value top-1 |",
             "| --- | ---: | ---: |"]
    for name, model in report["models"].items():
        lines.append(f"| {name} | {interval(model['policy']['accuracy'])} | {interval(model['depth1']['accuracy'])} |")
    lines += ["", "Parentheses give 95% intervals from 2,000 bootstrap resamples of whole games. "
              "Accuracy measures agreement with the saved Stockfish best move.", "",
              "| Paired comparison | Accuracy difference and 95% interval |", "| --- | ---: |"]
    for name, comparison in report["comparisons"].items():
        lines.append(f"| {name} | {interval(comparison['paired_accuracy_difference'], difference=True)} |")
    lines += ["", "## Method", "",
              "For every root, all legal moves are applied with their complete game history retained. "
              "Nonterminal children are scored by the negative of the child's WDL expectation, "
              "`-(P(win) - P(loss))`, then the highest score is selected. Checkmates score +1 and "
              "adjudicated draws score 0 from the parent's perspective. Equal scores choose the smallest "
              "move vocabulary ID. Parent policy logits are masked to legal moves before argmax.", "",
              "Both checkpoints use identical roots and child encodings. Original bundle hashes, source "
              "identity, validation references, successful Stockfish attempts and replayed roots are checked. "
              "The local copy omitted the GPU run's loader-acceptance annotation; restoring it in memory "
              "reproduces the exact recorded source fingerprint. Source data files are unchanged.", "",
              report["caveat"], "", "## Artifacts", "",
              "- `report.json`: results, paired intervals, checkpoint hashes and runtime settings.",
              "- `positions.jsonl`: move choices and every candidate's value score, in validation source order.",
              "- `validation-inputs.json`: verified validation prefixes, labels and source provenance.",
              "- `config.json`: reproducible run configuration."]
    if "baseline_reproduction" in report:
        lines += ["", "## Baseline reproduction", ""]
        for name, result in report["baseline_reproduction"].items():
            lines.append(f"- {name}: measured {result['measured']:.4f}; recorded {result['expected']:.4f}; "
                         f"{'exact match' if result['matches'] else 'difference requires investigation'}.")
    config = report["config"]
    lines += ["", "## Repeat or resume", "", "From the repository root:", "", "```sh",
              f".venv/bin/python scripts/evaluate_depth1.py --output {output} "
              f"--device {config['device']} --threads {config['threads']} "
              f"--batch-size {config['batch_size']} --root-batch-size {config.get('root_batch_size', 1)} "
              f"--limit {config['limit']}", "```", ""]
    (Path(output) / "report.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", default="configs/data-d09-1m.json")
    parser.add_argument("--p", default="artifacts/p-1m/step-090000.pt")
    parser.add_argument("--r1-mix", default="runs/train/r1-mix/update-002303.pt")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0", "mps"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--root-batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=10000, help="prefix for smoke check; full report requires 10000")
    args = parser.parse_args()
    if not 1 <= args.limit <= 10000 or min(args.batch_size, args.root_batch_size) < 1:
        parser.error("limit must be 1..10000 and batch size positive")
    # MPS is confined to this inference diagnostic; training/checkpoint contracts stay intact.
    configure("cpu" if args.device == "mps" else args.device, threads=args.threads)
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple GPU unavailable in this execution environment")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    checkpoint_paths = {"P": Path(args.p), "R1-mix": Path(args.r1_mix)}
    checkpoints = {k: load_inference(v, device="cpu" if args.device == "mps" else args.device)
                   for k, v in checkpoint_paths.items()}
    if args.device == "mps":
        for checkpoint in checkpoints.values():
            checkpoint.model.to("mps")
    expected_source = checkpoints["R1-mix"].provenance["validation"]["source_id"]
    snapshot = prepare_validation(data_paths(args.data_config), output, expected_source)
    inputs = snapshot["rows"][:args.limit]
    config = dict(schema="depth1-validation-v1", purpose="report-only; no training or candidate selection",
                  source_id=expected_source, inputs_sha256=snapshot["rows_sha256"], limit=args.limit,
                  checkpoints={k: dict(path=str(v.resolve()), **file_identity(v)) for k, v in checkpoint_paths.items()},
                  device=args.device, threads=args.threads, batch_size=args.batch_size, root_batch_size=args.root_batch_size,
                  runtime=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__),
                  score="negative child (P(win)-P(loss)), side-to-move WDL; exact adapter terminal scores",
                  tie_break="smallest pair4352-v1 move ID", history="complete game prefix plus candidate move")
    config_path = output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("output belongs to a different run configuration")
    write_json(config_path, config)
    rows_path = output / "positions.jsonl"
    rows = [json.loads(line) for line in rows_path.read_text().splitlines()] if rows_path.exists() else []
    for index, row in enumerate(rows):
        ref = inputs[index]
        if (row["index"], row["game_id"], row["sample_ply"], row["target_id"]) != (
                index, ref["game_id"], ref["sample_ply"], ref["best_move_id"]):
            raise ValueError("resume rows differ from the validation inputs")
    print(f"Evaluating {args.limit} roots, {len(rows)} already complete...", flush=True)
    evaluation_start, initial_count = time.monotonic(), len(rows)
    with rows_path.open("a") as handle, torch.inference_mode():
        for index in range(len(rows), len(inputs), args.root_batch_size):
            batch = evaluate_roots(checkpoints, inputs[index:index+args.root_batch_size], index, args.batch_size)
            for row in batch:
                handle.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            handle.flush()
            rows.extend(batch)
            if len(rows)//100 != index//100 or len(rows) == len(inputs):
                elapsed = time.monotonic() - evaluation_start
                rate = (len(rows) - initial_count) / elapsed
                print(json.dumps(dict(completed=len(rows), total=len(inputs), roots_per_second=round(rate, 2),
                    remaining_seconds=round((len(inputs)-len(rows))/rate),
                    accuracy={n: {k: round(np.mean([r["models"][n][f"{k}_id"] == r["target_id"] for r in rows]), 5)
                                  for k in ("policy", "depth1")} for n in checkpoints})), flush=True)
    report = summarize(rows)
    report.update(config=config, complete_validation=args.limit == 10000,
                  elapsed_this_invocation_seconds=time.monotonic()-started, positions_identity=file_identity(rows_path),
                  caveat="Single Stockfish best-move agreement is a move-ranking diagnostic, not a playing-strength test or proof that distillation improves strength.")
    if args.limit == 10000:
        expected = {"P": 0.4337, "R1-mix": 0.4297}
        report["baseline_reproduction"] = {n: dict(expected=acc,
            measured=report["models"][n]["policy"]["accuracy"]["mean"],
            matches=abs(report["models"][n]["policy"]["accuracy"]["mean"]-acc) < 1e-12) for n, acc in expected.items()}
    write_json(output / "report.json", report)
    write_markdown_report(output, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
