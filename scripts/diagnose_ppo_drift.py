"""Measure within-rollout drift from saved Search-PPO JSON logs, without loading models."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


DEFAULT_RUN = Path("runs/train/ppo-1-beta020-tau30")


def digest(value):
    # Match chess_rl.evaluation.matches.digest without importing the chess/ML stack.
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def read(path):
    record = json.loads(path.read_bytes())
    if set(record) != {"content", "sha256"} or digest(record["content"]) != record["sha256"]:
        raise ValueError(f"{path}: checksum mismatch")
    return record["content"]


def load_training(directory):
    training = read(directory / "training.json")
    targets = read(directory / "targets.json")
    if (training["schema"] != "search-ppo-pooled-update-v1" or training["passes"] != 2
            or not targets or training["targets_sha256"] != digest(targets)
            or [(t["game_id"], t["ply"]) for t in targets] != [
                (g["game_id"], i) for g in training["games"] for i in range(g["plies"])]):
        raise ValueError(f"{directory}: expected matching two-pass pooled training records")
    batch = training["settings"]["batch_size"]
    if type(batch) is not int or batch <= 0:
        raise ValueError(f"{directory}: invalid batch size")
    steps = math.ceil(len(targets) / batch)
    rows = []
    for p in range(2):
        seen = []
        for i in range(steps):
            step = len(rows) + 1
            path = directory / f"update-{step:06d}.json"
            row = read(path)
            if (row["step"] != step or row["pass_index"] != p
                    or row["moves"] != min(batch, len(targets) - i * batch)
                    or len(row["move_indices"]) != row["moves"]
                    or row["decisions"] <= 0
                    or not 0 <= row["terms_changed"] <= row["ratios_outside"] <= row["decisions"]
                    or row["sum_abs_ratio_deviation"] < 0):
                raise ValueError(f"{path}: inconsistent PPO minibatch")
            seen.extend(row["move_indices"])
            rows.append(row)
        if sorted(seen) != list(range(len(targets))):
            raise ValueError(f"{directory}: incomplete move coverage in pass {p + 1}")
    if len(list(directory.glob("update-*.json"))) != len(rows):
        raise ValueError(f"{directory}: unexpected extra update logs")
    if rows[0]["max_abs_ratio_deviation"] > 1e-6:
        raise ValueError(f"{directory}: first minibatch fails frozen-policy ratio check")
    return training, [t["advantage"] for t in targets], rows


def summarize(rows):
    decisions = sum(r["decisions"] for r in rows)
    moves = sum(r["moves"] for r in rows)
    return dict(
        updates=len(rows), moves=moves, decisions=decisions,
        mean_abs_ratio_deviation=sum(r["sum_abs_ratio_deviation"] for r in rows) / decisions,
        outside_fraction=sum(r["ratios_outside"] for r in rows) / decisions,
        changed_fraction=sum(r["terms_changed"] for r in rows) / decisions,
        min_ratio=min(r["min_ratio"] for r in rows), max_ratio=max(r["max_ratio"] for r in rows),
        outcome_loss=sum(r["outcome_loss"] * r["moves"] for r in rows) / moves,
        ppo_loss=sum(r["ppo_loss"] * r["moves"] for r in rows) / moves,
    )


def profile(batches):
    # Bin each rollout separately before pooling, even when game lengths differ.
    result = []
    for p in range(2):
        groups = [[r for r in rows if r["pass_index"] == p] for rows in batches]
        quarters = []
        for q in range(4):
            part = [r for group in groups for r in group[q * len(group) // 4:(q + 1) * len(group) // 4]]
            quarters.append(summarize(part) if part else None)
        result.append(dict(**summarize([r for group in groups for r in group]), quarters=quarters))
    return result


def advantages(values):
    return dict(mean=statistics.fmean(values), sd=statistics.pstdev(values),
                mean_abs=statistics.fmean(map(abs, values)), min=min(values), max=max(values))


def diagnose(root, count):
    if count < 1:
        raise ValueError("expected at least one rollout")
    run = read(root / "rollouts.json")
    if run["schema"] != "search-ppo-rollouts-v1":
        raise ValueError(f"{root}: expected a Search-PPO rollout manifest")
    source = run["initial_sha256"]
    updates = games = 0
    batches, values, rollouts = [], [], []
    for number in range(1, count + 1):
        folder = root / f"rollout-{number:04d}"
        done = read(folder / "trained.json")
        training, adv, rows = load_training(folder / "training")
        if (source != done["collection_sha256"] or source != training["source_sha256"]
                or training["settings"] != run["settings"]
                or training.get("prior_optimizer_steps", 0) != updates
                or len(training["games"]) != run["games_per_rollout"]
                or done["checkpoint"] != f"update-{len(rows):06d}.pt"):
            raise ValueError(f"{folder}: inconsistent settings or checkpoint lineage")
        source = done["sha256"]
        updates += len(rows)
        games += len(training["games"])
        values.extend(adv)
        batches.append(rows)
        rollouts.append(dict(rollout=number, cumulative_updates=updates, moves=len(adv),
                             first_max_error=rows[0]["max_abs_ratio_deviation"],
                             advantages=advantages(adv), passes=profile([rows])))
    return dict(run=run, games=games, moves=len(values), updates=updates, advantages=advantages(values),
                passes=profile(batches), rollouts=rollouts)


def display(report):
    run = report["run"]
    settings = run["settings"]
    eps = settings["clip_epsilon"]
    print(f"{len(report['rollouts'])} rollouts, {report['games']} games, {report['moves']} fresh plies, "
          f"{report['updates']} optimizer steps")
    print(f"beta={run['beta']}  batch={settings['batch_size']}  lr={settings['learning_rate']}  "
          f"ratio band=[{1-eps:g}, {1+eps:g}]")
    print(f"Worst frozen first-batch |r-1| = {max(r['first_max_error'] for r in report['rollouts']):.3g}")
    print("Fixed advantages (each ply once)", "  ".join(f"{k}={v:.4f}" for k, v in report["advantages"].items()))
    print("\nPooled by pass and quarter of updates within each pass")
    print("Period    steps   mean|r-1|  outside  changed   WDL loss  PPO loss")
    for p, full in enumerate(report["passes"], 1):
        for q, row in enumerate([full] + full["quarters"]):
            if row:
                name = f"  Q{q}" if q else f"Pass {p}"
                print(f"{name:<8} {row['updates']:6d}   {row['mean_abs_ratio_deviation']:9.4f} "
                      f"{row['outside_fraction']:8.2%} {row['changed_fraction']:8.2%} "
                      f"{row['outcome_loss']:10.4f} {row['ppo_loss']:9.4f}")
    print("\nEach pair shows pass 1 / pass 2. Outside counts ratios beyond the band.")
    print("Changed counts decisions where clipping changed the objective.")
    print("  #   plies  steps    mean|r-1|       outside        changed        WDL loss     adv mean     SD")
    for row in report["rollouts"]:
        a, b = row["passes"]
        adv = row["advantages"]
        pairs = [f"{a[key]:6{fmt}}/{b[key]:6{fmt}}" for key, fmt in (
            ("mean_abs_ratio_deviation", ".3f"), ("outside_fraction", ".1%"),
            ("changed_fraction", ".1%"), ("outcome_loss", ".3f"))]
        print(f"{row['rollout']:3} {row['moves']:7} {a['updates']+b['updates']:6}  "
              f"{'  '.join(pairs)} {adv['mean']:10.3f} {adv['sd']:7.3f}")
    first_pass = [r["passes"][0]["quarters"] for r in report["rollouts"]]
    comparable = [q for q in first_pass if q[0] and q[3]]
    if comparable:
        rising = sum(q[3]["changed_fraction"] > q[0]["changed_fraction"] for q in comparable)
        print(f"Clipping changed more terms in Q4 than Q1 (by fraction) in {rising}/{len(comparable)} first passes")
    for key in ("mean_abs_ratio_deviation", "outside_fraction", "changed_fraction", "outcome_loss"):
        increases = sum(r["passes"][1][key] > r["passes"][0][key] for r in report["rollouts"])
        print(f"Pass 2 higher in {increases}/{len(report['rollouts'])} rollouts for {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--rollouts", type=int, default=20, help="require complete rollouts 1 through N")
    parser.add_argument("--output", type=Path, help="also save JSON to a new file")
    args = parser.parse_args()
    try:
        report = diagnose(args.directory, args.rollouts)
        if args.output:
            with args.output.open("x") as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
                stream.write("\n")
            print(f"Saved {args.output}")
        display(report)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
