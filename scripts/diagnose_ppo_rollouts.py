"""Play PPO rollouts 5 and 10 on the first 16 opening pairs from the completed P-vs-20 match."""
import json
from pathlib import Path

from chess_rl.evaluation import match_campaign as M
from chess_rl.evaluation.pilot import atomic_json

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = "ppo-P-vs-rollout-0020-beta0.2"
PAIRS = 16


def freeze_early_plan(root, matches, reference, number, openings):
    p, candidate, boundary = M.ppo_match_checkpoints(root, number)
    settings = M.SearchSettings.from_dict(reference["settings"])
    left, right = reference["players"]
    if left["sha256"] != p["sha256"]:
        raise ValueError("P differs from the rollout-20 opponent")
    player = M.search_player(candidate, root, settings)
    right = dict(right, **candidate, metadata=M.snapshot(player.metadata()))
    plan = dict(reference)
    del plan["sha256"]
    plan.update(match_id=f"ppo-P-vs-{candidate['name']}-beta0.2-first{len(openings)}",
                reference_plan_sha256=reference["sha256"], created_utc=M._now(),
                seed_match_id=reference.get("seed_match_id", reference["match_id"]),
                seed_algorithm="sha256(seed_match_id,seed,opening_id,leg)-v1",
                openings=openings, opening_ids=[o["opening_id"] for o in openings],
                planned_pairs=len(openings), planned_games=2 * len(openings), players=[left, right],
                score_player_id=candidate["name"], trained_record=boundary, sources=M.source_hashes(root))
    plan["sources"]["scripts/diagnose_ppo_rollouts.py"] = M.sha_file(root / "scripts/diagnose_ppo_rollouts.py")
    plan["schedule"] = list(M.jobs(plan))
    directory = matches / plan["match_id"]
    path = directory / "plan.json"
    if path.exists():
        saved = M.load_plan(directory, root)
        if saved != M.sealed(dict(plan, created_utc=saved["created_utc"])):
            raise ValueError(f"{path} differs from the requested diagnostic")
    else:
        M.publish_once(path, M.sealed(plan))
    return directory


def subset_results(directory, plan, openings):
    ids = [f"{o['opening_id']}:leg{leg}" for o in openings for leg in (0, 1)]
    values = M.read_results(directory / "results.sqlite3", plan, game_ids=ids)
    if set(values) != set(ids):
        raise ValueError(f"{directory}: missing games for the fixed diagnostic subset")
    # Drop search traces before reading the next checkpoint's games.
    fields = ("opening", "pair_id", "leg", "players", "status", "outcome", "winner")
    return [{k: values[i]["record"][k] for k in fields} for i in ids]


def diagnose(root, matches, reference_name=REFERENCE, pairs=PAIRS):
    reference_dir = matches / reference_name
    reference = M.load_plan(reference_dir, root, check_sources=False)
    if (reference["kind"] != "ppo" or reference["split"] != "validation"
            or reference["score_player_id"] != "rollout-0020" or reference["settings"]["beta"] != .20):
        raise ValueError("expected the stochastic PPO rollout-20 validation plan")
    M.verify_inputs(reference, root, matches)
    openings = reference["openings"][:pairs]
    if len(openings) != pairs:
        raise ValueError("too few frozen validation openings")
    results = {"rollout-0020": subset_results(reference_dir, reference, openings)}
    directories = [freeze_early_plan(root, matches, reference, n, openings) for n in (5, 10)]
    for directory in directories:
        M.run(directory, root)
        plan = M.load_plan(directory, root)
        results[plan["score_player_id"]] = subset_results(directory, plan, openings)

    stats = reference["statistics"]
    common = M.common_pairs(results.values())
    rows = {}
    for name, games in sorted(results.items()):
        summary = M.summarize(games, name, seed=stats["seed"], bootstrap_samples=stats["samples"])
        paired = M.restricted_score(games, name, common, stats)
        interval = paired["paired_uncertainty"] if paired else None
        rows[name] = dict(wdl=summary["completed_game_wdl"], status_counts=summary["status_counts"],
                          complete_pairs=summary["complete_pairs"],
                          common_pair_score=paired["complete_pair_score"] if paired else None,
                          paired_95pct_interval=interval["interval"] if interval else None)
    report = dict(reference_match=reference_name, reference_plan_sha256=reference["sha256"],
                  opening_ids=[o["opening_id"] for o in openings],
                  common_complete_openings=sorted(common), results=rows)
    output = matches / "ppo-rollouts-5-10-20-comparison.json"
    atomic_json(output, report)
    print(json.dumps(report, indent=2))
    print(f"Saved {output}", flush=True)
    return report


if __name__ == "__main__":
    diagnose(ROOT, ROOT / "runs/matches")
