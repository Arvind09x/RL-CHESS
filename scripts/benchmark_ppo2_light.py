"""Collect once or benchmark sampled PPO-2 updates. Default is a read-only CPU plan."""
import argparse
import json
import math
from pathlib import Path

from chess_rl.runtime import configure
from chess_rl.training.ppo2_collection import compare_games
from scripts.ppo2_light_inputs import collect, load, load_focus, read, specification
from scripts.ppo2_light_screen import screen
from scripts.ppo2_light_report import report
from scripts.ppo2_light_trials import FOCUS, SCREEN


def plan(args):
    repeats = args.repeats
    moves = 128 if args.real else args.fixture_moves
    if args.stage == "report":
        return dict(input=str(args.input), output=str(args.output), new_games=0, updates=0)
    if args.stage == "focus":
        return dict(device=args.device, input=str(args.input), output=str(args.output),
                    sample_moves=moves, new_games=0, variants=[v.label for v in FOCUS],
                    serial_updates=2, verification_updates=8, clean_updates=8 + 4 * repeats,
                    paired_repeats=repeats, separate_profile_updates=2 if args.device == "cuda:0" else 0, diagnostic_rows=[16, 32, 48, 64])
    return dict(device=args.device, input=str(args.input), output=str(args.output),
                collector=args.collector, rows=16, games=48 if args.real else 2,
                starts="standard" if args.real else "endgames",
                new_games=0 if args.stage != "collect" or args.reuse else "only missing games and moves",
                sample_moves=moves, screen=[v.label for v in SCREEN] + ["dense at fastest passing size"],
                workers=args.workers, prefetch=args.prefetch, cache_mib=args.cache_mib, repeats=repeats,
                fresh_successful_screen=dict(serial_reference_updates=2, verification_passes=14,
                                             warmups="7 two-pass verifications, no extra warmups",
                                             timed_updates=14 + 4 * repeats, total_updates=30 + 4 * repeats),
                scope="Fresh passing run. Failures and saved trials skip work. Rebuild serial once if needed.",
                estimated_journal_mib="~500 at 4992 moves x 100 KiB" if args.real else "~0.6",
                estimated_results_mib="~1 plus 0.05 per pair, no checkpoints")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", nargs="?", choices=("plan", "collect", "compare", "replay", "focus", "report"), default="plan")
    p.add_argument("--input", type=Path, default=Path("runs/benchmarks/light-input"))
    p.add_argument("--other", type=Path, help="opposite schedule's sealed input for compare")
    p.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    p.add_argument("--real", action="store_true", help="standard starts, 48 games, only collect can create them")
    p.add_argument("--collector", choices=("current", "scaled"), default="current")
    p.add_argument("--output", type=Path, default=Path("runs/benchmarks/light-results"))
    p.add_argument("--fixture-moves", type=int, default=6, choices=range(1, 7))
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--prefetch", type=int, default=4)
    p.add_argument("--cache-mib", type=int, default=2048)
    p.add_argument("--hourly-rate", type=float)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--reuse", action="store_true")
    args = p.parse_args()
    if (args.resume or args.reuse) and args.stage != "collect":
        p.error("--resume and --reuse apply only to collect")
    if min(args.workers, args.cache_mib, args.prefetch - 1, args.repeats - 1) < 0:
        p.error("workers/cache must be nonnegative and prefetch/repeats positive")
    if args.hourly_rate is not None and (not math.isfinite(args.hourly_rate) or args.hourly_rate < 0):
        p.error("invalid hourly rate")
    saved = {}
    if args.stage == "report":
        saved = read(args.output / "screen.json")
        args.fixture_moves = len(saved["sample"]["selected"])
        args.repeats = saved["repeats"]
        args.workers, args.prefetch = saved["limits"]["workers"], saved["limits"]["prefetch"]
        args.cache_mib = saved["limits"]["cache_bytes"] >> 20
    print(json.dumps(plan(args), indent=2), flush=True)
    if args.stage == "plan":
        return
    configure(args.device)
    focus = args.stage == "focus" or (args.stage == "report" and "replay_source" in saved)
    if focus:
        manifest, games, spec, replay_source = load_focus(args.input, args.device, args.real, args.collector)
    else:
        spec = specification(args.device, args.real, args.collector)
    if args.stage == "collect":
        result = collect(args.input, spec, resume=args.resume, reuse=args.reuse)
        print(json.dumps({k: v for k, v in result.items() if k not in ("files", "games")}, indent=2))
    elif args.stage in ("replay", "focus", "report"):
        if not focus:
            manifest, games = load(args.input, spec)
        limits = dict(workers=args.workers, prefetch=args.prefetch, cache_bytes=args.cache_mib << 20)
        config, records, best = screen(args.input, args.output, manifest, games, spec, limits=limits,
                                       repeats=args.repeats, moves=args.fixture_moves,
                                       report_only=args.stage == "report",
                                       replay_source=replay_source if focus else None)
        if args.stage == "focus":
            from scripts.ppo2_light_profile import diagnostics
            try:
                diagnostics(args.input, args.output, manifest, games, spec, config, records)
            finally:
                valid = report(args.input, args.output, manifest, config, records, best, args.hourly_rate)
        else:
            valid = report(args.input, args.output, manifest, config, records, best, args.hourly_rate)
        if not valid:
            raise SystemExit("Invalid paired comparison. Inspect the report and failed trials.")
    elif args.stage == "compare":
        if not args.other:
            p.error("compare requires --other")
        opposite = "scaled" if args.collector == "current" else "current"
        a, first = load(args.input, spec)
        b, second = load(args.other, specification(args.device, args.real, opposite))
        compare_games(first, second)
        print("All traces matched", [(m["collector"], m["collection_seconds"]) for m in (a, b)])


if __name__ == "__main__":
    main()
