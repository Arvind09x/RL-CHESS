"""Collect once or benchmark sampled PPO-2 updates. Default is a read-only CPU plan."""
import argparse
import json
from pathlib import Path

from chess_rl.runtime import configure
from chess_rl.training.ppo2_collection import compare_games
from scripts.ppo2_light_inputs import collect, load, specification


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", nargs="?", choices=("plan", "collect", "compare"), default="plan")
    p.add_argument("--input", type=Path, default=Path("runs/benchmarks/light-input"))
    p.add_argument("--other", type=Path, help="opposite schedule's sealed input for compare")
    p.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    p.add_argument("--real", action="store_true", help="standard starts, 48 games, only collect can create them")
    p.add_argument("--collector", choices=("current", "scaled"), default="current")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--reuse", action="store_true")
    args = p.parse_args()
    if (args.resume or args.reuse) and args.stage != "collect":
        p.error("--resume and --reuse apply only to collect")
    if args.stage == "plan":
        print(args.device, args.input, args.collector, "48 standard starts" if args.real else "2 endgames")
        return
    configure(args.device)
    spec = specification(args.device, args.real, args.collector)
    if args.stage == "collect":
        result = collect(args.input, spec, resume=args.resume, reuse=args.reuse)
        print(json.dumps({k: v for k, v in result.items() if k not in ("files", "games")}, indent=2))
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
