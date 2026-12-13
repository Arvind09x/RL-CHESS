"""Run a bounded fixture or cumulative PPO-2 rollouts in an isolated directory."""
import argparse
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", required=True, type=Path)
    p.add_argument("--purpose", choices=("fixture", "benchmark", "production"), default="fixture")
    p.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    p.add_argument("--checkpoint", type=Path, default=Path("artifacts/p-1m/step-090000.pt"))
    p.add_argument("--rollouts", type=int, default=1, help="cumulative count including inherited rollouts")
    p.add_argument("--collector", choices=("current", "scaled"), default="current")
    p.add_argument("--trainer", choices=("prepared", "vectorized"), default="prepared")
    p.add_argument("--collection-workers", type=int)
    p.add_argument("--slots", type=int)
    p.add_argument("--active-games", type=int)
    p.add_argument("--rows", "--dispatch-rows", type=int, choices=(16, 32, 48))
    p.add_argument("--network-rows", type=int, choices=(16, 32, 48, 264),
                   help="fixed rows for both inference and replay, defaults to dispatch size")
    p.add_argument("--reduce-sync", action="store_true")
    p.add_argument("--reuse-tables", action="store_true")
    p.add_argument("--microbatch", type=int, default=1)
    p.add_argument("--prepare-workers", type=int, default=2)
    p.add_argument("--prefetch", type=int, default=4)
    p.add_argument("--cache-mib", type=int, default=2048)
    p.add_argument("--cache", choices=("compressed", "dense"), default="compressed")
    p.add_argument("--recompute", action="store_true")
    p.add_argument("--fork-from", type=Path)
    p.add_argument("--through", type=int, default=0)
    args = p.parse_args()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    from chess_rl.runtime import configure
    from chess_rl.training.ppo2_run import Options, Schedule, run
    options = dict(workers=args.collection_workers, slots=args.slots, active=args.active_games,
                   rows=args.rows, network_rows=args.network_rows)
    overrides = {k: v for k, v in options.items() if v is not None}
    if args.collector == "current" and overrides:
        p.error("collection overrides require --collector scaled")
    schedule = Schedule(**overrides) if args.collector == "scaled" else None
    opts = Options(device=args.device, purpose=args.purpose, schedule=schedule, trainer=args.trainer,
                   microbatch=args.microbatch, workers=args.prepare_workers, prefetch=args.prefetch,
                   cache_mib=args.cache_mib, dense=args.cache == "dense", recompute=args.recompute,
                   reduce_sync=args.reduce_sync, reuse_tables=args.reuse_tables)
    configure(args.device)
    print(run(args.directory, args.checkpoint, opts, args.rollouts, fork_from=args.fork_from, through=args.through))


if __name__ == "__main__":
    main()
