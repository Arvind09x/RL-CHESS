"""Run or resume PPO-3 from P, using the two-pass PPO-2 production preset."""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=int, choices=range(1, 11), required=True,
                        help="cumulative target, including already completed rollouts")
    args = parser.parse_args()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    from chess_rl.runtime import configure
    from chess_rl.training.ppo2_run import PPO3Options, run

    root = Path(__file__).resolve().parents[1]
    opts = PPO3Options()
    configure(opts.device)
    print(run(root / "runs/train/ppo3-search-only", root / "artifacts/p-1m/step-090000.pt",
              opts, args.rollouts))


if __name__ == "__main__":
    main()
