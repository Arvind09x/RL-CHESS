"""Paired checks on immutable completed journals. Never writes optimizer checkpoints."""
import argparse
from itertools import batched
import json
from pathlib import Path

import torch

from chess_rl.runtime import configure
from chess_rl.search.ppo import replay_move
from chess_rl.search.prepared_ppo import prepare_move, replay_prepared
from chess_rl.selfplay_campaign import _sha256
from chess_rl.training.checkpoints import load_inference
from chess_rl.training.search_ppo import (batch_identity, game_samples, load_completed_game,
                                         shuffled_order, update_minibatch)
from chess_rl.training.vector_ppo import Preparation, vector_update
from scripts.benchmark_search_ppo_replay import ADAM, TOLERANCE, compare_gradients, compare_losses


def compare_replays(a, b, frozen):
    if a.root_visits != b.root_visits:
        raise ValueError("visit mismatch")
    for key in ("log_probs", "ratios"):
        torch.testing.assert_close(getattr(b, key), getattr(a, key), **TOLERANCE)
    deviation = float((b.ratios.detach() - 1).abs().max())
    if frozen and not deviation <= 1e-6:
        raise ValueError(f"frozen ratio deviation {deviation}")
    return deviation


def paired(checkpoint, games, device, microbatch, batch_size=128, workers=0, dense=False, recompute=False,
           *, reduce_sync=False, reuse_tables=False):
    samples = [s for game in games.values() for s in game_samples(game)]
    rows, = {s.collection_batch_size or 1 for s in samples}
    reference, candidate = [load_inference(checkpoint, device=device).model for _ in range(2)]
    adam, other = [torch.optim.Adam(m.parameters(), **ADAM) for m in (reference, candidate)]
    steps = []
    options = dict(leaf_batch_size=rows, pad_leaf_batches=True, activation_checkpointing=recompute)
    worst = 0.
    frozen_decisions = 0

    def check(sample, replay, frozen):
        nonlocal worst
        serial = replay_move(sample.trace, candidate, **options)
        prepared = replay_prepared(prepare_move(sample.trace), candidate, **options)
        for variant in (prepared, replay):
            deviation = compare_replays(serial, variant, frozen)
            if frozen:
                worst = max(worst, deviation)
        if frozen and not float((serial.ratios.detach() - 1).abs().max()) <= 1e-6:
            raise ValueError("serial replay failed frozen check")

    def checked_group(group):
        checks = [] if reduce_sync else None
        yield from replay_group(candidate, group, rows, recompute, checks=checks, reuse_tables=reuse_tables)
        if reduce_sync and not torch.stack(checks).all():
            raise ValueError("invalid policy or WDL during acceptance")

    with Preparation(workers=workers, prefetch=4, cache_bytes=(2048 if rows == 264 else 256) << 20, dense=dense) as cpu:
        from chess_rl.training.vector_ppo import replay_group
        for group in batched(cpu.ordered(samples), microbatch):
            for sample, replay, _ in checked_group(group):
                check(sample, replay, True)
                frozen_decisions += replay.ratios.numel()
                del replay
        for epoch in range(2):
            order = shuffled_order(batch_identity(games), len(samples), 2303, epoch, batch_size)
            for indices in batched(order.order, batch_size):
                batch = [samples[i] for i in indices]
                opts = dict(clip_epsilon=.2, value_weight=1., leaf_batch_size=rows,
                            check_behavior=not steps, activation_checkpointing=recompute)
                grads = {}

                def capture(*_):
                    grads.update({n: p.grad.detach() for n, p in reference.named_parameters()})

                def check_before_step(*_):
                    actual = {n: p.grad.detach() for n, p in candidate.named_parameters()}
                    steps.append(compare_gradients(grads, actual) | dict(epoch=epoch, moves=len(batch)))

                with adam.register_step_pre_hook(capture):
                    expected = update_minibatch(reference, adam, batch, **opts, timing={},
                                                 prepared=[prepare_move(s.trace) for s in batch])
                with other.register_step_pre_hook(check_before_step):
                    actual = vector_update(candidate, other, batch, **opts, timing={}, preparation=cpu,
                                           microbatch=microbatch, reduce_sync=reduce_sync,
                                           reuse_tables=reuse_tables,
                                           observe=(lambda s, r: check(s, r, not steps))
                                           if reduce_sync or reuse_tables else None)
                compare_losses(expected, actual)
                for field in ("decisions", "moves", "terms_changed", "ratios_outside"):
                    if actual[field] != expected[field]:
                        raise ValueError(f"mismatch in {field}")
                if (len(other.state) != len(grads)
                        or any(v["step"].item() != len(steps) for v in other.state.values())):
                    raise ValueError("Adam state or step mismatch")
                steps[-1].update(metrics=actual)
                torch.testing.assert_close(candidate.state_dict(), reference.state_dict(), **TOLERANCE)
                torch.testing.assert_close(other.state_dict(), adam.state_dict(), **TOLERANCE)
                for group in batched(cpu.ordered(batch), microbatch):
                    for sample, replay, _ in checked_group(group):
                        check(sample, replay, False)
                        del replay
    return dict(microbatch=microbatch, rows=rows, frozen_decisions=frozen_decisions,
                reduce_sync=reduce_sync, reuse_tables=reuse_tables,
                max_frozen_error=worst, steps=steps, cache_peak=cpu.peak)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/p-1m/step-090000.pt"))
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--microbatch", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--focus", choices=("sync", "tables", "both"),
                        help="audit a sealed light input and check the compressed-4 candidate")
    parser.add_argument("--real", action="store_true", help="48 sealed standard starts for --focus")
    parser.add_argument("--collector", choices=("current", "scaled"), default="current")
    args = parser.parse_args()
    configure(args.device)
    from chess_rl.training.ppo2_gate import check_operations
    check_operations(args.device)
    if args.focus:
        from scripts.ppo2_light_inputs import P, load_focus, verify_files
        from chess_rl.evaluation.matches import digest
        if (args.dense or args.recompute or args.microbatch != 4 or args.batch_size != 128
                or args.checkpoint.resolve() != P.resolve()):
            parser.error("--focus requires P, --microbatch 4, batch 128, compressed retained replay")
        manifest, games, spec, source = load_focus(args.folder, args.device, args.real, args.collector)
        try:
            result = paired(P, games, args.device, 4, workers=args.workers,
                            reduce_sync=args.focus in ("sync", "both"), reuse_tables=args.focus in ("tables", "both"))
        finally:
            verify_files(args.folder, manifest, replay_source=source)
        result.update(input_sha256=digest(manifest), collection_source=spec["source"], replay_source=source)
        print(json.dumps(result, indent=2))
        return
    sha = _sha256(args.checkpoint)
    ident = load_inference(args.checkpoint).checkpoint_id
    games = {p.name: load_completed_game(p, sha, ident) for p in sorted(args.folder.glob("game-*"))}
    result = paired(args.checkpoint, games, args.device, args.microbatch, args.batch_size,
                    args.workers, args.dense, args.recompute)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
