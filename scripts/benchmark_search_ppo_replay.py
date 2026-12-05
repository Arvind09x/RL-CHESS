"""Compare activation checkpointing on the first saved 3A PPO minibatch."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from chess_rl.evaluation.matches import digest
from chess_rl.runtime import configure
from chess_rl.search.ppo import MoveTrace, replay_move
from chess_rl.selfplay import _read
from chess_rl.training.checkpoints import cuda_runtime_config, load_inference
from chess_rl.training.search_ppo import MoveSample, update_minibatch

R1_SHA = "32045b10679e0b98a5a1dbbc08d05024b695c2efc0df16d565a3df13ffc3fbf2"
# Pins each pool index, full target row and move-record digest in update order.
BATCH_SHA = "6789e3454d09488106c0dfc7b86703fad50ddcbcaa0cc57672f1561f3c5b78df"
DECISIONS = 4958
VARIANTS = ("recompute", "retain")
UPDATE = dict(leaf_batch_size=8, clip_epsilon=0.2, value_weight=1.0)
ADAM = dict(lr=1e-5, foreach=False, fused=False)
TOLERANCE = dict(atol=1e-6, rtol=1e-5)
LOSSES = ("ppo_loss", "outcome_loss")


def load_samples(run):
    pooled = run / "pooled-update"
    first = _read(pooled / "update-000001.json")
    targets = _read(pooled / "targets.json")
    samples, rows, files = [], [], []
    for index in first["move_indices"]:
        target = targets[index]
        path = Path("batch-01") / target["game_id"] / f"move-{target['ply']:04d}.json"
        record = _read(run / path)
        trace = MoveTrace.from_dict(record)
        trace.validate_budget()
        rows.append([index, target, digest(record)])
        samples.append(MoveSample(trace, target["white"], target["advantage"], target["outcome_class"]))
        files.append(str(path))
    if digest(rows) != BATCH_SHA:
        raise ValueError("ordered moves or targets differ from the original 3A first minibatch")
    return samples, dict(move_indices=first["move_indices"], trace_files=files, ordered_samples_sha256=BATCH_SHA)


def check_cpu(checkpoint, samples):
    model = load_inference(checkpoint).model
    total, worst = 0, 0.
    for position, sample in enumerate(samples, start=1):
        replay = replay_move(sample.trace, model, leaf_batch_size=1)
        deviation = (replay.ratios.detach() - 1).abs()
        error = deviation.max().item()
        if not error <= 1e-6 or replay.root_visits != sample.trace.root_visits:
            raise ValueError(f"single-position replay failed for move {position}: max ratio error {error}")
        total += deviation.numel()
        worst = max(error, worst)
        del replay
    if total != DECISIONS:
        raise ValueError(f"expected {DECISIONS} decisions, got {total}")
    return dict(decisions=total, max_abs_ratio_deviation=worst, atol=1e-6,
                leaf_batch_size=1, root_visit_vectors_matched=len(samples))


def run_update(checkpoint, samples, device, variant, *, warmup):
    # Each invocation matches the initial pooled update, including Adam's lazy moment allocation.
    model = load_inference(checkpoint, device=device).model
    optimizer = torch.optim.Adam(model.parameters(), **ADAM)
    gradients = {}
    if warmup:
        # Keep the accumulated gradients through zero_grad. Copy them only after the update.
        def capture(opt, args, kwargs):
            gradients.update((name, p.grad.detach()) for name, p in model.named_parameters())

        optimizer.register_step_pre_hook(capture)

    gc.collect()
    cuda = device == "cuda:0"
    timing = {}
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    metrics = update_minibatch(model, optimizer, samples, activation_checkpointing=variant == "recompute",
                               timing=timing, **UPDATE)
    if cuda:
        torch.cuda.synchronize(device)
    timing["update_seconds"] = perf_counter() - started
    if cuda:
        timing["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    if metrics["moves"] != 16 or metrics["decisions"] != DECISIONS:
        raise ValueError("incomplete benchmark update")
    losses = {key: metrics[key] for key in LOSSES}
    return timing | losses, {name: grad.cpu() for name, grad in gradients.items()}


def compare_gradients(reference, actual):
    if not reference or reference.keys() != actual.keys():
        raise ValueError("parameter gradient set mismatch")
    maximum = 0.
    for name, expected in reference.items():
        grad = actual[name]
        torch.testing.assert_close(grad, expected, **TOLERANCE, msg=lambda message: f"{name}: {message}")
        maximum = max(maximum, (grad - expected).abs().max().item())
    return dict(parameter_tensors=len(reference), max_abs_gradient_difference=maximum)


def compare_losses(reference, actual):
    for key in LOSSES:
        torch.testing.assert_close(actual[key], reference[key], **TOLERANCE,
                                   msg=lambda message: f"{key}: {message}")


def save(output, filename, data):
    (output / filename).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/train/r1-mix/update-002303.pt"))
    parser.add_argument("--run", type=Path, default=Path("runs/train/search-ppo-m3a"))
    parser.add_argument("--output", type=Path, required=True, help="new results directory")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), required=True)
    parser.add_argument("--repeats", type=int, default=1, help="measured pairs after one warmup per variant")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    configure(args.device, threads=1)
    with args.checkpoint.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != R1_SHA:
            raise ValueError("expected the original R1-mix update-002303 checkpoint")
    samples, manifest = load_samples(args.run)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest.update(source_sha256=R1_SHA, device=args.device, torch_version=torch.__version__,
                    model_dtype=str(next(load_inference(args.checkpoint).model.parameters()).dtype),
                    torch_threads=torch.get_num_threads(), optimizer="Adam", optimizer_settings=ADAM,
                    initial_adam_state="empty", update_settings=UPDATE, repeats=args.repeats,
                    tolerance=TOLERANCE, warmup_minibatches_per_variant=1)
    if args.device == "cuda:0":
        manifest["cuda_runtime"] = cuda_runtime_config()
    save(args.output, "inputs.json", manifest)
    if args.device == "cpu":
        check = check_cpu(args.checkpoint, samples)
        save(args.output, "cpu-parity.json", check)
        print("Single-position CPU check", check, flush=True)

    warmups, gradients = {}, {}
    for variant in VARIANTS:
        print(f"Warming up {variant}", flush=True)
        warmups[variant], gradients[variant] = run_update(args.checkpoint, samples, args.device, variant,
                                                           warmup=True)
    compare_losses(warmups["recompute"], warmups["retain"])
    parity = compare_gradients(gradients["recompute"], gradients["retain"])
    del gradients
    save(args.output, "warmup-parity.json", parity | dict(losses={
        variant: {key: warmups[variant][key] for key in LOSSES} for variant in VARIANTS}))

    pairs = []
    for i in range(args.repeats):
        pair = {}
        order = VARIANTS if i % 2 == 0 else VARIANTS[::-1]
        for variant in order:
            print(f"Measuring pair {i + 1}, {variant}", flush=True)
            pair[variant], _ = run_update(args.checkpoint, samples, args.device, variant, warmup=False)
        compare_losses(pair["recompute"], pair["retain"])
        save(args.output, f"pair-{i + 1:03d}.json", pair)
        pairs.append(pair)
    fields = [key for key in pairs[0]["recompute"] if key not in LOSSES]
    medians = {v: {k: median(p[v][k] for p in pairs) for k in fields} for v in VARIANTS}
    delta = {k: medians["retain"][k] - medians["recompute"][k] for k in fields}
    summary = dict(median=medians, retain_minus_recompute=delta, **parity)
    save(args.output, "comparison.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
