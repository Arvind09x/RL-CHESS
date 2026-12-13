"""Bounded serial oracle, instrumented warmup and strict comparison of both optimizer steps."""
from contextlib import nullcontext
from functools import partial
import sys

import torch

from chess_rl.search.ppo import replay_move
from chess_rl.search.prepared_ppo import prepare_move
from chess_rl.training.ppo2_gate import check_operations
from chess_rl.training.ppo2_update import update_owner
from chess_rl.training.search_ppo import RATIO_ATOL, update_minibatch
from scripts.benchmark_search_ppo_replay import TOLERANCE, compare_gradients, compare_losses
from scripts.ppo2_baseline import P
from scripts.ppo2_light_trials import BASE, fresh, options, sync_time


def snapshot(value):
    if torch.is_tensor(value):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {k: snapshot(v) for k, v in value.items()}
    if isinstance(value, list):
        return [snapshot(v) for v in value]
    return value


def check_metrics(expected, actual):
    compare_losses(expected, actual)
    for key in ("decisions", "moves", "terms_changed", "ratios_outside"):
        if actual[key] != expected[key]:
            raise ValueError(f"mismatch in {key}: {actual[key]} vs {expected[key]}")


def check_replay(sample, replay, frozen):
    count = sum(len(t.choices) for t in sample.trace.traversals)
    if replay.root_visits != sample.trace.root_visits or replay.ratios.numel() != count:
        raise ValueError(f"root visits or decision count mismatch at {sample.trace.seed}")
    error = (replay.ratios.detach() - 1).abs().max().item()
    if frozen and not error <= RATIO_ATOL:
        raise ValueError(f"frozen ratio error {error} at {sample.trace.seed}")
    return snapshot([replay.log_probs, replay.ratios])


def verify(batches, device, limits, variant=None, reference=None, *, checkpoint=P, capture=None):
    """Build one CPU-resident serial oracle per session. The candidate run also warms the kernels."""
    serial = variant is None
    if not serial and variant != BASE:
        check_operations(device)
    model, optimizer = fresh(device, checkpoint)
    clock = partial(sync_time, device)
    if serial:
        owner = nullcontext(update_minibatch)
    else:
        trainer = "prepared" if variant == BASE else "vectorized"
        owner = update_owner(trainer, variant.size, dense=variant.cache == "dense", **limits)
    cache, steps = {}, []
    with owner as update:
        for epoch, batch in enumerate(batches):
            opts = options(epoch, batch[0].collection_batch_size)
            profile = opts["timing"]
            decisions, grads = [], {}
            if variant == BASE:
                for sample in batch:
                    if id(sample) not in cache:
                        cache[id(sample)] = prepare_move(sample.trace)
                opts["prepared"] = [cache[id(s)] for s in batch]
                # Payload estimate excludes shared source traces and Python container overhead.
                profile["payload_bytes"] = sum(
                    len(p.features) + len(p.counts) + p.old.nbytes + sum(a.nbytes for a in p.legal_ids)
                    + sum(sys.getsizeof(d) for path in p.paths for d in path) for p in cache.values())
            elif not serial:
                opts.update(variant.flags(), profile_clock=clock)

            def observe(sample, replay):
                if batch[len(decisions)] is not sample:
                    raise ValueError("sample order changed")
                decisions.append(check_replay(sample, replay, epoch == 0))

            def before(*_):
                grads.update({name: snapshot(p.grad) for name, p in model.named_parameters()})
                profile["start"] = clock()

            def after(*_):
                profile["adam_seconds"] = clock() - profile.pop("start")

            # Roundoff in the first update can change weights. In that case regenerate
            # the conditional oracle at the candidate's exact weights before timing.
            if not serial:
                expected = reference[epoch]
                same = not epoch or all(torch.equal(v.cpu(), reference[0]["parameters"][k])
                                        for k, v in model.state_dict().items())
                ordered = expected["ordered"] if same else [
                    check_replay(s, replay_move(s.trace, model, leaf_batch_size=s.collection_batch_size, pad_leaf_batches=True,
                                                activation_checkpointing=False), False) for s in batch]
            with optimizer.register_step_pre_hook(before), optimizer.register_step_post_hook(after):
                metrics = update(model, optimizer, batch, observe=observe, **opts)
            if (len(decisions) != len(batch) or len(optimizer.state) != len(grads)
                    or any(v["step"].item() != epoch + 1 for v in optimizer.state.values())):
                raise ValueError("wrong decision sequence length or Adam step")
            params, adam = snapshot(model.state_dict()), snapshot(optimizer.state_dict())
            if serial:
                steps.append(dict(metrics=metrics, ordered=decisions, gradients=grads, parameters=params, adam=adam))
            else:
                check_metrics(expected["metrics"], metrics)
                torch.testing.assert_close(decisions, ordered, **TOLERANCE)
                evidence = compare_gradients(expected["gradients"], grads)
                torch.testing.assert_close(params, expected["parameters"], **TOLERANCE)
                torch.testing.assert_close(adam, expected["adam"], **TOLERANCE)
                if capture is not None:
                    capture.append((params, adam))
                steps.append(dict(step=epoch + 1, metrics=metrics, profile=profile, **evidence))
    return steps
