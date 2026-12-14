"""Bounded CPU preparation and a single differentiable, fixed-row replay owner."""
from collections import OrderedDict, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import fields
from itertools import batched
from math import isfinite
from multiprocessing import get_context
import sys
from time import perf_counter

import numpy as np
import torch

from chess_rl.model.relative import replay_tables
from chess_rl.runtime import configure
from chess_rl.search.vector_ppo import evaluate_tree, network, prepare_vector
from .losses import soft_wdl_cross_entropy
from .search_ppo import RATIO_ATOL, check_gradients, ppo_weights


def _worker_init():
    configure("cpu", threads=1)


def _prepare(trace, dense):
    start = perf_counter()
    plan = prepare_vector(trace, dense)
    size = sys.getsizeof(plan) + sum(sys.getsizeof(getattr(plan, f.name)) for f in fields(plan))
    size += sum(map(sys.getsizeof, plan.legal_ids))
    return plan, size, perf_counter() - start


class Preparation:
    """Capacity in bytes excludes active microbatch, pending results and source journals."""
    def __init__(self, *, workers, prefetch, cache_bytes, dense):
        if workers < 0 or prefetch < 1 or cache_bytes < 0:
            raise ValueError("invalid CPU preparation limits")
        self.workers, self.prefetch = workers, prefetch
        self.limit, self.dense = cache_bytes, dense
        self.cache = OrderedDict()
        self.pool = None
        self.used = self.peak = self.hits = self.misses = 0
        self.seconds = self.wait_seconds = 0.
        self.evictions = self.prepared_bytes = 0

    def __enter__(self):
        if self.workers:
            self.pool = ProcessPoolExecutor(self.workers, mp_context=get_context("spawn"),
                                            initializer=_worker_init)
        return self

    def __exit__(self, *exc):
        if self.pool:
            self.pool.shutdown(wait=True, cancel_futures=True)
        self.cache.clear()
        self.used = 0

    def ordered(self, samples):
        pending = deque()
        todo = iter(samples)

        def fill():
            while len(pending) < self.prefetch:
                sample = next(todo, None)
                if sample is None:
                    break
                key = id(sample.trace)
                hit = self.cache.pop(key, None)
                if hit:
                    self.used -= hit[1]
                future = None
                if not hit and self.pool:
                    future = self.pool.submit(_prepare, sample.trace, self.dense)
                pending.append((sample, key, hit, future))

        fill()
        while pending:
            sample, key, hit, future = pending.popleft()
            if hit:
                self.hits += 1
                plan, size, trace = hit
                if trace is not sample.trace:
                    raise ValueError("cached trace mismatch")
            else:
                self.misses += 1
                start = perf_counter()
                plan, size, seconds = future.result() if future else _prepare(sample.trace, self.dense)
                self.wait_seconds += perf_counter() - start
                self.seconds += seconds
                self.prepared_bytes += size
                if size <= self.limit and key not in self.cache:
                    while self.used + size > self.limit:
                        self.evictions += 1
                        self.used -= self.cache.popitem(last=False)[1][1]
                    self.cache[key] = (plan, size, sample.trace)
                    self.used += size
                    self.peak = max(self.peak, self.used)
            fill()
            yield sample, plan


def replay_group(model, group, rows, recompute, *, checks=None, reuse_tables=False, fills=None, supervise=True):
    if recompute and (reuse_tables or checks is not None):
        raise ValueError("focused replay requires retained activations")
    outputs = _replay_group(model, group, rows, recompute, checks, fills, supervise)
    if not reuse_tables:
        return outputs
    with replay_tables(model):
        # Close the scope before yielding to observers, even if they stop early.
        return iter(list(outputs))


def _replay_group(model, group, rows, recompute, checks, fills, supervise):
    """Network calls may span move boundaries. Only the last call needs suffix padding."""
    if any((sample.collection_batch_size or 1) != rows for sample, _ in group):
        raise ValueError("replay must use the recorded network shape")
    features = np.concatenate([plan.decode() for _, plan in group])
    legal = tuple(ids for _, plan in group for ids in plan.legal_ids)
    p, v = network(model, features, legal, rows, recompute, checks=checks, fills=fills)
    asynchronous = checks is not None
    node = edge = 0
    for sample, plan in group:
        n, k = len(plan.legal_ids), sum(map(len, plan.legal_ids))
        replay = evaluate_tree(sample.trace, plan, p[edge:edge+k], v[node:node+n],
                               non_blocking=asynchronous)
        outcome = None
        if supervise:
            # Keep the independent one-row outcome forward for PPO-2.
            x = torch.from_numpy(features[node:node+1]).to(next(model.parameters()), non_blocking=asynchronous)
            _, logits = model(x)
            target = torch.zeros_like(logits)
            target[0, sample.outcome_class] = 1
            outcome = soft_wdl_cross_entropy(logits, target, checks=checks)
        yield sample, replay, outcome
        node += n
        edge += k


def vector_update(model, optimizer, samples, *, preparation, microbatch, leaf_batch_size,
                  clip_epsilon, value_weight, check_behavior, activation_checkpointing,
                  timing, verify_moves=None, observe=None, profile_clock=None,
                  reduce_sync=False, reuse_tables=False, profile_ranges=False):
    if not samples or microbatch < 1 or verify_moves is not None:
        raise ValueError("invalid vectorized update")
    ppo_weights(value_weight)
    model.eval()
    optimizer.zero_grad(set_to_none=True)
    decisions = outside = changed = 0
    error = actor_sum = outcome_sum = 0.
    total, minimum, maximum = 0., float('inf'), 0.
    rows = leaf_batch_size
    groups = []
    scope = torch.profiler.record_function if profile_ranges else nullcontext
    start = perf_counter()
    try:
        for group in batched(preparation.ordered(samples), microbatch):
            if profile_clock:
                started = profile_clock()
            losses, diagnostics = [], []
            checks = [] if reduce_sync else None
            with scope("ppo2.forward"):
                fills = []
                outputs = replay_group(model, group, rows, activation_checkpointing,
                                       checks=checks, reuse_tables=reuse_tables, fills=fills,
                                       supervise=bool(value_weight))
                for sample, replay, outcome in outputs:
                    if observe:
                        observe(sample, replay)
                    actor = replay.ppo_loss(sample.advantage, clip_epsilon=clip_epsilon)
                    loss = actor if outcome is None else actor + value_weight * outcome
                    losses.append(loss / len(samples))
                    r = replay.ratios.detach()
                    low, high = r < 1 - clip_epsilon, r > 1 + clip_epsilon
                    clipped = low if sample.advantage < 0 else high if sample.advantage > 0 else low & high
                    deviation = (r - 1).abs()
                    reported = outcome.detach() if outcome is not None else actor.new_zeros(())
                    row = torch.stack((actor.detach(), reported, deviation.max(), (low | high).sum(),
                                       clipped.sum(), deviation.sum(), r.min(), r.max()))
                    decisions += len(r)
                    if reduce_sync:
                        checks.append(torch.isfinite(losses[-1].detach()))
                        diagnostics.append(row)
                    else:
                        diagnostics.append(row.tolist())
                if rows == 264 and len(group) <= 4 and len(fills) > 2:
                    raise ValueError("more than two search calls for at most four moves")
                groups.append(dict(moves=len(group), fills=fills))
                if reduce_sync:
                    # One host read per group, including every raw-logit/support
                    # check. Keep summation on the host in original move order.
                    packed = torch.cat((torch.stack(diagnostics).flatten(), torch.stack(checks).all().view(1)))
                    host = packed.cpu()
                    if not host[-1]:
                        raise ValueError(f"invalid policy, WDL or loss in group at seed {group[0][0].trace.seed}")
                    diagnostics = host[:-1].view(len(group), -1).tolist()
                for (sample, _), row in zip(group, diagnostics, strict=True):
                    a, o, e, count, terms, change, lo, hi = row
                    total += change
                    minimum, maximum = min(minimum, lo), max(maximum, hi)
                    if not all(map(isfinite, (a, o, e))) or (check_behavior and e > RATIO_ATOL):
                        raise ValueError(f"PPO parity or finite loss failure at move seed {sample.trace.seed}, error {e}")
                    actor_sum += a
                    outcome_sum += o
                    outside += int(count)
                    changed += int(terms)
                    error = max(error, e)
            if profile_clock:
                backward = profile_clock()
                timing["replay_seconds"] = timing.get("replay_seconds", 0.) + backward - started
            with scope("ppo2.backward"):
                torch.autograd.backward(losses)
            if profile_clock:
                timing["backward_seconds"] = timing.get("backward_seconds", 0.) + profile_clock() - backward
        check_gradients(model, samples, value_weight)
        # Never retry an uncertain Adam step. A failure aborts to the durable cursor.
        optimizer.step()
        calls = sum(len(g["fills"]) for g in groups)
        positions = sum(sum(g["fills"]) for g in groups)
        timing.update(network_rows=rows, search_calls=calls, search_positions=positions,
                      padding_rows=calls * rows - positions, microbatches=groups,
                      outcome_calls=len(samples) if value_weight else 0,
                      vector_seconds=perf_counter() - start, cache_peak_bytes=preparation.peak,
                      cache_hits=preparation.hits, cache_misses=preparation.misses,
                      cache_evictions=preparation.evictions, prepared_bytes=preparation.prepared_bytes,
                      preparation_worker_seconds=preparation.seconds, preparation_wait_seconds=preparation.wait_seconds)
        return dict(moves=len(samples), decisions=decisions, ppo_loss=actor_sum / len(samples),
                    outcome_loss=outcome_sum / len(samples), max_abs_ratio_deviation=error,
                    ratios_outside=outside, terms_changed=changed, sum_abs_ratio_deviation=total,
                    min_ratio=minimum, max_ratio=maximum)
    finally:
        optimizer.zero_grad(set_to_none=True)
