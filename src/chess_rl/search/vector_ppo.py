"""Forced PUCT replay with one chronological prefix per visited edge."""
from dataclasses import dataclass
import zlib

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from chess_rl.contracts import FEATURE_SHAPE, MOVE_COUNT
from .ppo import MoveReplay
from .prepared_ppo import _padding, prepare_move
from .real_evaluator import policy_and_value


@dataclass(frozen=True, slots=True)
class VectorPlan:
    features: bytes
    dense: bool
    legal_ids: tuple
    edges: np.ndarray
    counts: np.ndarray
    scales: np.ndarray
    selected: np.ndarray
    prefixes: np.ndarray
    sources: np.ndarray
    signs: np.ndarray
    old: np.ndarray

    def decode(self):
        data = self.features if self.dense else zlib.decompress(self.features)
        return np.frombuffer(data, np.float32).reshape(-1, *FEATURE_SHAPE)


def prepare_vector(trace, dense=False):
    plan = prepare_move(trace)  # validates histories, expansion flags, support and root counts
    offsets = np.cumsum([0] + list(map(len, plan.legal_ids)))
    shape = len(plan.old), max(map(len, plan.legal_ids))
    edges = np.full(shape, -1, np.int32)
    counts = np.zeros(shape, np.uint8)
    selected = np.empty((shape[0], 1), np.int64)
    scales = np.empty((shape[0], 1), np.float64)
    histories = {}
    row = 0
    for path, leaf in zip(plan.paths, plan.leaves, strict=True):
        for depth, (node, edge, start, scale) in enumerate(path):
            lo, hi = offsets[node:node + 2]
            edges[row, :hi-lo] = np.arange(lo, hi)
            counts[row, :hi-lo] = np.frombuffer(plan.counts, np.uint8, hi-lo, start)
            selected[row], scales[row] = edge, scale
            history = histories.setdefault(lo + edge, [])
            if len(history) != counts[row, edge]:
                raise ValueError("inconsistent pre-decision count")
            # Last edge sees -leaf. Slot zero in the value vector is constant 1.
            sign = (-1) ** (len(path) - depth)
            history.append((leaf + 1, sign) if isinstance(leaf, int) else (0, sign * leaf))
            row += 1

    # Index only visited edges. Every unvisited candidate uses prefix zero.
    width = max(map(len, histories.values()))
    sources = np.zeros((len(histories), width), np.int64)
    signs = np.zeros_like(sources, dtype=np.float64)
    base = np.zeros(offsets[-1] + 1, np.int32)
    for i, (key, history) in enumerate(histories.items()):
        base[key] = i * (width + 1)
        sources[i, :len(history)], signs[i, :len(history)] = zip(*history)
    prefixes = base[edges] + counts
    features = zlib.decompress(plan.features) if dense else plan.features
    return VectorPlan(features, dense, plan.legal_ids, edges, counts, scales, selected,
                      prefixes, sources, signs, plan.old)


def chronological_prefix(x):
    zero = x.new_zeros((len(x), 1))
    if not x.is_cuda:
        return torch.cat((zero, x.cumsum(1)), 1)
    # Avoid nondeterministic CUDA floating-point cumsum, including its backward.
    # Each addition spans all visited edges, in exact traversal order.
    columns = [zero[:, 0]]
    for column in x.unbind(1):
        columns.append(columns[-1] + column)
    return torch.stack(columns, 1)


def evaluate_tree(trace, plan, priors, values, *, non_blocking=False):
    def tensor(array):
        return torch.from_numpy(array).to(priors.device, non_blocking=non_blocking)

    if not plan.sources.any():  # terminal-only tree has no actor gradient through WDL
        values = values.detach()
    values = torch.cat((values.new_ones(1), values))
    signed = values.index_select(0, tensor(plan.sources).flatten()).view(plan.sources.shape) * tensor(plan.signs)
    prefix = chronological_prefix(signed)

    def gather(data, indices):
        return data.flatten().index_select(0, indices.long().flatten()).view(indices.shape)

    n = tensor(plan.counts).double()
    totals = gather(prefix, tensor(plan.prefixes))
    q = torch.where(n > 0, totals / n.clamp_min(1), trace.config.unvisited_value)
    edges = tensor(plan.edges)
    p = gather(priors, edges.clamp_min(0))
    scores = q + trace.config.c_puct * p * tensor(plan.scales) / (1 + n)
    scores = scores.masked_fill(edges < 0, -torch.inf)
    logp = torch.log_softmax((scores - scores.max(1, keepdim=True).values) / trace.beta, 1)
    chosen = logp.gather(1, tensor(plan.selected)).flatten()
    return MoveReplay(chosen, (chosen - tensor(plan.old)).exp(), trace.root_visits)


def network(model, features, legal_ids, rows, recompute, *, checks=None, fills=None):
    """Evaluate the same fixed-size network calls as the collection owner."""
    parameter = next(model.parameters())
    priors, values = [], []
    asynchronous = checks is not None
    for start in range(0, len(features), rows):
        ids = legal_ids[start:start + rows]
        x = np.empty((rows, *FEATURE_SHAPE), np.float32)
        mask = np.zeros((rows, MOVE_COUNT), bool)
        x[:len(ids)] = features[start:start + len(ids)]
        if len(ids) < rows:
            x[len(ids):], mask[len(ids):] = _padding()
        flat = np.repeat(np.arange(len(ids), dtype=np.int64) * MOVE_COUNT, list(map(len, ids)))
        flat += np.concatenate(ids)
        mask.reshape(-1)[flat] = True
        args = (model, torch.from_numpy(x).to(parameter, non_blocking=asynchronous),
                torch.from_numpy(mask).to(parameter.device, non_blocking=asynchronous))
        if recompute:
            p, w, _ = checkpoint(policy_and_value, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            p, w, _ = policy_and_value(*args, checks=checks)
        if fills is not None:
            fills.append(len(ids))
        indices = torch.from_numpy(flat).to(parameter.device, non_blocking=asynchronous)
        priors.append(p.flatten().index_select(0, indices).float().double())
        w = w[:len(ids)].float()
        values.append((w[:, 0] - w[:, 2]).double())
    return torch.cat(priors), torch.cat(values)


def replay_vector(trace, plan, model, rows, recompute=False):
    model.eval()
    p, v = network(model, plan.decode(), plan.legal_ids, rows, recompute)
    return evaluate_tree(trace, plan, p, v)
