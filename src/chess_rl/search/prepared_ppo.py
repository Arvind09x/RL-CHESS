"""Lossless CPU inputs and an immutable schedule for a recorded PUCT search."""
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite, sqrt
from typing import NamedTuple
import zlib

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from chess_rl.adapter import encode_position, id_to_move, legal_mask, make_state
from chess_rl.adapter.outcomes import _inspect_search_leaf
from chess_rl.contracts import FEATURE_SHAPE, MOVE_COUNT
from .ppo import MoveReplay, MoveTrace, conditional_log_prob
from .real_evaluator import policy_and_value


class Decision(NamedTuple):
    node: int
    edge: int
    counts_offset: int
    visit_scale: float


@dataclass(frozen=True, slots=True)
class PreparedMove:
    """Node numbers follow network expansion order. Terminal leaves hold exact float values."""
    trace: MoveTrace
    features: bytes
    legal_ids: tuple[np.ndarray, ...]
    paths: tuple[tuple[Decision, ...], ...]
    leaves: tuple[int | float, ...]
    counts: bytes
    old: np.ndarray


def prepare_move(trace):
    trace.validate_budget()
    if not isfinite(trace.beta) or trace.beta <= 0:
        raise ValueError("beta must be finite and positive")
    state = make_state(trace.initial_fen, trace.moves_uci, history_complete=trace.history_complete)
    features, legal, visits, children = [], [], [], []
    counts = bytearray()
    paths, leaves, old = [], [], []

    def expand():
        terminal, mask = _inspect_search_leaf(state)
        if terminal is not None:
            return terminal
        node = len(legal)
        ids = np.flatnonzero(mask).astype(np.uint16)
        features.append(encode_position(state).features)
        legal.append(ids)
        visits.append(np.zeros(len(ids), dtype=np.uint8))
        children.append({})
        return node

    if expand() != 0:
        raise ValueError("replay requires a nonterminal root")
    for traversal in trace.traversals:
        node, path = 0, []
        for depth, choice in enumerate(traversal.choices, 1):
            if not isinstance(node, int):
                raise ValueError("trace continued beyond a terminal leaf")
            ids = legal[node]
            edge = int(ids.searchsorted(choice.move_id))
            if edge == len(ids) or ids[edge] != choice.move_id:
                raise ValueError("trace selected an illegal edge")
            if not isfinite(choice.old_log_prob) or choice.old_log_prob > 0:
                raise ValueError("invalid recorded conditional log probability")
            old.append(choice.old_log_prob)
            prior_visits = visits[node]
            path.append(Decision(node, edge, len(counts), sqrt(max(1, int(prior_visits.sum())))))
            counts.extend(prior_visits.tobytes())
            prior_visits[edge] += 1
            first = edge not in children[node]
            if first:
                if depth != len(traversal.choices):
                    raise ValueError("trace continued beyond a new leaf")
                # Walk only new expansion paths on one owned board with its full rule history.
                for step in traversal.choices:
                    state.board.push(id_to_move(state, step.move_id))
                children[node][edge] = expand()
                for _ in traversal.choices:
                    state.board.pop()
            node = children[node][edge]
        reason = None if isinstance(node, int) else node.ending_reason
        if (not path or first != traversal.expanded_leaf or reason != traversal.terminal_reason
                or (not first and reason is None)):
            raise ValueError("recorded leaf disagrees with prepared replay")
        paths.append(tuple(path))
        leaves.append(node if reason is None else float(node.value))
    actual = np.zeros(MOVE_COUNT, dtype=int)
    actual[legal[0]] = visits[0]
    if (not np.array_equal(actual, trace.root_visits) or not 0 <= trace.played_move_id < MOVE_COUNT
            or not actual[trace.played_move_id]):
        raise ValueError("recorded root visits or played move disagree")
    return PreparedMove(trace, zlib.compress(np.stack(features), level=1), tuple(legal),
                        tuple(paths), tuple(leaves), bytes(counts), np.asarray(old, dtype=np.float64))


@lru_cache(maxsize=1)
def _padding():
    state = make_state()
    return encode_position(state).features, legal_mask(state)


@torch.inference_mode(False)
@torch.enable_grad()
def replay_prepared(plan, model, *, leaf_batch_size, pad_leaf_batches, activation_checkpointing):
    if type(leaf_batch_size) is not int or leaf_batch_size < 1:
        raise ValueError("leaf_batch_size must be a positive integer")
    parameter = next(model.parameters())
    model.eval()
    raw = np.frombuffer(zlib.decompress(plan.features), dtype=np.float32).reshape(-1, *FEATURE_SHAPE)
    priors, values = [], []
    for start in range(0, len(raw), leaf_batch_size):
        ids = plan.legal_ids[start:start + leaf_batch_size]
        size = leaf_batch_size if pad_leaf_batches else len(ids)
        inputs = np.empty((size, *FEATURE_SHAPE), np.float32)
        masks = np.zeros((size, MOVE_COUNT), dtype=np.bool_)
        inputs[:len(ids)] = raw[start:start + len(ids)]
        if size > len(ids):
            pad_features, pad_mask = _padding()
            inputs[len(ids):] = pad_features
            masks[len(ids):] = pad_mask
        widths = [len(row) for row in ids]
        offsets = np.repeat(np.arange(len(ids), dtype=np.int64) * MOVE_COUNT, widths)
        flat = offsets + np.concatenate(ids)
        masks.reshape(-1)[flat] = True
        args = (model, torch.from_numpy(inputs).to(parameter), torch.from_numpy(masks).to(parameter.device))
        if activation_checkpointing:
            p, w, logits = checkpoint(policy_and_value, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            p, w, logits = policy_and_value(*args)
        # Gather the already known legal IDs once per network batch.
        indices = torch.from_numpy(flat).to(parameter.device)
        priors.extend(p.flatten().index_select(0, indices).float().double().split(widths))
        w = w[:len(ids)].float()
        values.extend((w[:, 0] - w[:, 2]).double().unbind())
        if start == 0:
            root_logits = logits[:1]

    counts = torch.tensor(np.frombuffer(plan.counts, dtype=np.uint8), device=parameter.device,
                          dtype=torch.float64)
    zero = priors[0].new_zeros(())
    sums = [[zero] * len(ids) for ids in plan.legal_ids]
    current = []
    for path, leaf in zip(plan.paths, plan.leaves, strict=True):
        for node, edge, offset, scale in path:
            n = counts[offset:offset + len(sums[node])]
            current.append(conditional_log_prob(priors[node], sums[node], n, scale, edge,
                                                plan.trace.config, plan.trace.beta))
        value = values[leaf] if isinstance(leaf, int) else leaf
        for node, edge, _, _ in reversed(path):
            value = -value
            sums[node][edge] = sums[node][edge] + value
    log_probs = torch.stack(current)
    ratios = (log_probs - torch.from_numpy(plan.old).to(parameter.device)).exp()
    return MoveReplay(log_probs, ratios, plan.trace.root_visits, root_logits)
