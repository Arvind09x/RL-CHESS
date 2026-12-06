"""Record one serial stochastic PUCT search and differentiate its forced replay."""
from dataclasses import dataclass
from itertools import batched, islice
from math import isfinite, sqrt

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from chess_rl.adapter import ChessState, TerminalResult, apply_move, make_state, terminal_result
from chess_rl.contracts import MOVE_COUNT
from .puct import Evaluator, Node, SearchConfig, backup, expand, puct_score, traverse
from .real_evaluator import nonterminal_probabilities
from .runner import TrainingExploration, root_visits, select_move

TRAVERSALS = 128


@dataclass(frozen=True)
class Choice:
    move_id: int
    old_log_prob: float


@dataclass(frozen=True)
class RecordedTraversal:
    """The choices identify the leaf. A terminal leaf can be visited again."""
    choices: tuple[Choice, ...]
    expanded_leaf: bool
    terminal_reason: str | None


@dataclass(frozen=True)
class MoveTrace:
    """A pre-expanded root followed by ordered traversals. All fields are constants."""
    initial_fen: str
    moves_uci: tuple[str, ...]
    history_complete: bool
    config: SearchConfig
    beta: float
    seed: int
    root_value: float
    traversals: tuple[RecordedTraversal, ...]
    root_visits: tuple[int, ...]
    played_move_id: int

    @classmethod
    def from_dict(cls, record):
        traversals = tuple(RecordedTraversal(tuple(Choice(**c) for c in t["choices"]),
                                             t["expanded_leaf"], t["terminal_reason"])
                           for t in record["traversals"])
        return cls(**(record | dict(config=SearchConfig(**record["config"]), traversals=traversals,
                                    moves_uci=tuple(record["moves_uci"]), root_visits=tuple(record["root_visits"]))))

    def validate_budget(self):
        count, visits = len(self.traversals), sum(self.root_visits)
        if count != TRAVERSALS or visits != TRAVERSALS:
            raise ValueError(f"expected {TRAVERSALS} traversals and root visits, "
                             f"got {count} traversals and {visits} root visits")
        counts = [0] * MOVE_COUNT
        for traversal in self.traversals:
            if not traversal.choices or not 0 <= traversal.choices[0].move_id < MOVE_COUNT:
                raise ValueError("traversal must start with a valid root edge")
            counts[traversal.choices[0].move_id] += 1
        if tuple(counts) != self.root_visits:
            raise ValueError("first edges disagree with recorded root visit vector")


@torch.no_grad()
def record_move(state: ChessState, evaluator: Evaluator, *, seed: int, beta: float,
                config: SearchConfig = SearchConfig(), move_temperature: float = 1) -> MoveTrace:
    """Pre-expand a fresh root, sample every edge, then select the played move from root visits."""
    if not isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    rng = np.random.default_rng(seed)
    root = Node(state)
    initial = expand(root, evaluator)
    if isinstance(initial, TerminalResult):
        raise ValueError("cannot record a move from a terminal root")

    choices = []

    def sample(node, config):
        visits = node.parent_visits
        edges = tuple(node.edges.values())  # expand inserts all legal IDs in ascending order.
        scores = np.array([puct_score(edge, visits, config) for edge in edges])
        logits = (scores - scores.max()) / beta
        log_probs = logits - np.log(np.exp(logits).sum())
        index = rng.choice(len(edges), p=np.exp(log_probs))
        edge = edges[index]
        choices.append(Choice(edge.move_id, float(log_probs[index])))
        return edge

    traversals = []
    for _ in range(TRAVERSALS):
        choices.clear()
        resolved = traverse(root, config, evaluator, selector=sample)
        first_visit = resolved.path[-1].edge.visit_count == 0
        reason = resolved.result.ending_reason if isinstance(resolved.result, TerminalResult) else None
        backup(resolved)
        traversals.append(RecordedTraversal(tuple(choices), first_visit, reason))
    move_id = select_move(root, exploration=TrainingExploration(temperature=move_temperature), rng=rng)
    return MoveTrace(state.board.root().fen(en_passant="fen", promoted=True),
                     tuple(m.uci() for m in state.board.move_stack), state.history_complete,
                     config, beta, seed, initial.value, tuple(traversals),
                     tuple(root_visits(root).tolist()), move_id)


def conditional_log_prob(priors, value_sums, counts, scale, index, config, beta):
    q = torch.where(counts > 0, torch.stack(value_sums) / counts.clamp_min(1), config.unvisited_value)
    scores = q + config.c_puct * priors * scale / (1 + counts)
    return torch.log_softmax((scores - scores.max()) / beta, dim=0)[index]


class _ReplayNode:
    def __init__(self, state, priors, value, move_ids):
        self.state = state
        self.priors = priors
        self.value = value
        self.move_ids = move_ids
        self.visits = [0] * len(move_ids)
        self.value_sums = [priors.new_zeros(())] * len(move_ids)
        self.children = {}

    def log_prob(self, index, config, beta):
        counts = self.priors.new_tensor(self.visits)
        return conditional_log_prob(self.priors, self.value_sums, counts, sqrt(max(1, sum(self.visits))),
                                    index, config, beta)

    def backup(self, index, parent_value):
        self.visits[index] += 1
        # Replace the sum. Earlier decisions retain the value they actually saw.
        self.value_sums[index] = self.value_sums[index] + parent_value


def _legal_ids(mask):
    return tuple(mask.nonzero().flatten().tolist())


def _network_leaves(model, states, activation_checkpointing):
    if activation_checkpointing:
        priors, wdl, masks = checkpoint(nonterminal_probabilities, model, states,
                                        use_reentrant=False, preserve_rng_state=False)
    else:
        priors, wdl, masks = nonterminal_probabilities(model, states)
    for i, state in enumerate(states):
        mask = masks[i]
        ids = _legal_ids(mask)
        # Match RealEvaluator's float32 public outputs, then the engine's float64 PUCT.
        p, w = priors[i, mask].float().double(), wdl[i].float()
        yield _ReplayNode(state, p, (w[0] - w[2]).double(), ids)


def _batched_leaves(root, trace, model, size, activation_checkpointing, pad_leaf_batches):
    # The forced trace fixes the inputs in advance. Only network evaluation can
    # be grouped. PUCT decisions and value backups still run in their original order.
    def positions():
        yield root
        for traversal in trace.traversals:
            if traversal.expanded_leaf and traversal.terminal_reason is None:
                state = root.copy()
                for choice in traversal.choices:
                    apply_move(state, choice.move_id)
                yield state
    for group in batched(positions(), size):
        # Match the collection kernel shape for a numerical diagnosis. Discard
        # every padding row before exposing any node to the forced tree.
        inputs = group
        if pad_leaf_batches and len(group) < size:
            inputs = group + (make_state(),) * (size - len(group))
        nodes = _network_leaves(model, inputs, activation_checkpointing)
        yield from islice(nodes, len(group))


def _expand_replay(state, model, leaves, activation_checkpointing):
    outcome = terminal_result(state)
    if outcome is not None:
        return outcome
    if leaves is None:
        return next(_network_leaves(model, [state], activation_checkpointing))
    leaf = next(leaves, None)
    if leaf is None or leaf.state.board.move_stack != state.board.move_stack:
        raise ValueError("recorded expansion order disagrees with replay")
    return leaf


@dataclass(frozen=True)
class MoveReplay:
    log_probs: torch.Tensor
    ratios: torch.Tensor
    root_visits: tuple[int, ...]
    root_logits: torch.Tensor | None = None

    def ppo_loss(self, advantage: float, *, clip_epsilon: float) -> torch.Tensor:
        """Minimization loss for one real move. Its final visit draw has no ratio."""
        if not isfinite(advantage) or not isfinite(clip_epsilon) or not 0 <= clip_epsilon < 1:
            raise ValueError("expected a finite advantage and clip_epsilon in [0,1)")
        fixed_advantage = float(advantage)
        clipped = self.ratios.clamp(1 - clip_epsilon, 1 + clip_epsilon)
        terms = torch.minimum(self.ratios * fixed_advantage, clipped * fixed_advantage)
        return -terms.sum() / TRAVERSALS


@torch.inference_mode(False)
@torch.enable_grad()
def replay_move(trace: MoveTrace, model: torch.nn.Module, *, leaf_batch_size: int = 1,
                activation_checkpointing: bool = True, pad_leaf_batches: bool = False) -> MoveReplay:
    """Force each edge at current weights and back up each leaf before the next path."""
    trace.validate_budget()
    if type(leaf_batch_size) is not int or leaf_batch_size < 1:
        raise ValueError("leaf_batch_size must be a positive integer")
    if not isfinite(trace.beta) or trace.beta <= 0:
        raise ValueError("beta must be finite and positive")
    model.eval()
    state = make_state(trace.initial_fen, trace.moves_uci, history_complete=trace.history_complete)
    leaves = (_batched_leaves(state, trace, model, leaf_batch_size, activation_checkpointing, pad_leaf_batches)
              if leaf_batch_size > 1 else None)
    root = _expand_replay(state, model, leaves, activation_checkpointing)
    if isinstance(root, TerminalResult):
        raise ValueError("replay requires a nonterminal root")
    current, old = [], []
    for traversal in trace.traversals:
        node, path = root, []
        for choice in traversal.choices:
            if isinstance(node, TerminalResult) or choice.move_id not in node.move_ids:
                raise ValueError("trace selected an illegal edge")
            if not isfinite(choice.old_log_prob) or choice.old_log_prob > 0:
                raise ValueError("recorded conditional log probability must be finite and nonpositive")
            index = node.move_ids.index(choice.move_id)
            current.append(node.log_prob(index, trace.config, trace.beta))
            old.append(choice.old_log_prob)
            path.append((node, index))
            first_visit = index not in node.children
            if first_visit:
                if len(path) != len(traversal.choices):
                    raise ValueError("trace continued beyond a new leaf")
                child_state = node.state.copy()
                apply_move(child_state, choice.move_id)
                node.children[index] = _expand_replay(child_state, model, leaves, activation_checkpointing)
            node = node.children[index]
        reason = node.ending_reason if isinstance(node, TerminalResult) else None
        if (not path or first_visit != traversal.expanded_leaf or reason != traversal.terminal_reason
                or (not first_visit and reason is None)):
            raise ValueError("recorded leaf expansion or terminal event disagrees with replay")
        value = node.value
        for parent, index in reversed(path):
            value = -value
            parent.backup(index, value)

    counts = [0] * MOVE_COUNT
    for move_id, count in zip(root.move_ids, root.visits, strict=True):
        counts[move_id] = count
    if (tuple(counts) != trace.root_visits or not 0 <= trace.played_move_id < MOVE_COUNT
            or not counts[trace.played_move_id]):
        raise ValueError("recorded root counts or played move disagree with replay")
    log_probs = torch.stack(current)
    ratios = (log_probs - log_probs.new_tensor(old)).exp()
    return MoveReplay(log_probs, ratios, tuple(counts))
