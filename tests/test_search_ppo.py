"""One-move parity on the pinned R1-mix file and an enumerable actor-gradient oracle."""
from dataclasses import replace
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import chess
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from chess_rl.adapter import id_to_move, make_state, move_to_id, terminal_result
from chess_rl.contracts import MOVE_COUNT
from chess_rl.search import ppo
from chess_rl.search.puct import Node, SearchConfig
from chess_rl.search.real_evaluator import RealEvaluator
from chess_rl.search.runner import search

R1_SHA = "32045b10679e0b98a5a1dbbc08d05024b695c2efc0df16d565a3df13ffc3fbf2"
LOG_PROB_ATOL = RATIO_ATOL = 1e-6
OPENING = ("e2e4", "c7c5", "g1f3")


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture(scope="module")
def r1():
    default = Path(__file__).resolve().parents[1] / "runs/train/r1-mix/update-002303.pt"
    path = Path(os.environ.get("R1_MIX_CHECKPOINT", default))
    if not path.exists() and "R1_MIX_CHECKPOINT" not in os.environ:
        pytest.skip("set R1_MIX_CHECKPOINT to exercise the Git-ignored R1-mix weights")
    with path.open("rb") as file:
        assert hashlib.file_digest(file, "sha256").hexdigest() == R1_SHA
    return RealEvaluator(path)


def test_r1_deterministic_baseline(r1):
    state = make_state(moves_uci=OPENING)
    result = search(Node(state), 128, evaluator=r1)
    # Saved from unmodified 84f6d66. Hash covers all 4,352 little-endian int64s.
    digest = hashlib.sha256(result.root_visits.astype("<i8").tobytes()).hexdigest()
    assert (result.move.uci(), result.move_id, result.root_visits.sum()) == ("b8c6", 82, 128)
    assert digest == "dd54388013b6df134ddabb1cfb4c24b484124653e9a5576dcce62fbc9aa558fd"


def test_r1_record_replay(r1, monkeypatch):
    state = make_state(moves_uci=OPENING)
    model = r1.checkpoint.model
    initial_value = r1([state])[0].value
    # Snapshot the two independent search implementations' completed edge counts.
    collected_edges, replayed_edges = {}, {}
    engine_backup, tensor_backup = ppo.backup, ppo._ReplayNode.backup

    def observe_collection(resolved):
        count = engine_backup(resolved)
        for step in resolved.path:
            prefix = tuple(step.parent.state.board.move_stack)
            collected_edges[prefix, step.edge.move_id] = step.edge.visit_count
        return count

    def observe_replay(node, index, parent_value):
        tensor_backup(node, index, parent_value)
        replayed_edges[tuple(node.state.board.move_stack), node.move_ids[index]] = node.visits[index]

    monkeypatch.setattr(ppo, "backup", observe_collection)
    monkeypatch.setattr(ppo._ReplayNode, "backup", observe_replay)
    modes = []

    def observe(module, inputs):
        modes.append((module.training, torch.is_grad_enabled()))
    hook = model.register_forward_pre_hook(observe)
    try:
        model.train()  # Each public entry point must set eval even if the caller did not.
        trace = ppo.record_move(state, r1, beta=0.35, seed=2303)
        assert modes == [(False, False)] * (1 + sum(
            t.expanded_leaf and t.terminal_reason is None for t in trace.traversals))
        assert trace.root_value == initial_value
        assert trace.moves_uci == OPENING and trace.history_complete
        modes.clear()
        model.train()
        with torch.no_grad():
            replay = ppo.replay_move(trace, model)
        assert modes and all(mode == (False, True) for mode in modes)
        assert len(trace.traversals) == sum(trace.root_visits) == 128
        assert replay.root_visits == trace.root_visits
        assert collected_edges == replayed_edges
        counts = np.bincount([t.choices[0].move_id for t in trace.traversals], minlength=MOVE_COUNT)
        np.testing.assert_array_equal(counts, replay.root_visits)
        assert counts[trace.played_move_id] > 0
        old = replay.log_probs.new_tensor([c.old_log_prob for t in trace.traversals for c in t.choices])
        assert old.shape == replay.log_probs.shape == replay.ratios.shape
        assert len(old) > 128  # Includes simulated opponent turns.
        log_error = (replay.log_probs.detach() - old).abs().max().item()
        ratio_error = (replay.ratios.detach() - 1).abs().max().item()
        assert log_error <= LOG_PROB_ATOL and ratio_error <= RATIO_ATOL
        loss = replay.ppo_loss(0.75, clip_epsilon=0.2)
        assert loss.item() == pytest.approx(-0.75 * len(old) / 128, abs=2e-6)
        # At parity every internal choice gets the exact same signed move advantage.
        gradient, = torch.autograd.grad(loss, replay.log_probs, retain_graph=True)
        torch.testing.assert_close(gradient, -0.75 * replay.ratios / 128)
        loss.backward()
        norms = []
        for head in (model.policy_head, model.wdl_head):
            norm = torch.stack([p.grad.norm() for p in head.parameters()]).norm().item()
            assert np.isfinite(norm) and norm > 0
            norms.append(norm)
        print(f"R1: move={id_to_move(state, trace.played_move_id)} root_value={trace.root_value:.9g} "
              f"visits={sum(counts)} visited_moves={np.count_nonzero(counts)} decisions={len(old)} "
              f"visited_edges={len(collected_edges)} "
              f"log_error={log_error:.9g} ratio_error={ratio_error:.9g} loss={loss.item():.9g} "
              f"policy_grad_norm={norms[0]:.9g} value_grad_norm={norms[1]:.9g}")
    finally:
        hook.remove()
        model.zero_grad(set_to_none=True)


# White can capture the rook for a draw, or retreat and allow ...Ra3#.
# At halfmove 98 every simulated Black reply ends the game (mate or draw).
TINY_FEN = "8/8/8/8/8/1r6/K7/2k5 w - - 98 1"
TINY_CONFIG = SearchConfig(c_puct=1.25, unvisited_value=0.15)
TINY_BETA = 0.7


class TinyHeads(torch.nn.Module):
    """Two private scalar parameters. Both positions use the same network."""
    def __init__(self, retreat_id, mate_id, *, policy=0.41, value=-0.32):
        super().__init__()
        self.policy_head = torch.nn.Parameter(torch.tensor(policy, dtype=torch.float64))
        self.value_head = torch.nn.Parameter(torch.tensor(value, dtype=torch.float64))
        pattern = torch.zeros(MOVE_COUNT, dtype=torch.float64)
        pattern[retreat_id], pattern[mate_id] = 1, -1
        self.register_buffer("pattern", pattern)

    def forward(self, features):
        v = self.value_head
        return (self.pattern * self.policy_head)[None], torch.stack([v, 0 * v, -v])[None]


def tiny_oracle():
    """Enumerate under the behavior weights, independently of the search implementation."""
    root = make_state(TINY_FEN)
    retreat, capture = (move_to_id(root, chess.Move.from_uci(m)) for m in ("a2a1", "a2b3"))
    black = make_state(TINY_FEN, ["a2a1"])
    mate = move_to_id(black, chess.Move.from_uci("b3a3"))
    assert terminal_result(make_state(TINY_FEN, ["a2b3"])).value == 0
    assert terminal_result(make_state(TINY_FEN, ["a2a1", "b3a3"])).winner == chess.BLACK
    model = TinyHeads(retreat, mate)
    theta, v = model.policy_head, model.value_head
    p_retreat = theta.sigmoid()
    priors = torch.stack([p_retreat, 1 - p_retreat])
    wdl = torch.stack([v, 0 * v, -v]).softmax(0)
    value = wdl[0] - wdl[2]
    c, fpu = TINY_CONFIG.c_puct, TINY_CONFIG.unvisited_value
    first_probs = (c * priors / TINY_BETA).softmax(0)
    replies = list(black.board.legal_moves)
    reply_ids = [move_to_id(black, m) for m in replies]
    reply_priors = torch.stack([-theta if i == mate else 0 * theta for i in reply_ids]).softmax(0)
    reply_probs = (c * reply_priors / TINY_BETA).softmax(0)

    trajectories = []
    expected_return = 0
    for first, first_id in enumerate((retreat, capture)):
        # Only the visited edge gets the negated leaf value and exploration divisor 2.
        q_first = -value if first == 0 else 0
        scores = [q_first + c * p / 2 if i == first else fpu + c * p for i, p in enumerate(priors)]
        second_probs = (torch.stack(scores) / TINY_BETA).softmax(0)
        for second, second_id in enumerate((retreat, capture)):
            root_probability = first_probs[first] * second_probs[second]
            # Integrate the final visit-proportional draw. Rewards are -1 for retreat, 0 for capture.
            reward = -((first == 0) + (second == 0)) / 2
            expected_return = expected_return + root_probability * reward
            counts = [0] * MOVE_COUNT
            counts[first_id] += 1
            counts[second_id] += 1
            choice1 = ppo.Choice(first_id, first_probs[first].detach().log().item())
            choice2 = ppo.Choice(second_id, second_probs[second].detach().log().item())
            draw = "INSUFFICIENT_MATERIAL"
            t1 = ppo.RecordedTraversal((choice1,), True, draw if first == 1 else None)
            # Only retreat/retreat descends to a simulated Black decision.
            continuations = [((choice2,), first != second, draw if second == 1 else None, 1.)]
            if first == second == 0:
                continuations = []
                for move, move_id, prob in zip(replies, reply_ids, reply_probs.detach(), strict=True):
                    ending = terminal_result(make_state(TINY_FEN, ["a2a1", move.uci()]))
                    reply = ppo.Choice(move_id, prob.log().item())
                    continuations.append(((choice2, reply), True, ending.ending_reason, prob.item()))
            for path, expanded, reason, reply_probability in continuations:
                trace = ppo.MoveTrace(TINY_FEN, (), False, TINY_CONFIG, TINY_BETA, 0, value.item(),
                                      (t1, ppo.RecordedTraversal(path, expanded, reason)),
                                      tuple(counts), first_id)
                trajectories.append((trace, root_probability.detach().item() * reply_probability, reward))
    assert len(trajectories) == 20
    assert sum(prob for _, prob, _ in trajectories) == pytest.approx(1.)
    return model, expected_return, trajectories


def tiny_actor_gradient(model, trajectories):
    # Initial PPO gradient is an expectation under the fixed collection policy.
    # The factor -2 reverses the loss sign and the two-traversal fixture's scale.
    loss = 0
    for trace, probability, reward in trajectories:
        replay = ppo.replay_move(trace, model)
        torch.testing.assert_close(replay.ratios, torch.ones_like(replay.ratios), atol=1e-7, rtol=0)
        loss = loss + probability * replay.ppo_loss(reward, clip_epsilon=0.2)
    return torch.autograd.grad(-2 * loss, (model.policy_head, model.value_head),
                               allow_unused=True, materialize_grads=True)


def test_exact_ppo_gradient_and_detached_backup(monkeypatch):
    monkeypatch.setattr(ppo, "TRAVERSALS", 2)  # Independently fixed budget for the enumerable tree.
    model, expected_return, trajectories = tiny_oracle()
    exact = torch.autograd.grad(expected_return, (model.policy_head, model.value_head))
    actor = tiny_actor_gradient(model, trajectories)
    backup = ppo._ReplayNode.backup

    def detached_backup(node, index, parent_value):
        if isinstance(parent_value, torch.Tensor):
            parent_value = parent_value.detach()
        backup(node, index, parent_value)
    monkeypatch.setattr(ppo._ReplayNode, "backup", detached_backup)
    detached = tiny_actor_gradient(model, trajectories)
    for head, target, actual, broken in zip(("policy", "value"), exact, actor, detached, strict=True):
        assert target.abs().item() > 1e-3
        torch.testing.assert_close(actual, target, atol=1e-7, rtol=0)
        print(f"{head}: exact={target.item():.12g} scaled_actor={actual.item():.12g} "
              f"abs_error={abs(actual.item() - target.item()):.3g} detached={broken.item():.12g}")
    torch.testing.assert_close(detached[0], exact[0], atol=1e-7, rtol=0)
    assert detached[1].item() == 0
    assert not torch.isclose(detached[1], exact[1], atol=1e-7, rtol=0)


def test_seeded_collection_and_changed_weights(monkeypatch):
    root = make_state(TINY_FEN)
    retreat = move_to_id(root, chess.Move.from_uci("a2a1"))
    mate = move_to_id(make_state(TINY_FEN, ["a2a1"]), chess.Move.from_uci("b3a3"))
    behavior = TinyHeads(retreat, mate)
    monkeypatch.setattr("chess_rl.search.real_evaluator.load_inference",
                        lambda *args, **kwargs: SimpleNamespace(model=behavior))
    evaluator = RealEvaluator("tiny")
    trace = ppo.record_move(root, evaluator, seed=12, beta=TINY_BETA)
    assert ppo.record_move(root, evaluator, seed=12, beta=TINY_BETA) == trace
    assert any(not t.expanded_leaf and t.terminal_reason for t in trace.traversals)
    assert any(len(t.choices) > 1 for t in trace.traversals)
    current = TinyHeads(retreat, mate, policy=-0.6, value=0.8)
    replay = ppo.replay_move(trace, current)
    ratios = replay.ratios.detach()
    assert ratios.min() < 0.8 and ratios.max() > 1.2
    assert replay.root_visits == trace.root_visits
    # The first root value and the final visit draw do not enter the surrogate.
    other_move, = [i for i, n in enumerate(trace.root_visits) if n and i != trace.played_move_id]
    other = ppo.replay_move(replace(trace, root_value=1., played_move_id=other_move), current)
    assert torch.equal(replay.log_probs, other.log_probs)
    bad_event = replace(trace.traversals[0], expanded_leaf=False)
    with pytest.raises(ValueError, match="expansion"):
        ppo.replay_move(replace(trace, traversals=(bad_event, *trace.traversals[1:])), current)


@pytest.mark.parametrize("traversals, visits", [(1, 1), (127, 127), (129, 129), (128, 127), (127, 128)])
def test_replay_rejects_wrong_budget_before_model_work(traversals, visits):
    root = make_state(TINY_FEN)
    capture = move_to_id(root, chess.Move.from_uci("a2b3"))
    counts = [0] * MOVE_COUNT
    counts[capture] = visits
    # Capture draws immediately. All later traversals visit that same terminal leaf.
    first = ppo.RecordedTraversal((ppo.Choice(capture, -1.0),), True, "INSUFFICIENT_MATERIAL")
    paths = (first,) + (replace(first, expanded_leaf=False),) * (traversals - 1)
    trace = ppo.MoveTrace(TINY_FEN, (), False, TINY_CONFIG, TINY_BETA, 0, 0.0, paths, tuple(counts), capture)
    model = torch.nn.Module()
    with pytest.raises(ValueError, match="expected 128 traversals and root visits"):
        ppo.replay_move(trace, model)
    assert model.training  # Rejected even before switching the model to eval mode.


@pytest.mark.parametrize("advantage, expected_terms", [(2., [1., 2.2, 2.4]), (-2., [-1.6, -2.2, -4.])])
def test_clip_each_decision_before_summing(advantage, expected_terms, monkeypatch):
    monkeypatch.setattr(ppo, "TRAVERSALS", 2)
    ratios = torch.tensor([0.5, 1.1, 2.0], dtype=torch.float64)
    replay = ppo.MoveReplay(ratios.log(), ratios, (1, 1))
    assert replay.ppo_loss(advantage, clip_epsilon=0.2).item() == pytest.approx(-sum(expected_terms) / 2)
