"""Focused replay regressions without game collection or an external checkpoint."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from chess_rl.model.relative import RelativeQKV, replay_tables
from chess_rl.search.vector_ppo import VectorPlan
from chess_rl.tensor_ops import legal_policy_probs
from chess_rl.training import vector_ppo as replay
from scripts import ppo2_light_profile as profile
from scripts.benchmark_search_ppo_replay import ADAM, TOLERANCE
from scripts.ppo2_light_screen import schedule
from scripts.ppo2_light_trials import FOCUS, options
from .test_search_ppo_collection import one_thread


def test_differentiable_tables_new_graph_and_cleanup():
    torch.manual_seed(13)
    reference = RelativeQKV()
    shared = deepcopy(reference)
    optimizers = [torch.optim.Adam(layer.parameters(), **ADAM) for layer in (reference, shared)]
    x = torch.randn(1, 8, 64, 32)

    def loss(layer, value):
        probs = layer.logits(value, x).softmax(-1)
        return (layer.values(probs) * x).mean() + probs.square().sum() / 512

    for _ in range(2):
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        for group in ((x, -x), (x,)):
            expected = [loss(reference, value) for value in group]
            with replay_tables(shared):
                expanded = shared._expanded
                assert all(t.grad_fn for t in expanded)
                actual = [loss(shared, value) for value in group]
                assert shared._expanded is expanded
            assert not hasattr(shared, "_expanded")
            torch.testing.assert_close(actual, expected, **TOLERANCE)
            torch.autograd.backward(expected)
            torch.autograd.backward(actual)
        for a, b in zip(reference.parameters(), shared.parameters(), strict=True):
            assert b.grad is not None
            torch.testing.assert_close(a.grad, b.grad, **TOLERANCE)
        for opt in optimizers:
            opt.step()
        torch.testing.assert_close(reference.state_dict(), shared.state_dict(), **TOLERANCE)
        torch.testing.assert_close(optimizers[0].state_dict(), optimizers[1].state_dict(), **TOLERANCE)
    with pytest.raises(RuntimeError, match="uncached"), replay_tables(shared), replay_tables(shared):
        pass
    assert not hasattr(shared, "_expanded")
    shared.requires_grad_(False)
    shared.freeze_expansions()
    frozen = shared._expanded
    with pytest.raises(RuntimeError), replay_tables(shared):
        pass
    assert shared._expanded is frozen


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(3))

    def forward(self, x):
        return self.w[0].expand(len(x), 4352), self.w.expand(len(x), 3)


@pytest.fixture
def sample(monkeypatch):
    config = SimpleNamespace(c_puct=1., unvisited_value=0.)
    trace = SimpleNamespace(config=config, beta=.2, root_visits=(128, 0), seed=3)
    # Two fixed-row calls and a separate one-row outcome. Equal priors at every edge.
    plan = VectorPlan(np.zeros((17, 64, 128), np.float32).tobytes(), True,
                      (np.arange(2),) * 17, np.tile([0, 1], (128, 1)), np.zeros((128, 2), np.uint8),
                      np.ones((128, 1)), np.zeros((128, 1), np.int64), np.zeros((128, 2), np.int32),
                      np.zeros((1, 1), np.int64), np.zeros((1, 1)), np.full(128, -np.log(2)))
    monkeypatch.setattr(replay, "_prepare", lambda *_: (plan, 1000, 0.))
    return SimpleNamespace(trace=trace, collection_batch_size=16, outcome_class=2, advantage=.5)


@pytest.mark.parametrize("fault", ["illegal_nan", "ratio", "gradient", "wdl"])
def test_deferred_validation_stops_before_adam(sample, fault):
    model = Tiny()
    adam = torch.optim.Adam(model.parameters(), **ADAM)
    initial = deepcopy(model.state_dict())

    def corrupt(module, args, outputs):
        policy, logits = outputs
        if fault == "illegal_nan" and len(policy) > 1:
            policy = policy.clone()
            policy[0, 99] = torch.nan
        if fault == "wdl" and len(policy) == 1:
            logits = logits * torch.nan
        return policy, logits

    def observe(_, result):
        if fault == "ratio":
            result.ratios.detach()[0] += 2e-6

    model.register_forward_hook(corrupt)
    if fault == "gradient":
        model.w.register_hook(lambda g: g * torch.nan)
    with replay.Preparation(workers=0, prefetch=4, cache_bytes=0, dense=False) as cpu:
        with pytest.raises(ValueError, match="invalid policy|parity|nonfinite"):
            replay.vector_update(model, adam, [sample], preparation=cpu, microbatch=4,
                                 observe=observe, **FOCUS[-1].flags(), **options(0))
    assert not adam.state and model.w.grad is None
    torch.testing.assert_close(model.state_dict(), initial, atol=0, rtol=0)


def test_deferred_support_and_overflow():
    for mask in (torch.tensor([[False, False]]), torch.tensor([[True, True]])):
        logits = torch.tensor([[3e38, -3e38]])
        with pytest.raises(ValueError):
            legal_policy_probs(logits, mask)
        checks = []
        legal_policy_probs(logits, mask, checks=checks)
        assert not torch.stack(checks).all()


def test_profile_real_update_and_intervals(tmp_path, sample, monkeypatch):
    model = Tiny()
    adam = torch.optim.Adam(model.parameters(), **ADAM)
    monkeypatch.setattr(profile, "fresh", lambda _: (model, adam))
    result = profile.profile_group(tmp_path, [sample], "cpu", FOCUS[-1])
    assert result["calls"]["ppo2.forward"] == result["calls"]["ppo2.backward"] == 1
    assert result["self_cpu_time_total"] and adam.state[model.w]["step"] == 1
    events = [dict(ph="X", name=name, cat=cat, ts=start, dur=length)
              for name, cat, start, length in [("a", "kernel", 3, 10), ("b", "kernel", 4, 3),
                  ("copy", "gpu_memcpy", 11, 5), ("c", "kernel", 20, 2),
                  ("cudaLaunchKernel", "cuda_runtime", 1, 2), ("cudaStreamSynchronize", "cuda_runtime", 3, 6)]]
    stats = profile.trace_stats(events)
    assert stats["gap_us"] == 4 and stats["span_us"] == 19
    assert stats["cpu_us"] == {"launch": 2, "synchronize": 6}


def test_focus_schedule_excludes_failed_fastest():
    calls = []

    def run(stage, v):
        calls.append((stage, v))
        return dict(ok=v != FOCUS[-1], seconds=10 - FOCUS.index(v))

    assert schedule(2, run, focus=True) == FOCUS[2].label
    assert [v for _, v in calls] == FOCUS + [FOCUS[0], FOCUS[2], FOCUS[2], FOCUS[0]]


def test_only_pinned_replay_may_cross_source_boundary(tmp_path, monkeypatch):
    from chess_rl.evaluation.matches import digest
    from chess_rl.selfplay import _write
    from scripts import ppo2_light_inputs as inputs

    monkeypatch.setattr(inputs, "__file__", str(tmp_path / "scripts/inputs.py"))
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/ppo2-focus-source.sha256").write_text("reviewed")
    monkeypatch.setattr(inputs, "source_identity", lambda: dict(sha256="reviewed"))
    monkeypatch.setattr(inputs, "_sha256", lambda path: inputs.P_SHA)
    spec = dict(source=inputs.LIGHT_SOURCE, runtime=dict(device="cpu"))
    manifest = dict(source=inputs.LIGHT_SOURCE, spec=digest(spec), files={})
    _write(tmp_path / "collection-spec.json", spec)
    _write(tmp_path / "manifest.json", manifest)
    with pytest.raises(ValueError, match="source changed"):
        inputs.verify_files(tmp_path, manifest)
    inputs.verify_files(tmp_path, manifest, replay_source="reviewed")
    with pytest.raises(ValueError, match="unsupported"):
        inputs.verify_files(tmp_path, manifest, replay_source="other")
    monkeypatch.setattr(inputs, "source_identity", lambda: dict(sha256="drift"))
    with pytest.raises(ValueError, match="source changed"):
        inputs.verify_files(tmp_path, manifest, replay_source="reviewed")
    monkeypatch.setattr(inputs, "source_identity", lambda: dict(sha256="reviewed"))
    (tmp_path / "game-001").mkdir()
    (tmp_path / "game-001/move-0000.json").write_text("{}")
    with pytest.raises(ValueError, match="unexpected"):
        inputs.verify_files(tmp_path, manifest, replay_source="reviewed")
    with pytest.raises(ValueError, match="runtime"):
        inputs.check_spec(tmp_path, spec | dict(runtime=dict(device="cuda:0")))
