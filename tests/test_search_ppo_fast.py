"""Prepared leaf parity and durable fast-collector/trainer boundaries."""
import numpy as np
import pytest
import torch

from chess_rl.adapter import encode_position, legal_mask, make_state, terminal_result
from chess_rl.adapter.outcomes import _inspect_search_leaf
from chess_rl.search.puct import EncodedLeafEvaluator, Node, expand
from chess_rl.selfplay_campaign import _sha256
from chess_rl.training.checkpoints import load_inference, restore_training
from chess_rl.training.search_ppo import TrainSettings, game_samples, train_batch, update_minibatch
from chess_rl.training.search_ppo_fast import collect_fast
from chess_rl.training.search_ppo_run import fast_plan, open_games
from scripts.benchmark_search_ppo_collection import game_list
from scripts.benchmark_search_ppo_replay import compare_gradients, compare_losses
from scripts.benchmark_search_ppo_fast import compare_games
from .test_checkpoints import saved
from .test_search_ppo_collection import one_thread


def test_collector_version_for_new_and_interrupted_rollouts(tmp_path):
    from chess_rl.selfplay import _write
    from chess_rl.training.search_ppo_fast import CURRENT_COLLECTOR, LEGACY_COLLECTOR, journal_collector
    files = [tmp_path / name for name in ("first.json", "second.json")]
    assert journal_collector(files) == CURRENT_COLLECTOR
    _write(files[0], dict(execution=dict(collector=LEGACY_COLLECTOR)))
    assert journal_collector(files) == LEGACY_COLLECTOR
    _write(files[1], dict(execution=dict(collector=CURRENT_COLLECTOR)))
    with pytest.raises(ValueError, match="incompatible"):
        journal_collector(files)


def test_promotion_gate_recollects_the_move_and_checks_the_trainer(tmp_path, saved):
    from dataclasses import asdict, replace
    from chess_rl.search.ppo import record_move
    from chess_rl.search.real_evaluator import RealEvaluator
    from chess_rl.selfplay import _write
    from scripts.audit_search_ppo_traces import replay_affected_moves
    from scripts.check_search_ppo_promotions import check_move, check_saved

    path = saved["path"]
    sha = _sha256(path)
    state = make_state("7k/P7/8/8/8/8/7p/K7 w - - 99 80")
    reference = RealEvaluator(path, fixed_batch_size=16)
    trace = record_move(state, reference, seed=11, beta=.35)
    folder = tmp_path / "game-001"
    folder.mkdir()
    _write(folder / "collection.json", dict(checkpoint_sha256=sha))
    _write(folder / "move-0000.json", asdict(trace))
    i, j, promo = next((i, j, c) for i, t in enumerate(trace.traversals)
                       for j, c in enumerate(t.choices) if c.move_id >= 4096)
    traversal = trace.traversals[i]
    choices = list(traversal.choices)
    choices[j] = replace(promo, old_log_prob=promo.old_log_prob - 4e-6)
    traversals = list(trace.traversals)
    traversals[i] = replace(traversal, choices=tuple(choices))
    fast_trace = replace(trace, traversals=tuple(traversals))
    fast = tmp_path / "fast" / folder.name
    fast.mkdir(parents=True)
    _write(fast / "move-0000.json", asdict(fast_trace))
    rows = [dict(game_id=folder.name, outlier_plies=[0], ratios_outside_tolerance=1)]
    summary, details = replay_affected_moves(tmp_path, fast.parent, rows, reference.checkpoint.model)
    decisions = sum(len(t.choices) for t in trace.traversals)
    audit = dict(outlier_details=details, affected_move_replay=summary)
    report = dict(plies=[])
    check_saved(audit, tmp_path, path, sha, "cpu", report)
    assert report["passed"] and report["flagged_checked"] == 1
    assert report["decisions_checked"] == decisions
    assert report["promotion"]["corrected_log_prob"] == pytest.approx(promo.old_log_prob, abs=1e-6)

    bad = check_move(trace, fast_trace, reference.checkpoint.model)
    assert not bad["passed"] and bad["ratios_outside_tolerance"] == 1 and bad["max_replay_error"] > 1e-6


@pytest.mark.parametrize("fen,moves", [
    (None, ("g1f3", "g8f6", "f3g1", "f6g8") * n) for n in (1, 2, 4)
] + [
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", ()),
    (None, ("e2e4", "a7a6", "e4e5", "d7d5")),
    ("7k/P7/8/8/8/8/7p/K7 w - - 0 1", ()),
    ("7k/8/8/8/8/8/R7/K7 w - - 150 80", ()),
    ("7k/8/8/8/8/8/R7/K7 w - - 100 80", ()),
    ("7k/6Q1/5K2/8/8/8/8/8 b - - 150 80", ()),
    ("7k/5Q2/5K2/8/8/8/8/8 b - - 0 80", ()),
    ("7k/8/8/8/8/8/8/K7 w - - 0 80", ()),
])
def test_prepared_leaf_matches_reference(fen, moves):
    state = make_state(fen, moves)
    outcome, mask = _inspect_search_leaf(state)
    reference = terminal_result(state)
    if reference is not None:
        assert (outcome.ending_reason, outcome.winner, outcome.value) == (
            reference.ending_reason, reference.winner, reference.value)
        assert mask is None
        return
    assert outcome is None
    assert mask.tobytes() == legal_mask(state).tobytes()

    class Inspect(EncodedLeafEvaluator):
        def evaluate_encoded(self, features, mask):
            from chess_rl.adapter import Evaluation
            assert features.tobytes() == encode_position(state).features.tobytes()
            assert mask.tobytes() == legal_mask(state).tobytes()
            return Evaluation(mask / mask.sum(), [0., 1., 0.], 0.)

    root = Node(state)
    expand(root, Inspect())
    assert list(root.edges) == list(np.flatnonzero(mask))


def test_fast_played_move_cutoff_counts_opening_and_preserves_search(tmp_path, saved):
    from chess_rl.selfplay import _read

    sha = _sha256(saved["path"])
    plan = fast_plan(saved["path"], sha, "cpu")
    # Start on White's 15th turn and supply that move as an opening prefix.
    job = dict(game_id="game-001", seed=4, initial_fen="7k/8/8/8/8/8/R7/K7 w - - 96 15",
               opening=["a2b2"], history_complete=False)

    def collect(name, cutoff):
        directory = tmp_path / name
        report = collect_fast(directory, plan, [job], beta=.20, sample_plies=cutoff)
        settings = _read(directory / job["game_id"] / "collection.json")
        traces = open_games(directory, report, sha)[job["game_id"]].traces
        return traces, settings

    sampled, legacy = collect("always-sample", None)
    scheduled, settings = collect("scheduled", 30)
    assert "move_temperature" not in legacy
    assert settings["move_temperature"] == dict(cutoff_ply=30, before=1, from_cutoff=0)
    assert settings["beta"] == .20 and settings["opening"] == job["opening"]
    black, white = scheduled[:2]
    assert list(black.moves_uci) == job["opening"]
    assert black == sampled[0]
    # This seed distinguishes the visit-proportional draw from the visit leader.
    assert black.played_move_id != np.argmax(black.root_visits)

    control = sampled[1]
    assert white.moves_uci == control.moves_uci and white.seed == control.seed
    assert white.beta == control.beta == .20
    assert len(white.traversals) == 128 and any(len(t.choices) > 1 for t in white.traversals)
    assert white.traversals == control.traversals  # Every chosen edge and old log probability, in order.
    assert white.root_visits == control.root_visits
    assert white.played_move_id == np.argmax(white.root_visits)
    assert white.played_move_id != control.played_move_id


def test_fast_resume_then_train_and_continue_adam(tmp_path, saved):
    from chess_rl.selfplay_batching import collector_for
    from chess_rl.training.search_ppo_collection import collect_queued_games
    sha = _sha256(saved["path"])
    plan = fast_plan(saved["path"], sha, "cpu")
    # Two independent processes, two concurrent games, and two different histories.
    plan["execution"]["games_per_worker"] = 1
    jobs = game_list(2, fixture=True)
    path = tmp_path / "fast"
    with pytest.raises(RuntimeError, match="interrupted after"):
        collect_fast(path, plan, jobs, beta=.35, stop_at=("game-001", 0))
    committed = (path / "game-001/move-0000.json").read_bytes()
    result = collect_fast(path, plan, jobs, beta=.35)
    assert (path / "game-001/move-0000.json").read_bytes() == committed
    ref_plan = plan | dict(execution=plan["execution"] | dict(workers=1, games_per_worker=2))
    with collector_for(ref_plan) as (collector, checkpoint):
        _, expected = collect_queued_games(tmp_path / "reference", ref_plan, jobs, collector, checkpoint, beta=.35)
    assert all(r["matched"] for r in compare_games(tmp_path / "reference", path, expected, result["games"]))
    games = open_games(path, result, sha)
    settings = TrainSettings(batch_size=2)
    samples = [game_samples(game)[0] for game in games.values()]
    variants = []
    for recompute in (True, False):
        model = load_inference(saved["path"]).model
        optimizer = torch.optim.Adam(model.parameters())
        gradients = {}
        optimizer.register_step_pre_hook(lambda *_: gradients.update({k: p.grad.detach().clone()
                                                                       for k,p in model.named_parameters()}))
        metrics = update_minibatch(model, optimizer, samples, clip_epsilon=.2, value_weight=1,
                                   check_behavior=True, activation_checkpointing=recompute)
        variants.append((metrics, gradients))
    compare_losses(variants[0][0], variants[1][0])
    compare_gradients(variants[0][1], variants[1][1])
    model, first = train_batch(tmp_path / "train", games, checkpoint, sha, settings,
                               stop_after_updates=1, retain=True)
    loaded = load_inference(first)
    assert all(torch.equal(t, loaded.model.state_dict()[k]) for k,t in model.state_dict().items())
    restored = restore_training(first, expected_config=loaded.config, expected_provenance=loaded.provenance,
                                expected_ppo_batch=loaded.provenance["trace_batch_sha256"])
    updated_sha = _sha256(first)
    next_games = open_games(tmp_path / "next", collect_fast(tmp_path / "next", fast_plan(first, updated_sha, "cpu"),
                                                            jobs[:1], beta=.35), updated_sha)
    _, second = train_batch(tmp_path / "train2", next_games, loaded, updated_sha, settings,
                            previous_update=restored, stop_after_updates=1, retain=True)
    payload = torch.load(second, weights_only=True)
    assert payload["training"]["progress"]["step"] == 2
    assert all(s["step"].item() == 2 for s in payload["training"]["optimizer"]["state"]["state"].values())



def test_rollout_driver_resumes_first_step_and_freezes_latest_weights(tmp_path, saved, monkeypatch):
    from types import SimpleNamespace
    from chess_rl.training import search_ppo_run as driver
    from chess_rl.selfplay import _read

    args = SimpleNamespace(directory=tmp_path, checkpoint=saved["path"], checkpoint_sha256=_sha256(saved["path"]),
                           seed=2303, beta=.20, sample_plies=30, batch_size=16, learning_rate=1e-5, games_per_rollout=1,
                           rollouts=2, device="cpu", recompute=False)
    collect = driver.collect_fast
    def short_game(folder, plan, jobs, **kwargs):
        fixture = game_list(1, fixture=True)[0]
        jobs = [job | dict(initial_fen=fixture["initial_fen"], history_complete=False) for job in jobs]
        return collect(folder, plan, jobs, **kwargs)

    monkeypatch.setattr(driver, "collect_fast", short_game)
    train = driver.train_batch
    def interrupt(*args, **kwargs):
        train(*args, **kwargs, stop_after_updates=1)
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(driver, "train_batch", interrupt)
        with pytest.raises(InterruptedError):
            driver.run_fast(args)
    first = tmp_path / "rollout-0001/training/update-000001.pt"
    committed = _sha256(first)
    manifest = _read(tmp_path / "rollouts.json")
    game_settings = _read(tmp_path / "rollout-0001/game-001/collection.json")
    assert manifest["beta"] == game_settings["beta"] == .20
    assert manifest["move_temperature"] == game_settings["move_temperature"] == dict(
        before=1, cutoff_ply=30, from_cutoff=0)
    for change in (dict(beta=.35), dict(sample_plies=None), dict(sample_plies=29)):
        with pytest.raises(ValueError, match="rollout configuration changed"):
            driver.run_fast(SimpleNamespace(**(vars(args) | change)))
    args.rollouts = 1
    driver.run_fast(args)
    args.rollouts = 2
    args.replay_mode = "prepared-root"
    from chess_rl.training import search_ppo as trainer
    prepared = []
    def counted(trace):
        prepared.append(trace.seed)
        return prepare(trace)
    prepare = trainer.prepare_move
    monkeypatch.setattr(trainer, "prepare_move", counted)
    driver.run_fast(args)
    assert _sha256(first) == committed
    first_boundary = _read(tmp_path / "rollout-0001/trained.json")
    assert not first_boundary["timing"]["fresh_rollout"]
    second = tmp_path / "rollout-0002"
    assert _read(second / "game-001/collection.json")["checkpoint_sha256"] == first_boundary["sha256"]
    boundary = _read(second / "trained.json")
    assert boundary["timing"]["fresh_rollout"] and boundary["timing"]["games"] == 1
    assert boundary["timing"]["elapsed_seconds"] == pytest.approx(
        boundary["timing"]["collection_seconds"] + boundary["timing"]["training_seconds"])
    assert len(prepared) == len(set(prepared)) == boundary["timing"]["real_moves"]
    assert _read(second / "training/training.json")["prior_optimizer_steps"] == 2
    payload = torch.load(second / "training" / boundary["checkpoint"], weights_only=True)
    assert payload["training"]["progress"]["step"] == 4


def test_cuda_ppo_checkpoint_schema_on_cpu(saved, tmp_path):
    from chess_rl.training.checkpoints import CUDA_PPO_CHECKPOINT_VERSION, CheckpointError
    from .test_cuda_support import cuda_payload

    payload = cuda_payload(saved)
    payload["version"] = CUDA_PPO_CHECKPOINT_VERSION
    training = payload["training"]
    del training["data_order"]
    payload["provenance"]["trace_batch_sha256"] = "1" * 64
    training["ppo_order"] = dict(trace_batch_sha256="1" * 64, pass_index=0, order=(1, 0), cursor=2, batch_size=2)
    path = tmp_path / "cuda-ppo.pt"
    torch.save(payload, path)
    loaded = load_inference(path)
    assert all(torch.equal(t, payload["model_state"][k]) for k, t in loaded.model.state_dict().items())
    payload["provenance"]["prior_optimizer_steps"] = 1
    torch.save(payload, path)
    with pytest.raises(CheckpointError, match="cursor/progress"):
        load_inference(path)


@pytest.mark.parametrize("allocation,count", [("6", 6), ("6(x1)", 6), ("4", 4), ("6(x2)", None), ("", None)])
def test_single_node_allocation(monkeypatch, allocation, count):
    from scripts.benchmark_search_ppo_fast import slurm_allocation

    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "6")
    monkeypatch.setenv("SLURM_JOB_CPUS_PER_NODE", allocation)
    assert slurm_allocation()["allocated_cpus"] == count
