"""A disposable one-ply PPO cohort for attributing host and GPU time."""
import profile
import pstats
from time import perf_counter, thread_time

import torch

from chess_rl.adapter import make_state
from chess_rl.selfplay_batching import BoundEvaluator, bounded_games, collector_for
from chess_rl.training.search_ppo import collect_game


def cpu_hotspots(sample):
    stats = pstats.Stats(sample)
    rows = [dict(function=pstats.func_std_string(key), calls=calls, self_seconds=own,
                 cumulative_seconds=cumulative)
            for key, (_, calls, own, cumulative, _) in stats.stats.items() if key[0] != "profile"]
    return dict(thread_cpu_seconds=stats.total_tt,
                by_self=sorted(rows, key=lambda row: -row["self_seconds"])[:10],
                by_cumulative=sorted(rows, key=lambda row: -row["cumulative_seconds"])[:10])


def profile_window(directory, plan, jobs, beta):
    # These profilers, forward hooks and CUDA events exist only in this window.
    game_summary = None
    stages = {name: dict(wall_seconds=0., thread_cpu_seconds=0.) for name in
              ("prepare_network_input", "network_forward", "process_network_output")}
    cuda = plan["device"] == "cuda:0"
    events = []
    seen = sampled = 0
    owner_wall = 0.
    skip, limit = 8, 32

    def wrap(reference):
        def evaluate(states):
            nonlocal seen, sampled, owner_wall
            seen += 1
            if not skip < seen <= skip + limit:
                return reference(states)
            sampled += 1
            stamps = []
            if cuda:
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

            def stamp():
                stamps.append((perf_counter(), thread_time()))

            def mark_start(*_):
                stamp()
                if cuda:
                    start.record()

            def mark_end(*_):
                if cuda:
                    end.record()
                stamp()

            model = reference.checkpoint.model
            with model.register_forward_pre_hook(mark_start), model.register_forward_hook(mark_end):
                stamp()
                outputs = reference(states)
                stamp()
            if cuda:
                events.append((start, end))
            for stage, (w0, c0), (w1, c1) in zip(stages.values(), stamps[:-1], stamps[1:], strict=True):
                stage["wall_seconds"] += w1 - w0
                stage["thread_cpu_seconds"] += c1 - c0
            owner_wall += stamps[-1][0] - stamps[0][0]
            return outputs
        return evaluate

    class EndOfPly(Exception):
        pass

    def stop_after_commit(ply):
        if ply != 0:
            raise ValueError("profiling requires fresh game directories")
        raise EndOfPly()

    key = plan["checkpoint"]["sha256"]
    representative = jobs[0]["game_id"]
    with collector_for(plan, warmup_forwards=2, wrap_reference=wrap) as (collector, checkpoint):
        def play(job):
            nonlocal game_summary
            name = job["game_id"]
            with collector.game(name) as channel:
                channel.expect(key)
                evaluator = BoundEvaluator(channel, checkpoint, key)
                start = make_state(job["initial_fen"], history_complete=job["history_complete"])
                args = (directory / name, evaluator, key)
                kwargs = dict(start=start, seed=job["seed"], beta=beta, on_move=stop_after_commit)
                try:
                    if name == representative:
                        # Both the profiler and its CPU clock belong to this game thread.
                        game_cpu = profile.Profile(timer=thread_time)
                        try:
                            game_cpu.runcall(collect_game, *args, **kwargs)
                        finally:
                            game_summary = cpu_hotspots(game_cpu)
                    else:
                        collect_game(*args, **kwargs)
                except EndOfPly:
                    return name
                raise RuntimeError("profiling window missed the first committed move")

        before = perf_counter()
        completed = list(bounded_games(jobs, plan["execution"]["games_per_worker"], play))
        wall = perf_counter() - before
        metrics = collector.metrics
    if cuda:
        torch.cuda.synchronize()
    return dict(opening_moves=len(completed), wall_seconds=wall, queue=metrics,
                mean_queue_wait_ms=1000 * metrics["queue_seconds"] / metrics["requests"],
                profiled_game=representative, game_thread=game_summary,
                owner_forwards_skipped=min(skip, seen), owner_forwards_profiled=sampled,
                owner_sample_wall_seconds=owner_wall, owner_stages=stages,
                network_cuda_ms=sum(start.elapsed_time(end) for start, end in events) if events else None)
