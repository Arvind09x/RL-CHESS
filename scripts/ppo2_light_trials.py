"""Fixed two-pass sample and disposable trainer state for PPO-2 timings."""
from dataclasses import asdict, dataclass, replace
import random
from time import perf_counter

import numpy as np
import torch

from chess_rl.evaluation.matches import digest
from chess_rl.search.prepared_ppo import prepare_move
from chess_rl.training.checkpoints import load_inference
from chess_rl.training.ppo2_run import Options
from chess_rl.training.ppo2_update import update_owner
from chess_rl.training.search_ppo import batch_identity, game_samples, shuffled_order
from scripts.benchmark_search_ppo_replay import ADAM
from scripts.ppo2_baseline import P

SIZES = (1, 2, 4, 8, 16)
SETTINGS = Options().settings


@dataclass(frozen=True)
class Variant:
    size: int = 1
    cache: str = "prepared"
    reduce_sync: bool = False
    reuse_tables: bool = False

    def flags(self):
        return dict(reduce_sync=self.reduce_sync, reuse_tables=self.reuse_tables)

    @property
    def label(self):
        name = "prepared" if self.cache == "prepared" else f"{self.cache}-{self.size}"
        return name + ("-sync" if self.reduce_sync else "") + ("-tables" if self.reuse_tables else "")


FOCUS = [Variant(4, "compressed", sync, tables)
         for sync, tables in ((False, False), (True, False), (False, True), (True, True))]
BASE = Variant()
SCREEN = [BASE] + [Variant(n, "compressed") for n in SIZES]


def sample_games(games, real, limit=6, *, rows=16):
    pool, targets = [], []
    for name, game in sorted(games.items()):
        for ply, sample in enumerate(game_samples(game, gae_lambda=SETTINGS.gae_lambda)):
            if sample.collection_batch_size != rows:
                raise ValueError(f"{name}/{ply} expected {rows} recorded rows")
            targets.append(dict(index=len(pool), game_id=name, ply=ply, advantage=sample.advantage,
                                white=sample.white, outcome_class=sample.outcome_class))
            pool.append(sample)
    n = SETTINGS.batch_size if real else limit
    if not 1 <= n <= min(len(pool), SETTINGS.batch_size):
        raise ValueError(f"need {n} moves, found {len(pool)}")
    identity = batch_identity(games)

    def order(count, epoch):
        return shuffled_order(identity, count, SETTINGS.shuffle_seed, epoch, SETTINGS.batch_size).order

    first = list(order(len(pool), 0)[:n])
    second = [first[i] for i in order(n, 1)]
    if n > 1 and first == second:
        second = second[1:] + second[:1]
    description = dict(batch=identity, pool=len(pool), targets_sha256=digest(targets), indices=[first, second],
                       selected=[targets[i] for i in first], settings=asdict(replace(SETTINGS, leaf_batch_size=rows)),
                       initial_adam_state="empty")
    return description, [[pool[i] for i in indices] for indices in (first, second)]


def fresh(device, checkpoint=P):
    random.seed(2303)
    np.random.seed(2303)
    torch.manual_seed(2303)
    model = load_inference(checkpoint, device=device).model
    return model, torch.optim.Adam(model.parameters(), **ADAM)


def sync_time(device):
    if device == "cuda:0":
        torch.cuda.synchronize()
    return perf_counter()


def options(epoch, rows=16):
    return dict(leaf_batch_size=rows, clip_epsilon=SETTINGS.clip_epsilon, value_weight=SETTINGS.value_weight,
                check_behavior=epoch == 0, activation_checkpointing=False, timing={})


def trial(batches, variant, device, limits, *, checkpoint=P):
    """Include preparation pool startup, both updates and worker shutdown. Never save a model."""
    model, adam = fresh(device, checkpoint)
    prepared = variant == BASE
    trainer = "prepared" if prepared else "vectorized"
    passes, cache = [], {}
    start = sync_time(device)
    with update_owner(trainer, variant.size, dense=variant.cache == "dense", **limits) as update:
        for epoch, batch in enumerate(batches):
            tick = sync_time(device)
            opts = options(epoch, batch[0].collection_batch_size)
            timing = opts["timing"]
            if prepared:
                for s in batch:
                    if id(s) not in cache:
                        cache[id(s)] = prepare_move(s.trace)
                opts["prepared"] = [cache[id(s)] for s in batch]
                timing.update(preparation_seconds=perf_counter() - tick, cache_hits=epoch * len(batch),
                              cache_misses=len(cache), cache_evictions=0)
            else:
                opts.update(variant.flags())
            metrics = update(model, adam, batch, **opts)
            elapsed = sync_time(device) - tick
            passes.append(dict(seconds=elapsed, metrics=metrics, timing=timing))
    seconds = sync_time(device) - start
    if len(passes) != 2 or not adam.state or any(s["step"].item() != 2 for s in adam.state.values()):
        raise ValueError("expected exactly two Adam steps")
    return dict(seconds=seconds, passes=passes, moves_per_second=sum(map(len, batches)) / seconds)
