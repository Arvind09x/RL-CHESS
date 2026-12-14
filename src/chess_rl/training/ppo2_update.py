"""Opt-in update dispatch. The prepared path has no dependency on vector replay."""
from contextlib import nullcontext
from functools import partial
from math import isfinite

import torch

from .search_ppo import update_minibatch


def update_owner(trainer, microbatch, *, reduce_sync=False, reuse_tables=False, **limits):
    if trainer == "prepared":
        if reduce_sync or reuse_tables:
            raise ValueError("reduced sync and table reuse require vectorized replay")
        return nullcontext(log_norm(update_minibatch))
    if trainer != "vectorized":
        raise ValueError("unknown trainer")
    from .vector_ppo import Preparation, vector_update
    from contextlib import contextmanager

    @contextmanager
    def owner():
        with Preparation(**limits) as preparation:
            yield log_norm(partial(vector_update, preparation=preparation, microbatch=microbatch,
                                   reduce_sync=reduce_sync, reuse_tables=reuse_tables))
    return owner()


def log_norm(update):
    def checked(model, optimizer, *args, **kwargs):
        norms = []

        def before_step(*_):
            # Keep one host transfer and skip an unused terminal-only WDL head.
            parts = {name: p.grad.detach().double().norm()
                     for name, p in model.named_parameters() if p.grad is not None}
            values = [torch.stack(list(parts.values())).norm()]
            if kwargs["value_weight"] == 0:
                wdl = [v for k, v in parts.items() if k.startswith("wdl_head.")]
                values.append(torch.stack(wdl).norm() if wdl else values[0].new_zeros(()))
            norm = torch.stack(values).tolist()
            if not all(map(isfinite, norm)):
                raise ValueError("nonfinite gradient norm")
            norms.append(norm)

        with optimizer.register_step_pre_hook(before_step):
            result = update(model, optimizer, *args, **kwargs)
        norm, = norms
        if len(norm) == 2:
            result["value_head_gradient_norm"] = norm[1]
        return result | dict(global_gradient_norm=norm[0])
    return checked
