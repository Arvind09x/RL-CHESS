"""Opt-in update dispatch. The prepared path has no dependency on vector replay."""
from contextlib import nullcontext
from functools import partial
from math import isfinite

import torch

from .search_ppo import update_minibatch


def update_owner(trainer, microbatch, **limits):
    if trainer == "prepared":
        return nullcontext(log_norm(update_minibatch))
    if trainer != "vectorized":
        raise ValueError("unknown trainer")
    from .vector_ppo import Preparation, vector_update
    from contextlib import contextmanager

    @contextmanager
    def owner():
        with Preparation(**limits) as preparation:
            yield log_norm(partial(vector_update, preparation=preparation, microbatch=microbatch))
    return owner()


def log_norm(update):
    def checked(model, optimizer, *args, **kwargs):
        norms = []

        def before_step(*_):
            norm = torch.stack([p.grad.detach().double().norm() for p in model.parameters()]).norm().item()
            if not isfinite(norm):
                raise ValueError("nonfinite gradient norm")
            norms.append(norm)

        with optimizer.register_step_pre_hook(before_step):
            result = update(model, optimizer, *args, **kwargs)
        norm, = norms
        return result | dict(global_gradient_norm=norm)
    return checked
