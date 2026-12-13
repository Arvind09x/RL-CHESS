"""Q/K/V relative operations ported from the pinned Leela training fork.

Source: daniel-monroe/lczero-training, tf/tfprocess.py:83–91,285–341,
1960–2007 at 7b3ee3fcdb49d8abeb034718935b099134c11882.
Copyright (C) 2017–2018 Gian-Carlo Pascutto; Daniel Monroe and Leela contributors.
GPL-3.0-or-later: docs/notices/lczero-tfprocess-header.txt.
Local changes: PyTorch, logical [head, displacement, depth] tables and indexed
selection instead of the dense one-hot factorizer. No position-only cross term.
"""
from contextlib import contextmanager

import torch
from torch import nn


class RelativeQKV(nn.Module):
    """Three independent zero tables; R[h,r,d] = upstream[d*8+h,r]."""

    def __init__(self, *, device="cpu", dtype=torch.float32):
        super().__init__()
        factory = {"device": device, "dtype": dtype}
        self.q = nn.Parameter(torch.zeros(8, 225, 32, **factory))
        self.k = nn.Parameter(torch.zeros(8, 225, 32, **factory))
        self.v = nn.Parameter(torch.zeros(8, 225, 32, **factory))
        squares = torch.arange(64, device=device)
        rank, file = squares // 8, squares % 8
        # Query minus key for BOTH content terms, including the key operand.
        index = 15 * (rank[:, None] - rank[None, :] + 7)
        index = index + file[:, None] - file[None, :] + 7
        self.register_buffer("index", index, persistent=False)

    def freeze_expansions(self):
        """Only used on the private, immutable collection model."""
        if any(p.requires_grad for p in self.parameters()):
            raise RuntimeError("expanded relative tables require frozen parameters")
        self._expanded = tuple(table[:, self.index] for table in (self.q, self.k, self.v))

    def logits(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """Unscaled q_i·U_delta + k_j·T_delta, [B,8,64,64]."""
        q_table, k_table = (self._expanded[:2] if hasattr(self, "_expanded") else
                            (self.q[:, self.index], self.k[:, self.index]))
        return (torch.einsum("bhid,hijd->bhij", q, q_table)
                + torch.einsum("bhjd,hijd->bhij", k, k_table))

    def values(self, probability: torch.Tensor) -> torch.Tensor:
        """sum_j alpha[i,j] V_delta, using the same dropped probabilities."""
        table = self._expanded[2] if hasattr(self, "_expanded") else self.v[:, self.index]
        return torch.einsum("bhij,hijd->bhid", probability, table)


@contextmanager
def replay_tables(model):
    """Share differentiable gathers only during one owner's microbatch forwards.

    Backward follows the graph edges after the temporary attributes are removed.
    Never shadow a frozen collector, nest scopes, or leave a partial cache on OOM.
    """
    if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        raise RuntimeError("relative replay requires autograd")
    installed = []
    try:
        for layer in model.modules():
            if isinstance(layer, RelativeQKV):
                tables = layer.q, layer.k, layer.v
                if hasattr(layer, "_expanded") or not all(p.requires_grad for p in tables):
                    raise RuntimeError("expected uncached trainable relative tables")
                layer._expanded = tuple(t[:, layer.index] for t in tables)
                installed.append(layer)
        yield
    finally:
        for layer in installed:
            del layer._expanded
