"""Fixed-shape inference and single-game shared memory for independent search workers."""
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from chess_rl.adapter import Evaluation
from chess_rl.contracts import FEATURE_SHAPE, MOVE_COUNT
from chess_rl.model.relative import RelativeQKV
from chess_rl.search.puct import EncodedLeafEvaluator
from chess_rl.search.real_evaluator import FixedInputBuffers


def leaf_storage(ctx):
    return (ctx.RawArray("f", int(np.prod(FEATURE_SHAPE))), ctx.RawArray("B", MOVE_COUNT),
            ctx.RawArray("f", MOVE_COUNT + 3))


def decode_leaf(row):
    wdl = row[MOVE_COUNT:]
    # Evaluation owns a copy, so the inference slot can reuse this row.
    return Evaluation(row[:MOVE_COUNT], wdl, float(wdl[0] - wdl[2]))


class LeafSlot(EncodedLeafEvaluator):
    """One writer on each side. A reply transfers the output row to the worker."""
    def __init__(self, pipe, storage, checkpoint_id, sha=None):
        self.pipe = pipe
        self.sha = sha
        self.features = np.frombuffer(storage[0], np.float32).reshape(FEATURE_SHAPE)
        self.mask = np.frombuffer(storage[1], np.bool_)
        self.output = np.frombuffer(storage[2], np.float32)
        self.checkpoint = SimpleNamespace(checkpoint_id=checkpoint_id)

    def evaluate_encoded(self, features, mask):
        self.features[:] = features
        self.mask[:] = mask
        stamp = monotonic()
        self.pipe.send(("leaf", stamp if self.sha is None else (self.sha, stamp)))
        if self.pipe.recv() != "ready":
            raise RuntimeError("unexpected inference reply")
        return decode_leaf(self.output)


class FrozenOwner:
    def __init__(self, checkpoint, size):
        # Forward is already inference-only. Preserve the reference parameter flags:
        # PyTorch consults them when dispatching the strided promotion projection.
        self.model = checkpoint.model.eval()
        for module in self.model.modules():
            if isinstance(module, RelativeQKV):
                module.requires_grad_(False)
                module.freeze_expansions()
        self.inputs = FixedInputBuffers(next(self.model.parameters()), size)
        self.output = torch.empty(size, MOVE_COUNT + 3, dtype=torch.float32)
        self.device_output = self.output.to(next(self.model.parameters()))

    @torch.inference_mode()
    def forward(self, rows):
        features, masks = self.inputs.prepare_encoded(rows, len(rows))
        logits, wdl = self.model(features)
        if logits.shape != masks.shape or wdl.shape != (len(masks), 3):
            raise ValueError("unexpected frozen model output shape")
        logp = torch.log_softmax(logits.masked_fill(~masks, -torch.inf), dim=1)
        valid = (torch.isfinite(logits).all() & torch.isfinite(wdl).all()
                 & masks.any(dim=1).all() & (torch.isfinite(logp) | ~masks).all())
        if not bool(valid):
            raise ValueError("invalid frozen network logits or legal support")
        torch.cat((logp.exp(), wdl.softmax(dim=1)), dim=1, out=self.device_output)
        self.output.copy_(self.device_output)
        return self.output[:len(rows)].numpy()
