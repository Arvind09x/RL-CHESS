"""T04 checkpoint-backed batched evaluation using shared adapter semantics.

Import this optional-Torch module explicitly; dummy search remains Torch-free.
The evaluator owns its T02-loaded model and never restores training RNG.
"""
from collections.abc import Sequence

import numpy as np
import torch

from chess_rl.adapter import (ChessState, Evaluation, TerminalResult,
                              encode_position, legal_mask, make_state, terminal_result)
from chess_rl.contracts import MOVE_COUNT, WDL_ORDER
from chess_rl.tensor_ops import finite_matrix, legal_policy_probs, validate_legal_support
from chess_rl.training.checkpoints import ModelConfig, load_inference


def network_inputs(parameter, states):
    """Prepare a fresh feature tensor and legal mask in the model's dtype and device."""
    masks = torch.from_numpy(np.stack([legal_mask(state) for state in states])).to(parameter.device)
    features = torch.from_numpy(np.stack([encode_position(state).features for state in states])).to(parameter)
    return features, masks


class FixedInputBuffers:
    """Scratch space for one serialized inference owner. Returned tensors last until the next fill."""

    def __init__(self, parameter, size):
        if type(size) is not int or size < 1:
            raise ValueError("fixed input size must be positive")
        pad = make_state()
        self.pad_features = encode_position(pad).features
        self.pad_mask = legal_mask(pad)
        self.host_features = np.repeat(self.pad_features[None], size, axis=0)
        self.host_masks = np.repeat(self.pad_mask[None], size, axis=0)
        self.feature_source = torch.from_numpy(self.host_features)
        self.mask_source = torch.from_numpy(self.host_masks)
        self.features = self.feature_source.to(parameter)
        self.masks = self.mask_source.to(parameter.device)

    def prepare(self, states):
        rows = ((encode_position(s).features, legal_mask(s)) for s in states)
        return self.prepare_encoded(rows, len(states))

    def prepare_encoded(self, rows, fill):
        if not 0 < fill <= len(self.features):
            raise ValueError("real inputs must fit the fixed network batch")
        for i, (features, mask) in enumerate(rows):
            self.host_features[i] = features
            self.host_masks[i] = mask
        # Restore the whole suffix even after a previous full batch or an interrupted encode.
        self.host_features[fill:] = self.pad_features
        self.host_masks[fill:] = self.pad_mask
        self.features.copy_(self.feature_source)
        self.masks.copy_(self.mask_source)
        return self.features, self.masks


def nonterminal_probabilities(model, states):
    """Differentiable replay needs inputs whose storage survives until backward."""
    return _probabilities(model, *network_inputs(next(model.parameters()), states))


def _probabilities(model, features, masks):
    priors, wdl, _ = policy_and_value(model, features, masks)
    return priors, wdl, masks


def policy_and_value(model, features, masks, *, checks=None):
    """Shared differentiable forward, including the raw outcome logits."""
    if checks is None:
        validate_legal_support(masks)
        model.eval()
    elif model.training:
        raise ValueError("deferred replay requires an eval-mode owner")
    policy_logits, wdl_logits = model(features)
    if checks is None:
        finite_matrix(policy_logits, "policy logits", MOVE_COUNT)
    finite_matrix(wdl_logits, "WDL logits", len(WDL_ORDER), checks=checks)
    # In deferred replay the normalizer owns both support and raw policy checks.
    priors = legal_policy_probs(policy_logits, masks, checks=checks, width=MOVE_COUNT)
    if policy_logits.shape[0] != len(features) or wdl_logits.shape[0] != len(features):
        raise ValueError("model output batch must match nonterminal inputs")
    return priors, torch.softmax(wdl_logits, dim=1), wdl_logits


class RealEvaluator:
    """Callable search evaluator with ``evaluate(states)`` in original order.

    Checkpoints use the shared combined M06 loader; device defaults to CPU.
    Public adapter results own float32 arrays, including for float64 inference.
    Nonterminal states share one forward call per invocation. No model work is
    performed for empty or entirely terminal input. A caller must serialize
    access to this owned model and avoid changing its parameters/configuration.
    """

    def __init__(self, checkpoint_path, *, expected_config: ModelConfig | None = None, device="cpu",
                 fixed_batch_size=None):
        self.checkpoint = load_inference(checkpoint_path, expected_config=expected_config, device=device)

        self.input_buffers = (None if fixed_batch_size is None else
                              FixedInputBuffers(next(self.checkpoint.model.parameters()), fixed_batch_size))

    def __call__(self, states: Sequence[ChessState]) -> list[Evaluation | TerminalResult]:
        return self.evaluate(states)

    def evaluate(self, states: Sequence[ChessState]) -> list[Evaluation | TerminalResult]:
        # Complete adjudication before any encoding or model work. Rule queries
        # and feature history inspection are owned by the accepted adapter.
        results = []
        pending = []
        for index, state in enumerate(states):
            terminal = terminal_result(state)
            results.append(terminal)
            if terminal is None:
                pending.append((index, state))
        if not pending:
            return results

        with torch.inference_mode():
            model = self.checkpoint.model
            real = [state for _, state in pending]
            if self.input_buffers is None:
                priors, wdl, _ = nonterminal_probabilities(model, real)
            else:
                priors, wdl, _ = _probabilities(model, *self.input_buffers.prepare(real))
            priors = priors.to(device="cpu", dtype=torch.float32).numpy()
            wdl = wdl.to(device="cpu", dtype=torch.float32).numpy()
            for row, (index, _) in enumerate(pending):
                results[index] = Evaluation(priors[row], wdl[row],
                                            float(wdl[row, 0] - wdl[row, 2]))
        return results
