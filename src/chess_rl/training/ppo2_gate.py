"""Device-local deterministic operator guard for accelerated launch."""
import torch

from chess_rl.search.vector_ppo import chronological_prefix


def check_operations(device):
    if (not torch.are_deterministic_algorithms_enabled()
            or torch.is_deterministic_algorithms_warn_only_enabled()
            or torch.get_default_dtype() != torch.float32
            or torch.get_float32_matmul_precision() != "highest"):
        raise ValueError("strict deterministic FP32 runtime required")
    if device == "cuda:0" and (torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32):
        raise ValueError("disable TF32")

    def execute():
        # Force repeated source indices in both forward and backward, including
        # the longest possible history of a single revisited terminal edge.
        x = torch.arange(257, dtype=torch.float64, device=device).requires_grad_()
        indices = torch.arange(128 * 8, device=device) % 257
        grouped = x.index_select(0, indices).reshape(8, 128)
        prefix = chronological_prefix(grouped)
        selected = torch.arange(128, device=device).remainder(8)
        gathered = prefix.index_select(0, selected)
        y = gathered.gather(1, torch.arange(128, device=device)[:, None])
        return y.detach(), torch.autograd.grad(y.sum(), x)[0]

    first = execute()
    second = execute()
    if not all(torch.equal(a, b) for a, b in zip(first, second)):
        raise ValueError("nondeterministic replay operations")
