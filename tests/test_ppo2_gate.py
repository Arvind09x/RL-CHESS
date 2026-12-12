import pytest
import torch

from chess_rl.training.ppo2_gate import check_operations


def test_operator_preflight():
    enabled = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        with pytest.raises(ValueError, match="deterministic"):
            check_operations("cpu")
        torch.use_deterministic_algorithms(True)
        check_operations("cpu")
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn)
