from dataclasses import dataclass
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepared_tensor_state import describe


@dataclass
class Prepared:
    left: torch.Tensor
    right: torch.Tensor


def test_shared_storage_is_counted_once_and_padding_is_retained():
    original = torch.zeros(128, dtype=torch.int8)
    state = describe(
        {"windows": (Prepared(original[:16], original[32:48]), original[:8].clone())}
    )
    assert state["tensor_fields"] == 3
    assert state["unique_storages"] == 2
    assert state["owned_storage_bytes"] == 128 + 8
    assert state["logical_view_bytes"] == 16 + 16 + 8
    with pytest.raises(ValueError):
        describe(torch.empty(3, device="meta"))
