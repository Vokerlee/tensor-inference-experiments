from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.mark.parametrize(
    "arithmetic,mean",
    [("reference", "none"), ("reference", "valid"), ("fp32", "valid")],
)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_ragged_adapter_reuses_classification_over_N_and_keeps_source_identity(
    arithmetic, mean, device
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.5)
    from ragged_affine_projection import prepare_weights, project
    from sparse_high_receiver import Receiver

    rng = np.random.default_rng(9074)
    x = torch.from_numpy(rng.standard_normal((17, 320)).astype(np.float32)).to(device)
    weights = prepare_weights(
        rng.standard_normal((147, 320)).astype(np.float32),
        rng.standard_normal(147).astype(np.float32),
    )
    expected, old = project(x, weights, bits=9, arithmetic=arithmetic, mean=mean)
    for limit in (0, 1, 2, 4):
        receiver = Receiver(limit=limit)
        actual, record = project(
            x, weights, bits=9, arithmetic=arithmetic, mean=mean, receiver=receiver
        )
        np.testing.assert_array_equal(
            actual.cpu().numpy().view(np.uint32), expected.cpu().numpy().view(np.uint32)
        )
        for field in [
            "source_grid_sha256",
            "offset_metadata_sha256",
            "weight_grid_sha256",
        ]:
            assert record[field] == old[field]
        work = record["receiver_work"]
        assert work["sources"]["contexts"] == 2 and work["sources"]["rows"] == 34
        assert sum(work["sources"]["raw_degree_histogram"]) == 34
        assert work["products"]["logical_low_array_vectors"] == 68
        assert record["logical_low_dot_row_vectors"] == 68
        assert record["host_high_dot_calls"] <= 4
        assert record["host_low_dot_row_vectors"] == (128 if device == "cuda" else 68)
