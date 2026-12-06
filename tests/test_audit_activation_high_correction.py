from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_activation_high_correction import canonical_source, route_ledger
from headroom_window_probe import source, transformed
from producer_exact_winograd import tile_major
from winograd_headroom_policy import reconcile


def test_independent_source_reconstructs_every_coarse_code_and_exponent():
    rng = np.random.default_rng(413)
    patches = rng.normal(size=(2, 257, 6, 6)).astype(np.float32)
    patches *= np.exp2(rng.integers(-4, 5, size=(2, 1, 6, 6))).astype(np.float32)
    patches = torch.from_numpy(patches).to(torch.bfloat16).float().numpy()
    _, _, q, metadata, _ = source(patches)
    for h in (0, 1, 2, 6):
        aligned, e = reconcile(q, metadata[3], h)
        coefficients, reference = transformed(aligned, e)
        actual, actual_e = canonical_source(patches, h)
        np.testing.assert_array_equal(actual, tile_major(coefficients, 2, planes=True))
        np.testing.assert_array_equal(actual_e, tile_major(reference, 2, planes=True))


def test_route_ledger_charges_reused_source_packet_once_and_each_output_panel():
    left = np.ones((16, 2, 256), np.int32)
    left[0, 0, 3] = 513
    result = route_ledger(left, panels=3, threshold=1)
    assert result["matrix_low_vectors"] == 96 and result["matrix_high_vectors"] == 0
    assert (
        result["sparse_correction_vectors"] == 3
        and result["padded_vector_correction_steps"] == 3
    )
    assert result["source_sparse_rows"] == result["source_sparse_entries"] == 1
    assert result["source_sparse_count_and_entry_bytes"] == 4
    assert result["maximum_sparse_coefficient"] == 2
