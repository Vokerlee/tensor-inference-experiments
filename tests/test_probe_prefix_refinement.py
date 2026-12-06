from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_prefix_refinement import receiving_counts


def test_short_k_metadata_reuses_padding_and_zero_weights_gate_repairs():
    q = np.array([[[255, 0, 1], [0, 0, 0]]], np.int32)
    w = np.ones((1, 3, 129), np.int8)
    lengths = np.array([[6, 5]], np.uint16)
    actual = receiving_counts(q, w, lengths)
    assert actual == dict(
        matrix_vectors=2,
        padded_low_input_bytes=512,
        repeated_header_bytes=12,
        repair_opportunities=129,
        nonzero_weight_repair_products=129,
        conditional_compact_tail_inband_transactions=2,
    )
    w[:, 0, :] = 0
    changed = receiving_counts(q, w, lengths)
    assert changed["repair_opportunities"] == 129
    assert changed["nonzero_weight_repair_products"] == 0
