"""Reject corrupt prefix bits, read masks, query identities and byte counts."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_winograd_prefix_refinement import check_operator
from probe_winograd_prefix_refinement import probe


@pytest.mark.parametrize(
    "damage", [None, "prefix", "needed", "fetched", "identity", "bytes"]
)
def test_independent_replay_and_corruption_rejection(damage):
    x = np.zeros((1, 32, 6, 6), np.float32)
    x[:, 0, 1:, 1:] = 127
    x[:, 1, 1:, 1:] = np.float32(0.125)
    op = dict(input_shape=[1, 32, 8, 8], output_shape=[1, 128, 8, 8])
    selected = np.array([0], np.int64)
    record, arrays = probe(x, op, selected)
    row = record["rows"][0]
    tag = "header-q8-nhwc-2"
    if damage == "prefix":
        arrays["payload"].flat[0] ^= 1
    elif damage == "needed":
        arrays[tag + "-needed"].flat[0] ^= 1
    elif damage == "fetched":
        arrays[tag + "-fetched"].flat[0] ^= 1
    elif damage == "identity":
        row["code_identity"]["sha256"] = "0" * 64
    elif damage == "bytes":
        row["backing_refinement_bytes"] += 2
    if damage:
        with pytest.raises(AssertionError):
            check_operator(record, arrays, x, selected, op)
    else:
        assert check_operator(record, arrays, x, selected, op) == 36
