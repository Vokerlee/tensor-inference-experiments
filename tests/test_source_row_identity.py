"""Per-row proof instrumentation must not change arithmetic or hardware work."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import coherent46_receiver as complex_receiver
import f4_integer_receiver as real_receiver
from source_row_identity import identify_rows


def test_shared_and_per_piece_scales_have_identical_canonical_row_identity():
    codes = np.arange(2 * 3 * 7, dtype=np.int8).reshape(2, 3, 7)
    shared = np.array([0.25, 1, 2], np.float32)
    expected = identify_rows(codes, shared)
    assert expected == identify_rows(codes, np.broadcast_to(shared, (2, 3)))
    for row in range(3):
        assert (
            identify_rows(codes[:, row : row + 1], shared[row : row + 1])
            == expected[row : row + 1]
        )
    with pytest.raises(ValueError):
        identify_rows(codes, np.ones(2, np.float32))


@pytest.mark.parametrize("receiver", [complex_receiver, real_receiver])
def test_diagnostic_row_hashes_leave_complete_output_and_work_unchanged(receiver):
    torch.set_num_threads(2)
    rng = np.random.default_rng(42)
    x = (
        torch.from_numpy(rng.standard_normal((3, 32, 6, 6), dtype=np.float32))
        .bfloat16()
        .float()
        .numpy()
    )
    w = (
        torch.from_numpy(rng.standard_normal((7, 32, 3, 3), dtype=np.float32))
        .bfloat16()
        .float()
        .numpy()
    )
    options = dict(
        state_format="fp16",
        inverse_layout="packed-column" if receiver is complex_receiver else "column",
    )
    prepared = receiver.prepare(w)
    before = receiver.replay(x, prepared, **options)
    diagnostic = receiver.replay(x, prepared, record_source_rows=True, **options)
    np.testing.assert_array_equal(
        before.output.view(np.uint32), diagnostic.output.view(np.uint32)
    )
    assert before.work == diagnostic.work
    for index in range(3):
        single = receiver.replay(
            x[index : index + 1], prepared, record_source_rows=True, **options
        )
        np.testing.assert_array_equal(
            single.output.view(np.uint32),
            before.output[index : index + 1].view(np.uint32),
        )
        full = diagnostic.source_statistics[0]
        part = single.source_statistics[0]
        if receiver is complex_receiver:
            assert [orbit["row_identities"][index] for orbit in full["orbits"]] == [
                orbit["row_identities"][0] for orbit in part["orbits"]
            ]
        else:
            assert full["row_identities"][index] == part["row_identities"][0]
