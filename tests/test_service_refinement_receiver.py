"""Numerical receiver versus independent wide dot and source-order witness."""

import numpy as np
import pytest
import torch

from array_evidence_audit import array_identity
from post_control_batch_receiver import prepare_control
from producer_batch_receiver import prepare
from raw_winograd_frontends import transform
from service_refinement_receiver import PLANES, encode_source, replay
from winograd_column_scatter import ColumnScatter, assemble_tiles
from winograd_precision_control import encode


@pytest.mark.parametrize(
    "mode",
    (
        "service-s8-half-b8",
        "service-s8-half-b32",
        "service-s8-one-b8",
        "service-s8-one-b32",
    ),
)
def test_exact_products_and_shared_selection(mode):
    torch.set_num_threads(2)
    rng = np.random.default_rng(815)
    patches = (
        torch.from_numpy(rng.normal(size=(1, 512, 6, 6)).astype(np.float32))
        .bfloat16()
        .float()
        .numpy()
    )
    weights = rng.normal(size=(256, 512, 3, 3)).astype(np.float32)
    bias = rng.normal(size=256).astype(np.float32)
    base = prepare(weights, bias)
    prepared = prepare_control(base, mode="adaptive9-s8")
    actual = replay(patches, prepared, mode=mode, record_rows=True)
    source = transform(patches, "fp32-direct").values
    selected, _ = encode_source(source, mode=mode, record_rows=True)
    expected = np.empty_like(actual.output)
    for panel in (0, 128):
        collector = ColumnScatter(groups=2, windows=4, outputs=128)
        for group, (first, (e, _s, _r)) in enumerate(selected.items()):
            for column in range(4):
                values = []
                for coordinate in range(4):
                    plane = 4 * coordinate + column
                    bank = base.banks[panel, first, plane]
                    integer = (
                        e.codes[plane].astype(np.float64)
                        @ bank.codes.T.astype(np.float64)
                    ).astype(np.int32)
                    part = integer.astype(np.float32) * e.steps[plane, :, None]
                    values.append(part * bank.steps[None])
                collector.push(group, column, np.stack(values))
        expected[:, panel : panel + 128] = (
            assemble_tiles(collector.finish())
            + bias[None, panel : panel + 128, None, None]
        )
    np.testing.assert_array_equal(
        actual.output.view(np.uint32), expected.view(np.uint32)
    )
    entries = sum(
        r["selection"]["sparse_high_entries"] for r in actual.source_statistics
    )
    assert actual.work["padded_vector_correction_steps"] == 2 * entries
    assert actual.work["high_vectors"] == 0
    assert actual.work["source_header_logical_bytes"] == 5 * 16 * 4 * 2
    assert actual.work["source_sparse_count_and_entry_bytes"] == 2 * entries
    # An external serial work server reconstructs first-panel choices directly.
    step = 8 if "half" in mode else 4
    capacity = 8 if mode.endswith("b8") else 32
    tail = clock = 0
    for g, first in enumerate((0, 256)):
        fine = encode(source[:, :, first : first + 256], 9)
        candidate = np.count_nonzero((fine.codes < -128) | (fine.codes > 127), axis=-1)
        row = actual.source_rows[g]
        for plane in PLANES:
            for w in range(4):
                d = int(candidate[plane, w])
                keep = (
                    0 < d <= 8
                    and max(clock, tail) + d * step <= clock + capacity * step
                )
                if keep:
                    tail = max(clock, tail) + d * step
                assert row["selected_degree"][plane, w] == (d if keep else 0)
                clock += 4
        assert (
            array_identity(row["selected_degree"])
            == actual.source_statistics[g]["row_identities"]["selected_degree"]
        )
