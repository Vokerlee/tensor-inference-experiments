"""Native provider, current source identities and literal typed recurrence."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coherent46_receiver import PEAK_FIELDS, execution_order, prepare, replay
from complex_winograd import ORBITS


@pytest.mark.parametrize("format", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("zero", [False, True])
@pytest.mark.parametrize("layout", ["ordered-column", "ordered-column-rows"])
def test_native_column_order_matches_global_packed_words_and_source_headers(
    format, zero, layout
):
    torch.set_num_threads(2)
    rng = np.random.default_rng(42)

    def values(shape):
        x = rng.standard_normal(shape, dtype=np.float32) * np.float32(0.125)
        if zero:
            x[:] = 0
        return torch.from_numpy(x).bfloat16().float().numpy()

    patches = values((3, 257, 6, 6))
    prepared = prepare(
        values((129, 257, 3, 3)), values((129,)), weight_guard="sum-aware"
    )
    options = dict(
        source_guard="sum-aware", state_format=format, record_source_rows=True
    )
    old = replay(patches, prepared, inverse_layout="packed-column", **options)
    new = replay(patches, prepared, inverse_layout=layout, **options)
    np.testing.assert_array_equal(
        new.output.view(np.uint32), old.output.view(np.uint32)
    )
    assert new.source_statistics == old.source_statistics
    assert new.partials == old.partials == []
    assert {
        key: value for key, value in new.work.items() if key not in PEAK_FIELDS
    } == {key: value for key, value in old.work.items() if key not in PEAK_FIELDS}
    assert (
        new.work["peak_coordinate_accumulator_bytes"] * 3
        == old.work["peak_coordinate_accumulator_bytes"]
    )
    assert (
        new.work["peak_internal_result_workspace_bytes"]
        < old.work["peak_internal_result_workspace_bytes"]
    )


def test_execution_descriptor_preserves_k_identifiers_and_canonical_coverage():
    order = execution_order(513, "ordered-column")
    assert order == execution_order(513, "ordered-column-rows")
    assert [(column, first) for column, first, _ in order] == [
        (column, first) for column in (0, 1, 2, 3, 5) for first in (0, 256, 512)
    ]
    for first in (0, 256, 512):
        coverage = [
            orbit for _, group, orbits in order if group == first for orbit in orbits
        ]
        assert sorted(coverage) == sorted(ORBITS)
    for layout in ("legacy", "packed-column"):
        assert execution_order(513, layout) == tuple(
            (None, first, ORBITS) for first in (0, 256, 512)
        )
    with pytest.raises(ValueError):
        execution_order(0, "ordered-column")
