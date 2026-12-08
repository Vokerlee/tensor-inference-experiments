"""Native product/encoding identity and full first-write typed inverse paths."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coherent46_receiver import PEAK_FIELDS, prepare, replay


@pytest.mark.parametrize("format", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize(
    "layout", ["packed-column", "ordered-column", "ordered-column-rows"]
)
@pytest.mark.parametrize("zero", [False, True])
def test_first_write_keeps_native_codes_products_inverse_and_output_words(
    format, layout, zero
):
    torch.set_num_threads(2)
    rng = np.random.default_rng(815)

    def values(shape):
        data = rng.standard_normal(shape, dtype=np.float32) * np.float32(0.125)
        if zero:
            data[:] = 0
        return torch.from_numpy(data).bfloat16().float().numpy()

    patches = values((3, 257, 6, 6))
    prepared = prepare(
        values((129, 257, 3, 3)), values((129,)), weight_guard="sum-aware"
    )
    settings = dict(
        source_guard="sum-aware",
        state_format=format,
        inverse_layout=layout,
        record_source_rows=True,
    )
    baseline = replay(patches, prepared, **settings)
    first = replay(patches, prepared, **settings, state_initialization="first-write")
    np.testing.assert_array_equal(
        first.output.view(np.uint32), baseline.output.view(np.uint32)
    )
    assert first.source_statistics == baseline.source_statistics
    count = 36 * 3 * 129
    width = 4 if format == "fp32" else 2
    assert first.work["coordinate_first_write_values"] == count
    assert first.work["coordinate_state_initialization_bytes"] == 0
    assert (
        first.work["coordinate_state_read_bytes"]
        == baseline.work["coordinate_state_read_bytes"] - count * width
    )
    assert first.work["coordinate_state_to_fp32_values"] == baseline.work[
        "coordinate_state_to_fp32_values"
    ] - count * (format != "fp32")
    assert first.work["coordinate_state_add_values"] == count
    changed = {
        "coordinate_state_initialization_bytes",
        "coordinate_state_read_bytes",
        "coordinate_state_to_fp32_values",
    }
    assert {
        k: v for k, v in baseline.work.items() if k not in changed | set(PEAK_FIELDS)
    } == {
        k: v
        for k, v in first.work.items()
        if k in baseline.work and k not in changed | set(PEAK_FIELDS)
    }


def test_legacy_complex_path_does_not_silently_accept_first_write():
    prepared = prepare(np.zeros((1, 1, 3, 3), np.float32), None)
    with pytest.raises(ValueError):
        replay(
            np.zeros((1, 1, 6, 6), np.float32),
            prepared,
            state_initialization="first-write",
        )
