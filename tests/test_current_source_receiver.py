from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from affine_f2_source_provider import CurrentSource
from array_evidence_audit import round_bf16
from compact_f2_source_cache import prepare
from probe_streaming_f2_receiver import receive


@pytest.mark.parametrize("mode", ["direct", "column"])
@pytest.mark.parametrize("inverse", ["early", "late"])
@pytest.mark.parametrize("groups", [1, 2])
def test_receiving_bits_and_complete_work_with_repeated_source_preparation(
    mode, inverse, groups
):
    rng = np.random.default_rng(42)
    patches = round_bf16(rng.normal(size=(1, 256 * groups, 6, 6)).astype(np.float32))
    cache = prepare(patches, im2col_reserve_bytes=0)
    weights = rng.integers(-127, 128, size=(16, 256 * groups, 256), dtype=np.int8)
    scales = np.ldexp(np.ones((groups, 16, 256), np.float32), -10)
    bias = rng.normal(size=256).astype(np.float32)
    expected, old_work, old_panels = receive(
        cache, weights, scales, bias, row_mode=inverse
    )
    source = CurrentSource(
        patches, mode=mode, inverse=inverse, panels=2, im2col_reserve_bytes=0
    )
    actual, work, panels = receive(
        cache, weights, scales, bias, row_mode=inverse, current_source=source
    )
    record = source.finish()
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
    for key in ("source_range_values", "source_division_values", "range_rows"):
        old_work[key] *= 2
        assert work[key] == record[key]
    assert work == old_work
    assert panels == old_panels
