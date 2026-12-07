from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from affine_f2_source_provider import CurrentSource, footprint
from array_evidence_audit import round_bf16
from compact_f2_source_cache import prepare
from probe_streaming_f2_receiver import receive


@pytest.mark.parametrize("mode", ["direct", "column"])
@pytest.mark.parametrize("inverse", ["early", "late"])
@pytest.mark.parametrize("groups", [1, 2])
def test_first_panel_headers_preserve_receiving_bits_and_pay_both_read_phases(
    mode, inverse, groups
):
    rng = np.random.default_rng(42)
    patches = round_bf16(rng.normal(size=(1, 256 * groups, 6, 6)).astype(np.float32))
    cache = prepare(patches, im2col_reserve_bytes=0)
    w = rng.integers(-127, 128, size=(16, 256 * groups, 256), dtype=np.int8)
    scales = np.ldexp(np.ones((groups, 16, 256), np.float32), -10)
    expected, work, panels = receive(cache, w, scales, None, row_mode=inverse)
    source = CurrentSource(
        patches,
        mode=mode,
        inverse=inverse,
        panels=2,
        im2col_reserve_bytes=0,
        header_mode="cohort",
    )
    actual, new_work, new_panels = receive(
        cache, w, scales, None, row_mode=inverse, current_source=source
    )
    result = source.finish()
    headers = result["cohort_headers"]
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
    work["source_division_values"] *= 2
    assert work == new_work and panels == new_panels
    table_rows = 16 * 4 * groups
    assert (
        headers["observed_rows"] == table_rows
        and headers["observed_values"] == 256 * table_rows
    )
    assert (
        headers["header_write_bytes"]
        == headers["encoder_header_read_bytes"]
        == 6 * table_rows
    )
    assert headers["receiver_header_read_bytes"] == (
        12 * table_rows if mode == "column" else 0
    )
    code_actions = 2 * table_rows * 256 if mode == "column" else 0
    assert result["source_cache_write_bytes"] == code_actions + 6 * table_rows
    assert (
        result["source_cache_read_bytes"]
        == code_actions
        + headers["encoder_header_read_bytes"]
        + headers["receiver_header_read_bytes"]
    )
    retained_codes = (
        4 * 4 * 256 * (groups if inverse == "late" else 1) if mode == "column" else 0
    )
    assert result["retained_cache_bytes"] == retained_codes + 6 * table_rows
    assert source.steps.nbytes == source.centers.nbytes == 0
    with pytest.raises(ValueError):
        source.context(0, 0, 0)


def test_header_footprint_replaces_local_column_tables():
    for mode, inverse, expected in [
        ("direct", "early", 1229568),
        ("column", "early", 1295104),
        ("column", "late", 1360640),
    ]:
        r = footprint(
            (16, 512, 6, 6),
            mode=mode,
            inverse=inverse,
            im2col_reserve_bytes=524288,
            header_mode="cohort",
        )
        assert r["argument_reserved_bytes"] == expected
        assert r["argument_components"]["source_steps"]["bytes"] == 8192
        assert r["argument_components"]["source_centers"]["bytes"] == 4096
