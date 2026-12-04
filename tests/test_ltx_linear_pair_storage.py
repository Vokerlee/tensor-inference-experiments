"""A fine-only collision and exact zero-error controls for the native-row probe."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_ltx_linear_pair_storage import measured_query


def test_extra_carry_repairs_a_real_fine_only_collision():
    source = np.zeros((2, 256), dtype=np.float32)
    source[:, 0], source[:, -1] = [9.0625, 9.125], 127
    result = measured_query(source, 4)
    assert result["packed_pair_bytes"] == 2 * 290
    assert result["fine_only_bytes"] == 2 * 258
    for baseline in result["baselines"].values():
        assert baseline["changed_codes"] == 1
        assert baseline["added_source_squared_error"] > 0


def test_exact_source_needs_no_code_correction():
    result = measured_query(np.zeros((1, 256), dtype=np.float32), 4)
    assert result["direct_source_squared_error"] == 0
    assert all(
        v["changed_codes"] == v["source_squared_error"] == 0
        for v in result["baselines"].values()
    )
