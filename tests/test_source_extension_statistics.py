from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from source_extension_statistics import observe


def test_source_controls_keep_zero_rows_headers_and_all_quality_arrays():
    x = np.array([[[0] * 16, [-1] + [0] * 15, [1] * 16]], np.float32)
    record, saved = observe(x)
    assert record["source_rows"] == 3 and record["active_rows"] == 2
    assert record["nonnegative_active_rows"] == record["nonpositive_active_rows"] == 1
    assert sum(record["full9_degree_histogram"]) == 3
    assert record["full9_header_bytes"] == saved["symmetric9_headers"].nbytes
    assert record["s8_header_bytes"] == saved["adaptive9-s8_headers"].nbytes
    assert record["projected_full9_active_encoding_visits"] == 32
    for name in record["ideal_source_errors"]:
        assert saved[name + "_error_squared"].shape == (1, 3)
        assert saved[name + "_error_squared"][0, 0] == 0
        assert (
            float(saved[name + "_error_squared"].sum())
            == record["ideal_source_errors"][name]["sum_squared_error"]
        )
