from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_opportunistic_precision import check_packets
from post_precision_coverage import packets


def test_packet_audit_accepts_complete_cases_and_rejects_sign_index_or_row_corruption():
    high = np.zeros((1, 3, 256), np.int8)
    high[0, 0, [1, 255]] = [-1, 1]
    high[0, 1, :9] = 1
    arrays = packets(high)
    check_packets(high, arrays, "")
    for key in (
        "sparse_rows",
        "sparse_indices",
        "sparse_values",
        "sparse_offsets",
        "high_degree",
    ):
        bad = {k: v.copy() for k, v in arrays.items()}
        bad[key].flat[0] = int(bad[key].flat[0]) ^ 1
        with pytest.raises((AssertionError, IndexError)):
            check_packets(high, bad, "")
