from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import packet_stream
from probe_winograd_packet_storage import bank_corpus
from summarize_winograd_packet_storage import (
    bank_summary,
    case_inventory,
    length_inventory,
)


@pytest.mark.parametrize("alignment", [1, 64])
@pytest.mark.parametrize("lengths", [[1, 63, 64, 65], [13, 19], [32781, 13, 259]])
def test_control_bounds_match_real_packet_addresses(alignment, lengths):
    actual = packet_stream.read_inventory(
        packet_stream.encode([bytes(n) for n in lengths], alignment=alignment)
    )
    assert length_inventory(lengths, alignment) == {
        k: actual[k] for k in length_inventory(lengths, alignment)
    }


def test_dense_control_omits_zero_banks_and_keeps_live_partial_shape():
    saved = {}
    record = bank_corpus(
        [
            ({"plane": 0}, np.array([[1, 0, 0], [0, -128, 0]], np.int8)),
            ({"plane": 1}, np.zeros((2, 3), np.int8)),
        ],
        "test",
        saved,
    )
    result = bank_summary([record])
    assert result["zero_aware_live_dense_tight"]["packet_bytes"] == 2 * 13 + 6
    assert result["conditional_live_masked_write_bytes"] == 6
    assert result["conditional_full_bank_write_bytes"] == 32768
    assert result["live_values"] == 12


def test_two_weight_digits_share_one_scale_allocation():
    operator = dict(
        banks=[
            dict(kind=k, tight=dict(allocation_bytes=n))
            for k, n in [("post-w9-low", 200), ("post-w9-high", 30)]
        ],
        sources=[dict(kind="source-post9", tight=dict(allocation_bytes=40))],
        scale_allocations={"post-w9": dict(bytes=16), "source-post9": dict(bytes=8)},
    )
    assert case_inventory(operator, "a9w9", "tight") == dict(
        weight_bytes=246, source_bytes=48, total_bytes=294
    )
