from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from affine_shared_refinement import prepare
from shared_query_retention import quarter_pack, quarter_unpack, retain


def test_quarter_payload_round_trip_all_bounded_carrier_words():
    carrier = np.r_[np.arange(-2040, 2041, dtype=np.int16), np.int16(0)].reshape(
        1, 1, -1
    )
    payload = quarter_pack(carrier)
    np.testing.assert_array_equal(quarter_unpack(payload), carrier)


@pytest.mark.parametrize(
    "fine_mask", [[False, False, False], [True, True, True], [True, False, True]]
)
def test_matched_retention_recovers_all_required_queries_and_pays_headers(fine_mask):
    rng = np.random.default_rng(998)
    values = rng.normal(3, 5, (1, 3, 256)).astype(np.float32)
    prepared = prepare(values)
    mask = np.array([fine_mask], bool)
    old = retain(prepared, mask, layout="quarter12")
    new = retain(prepared, mask, layout="joint10")
    for storage in (old, new):
        b, q = storage.queries()
        np.testing.assert_array_equal(b, prepared.coarse.codes)
        np.testing.assert_array_equal(q[mask], prepared.fine.codes[mask])
        assert storage.offsets.nbytes == 4 * (mask.size + 1)
        assert (
            storage.stored_bytes - storage.payload.nbytes
            == 4 * (mask.size + 1) + 2 * mask.size
        )
    assert old.payload.nbytes == 3 * 256 + 128 * mask.sum()
    assert new.payload.nbytes == 3 * 256 + 64 * mask.sum()
    assert old.stored_bytes - new.stored_bytes == 64 * mask.sum()
