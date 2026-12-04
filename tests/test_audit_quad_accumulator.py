"""Independent replay rejects rehashed arithmetic, layout and cost tampering."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_quad_accumulator import check_record
from probe_quad_accumulator import replay


def fixture():
    scaled = np.ones((4, 4, 128), dtype=np.float32)
    scaled[:, 1] = 1 << 24
    scaled[:, 2] = -(1 << 24)
    ell = np.zeros((4, 4, 1), dtype=np.int32)
    counts, arrays, hashes = replay(scaled, ell)
    record = dict(shape=list(scaled.shape), prefix_sha256=hashes, **counts)
    return record, arrays, scaled, ell


def test_independent_replay_accepts_original_and_rejects_wrong_bank():
    record, arrays, scaled, ell = fixture()
    assert check_record(record, arrays, scaled, ell) == 4
    arrays["final_bank_words"][0, 0, 0] ^= np.uint32(1)
    with pytest.raises(ValueError):
        check_record(record, arrays, scaled, ell)


@pytest.mark.parametrize(
    "field", ["baseline_feedback_bytes", "feedback_control_records", "relocation_bytes"]
)
def test_independent_replay_rejects_optimistic_cost(field):
    record, arrays, scaled, ell = fixture()
    record[field] -= 1
    with pytest.raises(ValueError, match="baseline mismatch"):
        check_record(record, arrays, scaled, ell)


def test_independent_replay_rejects_omitted_old_state_read():
    record, arrays, scaled, ell = fixture()
    arrays["read_words"][2, 0] = 0
    with pytest.raises(ValueError):
        check_record(record, arrays, scaled, ell)
