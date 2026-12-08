"""Code/scale identity survives regrouping but detects data and coverage changes."""

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cohort_row_identity import RowIdentityLedger
from source_row_identity import identify_rows


def records(first, last, *, change=None):
    codes = (
        np.arange(3 * 23 * 7, dtype=np.int16)
        .reshape(3, 23, 7)
        .astype(np.int8)[:, first:last]
        .copy()
    )
    steps = np.linspace(1, 2, 23, dtype=np.float32)[first:last].copy()
    if change == "code":
        codes[0, 0, 0] += 1
    elif change == "step":
        steps[0] += 1
    return [
        dict(
            channel_start=0,
            orbits=[
                dict(coordinate=[0, 3], row_identities=identify_rows(codes, steps))
            ],
        )
    ]


def fingerprint(size, change=None):
    ledger = RowIdentityLedger()
    for first in range(0, 23, size):
        statistics = records(
            first, min(23, first + size), change=change if first == 0 else None
        )
        ledger.collect("layer", first, statistics)
        assert "row_identities" not in statistics[0]["orbits"][0]
    return ledger.finish({"layer": 23})


def test_larger_cohorts_and_tails_preserve_compact_identity():
    assert fingerprint(1) == fingerprint(7) == fingerprint(16) == fingerprint(23)
    assert fingerprint(7, "code") != fingerprint(7)
    assert fingerprint(7, "step") != fingerprint(7)


def test_missing_duplicate_reordered_and_malformed_rows_reject():
    ledger = RowIdentityLedger()
    record = records(0, 7)
    retained = deepcopy(record)
    ledger.collect("layer", 0, record)
    for start in (0, 8, True):
        with pytest.raises(ValueError):
            ledger.collect("layer", start, deepcopy(retained))
    with pytest.raises(ValueError):
        ledger.finish({"layer": 23})
    ledger.collect("layer", 7, records(7, 23))
    assert ledger.finish({"layer": 23})
    other = RowIdentityLedger()
    malformed = records(0, 7)
    malformed[0]["orbits"].append(dict(coordinate=[1, 3], row_identities=[]))
    with pytest.raises(ValueError):
        other.collect("layer", 0, malformed)
