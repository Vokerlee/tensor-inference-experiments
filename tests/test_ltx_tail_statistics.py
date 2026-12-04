"""A deterministic source-error screen where a header-only bound loses a choice."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bf16_quantizer_storage import decode, encode
from probe_ltx_tail_statistics import audited_powers, source_screen


def test_stored_tail_power_recovers_a_choice_lost_by_header_count():
    native = np.full((1, 256), np.float32(2**-10))
    native[:, ::32] = 127
    compact = decode(encode(native))
    power, header, exact = audited_powers(native, compact)
    assert power.valid.all() and header.valid.all()
    rows = source_screen(native, compact, power, header, exact, "linear", 8)
    row = next(r for r in rows if r["tolerance"] == 0.005)
    assert row["reference_accepted"] == row["stored_power_accepted"] == 1
    assert row["header_count_accepted"] == 0


def test_invalid_tail_power_declines_instead_of_using_zero_as_a_bound():
    native = np.full((1, 256), np.float32(2**-70))
    native[:, ::32] = np.float32(2**-60)
    compact = decode(encode(native))
    power, header, exact = audited_powers(native, compact)
    assert not power.valid.any()
    rows = source_screen(native, compact, power, header, exact, "linear", 8)
    assert all(r["stored_power_valid"] == r["stored_power_accepted"] == 0 for r in rows)


def test_query_that_does_not_cover_source_is_rejected():
    native = np.full((1, 256), np.float32(2**-10))
    native[:, ::32] = 127
    compact = decode(encode(native))
    power, header, exact = audited_powers(native, compact)
    # This screen intentionally only admits its declared scale families.
    with pytest.raises(ValueError, match="unknown scale"):
        source_screen(native, compact, power, header, exact, "clipped", 8)
