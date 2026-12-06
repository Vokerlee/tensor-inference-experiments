from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_dynamic_source_selection import bounds, check_selection
from producer_dynamic_headroom import Provider
from producer_zero_headers import quantize


@pytest.mark.parametrize(
    "observer,logarithm", [("exponent-only", 12), ("energy-log", 12), ("l1-log", 6)]
)
def test_independent_integer_bound_has_known_exact_values(observer, logarithm):
    packet = np.array([logarithm << 9, 3 | (logarithm << 9)], np.uint16)
    assert bounds(packet, observer, 0) == (3, 4160 * 2**32, 32 * 2**32)
    assert bounds(packet, observer, 3) == (0, 4160 * 2**32, 0)


def test_independent_integer_bound_handles_huge_exponent_gaps():
    packet = np.array([(-139 & 511) | (12 << 9), 122 | (12 << 9)], np.uint16)
    assert bounds(packet, "exponent-only", 0) == (122, 4096 * 2**32, 1)
    assert bounds(np.array([31 << 9], np.uint16), "exponent-only", 6) == (0, 0, 0)


def test_saved_metadata_audit_rejects_nonminimal_selection_and_changed_header():
    tagged = quantize(torch.ones(1, 128, 6, 6))
    provider = Provider(tagged, observer="l1-log", tolerance_bits=4)
    result = provider(tagged.grid, 0)
    record = result.statistics["selection"]
    assert check_selection(record, 1) == (4, 36)
    changed = deepcopy(record)
    changed["selections"][0]["headroom"] = 1
    with pytest.raises(AssertionError):
        check_selection(changed, 1)
    changed = deepcopy(record)
    changed["producer_packets"][0] ^= 1
    with pytest.raises(AssertionError):
        check_selection(changed, 1)
