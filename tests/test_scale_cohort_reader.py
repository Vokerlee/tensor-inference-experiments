from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from scale_memory_layout import Format, read_cohort, read_pair
from scale_memory_layout_audit import audit_cohort


@pytest.mark.parametrize("layout", ["inline", "planar", "swizzled"])
@pytest.mark.parametrize("slots", [1, 2, 4, 8])
def test_packet_retirement_respects_finite_slots_tails_and_phase_visibility(
    layout, slots
):
    for n in (1, 3, 65, 129):
        f = Format(n, layout)
        for cached in (False, True):
            result = read_cohort(f, packet_slots=slots, cached_scales=cached)
            checked = audit_cohort(asdict(f), result)
            assert checked["reads"] == (64 if cached else 65) * n
            assert checked["staged_words_peak"] <= 130 * slots
            if slots == 1:
                service = sum(
                    read_pair(f, p, cached_scales=cached)["phases"]
                    for p in range(0, n, 2)
                )
                assert checked["phases"] == service + 1


def test_inline_lookahead_removes_large_serial_cold_read_penalty():
    f = Format(288)
    serial = read_cohort(f, packet_slots=1)
    pipelined = read_cohort(f, packet_slots=2)
    audit_cohort(asdict(f), pipelined)
    assert serial["phases"] == 289
    assert pipelined["phases"] == pipelined["read_service_lower_bound"] + 1 == 148
    assert pipelined["reserved_packet_words"] == 260
    assert serial["reads"] == pipelined["reads"] == 18720


@pytest.mark.parametrize("damage", ["early", "owner", "capacity", "staging", "drop"])
def test_independent_replay_rejects_bad_packet_ownership_and_readiness(damage):
    f = Format(65)
    result = deepcopy(read_cohort(f, packet_slots=2))
    if damage == "early":
        result["trace"][0]["retired"] = 0
    elif damage == "owner":
        result["trace"][0]["reads"][0][0] = 1
    elif damage == "capacity":
        result["packet_slots"] = 1
    elif damage == "staging":
        result["trace"][0]["staged_words"] -= 1
    else:
        result["trace"][0]["reads"].pop()
    with pytest.raises(AssertionError):
        audit_cohort(asdict(f), result)
