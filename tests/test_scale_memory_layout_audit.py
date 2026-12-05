from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from scale_memory_layout import Format, Writer, read_pair, write_cells
from scale_memory_layout_audit import audit_reads, audit_writes


@pytest.mark.parametrize("layout", ["inline", "planar", "swizzled"])
@pytest.mark.parametrize("bus", [64, 65, 66, 128])
def test_independent_replay_covers_wrap_tails_queues_and_both_policies(layout, bus):
    for cells in (1, 3, 65, 129):
        f = Format(cells, layout)
        for policy in ("immediate", "deferred"):
            for period in (1, 3):
                c = Writer(bus, period, 1, policy)
                checked = audit_writes(asdict(f), asdict(c), write_cells(f, c))
                assert checked["writes"] == cells * 65
        for first in range(0, cells, 2):
            for cached in (False, True):
                r = read_pair(f, first, cached_scales=cached)
                assert audit_reads(asdict(f), r)["reads"] == r["reads"]


@pytest.mark.parametrize(
    "damage", ["alias", "summary", "early", "pending", "bus", "drop"]
)
def test_write_audit_rejects_resource_and_ownership_corruption(damage):
    f = Format(128, "planar")
    c = Writer(66, policy="deferred")
    r = deepcopy(write_cells(f, c))
    if damage == "alias":
        r["trace"][0]["writes"][1][1] = r["trace"][0]["writes"][0][1]
    elif damage == "summary":
        r["producer_stalls"] += 1
    elif damage == "early":
        r["trace"][0]["completed"] = [0]
    elif damage == "pending":
        r["trace"][0]["pending"] = None
    elif damage == "bus":
        c = Writer(65, policy="deferred")
    else:
        r["trace"][0]["writes"].pop()
    with pytest.raises(AssertionError):
        audit_writes(asdict(f), asdict(c), r)


@pytest.mark.parametrize("damage", ["alias", "metadata", "repeat", "summary"])
def test_read_audit_rejects_lost_scales_and_word_aliases(damage):
    f = Format(128, "swizzled")
    r = deepcopy(read_pair(f, 0))
    if damage == "alias":
        r["trace"][0][1][1] = r["trace"][0][0][1]
    elif damage == "metadata":
        r["cached_scales"] = True
    elif damage == "repeat":
        r["trace"][1][0] = r["trace"][0][0]
    else:
        r["simple_lower_bound"] = 1
    with pytest.raises(AssertionError):
        audit_reads(asdict(f), r)
