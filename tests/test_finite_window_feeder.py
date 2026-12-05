from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from finite_window_feeder import Contract, Geometry, schedule
from finite_window_feeder_audit import audit


@pytest.mark.parametrize("packing", [1, 2])
@pytest.mark.parametrize("tile", [1, 2])
@pytest.mark.parametrize("port", ["1rw", "1r1w"])
def test_finite_trace_ports_reuse_and_edge_coverage(packing, tile, port):
    g = Geometry(5, 6, 129, tile=tile, packing=packing, bank_depth=128)
    c = Contract(
        cache_words=4096, read_words=64, write_words=65, sink_period=5, port=port
    )
    r = schedule(g, c)
    checked = audit(asdict(g), asdict(c), r)
    assert checked["feasible"] and checked["windows_checked"] == r["windows"]
    assert r["cache_hit_words"] > 0 and r["source_write_words"] == g.words
    assert r["output_points"] == 12


def test_full_reuse_cache_removes_repeated_source_reads_for_both_algorithms():
    for tile in (1, 2):
        g = Geometry(6, 6, 128, tile=tile, packing=2)
        c = Contract(cache_words=g.words, port="1r1w")
        r = schedule(g, c)
        audit(asdict(g), asdict(c), r)
        assert r["source_read_words"] == g.words and not r["cache_evictions"]


def test_metadata_and_cache_capacity_are_not_free():
    g = Geometry(4, 4, 128, tile=2, packing=2)
    # Codes alone fit1024words, but16 exponent words also need residency.
    c = Contract(cache_words=1024)
    r = schedule(g, c)
    assert not r["feasible"] and r["required_window_words"] == 1040
    audit(asdict(g), asdict(c), r)
    tiny = Geometry(6, 6, 256, tile=1, packing=1, bank_depth=1)
    r = schedule(tiny, Contract(cache_words=4096))
    assert not r["feasible"]


@pytest.mark.parametrize("field", ["read", "capacity", "summary", "consumed"])
def test_independent_audit_rejects_bad_bank_words_ownership_and_counts(field):
    g = Geometry(4, 4, 128, tile=1, packing=2)
    c = Contract(cache_words=1040, sink_period=11, ready_windows=1, port="1rw")
    r = schedule(g, c)
    audit(asdict(g), asdict(c), r)
    changed = deepcopy(r)
    if field == "read":
        event = next(e for e in changed["trace"] if e["reads"])
        event["reads"].append(event["reads"][0])
    elif field == "capacity":
        c = Contract(cache_words=8)
    elif field == "summary":
        changed["source_read_words"] += 1
    else:
        event = next(e for e in changed["trace"] if e["consumed"] is not None)
        event["consumed"] = 999
    with pytest.raises((AssertionError, KeyError, IndexError)):
        audit(asdict(g), asdict(c), changed)


@pytest.mark.parametrize("packing", [1, 2])
@pytest.mark.parametrize("mode", ["reduction", "coordinate"])
def test_f2_streaming_gathers_avoid_full_channel_window(packing, mode):
    g = Geometry(5, 6, 512, tile=2, packing=packing, request_mode=mode)
    items = g.work_items()
    c = Contract(
        cache_words=max(len(w["words"]) for w in items), ready_windows=1, port="1rw"
    )
    r = schedule(g, c)
    checked = audit(asdict(g), asdict(c), r)
    assert checked["windows_checked"] == len(items) == r["work_items"]
    assert r["windows"] == 4 and r["output_points"] == 12
    assert c.cache_words < max(len(w["words"]) for w in g.windows())


def test_direct_int8_reduction_packs_across_taps_for_c128():
    g = Geometry(6, 6, 128, tile=1, packing=2, request_mode="reduction")
    assert len(g.work_items()) == 16 * 5  # ceil(9*128/256), not9.
    c = Contract(cache_words=544, port="1r1w")
    r = schedule(g, c)
    audit(asdict(g), asdict(c), r)
    assert r["work_items"] == 80


@pytest.mark.parametrize("packing", [1, 2])
@pytest.mark.parametrize(
    "tile,mode", [(1, "reduction"), (2, "reduction"), (2, "coordinate")]
)
def test_channel_outer_order_preserves_all_source_requests_but_changes_lifetimes(
    packing, tile, mode
):
    g = Geometry(
        5, 6, 512, tile=tile, packing=packing, request_mode=mode, loop_order="channel"
    )
    ordinary = Geometry(5, 6, 512, tile=tile, packing=packing, request_mode=mode)
    assert sorted(tuple(x["words"]) for x in g.work_items()) == sorted(
        tuple(x["words"]) for x in ordinary.work_items()
    )
    keys = [(x["words"][0] // g.cell_words) % g.groups for x in g.work_items()]
    assert keys == sorted(keys)
    c = Contract(cache_words=4096, port="1rw")
    r = schedule(g, c)
    audit(asdict(g), asdict(c), r)
