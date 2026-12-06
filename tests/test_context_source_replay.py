from dataclasses import replace
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from context_source_replay import Plan, replay, requests


def test_source_packing_does_not_change_receiving_reduction_or_context_order():
    raw = Plan(6, 6, 512, packing=1, output_panels=2)
    coded = replace(raw, packing=2)
    a = [r for r in requests(raw) if r.context is not None]
    b = [r for r in requests(coded) if r.context is not None]
    assert [(r.context, r.window) for r in a] == [(r.context, r.window) for r in b]
    assert len(a) == 2 * 2 * 16 * 4
    assert len(a[0].words) == 1024 and len(b[0].words) == 520
    assert [(r.plane, r.window) for r in a[:8]] == [
        (0, 0),
        (0, 1),
        (0, 2),
        (0, 3),
        (4, 0),
        (4, 1),
        (4, 2),
        (4, 3),
    ]


def test_zero_metadata_pass_is_once_per_window_group_panel():
    plan = Plan(6, 6, 128, packing=2, output_panels=1)
    result = replay(plan, cache_words=4096)
    assert result["common_header_requests"] == 4
    assert result["coordinate_requests"] == 64
    assert result["delivery_metadata_words"] == 4 * (16 + 16 * 4)
    assert result["common_header_state_bytes"] == 8
    assert result["source_read_words"] == result["unique_requested_words"] == 2340


@pytest.mark.parametrize("packing", [1, 2])
def test_full_retention_eliminates_panel_reloads_but_not_deliveries(packing):
    once = Plan(5, 6, 384, packing=packing, output_panels=1)
    repeated = replace(once, output_panels=3)
    a = replay(once, cache_words=once.layout().words)
    b = replay(repeated, cache_words=repeated.layout().words)
    assert (
        a["source_read_words"] == b["source_read_words"] == a["unique_requested_words"]
    )
    assert b["delivery_words"] == 3 * a["delivery_words"]
    assert b["weight_context_actions"] == 3 * a["weight_context_actions"]


def test_alternative_order_preserves_requests_and_pays_weight_switches():
    plan = Plan(6, 6, 512, packing=2, output_panels=2)
    other = replace(plan, order="window")
    key = lambda r: (r.panel, r.group, r.window, r.plane, r.words)
    assert sorted(map(key, requests(plan))) == sorted(map(key, requests(other)))
    a, b = replay(plan, 4096), replay(other, 4096)
    assert b["weight_context_actions"] == 4 * a["weight_context_actions"]
    assert a["delivery_words"] == b["delivery_words"]
    assert a["common_header_state_bytes"] == 8 and b["common_header_state_bytes"] == 2


@pytest.mark.parametrize(
    "change",
    [
        dict(channels=129),
        dict(reduction_channels=64),
        dict(packing=3),
        dict(output_panels=0),
    ],
)
def test_unsupported_geometry_is_rejected(change):
    with pytest.raises(ValueError):
        replace(Plan(6, 6, 128, packing=2, output_panels=1), **change)


@pytest.mark.parametrize(
    "packing,order",
    [(1, "weight-context"), (2, "weight-context"), (1, "window"), (2, "window")],
)
def test_independent_timestamp_oracle_covers_tails_reloads_and_rejects_bad_counts(
    packing, order
):
    from dataclasses import asdict
    from context_source_replay_audit import audit

    plan = Plan(5, 6, 384, packing=packing, output_panels=2, order=order)
    result = replay(plan, 1000)
    checked = audit(asdict(plan), 1000, result)
    assert checked["word_deliveries_checked"] == result["delivery_words"]
    changed = dict(result, source_read_words=result["source_read_words"] - 1)
    with pytest.raises(AssertionError):
        audit(asdict(plan), 1000, changed)
