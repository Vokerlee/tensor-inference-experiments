"""Small hand-checkable source schedules and stronger scheduling alternatives."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from producer_range_lifetime import Geometry, deferred_carrier, eager_source


def test_two_rows_two_panels_wait_then_drain_one_vector():
    g = Geometry(2, 256)
    r = eager_source(g, row_tile=2)
    # Arrivals: a0,a1,b0,b1. At3: servea0; at4:serveb0; at5:a1;at6:b1.
    assert r["production_steps"] == 4 and r["post_production_drain_steps"] == 2
    assert r["peak_temporary_source_bytes"] == 3 * 512
    assert r["maximum_vector_wait_steps"] == 3
    assert r["final_valid_byte_slots_and_int16_scales_bytes"] == 516
    assert r["temporary_source_read_bytes"] == r["temporary_source_write_bytes"] == 2048


def test_row_order_and_more_service_reduce_wait_with_explicit_extra_resources():
    g = Geometry(32, 384)
    panel = eager_source(g, row_tile=32)
    tiled = eager_source(g, row_tile=1)
    dual = eager_source(g, row_tile=32, service_vectors=2)
    assert tiled["producer_panel_visits"] == 32 * panel["producer_panel_visits"]
    assert tiled["peak_temporary_source_bytes"] < panel["peak_temporary_source_bytes"]
    assert dual["post_production_drain_steps"] == 0
    assert (
        panel["final_valid_byte_slots_and_int16_scales_bytes"]
        == dual["final_valid_byte_slots_and_int16_scales_bytes"]
        == 32 * 388
    )


def test_carrier_requires_extra_encoder_and_does_not_create_faster_service():
    g = Geometry(32, 384)
    raw, carrier = (eager_source(g, row_tile=32, carrier=b) for b in (False, True))
    assert carrier["completed_at_step"] == raw["completed_at_step"]
    assert carrier["peak_total_source_bytes"] < raw["peak_total_source_bytes"]
    assert carrier["includes_independent_producer_rate_fine_encoder"]
    assert carrier["additional_integer_recode_values"] == 32 * 384
    assert raw["additional_integer_recode_values"] == 0
    assert carrier["temporary_source_write_bytes"] == 32 * 3 * 148
    deferred = deferred_carrier(g)
    assert deferred["retained_carrier_bytes"] == 32 * 3 * 148
    assert (
        deferred["retained_carrier_bytes"]
        > carrier["final_valid_byte_slots_and_int16_scales_bytes"]
    )


@pytest.mark.parametrize("args", [(0, 256), (2, 129), (2, 256, 7), (2, 256, 128, 64)])
def test_invalid_geometry_is_not_silently_rounded(args):
    with pytest.raises(ValueError):
        Geometry(*args)
