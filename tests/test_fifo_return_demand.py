from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fifo_return_demand import demand, finish


def test_unchanged_high_reads_can_erase_a_write_lane_improvement():
    common = dict(
        rows=128,
        low_products=128,
        high_consumers=128,
        previous_partial=True,
        metadata="coalesced",
    )
    direct = finish(
        demand(**common, high_seeds=128, reuse=False, retain_high_operand=False)
    )
    reused = finish(
        demand(**common, high_seeds=64, reuse=True, retain_high_operand=False)
    )
    assert direct["one_read_one_write_service_floor_slots"] == 384
    assert reused["write_frames"] < direct["write_frames"]
    assert reused["one_read_one_write_service_floor_slots"] == 385


def test_retaining_postprocessing_operand_reduces_the_read_lane_too():
    common = dict(
        rows=128,
        low_products=128,
        high_seeds=64,
        high_consumers=128,
        previous_partial=True,
        reuse=True,
        metadata="coalesced",
    )
    ordinary = demand(**common, retain_high_operand=False)
    retained = demand(**common, retain_high_operand=True)
    assert ordinary["read_frames"] - retained["read_frames"] == 64
    assert retained["metadata_read_frames"] == 1


def test_aligned_half_width_high_does_not_halve_physical_transfer_slots():
    common = dict(
        rows=128,
        low_products=128,
        high_seeds=64,
        high_consumers=128,
        previous_partial=False,
        reuse=True,
        retain_high_operand=True,
        metadata="inline",
    )
    wide = demand(**common, high_bytes=512)
    narrow = demand(**common, high_bytes=256)
    assert (
        narrow["read_payload_bytes_excluding_metadata"]
        < wide["read_payload_bytes_excluding_metadata"]
    )
    assert narrow["transferred_bytes"] == wide["transferred_bytes"]
    assert narrow["high_format_conversion_events"] == 128
