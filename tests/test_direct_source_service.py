from dataclasses import replace
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from context_source_replay import Plan, replay as associative
from direct_source_service import Cache, replay


def test_fully_resident_source_pays_compulsory_fill_and_every_cache_delivery():
    plan = Plan(6, 6, 128, packing=2, output_panels=1)
    cache = Cache(4096)
    a = replay(plan, cache)
    b = replay(replace(plan, output_panels=3), cache)
    assert a["source_read_words"] == b["source_read_words"] == 2340
    assert b["cache_probe_reads"] == 3 * a["cache_probe_reads"]
    assert b["delivered_words"] == b["cache_probe_reads"]
    assert b["cache_fill_writes"] == b["source_read_words"]
    assert b["serial_delivery_service_phases"] > a["serial_delivery_service_phases"]
    assert (
        a["serial_delivery_service_phases"]
        >= associative(plan, 4096)["serial_source_bank_steps_lower_bound"]
    )


def test_fixed_hardware_tags_are_charged_even_when_source_addresses_are_small():
    cache = Cache(16384)
    result = replay(Plan(6, 6, 128, packing=2, output_panels=1), cache)
    assert result["cache_data_bytes"] == 32768
    assert result["cache_tag_bits_per_entry"] == 3
    assert result["cache_tag_valid_bits"] == 65536
    assert result["cache_tag_valid_bytes"] == 8192
    assert result["source_fetch_register_bytes"] == 256
    assert result["gather_staging_bytes"] == 520


def test_source_capacity_and_direct_cache_geometry_are_enforced():
    with pytest.raises(ValueError):
        Cache(4000)
    with pytest.raises(ValueError):
        Cache(128 * 2048)
    with pytest.raises(ValueError):
        replay(
            Plan(6, 6, 1024, packing=1, output_panels=1), Cache(4096, source_rows=128)
        )


@pytest.mark.parametrize(
    "packing,order", [(1, "weight-context"), (2, "weight-context"), (2, "window")]
)
def test_independent_port_token_audit_and_corruption_rejection(packing, order):
    from dataclasses import asdict
    from direct_source_service_audit import audit

    plan = Plan(5, 6, 384, packing=packing, output_panels=2, order=order)
    cache = Cache(4096)
    result = replay(plan, cache)
    checked = audit(asdict(plan), asdict(cache), result)
    assert checked["word_deliveries_checked"] == result["delivered_words"]
    for key in (
        "serial_delivery_service_phases",
        "cache_tag_valid_bytes",
        "source_read_words",
    ):
        changed = dict(result)
        changed[key] -= 1
        with pytest.raises(AssertionError):
            audit(asdict(plan), asdict(cache), changed)


def test_padded_raw_cells_preserve_operands_and_charge_unused_storage():
    plan = Plan(6, 6, 512, packing=1, output_panels=2)
    plain = replay(plan, Cache(4096))
    padded = replay(plan, Cache(4096), source_cell_padding=1)
    assert padded["request_sha256"] == plain["request_sha256"]
    assert padded["delivered_words"] == plain["delivered_words"]
    assert padded["source_storage_bytes"] == 36 * 4 * 129 * 2
    assert padded["source_payload_bytes"] == 36 * 4 * 128 * 2
    assert padded["source_read_words"] != plain["source_read_words"]
    assert padded["cache_tag_valid_bytes"] == plain["cache_tag_valid_bytes"]


def test_padding_capacity_and_supported_source_contract_are_not_implicit():
    plan = Plan(8, 8, 512, packing=1, output_panels=1)
    with pytest.raises(ValueError):
        replay(plan, Cache(4096, source_rows=256), source_cell_padding=1)
    with pytest.raises(ValueError):
        replay(replace(plan, packing=2), Cache(4096), source_cell_padding=1)


def test_padded_source_port_oracle_reconstructs_values_without_padding_holes():
    from dataclasses import asdict
    from direct_source_service_audit import audit

    plan = Plan(5, 6, 384, packing=1, output_panels=2)
    cache = Cache(4096)
    result = replay(plan, cache, source_cell_padding=1)
    checked = audit(asdict(plan), asdict(cache), result, source_cell_padding=1)
    assert checked["word_deliveries_checked"] == result["delivered_words"]
    assert (
        result["serial_delivery_service_phases"]
        >= result["no_cache_source_service_phases"]
    )
    for key in ("source_storage_bytes", "no_cache_source_service_phases"):
        changed = dict(result)
        changed[key] -= 1
        with pytest.raises(AssertionError):
            audit(asdict(plan), asdict(cache), changed, source_cell_padding=1)
