"""Independent arena/action checks for the paid panel-reuse inventory.

No imports from the new planner, raw/producer point builders or action builder.
The established independent chronological cache oracle remains shared.
"""

import argparse
import gzip
import json
from pathlib import Path

from array_evidence_audit import digest
from audit_joint_raw_winograd import replay
from experiment_evidence import save_report, source_provenance
from winograd_representation_actions import ACTION_NAMES


ROOT = Path(__file__).resolve().parents[1]
EXTRA = (
    "operand_code_buffer_read_bytes",
    "prepared_exponent_write_bytes",
    "prepared_exponent_read_bytes",
    "prepared_mask_write_bits",
    "prepared_mask_read_bits",
)


def axis(length, tile):
    windows = (length + 1) // 2
    extents = [
        min(length, 2 * min(first + tile, windows) + 1) - max(0, 2 * first - 1)
        for first in range(0, windows, tile)
    ]
    return len(extents), max(extents), sum(extents)


def aligned_arena(sizes):
    offset, result = 0, {}
    for name, size in sizes.items():
        offset = (offset + 63) // 64 * 64
        result[name] = dict(offset=offset, bytes=size)
        offset += size
    return result, (offset + 63) // 64 * 64


def audit_point(profile, row):
    shape, policy = profile["shape"], profile["policy"]
    h, w, c, n = (shape[key] for key in ("height", "width", "channels", "outputs"))
    block, layout = profile["panel_block"], profile["layout"]
    assert c % 256 == n % 128 == 0 and n // 128 % block == 0
    assert layout != "stream" or block == 1
    y, x = (
        axis(length, tile)
        for length, tile in zip((h, w), row["tile_windows"], strict=True)
    )
    regions = row["tile_windows"][0] * row["tile_windows"][1]
    pixels, cohorts = y[1] * x[1], y[0] * x[0]
    windows, groups, panels = ((h + 1) // 2) * ((w + 1) // 2), c // 256, n // 128
    producer = profile["representation"] == "producer"
    parts = profile.get("parts", 1)
    fill = profile.get("fill", "copy")
    assert parts in (1, 2)
    assert fill in ("copy", "direct") and (
        fill != "direct" or producer and layout == "coordinate"
    )
    source, loop = policy["source"], policy["loop"]
    assert source in ("retained", "stripe") and loop in ("cohort", "panel")
    assert layout in (
        ("stream", "coordinate") if producer else ("column", "coordinate", "stream")
    )
    stored = c if source == "retained" else 256
    fixed = (
        dict(
            source_codes=pixels * stored,
            source_pixel_exponents=2 * pixels * (stored // 128),
            common_window_exponents=2
            * regions
            * (groups if source == "retained" and policy["headers"] == "source" else 1),
            transform_scratch=1024,
            digit_rows=512,
            returned_exponent_fifo=2 * regions,
            returned_presence_masks=(regions + 3) // 4,
            bf16_ingress_recode_buffer=256,
            weight_expansion_staging=0,
            frontend_control=4096,
            im2col_argument_reserve=0,
        )
        if producer
        else dict(
            raw_bf16_source=2 * pixels * stored,
            operand_codes=4 * regions * 256
            if layout == "column"
            else (regions * 256 if layout == "coordinate" else 256),
            operand_steps_or_fifo=(16 if layout == "column" else 4) * regions,
            transform_scratch=4096 if layout == "column" else 2048,
            weight_expansion_staging=0,
            frontend_control=4096,
            im2col_argument_reserve=0,
        )
    )
    if producer and layout == "coordinate":
        fixed.update(
            prepared_digit_rows=512 * regions,
            prepared_row_exponents=2 * regions,
            prepared_row_presence=(regions + 3) // 4,
        )
    slots = row["cache_slots"]
    sizes = dict(
        **fixed,
        cached_weight_codes=32768 * slots,
        cached_weight_steps=512 * slots,
        weight_slot_directory=8 * slots,
    )
    arguments, reserved = aligned_arena(sizes)
    assert (
        row["arguments"] == arguments
        and row["argument_reserved_bytes"] == reserved <= 2 * 1024**2
    )
    assert (
        row["result_reserved_bytes"]
        == block * (3072 * regions + 4096) + 512 + 512 * producer
        <= 2 * 1024**2
    )
    assert row["windows"] == regions and row["source_pixels"] == pixels
    distinct, phases = (
        (16 * groups * block, panels // block)
        if loop == "panel"
        else (16 * groups * panels, 1)
    )
    if slots < distinct:
        bigger = dict(
            **fixed,
            cached_weight_codes=32768 * (slots + 1),
            cached_weight_steps=512 * (slots + 1),
            weight_slot_directory=8 * (slots + 1),
        )
        assert aligned_arena(bigger)[1] > 2 * 1024**2
    chronological = replay(distinct, cohorts, slots, "mru")
    minimum = replay(distinct, cohorts, slots, "min")
    assert chronological["misses"] == minimum["misses"]
    fetches, contexts = chronological["misses"] * phases, 16 * groups * panels * cohorts
    expected_counts = dict(
        cohorts=cohorts,
        groups=groups,
        panels=panels,
        distinct_contexts_per_phase=distinct,
        cache_phases=phases,
        weight_fetches=fetches,
        array_context_activations=contexts,
        general_weight_code_bytes=32768 * fetches,
        general_weight_scale_bytes=512 * fetches,
        array_program_code_bytes=32768 * contexts,
        weight_scale_context_service_bytes=512 * contexts,
        weight_expansion_write_bytes=0,
        weight_cache_tag_writes=fetches + slots * phases,
    )
    assert all(row[name] == value for name, value in expected_counts.items())
    vectors = 16 * windows * groups * panels
    a = dict.fromkeys(ACTION_NAMES, 0)
    a.update(
        gm_weight_code_read_bytes=32768 * fetches,
        gm_weight_step_read_bytes=512 * fetches,
        array_context_activations=contexts,
        array_program_code_bytes=32768 * contexts,
        array_lhs_payload_bytes=vectors * parts * 256,
        array_result_payload_bytes=vectors * parts * 512,
        dense_i8_macs=vectors * parts * 32768,
        fp32_receiver_additions=(28 * groups - 4) * windows * panels * 128,
        weight_scale_context_service_bytes=512 * contexts,
        weight_cache_tag_writes=fetches + slots * phases,
        final_output_write_bytes=4 * h * w * n,
    )
    passes = panels // block
    if (source == "retained" or groups == 1) and (loop == "cohort" or cohorts == 1):
        passes = 1
    extra = dict.fromkeys(EXTRA, 0)
    extra["operand_code_buffer_read_bytes"] = 16 * windows * c * panels * parts
    prep = panels // block
    if producer:
        header_passes = (
            prep if policy["headers"] == "current" and groups > 1 else passes
        )
        loaded = y[2] * x[2] * passes
        scanned = 16 * windows * c * header_passes
        prepared_rows = 16 * windows * groups * prep
        a.update(
            gm_raw_read_bytes=2 * loaded * c,
            int16_transform_additions=48 * windows * c * prep,
            source_i8_value_reads=64 * windows * c * prep + scanned,
            source_scale_header_reads=64 * windows * (c // 128) * prep
            + 16 * windows * (c // 128) * header_passes,
            source_empty_scan_values=scanned,
            common_header_minmax_comparisons=32 * windows * (c // 128) * header_passes,
            common_header_read_cells=prepared_rows,
            common_header_write_cells=windows * groups * header_passes,
            source_encoding_abs_values=loaded * c,
            source_encoding_values=loaded * c,
            source_encoding_groups=loaded * (c // 128),
            source_encoding_comparisons=loaded * (c - c // 128),
            integer_abs_values=16 * windows * c * prep,
            exact_coordinate_or_values=16 * windows * c * prep,
            integer_normalization_values=16 * windows * c * prep,
            digit_presence_values=32 * windows * c * prep,
            exact_coordinate_ctz_rows=prepared_rows,
            integer_alignment_values=64 * windows * c * prep,
            integer_digit_split_values=16 * windows * c * prep,
            rowmask_write_bits=2 * vectors,
            rowmask_read_bits=2 * vectors,
            fp32_epilogue_multiplications=vectors * 128,
            fp32_pot_shifts=parts * vectors * 128,
            fp32_pair_additions=(parts - 1) * vectors * 128,
            source_arg_code_write_bytes=loaded * c,
            source_arg_header_write_bytes=2 * loaded * (c // 128),
            operand_code_buffer_write_bytes=32 * windows * c * prep,
            operand_step_buffer_write_bytes=2 * vectors,
            operand_step_buffer_read_bytes=2 * vectors,
        )
        if layout == "coordinate":
            copied = parts * 16 * windows * c * prep
            if fill == "copy":
                a["operand_code_buffer_write_bytes"] += copied
                extra["operand_code_buffer_read_bytes"] += copied
            extra.update(
                prepared_exponent_write_bytes=2 * prepared_rows,
                prepared_exponent_read_bytes=2 * vectors,
                prepared_mask_write_bits=2 * prepared_rows,
                prepared_mask_read_bits=2 * vectors,
            )
    else:
        a.update(
            gm_raw_read_bytes=2 * y[2] * x[2] * c * passes,
            fp32_transform_additions=(32 if layout == "column" else 48)
            * windows
            * c
            * prep,
            source_bf16_value_reads=(32 if layout == "column" else 64)
            * windows
            * c
            * prep,
            post_scale_rows=16 * windows * groups * prep,
            post_fp32_division_values=16 * windows * c * prep,
            post_abs_values=16 * windows * c * prep,
            post_max_comparisons=16 * windows * (c - groups) * prep,
            fp32_epilogue_multiplications=2 * vectors * 128,
            source_arg_code_write_bytes=2 * y[2] * x[2] * c * passes,
            operand_code_buffer_write_bytes=16 * windows * c * prep,
            operand_step_buffer_write_bytes=64 * windows * groups * prep,
            operand_step_buffer_read_bytes=4 * vectors,
        )
    assert row["actions"] == a, {
        key: (row["actions"].get(key), value)
        for key, value in a.items()
        if row["actions"].get(key) != value
    }
    assert row["extra_actions"] == extra
    return distinct, cohorts, slots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete"
    parent_path = ROOT / source["parent"]["path"]
    assert digest(parent_path) == source["parent"]["sha256"]
    parent = json.loads(gzip.decompress(parent_path.read_bytes()))
    cache_keys, checked, inherited = set(), 0, 0
    for profile in source["profiles"]:
        for row in profile["frontier"]:
            if profile["representation"] == "materialized":
                original_profile = parent["profiles"][profile["parent_profile"]]
                assert original_profile["representation"] == "materialized-transform"
                assert profile["shape"] == original_profile["shape"]
                assert profile["panel_block"] == 1
                assert profile["policy"] == original_profile["policy"]
                assert (
                    profile["stage_budget"]
                    == original_profile["available_general_stage_budget"]
                )
                original = original_profile["frontier"][row["parent_row"]]
                assert all(
                    row[key] == value
                    for key, value in original.items()
                    if key != "weight_replay"
                )
                shape = profile["shape"]
                values = (
                    16
                    * ((shape["height"] + 1) // 2)
                    * ((shape["width"] + 1) // 2)
                    * shape["channels"]
                )
                extra = dict.fromkeys(EXTRA, 0)
                extra["operand_code_buffer_read_bytes"] = values * (
                    1 + shape["outputs"] // 128
                )
                assert row["extra_actions"] == extra
                inherited += 1
            else:
                cache_keys.add(audit_point(profile, row))
                checked += 1
    assert checked + inherited == source["frontier_rows"]
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(exist_ok=False)
    report = dict(
        status="complete",
        **source_provenance(
            ROOT,
            (
                Path(__file__).name,
                "audit_joint_raw_winograd.py",
                "winograd_representation_actions.py",
                "array_evidence_audit.py",
                "experiment_evidence.py",
            ),
        ),
        source=dict(
            path=str(args.source.resolve().relative_to(ROOT)),
            sha256=digest(args.source),
        ),
        checks=dict(
            profiles=len(source["profiles"]),
            planned_rows=checked,
            inherited_materialized_rows=inherited,
            independent_cache_replays=len(cache_keys),
        ),
        limitations=[
            "Independent logical action/arena/cache checks; no new numerical inference, physical bank/queue schedule or energy measurement.",
            "Inherited materialized numerical/count evidence remains bound to its original audited parent, not newly executed here.",
        ],
    )
    save_report(args.output / "report.json", report)
    print(json.dumps(report["checks"], indent=2), flush=True)


if __name__ == "__main__":
    main()
