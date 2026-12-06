"""Independent arena, source-event and action audit of representation inventories.

No representation enumerator or action mapper is imported. Source reads use
explicit pixel-set unions; weight checks reuse the separate chronological
physical-slot auditor. Reported witnesses are checked, not global optimality.
"""

import argparse
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import resource

from array_evidence_audit import digest
from audit_joint_raw_winograd import replay
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]


def blocks(pixels, tile):
    windows = (pixels + 1) // 2
    rows = []
    for first in range(0, windows, tile):
        last = min(first + tile, windows)
        coordinates = {
            2 * w - 1 + offset for w in range(first, last) for offset in range(4)
        }
        coordinates.intersection_update(range(pixels))
        rows.append((last - first, len(coordinates)))
    return rows


@lru_cache(maxsize=16384)
def preparation_axis(pixels, cohort_tile, mode):
    windows = (pixels + 1) // 2
    cap = (
        cohort_tile if mode == "cohort" else (1 if mode == "window" else int(mode[3:]))
    )
    rows = []
    for first in range(0, windows, cohort_tile):
        stop = min(first + cohort_tile, windows)
        for start in range(first, stop, cap):
            end = min(start + cap, stop)
            coordinates = {
                2 * w - 1 + o for w in range(start, end) for o in range(4)
            } & set(range(pixels))
            rows.append((end - start, len(coordinates)))
    return max(m for m, _ in rows), max(p for _, p in rows), sum(p for _, p in rows)


@lru_cache(maxsize=16384)
def source_events(h, w, c, n, ty, tx, source, loop, headers, padding):
    parts = list(product(blocks(h, ty), blocks(w, tx)))
    order = (
        product(range(len(parts)), range(n // 128))
        if loop == "cohort"
        else ((j, i) for i in range(n // 128) for j in range(len(parts)))
    )
    current, epochs = None, set()
    values = codes = header_cells = scans = scanned_cells = epoch_rows = 0
    for cohort, panel in order:
        y, x = parts[cohort]
        windows, pixels = y[0] * x[0], y[1] * x[1]
        for first in range(0, c, 256):
            k = min(c - first, 256)
            tag = cohort if source == "retained" else (cohort, first)
            if tag != current:
                live = c if source == "retained" else k
                stored = (live + 127) // 128 * 128 if padding == "padded128" else live
                values += pixels * live
                codes += pixels * stored
                header_cells += pixels * ((live + 127) // 128)
                current, epochs = tag, set()
            epoch = cohort, first
            if epoch not in epochs:
                scans += 16 * windows * k
                scanned_cells += 16 * windows * ((k + 127) // 128)
                epoch_rows += windows
                if headers == "current":
                    epochs.clear()
                epochs.add(epoch)
    return values, codes, header_cells, scans, scanned_cells, epoch_rows


def packing(sizes):
    offset, result = 0, {}
    for name, size in sizes.items():
        offset += (-offset) % 64
        result[name] = dict(offset=offset, bytes=size)
        offset += size
    return result, offset + (-offset) % 64


def audit_profile_row(profile, row, names):
    h, w, c, n = (
        profile["shape"][name] for name in ("height", "width", "channels", "outputs")
    )
    policy = profile["policy"]
    ty, tx = row["tile_windows"]
    y, x = blocks(h, ty), blocks(w, tx)
    cohorts, m, pixels = (
        len(y) * len(x),
        ty * tx,
        max(p for _, p in y) * max(p for _, p in x),
    )
    groups, panels, k = (c + 255) // 256, n // 128, min(c, 256)
    assert n % 128 == 0
    windows = (h + 1) // 2 * ((w + 1) // 2)
    vectors = 16 * windows * groups * panels
    local = profile["representation"] == "producer-local-recode"
    loop = policy["loop"] if local else "cohort"
    phases = panels if loop == "panel" else 1
    distinct = 16 * groups * (panels if loop == "cohort" else 1)
    slots = row["cache_slots"]
    actual = replay(distinct, cohorts, slots, policy["cache"])
    minimum = replay(distinct, cohorts, slots, "min")
    check = row["weight_replay"]
    assert (
        check["trace_evidence"] == actual and check["minimum_trace_evidence"] == minimum
    )
    fetches, contexts = phases * actual["misses"], 16 * groups * panels * cohorts
    code = 32768 if policy["weights"] == "padded" else k * 128
    expanded = 32768 if policy["weights"] == "compact-expanded" and code < 32768 else 0
    programmed = code if policy["weights"] == "live" else 32768
    assert profile["weight_contract"] == dict(
        code_bytes=code,
        step_bytes=512,
        program_code_bytes=programmed,
        expansion_staging_bytes=expanded,
    )
    for key, value in dict(
        cohorts=cohorts,
        windows=m,
        source_pixels=pixels,
        groups=groups,
        panels=panels,
        distinct_contexts_per_phase=distinct,
        cache_phases=phases,
        weight_fetches=fetches,
        array_context_activations=contexts,
        general_weight_code_bytes=fetches * code,
        general_weight_scale_bytes=fetches * 512,
        array_program_code_bytes=contexts * programmed,
        weight_scale_context_service_bytes=contexts * 512,
        weight_expansion_write_bytes=contexts * expanded,
        weight_cache_tag_writes=fetches + slots * phases,
    ).items():
        assert row[key] == value, (key, row[key], value)
    a = {name: 0 for name in names}
    a.update(
        gm_weight_code_read_bytes=fetches * code,
        gm_weight_step_read_bytes=fetches * 512,
        array_context_activations=contexts,
        array_program_code_bytes=contexts * programmed,
        array_lhs_payload_bytes=vectors * 256,
        array_result_payload_bytes=vectors * 512,
        dense_i8_macs=vectors * 256 * 128,
        fp32_receiver_additions=(28 * groups - 4) * windows * panels * 128,
        weight_scale_context_service_bytes=contexts * 512,
        weight_expansion_write_bytes=contexts * expanded,
        weight_cache_tag_writes=fetches + slots * phases,
        final_output_write_bytes=4 * h * w * n,
    )
    cache = dict(
        cached_weight_codes=slots * code,
        cached_weight_steps=slots * 512,
        weight_slot_directory=8 * slots,
    )
    if local:
        values, stored, header_cells, scans, scanned_cells, epoch_rows = source_events(
            h,
            w,
            c,
            n,
            ty,
            tx,
            policy["source"],
            loop,
            policy["headers"],
            policy["source_layout"],
        )
        channels = c if policy["source"] == "retained" else k
        stored_c = (
            (channels + 127) // 128 * 128
            if policy["source_layout"] == "padded128"
            else channels
        )
        table_groups = (
            groups
            if policy["source"] == "retained" and policy["headers"] == "source"
            else 1
        )
        fixed = dict(
            source_codes=pixels * stored_c,
            source_pixel_exponents=2 * pixels * ((channels + 127) // 128),
            common_window_exponents=2 * m * table_groups,
            transform_scratch=4 * k,
            digit_rows=2 * k,
            returned_exponent_fifo=2 * m,
            returned_presence_masks=(m + 3) // 4,
            bf16_ingress_recode_buffer=256,
            weight_expansion_staging=expanded,
            frontend_control=4096,
            im2col_argument_reserve=profile["line_bytes"],
        )
        layout, total = packing(dict(**fixed, **cache))
        assert row["arguments"] == layout
        a.update(
            gm_raw_read_bytes=2 * values,
            int16_transform_additions=48 * windows * c * panels,
            source_i8_value_reads=64 * windows * c * panels + scans,
            source_scale_header_reads=64 * windows * ((c + 127) // 128) * panels
            + scanned_cells,
            source_empty_scan_values=scans,
            common_header_minmax_comparisons=2 * scanned_cells,
            common_header_read_cells=vectors,
            common_header_write_cells=epoch_rows,
            source_encoding_abs_values=values,
            source_encoding_values=values,
            source_encoding_groups=header_cells,
            source_encoding_comparisons=values - header_cells,
            integer_abs_values=16 * windows * c * panels,
            exact_coordinate_or_values=16 * windows * c * panels,
            integer_normalization_values=16 * windows * c * panels,
            digit_presence_values=32 * windows * c * panels,
            exact_coordinate_ctz_rows=vectors,
            integer_alignment_values=64 * windows * c * panels,
            integer_digit_split_values=16 * windows * c * panels,
            rowmask_write_bits=2 * vectors,
            rowmask_read_bits=2 * vectors,
            fp32_epilogue_multiplications=vectors * 128,
            fp32_pot_shifts=vectors * 128,
            source_arg_code_write_bytes=stored,
            source_arg_header_write_bytes=2 * header_cells,
            operand_code_buffer_write_bytes=32 * windows * c * panels,
            operand_step_buffer_write_bytes=2 * vectors,
            operand_step_buffer_read_bytes=2 * vectors,
        )
        expected_result = 24 * m * 128 + 5120
        both = dict(a)
        for name in (
            "array_lhs_payload_bytes",
            "array_result_payload_bytes",
            "dense_i8_macs",
            "fp32_pot_shifts",
        ):
            both[name] *= 2
        both["fp32_pair_additions"] = vectors * 128
        assert both == row["two_part_actions"]
    else:
        py, px = preparation_axis(h, ty, policy["preparation"]), preparation_axis(
            w, tx, policy["preparation"]
        )
        prep_m, prep_pixels = py[0] * px[0], py[1] * px[1]
        assert (row["preparation_windows"], row["preparation_source_pixels"]) == (
            prep_m,
            prep_pixels,
        )
        prep = dict(
            raw_bf16_k_source=2 * prep_pixels * k,
            prepared_column_codes=4 * prep_m * k,
            prepared_column_steps=16 * prep_m,
            transform_scratch=16 * k,
            phase_control=4096,
            im2col_argument_reserve=profile["line_bytes"],
        )
        internal = policy["storage"] == "argument"
        retained = policy["storage"] in ("retained", "argument")
        consume = dict(
            operand_codes=0 if internal else (16 * m * c if retained else m * k),
            operand_steps_or_fifo=(
                0 if internal else (64 * m * groups if retained else 4 * m)
            ),
            weight_expansion_staging=expanded,
            phase_control=4096,
            im2col_argument_reserve=profile["line_bytes"],
        )
        if internal:
            cache.update(
                retained_transform_codes=16 * m * c,
                retained_transform_steps=64 * m * groups,
            )
        sizes = []
        for name, fixed in (("prepare", prep), ("consume", consume)):
            layout, size = packing(dict(**cache, **fixed))
            sizes.append(size)
            assert row["phases"][name] == dict(arguments=layout, reserved_bytes=size)
        total = max(sizes)
        stage, size = (
            ({}, 0)
            if internal
            else packing(
                dict(
                    transformed_codes=16 * m * c,
                    transformed_steps=64 * m * groups,
                    stage_control=4096,
                )
            )
        )
        assert (
            stage == row["general_stage"]
            and size
            == row["general_stage_reserved_bytes"]
            <= profile["available_general_stage_budget"]
        )
        passes = 1 if retained else panels
        codes, steps = 16 * windows * c, 64 * windows * groups
        a.update(
            gm_raw_read_bytes=2 * py[2] * px[2] * c,
            gm_transform_code_write_bytes=0 if internal else codes,
            gm_transform_step_write_bytes=0 if internal else steps,
            gm_transform_code_read_bytes=0 if internal else codes * passes,
            gm_transform_step_read_bytes=0 if internal else steps * passes,
            fp32_transform_additions=32 * windows * c,
            source_bf16_value_reads=32 * windows * c,
            post_scale_rows=16 * windows * groups,
            post_fp32_division_values=16 * windows * c,
            post_abs_values=16 * windows * c,
            post_max_comparisons=16 * windows * (c - groups),
            fp32_epilogue_multiplications=2 * vectors * 128,
            source_arg_code_write_bytes=2 * py[2] * px[2] * c,
            operand_code_buffer_write_bytes=codes * (1 + passes),
            operand_step_buffer_write_bytes=steps * (1 + passes),
            operand_step_buffer_read_bytes=4 * vectors + steps,
        )
        expected_result = 24 * m * 128 + 4608
    assert total == row["argument_reserved_bytes"] <= profile["argument_budget"]
    assert expected_result == row["result_reserved_bytes"] <= profile["result_budget"]
    assert a == row["actions"], [
        (key, a.get(key), row["actions"].get(key))
        for key in a
        if a.get(key) != row["actions"].get(key)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "audit_joint_raw_winograd.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete" and source["experiments"]["dirty"] is False
    for name, value in source["source_sha256"].items():
        assert Path(name).name == name and digest(ROOT / "scripts" / name) == value
    names = source["action_names"]
    assert len(names) == len(set(names))
    checked = 0
    for profile in source["profiles"]:
        for row in profile["frontier"]:
            audit_profile_row(profile, row, names)
            checked += 1
        rows = profile["frontier"]
        for i, row in enumerate(rows):
            assert not any(
                i != j
                and all(other["actions"][key] <= row["actions"][key] for key in names)
                for j, other in enumerate(rows)
            )
    assert checked == source["frontier_points"]
    # The original raw points already have a separate independent audit. This
    # audit covers new witnesses; raw action projection is tested separately.
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    save_report(
        output / "report.json",
        dict(
            status="complete",
            **provenance,
            source_report=str(args.source.resolve().relative_to(ROOT)),
            source_report_sha256=digest(args.source),
            profiles_checked=len(source["profiles"]),
            frontier_points_checked=checked,
            raw_projection_scope="historical audited points, adapter unit check; not re-executed here",
            maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            limitations=[
                "Rechecks reported conditional witnesses and source events, not enumeration completeness, physical ports or energy.",
                "Dense one/two-part controls do not establish full-image value distributions or neural quality.",
            ],
        ),
    )
    print(f"representation audit: {checked} frontier points pass", flush=True)


if __name__ == "__main__":
    main()
