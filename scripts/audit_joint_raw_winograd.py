"""Independent count, arena and physical-slot audit of saved raw schedules.

Does not import the schedule enumerator, its miss formula or replacement helper.
This verifies reported points, not completeness over every legal schedule.
"""

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import resource
import struct

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]


def axis(pixels, tile):
    windows = (pixels + 1) // 2
    spans = [
        min(pixels, 2 * min(start + tile, windows) + 1) - max(0, 2 * start - 1)
        for start in range(0, windows, tile)
    ]
    return len(spans), max(spans), sum(spans)


@lru_cache(maxsize=16384)
def replay(distinct, passes, slots, policy):
    """Independent chronological slot replay; MIN uses cyclic next positions."""
    count = distinct * passes
    assert 0 < count <= 1_000_000 and 0 < slots <= 4096
    contents, touch = {}, {}
    free = list(range(slots))
    trace_hash = hashlib.sha256()
    references_hash = hashlib.sha256()
    misses, previous = 0, -1
    for pos in range(count):
        block = pos % distinct
        references_hash.update(struct.pack("<i", block))
        victim = -1
        hit = block in contents and policy != "cold"
        if policy == "cold":
            victim, slot = previous, 0
            previous = block
        elif hit:
            slot = contents[block]
        else:
            if free:
                slot = free.pop(0)
            else:
                if policy == "min":

                    def next_position(value):
                        following = pos + (value - block) % distinct
                        return following if following < count else count + 1

                    victim = max(
                        contents, key=lambda value: (next_position(value), value)
                    )
                elif policy == "mru":
                    victim = max(contents, key=touch.__getitem__)
                else:
                    assert policy == "pinned"
                    victim = min(
                        (
                            value
                            for value in contents
                            if not (slots < distinct and value < slots - 1)
                        ),
                        key=touch.__getitem__,
                    )
                slot = contents.pop(victim)
                touch.pop(victim)
            contents[block] = slot
        if policy != "cold":
            touch[block] = pos
            assert len(contents) <= slots and len(set(contents.values())) == len(
                contents
            )
        misses += not hit
        trace_hash.update(struct.pack("<4i", block, int(hit), victim, slot))
    return dict(
        misses=misses,
        references=dict(dtype="<i4", shape=[count], sha256=references_hash.hexdigest()),
        trace=dict(dtype="<i4", shape=[count, 4], sha256=trace_hash.hexdigest()),
    )


def audit_row(profile, row):
    shape, policy = profile["shape"], profile["policy"]
    h, w, c, n = (shape[name] for name in ("height", "width", "channels", "outputs"))
    ty, tx = row["tile_windows"]
    y, x = axis(h, ty), axis(w, tx)
    m, pixels = ty * tx, y[1] * x[1]
    groups, panels = (c + 255) // 256, n // 128
    assert n % 128 == 0
    assert policy["weights"] == "padded" or c <= 256 or c % 256 == 0
    cohorts, slots, k = y[0] * x[0], row["cache_slots"], min(c, 256)
    phases = panels if policy["loop"] == "panel" else 1
    distinct = (
        16 * groups * (panels if phases == 1 and policy["loop"] == "cohort" else 1)
    )
    contexts = 16 * groups * panels * cohorts
    stream = policy["frontend"] == "stream"
    retained = policy["source"] == "retained"
    code = 32768 if policy["weights"] == "padded" else k * 128
    expansion = 32768 if policy["weights"] == "compact-expanded" and code < 32768 else 0
    program = code if policy["weights"] == "live" else 32768
    fixed = dict(
        raw_bf16_source=2 * pixels * (c if retained else k),
        operand_codes=k if stream else 4 * m * k,
        operand_steps_or_fifo=4 * m if stream else 16 * m,
        transform_scratch=8 * k if stream else 16 * k,
        weight_expansion_staging=expansion,
        frontend_control=4096,
        im2col_argument_reserve=profile["line_bytes"],
    )
    expected_sizes = dict(
        **fixed,
        cached_weight_codes=slots * code,
        cached_weight_steps=slots * 512,
        weight_slot_directory=slots * 8,
    )
    offset = 0
    for name, size in expected_sizes.items():
        offset = (offset + 63) // 64 * 64
        assert row["arguments"][name] == dict(offset=offset, bytes=size)
        offset += size
    assert set(row["arguments"]) == set(expected_sizes)
    assert (
        row["argument_reserved_bytes"]
        == (offset + 63) // 64 * 64
        <= profile["argument_budget"]
    )
    assert (
        row["result_reserved_bytes"] == 24 * m * 128 + 4608 <= profile["result_budget"]
    )
    actual = replay(distinct, cohorts, slots, policy["cache"])
    minimum = replay(distinct, cohorts, slots, "min")
    check = row["weight_replay"]
    assert (
        actual == check["trace_evidence"] and minimum == check["minimum_trace_evidence"]
    )
    misses = actual["misses"] * phases
    assert check["actual_fetches"] == misses
    assert check["min_fetch_bound"] == minimum["misses"] * phases <= misses
    assert (
        check["references_per_phase"] == distinct * cohorts
        and check["phases"] == phases
    )
    assert check["min_general_weight_code_bytes"] == minimum["misses"] * phases * code
    assert check["min_general_weight_scale_bytes"] == minimum["misses"] * phases * 512
    if policy["cache"] == "mru":
        assert minimum["misses"] == actual["misses"]
    source_passes = panels
    if (retained or groups == 1) and (policy["loop"] == "cohort" or cohorts == 1):
        source_passes = 1
    windows = (h + 1) // 2 * ((w + 1) // 2)
    expected = dict(
        windows=m,
        source_pixels=pixels,
        cohorts=cohorts,
        groups=groups,
        panels=panels,
        distinct_contexts_per_phase=distinct,
        cache_phases=phases,
        weight_fetches=misses,
        source_passes=source_passes,
        general_source_bytes=2 * y[2] * x[2] * c * source_passes,
        general_weight_code_bytes=misses * code,
        general_weight_scale_bytes=misses * 512,
        array_context_activations=contexts,
        array_program_code_bytes=contexts * program,
        weight_scale_context_service_bytes=contexts * 512,
        weight_expansion_write_bytes=contexts * expansion,
        generated_zero_weight_bytes=contexts * (32768 - code) if expansion else 0,
        weight_cache_tag_writes=misses + slots * phases,
        frontend_scalar_additions=(48 if stream else 32) * windows * c * panels,
        frontend_source_value_reads=(64 if stream else 32) * windows * c * panels,
        frontend_abs_values=16 * windows * c * panels,
        frontend_maximum_comparisons=16 * windows * (c - groups) * panels,
        frontend_scale_rows=16 * windows * groups * panels,
        frontend_division_values=16 * windows * c * panels,
        dense_input_vectors=16 * windows * groups * panels,
        matrix_lhs_payload_bytes=16 * windows * groups * panels * 256,
        matrix_output_payload_bytes=16 * windows * groups * panels * 512,
        useful_integer_macs=16 * windows * c * n,
        padded_integer_macs=16 * windows * groups * panels * 256 * 128,
        receiver_float_additions=(28 * groups - 4) * windows * panels * 128,
        final_fp32_output_bytes=4 * h * w * n,
    )
    assert all(row[key] == value for key, value in expected.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py")
    )
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete" and source["experiments"]["dirty"] is False
    for name, value in source["source_sha256"].items():
        assert Path(name).name == name and digest(ROOT / "scripts" / name) == value
    checked = 0
    for profile in source["profiles"]:
        for row in profile["frontier"]:
            audit_row(profile, row)
            checked += 1
        axes = profile["frontier_axes"]
        for i, row in enumerate(profile["frontier"]):
            assert not any(
                i != j and all(other[key] <= row[key] for key in axes)
                for j, other in enumerate(profile["frontier"])
            )
    assert checked == source["frontier_points"]
    assert len(source["profiles"]) == source["profiles_checked"]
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
            maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            limitations=[
                "Rechecks reported points, not enumeration completeness or schedules outside the declared family.",
                "No clock, bank-throughput, energy or new neural-quality validation.",
            ],
        ),
    )
    print(f"independent audit: {checked} frontier points pass", flush=True)


if __name__ == "__main__":
    main()
