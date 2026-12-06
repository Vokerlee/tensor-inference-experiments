"""Independent producer arena/count/cache audit; no enumerator imports."""

import argparse
import json
from pathlib import Path
import resource

from audit_joint_raw_winograd import axis, replay
from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance

ROOT = Path(__file__).resolve().parents[1]
AXES = (
    "general_source_bytes",
    "general_weight_code_bytes",
    "general_weight_scale_bytes",
    "array_context_activations",
    "array_program_code_bytes",
    "weight_expansion_write_bytes",
    "frontend_scalar_additions",
    "frontend_source_value_reads",
    "weight_cache_tag_writes",
)


def audit_row(profile, row):
    s, p = profile["shape"], profile["policy"]
    h, w, c, n = (s[k] for k in ("height", "width", "channels", "outputs"))
    ty, tx = row["tile_windows"]
    y, x = axis(h, ty), axis(w, tx)
    m, pixels = ty * tx, y[1] * x[1]
    g, panels, k = (c + 255) // 256, n // 128, min(c, 256)
    assert n % 128 == 0 and p["frontend"] == "stream" and p["cache"] == "mru"
    padded = profile["padded_source"]
    resident = c if p["source"] == "retained" else k
    stored = (resident + 127) // 128 * 128 if padded else resident
    code = 32768 if p["weights"] == "padded" else k * 128
    expansion = 32768 if p["weights"] == "compact-expanded" and code < 32768 else 0
    slots = row["cache_slots"]
    phases = panels if p["loop"] == "panel" else 1
    distinct = 16 * g * (panels if p["loop"] == "cohort" else 1)
    sizes = dict(
        producer_source_codes=pixels * stored,
        producer_source_exponents=2 * pixels * ((resident + 127) // 128),
        current_common_headers=2 * m,
        transform_scratch=4 * k,
        digit_buffers=2 * k,
        padded_lhs_staging=256,
        async_source_exponents=2 * m,
        async_presence_masks=(m + 3) // 4,
        weight_expansion_staging=expansion,
        frontend_control=4096,
        im2col_argument_reserve=profile["line_bytes"],
        cached_weight_codes=slots * code,
        cached_weight_steps=slots * 512,
        weight_slot_directory=slots * 8,
    )
    end = 0
    for name, size in sizes.items():
        end = (end + 63) // 64 * 64
        assert row["arguments"][name] == dict(offset=end, bytes=size), (
            name,
            row["tile_windows"],
        )
        end += size
    assert set(sizes) == set(row["arguments"])
    assert (
        row["argument_reserved_bytes"]
        == (end + 63) // 64 * 64
        <= profile["argument_budget"]
    )
    assert (
        row["result_reserved_bytes"] == 24 * m * 128 + 5120 <= profile["result_budget"]
    )
    cohorts = y[0] * x[0]
    actual = replay(distinct, cohorts, slots, "mru")
    minimum = replay(distinct, cohorts, slots, "min")
    check = row["weight_replay"]
    assert (
        actual == check["trace_evidence"] and minimum == check["minimum_trace_evidence"]
    )
    assert actual["misses"] == minimum["misses"]
    misses = actual["misses"] * phases
    assert check["actual_fetches"] == check["min_fetch_bound"] == misses
    assert check["min_general_weight_code_bytes"] == misses * code
    assert check["min_general_weight_scale_bytes"] == misses * 512
    assert (
        check["references_per_phase"] == distinct * cohorts
        and check["phases"] == phases
    )
    passes = panels
    if (p["source"] == "retained" or g == 1) and (
        p["loop"] == "cohort" or cohorts == 1
    ):
        passes = 1
    windows = (h + 1) // 2 * ((w + 1) // 2)
    contexts = 16 * g * panels * cohorts
    source_code = y[2] * x[2] * passes * ((c + 127) // 128 * 128 if padded else c)
    source_header = 2 * y[2] * x[2] * passes * ((c + 127) // 128)
    original = 2 * h * w * c
    encoded = (
        h * w * (((c + 127) // 128 * 128 if padded else c) + 2 * ((c + 127) // 128))
    )
    coordinates = 16 * windows * g * panels
    expected = dict(
        windows=m,
        source_pixels=pixels,
        cohorts=cohorts,
        groups=g,
        panels=panels,
        distinct_contexts_per_phase=distinct,
        cache_phases=phases,
        weight_fetches=misses,
        source_passes=passes,
        general_source_bytes=source_code + source_header,
        general_source_code_bytes=source_code,
        general_source_header_bytes=source_header,
        general_weight_code_bytes=misses * code,
        general_weight_scale_bytes=misses * 512,
        array_context_activations=contexts,
        array_program_code_bytes=contexts * (code if p["weights"] == "live" else 32768),
        weight_scale_context_service_bytes=contexts * 512,
        weight_expansion_write_bytes=contexts * expansion,
        generated_zero_weight_bytes=contexts * (32768 - code) if expansion else 0,
        weight_cache_tag_writes=misses + slots * phases,
        frontend_scalar_additions=48 * windows * c * panels,
        frontend_source_value_reads=64 * windows * c * panels,
        frontend_abs_values=16 * windows * c * panels,
        frontend_maximum_comparisons=2
        * windows
        * (16 * ((c + 127) // 128) - g)
        * panels,
        frontend_scale_rows=coordinates,
        frontend_division_values=0,
        useful_integer_macs=16 * windows * c * n,
        receiver_float_additions=(28 * g - 4) * windows * panels * 128,
        final_fp32_output_bytes=4 * h * w * n,
        source_bf16_whole_layer_payload_bytes=original,
        source_encoded_whole_layer_payload_bytes=encoded,
        encoded_source_payload_fits_64mib=encoded <= 64 * 1024**2,
        bf16_source_payload_fits_64mib=original <= 64 * 1024**2,
        upstream_producer_quantized_values=h * w * c,
        upstream_producer_scale_cells=h * w * ((c + 127) // 128),
        fused_arrival_source_write_bytes=encoded,
        fused_arrival_general_source_io_bytes=encoded + source_code + source_header,
        prepass_original_source_write_bytes=original,
        prepass_quantizer_source_read_bytes=original,
        prepass_encoded_source_write_bytes=encoded,
        prepass_general_source_io_bytes=2 * original
        + encoded
        + source_code
        + source_header,
        frontend_integer_header_values_examined=16 * windows * c * panels,
        frontend_header_scale_cells_examined=16 * windows * ((c + 127) // 128) * panels,
        frontend_integer_alignment_values=64 * windows * c * panels,
        frontend_alignment_exponent_value_uses=64 * windows * c * panels,
        frontend_or_values=16 * windows * c * panels,
        frontend_ctz_rows=coordinates,
        frontend_digit_split_values=16 * windows * c * panels,
        coordinate_row_contexts=coordinates,
        minimum_digit_vectors=0,
        maximum_digit_vectors=2 * coordinates,
        matrix_lhs_payload_bytes_maximum=2 * coordinates * 256,
        matrix_output_payload_bytes_maximum=2 * coordinates * 512,
        padded_integer_macs_maximum=2 * coordinates * 256 * 128,
        receiver_pair_additions_maximum=coordinates * 128,
        receiver_high_shift_values_maximum=coordinates * 128,
    )
    for key, value in expected.items():
        assert row[key] == value, (key, row[key], value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            "audit_joint_producer_winograd.py",
            "audit_joint_raw_winograd.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete" and not source["experiments"]["dirty"]
    for name, sha in source["source_sha256"].items():
        assert digest(ROOT / "scripts" / name) == sha
    checked = 0
    for profile in source["profiles"]:
        for row in profile["frontier"]:
            audit_row(profile, row)
            checked += 1
        for i, row in enumerate(profile["frontier"]):
            assert not any(
                i != j and all(other[key] <= row[key] for key in AXES)
                for j, other in enumerate(profile["frontier"])
            )
    assert (
        checked == source["frontier_points"]
        and len(source["profiles"]) == source["profiles_checked"] == 384
    )
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="complete",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        profiles_checked=len(source["profiles"]),
        frontier_points_checked=checked,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        limitations=[
            "Independent saved-point arena/source/prepass/digit/cache replay; no enumerator or miss-formula import. Does not establish enumeration completeness, physical ports/energy or full-network quality."
        ],
    )
    save_report(output / "report.json", report)
    print(f"independent producer audit: {checked} points PASS", flush=True)


if __name__ == "__main__":
    main()
