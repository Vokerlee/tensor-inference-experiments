"""Match bounded producer rows to existing frozen exact-code identities.

Only saved activation patches are loaded. Golden full arrays validate arithmetic
and are not deployed buffers. No weights, matrix products or neural outputs run.
"""

import argparse
import hashlib
import json
from pathlib import Path
import resource

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from producer_coordinate_stream import coordinate_rows, prepare_headers
from producer_exact_winograd import tile_major
from producer_grid import quantize
from producer_grid_stripes import grid_stripe, prepare_stripe


ROOT = Path(__file__).resolve().parents[1]
STABLE_SOURCES = (
    "producer_grid.py",
    "producer_grid_winograd.py",
    "winograd_input_encoding.py",
    "exact_dyadic_packing.py",
)
SOURCES = (
    "producer_coordinate_stream.py",
    "raw_winograd_column_cache.py",
    "producer_exact_winograd.py",
    "producer_grid.py",
    "producer_grid_stripes.py",
    "producer_grid_winograd.py",
    "exact_dyadic_packing.py",
    "one_sided_post_precision.py",
    "winograd_input_encoding.py",
    "winograd_error_observer.py",
    "winograd_reference.py",
    "winograd_precision_control.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
)


def verify_parent_helpers(source, root):
    for name in STABLE_SOURCES:
        assert source["source_sha256"][name] == digest(root / "scripts" / name)
    name = "producer_exact_winograd.py"
    # prepare_grid was extracted after the historical report. Its wrapper
    # file hash changes; every generated code/exponent still has to match
    # that report's immutable identities below, without a new baseline.
    previous, current = source["source_sha256"][name], digest(root / "scripts" / name)
    return dict(
        name=name,
        parent_sha256=previous,
        current_sha256=current,
        unchanged=previous == current,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (Path(__file__).name, *SOURCES))
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete" and len(source["operators"]) == 48
    helper_revision = verify_parent_helpers(source, ROOT)
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        parent_helper_source=helper_revision,
        operators=[],
        limitations=[
            "Same old activation patches and producer encoding, not new inputs or full-network inference.",
            "Golden full transforms and window-gather copies are offline validation arrays, not proposed local buffers.",
            "Streaming codes/exponents hand off to old exact-product arithmetic; matrix products and neural outputs are not rerun.",
            "Common headers charge a separate source-code/metadata scan; no free producer zero flag is assumed.",
            "Caller-owned source/common headers, downstream mask/exponent FIFO and result state remain additional; bank rate, clocks and energy are unproved.",
        ],
    )
    values_checked = 0
    for old in source["operators"]:
        path = ROOT / old["source_arrays"]
        assert digest(path) == old["source_arrays_sha256"]
        with np.load(path, allow_pickle=False) as arrays:
            patches = arrays["patches"]
        grid = quantize(torch.from_numpy(patches), group=128, spatial=1, bits=8)
        assert array_identity(grid.codes.numpy()) == old["producer"]["producer_codes"]
        assert (
            array_identity(grid.exponents.numpy())
            == old["producer"]["producer_exponents"]
        )
        case = next(c for c in old["cases"] if c["key"] == "exact-producer-trim")
        checks = []
        for group in case["groups"]:
            first = group["channel_start"]
            stripe = grid_stripe(grid, first)
            windows = stripe.windows(0, 4 * len(patches), tile=2, padding=0)
            codes = tile_major(windows.codes.numpy(), len(patches))
            exponents = tile_major(windows.exponents.numpy(), len(patches))
            k = stripe.shape[1]
            headers = prepare_headers(codes, exponents, channels=k)
            golden = prepare_stripe(grid, first)
            assert array_identity(golden.codes[:, :, :k]) == group["source_codes"]
            assert array_identity(golden.exponents[..., 0]) == group["source_exponents"]
            coordinates = []
            for i in range(4):
                for j in range(4):
                    value_hash, exponent_hash = hashlib.sha256(), hashlib.sha256()
                    low_hash, high_hash = hashlib.sha256(), hashlib.sha256()
                    presence_histogram = [0, 0, 0, 0]
                    for row in coordinate_rows(codes, exponents, headers, i, j):
                        value = row.low.astype(np.int32) + 256 * row.high.astype(
                            np.int32
                        )
                        np.testing.assert_array_equal(
                            value, golden.codes[4 * i + j, row.window, :k]
                        )
                        assert (
                            int(row.exponent)
                            == golden.exponents[4 * i + j, row.window, 0]
                        )
                        value_hash.update(value.tobytes())
                        exponent_hash.update(np.int32(row.exponent).tobytes())
                        low_hash.update(row.low.tobytes())
                        high_hash.update(row.high.tobytes())
                        presence_histogram[row.presence] += 1
                        values_checked += k
                        assert (
                            row.transform_scratch_bytes == 4 * k
                            and row.digit_buffer_bytes == 2 * k
                        )
                    assert (
                        value_hash.hexdigest()
                        == array_identity(golden.codes[4 * i + j, :, :k])["sha256"]
                    )
                    assert (
                        exponent_hash.hexdigest()
                        == array_identity(golden.exponents[4 * i + j, :, 0])["sha256"]
                    )
                    coordinates.append(
                        dict(
                            coordinate=i,
                            column=j,
                            windows=len(codes),
                            channels=k,
                            code_sha256=value_hash.hexdigest(),
                            exponent_i32_sha256=exponent_hash.hexdigest(),
                            low_i8_sha256=low_hash.hexdigest(),
                            high_i8_sha256=high_hash.hexdigest(),
                            presence_histogram=presence_histogram,
                        )
                    )
            potential = sum(
                c["presence_histogram"][1]
                + c["presence_histogram"][2]
                + 2 * c["presence_histogram"][3]
                for c in coordinates
            )
            panels = group["weight_codes"]["shape"][2] // 128
            assert panels * 128 == group["weight_codes"]["shape"][2]
            assert group["issued_vectors"] <= potential * panels
            checks.append(
                dict(
                    channel_start=first,
                    channels=k,
                    coordinates=coordinates,
                    common_header_bytes=headers.common_exponents.nbytes,
                    header_source_values_examined=headers.source_values_examined,
                    header_scale_cells_examined=headers.source_scale_cells_examined,
                    transform_scratch_bytes=4 * k,
                    digit_buffer_bytes=2 * k,
                    transform_scalar_additions=48 * len(codes) * k,
                    alignment_source_value_reads=64 * len(codes) * k,
                    normalized_coordinate_rows=16 * len(codes),
                    potential_digit_vectors_per_panel=potential,
                    historical_issued_vectors=group["issued_vectors"],
                    potential_vectors_all_weight_contexts=potential * panels,
                )
            )
        identity = {
            key: old[key]
            for key in (
                "capture",
                "layer",
                "source_arrays",
                "source_arrays_sha256",
                "weight_fp32_sha256",
                "bias_fp32_sha256",
            )
        }
        report["operators"].append(dict(**identity, groups=checks))
        save_report(output / "report.json", report)
        print(
            f"operator {len(report['operators'])}: all producer row codes/exponents match",
            flush=True,
        )
    groups = [g for o in report["operators"] for g in o["groups"]]
    report.update(
        status="complete",
        code_values_checked=values_checked,
        coordinates_checked=sum(len(g["coordinates"]) for g in groups),
        maximum_transform_scratch_bytes=max(
            g["transform_scratch_bytes"] for g in groups
        ),
        maximum_digit_buffer_bytes=max(g["digit_buffer_bytes"] for g in groups),
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
