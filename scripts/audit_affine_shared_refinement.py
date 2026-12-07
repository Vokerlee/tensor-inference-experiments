"""Independently reconstruct shared affine queries and frozen work counters.

Does not import the carrier, new encoder or sparse receiving implementation.
The saved source transform is reused only after matching historical source
hashes. No receiving products or neural-quality inference are rerun here.
"""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report
from probe_affine_shared_refinement import coefficients

ROOT = Path(__file__).resolve().parents[1]


def direct_queries(source):
    lower = np.minimum(source.min(-1), np.float32(0))
    upper = np.maximum(source.max(-1), np.float32(0))
    span = upper.astype(np.float64) - lower.astype(np.float64)
    exact = np.where(span > 0, span / 255, 1)
    steps = exact.astype(np.float32)
    steps = np.where(
        steps.astype(np.float64) < exact, np.nextafter(steps, np.float32(np.inf)), steps
    )
    assert np.all(steps >= 2 * np.finfo(np.float32).tiny)
    zero = np.clip(np.rint(-lower / steps), 0, 255).astype(np.int16)
    zero = np.where(span == 0, 128, zero).astype(np.int16)
    normalized = source / steps[..., None]
    coarse = (np.clip(np.rint(normalized) + zero[..., None], 0, 255) - 128).astype(
        np.int32
    )
    fine = np.rint(normalized * np.float32(2)).astype(np.int32)
    high = np.floor_divide(fine + 128, 256)
    degree = np.count_nonzero(high, axis=-1)
    selected = (span > 0) & (degree <= 4)
    codes = np.where(selected[..., None], fine, coarse).astype(np.int32)
    centers = np.where(selected, 0, 128 - zero).astype(np.int16)
    scales = np.where(selected, steps / np.float32(2), steps).astype(np.float32)
    return (
        codes,
        scales,
        centers,
        selected,
        high,
        degree,
        coarse,
        steps,
        (128 - zero).astype(np.int16),
    )


def check_group(source, record):
    (
        codes,
        steps,
        centers,
        refined,
        candidate_high,
        degree,
        coarse,
        coarse_steps,
        coarse_centers,
    ) = direct_queries(source)
    target = record["policies"]["shared-affine-half-step-s4"]
    base = record["policies"]["zero-point8"]
    for key, value in (
        ("source_codes", codes),
        ("source_steps", steps),
        ("source_centers", centers),
    ):
        assert array_identity(value) == target[key], key
    for key, value in (
        ("source_codes", coarse),
        ("source_steps", coarse_steps),
        ("source_centers", coarse_centers),
    ):
        assert array_identity(value) == base[key], key
    high = (codes + 128) // 256
    low = codes - 256 * high
    selected_degree = np.count_nonzero(high, axis=-1)
    rows = int(np.count_nonzero(selected_degree))
    entries = int(selected_degree.sum())
    contexts = 16 * 4
    work = target["work"]
    expected = dict(
        matrix_low_vectors=4 * int(np.any(low != 0, axis=-1).sum()),
        matrix_high_vectors=0,
        sparse_correction_vectors=4 * rows,
        padded_vector_correction_steps=4 * entries,
        rhs_row_read_bytes=128 * 4 * entries,
        maximum_sparse_coefficient=int(np.abs(high).max(initial=0)),
        source_sparse_rows=rows,
        source_sparse_entries=entries,
        offset_correction_vectors=4 * int(np.count_nonzero(centers)),
        prepared_weight_panels=contexts,
    )
    # The recorded fixed W banks have nonzero context sums, as independently
    # exercised by the original affine control. This equality is case-specific.
    for key, value in expected.items():
        assert work[key] == value, (key, work[key], value)
    observed = record["shared_preparation"]
    expected_source = dict(
        source_rows=steps.size,
        refined_rows=int(refined.sum()),
        selected_zero_high_rows=int((refined & (degree == 0)).sum()),
        sparse_high_entries=entries,
        magnitude_two_high_entries=int(np.count_nonzero(np.abs(high) == 2)),
        current_range_values=source.size,
        fp32_source_divisions=source.size,
        fp32_zero_point_divisions=steps.size,
        integer_query_values=2 * source.size,
        proposed_packed_carrier_bytes=steps.size * ((12 * source.shape[-1] + 7) // 8),
        actual_carrier_bytes=source.size * 2,
    )
    for key, value in expected_source.items():
        assert observed[key] == value, (key, observed[key], value)
        assert target["selection"][key] == value, ("selection", key)
    decoded = (codes.astype(np.float64) + centers[..., None]) * steps[..., None]
    error = float(np.sum((decoded - source.astype(np.float64)) ** 2))
    assert error == target["source_error_squared"]
    return dict(
        source_values=source.size,
        source_rows=steps.size,
        refined_rows=int(refined.sum()),
        zero_high_rows=int((refined & (degree == 0)).sum()),
        high_entries=entries,
        magnitude_two_entries=expected_source["magnitude_two_high_entries"],
        work=expected,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.source.read_text())
    assert report["status"] == "complete" and len(report["operators"]) == 12
    assert not report["experiments"]["dirty"]
    revision = report["experiments"]["commit"]
    for name, sha in report["source_sha256"].items():
        blob = subprocess.check_output(
            ["git", "show", revision + ":scripts/" + name], cwd=ROOT
        )
        assert hashlib.sha256(blob).hexdigest() == sha, name
    for item in report["input_reports"]:
        assert digest(ROOT / item["path"]) == item["sha256"]
    historical = json.loads((ROOT / report["input_reports"][2]["path"]).read_text())
    old = {
        (o["capture"], o["layer"]): next(
            c for c in o["cases"] if c["name"] == "range-carry-t4-g1"
        )
        for o in historical["operators"]
    }
    destination = args.output.resolve()
    destination.relative_to(ROOT / "results")
    destination.mkdir(parents=True, exist_ok=False)
    checked = []
    for op in report["operators"]:
        path = ROOT / op["source_arrays"]
        assert digest(path) == op["source_arrays_sha256"]
        with np.load(path, allow_pickle=False) as data:
            source = coefficients(data["patches"])
        group_records = []
        prior = old[op["capture"], op["layer"]]
        for g, group in enumerate(op["groups"]):
            value = source[..., g * 256 : (g + 1) * 256]
            assert array_identity(value) == group["source"]
            for key in (
                "source_codes",
                "source_steps",
                "source_centers",
                "integer_output_identity",
                "fp32_source_retirement_identity",
            ):
                assert (
                    group["policies"]["old-two-div-hybrid"][key]
                    == prior["groups"][g][key]
                )
            group_records.append(check_group(value, group))
        case = next(c for c in op["cases"] if c["name"] == "old-two-div-hybrid")
        assert case["output_identity"] == prior["output_identity"]
        assert case["metrics"] == prior["metrics"]
        checked.append(
            dict(capture=op["capture"], layer=op["layer"], groups=group_records)
        )
    assert "torch" not in sys.modules
    result = dict(
        status="complete",
        source_report=str(args.source),
        source_report_sha256=digest(args.source),
        source_revision=revision,
        verified_source_files=len(report["source_sha256"]),
        operators=checked,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        limitations=[
            "Independent direct queries and integer work counts, not a second neural or receiving-output run.",
            "The imported transform module transitively loads helpers but their encoder/carrier/selector functions are not called.",
            "Nonzero fixed weight contexts/sums are case-specific original controls; these equations are not a universal counter model for zero banks.",
        ],
    )
    save_report(destination / "report.json", result)
    print(
        json.dumps(
            dict(
                status="complete",
                operators=len(checked),
                source_files=result["verified_source_files"],
            )
        )
    )


if __name__ == "__main__":
    main()
