#!/usr/bin/env python3
"""Independently verify exact family identities and saved region metrics.

No candidate executor or transform constructor is imported. Native products
and prepared quantized coefficients are not independently replayed here.
"""

import argparse
from fractions import Fraction
import json
from math import ceil
from pathlib import Path

import numpy as np

from archive_selective_reference_evidence import digest
from campaign_source_audit import verify_source
from winograd_selection_audit import norm_squared, oracle_switch, same


FORMATS = ("bf16", "pot", "linear")
ROOT = Path(__file__).resolve().parents[1]


def verify_flat_identity(metadata):
    """Python integer tensor audit, independent of all candidate constructors."""
    forms = metadata["forms"]
    b, g, a = (forms[name] for name in ("source", "kernel", "output"))
    planes = len(b)
    denominator = metadata["output_denominator"]
    if (
        not planes
        or metadata["real_products"] != planes
        or metadata["source_extent"] != 6
        or metadata["output_tile"] != 4
        or type(denominator) is not int
        or denominator < 1
        or [list(map(len, matrix)) for matrix in (b, g, a)]
        != [[36] * planes, [9] * planes, [16] * planes]
        or any(
            type(value) is not int
            for matrix in (b, g, a)
            for row in matrix
            for value in row
        )
    ):
        raise ValueError("complete integer common-output flat forms required")
    expected_nonzero = {
        name: sum(value != 0 for row in forms[name] for value in row)
        for name in ("source", "kernel", "output")
    }
    if metadata["nonzero_coefficients"] != expected_nonzero:
        raise ValueError("flat coefficient count differs from recorded forms")
    for output in range(16):
        y, x = divmod(output, 4)
        for tap in range(9):
            r, s = divmod(tap, 3)
            for source in range(36):
                value = sum(
                    a[p][output] * g[p][tap] * b[p][source] for p in range(planes)
                )
                if value != denominator * int(source == (y + r) * 6 + x + s):
                    raise ValueError(
                        "recorded flat forms fail exact convolution identity"
                    )
    return 5184


def product_planes(metadata):
    if "forms" in metadata:
        return len(metadata["forms"]["source"])
    return len(metadata["stages"]["input"]["coefficients"]) ** 2


def verify_identity(stages):
    if "forms" in stages:
        return verify_flat_identity(stages)
    if "real_products" in stages:
        raise ValueError("flat coefficient matrices are missing")
    stages = stages["stages"]
    matrices = {
        name: [
            [Fraction(value) for value in row] for row in stages[name]["coefficients"]
        ]
        for name in ("input", "weight", "output")
    }
    a, b, g = (matrices[name] for name in ("output", "input", "weight"))
    rank = len(b)
    if rank < 6 or [list(map(len, matrix)) for matrix in (a, b, g)] != [
        [rank] * 4,
        [6] * rank,
        [3] * rank,
    ]:
        raise ValueError("complete common-output convolution identity required")
    for output in range(4):
        for tap in range(3):
            for source in range(6):
                value = sum(
                    a[output][p] * b[p][source] * g[p][tap] for p in range(rank)
                )
                if value != int(source == output + tap):
                    raise ValueError(
                        "recorded transform fails exact convolution identity"
                    )
    return 72


def audit_operator(arrays, source, operator, rows, number, families):
    patches, reference = source["patches"], source["reference_fp64"]
    count, channels = patches.shape[:2]
    outputs = operator["output_shape"][1]
    narrow = operator["shape_only_bf16_f4_preferred_to_int8_f2"]
    baseline_name = "f4-bf16" if narrow else "f2-linear"
    baseline = source[baseline_name + "-error_squared"]
    bv = (
        operator["f4_bf16_work"]["bf16_partial_vectors"] // count
        if narrow
        else 64 * ceil(channels / 256) * ceil(outputs / 128)
    )
    unique = {(row["family"], row["format"]): row for row in rows}
    if len(unique) != len(rows) or len(rows) != len(families) * len(FORMATS):
        raise ValueError("complete unique family and precision controls required")
    checked = []
    for family in families:
        planes = product_planes(families[family])
        for format in FORMATS:
            name = family + "-" + format
            value = arrays[name + "-output"]
            if value.shape != reference.shape or not np.isfinite(value).all():
                raise ValueError("finite common-output candidate required")
            error = norm_squared(
                (value.astype(np.float64) - reference).reshape(count, -1)
            )
            same(arrays[name + "-error_squared"], error)
            if (
                family == "standard"
                and value.tobytes() != source[f"f4-{format}-output"].tobytes()
            ):
                raise ValueError("standard-family output bytes changed")
            k, itemsize = (128, 2) if format == "bf16" else (256, 1)
            vectors = planes * ceil(channels / k) * ceil(outputs / 128)
            opportunity = oracle_switch(
                baseline, error, np.full(count, bv), np.full(count, vectors), 1
            )
            row = unique[(family, format)]
            if "forms" in families[family] and row.get("real_products") != planes:
                raise ValueError("flat real-product count changed")
            if format != "bf16" and row.get("activation_scale_logical_bits") != (
                planes * count * ceil(channels / k) * (16 if format == "pot" else 32)
            ):
                raise ValueError("activation scale width changed")
            expected = {
                "operator": number,
                "layer": operator["layer"],
                "sample_regions": count,
                "baseline": baseline_name,
                "baseline_vectors_per_region": bv,
                "candidate_vectors_per_region": vectors,
                "same_sse_oracle_regions": opportunity["accepted_regions"],
                "same_sse_oracle_saved_vectors": opportunity["saved_vectors"],
                "K": k,
                "N": 128,
                "input_vectors": count * vectors,
                "weight_payload_bytes": planes
                * ceil(channels / k)
                * k
                * outputs
                * itemsize,
                "weight_scale_bytes": (
                    0 if format == "bf16" else planes * ceil(channels / k) * outputs * 4
                ),
                "activation_groups": (
                    0 if format == "bf16" else planes * count * ceil(channels / k)
                ),
                "output_dequant_scalar_multiplications": (
                    0
                    if format == "bf16"
                    else 2 * planes * count * ceil(channels / k) * outputs
                ),
                "transformed_source_values": planes
                * count
                * (ceil(channels / k) * k if format == "bf16" else channels),
            }
            if any(row[key] != value for key, value in expected.items()):
                raise ValueError("candidate work, capacity or oracle record changed")
            same(row["baseline_sample_sse"], baseline.sum())
            same(row["candidate_sample_sse"], error.sum())
            checked.append({"family": family, "format": format, **opportunity})
    return checked


def generate(campaign, source_directory, output):
    path = campaign / "report.json"
    report = json.loads(path.read_text())
    source_path = source_directory / "report.json"
    original = json.loads(source_path.read_text())
    if (
        report["kind"]
        not in (
            "verified-winograd-family-probe",
            "verified-bilinear-family-probe",
            "verified-flat-bilinear-family-probe",
        )
        or report["status"] != "complete"
        or not report["standard_outputs_byte_exact"]
        or digest(source_path) != report["source_probe_sha256"]
        or original["status"] != "complete"
        or report["checkpoint"] != original["checkpoint"]
        or len(report["operators"]) != len(original["operators"])
        or report["experiments"]["dirty"]
        or report["engine"]["dirty"]
    ):
        raise ValueError("complete unchanged family/source campaigns required")
    verify_source(report, ROOT)
    verify_source(original, ROOT)
    identity_entries = sum(
        verify_identity(family) for family in report["families"].values()
    )
    if len(report["rows"]) != len(report["operators"]) * len(report["families"]) * 3:
        raise ValueError("complete candidate metrics required")
    totals = {}
    for number, (operator, source_operator) in enumerate(
        zip(report["operators"], original["operators"])
    ):
        if any(
            operator[key] != source_operator[key]
            for key in (
                "layer",
                "input_shape",
                "output_shape",
                "patch_shape",
                "weight_fp32_sha256",
                "bias_fp32_sha256",
            )
        ):
            raise ValueError("matched source/operator contract changed")
        arrays_path, source_arrays_path = (
            campaign / operator["arrays"],
            source_directory / source_operator["arrays"],
        )
        if (
            arrays_path.name != operator["arrays"]
            or source_arrays_path.name != source_operator["arrays"]
            or digest(arrays_path) != operator["arrays_sha256"]
            or digest(source_arrays_path) != operator["source_arrays_sha256"]
            or operator["source_arrays_sha256"] != source_operator["arrays_sha256"]
        ):
            raise ValueError("frozen array evidence changed")
        rows = [row for row in report["rows"] if row["operator"] == number]
        with np.load(arrays_path, allow_pickle=False) as arrays, np.load(
            source_arrays_path, allow_pickle=False
        ) as source:
            checked = audit_operator(
                arrays, source, operator, rows, number, report["families"]
            )
        for row in checked:
            key = row["family"] + "-" + row["format"]
            total = totals.setdefault(
                key,
                {
                    name: 0
                    for name in (
                        "regions",
                        "accepted_regions",
                        "baseline_vectors",
                        "selected_vectors",
                        "saved_vectors",
                        "baseline_sample_sse",
                        "selected_sample_sse",
                    )
                },
            )
            for name in total:
                total[name] += row[name]
    summary = {
        "schema": 1,
        "status": "pass",
        "campaign_report_sha256": digest(path),
        "source_probe_sha256": digest(source_path),
        "auditor_sha256": {
            name: digest(Path(__file__).with_name(name))
            for name in (
                Path(__file__).name,
                "winograd_selection_audit.py",
                "campaign_source_audit.py",
            )
        },
        "exact_family_identities_checked": len(report["families"]),
        "exact_identity_entries_checked": identity_entries,
        "candidate_operator_records_checked": len(report["rows"]),
        "candidate_region_outputs_checked": sum(
            row["sample_regions"] for row in report["rows"]
        ),
        "same_sse_oracles": totals,
        "limitations": [
            "Independently verifies recorded rational convolution identities, output/error metrics, physical counters and standard-output byte equality; does not reexecute candidate products or rebuild quantized coefficients",
            "Original spatial FP64 references and native graph equality come from the frozen source probe",
            "An actual-error oracle is not a deployable controller; all decision, buffering, transform and traffic costs remain separate",
            "Equally weighted deterministic sample regions; no final-network, generative task or energy result",
        ],
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--source-probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = generate(args.campaign, args.source_probe, args.output)
    print(
        json.dumps(
            {key: value for key, value in summary.items() if key != "auditor_sha256"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
