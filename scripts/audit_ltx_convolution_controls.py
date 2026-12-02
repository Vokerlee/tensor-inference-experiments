#!/usr/bin/env python3
"""Independently replay sampled encoded LTX controls using NumPy/stdlib only.

Encoded operands are inherited, with fixed weights bound by exact array identity.
Compact campaigns need an explicit directory of regenerated encoded weights.
No Torch, producer, model or quantizer implementation is imported.
"""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from array_evidence_audit import audit_fields, digest, verify_array_identity
from campaign_source_audit import verify_source
from convolution3d_replay import SCHEMES, check_inverse, coefficients, reference
from encoded_product_replay import replay
from ltx_capture_data import attachment, call, load


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "audit_ltx_convolution_controls.py",
    "convolution3d_replay.py",
    "encoded_product_replay.py",
    "ltx_capture_data.py",
    "array_evidence_audit.py",
    "campaign_source_audit.py",
    "symbolic_fourier.py",
    "symbolic_fourier_46.py",
    "tensor_filter_forms.py",
    "bilinear_filter_forms.py",
    "rational_winograd.py",
)


def same_bytes(actual, expected):
    if (
        actual.dtype != expected.dtype
        or actual.shape != expected.shape
        or actual.tobytes() != expected.tobytes()
    ):
        raise ValueError("stored numeric array differs in format or value bytes")


def weight_arrays(directory, item, arrays):
    keys = ("weight_codes", "weight_scales")
    if item["contains_encoded_weights"]:
        result = {key: arrays[key] for key in keys}
    else:
        if directory is None:
            raise ValueError("compact integer replay requires --weight-arrays")
        relative = Path(item["arrays"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("encoded weight path escapes its declared directory")
        with np.load(directory / relative, allow_pickle=False) as archive:
            result = {key: archive[key] for key in keys}
    for key in keys:
        verify_array_identity(result[key], item["encoded_weight_identities"][key])
    return result


def inverse_descriptors(arrays, kind):
    axis = np.array([[1, 1, 1, 0], [0, 1, -1, -1]], np.float32)
    if kind == "spatial-f2":
        same_bytes(arrays["inverse_axis"], axis)
    elif kind != "direct-im2col":
        same_bytes(arrays["output_transform"], coefficients(kind).astype(np.float32))
    if kind == "temporal-f2-spatial-sfc46":
        same_bytes(
            arrays["spatial_output"], coefficients("spatial-sfc46").astype(np.float32)
        )
        same_bytes(arrays["temporal_output"], axis / np.float32(2))


def products(arrays, weights, item):
    q, s = arrays["codes"], arrays["scales"]
    w, t = weights["weight_codes"], weights["weight_scales"]
    actual, counters, lhs, rhs = replay(q, s, w, t)
    same_bytes(actual, arrays["plane_products"])
    same_bytes(lhs, arrays["lhs_nonzero"])
    same_bytes(rhs, arrays["rhs_nonzero"])
    planes, rows, groups, block = q.shape
    counters.update(
        activation_scale_logical_bits=s.size * 32,
        weight_code_bytes=w.nbytes,
        weight_scale_bytes=t.nbytes,
        source_code_bytes=q.nbytes,
        source_scale_bytes=s.nbytes,
        logical_real_products=planes,
        logical_source_rows=rows,
        Kgroups=groups,
        Npanels=(w.shape[-1] + 127) // 128,
        one_n128_k256_rhs_code_bytes=block * 128,
        all_planes_n128_k256_rhs_code_bytes=planes * block * 128,
        prepared_rhs_flag_bytes=rhs.nbytes,
        source_lhs_flag_bytes=lhs.nbytes,
    )
    if block != 256 or any(
        item[key] != value
        for key, value in counters.items()
        if key != "integer_dot_values"
    ):
        raise ValueError("stored payload or issue count differs from encoded operands")
    return actual, counters


def check_metrics(actual, expected, recorded, errors=None):
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError("finite outputs matching reference geometry required")
    error = np.square(actual.astype(np.float64) - expected).sum((1, 2, 3, 4))
    norm = np.square(expected).sum((1, 2, 3, 4))
    if (norm <= 0).any() or not np.isfinite(norm).all():
        raise ValueError("positive finite region reference energy required")
    if errors is not None and (
        errors.shape != error.shape
        or errors.dtype != np.float64
        or not np.allclose(
            error, errors, rtol=8 * expected.size * np.finfo(np.float64).eps, atol=0
        )
    ):
        raise ValueError("stored per-region error differs from output and reference")
    audit_fields(
        dict(
            pooled_sse=float(error.sum()),
            relative_rms=float(np.sqrt(error.sum() / norm.sum())),
            maximum_region_relative_rms=float(np.sqrt(error / norm).max()),
        ),
        recorded,
    )


def check_operator(campaign, capture, row, weight_directory):
    source, data = call(capture, row["operator"])
    if row["layer"] != source["layer"] or bool(row["excluded"]) != (not data):
        raise ValueError("operator identity or exclusion differs from native capture")
    if not data:
        return dict(operator=row["operator"], excluded=True)
    if (
        row["native_arrays_sha256"] != source["arrays_sha256"]
        or row["channels"] != data["patches"].shape[1]
        or row["outputs"] != data["weight"].shape[0]
        or row["samples"] != len(data["patches"])
    ):
        raise ValueError("operator geometry differs from native capture")
    outputs = attachment(campaign, row["arrays"], row["arrays_sha256"])
    same_bytes(outputs["native_regions"], data["native_regions"])
    references = reference(
        data["patches"], data["weight"], data["bias"], outputs["reference_fp64"]
    )
    check_metrics(
        outputs["native_regions"], outputs["reference_fp64"], row["native_vs_fp64"]
    )
    receivers = {}
    cases = []
    dots = 0
    for item in row["schemes"]:
        label = item["scheme"]
        if label.endswith("-factorized-inverse"):
            kind = label.removesuffix("-factorized-inverse")
            if (
                kind != "temporal-f2-spatial-sfc46"
                or item["inverse_graph"] != "temporal-factorized"
            ):
                raise ValueError(
                    "factorized inverse requires the declared hybrid graph"
                )
            previous = receivers.get(item.get("receiving_reused_from"))
            if previous is None:
                raise ValueError(
                    "reused receiving products require a preceding default case"
                )
            prior_item, p, counters = previous
            for key in (
                "arrays",
                "arrays_sha256",
                "encoded_weight_identities",
                "contains_encoded_weights",
            ):
                if item[key] != prior_item[key]:
                    raise ValueError(
                        "factorized graph must reuse the same bound operands"
                    )
            for key, value in counters.items():
                if key != "integer_dot_values" and item[key] != value:
                    raise ValueError("reused receiving work counts changed")
        else:
            kind = label
            if (
                kind not in SCHEMES
                or kind in receivers
                or item["inverse_graph"] != "default"
            ):
                raise ValueError("unique known default convolution case required")
            arrays = attachment(campaign, item["arrays"], item["arrays_sha256"])
            weights = weight_arrays(weight_directory, item, arrays)
            p, counters = products(arrays, weights, item)
            inverse_descriptors(arrays, kind)
            receivers[kind] = (item, p, counters)
            dots += counters["integer_dot_values"]
            del arrays, weights
        value = outputs[label + "__output"]
        inverse_result = check_inverse(p, kind, row["samples"], data["bias"], value)
        check_metrics(
            value, outputs["reference_fp64"], item, outputs[label + "__error_sse"]
        )
        cases.append(dict(scheme=label, **inverse_result))
    return dict(
        operator=row["operator"],
        excluded=False,
        reference_values=references,
        integer_dot_values=dots,
        schemes=cases,
    )


def save(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run(args):
    campaign = json.loads((args.campaign / "report.json").read_text())
    verify_source(campaign, ROOT)
    capture = load(args.capture, parent=args.parent)
    verify_source(capture.report, ROOT)
    if (
        campaign.get("schema") != 1
        or campaign.get("kind") != "ltx-encoded-convolution-controls"
        or not capture.report.get("capture_matches_native_bytes")
        or campaign["capture_report_sha256"] != digest(args.capture / "report.json")
        or campaign["parent_report_sha256"]
        != (digest(args.parent / "report.json") if args.parent else None)
        or campaign["checkpoint"] != capture.report["checkpoint"]
    ):
        raise ValueError("campaign requires its original byte-checked native capture")
    limit = campaign["settings"]["limit"] or len(capture.report["calls"])
    if [row["operator"] for row in campaign["operators"]] != list(range(limit)):
        raise ValueError("campaign call prefix is incomplete or reordered")
    settings = campaign["settings"]
    names = settings["schemes"]
    if (
        not names
        or len(set(names)) != len(names)
        or any(name not in SCHEMES for name in names)
    ):
        raise ValueError("unique known convolution methods required")
    expected_cases = []
    for name in names:
        expected_cases.append(name)
        if name == "temporal-f2-spatial-sfc46":
            expected_cases.append(name + "-factorized-inverse")
    for row in campaign["operators"]:
        if (
            not row["excluded"]
            and [item["scheme"] for item in row["schemes"]] != expected_cases
        ):
            raise ValueError("operator method inventory differs from campaign settings")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise ValueError("committed clean independent auditor sources required")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        schema=1,
        kind="ltx-encoded-convolution-controls-audit",
        status="running",
        experiments=dict(
            commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            dirty=False,
        ),
        source_sha256={name: digest(ROOT / "scripts" / name) for name in SOURCES},
        campaign_report_sha256=digest(args.campaign / "report.json"),
        capture_report_sha256=digest(args.capture / "report.json"),
        parent_report_sha256=(
            digest(args.parent / "report.json") if args.parent else None
        ),
        weight_arrays_external=args.weight_arrays is not None,
        checks=[
            "INT32 dots, ordered FP32 scales/K sum and zero flags byte exact",
            "Exact descriptor coefficients and independent output-coordinate mapping",
            "FP64 valid convolution/reference with gamma(4K+8) FP64 envelope",
            "FP32 inverse with gamma4096 absolute envelope, including bias",
            "Per-region errors, aggregate metrics, encoded payload and conditional issue counts",
        ],
        limitations=[
            "Inherited quantized operands; source/weight encoders are not independently regenerated",
            "Sampled local operators, not a modified whole model or task-quality evaluation",
            "Inverse envelope is not bit reproduction of vendor-specific floating reductions",
            "No target-device latency, transfers or energy are established",
        ],
        operators=[],
    )
    path = args.output / "report.json"
    save(path, report)
    for row in campaign["operators"]:
        result = check_operator(args.campaign, capture, row, args.weight_arrays)
        report["operators"].append(result)
        save(path, report)
        print("PASS", row["operator"], flush=True)
    report["status"] = "complete"
    report["integer_dot_values"] = sum(
        row.get("integer_dot_values", 0) for row in report["operators"]
    )
    report["reference_values"] = sum(
        row.get("reference_values", 0) for row in report["operators"]
    )
    report["inverse_values"] = sum(
        case["inverse_values"]
        for row in report["operators"]
        for case in row.get("schemes", [])
    )
    save(path, report)
    print(
        "COMPLETE", len(report["operators"]), report["integer_dot_values"], flush=True
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--weight-arrays", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
