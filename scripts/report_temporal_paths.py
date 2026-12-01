#!/usr/bin/env python3
"""Independently audit complete header, five-product and hybrid video paths."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from report_headroom_temporal import validate_reference, verify_source
from report_source_codec import case_arrays, load_archives
from report_winograd import scalar_metrics, write_table
from temporal_source_ledger import audit_case


def policy_key(report, case):
    settings = {key: value for key, value in report["settings"].items() if key != "force_direct"}
    return case["case"], json.dumps(settings, sort_keys=True)


def exact_contrast(first, second, *, campaign, reference, case, purpose):
    result = []
    for key in ("raw", "images"):
        equal = first[key].dtype == second[key].dtype and first[key].tobytes() == second[key].tobytes()
        if not equal:
            raise ValueError(f"complete {purpose} output changed: {campaign}, {key}")
        result.append({"campaign": campaign, "reference": reference, "case": case,
                       "purpose": purpose, "array": key, "bit_identical": True,
                       **scalar_metrics(first[key], second[key])})
    return result


def generate(archive, reference_archives, capture_archive, output):
    current, _, _ = load_archives([archive])
    reports, attachments, provenance = load_archives([capture_archive, *reference_archives, archive])
    captures = [row for row in reports if row[2]["kind"] == "wan-real-video-causal-capture"]
    if len(captures) != 1:
        raise ValueError("exactly one native capture required")
    capture_name, capture_entry, capture = captures[0]
    root = Path(__file__).resolve().parents[1]
    verify_source(capture, root)
    native_path = attachments[f"{capture_name}/baseline.npz"]
    if hashlib.sha256(native_path.read_bytes()).hexdigest() != capture["baseline"]["sha256"]:
        raise ValueError("native reference changed")
    with np.load(native_path, allow_pickle=False) as data:
        native = data["raw"].copy()
    rows, ledgers, arrays, entries = [], [], {}, {}
    for campaign, _, report in current:
        validate_reference(report, capture, capture_entry)
        commit = verify_source(report, root)
        settings = report["settings"]
        header = settings.get("header_source_spread") is not None
        five = settings.get("temporal_algorithm") == "two-tap"
        hybrid = settings.get("temporal_algorithm") == "hybrid"
        if (sum((header, five, hybrid)) != 1
                or (header and settings.get("source_codec") not in ("cells8", "continuation9"))
                or ((five or hybrid) and (settings.get("source_codec", "bf16") not in ("bf16", "continuation9") or settings["weight_bits"] != 7))
                or (hybrid and settings.get("headroom_minimum") not in (6, 7, 8))):
            raise ValueError("one supported header-source or raw/continuation W7 five/hybrid policy required")
        if ((five or hybrid) and settings.get("source_codec") == "continuation9"
                and (settings.get("source_placement") != "producer" or settings.get("source_header_format") != "class12")):
            raise ValueError("exact continuation comparison requires packed producer placement")
        for case in report["cases"]:
            if five and case["case"] != "a8-w7":
                raise ValueError("five-product identity audit requires fixed A8/W7")
            key = (*policy_key(report, case), settings["force_direct"])
            if key in entries:
                raise ValueError("duplicate policy/force-direct case")
            entries[key] = (campaign, report, case)
            arrays[key] = case_arrays(case, attachments, native)
            ledger = audit_case(report, case, capture)
            rows.append({"campaign": campaign, "case": case["case"], "source_commit": commit,
                         "algorithm": "header-source" if header else settings["temporal_algorithm"],
                         "source_codec": settings.get("source_codec", "bf16"),
                         "product_backend": settings.get("product_backend", "torch"),
                         "source_encoder_backend": settings.get("source_encoder_backend", "torch"),
                         "source_receiver_backend": settings.get("source_receiver_backend", "torch"),
                         "force_direct": settings["force_direct"], "k_order": settings.get("k_order", "channel-major"),
                         "header_spread": settings.get("header_source_spread"),
                         "psnr_vs_native": case["image_vs_original"]["psnr_unit_range"],
                         "integer_partial_vectors": sum(row["integer_partial_vectors"] for row in case["calls"]),
                         "direct_reuse_partial_vectors": (sum(row["direct_reuse_partial_vectors"] for row in case["calls"])
                                                           if five or hybrid else None),
                         "source_values_max_observed": sum(row["source_values_max_observed"] for row in ledger),
                         "source_payload_bytes": sum(row.get("source_payload_bytes", 0) for row in ledger)})
            ledgers.extend({"campaign": campaign, "case": case["case"], "call_index": index, **row}
                           for index, row in enumerate(ledger))
    contrasts = []
    for key, (campaign, report, case) in entries.items():
        settings = report["settings"]
        direct_key = (*key[:2], True)
        if not settings["force_direct"] and direct_key in entries:
            other_name, _, other = entries[direct_key]
            contrasts.extend(exact_contrast(arrays[key], arrays[direct_key], campaign=campaign,
                                            reference=other_name, case=case["case"], purpose="selected-direct"))
            if settings.get("header_source_spread") is not None:
                if any(a["selected_precision_row_k_n_groups"] != b["selected_precision_row_k_n_groups"]
                       for a, b in zip(case["calls"], other["calls"])):
                    raise ValueError("header source precision selection changed between exact paths")
        elif (not settings["force_direct"] and settings.get("source_codec") == "continuation9"
              and settings.get("header_source_spread") is not None):
            raise ValueError("continuation header policy requires a complete selected-direct comparator")
        algorithm = settings.get("temporal_algorithm")
        if algorithm not in ("two-tap", "hybrid"):
            continue
        minimum = settings.get("headroom_minimum")
        baseline = []
        for name, _, reference in reports:
            config = reference.get("settings", {})
            if (reference.get("capture_sha256") != report["capture_sha256"]
                    or config.get("temporal_algorithm", "full-f2") != "full-f2"
                    or config.get("k_order", "channel-major") != settings["k_order"]
                    or config.get("source_codec", "bf16") != "bf16" or config.get("weight_bits") != 7
                    or not config.get("zero_aware", False)
                    or config.get("headroom_policy", "dynamic") != "dynamic"
                    or config.get("singleton_bits") is not None
                    or config.get("headroom_minimum") != (minimum if algorithm == "hybrid" and minimum != 8 else None)
                    or config.get("common_scale_spread") is not None or config.get("header_source_spread") is not None):
                continue
            for control in reference.get("cases", []):
                label = f"auto{minimum}-w7" if algorithm == "hybrid" and minimum != 8 else "a8-w7"
                if control["case"] == label:
                    baseline.append((not config["force_direct"], name, reference, control))
        if not baseline:
            raise ValueError("five/hybrid policy requires a matched original raw-source precision reference")
        _, other_name, reference, control = sorted(baseline, key=lambda row: row[:2])[0]
        validate_reference(reference, capture, capture_entry)
        verify_source(reference, root)
        audit_case(reference, control, capture)
        contrasts.extend(exact_contrast(arrays[key], case_arrays(control, attachments, native), campaign=campaign,
                                        reference=other_name, case=case["case"],
                                        purpose="original-selected-precision" if algorithm == "hybrid" else "original-A8"))
        if algorithm == "hybrid" and minimum != 8:
            for actual, expected in zip(case["calls"], control["calls"]):
                if (actual["selected_precision_row_k_n_groups"] != expected["selected_precision_row_k_n_groups"]
                        or (not settings["force_direct"]
                            and actual["integer_partial_vectors"] > expected["integer_partial_vectors"])):
                    raise ValueError("hybrid changed precision choices or increased original matrix work")
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / "cases.csv", rows)
    write_table(output / "contrasts.csv", contrasts)
    write_table(output / "layers.csv", ledgers)
    summary = {"campaigns": len(current), "cases": len(rows), "exact_array_contrasts": len(contrasts),
               "archive_provenance": provenance, "limitations": [
                   "Independent output/geometry/source audit, not a replay of every intermediate activation or individual controller mask",
                   "Header selection may change precision; only the selected arithmetic path is required to match its direct comparator",
                   "Five/continuation comparisons preserve complete matched raw-source A8/W7 results, not native BF16 inference",
                   "Producer codec plus numerical backend changes are a joint replay, not an isolated backend timing comparison",
                   "Array transactions and representation counts do not measure setup, bank conflicts, cycles or energy",
               ]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--reference-archive", type=Path, action="append", default=[])
    parser.add_argument("--capture-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.archive, args.reference_archive, args.capture_archive, args.output)


if __name__ == "__main__":
    main()
