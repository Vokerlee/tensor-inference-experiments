"""Conditional retained-source capacity sweeps for audited GRN experiments.

Counts complete declared code/scale or lossless-exponent layouts. Capacity and
reserved workspace are explicit hypothetical inputs; no bank schedule, physical
transaction count, target cycle count or energy saving is established.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import complete_report, save_report, source_provenance

ROOT = Path(__file__).resolve().parents[1]


def describe(sizes, capacities, reservations):
    values = np.asarray(sizes, dtype=np.int64)
    if not values.size or (values < 0).any():
        raise ValueError("nonempty nonnegative retained sizes required")
    return {
        "observations": len(values),
        "minimum_bytes": int(values.min()),
        "median_bytes": float(np.median(values)),
        "maximum_bytes": int(values.max()),
        "mean_bytes": float(values.mean()),
        "fits": [
            {
                "capacity_bytes": capacity,
                "reserved_workspace_bytes": reserved,
                "fit_observations": int(
                    np.count_nonzero(values + reserved <= capacity)
                ),
            }
            for capacity in capacities
            for reserved in reservations
        ],
    }


def run(args):
    comparison = complete_report(args.comparison)
    rows = []
    for campaign in comparison["inputs"]:
        directory = args.results_root / campaign["campaign"]
        audit_dir = args.results_root / campaign["audit"]
        evidence, audit = complete_report(directory), complete_report(audit_dir)
        if (
            digest(directory / "report.json") != campaign["campaign_sha256"]
            or digest(audit_dir / "report.json") != campaign["audit_sha256"]
            or audit["evidence_sha256"] != campaign["campaign_sha256"]
        ):
            raise ValueError("comparison evidence/audit binding differs")
        for case in evidence["cases"]:
            calls = case.get("grn_calls", [])
            if not calls:
                continue
            grouped = defaultdict(lambda: defaultdict(list))
            for call in calls:
                formats = {
                    "raw-fp32": call["original_fp32_bytes"],
                    "raw-bf16-size-only": call["original_fp32_bytes"] // 2,
                    "int8-compact-size": call["hypothetical_compact_int8_scale_bytes"],
                    "int8-padded-size": call["hypothetical_padded_int8_scale_bytes"],
                }
                if "lossless_bf16_exponent32" in call:
                    packed = call["lossless_bf16_exponent32"]
                    formats["lossless-bf16-exponent32-counted"] = packed[
                        "encoded_bytes"
                    ]
                    formats["lossless-bf16-sequential-counted"] = packed[
                        "encoded_bytes"
                    ] - 4 * (packed["groups"] + 1)
                    channels = call["shape"][-1]
                    formats["lossless-bf16-sequential-with-plane-index-counted"] = (
                        formats["lossless-bf16-sequential-counted"]
                        + 4 * ((channels + 127) // 128 + 1)
                    )
                if "conditional_source_bytes" in call:
                    packed = call["conditional_source_bytes"]
                    formats["selected-source-compact"] = packed["compact_total_bytes"]
                    formats["selected-source-padded"] = packed["padded_total_bytes"]
                    controls = call["source_record"]["lossless_fine8_counts"]
                    formats["lossless-fine8-signed-width32-counted"] = controls[
                        "signed_width32_bytes"
                    ]
                    formats["lossless-fine8-base-delta32-counted"] = controls[
                        "base_delta32_bytes"
                    ]
                for name, size in formats.items():
                    grouped[call["layer"]][name].append(size)
            for layer, formats in grouped.items():
                rows.append(
                    {
                        "campaign": campaign["campaign"],
                        "case": case["case"],
                        "layer": layer,
                        "mode": evidence["settings"]["grn_storage"],
                        "storage_group": evidence["settings"].get(
                            "grn_storage_group", 256
                        ),
                        "formats": {
                            name: describe(
                                sizes, args.capacity_bytes, args.reserved_bytes
                            )
                            for name, sizes in formats.items()
                        },
                    }
                )
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        {
            "status": "complete",
            "scope": __doc__,
            **source_provenance(
                ROOT,
                (
                    "analyze_grn_retention_capacity.py",
                    "array_evidence_audit.py",
                    "experiment_evidence.py",
                ),
            ),
            "comparison_sha256": digest(args.comparison / "report.json"),
            "layers": rows,
            "limitations": [
                "A size-only format entry is not an additional quality experiment",
                "Lossless exponent32 fields are counted on BF16 trajectories; actual roundtrip validation covers the first input in each layer plus existing exhaustive codec tests",
                "Reserved workspace is a sensitivity, not a proved minimum or a realizable schedule",
                "Fit counts exclude unspecified descriptors, port conflicts and simultaneous allocation lifetimes",
                "Storage groups may differ from physical output width and receiving K; bridging them needs an explicit schedule",
                "Sequential BF16 removes cell offsets; optional producerN128 plane-index bytes are counted separately. The generic stream roundtrips finite patterns, but arbitrary views/banks and access cycles are unproved",
            ],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument(
        "--capacity-bytes",
        nargs="+",
        type=int,
        default=[1048576, 1310720, 1572864, 2097152, 3145728, 6291456],
    )
    parser.add_argument(
        "--reserved-bytes", nargs="+", type=int, default=[0, 4096, 16384, 65536, 98304]
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        not args.capacity_bytes
        or not args.reserved_bytes
        or min(args.capacity_bytes) <= 0
        or min(args.reserved_bytes) < 0
    ):
        parser.error(
            "positive capacities and nonnegative workspace reservations required"
        )
    run(args)


if __name__ == "__main__":
    main()
