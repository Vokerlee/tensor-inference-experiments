"""Conditional source/result byte ledgers from audited whole-model masks.

Each source is consumed once and each final FP32 Linear result is written once.
This is a declared two-edge comparison, not a realizable schedule, SRAM access
measurement, whole-model traffic estimate or energy result. RHS, VPU passes,
range discovery, reduction trees, partial sums and buffering remain unpriced.
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from audit_cpu_code_budget_vision import decode_mask
from experiment_evidence import complete_report, save_report, source_provenance
from packed_transfer_ledger import Packet, repeated
from projection_probe_data import arrays

ROOT = Path(__file__).resolve().parents[1]


def call_ledger(
    call, mask, width, transaction, *, padded, retain_summaries, header_bytes=1
):
    rows, k = call["rows"], call["K"]
    groups = (k + 255) // 256
    if mask.shape != (rows, groups) or width not in (4, 6):
        raise ValueError("a whole call mask and declared candidate width are required")
    if retain_summaries and call["summary_array_bytes"] % (rows * groups):
        raise ValueError("summary storage must use whole per-group fields")
    summary = call["summary_array_bytes"] // (rows * groups) if retain_summaries else 0
    packets = Counter()
    fine_packets = Counter()
    for group in range(groups):
        elements = 256 if padded else min(256, k - 256 * group)
        low = int(mask[:, group].sum())
        packets[(elements, width)] += low
        packets[(elements, 8)] += rows - low
        fine_packets[(elements, 8)] += rows

    def totals(specification, *, header, statistics):
        encoded = aligned = 0
        for (elements, bits), count in specification.items():
            packet = Packet(elements, bits, 4, header + statistics)
            result = repeated(packet, count, transaction_bytes=transaction)
            encoded += result["encoded_bytes"]
            aligned += result["transferred_bytes"]
        return {
            "encoded_bytes": encoded,
            "group_aligned_bytes": aligned,
            "call_stream_bytes": ((encoded + transaction - 1) // transaction)
            * transaction,
        }

    return {
        "fine8": totals(fine_packets, header=0, statistics=0),
        "selected": totals(packets, header=header_bytes, statistics=summary),
        "fp32_final_result_bytes": rows * call["N"] * 4,
        "bf16_source_values_bytes": rows * k * 2,
        "source_groups": rows * groups,
        "summary_bytes_if_retained": summary * rows * groups,
    }


def run(args):
    evidence = complete_report(args.evidence)
    audit = complete_report(args.audit)
    if audit["evidence_sha256"] != digest(args.evidence / "report.json"):
        raise ValueError("audit belongs to another campaign")
    widths = dict(value.split("=") for value in args.coarse_width)
    widths = {name: int(width) for name, width in widths.items()}
    rows = []
    for case in evidence["cases"]:
        if not case["calls"]:
            continue
        name = case["case"]
        if case["totals"]["coarse_groups"] and name not in widths:
            raise ValueError("declare coarse width for " + name)
        data = arrays(args.evidence, case)
        header_bytes = int(name.startswith(("budget", "hybrid")))
        for transaction in args.transaction_bytes:
            for padded in (False, True):
                for retain in (False, True):
                    total = Counter()
                    for index, call in enumerate(case["calls"]):
                        count = call["groups"]
                        mask = decode_mask(data[f"coarse_{index:05d}"], count).reshape(
                            call["rows"], -1
                        )
                        result = call_ledger(
                            call,
                            mask,
                            widths.get(name, 4),
                            transaction,
                            padded=padded,
                            retain_summaries=retain,
                            header_bytes=header_bytes,
                        )
                        for key, value in result.items():
                            if isinstance(value, dict):
                                for field, integer in value.items():
                                    total[key + "_" + field] += integer
                            else:
                                total[key] += value
                    for layout in ("encoded", "group_aligned", "call_stream"):
                        fine, selected = (
                            total["fine8_" + layout + "_bytes"],
                            total["selected_" + layout + "_bytes"],
                        )
                        total[layout + "_source_reduction_fraction"] = (
                            1 - selected / fine
                        )
                        total[layout + "_two_edge_reduction_fraction"] = (
                            fine - selected
                        ) / (fine + total["fp32_final_result_bytes"])
                    rows.append(
                        {
                            "case": name,
                            "transaction_bytes": transaction,
                            "full_k256_padding": padded,
                            "retain_summary_arrays": retain,
                            "mode_tag_bytes_per_group": header_bytes,
                            **dict(total),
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
                    "analyze_code_budget_traffic.py",
                    "packed_transfer_ledger.py",
                    "array_evidence_audit.py",
                    "audit_cpu_code_budget_vision.py",
                    "audit_code_budget_weights.py",
                    "experiment_evidence.py",
                    "projection_probe_data.py",
                ),
            ),
            "evidence_sha256": digest(args.evidence / "report.json"),
            "audit_sha256": digest(args.audit / "report.json"),
            "candidate_widths": widths,
            "rows": rows,
            "assumptions": [
                "FP32 scale per K256 group; one additional byte for adaptive variable width; fixed/periodic/phase/pruning modes need no width tag",
                "Pruning keeps dense INT8 payload; no sparse encoding or vector skip is assumed",
                "Summary arrays can be transient producer state or persisted six/twelve-byte fields; both are counted",
                "Stream layout concatenates within one call, not across calls; legal coalescing remains unproved",
                "Group alignment places every encoded vector in independently rounded transactions",
                "FP32 result is one final write only; postprocessing, partial-result traffic and producer compression legality are excluded",
            ],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--coarse-width", action="append", default=[])
    parser.add_argument(
        "--transaction-bytes", nargs="+", type=int, default=[32, 64, 256]
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.transaction_bytes or min(args.transaction_bytes) < 1:
        parser.error("positive transaction sizes are required")
    run(args)


if __name__ == "__main__":
    main()
