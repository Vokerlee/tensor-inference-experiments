"""Summarize audited packet storage with zero-aware compact dense controls.

Totals describe prepared sampled representations and one source traversal.
They do not describe simultaneous SRAM residency, actual transfers or energy.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]


def length_inventory(lengths, alignment):
    """Derive framing/read bounds from lengths, without manufacturing payloads."""
    if not lengths or alignment not in (1, 64) or any(n <= 0 for n in lengths):
        raise ValueError("positive packet lengths and alignment1/64 required")
    directory = 16 + 8 * len(lengths)
    position = directory
    cold_lines = 0
    for length in lengths:
        position += (-position) % alignment
        cold_lines += (position % 64 + length + 63) // 64
        position += length
    return dict(
        allocation_bytes=position + (-position) % 64,
        packet_bytes=sum(lengths),
        directory_bytes=directory,
        cold_independent_packet_read_bytes=64 * cold_lines,
    )


def bank_summary(records):
    result = dict(
        banks=sum(len(r["banks"]) for r in records),
        formats=dict(sum((Counter(r["formats"]) for r in records), Counter())),
        live_values=sum(
            b["shape"][0] * b["shape"][1] for r in records for b in r["banks"]
        ),
        nonzeros=sum(b["nonzeros"] for r in records for b in r["banks"]),
        conditional_live_masked_write_bytes=sum(
            b["shape"][0] * b["shape"][1]
            for r in records
            for b in r["banks"]
            if b["nonzeros"]
        ),
        conditional_full_bank_write_bytes=sum(
            r["expand_into_dense_bank_write_lower_bound_bytes"] for r in records
        ),
    )
    for layout, alignment in (("tight", 1), ("aligned64", 64)):
        chosen = Counter()
        control = Counter()
        for record in records:
            lengths = [
                13 + (b["shape"][0] * b["shape"][1] if b["nonzeros"] else 0)
                for b in record["banks"]
            ]
            control.update(length_inventory(lengths, alignment))
            chosen.update(record[layout])
        result[layout] = dict(chosen)
        result["zero_aware_live_dense_" + layout] = dict(control)
    return result


def source_summary(records):
    result = {
        key: sum(r[key] for r in records)
        for key in (
            "values",
            "high_nonzero_values",
            "low_nonzero_vectors",
            "high_nonzero_vectors",
            "zero_vectors",
            "one_traversal_digit_carrier_bytes",
        )
    }
    result["formats"] = dict(sum((Counter(r["formats"]) for r in records), Counter()))
    for layout in ("tight", "aligned64"):
        result[layout] = dict(sum((Counter(r[layout]) for r in records), Counter()))
        result["zero_aware_fixed10_" + layout] = dict(
            sum((Counter(r["fixed10_control"][layout]) for r in records), Counter())
        )
    return result


CASES = {
    "regional": (("regional-low", "regional-high"), "source-regional", "regional"),
    "a8w8": (("post-w8",), "source-post8", "post-w8"),
    "a10w8": (("post-w8",), "source-post10", "post-w8"),
    "a8w9": (("post-w9-low", "post-w9-high"), "source-post8", "post-w9"),
    "a9w9": (("post-w9-low", "post-w9-high"), "source-post9", "post-w9"),
}


def case_inventory(operator, case, layout):
    weight_kinds, source_kind, weight_scale = CASES[case]
    banks = {r["kind"]: r for r in operator["banks"]}
    sources = {r["kind"]: r for r in operator["sources"]}
    scales = operator["scale_allocations"]
    weight_bytes = sum(banks[k][layout]["allocation_bytes"] for k in weight_kinds)
    weight_bytes += scales[weight_scale]["bytes"]
    source_bytes = sources[source_kind][layout]["allocation_bytes"]
    source_bytes += scales[source_kind]["bytes"]
    return dict(
        weight_bytes=weight_bytes,
        source_bytes=source_bytes,
        total_bytes=weight_bytes + source_bytes,
    )


def summarize(source):
    captures = []
    weight_signatures = []
    for capture in sorted({o["capture"] for o in source["operators"]}):
        operators = [o for o in source["operators"] if o["capture"] == capture]
        signatures = {
            o["layer"]: dict(
                banks={r["kind"]: r["tight_sha256"] for r in o["banks"]},
                scales={
                    k: o["scale_allocations"][k]
                    for k in ("regional", "post-w8", "post-w9")
                },
            )
            for o in operators
        }
        if len(signatures) != len(operators):
            raise ValueError("duplicate captured operator")
        weight_signatures.append(signatures)
        records = dict(capture=capture, operator_count=len(operators))
        for scope, function in (("banks", bank_summary), ("sources", source_summary)):
            records[scope] = {
                kind: function(
                    [next(r for r in o[scope] if r["kind"] == kind) for o in operators]
                )
                for kind in sorted({r["kind"] for o in operators for r in o[scope]})
            }
        records["scale_bytes"] = {
            k: sum(o["scale_allocations"][k]["bytes"] for o in operators)
            for k in operators[0]["scale_allocations"]
        }
        records["zero_context"] = dict(
            sum(
                (
                    Counter({k: v for k, v in r.items() if k != "group"})
                    for o in operators
                    for r in o["zero_context"]
                ),
                Counter(),
            )
        )
        records["cases"] = {}
        for case in CASES:
            records["cases"][case] = {
                layout: dict(
                    sum(
                        (Counter(case_inventory(o, case, layout)) for o in operators),
                        Counter(),
                    )
                )
                for layout in ("tight", "aligned64")
            }
        records["operators"] = [
            dict(
                layer=o["layer"],
                cases={case: case_inventory(o, case, "tight") for case in CASES},
            )
            for o in operators
        ]
        captures.append(records)
    return dict(
        captures=captures,
        prepared_weight_streams_and_scales_identical_between_captures=all(
            s == weight_signatures[0] for s in weight_signatures
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py")
    )
    source = json.loads(args.source.read_text())
    audit = json.loads(args.audit.read_text())
    if (
        source["status"] != "complete"
        or audit["status"] != "complete"
        or audit["source_report_sha256"] != digest(args.source)
    ):
        raise ValueError("complete hash-bound native/audit reports required")
    expected = [(o["capture"], o["layer"]) for o in source["operators"]]
    if [(o["capture"], o["layer"]) for o in audit["operators"]] != expected:
        raise ValueError("audit does not cover every source operator")
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="complete",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        audit_report=str(args.audit.resolve().relative_to(ROOT)),
        audit_report_sha256=digest(args.audit),
        **summarize(source),
        limitations=[
            "Prepared sampled weight representations and one source traversal, not compulsory transfers or simultaneous SRAM residency",
            "Scale payload counted once per shared allocation; no scale framing/alignment is claimed",
            "Full-bank and live-masked writes are two conditional interfaces, neither an observed target transfer count",
            "No receiving products, changed-network quality, decoder throughput, target cycles or energy measured",
            "Min-byte format choice does not establish a feasible row-wise delivery schedule",
        ],
    )
    save_report(output / "report.json", report)
    print(json.dumps({"status": "complete", "captures": len(report["captures"])}))


if __name__ == "__main__":
    main()
