"""Word/bank address witness for compact integer-vector storage.

Generic32-bit bank words, not the target's undisclosed RESULT mapping. Separate
metadata and independent row addresses are explicit proposed capabilities.
No energy or complete array/codec/port throughput prediction is made.
"""

import argparse
from collections import Counter
from pathlib import Path

from experiment_evidence import save_report, source_provenance


def access(slot, bits, *, banks, stride_words=None):
    if (
        type(slot) is not int
        or slot < 0
        or bits not in (16, 24, 32)
        or type(banks) is not int
        or banks < 1
    ):
        raise ValueError(
            "nonnegative slot,16/24/32bits and positive bank count required"
        )
    words = 128 * bits // 32
    stride = words if stride_words is None else stride_words
    if type(stride) is not int or stride < words:
        raise ValueError("slot stride must contain the complete vector")
    addresses = [
        (word % banks, word // banks)
        for word in range(slot * stride, slot * stride + words)
    ]
    return dict(
        data_words=words,
        addresses=addresses,
        independent_row_issue_groups=max(Counter(b for b, _ in addresses).values()),
        shared_row_issue_groups=len({r for _, r in addresses}),
        vector_reassembly_scratch_bytes=512,
        metadata_not_included=True,
    )


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    source = source_provenance(
        root, (Path(__file__).name, "experiment_evidence.py", "array_evidence_audit.py")
    )
    records = []
    for banks in (32, 64, 128):
        for bits in (16, 24, 32):
            for slot in range(16):
                records.append(
                    dict(
                        banks=banks,
                        bits=bits,
                        slot=slot,
                        **access(slot, bits, banks=banks),
                    )
                )
    a.output.resolve().relative_to(root / "results")
    a.output.parent.mkdir(parents=True, exist_ok=False)
    save_report(
        a.output,
        dict(
            status="complete",
            **source,
            scope=__doc__,
            records=records,
            limitations=[
                "One scalar per32-bit lane-bank word reserves512B regardless of logical INT24 width. Savings require actual across-lane packing.",
                "Packed24 uses96 words/vector. With128 independently addressed banks it has one data request per active bank; a shared row decoder can instead require two issue groups.",
                "Inline packet headers can cross a transfer boundary. A separate mode/index table needs paid storage and service; no free metadata port is inferred.",
                "Packet-backed Python state has no bounded physical allocator or fragmentation proof. A fixed24-slot plus GENERAL32 fallback is a different proposed layout whose full spill reservation/traffic remains unverified.",
                "Array return remains128FP32 scalars. Codec/rotation/reassembly logic and external bandwidth are not bypassed by fewer bank-word requests.",
            ],
        ),
    )


if __name__ == "__main__":
    main()
