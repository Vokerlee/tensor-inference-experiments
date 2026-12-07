"""Necessary return-port demand under explicit store-all FIFO contracts.

This is a traffic ledger, not a feasible schedule, cycle simulation or energy
estimate. It separates payload bytes from individually aligned transactions.
Postprocessing-latch retention and metadata placement are proposed variants.
"""

import argparse
import json
from math import ceil
from pathlib import Path

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance

ROOT = Path(__file__).resolve().parents[1]


def demand(
    *,
    rows,
    low_products,
    high_seeds,
    high_consumers,
    previous_partial,
    reuse,
    retain_high_operand,
    metadata,
    high_bytes=512,
    frame_bytes=512,
):
    if (
        type(rows) is not int
        or rows < 1
        or any(
            type(value) is not int
            for value in (
                low_products,
                high_seeds,
                high_consumers,
                high_bytes,
                frame_bytes,
            )
        )
        or any(
            type(value) is not bool
            for value in (previous_partial, reuse, retain_high_operand)
        )
        or not 0 <= low_products <= rows
        or not 0 <= high_seeds <= high_consumers <= rows
        or metadata not in ("inline", "coalesced", "uncoalesced")
        or high_bytes not in (256, 512)
        or frame_bytes != 512
    ):
        raise ValueError(
            "declared N128 payloads, counts and metadata placement required"
        )
    high_reads = high_seeds if retain_high_operand else high_consumers
    metadata_bytes = 2 * rows if reuse else 0
    metadata_frames = (
        0
        if metadata == "inline"
        else ceil(metadata_bytes / frame_bytes)
        if metadata == "coalesced"
        else rows
        if reuse
        else 0
    )
    high_frames = ceil(high_bytes / frame_bytes)
    reads = (
        low_products
        + high_reads * high_frames
        + rows * int(previous_partial)
        + metadata_frames
    )
    writes = low_products + high_seeds * high_frames + rows + metadata_frames
    payload_reads = (
        low_products * frame_bytes
        + high_reads * high_bytes
        + rows * frame_bytes * int(previous_partial)
    )
    payload_writes = (
        low_products * frame_bytes + high_seeds * high_bytes + rows * frame_bytes
    )
    return dict(
        rows=rows,
        low_products=low_products,
        high_seeds=high_seeds,
        high_consumer_rows=high_consumers,
        high_operand_reads=high_reads,
        previous_partial_read_vectors=rows * int(previous_partial),
        output_partial_write_vectors=rows,
        metadata_payload_bytes=metadata_bytes,
        metadata_read_frames=metadata_frames,
        metadata_write_frames=metadata_frames,
        read_frames=reads,
        write_frames=writes,
        read_payload_bytes_excluding_metadata=payload_reads,
        write_payload_bytes_excluding_metadata=payload_writes,
        transferred_bytes=frame_bytes * (reads + writes),
        high_format_conversion_events=(high_seeds + high_reads)
        if high_bytes == 256
        else 0,
    )


def finish(counters):
    result = dict(counters)
    result["single_rw_port_service_floor_slots"] = (
        result["read_frames"] + result["write_frames"]
    )
    result["one_read_one_write_service_floor_slots"] = max(
        result["read_frames"], result["write_frames"]
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "experiment_evidence.py", "array_evidence_audit.py")
    )
    parent = json.loads(args.source.read_text())
    assert parent["status"] == "complete" and len(parent["calls"]) == 12
    assert all(w["full_tensor_verified"] for w in parent["weights"])
    rows = []
    for limit in (0, 1, 2, 4):
        for reuse in (False, True):
            for retain in (False, True):
                for metadata in ("inline", "coalesced", "uncoalesced"):
                    for high_bytes in (512, 256):
                        totals = {}
                        calls = []
                        for call in parent["calls"]:
                            output = next(
                                o
                                for o in call["outputs"]
                                if o["degree_limit"] == limit and o["reuse"] == reuse
                            )
                            assert output["all_integer_and_scaled_words_exact"]
                            reference = next(
                                o for o in call["outputs"] if not o["reuse"]
                            )
                            assert (
                                output["final_fp32_identity"]
                                == reference["final_fp32_identity"]
                            )
                            subtotal = {}
                            for context in call["contexts"]:
                                variant = next(
                                    v
                                    for v in context["variants"]
                                    if v["degree_limit"] == limit
                                    and v["reuse"] == reuse
                                )
                                work = variant["work"]
                                assert len(context["source_steps"]["shape"]) == 2
                                assert context["source_steps"]["shape"][0] == 1
                                current = demand(
                                    rows=context["source_steps"]["shape"][1],
                                    low_products=work["low_array_vectors"],
                                    high_seeds=work["high_seed_products"],
                                    high_consumers=work["high_seed_products"]
                                    + work["exact_reference_rows"],
                                    previous_partial=context["k_group"] > 0,
                                    reuse=reuse,
                                    retain_high_operand=retain,
                                    metadata=metadata,
                                    high_bytes=high_bytes,
                                )
                                current["array_output_vectors"] = (
                                    work["low_array_vectors"]
                                    + work["high_array_vectors"]
                                )
                                current["array_egress_bytes"] = (
                                    512 * current["array_output_vectors"]
                                )
                                current["sparse_weight_row_updates"] = work[
                                    "sparse_weight_row_updates"
                                ]
                                for name, value in current.items():
                                    subtotal[name] = subtotal.get(name, 0) + value
                            for name, value in subtotal.items():
                                totals[name] = totals.get(name, 0) + value
                            calls.append(
                                dict(
                                    step=call["step"],
                                    block=call["block"],
                                    operation=call["operation"],
                                    **finish(subtotal),
                                )
                            )
                        rows.append(
                            dict(
                                degree_limit=limit,
                                reuse=reuse,
                                retain_high_operand=retain,
                                metadata=metadata,
                                high_payload_bytes=high_bytes,
                                high_operand_register_reservation_bytes=512
                                if retain
                                else 0,
                                totals=finish(totals),
                                calls=calls,
                            )
                        )
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            source_report_sha256=digest(args.source),
            frame_bytes=512,
            cases=rows,
            limitations=[
                "Store-all separate LOW/HIGH products and FP32 output-partial RMW are declared contracts, not unavoidable traffic of every implementation. First K group omits old-partial reads.",
                "Service floors count traffic at one512B frame per slot. They omit availability, dependencies and arbitration; ratios of these floors are not measured or proven speedups.",
                "Retained HIGH operand needs a reserved postprocessing input register, lifetime control and validity across other operations. This is not assumed to be free in a shared vector unit.",
                "Metadata inline/coalesced/uncoalesced placements are alternatives. Inline accesses lie outside the RESULT ledger; coalescing requires buffering and a realizable layout.",
                "The proposed aligned INT16 HIGH format is numerically permitted by the checked seed bounds, but conversion hardware is not implemented. A256B payload still occupies one512B frame; no paired packing or line cache is credited.",
                "Array output remains128FP32 scalars; narrowing a later stored representation does not reduce array egress. ARG source/weight/SUMW/scale traffic and physical SRAM energy are outside this ledger.",
            ],
        ),
    )


if __name__ == "__main__":
    main()
