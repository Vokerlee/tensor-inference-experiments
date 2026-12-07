"""Audit FIFO-free schedules for every previously verified native LTX context.

This is a conditional event model. Slot counts are not target-chip cycles,
wall-clock speedup or energy estimates. All-array seeds remain a restricted
control; existing sparse direct routes can be stronger.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from tagged_high_stream import Contract, audit, schedule

ROOT = Path(__file__).resolve().parents[1]
CONTEXT_COLUMNS = (
    "batch",
    "k_group",
    "direct_array_packets",
    "reused_array_packets",
    "direct_issue_span",
    "reused_issue_span",
    "direct_finish",
    "reused_finish",
    "direct_peak_source_rows",
    "reused_peak_source_rows",
)


def paired(context, contract):
    variant = next(
        item
        for item in context["variants"]
        if item["degree_limit"] == 0 and item["reuse"]
    )
    refs = tuple(variant["references"])
    results = [schedule(refs, contract, reuse=reuse) for reuse in (False, True)]
    for result in results:
        audit(result)
    assert (
        results[1].summary["high_array_packets"]
        == variant["work"]["high_seed_products"]
    )
    # The measured data has no zero LOW rows. Never quietly compare a forced
    # LOW packet against an old control which elided those products.
    assert variant["work"]["low_array_vectors"] == len(refs)
    direct, reused = (item.summary for item in results)
    return [
        context["batch"],
        context["k_group"],
        direct["total_array_packets"],
        reused["total_array_packets"],
        direct["issue_span_slots"],
        reused["issue_span_slots"],
        direct["isolated_context_finish_slots"],
        reused["isolated_context_finish_slots"],
        direct["peak_ready_source_rows"],
        reused["peak_ready_source_rows"],
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receiver", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "tagged_high_stream.py",
            "experiment_evidence.py",
            "array_evidence_audit.py",
        ),
    )
    parent = json.loads(args.receiver.read_text())
    assert parent["status"] == "complete" and len(parent["calls"]) == 12
    assert all(weight["full_tensor_verified"] for weight in parent["weights"])
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        receiver_sha256=digest(args.receiver),
        context_columns=CONTEXT_COLUMNS,
        scenario_columns=["source_period", "array_latency", "retirement_delay", "port"],
        scenarios=[],
        limitations=[
            "Source period1 requires an already prepared/replayed source or a separately justified feeder; fresh BF16 K256 takes2 beats on a256B interface. Ready-source buffers are reserved, not free.",
            "Array latency128/256 and retirement delay3/4 are illustrative sensitivities, not measured hardware clocks. Each context drains before the next, so sums are isolated-context totals, not an optimal cross-context schedule.",
            "Postprocessing must sustain one LOW acceptance per slot. HIGH/LOW fixed-latency tags, operand retention, vector pipelines, context resets and source/row metadata require hardware resources.",
            "Both controls avoid intermediate product SRAM FIFOs. Prior output partials still use512B frames. No physical ARG arbitration, observer/conversion throughput, weight setup, sparse-seed schedule, full quality or energy result is claimed.",
        ],
    )
    for period in (1, 2, 4):
        for latency in (128, 256):
            for delay in (3, 4):
                for port in ("1rw", "1r1w"):
                    calls = []
                    for call in parent["calls"]:
                        contexts = [
                            paired(
                                context,
                                Contract(
                                    period,
                                    latency,
                                    1,
                                    delay,
                                    port,
                                    context["k_group"] != 0,
                                ),
                            )
                            for context in call["contexts"]
                        ]
                        calls.append(
                            dict(
                                step=call["step"],
                                block=call["block"],
                                operation=call["operation"],
                                contexts=contexts,
                            )
                        )
                    flat = [row for call in calls for row in call["contexts"]]
                    totals = {
                        name: sum(row[index] for row in flat)
                        for index, name in enumerate(CONTEXT_COLUMNS[2:8], 2)
                    }
                    report["scenarios"].append(
                        dict(
                            contract_template=asdict(
                                Contract(period, latency, 1, delay, port, True)
                            ),
                            previous_partial_rule="k_group != 0",
                            contexts_audited=len(flat),
                            totals=totals,
                            maximum_direct_ready_source_rows=max(
                                row[8] for row in flat
                            ),
                            maximum_reused_ready_source_rows=max(
                                row[9] for row in flat
                            ),
                            result_read_frames=sum(128 for row in flat if row[1] != 0),
                            result_write_frames=128 * len(flat),
                            calls=calls,
                        )
                    )
                    print("SCHEDULE", period, latency, delay, port, totals, flush=True)
    report["status"] = "complete"
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
