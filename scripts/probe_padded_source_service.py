"""Preserve all old service cases and add a same-precision raw-padding control."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import resource

from array_evidence_audit import digest
from context_source_replay import Plan
from direct_source_service import Cache, replay
from experiment_evidence import save_report, source_provenance

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-service", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            "probe_padded_source_service.py",
            "direct_source_service.py",
            "context_source_replay.py",
            "finite_window_feeder.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    old = json.loads(args.reference_service.read_text())
    assert (
        old["status"] == "complete"
        and len(old["cases"]) == 72
        and not old["experiments"]["dirty"]
    )
    context = ROOT / old["source_report"]
    assert digest(context) == old["source_report_sha256"]
    parent = json.loads(context.read_text())
    assert parent["status"] == "complete"
    for name, sha in parent["source_sha256"].items():
        assert digest(ROOT / "scripts" / name) == sha
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        reference_service=str(args.reference_service.resolve().relative_to(ROOT)),
        reference_service_sha256=digest(args.reference_service),
        source_report=old["source_report"],
        source_report_sha256=old["source_report_sha256"],
        cases=[],
        old_cases_reproduced=0,
        limitations=[
            "Same hypothetical6x6 channel/panel cases, source-only token service and declared ports as the parent reports; not new neural inference, target cycles or energy.",
            "Raw padding maps logical word a to a+floor(a/128): every128BF16 values reserve129physical16-bit words. Padding holes are allocated but never read as operands.",
            "Only addresses and source allocation change. Logical words/order, cache data/tag capacity, receiving K256 and numerical precision are unchanged.",
            "The rotating raw writer/routing is a proposed layout control. Source is already resident; initial writes, ingress conflicts, routing cost and implementation remain outside the witness.",
            "No-cache phases are attainable only under the same independent source banks and gather/routing assumptions, with no producer writes and no overlapped descriptors.",
            "Padding is established bank-layout practice, not a novelty claim. Compare with plain BF16 and coded input; do not credit alias avoidance as a unique quantization benefit.",
            "Cache/source buffers are still hypothetical separate levels. Shared ARG/weights, complete transform/receiving service, controller costs and semantic quality are not inferred.",
        ]
    )
    save_report(output / "report.json", report)
    for row in old["cases"]:
        plan = Plan(**row["plan"])
        cache = Cache(**row["cache"])
        for padding in (0, 1) if plan.packing == 1 else (0,):
            result = replay(plan, cache, source_cell_padding=padding)
            if padding == 0:
                assert result == row["result"]
                report["old_cases_reproduced"] += 1
            assert result["request_sha256"] == row["result"]["request_sha256"]
            assert result["delivered_words"] == row["result"]["delivered_words"]
            baseline = (
                result["no_cache_source_service_phases"]
                if padding
                else parent["cases"][row["source_case"]]["result"][
                    "serial_source_bank_steps_lower_bound"
                ]
            )
            assert result["serial_delivery_service_phases"] >= baseline
            report["cases"].append(
                dict(
                    index=len(report["cases"]),
                    source_case=row["index"],
                    plan=asdict(plan),
                    cache=asdict(cache),
                    source_cell_padding=padding,
                    no_cache_source_service_phases=baseline,
                    result=result,
                )
            )
            save_report(output / "report.json", report)
            print(
                json.dumps(
                    dict(
                        index=len(report["cases"]) - 1,
                        source_case=row["index"],
                        padding=padding,
                        reads=result["source_read_words"],
                        source_phases=result["serial_delivery_service_phases"],
                        no_cache_phases=baseline,
                    )
                ),
                flush=True,
            )
    assert report["old_cases_reproduced"] == 72 and len(report["cases"]) == 108
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
