"""Direct-cache source service on the exact saved context-order requests."""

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
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            "probe_direct_source_service.py",
            "direct_source_service.py",
            "context_source_replay.py",
            "finite_window_feeder.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    source = json.loads(args.source.read_text())
    assert (
        source["status"] == "complete"
        and len(source["cases"]) == 72
        and not source["experiments"]["dirty"]
    )
    for name, sha in source["source_sha256"].items():
        assert digest(ROOT / "scripts" / name) == sha
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        cases=[],
        limitations=[
            "Same hypothetical6x6 source requests as the parent inventory; no new model/tensor arithmetic or whole-network quality result.",
            "Backing SRAM128banks x1024 16-bit words and cache128single-port tag/data banks are explicit architecture assumptions, not confirmed target im2col mapping.",
            "Source is resident before service. Its initial writes, rolling overwrite, quantization/encoding and ingress backpressure are outside this source-delivery witness.",
            "Each bank uses one probe phase on a hit; a miss additionally uses one source-read phase and one cache-fill/registered-bypass phase. Declared operation phases are not target clock cycles or measured latencies.",
            "Requests do not overlap; gather storage retains the complete descriptor. Transform/consumer acknowledgement can stall between requests and is not included in summed source-service phases.",
            "Fixed hardware tag width follows backing address capacity, plus one valid bit per slot. Counts exclude macro rounding, routing, address/control logic, controller queues and source generator implementation; physical area/energy is unmeasured.",
            "Cache data, tags, gather staging and per-bank fetch registers are inventoried separately, not silently placed in the shared2MiB ARG arena. Joint source/weight/result feasibility still needs integration.",
            "Direct mapping is an established comparison mechanism, not a novelty claim. Associative LRU is not an optimal replacement bound and may have MORE misses than this fixed placement.",
            "The service hash binds deterministic per-bank hit/miss sequences. They imply explicit probe/fetch/fill operations; full bulky event traces are regenerated rather than archived.",
        ]
    )
    save_report(output / "report.json", report)
    for old in source["cases"]:
        plan = Plan(**old["plan"])
        cache = Cache(old["cache_words"])
        result = replay(plan, cache)
        assert result["request_sha256"] == old["result"]["request_sha256"]
        assert result["delivered_words"] == old["result"]["delivery_words"]
        assert (
            result["serial_delivery_service_phases"]
            >= old["result"]["serial_source_bank_steps_lower_bound"]
        )
        row = dict(
            index=len(report["cases"]),
            source_case=old["index"],
            plan=asdict(plan),
            cache=asdict(cache),
            result=result,
        )
        report["cases"].append(row)
        save_report(output / "report.json", report)
        print(
            json.dumps(
                dict(
                    index=row["index"],
                    reads=result["source_read_words"],
                    lru_reads=old["result"]["source_read_words"],
                    service_phases=result["serial_delivery_service_phases"],
                )
            ),
            flush=True,
        )
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
