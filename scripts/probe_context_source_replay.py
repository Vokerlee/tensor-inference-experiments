"""Matched K256 source-order inventories for recorded modern decoder channels."""

import argparse
from dataclasses import asdict
import gzip
from itertools import product
import json
from pathlib import Path
import resource

from array_evidence_audit import digest
from context_source_replay import Plan, replay
from experiment_evidence import save_report, source_provenance

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            "probe_context_source_replay.py",
            "context_source_replay.py",
            "finite_window_feeder.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    prior = json.loads(args.geometry_source.read_text())
    assert prior["status"] == "complete"
    for parent in prior["parents"]:
        path = ROOT / parent["path"]
        assert digest(path) == parent["sha256"]
        data = json.loads(gzip.decompress(path.read_bytes()))
        selected = next(s for s in prior["selected"] if s["model"] == parent["model"])
        if selected["supported"]:
            assert (
                data["geometry"]["convolution_calls"][selected["operator_index"]]
                == selected["operator"]
            )
            assert selected["resident_channels"] == selected["operator"]["channels"]
    channels = sorted(
        {s["resident_channels"] for s in prior["selected"] if s["supported"]}
    )
    assert channels == [128, 512, 1024]
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        geometry_source=str(args.geometry_source.resolve().relative_to(ROOT)),
        geometry_source_sha256=digest(args.geometry_source),
        parents=prior["parents"],
        selected=prior["selected"],
        cases=[],
        limitations=[
            "Hypothetical6x6 spatial source cohorts use recorded channel counts; no tensor values, neural arithmetic or new final-network quality are evaluated.",
            "All source words are available before requests; ingress, rolling overwrite, quantizer latency, queues and cache fill/write timing are not modeled.",
            "Associative word-LRU is a declared control, not a physical banked cache, optimal replacement or a target energy result. Cache capacity is not deducted from joint ARG here.",
            "Packing1 means BF16 source transformed downstream to proposed I8K256; packing2 means tagged producer I8 source at the SAME receiving K256. Native I8 hardware support is not assumed.",
            "Window-first has the same operand requests but requires a different receiving/inverse schedule; current OnlineColumnScatter accepts only weight-context-first. Numerical equivalence and new result-state lifetimes are not proven by this inventory.",
            "Weight context actions are consecutive context changes, not backing weight fetches or programming cycles. Source metadata and common header state are explicit; other shared arenas remain outside this source-only gate.",
            "Delivery lower bounds assume12816-bit words per abstract service and, for bank bounds only, source address modulo128. They omit cache capacity per bank, routing, lookup, transform work, concurrency and writes; no complete physical service witness or clock estimate.",
            "Coordinate requests read four source taps and their alignment exponents. Tagged common headers are gathered once per window/K/panel; actual zero codes/digit gating cannot be inferred from geometry.",
            "Finite cohorts and one spatial video slice do not establish full-layer, temporal or inter-cohort halo reuse.",
        ]
    )
    save_report(output / "report.json", report)
    for c, packing, panels, cache, order in product(
        channels, (1, 2), (1, 8), (4096, 16384, 32768), ("weight-context", "window")
    ):
        plan = Plan(6, 6, c, packing=packing, output_panels=panels, order=order)
        result = replay(plan, cache)
        report["cases"].append(
            dict(
                index=len(report["cases"]),
                plan=asdict(plan),
                cache_words=cache,
                result=result,
            )
        )
        save_report(output / "report.json", report)
        print(
            json.dumps(
                dict(
                    index=len(report["cases"]) - 1,
                    channels=c,
                    packing=packing,
                    panels=panels,
                    cache=cache,
                    order=order,
                    source_reads=result["source_read_words"],
                    deliveries=result["delivery_words"],
                    contexts=result["weight_context_actions"],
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
