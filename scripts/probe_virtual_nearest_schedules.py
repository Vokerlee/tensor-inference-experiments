"""Price unexpanded nearest2 sources on both representations, metadata only."""

import argparse
from itertools import product
import json
from pathlib import Path
import resource

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from joint_raw_winograd import Policy, Shape, weight_contract
from supported_operator_contracts import bind, load_complete
from virtual_nearest_schedules import MASK, frontier

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "probe_virtual_nearest_schedules.py",
    "virtual_nearest_schedules.py",
    "supported_winograd_schedules.py",
    "supported_operator_contracts.py",
    "joint_raw_winograd.py",
    "joint_producer_winograd.py",
    "raw_winograd_retention.py",
    "operand_replacement.py",
    "archive_selective_reference_evidence.py",
    "archive_statistics.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    source, audit = load_complete(args.source), load_complete(args.audit)
    assert audit["source_report_sha256"] == digest(args.source)
    assert audit["profiles_checked"] == source["profiles_checked"] == 2016
    assert audit["frontier_points_checked"] == source["frontier_points"]
    for name, value in source["source_sha256"].items():
        assert digest(ROOT / "scripts" / name) == value
    e = source["evidence"]
    linked = bind(
        ROOT,
        ROOT / e["raw_report"],
        ROOT / e["support_report"],
        ROOT / e["column_report"],
    )
    assert all(source[k] == value for k, value in linked.items())
    contracts = {
        key: c
        for key, c in linked["contracts"].items()
        if c["active_planes"] == list(MASK)
    }
    assert len(contracts) == 5
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        **linked,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        source_audit=str(args.audit.resolve().relative_to(ROOT)),
        source_audit_sha256=digest(args.audit),
        projected_contracts=list(contracts),
        profiles=[],
        limitations=[
            "Metadata-only strong same-precision control: pre-resize source plus nearest2 address projection. Established replication/fusion, not a new convolution or quantization algorithm.",
            "Both raw and producer controls store the unexpanded source. Prepared weights, array work, all16 inverse retirements, eager control state and generic pruned frontend action counts remain unchanged.",
            "Virtual address state uses64 bytes within the existing4096-byte control reservation. Two-dimensional right-shift/reuse mapping, writer routing and physical bank service are conditional and unpriced; this is not measured throughput/energy.",
            "Original checkpoint graph recognition and frozen masks bind the five contracts. Small synthetic source/code/exponent windows validate projection arithmetic; no new model tensors, full network or task quality are executed.",
            "Independent reads are logical value uses; repeated virtual references are not automatically merged SRAM transactions. No cheaper transforms, header acquisition or inverse are credited.",
            "Whole-source quantizer ownership is quartered only for these aligned nearest2 operators. General-memory fit is source-payload-only, not complete64MiB graph residency.",
            "Raw post8 versus producer prePOT8 numerical quality remains separate. Live digit bounds remain0..2; no sampled activity extrapolation, host time as target cycles or physical energy claim.",
        ],
    )
    save_report(output / "report.json", report)
    for key, c in contracts.items():
        for mode in ("raw-column", "raw-stream", "producer-stream", "producer-column"):
            for src, loop, weights, line, padded in product(
                ("retained", "stripe"),
                ("cohort", "panel"),
                ("padded", "compact-expanded", "live"),
                (0, 131072),
                (False, True) if mode.startswith("producer-") else (False,),
            ):
                policy = Policy(
                    source=src,
                    frontend="column" if mode == "raw-column" else "stream",
                    loop=loop,
                    weights=weights,
                    cache="mru",
                )
                profile = frontier(
                    Shape(**c["shape"]),
                    policy,
                    mode,
                    padded_source=padded,
                    line_bytes=line,
                )
                assert profile["frontier"]
                profile.update(
                    contract_key=key,
                    weight_contract=weight_contract(Shape(**c["shape"]), policy),
                )
                report["profiles"].append(profile)
        save_report(output / "report.json", report)
        print(
            json.dumps(dict(contract=key, profiles=len(report["profiles"]))), flush=True
        )
    report.update(
        status="complete",
        profiles_checked=len(report["profiles"]),
        frontier_points=sum(len(p["frontier"]) for p in report["profiles"]),
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    assert report["profiles_checked"] == 720
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
