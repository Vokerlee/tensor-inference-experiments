"""Audit virtual source addresses, actual arenas and expanded shadow counters."""

import argparse
from itertools import product
import json
from pathlib import Path
import resource

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from supported_operator_contracts import bind
from virtual_nearest_audit import audit_row

ROOT = Path(__file__).resolve().parents[1]
AXES = (
    "general_source_bytes",
    "general_weight_code_bytes",
    "general_weight_scale_bytes",
    "array_context_activations",
    "array_program_code_bytes",
    "weight_expansion_write_bytes",
    "frontend_scalar_additions",
    "frontend_source_value_reads",
    "weight_cache_tag_writes",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            "audit_virtual_nearest_schedules.py",
            "virtual_nearest_audit.py",
            "supported_winograd_audit.py",
            "supported_winograd_audit.py",
            "supported_operator_contracts.py",
            "audit_joint_raw_winograd.py",
            "audit_joint_producer_winograd.py",
            "archive_selective_reference_evidence.py",
            "archive_statistics.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete" and not source["experiments"]["dirty"]
    for name, sha in source["source_sha256"].items():
        assert digest(ROOT / "scripts" / name) == sha
    prior_path = ROOT / source["source_report"]
    assert digest(prior_path) == source["source_report_sha256"]
    assert digest(ROOT / source["source_audit"]) == source["source_audit_sha256"]
    e = source["evidence"]
    linked = bind(
        ROOT,
        ROOT / e["raw_report"],
        ROOT / e["support_report"],
        ROOT / e["column_report"],
    )
    for key, value in linked.items():
        assert source[key] == value
    expected = set()
    for key, contract in linked["contracts"].items():
        if sum(contract["active_planes"]) != 9:
            continue
        for mode in ("raw-column", "raw-stream", "producer-stream", "producer-column"):
            for src, loop, weights, line, padded, elide in product(
                ("retained", "stripe"),
                ("cohort", "panel"),
                ("padded", "compact-expanded", "live"),
                (0, 131072),
                (False, True) if mode.startswith("producer-") else (False,),
                (True,),
            ):
                expected.add((key, mode, src, loop, weights, line, padded, elide))
    assert len(source["profiles"]) == len(expected) == source["profiles_checked"] == 720
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        profiles_checked=0,
        frontier_points_checked=0,
        weight_references_checked=0,
        contracts_checked=[],
        limitations=[
            "Independent unique-address sets and actual2MiB arena checks precede an expanded-source shadow with an adjusted NONPHYSICAL audit budget. Existing independent support/dense oracles verify unchanged rules and chronological MRU/MIN replay; no virtual generator is imported.",
            "Reported points/declared family only: not enumeration completeness, target banks/latency/energy, new task quality or execution of the conditional frontend zero-elision variant.",
        ]
    )
    save_report(output / "report.json", report)
    seen = set()
    for profile in source["profiles"]:
        p = profile["policy"]
        key = profile["contract_key"]
        contract = linked["contracts"][key]
        expected.remove(
            (
                key,
                profile["mode"],
                p["source"],
                p["loop"],
                p["weights"],
                profile["line_bytes"],
                profile["padded_source"],
                profile["elide_inactive_frontend"],
            )
        )
        assert (
            profile["shape"] == contract["shape"]
            and profile["active_planes"] == contract["active_planes"]
        )
        assert profile["argument_budget"] == profile["result_budget"] == 2 * 1024**2
        for row in profile["frontier"]:
            checked = audit_row(profile, row)
            report["weight_references_checked"] += checked["weight_references"]
            report["frontier_points_checked"] += 1
        for i, row in enumerate(profile["frontier"]):
            assert not any(
                i != j and all(other[a] <= row[a] for a in AXES)
                for j, other in enumerate(profile["frontier"])
            )
        report["profiles_checked"] += 1
        if key not in seen:
            seen.add(key)
            report["contracts_checked"].append(key)
            print(
                json.dumps(dict(contract=key, profiles=report["profiles_checked"])),
                flush=True,
            )
            save_report(output / "report.json", report)
    assert (
        not expected and report["frontier_points_checked"] == source["frontier_points"]
    )
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
