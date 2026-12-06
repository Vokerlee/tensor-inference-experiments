"""Independently execute every saved probe/fetch/fill token protocol."""

import argparse
import json
from pathlib import Path
import resource

from array_evidence_audit import digest
from direct_source_service_audit import audit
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
            "audit_direct_source_service.py",
            "direct_source_service_audit.py",
            "context_source_replay_audit.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    source = json.loads(args.source.read_text())
    assert (
        source["status"] == "complete"
        and not source["experiments"]["dirty"]
        and len(source["cases"]) == 72
    )
    for name, sha in source["source_sha256"].items():
        assert digest(ROOT / "scripts" / name) == sha
    parent = ROOT / source["source_report"]
    assert digest(parent) == source["source_report_sha256"]
    original = json.loads(parent.read_text())
    assert original["status"] == "complete"
    assert len(original["cases"]) == len(source["cases"])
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
            "Independent source-word tokens, finite bank slots/registers and declared probe/fetch/fill service only; target clock, area, energy, source ingress and matrix/transform service remain unverified."
        ]
    )
    save_report(output / "report.json", report)
    for index, (row, old) in enumerate(
        zip(source["cases"], original["cases"], strict=True)
    ):
        assert row["index"] == row["source_case"] == old["index"] == index
        assert row["plan"] == old["plan"] and row["cache"] == dict(
            words=old["cache_words"], banks=128, source_rows=1024
        )
        checked = audit(row["plan"], row["cache"], row["result"])
        assert row["result"]["request_sha256"] == old["result"]["request_sha256"]
        assert checked["word_deliveries_checked"] == old["result"]["delivery_words"]
        assert (
            checked["service_phases_checked"]
            >= old["result"]["serial_source_bank_steps_lower_bound"]
        )
        report["cases"].append(dict(index=index, **checked))
        save_report(output / "report.json", report)
        print(json.dumps(report["cases"][-1]), flush=True)
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        word_deliveries_checked=sum(
            c["word_deliveries_checked"] for c in report["cases"]
        ),
        service_phases_checked=sum(
            c["service_phases_checked"] for c in report["cases"]
        ),
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
