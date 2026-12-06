"""Independent port/token audit of unchanged and physically padded source cases."""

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
            "audit_padded_source_service.py",
            "direct_source_service_audit.py",
            "context_source_replay_audit.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete" and not source["experiments"]["dirty"]
    assert len(source["cases"]) == 108 and source["old_cases_reproduced"] == 72
    for name, sha in source["source_sha256"].items():
        assert digest(ROOT / "scripts" / name) == sha
    old_path = ROOT / source["reference_service"]
    assert digest(old_path) == source["reference_service_sha256"]
    old = json.loads(old_path.read_text())
    assert old["status"] == "complete" and len(old["cases"]) == 72
    context_path = ROOT / source["source_report"]
    assert digest(context_path) == source["source_report_sha256"]
    context = json.loads(context_path.read_text())
    assert source["source_report_sha256"] == old["source_report_sha256"]
    expected = {
        (i, padding)
        for i, r in enumerate(old["cases"])
        for padding in ((0, 1) if r["plan"]["packing"] == 1 else (0,))
    }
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
            "Independent physical address, hole-free logical token, direct-slot, register and port checks for the declared source-only protocol; no target clocks/energy, writer, ALU/matrix service or whole-model quality."
        ]
    )
    save_report(output / "report.json", report)
    reproduced = 0
    for index, row in enumerate(source["cases"]):
        assert row["index"] == index
        key = row["source_case"], row["source_cell_padding"]
        expected.remove(key)
        before = old["cases"][row["source_case"]]
        assert row["plan"] == before["plan"] and row["cache"] == before["cache"]
        if key[1] == 0:
            assert row["result"] == before["result"]
            reproduced += 1
        checked = audit(
            row["plan"], row["cache"], row["result"], source_cell_padding=key[1]
        )
        assert row["result"]["request_sha256"] == before["result"]["request_sha256"]
        baseline = (
            row["result"]["no_cache_source_service_phases"]
            if key[1]
            else context["cases"][before["source_case"]]["result"][
                "serial_source_bank_steps_lower_bound"
            ]
        )
        assert (
            row["no_cache_source_service_phases"]
            == baseline
            <= checked["service_phases_checked"]
        )
        report["cases"].append(dict(index=index, source_cell_padding=key[1], **checked))
        save_report(output / "report.json", report)
        print(json.dumps(report["cases"][-1]), flush=True)
    assert not expected and reproduced == 72
    report.update(
        status="complete",
        old_cases_reproduced=reproduced,
        word_deliveries_checked=sum(
            c["word_deliveries_checked"] for c in report["cases"]
        ),
        service_phases_checked=sum(
            c["service_phases_checked"] for c in report["cases"]
        ),
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
