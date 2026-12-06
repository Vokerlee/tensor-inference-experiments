"""Audit all completed context/source inventories without candidate imports."""

import argparse
from itertools import product
import json
from pathlib import Path
import resource

from array_evidence_audit import digest
from context_source_replay_audit import audit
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
            "audit_context_source_replay.py",
            "context_source_replay_audit.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete" and not source["experiments"]["dirty"]
    for name, sha in source["source_sha256"].items():
        assert digest(ROOT / "scripts" / name) == sha
    prior_path = ROOT / source["geometry_source"]
    assert digest(prior_path) == source["geometry_source_sha256"]
    prior = json.loads(prior_path.read_text())
    assert (
        source["parents"] == prior["parents"]
        and source["selected"] == prior["selected"]
    )
    for parent in prior["parents"]:
        assert digest(ROOT / parent["path"]) == parent["sha256"]
    expected = set(
        product(
            (128, 512, 1024),
            (1, 2),
            (1, 8),
            (4096, 16384, 32768),
            ("weight-context", "window"),
        )
    )
    assert len(source["cases"]) == len(expected) == 72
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
            "Independent ordered-request and LRU inventory checks, not matrix arithmetic, complete physical schedules, clocks, quality or energy."
        ]
    )
    save_report(output / "report.json", report)
    for index, row in enumerate(source["cases"]):
        p = row["plan"]
        assert row["index"] == index and (
            p["height"],
            p["width"],
            p["reduction_channels"],
        ) == (6, 6, 256)
        expected.remove(
            (
                p["channels"],
                p["packing"],
                p["output_panels"],
                row["cache_words"],
                p["order"],
            )
        )
        checked = audit(p, row["cache_words"], row["result"])
        report["cases"].append(dict(index=index, **checked))
        save_report(output / "report.json", report)
        print(json.dumps(report["cases"][-1]), flush=True)
    assert not expected
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        requests_checked=sum(c["requests_checked"] for c in report["cases"]),
        word_deliveries_checked=sum(
            c["word_deliveries_checked"] for c in report["cases"]
        ),
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
