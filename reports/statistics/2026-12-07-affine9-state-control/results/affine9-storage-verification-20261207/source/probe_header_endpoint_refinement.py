"""Verify header-derived endpoint admission against every frozen old source.

All queries/representations/errors must match the reduced-endpoint campaign.
Only the charged header/counter/carrier services change. This is a NumPy
reference and proposed stream schedule, not implemented hardware timing.
"""

import argparse
import json
from pathlib import Path
import sys

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from probe_endpoint_affine_refinement import SOURCES as OLD_SOURCES, observe
from probe_shared_affine_portability import cohorts

ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(dict.fromkeys((Path(__file__).name, *OLD_SOURCES)))
CHANGED_WORK = {
    "endpoint_reduction_integer_comparisons",
    "endpoint_tail_comparisons",
    "proposed_additional_carrier_read_bytes",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete" and len(source["entries"]) == 336
    entries = []
    old_work = {k: 0 for k in CHANGED_WORK}
    new_work = dict.fromkeys(
        (
            *CHANGED_WORK,
            "additional_header_fp32_divisions",
            "header_fine_integer_queries",
        ),
        0,
    )
    for entry in source["entries"]:
        groups = []
        for values, previous in zip(cohorts(entry), entry["groups"], strict=True):
            base = dict(previous, policies=previous["old_policies"])
            current = observe(values, base, endpoint_provider="header")
            assert {k: v for k, v in current.items() if k != "statistics"} == {
                k: v for k, v in previous.items() if k != "statistics"
            }
            for key, value in previous["statistics"].items():
                if key not in CHANGED_WORK:
                    assert current["statistics"][key] == value, key
            assert current["statistics"]["maximum_endpoint_counter"] <= 5
            for key in old_work:
                old_work[key] += previous["statistics"][key]
            for key in new_work:
                new_work[key] += current["statistics"][key]
            groups.append(current)
        entries.append(
            dict(**{k: v for k, v in entry.items() if k != "groups"}, groups=groups)
        )
        if len(entries) % 24 == 0:
            print(json.dumps(dict(entries=len(entries))), flush=True)
    assert "torch" not in sys.modules
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="complete",
        **provenance,
        source_report=str(args.source),
        source_report_sha256=digest(args.source),
        entries=entries,
        all_original_source_fields_and_nonservice_statistics_match=True,
        work_comparison=dict(reduced_endpoint=old_work, current_header=new_work),
        limitations=[
            "All original336 frozen sources and every selected representation match; no new model, calibration or receiving trajectory.",
            "Existing coarse lower normalization is actually exposed and reused; one extra upper-header FP32 division per row is executed in this reference.",
            "All-row tail comparisons and capped degree counters model a proposed same-source-pass schedule; NumPy still materializes arrays, not hardware streams.",
            "No extra carrier pass is required by that proposed data dependency, but ports, latency, packing, holding and physical energy are not implemented or priced.",
            "The old rule's accuracy and unfavorable source cohorts are unchanged. Extra receiving products never select precision.",
        ],
    )
    save_report(output / "report.json", report)
    print(
        json.dumps(
            dict(
                status="complete",
                entries=len(entries),
                work_comparison=report["work_comparison"],
            )
        )
    )


if __name__ == "__main__":
    main()
