"""Finite read lookahead controls with exact regression of archived pair reads."""

import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import resource

from archive_selective_reference_evidence import attachment_paths
from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from probe_scale_memory_layout import store
from scale_memory_layout import Format, read_cohort, read_pair


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "scale_memory_layout.py",
            "probe_scale_memory_layout.py",
            "archive_selective_reference_evidence.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    parent = json.loads(gzip.decompress(args.parent.read_bytes()))
    assert parent["status"] == "complete"
    # Resolve the original reader bundle through its deduplicated capsule map.
    key = str(Path(parent["reads"]["path"]).relative_to("results"))
    bundle = attachment_paths(args.parent.resolve().parent.parent)[key]
    assert digest(bundle) == parent["reads"]["sha256"]
    old = json.loads(gzip.decompress(bundle.read_bytes()))
    for row in old:
        expected = row["result"]
        actual = read_pair(
            Format(**row["format"]),
            expected["first_cell"],
            cached_scales=expected["cached_scales"],
            words_per_phase=expected["words_per_phase"],
        )
        assert actual == expected
    assert len(old) == parent["read_cases"]
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        parent=str(args.parent.resolve().relative_to(ROOT)),
        parent_sha256=digest(args.parent),
        previous_pairs_replayed=len(old),
        cell_counts=parent["cell_counts"],
        cases=[],
        limitations=[
            "Preloaded source only, not simultaneous producer/writer/matrix/output execution.",
            "Once-through adjacent source pairs, not actual im2col/Winograd window order, range alignment or coefficient generation.",
            "Proposed channel-contiguous format; no quantizer, routing/valid-mask circuit or target energy measurement.",
            "Each packet slot reserves130 16-bit words; cached-scale cases have an unpaid external metadata precondition.",
            "Greedy oldest-packet reads are a feasible strong control, not a general optimal scheduler.",
            "Phase counts are declared read/retirement service units, not chip clocks or GPU timings.",
        ],
    )
    for n in report["cell_counts"]:
        for layout in ("inline", "planar", "swizzled"):
            for cached in (False, True):
                for slots in (1, 2, 4, 8):
                    f = Format(n, layout)
                    result = read_cohort(f, packet_slots=slots, cached_scales=cached)
                    witness = store(
                        output / f"case{len(report['cases']):03d}.json.gz", result
                    )
                    report["cases"].append(
                        dict(
                            format=asdict(f),
                            result={k: v for k, v in result.items() if k != "trace"},
                            witness=witness,
                        )
                    )
        save_report(output / "report.json", report)
        print(
            f"cells={n}: {len(report['cases'])} finite reader cases complete",
            flush=True,
        )
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)
    print(
        json.dumps(
            dict(
                status=report["status"],
                cases=len(report["cases"]),
                maximum_rss_kib=report["maximum_rss_kib"],
            )
        )
    )


if __name__ == "__main__":
    main()
