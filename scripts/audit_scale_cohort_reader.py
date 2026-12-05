"""Independent coverage, finite-slot ownership and parent binding checks."""

import argparse
import gzip
import json
from pathlib import Path
import resource

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from scale_memory_layout_audit import audit_cohort


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "scale_memory_layout_audit.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete"
    parent_path = (ROOT / source["parent"]).resolve()
    parent_path.relative_to(ROOT)
    assert digest(parent_path) == source["parent_sha256"]
    parent = json.loads(gzip.decompress(parent_path.read_bytes()))
    assert (
        parent["status"] == "complete"
        and source["cell_counts"] == parent["cell_counts"]
    )
    assert source["previous_pairs_replayed"] == parent["read_cases"]
    expected = {
        (n, layout, cached, slots)
        for n in parent["cell_counts"]
        for layout in ("inline", "planar", "swizzled")
        for cached in (False, True)
        for slots in (1, 2, 4, 8)
    }
    seen = set()
    phases = reads = 0
    for row in source["cases"]:
        f, summary = row["format"], row["result"]
        key = (
            f["cells"],
            f["layout"],
            summary["cached_scales"],
            summary["packet_slots"],
        )
        assert key in expected and key not in seen
        seen.add(key)
        path = (ROOT / row["witness"]["path"]).resolve()
        path.relative_to(ROOT)
        assert digest(path) == row["witness"]["sha256"]
        witness = json.loads(gzip.decompress(path.read_bytes()))
        checked = audit_cohort(f, witness)
        assert checked == summary
        phases += checked["phases"]
        reads += checked["reads"]
    assert seen == expected
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="complete",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        cases_checked=len(seen),
        phases_checked=phases,
        reads_checked=reads,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        scope="Preloaded finite-reader service only; no joint writer, numerical neural evaluation, physical target clocks or energy."
    )
    save_report(output / "report.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
